#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Command-line interface for samos.

Every analysis is a command of its own, installed both as a standalone
executable and as a sub-command of the ``samos`` dispatcher::

    samos-msd TRAJECTORY [options]
    samos msd TRAJECTORY [options]

Each command builds a single parser from the shared parent parsers in
this module, so its options may be given in any order.  The dispatcher
takes the command name as its first argument and passes the rest
through unchanged.

Commands: msd, vaf, vdos, rdf, adf.
"""

import sys
import tarfile
import traceback
from argparse import ArgumentParser, ArgumentTypeError
from functools import wraps
from warnings import warn

import numpy as np
from ase.io import read
from ase.io.formats import UnknownFileTypeError, filetype, ioformats
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec
from samos.structurelist import StructureList
from samos.trajectory import Trajectory
from samos.io.lammps import (
    CHANGING_ATOMS_POLICIES,
    ChangingAtomsInDump,
    main as convert_lammps_dump,
    read_lammps_dump,
)
from samos.analysis.get_gaussian_density import (
    DEFAULT_GRID_EXTENSION,
    GRID_WRITERS,
    get_gaussian_density,
)
from samos.analysis.dynamics import DynamicsAnalyzer
from samos.utils.exceptions import InputError
from samos.utils.precision import PRECISIONS, parse_precision
from samos.analysis.rdf import RDF, ADF, pairs_with_other_species
from samos.utils.units import UNIT_SYSTEMS
from samos.io.timefile import read_step_time
from samos.io.timestep import (
    even_spacing,
    resolve_timestep_fs,
    times_from_atoms_info,
)
from samos.plotting.plot_density import plot_density
from samos.plotting.plot_dynamics import (
    plot_msd_isotropic,
    plot_power_spectrum,
    plot_vaf_isotropic,
)
from samos.plotting.plot_rdf import plot_adf, plot_rdf


def _expand_elements(values):
    """
    Expand *values* (a list of strings from argparse) to a flat list of
    chemical symbols, one per atom.

    Two forms are accepted:

    * **Formula string** -- a single token that contains at least one
      digit, e.g. ``['Al31']`` or ``['Li10GeP2S12']``.  The formula is
      parsed with :class:`ase.formula.Formula` and expanded to the
      corresponding flat symbol list.
    * **Explicit list** -- multiple tokens (or a single token with no
      digit), e.g. ``['Al', 'Al', 'Al']``.  Returned unchanged.

    :param list values: Raw string list from ``--lammps-elements``.
    :returns: Flat list of chemical symbol strings.
    :raises ValueError: If a single-token formula cannot be parsed.
    """
    if len(values) == 1 and any(c.isdigit() for c in values[0]):
        from ase.formula import Formula
        return list(Formula(values[0]))
    return values


def _parse_index(text):
    """
    Parse the ``--index`` slice expression into a :class:`slice`.

    Accepts the Python slice forms without the brackets, e.g. ``:1000``,
    ``::10``, ``500:1500:2`` or ``-1000:``.  A bare frame number is
    rejected: every analysis here needs a range, and silently reducing
    the trajectory to one frame would be worse than an error.

    :param str text: The raw argument value.
    :returns: :class:`slice`
    :raises argparse.ArgumentTypeError: If *text* is not a slice.
    """
    if ':' not in text:
        raise ArgumentTypeError(
            "--index takes a slice such as ':1000', '::10' or "
            "'500:1500:2', got '{}'.".format(text))
    parts = text.split(':')
    if len(parts) > 3:
        raise ArgumentTypeError(
            "--index takes at most start:stop:step, got '{}'.".format(text))
    try:
        bounds = [int(part) if part.strip() else None for part in parts]
    except ValueError:
        raise ArgumentTypeError(
            "--index bounds have to be integers, got '{}'.".format(text))
    if len(bounds) == 2:
        bounds.append(None)
    start, stop, step = bounds
    if step == 0:
        raise ArgumentTypeError('--index step cannot be zero.')
    return slice(start, stop, step)


def _write_csv(filename, x_col, x_label, y_cols, y_labels):
    """
    Write a two-dimensional dataset to a CSV file.

    The first column is the x axis (*x_label*); subsequent columns are
    the per-species y values (*y_labels*).  All arrays must have the
    same length.

    :param str filename: Output file path.
    :param array x_col: 1-D x-axis array.
    :param str x_label: Header label for the x column.
    :param list y_cols: List of 1-D y arrays, one per species.
    :param list y_labels: Corresponding header labels.
    """
    header = ','.join([x_label] + y_labels)
    data = np.column_stack([x_col] + y_cols)
    np.savetxt(filename, data, delimiter=',', header=header, comments='')


def _make_axes(margins=None):
    """
    Create the single-axes figure every sub-command plots into.

    :param dict margins:
        GridSpec margins, defaults to the layout used by the time-series
        plots. The RDF passes its own, since its twin axis needs room on
        the right.
    :returns: the matplotlib Axes
    """
    if margins is None:
        margins = dict(left=0.18, right=0.95, bottom=0.18, top=0.95)
    gs = GridSpec(1, 1, **margins)
    fig = plt.figure(figsize=(4, 3))
    return fig.add_subplot(gs[0])


def _finish_plot(savefig):
    """
    Save the current figure to *savefig*, or show it when that is None.
    """
    if savefig:
        plt.savefig(savefig, dpi=240)
    else:
        plt.show()


def _ragged_frames_message(path, detail=None):
    """
    The one explanation of why an analysis will not take a file whose
    frames hold different atoms.

    Shared by the LAMMPS and the extxyz path so that the two cannot
    drift apart; the reader's own message, which names the frame, comes
    through as *detail*.

    :param str path: The file that was read.
    :param str detail: What differs, if known.
    """
    message = (
        "The frames in '{}' do not all hold the same atoms, so they "
        'are not a trajectory and this analysis cannot follow an atom '
        'from one frame to the next. samos-rdf and samos-adf read such '
        'a file, since they treat every frame on its own.'.format(path))
    if detail:
        message += ' ({})'.format(detail)
    return message


def _changing_atoms_policy(changing_atoms, allow_structures):
    """
    What to do with a file whose frames hold different atoms.

    :param str changing_atoms: What the caller asked for, or None to
        let the analysis decide: the per-frame analyses take such a
        file, the time-correlated ones cannot.
    :param bool allow_structures: Whether the analysis takes a
        :class:`~samos.structurelist.StructureList`.
    :raises ValueError: If a structure list was asked for by an
        analysis that cannot use one.
    """
    if changing_atoms is None:
        return 'structures' if allow_structures else 'error'
    if changing_atoms == 'structures' and not allow_structures:
        raise ValueError(
            'This analysis follows an atom from one frame to the next, '
            'so it cannot run on frames that hold different atoms. Use '
            'samos-rdf or samos-adf for that, or --changing-atoms '
            'truncate to analyse the frames before the atoms change.')
    return changing_atoms


def _timestep_candidates(traj, aselist, trajectory_path, time_file,
                         time_column, step_column, units):
    """
    What says how long a frame of a file that is not a dump lasted.

    A file of this kind carries no step numbers, so the rows of a time
    file are taken to be its frames, in order.

    :param traj: The trajectory that was read.
    :param aselist: The frames ASE read, or None for a native file.
    :returns: Pairs of a source description and a value in fs.
    :raises ValueError: If a time file is too short for the frames.
    """
    candidates = []
    if traj.has_timestep:
        candidates.append(('the file itself', traj.get_timestep()))
    if aselist is not None:
        times = times_from_atoms_info(aselist)
        if times is not None:
            between = even_spacing(times)
            if between is not None:
                candidates.append(
                    ('the time entries of {}, read as femtoseconds'
                     ''.format(trajectory_path), between))
    if time_file is not None:
        _, times_fs = read_step_time(
            time_file, step_column=step_column, time_column=time_column,
            units=units)
        if len(times_fs) < traj.nstep:
            raise ValueError(
                '{} holds {} row(s), fewer than the {} frame(s) of {}, '
                'so its rows are not the frames.'.format(
                    time_file, len(times_fs), traj.nstep,
                    trajectory_path))
        between = even_spacing(times_fs[:traj.nstep])
        if between is None:
            raise ValueError(
                'The first {} time(s) in {} are not evenly spaced, so '
                'they give no timestep.'.format(traj.nstep, time_file))
        candidates.append(
            ('the time column of {}'.format(time_file), between))
    return candidates


# What ASE calls a text dump, which samos reads with its own reader.
_ASE_DUMP_FORMATS = ('lammps-dump-text',)


def _resolve_format(file_format, trajectory_path, lammps_options):
    """
    The format to read *trajectory_path* as.

    :param str file_format:
        What was asked for: ``'samos'``, ``'lammps'``, a format name
        ASE knows, or ``'auto'`` to work it out from the file.
    :param bool lammps_options:
        Whether a ``--lammps*`` option was given, which names the
        format by itself.
    :returns: ``'samos'``, ``'lammps'``, or a format name for ASE.
    :raises ValueError:
        If the name is one neither samos nor ASE reads, or if it
        contradicts the LAMMPS options.
    """
    if file_format != 'auto':
        if (file_format not in ('samos', 'lammps')
                and file_format not in ioformats):
            raise ValueError(
                "'{}' is not a format samos reads. Pass samos for a "
                'file written by samos, lammps for a dump, or any '
                'format ASE reads (extxyz, cif, traj, ...).'.format(
                    file_format))
        if lammps_options and file_format != 'lammps':
            raise ValueError(
                '--format {} and the --lammps options disagree: the '
                'latter read the file as a dump.'.format(file_format))
        return file_format
    if lammps_options:
        return 'lammps'
    if tarfile.is_tarfile(trajectory_path):
        return 'samos'
    detected = filetype(trajectory_path, read=True)
    if detected in _ASE_DUMP_FORMATS:
        return 'lammps'
    return detected


def load_trajectory(trajectory_path, timestep=None, lammps_types=None,
                    lammps_elements=None, lammps=False, units=None,
                    allow_structures=False, changing_atoms=None,
                    precision='auto', ignore_positions=False,
                    lammps_input=None, time_file=None, time_column=None,
                    step_column=None, quiet=False, file_format='auto'):
    """
    Load a trajectory from *trajectory_path* and return a
    :class:`~samos.trajectory.Trajectory` instance.

    :param str trajectory_path:
        Path to the trajectory file.
    :param str file_format:
        How to read it: ``'samos'`` for a file written by
        :meth:`~samos.utils.attributed_array.AttributedArray.save`,
        ``'lammps'`` for a dump, or any format ASE reads.  ``'auto'``,
        the default, goes by :func:`_resolve_format`.
    :param float timestep:
        If given, override the timestep stored in the file
        (femtoseconds) and skip working one out from the file.
    :param str lammps_input:
        LAMMPS input script of the run that wrote the dump, read for
        the unit system and the length of an MD step.
    :param str time_file:
        A file written beside the trajectory holding a time column,
        such as a ``fix ave/time`` table or an i-PI output file.
    :param time_column:
        Name or 1-based number of its time column, where the file does
        not name one itself.
    :param step_column:
        The same for its step column, which is what the frames of a
        dump are matched by.
    :param list lammps_types:
        Chemical symbols in LAMMPS integer-type order, one entry per
        type (e.g. ``['Li', 'P', 'S']`` maps type 1->Li, 2->P, 3->S).
        Use this when the dump stores a ``type`` column but no
        ``element`` column.
    :param list lammps_elements:
        Explicit chemical symbol for every atom, length must equal the
        number of atoms in the dump (e.g. ``['Al']*31``).  Use this
        when neither a ``type`` column with a type map nor an
        ``element`` column is available.
    :param bool lammps:
        Read the file as a LAMMPS dump without supplying element
        information.  Use this when the dump already contains an
        ``element`` column so the symbols can be read directly.
    :param str units:
        Named unit system to convert from (e.g. ``'metal'``, ``'real'``).
        For LAMMPS dumps the conversion is applied during reading; for
        all other formats it is applied after loading via
        :meth:`~samos.trajectory.Trajectory.apply_unit_conversion`.
    :param bool allow_structures:
        Whether a file whose frames differ in their atoms may be
        returned as a :class:`~samos.structurelist.StructureList`
        instead.  When False such a file raises, since the analysis
        asking for it follows atoms from frame to frame.
    :param str changing_atoms:
        What to do with a file whose frames do not all hold the same
        atoms: ``'error'``, ``'truncate'`` to keep the frames before
        the first that differs, or ``'structures'`` to read them all as
        a :class:`~samos.structurelist.StructureList`.  None, the
        default, means ``'structures'`` where *allow_structures* and
        ``'error'`` otherwise.
    :param str precision:
        Precision to store the float arrays at: ``'fp32'``,
        ``'fp64'``, or ``'auto'`` (the default), which keeps whatever
        the file holds and stores fp64 for a LAMMPS dump.
    :param bool ignore_positions:
        Whether to drop the positions.  What is left carries the
        velocities, forces and cells, which is all the VAF and the
        VDOS read.  For a LAMMPS dump the columns are not read at all.
    :param bool quiet:
        Whether to silence what the LAMMPS reader prints about the
        columns and the cell it found.
    :returns:
        :class:`~samos.trajectory.Trajectory`, or a
        :class:`~samos.structurelist.StructureList` when the frames
        differ and *allow_structures*.
    :raises ValueError:
        If the frames differ and *allow_structures* is False.
    """
    policy = _changing_atoms_policy(changing_atoms, allow_structures)
    resolved = _resolve_format(
        file_format, trajectory_path,
        lammps_types is not None or lammps_elements is not None or lammps)
    if resolved == 'lammps':
        try:
            return read_lammps_dump(trajectory_path,
                                    types=lammps_types,
                                    elements=lammps_elements,
                                    timestep=timestep,
                                    units=units,
                                    on_changing_atoms=policy,
                                    precision=precision,
                                    ignore_positions=ignore_positions,
                                    lammps_input=lammps_input,
                                    time_file=time_file,
                                    time_column=time_column,
                                    step_column=step_column,
                                    quiet=quiet)
        except ChangingAtomsInDump as exc:
            if policy != 'error':
                # The frames differ and the analysis was willing to
                # take them, so the reader stopped for its own reason
                # -- an explicit list of elements it cannot apply to a
                # frame of another size, say.  Pointing at samos-rdf
                # here would be no help, least of all to samos-rdf.
                raise
            raise ValueError(_ragged_frames_message(
                trajectory_path, str(exc))) from exc
    aselist = None
    if resolved == 'samos':
        try:
            traj = Trajectory.load_file(trajectory_path)
        except Exception as exc:
            # Whatever the archive reader raises, the file is not one.
            raise ValueError(
                "'{}' could not be read as a samos archive: {}".format(
                    trajectory_path, exc)) from exc
    else:
        aselist = read(trajectory_path, format=resolved, index=':')
        # Asked before building anything rather than by catching
        # from_atoms, so that the two cases are told apart by the one
        # property that distinguishes them rather than by which
        # exception happened to come out.
        first = tuple(aselist[0].get_chemical_symbols())
        differs = [index for index, atoms in enumerate(aselist)
                   if tuple(atoms.get_chemical_symbols()) != first]
        if differs:
            if policy == 'error':
                raise ValueError(_ragged_frames_message(
                    trajectory_path,
                    'frame {} is the first that differs'.format(
                        differs[0])))
            if policy == 'truncate':
                warn('The frames in {} do not all hold the same atoms. '
                     'Stopping at frame {}, the first that differs, so '
                     'the trajectory holds {} frame(s).'.format(
                         trajectory_path, differs[0], differs[0]))
                aselist = aselist[:differs[0]]
            else:
                structures = StructureList.from_atoms(aselist)
                dtype = parse_precision(precision)
                if dtype is not None:
                    structures.cast_float_arrays(dtype)
                if units is not None:
                    # Only the length factor: a structure list stores no
                    # velocities, forces, energies or stress for the rest
                    # of the system's factors to apply to.
                    structures.apply_unit_conversion(
                        l_conv=UNIT_SYSTEMS[units]['l_conv'])
                return structures
        traj = Trajectory.from_atoms(aselist)
    if timestep is not None:
        traj.set_timestep(timestep)
    else:
        inferred = resolve_timestep_fs(
            _timestep_candidates(traj, aselist, trajectory_path,
                                 time_file, time_column, step_column,
                                 units),
            quiet=quiet)
        if inferred is not None:
            traj.set_timestep(inferred)
    if units is not None:
        traj.apply_unit_conversion(**UNIT_SYSTEMS[units])
    dtype = parse_precision(precision)
    if dtype is not None:
        traj.cast_float_arrays(dtype)
    if ignore_positions and traj.has_positions:
        traj.remove_array('positions')
    return traj


def run_msd(traj, stepsize=1, species=None, plot=False, savefig=None,
            t_start_fit='auto', t_end_fit='auto', t_unit='ps',
            nblocks='auto', write=None, verbosity=1, precision='auto'):
    """
    Compute the MSD for *traj* and optionally display or save a plot.

    :param traj: Pre-loaded trajectory.
    :type traj: :class:`~samos.trajectory.Trajectory`
    :param int stepsize:
        Outer-loop step size over trajectory frames (default 1).
    :param list species:
        Chemical symbols to analyse, e.g. ``['Li', 'O']``.
        If ``None``, all species present in the trajectory are used.
    :param bool plot:
        Show the MSD plot interactively (requires a display).
    :param str savefig:
        File path to save the plot. Mutually exclusive with *plot*.
    :param t_start_fit:
        Start of the linear-fit window (in *t_unit*), or ``'auto'`` to
        take it from the local slope of the MSD.
    :param t_end_fit:
        End of the linear-fit window (in *t_unit*), or ``'auto'``.
    :param str t_unit:
        Time unit for *t_start_fit* and *t_end_fit*
        (``'fs'``, ``'ps'``, or ``'dt'``; default ``'ps'``).
    :param nblocks:
        Number of blocks to split the trajectory into, or ``'auto'`` to
        take it from how long the data stays correlated.
    :param str write:
        If given, write the mean MSD for each species to this CSV file.
        Columns: ``t_fs``, then ``msd_{species}_A2`` per species.
    :param int verbosity: 0 silences the analyzer's progress printing.
    :param str precision:
        Working precision: ``'fp32'``, ``'fp64'``, or ``'auto'``
        (the default), which follows the dtype the trajectory is
        stored at.
    """
    if species is None:
        species = sorted(set(traj.atoms.get_chemical_symbols()))

    dyn = DynamicsAnalyzer(trajectories=[traj], verbosity=verbosity)
    msd = dyn.get_msd(
        stepsize_t=stepsize,
        species_of_interest=species,
        t_start_fit=t_start_fit,
        t_end_fit=t_end_fit,
        t_unit=t_unit,
        nr_of_blocks=nblocks,
        precision=precision,
    )

    if write:
        t = msd.get_array('t_list_fs')
        _write_csv(
            write,
            x_col=t,
            x_label='t_fs',
            y_cols=[
                msd.get_array('msd_isotropic_{}_mean'.format(s))
                for s in species
            ],
            y_labels=['msd_{}_A2'.format(s) for s in species],
        )

    if plot or savefig:
        ax = _make_axes()
        plot_msd_isotropic(msd, ax=ax)

        _finish_plot(savefig)

    return msd


def run_vaf(traj, stepsize=1, species=None, plot=False, savefig=None,
            t_start_fit='auto', t_end_fit='auto', t_end=None, t_unit='ps',
            nblocks='auto', integration='trapezoid',
            remove_angular_momentum=False, write=None, verbosity=1,
            precision='auto'):
    """
    Compute the VAF and its running integral (diffusion coefficient)
    for *traj*, and optionally display or save a plot.

    :param traj: Pre-loaded trajectory.
    :type traj: :class:`~samos.trajectory.Trajectory`
    :param int stepsize:
        Outer-loop step size over trajectory frames (default 1).
    :param list species:
        Chemical symbols to analyse, e.g. ``['Li', 'O']``.
        If ``None``, all species present in the trajectory are used.
    :param bool plot:
        Show the VAF plot interactively (requires a display).
    :param str savefig:
        File path to save the plot. Mutually exclusive with *plot*.
    :param t_start_fit:
        Start of the integral-averaging window (in *t_unit*), or
        ``'auto'`` to take it from where the VAF has decayed.
    :param t_end_fit:
        End of the integral-averaging window (in *t_unit*), or
        ``'auto'``.
    :param t_end:
        Maximum lag time of the VAF (in *t_unit*).
        Defaults to *t_end_fit* when not set.
    :param str t_unit:
        Time unit for all time arguments
        (``'fs'``, ``'ps'``, or ``'dt'``; default ``'ps'``).
    :param nblocks:
        Number of blocks to split the trajectory into, or ``'auto'`` to
        take it from how long the data stays correlated.
    :param str integration:
        Integration method passed to :meth:`DynamicsAnalyzer.get_vaf`;
        ``'trapezoid'`` (default) or ``'simpson'``.
    :param str write:
        If given, write the mean VAF for each species to this CSV file.
        Columns: ``t_fs``, then ``vaf_{species}_A2fs-2`` per species.
    :param int verbosity: 0 silences the analyzer's progress printing.
    :param str precision:
        Working precision: ``'fp32'``, ``'fp64'``, or ``'auto'``
        (the default), which follows the dtype the trajectory is
        stored at.
    """
    if species is None:
        species = sorted(set(traj.atoms.get_chemical_symbols()))

    dyn = DynamicsAnalyzer(trajectories=[traj], verbosity=verbosity)
    vaf = dyn.get_vaf(
        integration=integration,
        remove_angular_momentum=remove_angular_momentum,
        stepsize_t=stepsize,
        species_of_interest=species,
        t_start_fit=t_start_fit,
        t_end_fit=t_end_fit,
        t_end=t_end,
        t_unit=t_unit,
        nr_of_blocks=nblocks,
        precision=precision,
    )

    if write:
        # Reconstruct the time axis from stored attributes; the VAF
        # result does not carry a pre-built t_list array like the MSD.
        attrs = vaf.get_attrs()
        ts = attrs['timestep_fs'] * attrs.get('stepsize_t', 1)
        t = ts * np.arange(
            attrs['t_start_dt'] / attrs.get('stepsize_t', 1),
            attrs['t_end_dt'] / attrs.get('stepsize_t', 1),
        )
        _write_csv(
            write,
            x_col=t,
            x_label='t_fs',
            y_cols=[
                vaf.get_array('vaf_isotropic_{}_mean'.format(s))
                for s in species
            ],
            y_labels=['vaf_{}_A2fs-2'.format(s) for s in species],
        )

    if plot or savefig:
        ax = _make_axes()
        plot_vaf_isotropic(vaf, ax=ax)

        _finish_plot(savefig)

    return vaf


def run_vdos(traj, species=None, plot=False, savefig=None,
             nblocks=1, smoothing=1,
             remove_angular_momentum=False, write=None, verbosity=1,
             precision='auto'):
    """
    Compute the vibrational density of states (power spectrum via
    Welch periodogram) for *traj*, and optionally display or save a plot.

    :param traj: Pre-loaded trajectory.
    :type traj: :class:`~samos.trajectory.Trajectory`
    :param list species:
        Chemical symbols to analyse, e.g. ``['Li', 'O']``.
        If ``None``, all species present in the trajectory are used.
    :param bool plot:
        Show the power spectrum interactively (requires a display).
    :param str savefig:
        File path to save the plot. Mutually exclusive with *plot*.
    :param int nblocks:
        Number of blocks to split the trajectory into (default 1).
    :param int smoothing:
        Smoothing kernel width in frequency bins (default 1, no
        smoothing).
    :param str write:
        If given, write the mean power spectrum for each species to this
        CSV file.  Columns: ``frequency_THz``, then one column per
        species named ``vdos_{species}``.
    :param int verbosity: 0 silences the analyzer's progress printing.
    :param str precision:
        Working precision: ``'fp32'``, ``'fp64'``, or ``'auto'``
        (the default), which follows the dtype the trajectory is
        stored at.
    """
    if species is None:
        species = sorted(set(traj.atoms.get_chemical_symbols()))

    dyn = DynamicsAnalyzer(trajectories=[traj], verbosity=verbosity)
    vdos = dyn.get_power_spectrum(
        species_of_interest=species,
        nr_of_blocks=nblocks,
        smoothing=smoothing,
        remove_angular_momentum=remove_angular_momentum,
        precision=precision,
    )

    if write:
        # Frequencies are stored per trajectory; trajectory 0 is used
        # as the reference since all trajectories share the same
        # sampling frequency and block length.
        freq = vdos.get_array('frequency_0')
        _write_csv(
            write,
            x_col=freq,
            x_label='frequency_THz',
            y_cols=[
                vdos.get_array('periodogram_{}_mean'.format(s))
                for s in species
            ],
            y_labels=['vdos_{}'.format(s) for s in species],
        )

    if plot or savefig:
        ax = _make_axes()
        plot_power_spectrum(vdos, ax=ax)

        _finish_plot(savefig)

    return vdos


def run_rdf(traj, stepsize=1, species=None, species_pairs=None,
            radius=5.0, bins=100, no_int=False, method='auto',
            plot=False, savefig=None, write=None, verbosity=1):
    """
    Compute the radial distribution function for *traj* and optionally
    display, save, or write a plot.

    :param traj:
        Pre-loaded frames.  Every frame is treated on its own,
        so a :class:`~samos.structurelist.StructureList` whose
        frames hold different atoms works as well as a
        :class:`~samos.trajectory.Trajectory`.
    :param int stepsize:
        Step size over trajectory frames (default 1).
    :param list species:
        Compute all pairs between these species and the remaining
        species in the trajectory. Mutually exclusive with
        *species_pairs*.
    :param list species_pairs:
        Explicit list of ``'A-B'`` pair strings to compute,
        e.g. ``['Li-O', 'O-O']``. Mutually exclusive with *species*.
    :param float radius:
        Maximum radius of the RDF in Angstrom (default 5.0).
    :param int bins:
        Number of histogram bins (default 100).
    :param bool no_int:
        Suppress the running integral from the plot.
    :param str method:
        Pair-finding algorithm: ``'auto'`` (default), ``'ortho'`` or
        ``'skew'``.  See :meth:`~samos.analysis.rdf.RDF.run`.
    :param bool plot:
        Show the RDF plot interactively (requires a display).
    :param str savefig:
        File path to save the plot. Mutually exclusive with *plot*.
    :param str write:
        If given, write the RDF, the pair density and the integral for
        each species pair to this CSV file. Columns: ``radius_A``, then
        ``rdf_{A}_{B}``, ``pairdens_{A}_{B}_A-3`` and ``int_{A}_{B}``
        for each pair.  An isolated system has no volume, so there is
        no ``rdf_`` column and the message says so.
    :param int verbosity: 0 silences the analyzer's progress printing.
    """
    if species_pairs is not None and species is not None:
        raise ValueError(
            '--species-pairs and --species are mutually exclusive')

    if species_pairs is not None:
        pairs = [_dash_parts(sp, 2) for sp in species_pairs]
    elif species is not None:
        pairs = pairs_with_other_species(traj, species)
    else:
        pairs = None

    rdf_analyzer = RDF(structures=traj, verbosity=verbosity)
    res = rdf_analyzer.run(
        radius=radius, stepsize=stepsize, nbins=bins,
        species_pairs=pairs, method=method)

    if write:
        computed_pairs = res.get_attr('species_pairs')
        names = res.get_arraynames()
        # All pairs share the same radii array; use the first pair's
        # radii as the x column.
        s1, s2 = computed_pairs[0]
        x = res.get_array('radii_{}_{}'.format(s1, s2))
        y_cols, y_labels = [], []
        for sp1, sp2 in computed_pairs:
            key = '{}_{}'.format(sp1, sp2)
            for name, label in (('rdf_{}'.format(key),
                                 'rdf_{}'.format(key)),
                                ('pairdens_{}'.format(key),
                                 'pairdens_{}_A-3'.format(key)),
                                ('int_{}'.format(key),
                                 'int_{}'.format(key))):
                if name in names:
                    y_cols.append(res.get_array(name))
                    y_labels.append(label)
        if verbosity > 0 and not res.get_attr('periodic'):
            print('no g(r): the frames are isolated, so there is no '
                  'volume to normalise by. The CSV holds the pair '
                  'density in A^-3.')
        _write_csv(write, x_col=x, x_label='radius_A',
                   y_cols=y_cols, y_labels=y_labels)

    if plot or savefig:
        ax = _make_axes(dict(top=0.99, right=0.83,
                             left=0.14, bottom=0.16))
        plot_rdf(res, ax=ax, no_int=no_int)
        ax.set_xlim(-0.2, radius)

        _finish_plot(savefig)

    return res


def run_adf(traj, stepsize=1, centers=None, species_triplets=None,
            bonds=None, bonds_file=None, radius=None, static_bonds=False,
            bins=180, plot=False, savefig=None, write=None,
            species=None, verbosity=1):
    """
    Compute the angular distribution function for *traj* and optionally
    display, save, or write results.

    :param traj:
        Pre-loaded frames.  Every frame is treated on its own,
        so a :class:`~samos.structurelist.StructureList` whose
        frames hold different atoms works as well as a
        :class:`~samos.trajectory.Trajectory`.
    :param int stepsize:
        Step size over trajectory frames (default 1).
    :param list centers:
        Center species symbols.  Expands to all (*,center,*) triplets
        for species present in the trajectory.
        Mutually exclusive with *species_triplets*.
    :param list species_triplets:
        Explicit triplet strings ``'A-B-C'`` (center in the middle),
        e.g. ``['O-Si-O', 'O-Al-O']``.
        Mutually exclusive with *centers*.
    :param list bonds:
        Per-bond cutoff strings ``'SPEC:RMIN:RMAX'`` in Angstrom,
        e.g. ``['Si-O:1.4:2.0']``.  Mutually exclusive with
        *bonds_file* and *radius*.
    :param str bonds_file:
        Path to a LAMMPS data file whose ``Bonds`` section provides
        explicit bond topology.  Mutually exclusive with *bonds* and
        *radius*.
    :param float radius:
        Global cutoff in Angstrom: all atom pairs within this distance
        are treated as bonded.  Expands to ``(0, radius)`` for every
        species pair present in the trajectory.  Mutually exclusive
        with *bonds* and *bonds_file*.
    :param bool static_bonds:
        When using *bonds* cutoffs, detect topology once from the first
        frame and reuse it for all frames.
    :param int bins:
        Number of angle bins over [0, 180] degrees (default 180).
    :param bool plot:
        Show the ADF plot interactively (requires a display).
    :param str savefig:
        File path to save the plot.
    :param str write:
        If given, write the ADF for each triplet to this CSV file.
        Columns: ``angle_deg``, then ``adf_A_B_C`` per triplet.
    :param list species:
        Fallback center species when neither *centers* nor
        *species_triplets* is given (mapped from the top-level
        ``--species`` flag).
    :param int verbosity: 0 silences the analyzer's progress printing.
    """
    # Parse bond cutoffs: ['Si-O:1.4:2.0', ...] -> {'Si-O': (1.4, 2.0)}
    bonds_dict = None
    if bonds is not None:
        bonds_dict = {}
        for token in bonds:
            parts = token.split(':')
            if len(parts) != 3:
                raise ValueError(
                    "Bond cutoff must be SPEC:RMIN:RMAX "
                    "(e.g. Si-O:1.4:2.0), got '{}'.".format(token))
            bonds_dict[parts[0]] = (float(parts[1]), float(parts[2]))
    elif radius is not None:
        # Expand to all species pairs present in the trajectory.
        all_species = sorted(traj.get_species())
        bonds_dict = {}
        for i, s1 in enumerate(all_species):
            for s2 in all_species[i:]:
                bonds_dict['{}-{}'.format(s1, s2)] = (0.0, radius)

    # Parse triplet strings: ['O-Si-O', ...] -> [('O','Si','O'), ...]
    triplets = None
    if species_triplets is not None:
        triplets = []
        for t in species_triplets:
            triplets.append(tuple(_dash_parts(t, 3)))

    # Species selection priority: triplets > centers > species (top-level)
    effective_centers = centers
    if triplets is None and effective_centers is None:
        effective_centers = species  # None -> ADF computes all triplets

    adf_analyzer = ADF(structures=traj, verbosity=verbosity)
    if bonds_file is not None:
        adf_analyzer.load_bonds_lammps(bonds_file)

    res = adf_analyzer.run(
        species_triplets=triplets,
        centers=effective_centers,
        stepsize=stepsize,
        nbins=bins,
        bonds=bonds_dict,
        static_bonds=static_bonds)

    computed_triplets = res.get_attr('species_triplets')

    if write:
        if not computed_triplets:
            print('Warning: no triplets computed; not writing output.')
        else:
            sl, sc, sr = computed_triplets[0]
            x = res.get_array('angles_{}_{}_{}'.format(sl, sc, sr))
            y_cols, y_labels = [], []
            for sl, sc, sr in computed_triplets:
                key = '{}_{}_{}'.format(sl, sc, sr)
                if 'adf_{}'.format(key) in res:
                    y_cols.append(res.get_array('adf_{}'.format(key)))
                    y_labels.append('adf_{}'.format(key))
            if y_cols:
                _write_csv(write, x_col=x, x_label='angle_deg',
                           y_cols=y_cols, y_labels=y_labels)

    if plot or savefig:
        plot_adf(res, ax=_make_axes())

        _finish_plot(savefig)

    return res


def run_density(traj, species=None, outfile='density.vtk', sigma=0.3,
                n_sigma=3.0, grid_spacing=0.1, stepsize=1, plot=False,
                savefig=None, isovalue=None, enclosed_fraction=0.5,
                verbosity=1):
    """
    Write the gaussian-broadened probability density of one species to
    a grid file, and optionally draw its isosurface.

    :param traj: A pre-loaded :class:`~samos.trajectory.Trajectory`.
    :param list species:
        The one species to accumulate the density of, as a list of one
        symbol.  None takes every atom.
    :param str outfile:
        The grid file to write, its extension naming the format.
    :param float sigma: Gaussian broadening in Angstrom.
    :param float n_sigma: Multiple of *sigma* the broadening is cut at.
    :param float grid_spacing: Grid spacing in Angstrom.
    :param int stepsize: Step size over trajectory frames.
    :param bool plot: Show the isosurface interactively.
    :param str savefig: Save the isosurface to this file.
    :param float isovalue:
        The level to draw the surface at.  None takes it from
        *enclosed_fraction*.
    :param float enclosed_fraction:
        The fraction of the summed density the surface encloses.
    :param int verbosity: 0 silences the progress printing.
    :raises ValueError: If more than one species is named.
    """
    if species is not None and len(species) != 1:
        raise ValueError(
            'samos-density writes one grid, so --species takes one '
            'symbol; got {}. Run it once per species.'.format(
                ', '.join(species)))
    res = get_gaussian_density(
        traj, element=species[0] if species else None,
        outputfile=outfile, sigma=sigma, n_sigma=n_sigma,
        density=grid_spacing, stepsize=stepsize, verbosity=verbosity)
    if plot or savefig:
        level = plot_density(
            res, isovalue=isovalue, enclosed_fraction=enclosed_fraction,
            savefig=savefig)
        if verbosity > 0:
            encloses = ('' if isovalue is not None else
                        ', which encloses {:.0%} of the density'.format(
                            enclosed_fraction))
            print('Drew the surface at {:.4E}{}'.format(level, encloses))
    return res


# Sub-command name -> one-line summary, used by the samos dispatcher.
COMMAND_SUMMARIES = (
    ('msd', 'Mean-square displacement and the diffusion coefficient.'),
    ('vaf', 'Velocity autocorrelation function and its integral.'),
    ('vdos', 'Vibrational density of states (Welch periodogram).'),
    ('rdf', 'Radial distribution function and its running integral.'),
    ('adf', 'Angular distribution function over bond triplets.'),
    ('density', 'Gaussian-broadened probability density, as a grid '
                'file.'),
    ('convert', 'Read a LAMMPS dump and write it as a trajectory.'),
)


def _frames_parser():
    """
    Build the parser holding the options every command accepts: which
    file to read, how to interpret it, what to do to it before the
    analysis, and where the output goes.

    These are the options that make sense for any set of frames,
    whether or not the frames share their atoms.  The ones that need a
    real trajectory live in :func:`_traj_parser` instead, so that a
    command which accepts a
    :class:`~samos.structurelist.StructureList` does not offer them at
    all rather than accepting them and failing later.

    Returned as a parent parser (``add_help=False``) so that every
    command parser gets one flat namespace from a single
    ``parse_args`` call.  There is therefore no ordering rule between
    these options and the command-specific ones.

    :returns: :class:`argparse.ArgumentParser` to be used as a parent.
    """
    p = ArgumentParser(add_help=False)
    p.add_argument(
        'trajectory_path',
        help='Path to the trajectory file. Its format is worked out '
             'from the file unless --format says otherwise.')
    p.add_argument(
        '--format', default='auto', metavar='NAME',
        help='How to read the file: "samos" for one written by samos, '
             '"lammps" for a dump, or any format ASE reads (extxyz, '
             'cif, traj, ...). The default, "auto", reads a samos '
             'archive or a dump where the file is one and otherwise '
             'lets ASE name the format.')
    p.add_argument(
        '--lammps-types', nargs='+', metavar='SYMBOL',
        dest='lammps_types',
        help='Read the trajectory as a LAMMPS dump file and map LAMMPS '
             'integer types to these chemical symbols in type order '
             '(e.g. Li P S for types 1 2 3). Use when the dump stores '
             'a "type" column but no "element" column.')
    p.add_argument(
        '--lammps-elements', nargs='+', metavar='SYMBOL',
        dest='lammps_elements',
        help='Read the trajectory as a LAMMPS dump file and assign '
             'chemical symbols explicitly, one per atom in atom-id order. '
             'Accepts either a formula string (e.g. Al31 or Li10GeP2S12) '
             'or a space-separated list (e.g. Al Al Al). Use when '
             'neither a "type" column with a type map nor an "element" '
             'column is available. The list is positional, so it needs '
             'a dump whose atom count does not change.')
    p.add_argument(
        '--lammps', action='store_true', default=False,
        help='Read the trajectory as a LAMMPS dump file. Use this when '
             'the dump already contains an "element" column so no element '
             'list needs to be supplied.')
    p.add_argument(
        '--lammps-input', metavar='FILE', dest='lammps_input',
        default=None,
        help='The LAMMPS input script of the run that wrote the dump. '
             'Read for the unit system and the length of an MD step, '
             'which together with the dump interval give the time '
             'between frames. A script that could have redefined '
             'either, by a jump or a second timestep command, is not '
             'used and says so.')
    p.add_argument(
        '--changing-atoms', dest='changing_atoms', default=None,
        choices=CHANGING_ATOMS_POLICIES,
        help='What to do with a file whose frames do not all hold the '
             'same atoms, either because the atom count changes or '
             'because an atom changes species. "error" refuses the '
             'file, "truncate" analyses the frames before the first '
             'that differs, and "structures" reads every frame '
             '(samos-rdf and samos-adf only, which treat every frame '
             'on its own). The default is "structures" where the '
             'analysis allows it and "error" otherwise.')
    p.add_argument(
        '--species', nargs='+', metavar='SYMBOL',
        help='Chemical symbols to analyse (default: all species).')
    p.add_argument(
        '--allow-missing-species', action='store_true',
        dest='allow_missing_species',
        help='Do not stop at a species named here that the file does '
             'not contain: analyse the rest, and write nothing at all '
             'if the file contains none of them. For a loop over '
             'trajectories of different composition.')
    p.add_argument(
        '--transform-species', metavar='SYMBOL', default=None,
        dest='transform_species',
        help='Relabel all atoms as SYMBOL before analysis.')
    p.add_argument(
        '--units', default=None, metavar='SYSTEM',
        choices=sorted(UNIT_SYSTEMS),
        help='Convert trajectory arrays to samos internal units '
             '(velocities -> A/fs, forces -> eV/A, energies -> eV). '
             'For LAMMPS dumps conversion is applied during reading; '
             'for all other formats it is applied after loading. '
             'Choices: ' + ', '.join(sorted(UNIT_SYSTEMS)) + '.')
    p.add_argument(
        '-i', '--index', type=_parse_index, default=None, metavar='SLICE',
        help='Analyse only these frames, given as a Python slice: '
             "':1000' for the first 1000, '::10' for every 10th, "
             "'500:1500:2' for every 2nd between 500 and 1500. A stride "
             'multiplies the timestep by the same factor, so time axes '
             'stay correct.')
    p.add_argument(
        '-q', '--quiet', action='store_true',
        help='Silence the progress output of the reader and the '
             'analyzer.')

    return p


def _output_parser():
    """
    Build the parent parser for the plot and the CSV, which every
    command that produces a curve accepts.  ``samos-density`` writes a
    grid file and takes none of them.

    :returns: :class:`argparse.ArgumentParser` to be used as a parent.
    """
    p = ArgumentParser(add_help=False)
    p.add_argument(
        '--write', metavar='FILE',
        help='Write results to FILE as CSV (one column per species).')
    plot_group = p.add_mutually_exclusive_group()
    plot_group.add_argument(
        '--plot', action='store_true', help='Show the plot interactively.')
    plot_group.add_argument(
        '--savefig', metavar='FILE',
        help='Save the plot to FILE instead of showing it.')
    return p


def _traj_parser():
    """
    Build the parent parser for the options that need a real
    trajectory, i.e. frames that all hold the same atoms in the same
    order.

    A timestep presumes the frames are a time series; recentering and
    deriving velocities both presume atom *i* is the same atom from one
    frame to the next.  None of that holds for an arbitrary set of
    structures, so ``samos-rdf`` does not take this parent and these
    options are not offered there at all.  Same reasoning as
    :func:`_block_parser`.

    :returns: :class:`argparse.ArgumentParser` to be used as a parent.
    """
    p = ArgumentParser(add_help=False)
    p.add_argument(
        '--timestep', type=float, default=None, metavar='FS',
        help='The time between frames in femtoseconds. Overrides what '
             'the file states and what --lammps-input or --time-file '
             'would give.')
    p.add_argument(
        '--time-file', metavar='FILE', dest='time_file', default=None,
        help='A file written beside the trajectory holding a time '
             'column, such as a LAMMPS fix ave/time table, an i-PI '
             'output file or a Quantum ESPRESSO .evp file. The frames '
             'of a dump are matched to its rows by step number; for '
             'any other format its rows are taken to be the frames.')
    p.add_argument(
        '--time-column', metavar='NAME', dest='time_column', default=None,
        help='Name or 1-based number of the time column of --time-file, '
             'for a file that does not name its columns.')
    p.add_argument(
        '--step-column', metavar='NAME', dest='step_column', default=None,
        help='Name or 1-based number of its step column.')
    p.add_argument(
        '--recenter', action='store_true',
        help='Recenter positions and velocities before analysis.')
    p.add_argument(
        '--precision', default='auto', choices=PRECISIONS,
        help='Precision to read and compute at. fp32 halves what the '
             'trajectory costs in memory and runs the correlations '
             'through single-precision FFTs; the MSD is computed at '
             'fp64 regardless and says so. auto follows the file.')
    p.add_argument(
        '--ignore-positions', action='store_true',
        help='Do not keep the positions. The VAF and the VDOS are '
             'computed from the velocities alone, so dropping the '
             'positions halves what the trajectory costs in memory; '
             'for a LAMMPS dump the columns are not read at all.')
    p.add_argument(
        '--compute-velocities', action='store_true',
        dest='compute_velocities',
        help='Compute velocities from positions using the Verlet finite-'
             'difference formula before analysis. Required for VAF and '
             'VDOS when the trajectory does not store velocities.')
    return p


def _block_parser(auto=True):
    """
    Build the parent parser for block averaging, which only the
    time-correlation commands (msd, vaf, vdos) support.  It used to be
    a global option that rdf and adf accepted and silently ignored.

    :param bool auto:
        Whether the block count may be left to the data.  The VDOS says
        False: its blocks trade frequency resolution against spread,
        which is a choice and not a measurement.
    :returns: :class:`argparse.ArgumentParser` to be used as a parent.
    """
    p = ArgumentParser(add_help=False)
    if auto:
        p.add_argument(
            '-n', '--nblocks', type=_auto_or(int, '--nblocks'),
            default='auto', metavar='N',
            help='Number of blocks to split the trajectory into. The '
                 'default, auto, uses blocks as long as the data stays '
                 'correlated.')
    else:
        p.add_argument(
            '-n', '--nblocks', type=_blocks_not_auto, default=1,
            metavar='N',
            help='Number of blocks to split the trajectory into '
                 '(default: 1).')
    return p


def _make_parser(command, description, blocks=True, trajectory=True,
                 outputs=True, auto_blocks=True):
    """
    Build the parser for one command, with the shared parents attached.

    :param str command: The command name, e.g. ``'msd'``.
    :param str description: Shown at the top of ``--help``.
    :param bool blocks: Whether the command supports ``-n/--nblocks``.
    :param bool auto_blocks:
        Whether ``-n`` may be left to the data; see :func:`_block_parser`.
    :param bool trajectory:
        Whether the command needs frames that all hold the same atoms.
        False adds no :func:`_traj_parser` options and lets the command
        read a set of unrelated structures.
    :param bool outputs:
        Whether the command plots a curve and writes a CSV of it.
    :returns: :class:`argparse.ArgumentParser`
    """
    parents = [_frames_parser()]
    if trajectory:
        parents.append(_traj_parser())
    if blocks:
        parents.append(_block_parser(auto=auto_blocks))
    if outputs:
        parents.append(_output_parser())
    return ArgumentParser(prog='samos-{}'.format(command),
                          description=description, parents=parents)


def _auto_or(cast, what):
    """
    An argparse type that takes a number or the word auto.

    :param cast: What to read a number with, ``float`` or ``int``.
    :param str what: Named in the error message.
    """
    def parse(value):
        if value == 'auto':
            return 'auto'
        try:
            return cast(value)
        except ValueError:
            raise ArgumentTypeError(
                '{} takes a number or auto, not {!r}'.format(what, value))
    parse.__name__ = '{}_or_auto'.format(cast.__name__)
    return parse


def _blocks_not_auto(value):
    """An argparse type for a block count that has no auto."""
    if value == 'auto':
        raise ArgumentTypeError(
            'the VDOS has no measurement to take the block count from: '
            'its blocks trade frequency resolution against spread. '
            'Pass a number.')
    try:
        return int(value)
    except ValueError:
        raise ArgumentTypeError(
            '--nblocks takes a number, not {!r}'.format(value))


def _add_fit_window(p, what):
    """
    Add the ``-ts``/``-te``/``--t-unit`` trio shared by msd and vaf.

    :param p: The parser to add to.
    :param str what: What the window is used for, spliced into the help.
    """
    p.add_argument(
        '-ts', '--t-start-fit', type=_auto_or(float, '--t-start-fit'),
        default='auto', metavar='T', dest='t_start_fit',
        help='Start of the {} (unit: --t-unit). The default, auto, is '
             'where the data says the window starts.'.format(what))
    p.add_argument(
        '-te', '--t-end-fit', type=_auto_or(float, '--t-end-fit'),
        default='auto', metavar='T', dest='t_end_fit',
        help='End of the {} (unit: --t-unit). The default, auto, is '
             'where the data says it ends, or as late as the blocks '
             'allow.'.format(what))
    p.add_argument(
        '--t-unit', default='ps', choices=['fs', 'ps', 'dt'],
        dest='t_unit', metavar='UNIT',
        help='Time unit for the time arguments: fs, ps, or dt '
             '(default: ps).')


def _add_stepsize(p):
    """Add the frame stride shared by every command except vdos."""
    p.add_argument(
        '-s', '--stepsize', type=int, default=1, metavar='N',
        help='Step size over trajectory frames (default: 1).')


def _add_angular_momentum(p):
    """Add the angular-momentum removal flag shared by vaf and vdos."""
    p.add_argument(
        '-a', '--remove-angular-momentum', action='store_true',
        dest='remove_angular_momentum',
        help='Remove the rotation of the whole system from the '
             'velocities. For an isolated molecule or cluster: a '
             'periodic cell holds its orientation fixed and has no '
             'such rotation.')


def _parser_msd():
    p = _make_parser('msd', 'Calculate and optionally plot the MSD.')
    _add_stepsize(p)
    _add_fit_window(p, 'linear-fit window')
    return p


def _parser_vaf():
    p = _make_parser(
        'vaf', 'Calculate the VAF and its integral (diff. coefficient).')
    _add_stepsize(p)
    _add_fit_window(p, 'integral-averaging window')
    p.add_argument(
        '--t-end', type=_auto_or(float, '--t-end'), default=None,
        metavar='T', dest='t_end',
        help='Maximum lag time of the VAF (unit: --t-unit; '
             'default: t-end-fit).')
    p.add_argument(
        '--integration', default='trapezoid', metavar='METHOD',
        choices=['trapezoid', 'simpson'],
        help='Integration method: trapezoid (default) or simpson.')
    _add_angular_momentum(p)
    return p


def _parser_vdos():
    p = _make_parser(
        'vdos',
        'Calculate the VDOS via a Welch periodogram of atomic velocities.',
        auto_blocks=False)
    p.add_argument(
        '-sm', '--smoothing', type=int, default=1, metavar='N',
        help='Smoothing kernel width in frequency bins '
             '(default: 1, no smoothing).')
    _add_angular_momentum(p)
    return p


def _parser_rdf():
    # trajectory=False: the RDF is worked out one frame at a time, so
    # it reads a set of unrelated structures as happily as a trajectory
    # and has no use for a timestep, recentering or derived velocities.
    p = _make_parser('rdf', 'Calculate the RDF and its running integral.',
                     blocks=False, trajectory=False)
    _add_stepsize(p)
    p.add_argument(
        '-r', '--radius', type=float, default=5.0, metavar='A',
        help='Maximum radius of the RDF in Angstrom (default: 5.0).')
    p.add_argument(
        '-b', '--bins', type=int, default=100, metavar='N',
        help='Number of histogram bins (default: 100).')
    # --species and --species-pairs are mutually exclusive; the check is
    # in run_rdf because --species comes from the shared parent parser.
    p.add_argument(
        '--species-pairs', nargs='+', metavar='A-B', dest='species_pairs',
        help='Species pairs to compute, e.g. Li-O O-O. '
             'Mutually exclusive with --species.')
    p.add_argument(
        '--no-int', action='store_true', dest='no_int',
        help='Suppress the running integral from the plot.')
    p.add_argument(
        '--method', default='auto', choices=['auto', 'ortho', 'skew'],
        help='Pair-finding algorithm. auto (default) uses the faster '
             'ortho one wherever the cell is orthorhombic; ortho '
             'demands it; skew forces the slower exact-for-any-cell '
             'one, which is useful as a check on ortho.')
    return p


def _parser_adf():
    p = _make_parser(
        'adf',
        'Calculate the ADF for bond triplets A-B-C (B is the center atom).',
        blocks=False, trajectory=False)
    _add_stepsize(p)
    p.add_argument(
        '-b', '--bins', type=int, default=180, metavar='N',
        help='Number of angle bins over [0, 180] degrees (default: 180).')
    p.add_argument(
        '--static-bonds', action='store_true', dest='static_bonds',
        help='When using --bonds cutoffs, detect topology once from the '
             'first frame and reuse it for all frames (default: detect '
             'per frame).')

    bond_src = p.add_mutually_exclusive_group(required=True)
    bond_src.add_argument(
        '-r', '--radius', type=float, metavar='A',
        help='Global neighbor cutoff in Angstrom: all pairs within this '
             'distance are treated as bonded.  Applied to every species '
             'pair present in the trajectory.')
    bond_src.add_argument(
        '--bonds', nargs='+', metavar='SPEC:RMIN:RMAX',
        help='Per-bond distance cutoffs for neighbor detection.  Each '
             'token has the form SPEC:RMIN:RMAX in Angstrom, e.g. '
             'Si-O:1.4:2.0 Al-O:1.6:2.2.')
    bond_src.add_argument(
        '--bonds-file', metavar='FILE', dest='bonds_file',
        help='LAMMPS data file containing a Bonds section with explicit '
             'bond topology.')

    triplet_sel = p.add_mutually_exclusive_group()
    triplet_sel.add_argument(
        '--centers', nargs='+', metavar='SYMBOL',
        help='Center species for the ADF.  Computes all (*,center,*) '
             'triplets.  Mutually exclusive with --species-triplets.')
    triplet_sel.add_argument(
        '--species-triplets', nargs='+', metavar='A-B-C',
        dest='species_triplets',
        help='Explicit triplets to compute, center in the middle, '
             'separated by dashes (e.g. O-Si-O O-Al-O).  '
             'Mutually exclusive with --centers.')
    return p


def _parser_density():
    # outputs=False: the result is a grid, so there is no curve and no
    # CSV to write; --plot and --savefig are added below.
    # trajectory=False:
    # a density needs no timestep, no derived velocities and no
    # recentering, but it does need every frame to hold the same atoms,
    # which _prepare_frames is told below.
    p = _make_parser(
        'density',
        'Calculate the gaussian-broadened probability density of a '
        'species and write it as a grid file.',
        blocks=False, trajectory=False, outputs=False)
    _add_stepsize(p)
    p.add_argument(
        '-o', '--outfile', default='density.vtk', metavar='FILE',
        help='The grid file to write (default: density.vtk). The '
             'extension names the format, one of {}; a name without '
             'one is given {}. A ".vtk" grid is written with the atoms '
             'beside it, in a second file with "-atoms" added to the '
             'name.'.format(
                 ', '.join(sorted(GRID_WRITERS)),
                 DEFAULT_GRID_EXTENSION))
    p.add_argument(
        '--sigma', type=float, default=0.3, metavar='A',
        help='Gaussian broadening of each atom in Angstrom '
             '(default: 0.3).')
    p.add_argument(
        '--n-sigma', type=float, default=3.0, metavar='N',
        dest='n_sigma',
        help='Multiple of --sigma at which the broadening is cut off '
             '(default: 3.0).')
    p.add_argument(
        '--grid-spacing', type=float, default=0.1, metavar='A',
        dest='grid_spacing',
        help='Grid spacing in Angstrom (default: 0.1). A finer grid '
             'costs memory as its cube.')
    plot_group = p.add_mutually_exclusive_group()
    plot_group.add_argument(
        '--plot', action='store_true',
        help='Show the isosurface interactively (needs pyvista).')
    plot_group.add_argument(
        '--savefig', metavar='FILE',
        help='Save the isosurface to FILE instead of showing it '
             '(needs pyvista).')
    level_group = p.add_mutually_exclusive_group()
    level_group.add_argument(
        '--enclosed-fraction', type=float, default=0.5, metavar='F',
        dest='enclosed_fraction',
        help='Draw the surface at the level enclosing this fraction of '
             'the density (default: 0.5).')
    level_group.add_argument(
        '--isovalue', type=float, metavar='V',
        help='Draw the surface at this level, in place of '
             '--enclosed-fraction.')
    return p


class NoSpeciesLeft(Exception):
    """
    Raised when every species asked for is absent from the file and
    ``--allow-missing-species`` says to carry on anyway.  The command
    writes nothing and exits 0, so a shell loop over many trajectories
    goes on to the next one.
    """


# Exception types a command raises on purpose, whose message is
# written to be read.  ValueError covers TimestepConflict and
# ChangingAtomsInDump; OSError covers a file that is missing and the
# parse errors of the ASE readers.
_USER_ERRORS = (InputError, ValueError, TypeError, KeyError, OSError,
                UnknownFileTypeError)


def _error_message(exc):
    """The message of *exc*, without the quotes a KeyError adds."""
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    return str(exc)


def _reports_errors(main):
    """
    Report what an entry point raises on purpose as the message alone
    and exit status 2, end quietly when there is nothing left to
    analyse, and keep the traceback for everything else.
    """
    prog = main.__name__.replace('main_', 'samos-')

    @wraps(main)
    def wrapper(argv=None):
        try:
            return main(argv)
        except NoSpeciesLeft as exc:
            print(exc)
            return 0
        except _USER_ERRORS as exc:
            sys.stderr.write('{}: error: {}\n'.format(
                prog, _error_message(exc)))
            return 2
        except Exception:
            sys.stderr.write(
                '{}: serious error. If you suspect a bug, please '
                'report it on\n'
                'https://github.com/lekah/samos/issues\n'
                'together with arguments and input files.\n'.format(prog))
            traceback.print_exc()
            return 1
    return wrapper


# Number of species in a dash-separated token -> what it must read
# like, for the error message.
_TOKEN_FORMS = {
    2: ('Pair', 'A-B', 'Li-O'),
    3: ('Triplet', 'A-B-C with the center species in the middle',
        'O-Si-O'),
}


def _dash_parts(token, nparts):
    """
    The species named in a dash-separated *token*.

    :param int nparts: How many of them there must be.  One means the
        token is a single symbol and is returned as it stands.
    :returns: List of chemical symbols.
    """
    if nparts == 1:
        return [token]
    parts = token.split('-')
    if len(parts) != nparts:
        name, form, example = _TOKEN_FORMS[nparts]
        raise ValueError("{} must be {} (e.g. {}), got '{}'.".format(
            name, form, example, token))
    return parts


# Flag -> its namespace attribute, the species per token, and whether
# the token carries cutoffs after a colon.
_SPECIES_FLAGS = (
    ('--species', 'species', 1, False),
    ('--species-pairs', 'species_pairs', 2, False),
    ('--centers', 'centers', 1, False),
    ('--species-triplets', 'species_triplets', 3, False),
    ('--bonds', 'bonds', 2, True),
)


def _check_species(frames, args):
    """
    Refuse a species named on the command line that the frames do not
    contain, or drop it under ``--allow-missing-species``.

    Must run after any relabelling, so that it sees the species the
    analysis will see.  A token naming several species, such as a pair
    or a triplet, is dropped whole.

    :param frames:
        :class:`~samos.structurelist.StructureList` or
        :class:`~samos.trajectory.Trajectory` that was read.
    :param args: The parsed :class:`argparse.Namespace`.  The species
        flags are rewritten on it with what is left.
    :raises ValueError: A species is missing and may not be dropped.
    :raises NoSpeciesLeft: A flag is left with nothing to analyse.
    """
    present = set(frames.get_species())
    allow = getattr(args, 'allow_missing_species', False)
    for flag, attr, nparts, cutoffs in _SPECIES_FLAGS:
        tokens = getattr(args, attr, None)
        if not tokens:
            continue
        kept, dropped = [], []
        for token in tokens:
            spec = token.split(':')[0] if cutoffs else token
            if set(_dash_parts(spec, nparts)) <= present:
                kept.append(token)
            else:
                dropped.append(token)
        if not dropped:
            continue
        contained = ', '.join(sorted(present))
        if not allow:
            raise ValueError(
                '{} names {}, which this trajectory does not contain. '
                'It contains {}. Pass --allow-missing-species to allow '
                'missing species.'.format(
                    flag, ', '.join(dropped), contained))
        if not kept:
            raise NoSpeciesLeft(
                'Nothing to analyse: {} names {}, and this trajectory '
                'contains only {}.'.format(
                    flag, ', '.join(dropped), contained))
        print('Dropping {} from {}, which this trajectory does not '
              'contain: it contains {}.'.format(
                  ', '.join(dropped), flag, contained))
        setattr(args, attr, kept)


def _prepare_frames(args, allow_structures=True):
    """
    Load the frames named on the command line and apply the
    preprocessing that works on any set of them.

    Used by commands whose parser omits :func:`_traj_parser`, so this
    must not read options that parser defines.

    :param args: The parsed :class:`argparse.Namespace`.
    :param bool allow_structures:
        Whether a file whose frames differ in their atoms is acceptable.
        False is what :func:`_prepare` passes, so that the
        time-correlation commands still refuse such a file.
    :returns:
        :class:`~samos.trajectory.Trajectory`, or a
        :class:`~samos.structurelist.StructureList` when the file holds
        frames that differ in their atoms and *allow_structures*.
    """
    lammps_elements = (
        _expand_elements(args.lammps_elements)
        if args.lammps_elements is not None else None
    )
    frames = load_trajectory(args.trajectory_path,
                             timestep=getattr(args, 'timestep', None),
                             lammps_types=args.lammps_types,
                             lammps_elements=lammps_elements,
                             lammps=args.lammps,
                             units=args.units,
                             allow_structures=allow_structures,
                             changing_atoms=args.changing_atoms,
                             precision=getattr(args, 'precision',
                                               'auto'),
                             ignore_positions=getattr(
                                 args, 'ignore_positions', False),
                             lammps_input=args.lammps_input,
                             time_file=getattr(args, 'time_file', None),
                             time_column=getattr(args, 'time_column',
                                                 None),
                             step_column=getattr(args, 'step_column',
                                                 None),
                             quiet=args.quiet,
                             file_format=args.format)

    if args.index is not None:
        frames = frames.slice_steps(args.index)

    if args.transform_species:
        frames.transform_species(args.transform_species)

    _check_species(frames, args)

    return frames


def _prepare(args):
    """
    As :func:`_prepare_frames`, plus the preprocessing that needs every
    frame to hold the same atoms.

    :param args: The parsed :class:`argparse.Namespace`.
    :returns: :class:`~samos.trajectory.Trajectory`
    """
    if args.index is not None:
        stride = abs(args.index.step or 1)
        if stride > 1 and args.compute_velocities:
            print(
                'Warning: --index keeps every {}th frame, so '
                '--compute-velocities differences positions across that '
                'wider spacing. The velocities are correct for the '
                'sliced trajectory but a coarser estimate than those '
                'from every frame.'.format(stride))

    traj = _prepare_frames(args, allow_structures=False)

    if not traj.has_positions:
        asked = [flag for flag, value in
                 (('--recenter', args.recenter),
                  ('--compute-velocities', args.compute_velocities))
                 if value]
        if asked:
            raise ValueError(
                '{} needs the positions, which this trajectory does '
                'not hold.'.format(' and '.join(asked)))

    if args.recenter:
        traj.recenter()

    if args.compute_velocities:
        traj.calculate_velocities_from_positions()

    _report_rigid_body_motion(traj, args)

    return traj


def _report_rigid_body_motion(traj, args):
    """
    Say how much of the kinetic energy sits in the rigid translation
    and rotation modes, and warn when either holds more than twice
    what equipartition gives it.  Nothing is said under ``--quiet``.

    :param traj: The :class:`~samos.trajectory.Trajectory` the
        analysis will see, after any recentering.
    :param args: The parsed :class:`argparse.Namespace`.
    """
    if args.quiet or 'velocities' not in traj.get_arraynames():
        return
    translation, rotation = traj.get_rigid_body_motion()
    thermal = 1.0 / traj.nat
    for motion, share, flag, handled in (
            ('translation', translation, '--recenter', args.recenter),
            ('rotation', rotation, '--remove-angular-momentum',
             getattr(args, 'remove_angular_momentum', False))):
        if share is None:
            continue
        print('Rigid-body {}: {:.2%} of the kinetic energy are in the '
              'rigid {} modes (expected {:.2%} at equipartition).'.format(
                  motion, share, motion, thermal))
        if not handled and share > 2 * thermal:
            print('Warning: {:.2%} of the kinetic energy is in the '
                  'rigid {} modes, more than twice the {:.2%} expected. '
                  'Pass {} to take it out.'.format(
                      share, motion, thermal, flag))


def _output_kwargs(args):
    """The species/output options every run_* function takes."""
    return dict(species=args.species, plot=args.plot,
                savefig=args.savefig, write=args.write,
                verbosity=0 if args.quiet else 1)


@_reports_errors
def main_msd(argv=None):
    """Entry point of the ``samos-msd`` command."""
    parser = _parser_msd()
    args = parser.parse_args(argv)
    if args.ignore_positions:
        parser.error(
            '--ignore-positions cannot be used with samos-msd, which '
            'is computed from the positions.')
    run_msd(_prepare(args), stepsize=args.stepsize, nblocks=args.nblocks,
            t_start_fit=args.t_start_fit, t_end_fit=args.t_end_fit,
            t_unit=args.t_unit, precision=args.precision,
            **_output_kwargs(args))


@_reports_errors
def main_vaf(argv=None):
    """Entry point of the ``samos-vaf`` command."""
    args = _parser_vaf().parse_args(argv)
    run_vaf(_prepare(args), stepsize=args.stepsize, nblocks=args.nblocks,
            t_start_fit=args.t_start_fit, t_end_fit=args.t_end_fit,
            t_end=args.t_end, t_unit=args.t_unit,
            integration=args.integration,
            remove_angular_momentum=args.remove_angular_momentum,
            precision=args.precision, **_output_kwargs(args))


@_reports_errors
def main_vdos(argv=None):
    """Entry point of the ``samos-vdos`` command."""
    args = _parser_vdos().parse_args(argv)
    run_vdos(_prepare(args), nblocks=args.nblocks, smoothing=args.smoothing,
             remove_angular_momentum=args.remove_angular_momentum,
             precision=args.precision, **_output_kwargs(args))


@_reports_errors
def main_rdf(argv=None):
    """Entry point of the ``samos-rdf`` command."""
    args = _parser_rdf().parse_args(argv)
    run_rdf(_prepare_frames(args), stepsize=args.stepsize,
            species_pairs=args.species_pairs, radius=args.radius,
            bins=args.bins, no_int=args.no_int, method=args.method,
            **_output_kwargs(args))


@_reports_errors
def main_adf(argv=None):
    """Entry point of the ``samos-adf`` command."""
    args = _parser_adf().parse_args(argv)
    run_adf(_prepare_frames(args), stepsize=args.stepsize,
            centers=args.centers,
            species_triplets=args.species_triplets, bonds=args.bonds,
            bonds_file=args.bonds_file, radius=args.radius,
            static_bonds=args.static_bonds, bins=args.bins,
            **_output_kwargs(args))


@_reports_errors
def main_density(argv=None):
    """Entry point of the ``samos-density`` command."""
    parser = _parser_density()
    args = parser.parse_args(argv)
    # Checked before the file is read: there is no point loading a
    # trajectory to refuse it over the command line.
    if args.species is not None and len(args.species) != 1:
        parser.error(
            '--species takes one symbol here, since one run writes one '
            'grid; got {}. Run samos-density once per species.'.format(
                ', '.join(args.species)))
    run_density(_prepare_frames(args, allow_structures=False),
                species=args.species, outfile=args.outfile,
                sigma=args.sigma, n_sigma=args.n_sigma,
                grid_spacing=args.grid_spacing, stepsize=args.stepsize,
                plot=args.plot, savefig=args.savefig,
                isovalue=args.isovalue,
                enclosed_fraction=args.enclosed_fraction,
                verbosity=0 if args.quiet else 1)


@_reports_errors
def main_convert(argv=None):
    """
    Entry point of the ``samos-convert`` command, which is
    :func:`samos.io.lammps.main` with its return value dropped: a
    console script that returns a trajectory would exit 1 and print
    its repr.
    """
    convert_lammps_dump(argv)


MAINS = {
    'msd': main_msd,
    'vaf': main_vaf,
    'vdos': main_vdos,
    'rdf': main_rdf,
    'adf': main_adf,
    'density': main_density,
    'convert': main_convert,
}


def _usage(stream):
    """Write the dispatcher's command listing to *stream*."""
    stream.write(
        'usage: samos COMMAND [options]\n\n'
        'Every command is also installed as a standalone executable, so\n'
        '"samos msd ..." and "samos-msd ..." are the same thing.\n\n'
        'Commands:\n')
    for name, summary in COMMAND_SUMMARIES:
        stream.write('  {:<9}{}\n'.format(name, summary))
    stream.write(
        "\nRun 'samos COMMAND --help' for the options of one command.\n")


def main(argv=None):
    """
    Entry point of the ``samos`` command, which dispatches on its first
    argument and passes everything after it through unchanged.  The
    command name is always ``argv[0]``, so no option can be mistaken
    for it and no option needs to precede it.

    :param list argv: Argument list, defaults to ``sys.argv[1:]``.
    :returns: The process exit status.
    """
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        _usage(sys.stderr)
        return 2
    command = argv[0]
    if command in ('-h', '--help'):
        _usage(sys.stdout)
        return 0
    if command not in MAINS:
        sys.stderr.write(
            "samos: error: unknown command '{}' (choose from {})\n".format(
                command, ', '.join(name for name, _ in COMMAND_SUMMARIES)))
        return 2
    return MAINS[command](argv[1:])


if __name__ == '__main__':
    sys.exit(main())
