# -*- coding: utf-8 -*-
"""
The time between frames, for a trajectory whose file does not say.

A dump states how many MD steps lie between frames, so each source
only has to supply femtoseconds per step.  Several sources may speak
at once -- the optional dump headers, a LAMMPS input script, a
companion file with a time column -- and this module is where they are
weighed against each other, so every reader decides the same way.
"""

import numpy as np


class TimestepConflict(ValueError):
    """
    Two sources of the timestep disagree.

    A :class:`ValueError`, so a caller that only needs to know the file
    could not be read needs no import of its own.
    """


#: How far two sources may differ and still count as agreeing.  A time
#: column is written to a few decimals, so this cannot be exact.
AGREEMENT_RTOL = 1e-4


def even_spacing(values, rtol=1e-6):
    """
    The common difference of *values*.

    :param values: Sequence of numbers.
    :param float rtol: How far a difference may stray from the first.
    :returns: The difference, or None if there are fewer than two
        values or they are not evenly spaced.
    """
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return None
    diffs = np.diff(values)
    first = diffs[0]
    if first == 0.0:
        return None
    if np.any(np.abs(diffs - first) > rtol * abs(first)):
        return None
    return float(first)


def resolve_timestep_fs(candidates, quiet=False):
    """
    Settle on one timestep from what the sources offer.

    :param candidates: Pairs of a source description and a value in
        femtoseconds.  A value of None is dropped, so a caller can
        offer a source that had nothing to say.
    :param bool quiet: Do not print which source was taken.
    :returns: The timestep in femtoseconds, or None if no source
        offered one.
    :raises TimestepConflict: If two sources differ.
    """
    offered = [(source, float(value)) for source, value in candidates
               if value is not None]
    if not offered:
        return None
    source, value = offered[0]
    for other_source, other in offered[1:]:
        if abs(other - value) > AGREEMENT_RTOL * abs(value):
            raise TimestepConflict(
                'The timestep is given twice and the two do not agree: '
                '{}. Pass --timestep to say which is right.'.format(
                    ', '.join('{} gives {:g} fs'.format(name, val)
                              for name, val in offered)))
    if not quiet:
        print('Timestep: {:g} fs between frames, from {}.'.format(
            value, source))
    return value


def times_from_atoms_info(atoms_list, key='time'):
    """
    The ``time`` entry of every frame of an ASE trajectory.

    extxyz has no timestep convention.  A ``time=`` entry on the
    comment line is the nearest thing to one, and ASE carries it into
    ``atoms.info``.  It states no unit, so it is read as femtoseconds.

    :returns: One float per frame, or None if a frame has no entry.
    """
    times = []
    for atoms in atoms_list:
        if key not in atoms.info:
            return None
        try:
            times.append(float(atoms.info[key]))
        except (TypeError, ValueError):
            return None
    return times
