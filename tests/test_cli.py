# -*- coding: utf-8 -*-
"""
Tests for samos.cli, the command-line interface.

Every analysis is its own command built from a single parser, so these
tests cover both that options are accepted in any order and that each
command runs end to end and writes the CSV it promises.
"""

import contextlib
import io
import os
import sys
import tempfile
import unittest
import warnings

import numpy as np
from argparse import ArgumentTypeError
from ase import Atoms
from ase.io import write as ase_write

import matplotlib
matplotlib.use('Agg')

from samos import cli  # noqa: E402


@contextlib.contextmanager
def _silence_argparse():
    """Discard the usage/error text argparse writes when it rejects
    input or prints --help, so the tests below that deliberately
    exercise those paths don't flood the console with output that is
    expected, not a sign of anything wrong."""
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        yield


def _write_extxyz(path, nstep=120, seed=0, velocities=False):
    """
    Write a small diffusive Li4O4 trajectory to *path*.

    The CLI reads from disk, so the fixture has to be a real file
    rather than an in-memory Trajectory.  Positions are a random walk
    so that the MSD is monotonic and the fit windows below are not
    degenerate.

    :param bool velocities: Also write a ``velocities`` column, which
        ASE hands over as a plain array.
    """
    rng = np.random.default_rng(seed)
    cell = np.eye(3) * 10.0
    start = rng.random((8, 3)) * 10.0
    walk = start + np.cumsum(
        rng.normal(scale=0.05, size=(nstep, 8, 3)), axis=0)
    images = []
    for positions in walk:
        atoms = Atoms('Li4O4', cell=cell, pbc=True)
        atoms.set_positions(positions)
        if velocities:
            atoms.set_array('velocities',
                            rng.normal(scale=0.01, size=(8, 3)))
        images.append(atoms)
    ase_write(path, images, format='extxyz')


class CLITestCase(unittest.TestCase):
    """Base class providing a trajectory file in a temporary directory."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = self._tmp.name
        self.traj_path = os.path.join(self.tmpdir, 'traj.extxyz')
        _write_extxyz(self.traj_path)

    def tearDown(self):
        self._tmp.cleanup()

    def out(self, name):
        """Path to an output file inside the temporary directory."""
        return os.path.join(self.tmpdir, name)

    def assert_csv(self, path, header, min_rows=2):
        """Assert that *path* is a CSV with *header* and some data."""
        self.assertTrue(os.path.exists(path), '{} not written'.format(path))
        with open(path) as f:
            lines = f.read().splitlines()
        self.assertEqual(lines[0], header)
        self.assertGreaterEqual(len(lines) - 1, min_rows)


class TestOptionOrder(CLITestCase):
    """
    Each command has one parser, so an option may appear anywhere after
    the trajectory path.  The sub-command parser this replaced forced
    every shared option to precede the command name, and accepted the
    same short flag with a different meaning on either side of it.
    """

    def test_order_does_not_matter(self):
        parser = cli._parser_msd()
        orders = (
            [self.traj_path, '-n', '3', '-s', '2', '--t-unit', 'fs'],
            [self.traj_path, '--t-unit', 'fs', '-n', '3', '-s', '2'],
            ['-n', '3', self.traj_path, '--t-unit', 'fs', '-s', '2'],
            ['-n', '3', '-s', '2', '--t-unit', 'fs', self.traj_path],
        )
        namespaces = [vars(parser.parse_args(a)) for a in orders]
        for other in namespaces[1:]:
            self.assertEqual(namespaces[0], other)

    def test_list_option_must_not_precede_the_path(self):
        """
        The one ordering rule left: a list-valued option immediately
        before the trajectory path swallows it, because argparse cannot
        tell where an nargs='+' list ends and a positional begins.
        Writing the path first -- the natural order -- always works.
        """
        parser = cli._parser_rdf()
        args = parser.parse_args([self.traj_path, '--species', 'Li', 'O'])
        self.assertEqual(args.species, ['Li', 'O'])
        self.assertEqual(args.trajectory_path, self.traj_path)
        with _silence_argparse(), self.assertRaises(SystemExit):
            parser.parse_args(['--species', 'Li', 'O', self.traj_path])


class TestFlags(CLITestCase):
    """The short flags that used to collide across parsers."""

    def test_n_is_nblocks(self):
        # -n used to mean OpenMP threads in the old single-command
        # CLI; it is always --nblocks now.
        args = cli._parser_msd().parse_args([self.traj_path, '-n', '7'])
        self.assertEqual(args.nblocks, 7)

    def test_rdf_method_defaults_to_auto(self):
        args = cli._parser_rdf().parse_args([self.traj_path])
        self.assertEqual(args.method, 'auto')
        for choice in ('auto', 'ortho', 'skew'):
            args = cli._parser_rdf().parse_args(
                [self.traj_path, '--method', choice])
            self.assertEqual(args.method, choice)
        with _silence_argparse(), self.assertRaises(SystemExit):
            cli._parser_rdf().parse_args([self.traj_path, '--method', 'fast'])

    def test_b_is_bins(self):
        rdf = cli._parser_rdf().parse_args([self.traj_path, '-b', '33'])
        self.assertEqual(rdf.bins, 33)
        adf = cli._parser_adf().parse_args(
            [self.traj_path, '-r', '3', '-b', '44'])
        self.assertEqual(adf.bins, 44)

    def test_integration_has_no_short_flag(self):
        # -i is reserved for the trajectory slice option.
        with _silence_argparse(), self.assertRaises(SystemExit):
            cli._parser_vaf().parse_args([self.traj_path, '-i', 'simpson'])
        args = cli._parser_vaf().parse_args(
            [self.traj_path, '--integration', 'simpson'])
        self.assertEqual(args.integration, 'simpson')

    def test_only_correlation_commands_take_nblocks(self):
        for parser in (cli._parser_msd(), cli._parser_vaf()):
            self.assertEqual(
                parser.parse_args([self.traj_path]).nblocks, 'auto')
        self.assertEqual(
            cli._parser_vdos().parse_args([self.traj_path]).nblocks, 1)
        # Blocking is meaningless for rdf and adf, which used to accept
        # --nblocks as a global option and silently ignore it.
        for parser in (cli._parser_rdf(), cli._parser_adf()):
            with _silence_argparse(), self.assertRaises(SystemExit):
                parser.parse_args([self.traj_path, '-r', '3', '-n', '2'])


class TestDispatcher(CLITestCase):
    """The samos command, which dispatches on its first argument."""

    def test_no_arguments_is_an_error(self):
        with _silence_argparse():
            self.assertEqual(cli.main([]), 2)

    def test_help_succeeds(self):
        with _silence_argparse():
            self.assertEqual(cli.main(['--help']), 0)

    def test_unknown_command_is_an_error(self):
        with _silence_argparse():
            self.assertEqual(cli.main(['msdd']), 2)

    def test_every_listed_command_is_dispatchable(self):
        listed = [name for name, _ in cli.COMMAND_SUMMARIES]
        self.assertEqual(sorted(listed), sorted(cli.MAINS))

    def test_dispatch_equals_direct_call(self):
        common = ['-r', '4', '-b', '20', '-q']
        cli.main(['rdf', self.traj_path, '--write', self.out('a.csv')]
                 + common)
        cli.main_rdf([self.traj_path, '--write', self.out('b.csv')] + common)
        with open(self.out('a.csv')) as f:
            a = f.read()
        with open(self.out('b.csv')) as f:
            b = f.read()
        self.assertEqual(a, b)


class TestCommands(CLITestCase):
    """Each command end to end, from argv to the written CSV."""

    def test_msd(self):
        cli.main_msd([self.traj_path, '--timestep', '1', '-n', '2',
                      '--t-unit', 'dt', '-ts', '5', '-te', '20', '-q',
                      '--write', self.out('msd.csv')])
        self.assert_csv(self.out('msd.csv'), 't_fs,msd_Li_A2,msd_O_A2')

    def test_vaf(self):
        cli.main_vaf([self.traj_path, '--timestep', '1',
                      '--compute-velocities', '--t-unit', 'dt',
                      '-ts', '5', '-te', '20', '-q',
                      '--write', self.out('vaf.csv')])
        self.assert_csv(self.out('vaf.csv'),
                        't_fs,vaf_Li_A2fs-2,vaf_O_A2fs-2')

    def test_vdos(self):
        cli.main_vdos([self.traj_path, '--timestep', '1',
                       '--compute-velocities', '-sm', '3', '-q',
                       '--write', self.out('vdos.csv')])
        self.assert_csv(self.out('vdos.csv'),
                        'frequency_THz,vdos_Li,vdos_O')

    def test_rdf(self):
        cli.main_rdf([self.traj_path, '-r', '4',
                      '-b', '20', '--species-pairs', 'Li-O', '-q',
                      '--write', self.out('rdf.csv')])
        self.assert_csv(self.out('rdf.csv'),
                        'radius_A,rdf_Li_O,pairdens_Li_O_A-3,int_Li_O')

    def test_rdf_method_reaches_the_analyzer(self):
        """The two algorithms agree, so the same CSV must come out
        whichever one the flag selects."""
        for choice in ('ortho', 'skew'):
            cli.main_rdf([self.traj_path, '-r', '4',
                          '-b', '20', '--species-pairs', 'Li-O', '-q',
                          '--method', choice,
                          '--write', self.out(choice + '.csv')])
        with open(self.out('ortho.csv')) as f:
            ortho = f.read()
        with open(self.out('skew.csv')) as f:
            self.assertEqual(ortho, f.read())

    def test_adf(self):
        cli.main_adf([self.traj_path, '-r', '3',
                      '-b', '20', '--species-triplets', 'O-Li-O', '-q',
                      '--write', self.out('adf.csv')])
        self.assert_csv(self.out('adf.csv'), 'angle_deg,adf_O_Li_O')

    def test_savefig(self):
        # The plotting path is otherwise untouched by --write.
        cli.main_msd([self.traj_path, '--timestep', '1', '--t-unit', 'dt',
                      '-ts', '5', '-te', '20', '-q',
                      '--savefig', self.out('msd.png')])
        self.assertTrue(os.path.exists(self.out('msd.png')))

    def test_rdf_rejects_species_and_species_pairs(self):
        # --species comes from the shared parser and --species-pairs from
        # the rdf parser, so argparse cannot enforce this for us.
        with self.assertRaises(ValueError):
            cli.main_rdf.__wrapped__(
                [self.traj_path, '-r', '4', '-q',
                 '--species', 'Li', '--species-pairs', 'Li-O'])


class TestIndex(CLITestCase):
    """The -i/--index option and the slice parsing behind it."""

    def test_valid_slices(self):
        cases = {
            ':': slice(None, None, None),
            '::10': slice(None, None, 10),
            ':1000': slice(None, 1000, None),
            '100:': slice(100, None, None),
            '100:500': slice(100, 500, None),
            '500:1500:2': slice(500, 1500, 2),
            '-1000:': slice(-1000, None, None),
            ' 10 : 20 ': slice(10, 20, None),
        }
        for text, expected in cases.items():
            self.assertEqual(cli._parse_index(text), expected, text)

    def test_rejected_slices(self):
        # A bare frame number is refused rather than silently reducing
        # the trajectory to a single frame.
        for text in ('5', '1:2:3:4', 'a:b', '::0', '1.5:3'):
            with self.assertRaises(ArgumentTypeError, msg=text):
                cli._parse_index(text)

    def test_parser_converts_the_slice(self):
        args = cli._parser_rdf().parse_args(
            [self.traj_path, '-i', '10:90:2'])
        self.assertEqual(args.index, slice(10, 90, 2))
        self.assertIsNone(
            cli._parser_rdf().parse_args([self.traj_path]).index)

    def test_stride_widens_the_written_time_axis(self):
        # 120 frames at 1 fs; every second frame is 2 fs apart.
        for index, spacing, name in ((None, 1.0, 'full.csv'),
                                     ('::2', 2.0, 'strided.csv')):
            argv = [self.traj_path, '--timestep', '1', '--t-unit', 'dt',
                    '-ts', '5', '-te', '20', '-n', '1', '-q',
                    '--write', self.out(name)]
            if index is not None:
                argv += ['-i', index]
            cli.main_msd(argv)
            t = np.loadtxt(self.out(name), delimiter=',', skiprows=1)[:, 0]
            self.assertAlmostEqual(t[1] - t[0], spacing)

    def test_slice_changes_the_result(self):
        # Averaging over a third of the frames gives a different RDF;
        # identical output would mean --index never reached the analysis.
        common = ['-r', '4', '-b', '20', '-q',
                  '--species-pairs', 'Li-O']
        cli.main_rdf([self.traj_path] + common
                     + ['--write', self.out('all.csv')])
        cli.main_rdf([self.traj_path, '-i', '0:40'] + common
                     + ['--write', self.out('part.csv')])
        full = np.loadtxt(self.out('all.csv'), delimiter=',', skiprows=1)
        part = np.loadtxt(self.out('part.csv'), delimiter=',', skiprows=1)
        np.testing.assert_allclose(full[:, 0], part[:, 0])
        self.assertFalse(np.allclose(full[:, 1], part[:, 1]))

    def test_warns_when_striding_and_deriving_velocities(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main_vdos([self.traj_path, '--timestep', '1',
                           '--compute-velocities', '-i', '::3', '-q',
                           '--write', self.out('vdos.csv')])
        self.assertIn('Warning', buf.getvalue())
        self.assertIn('every 3th frame', buf.getvalue())

    def test_no_warning_without_a_stride(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main_vdos([self.traj_path, '--timestep', '1',
                           '--compute-velocities', '-i', '0:100', '-q',
                           '--write', self.out('vdos.csv')])
        self.assertNotIn('Warning', buf.getvalue())


def _write_mixed_extxyz(path, seed=101):
    """
    Write three structures that differ in atom count and species.

    Not a trajectory by any reading: there is no correspondence between
    the atoms of one frame and the next.
    """
    rng = np.random.default_rng(seed)
    images = []
    for symbols, edge in (('Si8O16', 11.0), ('Si12O24', 13.0),
                          ('Al6O9', 10.0)):
        atoms = Atoms(symbols, cell=np.eye(3) * edge, pbc=True)
        atoms.set_positions(rng.random((len(atoms), 3)) * edge)
        images.append(atoms)
    ase_write(path, images, format='extxyz')


class TestMixedStructures(CLITestCase):
    """
    samos-rdf treats every frame on its own, so it reads a file whose
    frames hold different atoms.  The commands that follow an atom
    through time cannot, and say so.
    """

    def setUp(self):
        super().setUp()
        self.mixed_path = os.path.join(self.tmpdir, 'mixed.extxyz')
        _write_mixed_extxyz(self.mixed_path)

    def test_rdf_reads_a_mixed_file(self):
        cli.main_rdf([self.mixed_path, '-r', '4', '-b', '20', '-q',
                      '--species-pairs', 'O-Si',
                      '--write', self.out('rdf.csv')])
        self.assert_csv(
            self.out('rdf.csv'),
            'radius_A,rdf_O_Si,pairdens_O_Si_A-3,int_O_Si')

    def test_rdf_default_pairs_span_every_frame(self):
        # Al is in the last frame only and Si in the first two, so the
        # pair list has to come from the union over frames.
        cli.main_rdf([self.mixed_path, '-r', '4', '-b', '20', '-q',
                      '--write', self.out('rdf.csv')])
        with open(self.out('rdf.csv')) as handle:
            header = handle.readline()
        for pair in ('rdf_Al_Al', 'rdf_Al_O', 'rdf_O_O', 'rdf_O_Si',
                     'rdf_Si_Si'):
            self.assertIn(pair, header)

    def test_index_slices_a_mixed_file(self):
        cli.main_rdf([self.mixed_path, '-r', '4', '-b', '20', '-q',
                      '-i', '0:2', '--species-pairs', 'O-Si',
                      '--write', self.out('part.csv')])
        self.assert_csv(
            self.out('part.csv'),
            'radius_A,rdf_O_Si,pairdens_O_Si_A-3,int_O_Si')

    def test_transform_species_works_on_a_mixed_file(self):
        cli.main_rdf([self.mixed_path, '-r', '4', '-b', '20', '-q',
                      '--transform-species', 'H',
                      '--write', self.out('all.csv')])
        self.assert_csv(
            self.out('all.csv'),
            'radius_A,rdf_H_H,pairdens_H_H_A-3,int_H_H')

    def test_msd_refuses_a_mixed_file_with_a_reason(self):
        with self.assertRaises(ValueError) as ctx:
            cli.main_msd.__wrapped__([self.mixed_path, '-q',
                                      '--write', self.out('msd.csv')])
        message = str(ctx.exception)
        self.assertIn('not all hold the same atoms', message)
        self.assertIn('samos-rdf', message)
        self.assertIn('samos-adf', message)

    def test_adf_reads_a_mixed_file(self):
        cli.main_adf([self.mixed_path, '-r', '3', '-b', '20', '-q',
                      '--species-triplets', 'O-Si-O',
                      '--write', self.out('adf.csv')])
        self.assert_csv(self.out('adf.csv'), 'angle_deg,adf_O_Si_O')

    def test_adf_reads_a_triplet_only_some_frames_hold(self):
        # Al is in the third frame alone, so a triplet centred on it is
        # reported only if every sampled frame was consulted for its
        # centers rather than just the first.
        cli.main_adf([self.mixed_path, '-r', '3', '-b', '20', '-q',
                      '--species-triplets', 'O-Al-O',
                      '--write', self.out('al.csv')])
        self.assert_csv(self.out('al.csv'), 'angle_deg,adf_O_Al_O')

    def test_adf_refuses_explicit_topology_on_a_mixed_file(self):
        # Bond topology from a file is a list of global atom indices,
        # which these frames give no meaning to.
        bonds_file = os.path.join(self.tmpdir, 'bonds.data')
        with open(bonds_file, 'w') as handle:
            handle.write('Bonds\n\n1 1 1 2\n')
        with self.assertRaises(TypeError) as ctx:
            cli.main_adf.__wrapped__([self.mixed_path, '-q',
                                      '--bonds-file', bonds_file,
                                      '--write', self.out('adf.csv')])
        self.assertIn('same atoms in the same order', str(ctx.exception))

    def test_an_ordinary_trajectory_still_loads_for_every_command(self):
        cli.main_msd([self.traj_path, '--timestep', '1', '-q',
                      '--t-start-fit', '5', '--t-end-fit', '20',
                      '--t-unit', 'dt', '--write', self.out('msd.csv')])
        self.assertTrue(os.path.exists(self.out('msd.csv')))

    def test_truncate_analyses_the_frames_before_the_change(self):
        # The first frame of the fixture is Si8O16 and the second is
        # not, so one frame is left -- enough for an RDF.
        with self.assertWarns(UserWarning) as ctx:
            cli.main_rdf([self.mixed_path, '-r', '4', '-b', '20', '-q',
                          '--changing-atoms', 'truncate',
                          '--species-pairs', 'O-Si',
                          '--write', self.out('part.csv')])
        self.assertIn('frame 1', str(ctx.warning))
        self.assert_csv(
            self.out('part.csv'),
            'radius_A,rdf_O_Si,pairdens_O_Si_A-3,int_O_Si')

    def test_msd_refuses_to_read_a_mixed_file_as_structures(self):
        with self.assertRaises(ValueError) as ctx:
            cli.main_msd.__wrapped__([self.mixed_path, '-q',
                                      '--changing-atoms', 'structures'])
        self.assertIn('samos-rdf', str(ctx.exception))

    def test_rdf_can_be_told_to_refuse_a_mixed_file(self):
        with self.assertRaises(ValueError) as ctx:
            cli.main_rdf.__wrapped__([self.mixed_path, '-r', '4', '-q',
                                      '--changing-atoms', 'error'])
        self.assertIn('not all hold the same atoms', str(ctx.exception))


def _write_mixed_dump(path, nuniform=10, seed=7, with_velocities=False):
    """
    Write a LAMMPS dump whose last frame holds one atom more.

    The frames before it are a short random walk of three atoms, so
    that truncating at the change still leaves something an MSD can be
    fitted to, and the pairs the RDF test asks for are not all at
    distance zero.
    """
    rng = np.random.default_rng(seed)
    box = ('ITEM: BOX BOUNDS pp pp pp\n'
           '0.0 10.0\n0.0 10.0\n0.0 10.0\n')
    start = np.array([[0.5, 0.5, 0.5], [2.5, 0.5, 0.5], [0.5, 2.5, 0.5]])
    walk = start + np.cumsum(
        rng.normal(scale=0.05, size=(nuniform, 3, 3)), axis=0)
    tail = ' 0.1 0.2 0.3' if with_velocities else ''
    header = ('ITEM: ATOMS id type xu yu zu vx vy vz\n' if with_velocities
              else 'ITEM: ATOMS id type xu yu zu\n')
    frames = []
    for positions in walk:
        frames.append(['{} {} {} {} {}'.format(
            iat + 1, 1 if iat == 0 else 2, *position) + tail
            for iat, position in enumerate(positions)])
    frames.append(frames[-1] + ['4 1 5.0 5.0 5.0' + tail])
    with open(path, 'w') as handle:
        for istep, body in enumerate(frames):
            handle.write('ITEM: TIMESTEP\n{}\n'
                         'ITEM: NUMBER OF ATOMS\n{}\n'.format(
                             istep, len(body))
                         + box + header
                         + ''.join(line + '\n' for line in body))


class TestMixedLammpsDump(CLITestCase):
    """
    The same for a LAMMPS dump, which took a path of its own: it used
    to stop at the first frame that differed and return the frames
    before it as a trajectory, saying so only when not reading quietly.
    """

    def setUp(self):
        super().setUp()
        self.dump_path = os.path.join(self.tmpdir, 'mixed.lammpstrj')
        _write_mixed_dump(self.dump_path)

    def test_rdf_reads_a_mixed_dump(self):
        cli.main_rdf([self.dump_path, '-r', '4', '-b', '20', '-q',
                      '--lammps-types', 'Li', 'O',
                      '--species-pairs', 'O-Li',
                      '--write', self.out('rdf.csv')])
        self.assert_csv(
            self.out('rdf.csv'),
            'radius_A,rdf_O_Li,pairdens_O_Li_A-3,int_O_Li')

    def test_msd_refuses_a_mixed_dump_with_a_reason(self):
        with self.assertRaises(ValueError) as ctx:
            cli.main_msd.__wrapped__([self.dump_path, '-q', '--timestep', '1',
                                      '--lammps-types', 'Li', 'O'])
        message = str(ctx.exception)
        self.assertIn('not all hold the same atoms', message)
        self.assertIn('samos-rdf', message)
        self.assertIn('Frame 10', message)

    def test_rdf_reads_a_mixed_dump_that_carries_velocities(self):
        # The ragged path keeps the velocities now, so the analyzers
        # see a structure list holding more than positions and species.
        path = os.path.join(self.tmpdir, 'with-velocities.lammpstrj')
        _write_mixed_dump(path, with_velocities=True)
        cli.main_rdf([path, '-r', '4', '-b', '20', '-q',
                      '--lammps-types', 'Li', 'O',
                      '--species-pairs', 'O-Li',
                      '--write', self.out('vel.csv')])
        self.assert_csv(
            self.out('vel.csv'),
            'radius_A,rdf_O_Li,pairdens_O_Li_A-3,int_O_Li')

    def test_index_slices_a_mixed_dump_that_carries_velocities(self):
        path = os.path.join(self.tmpdir, 'with-velocities.lammpstrj')
        _write_mixed_dump(path, with_velocities=True)
        cli.main_rdf([path, '-r', '4', '-b', '20', '-q', '-i', '::2',
                      '--lammps-types', 'Li', 'O',
                      '--species-pairs', 'O-Li',
                      '--write', self.out('part.csv')])
        self.assert_csv(
            self.out('part.csv'),
            'radius_A,rdf_O_Li,pairdens_O_Li_A-3,int_O_Li')

    def test_msd_runs_on_the_frames_before_the_change(self):
        with self.assertWarns(UserWarning):
            cli.main_msd([self.dump_path, '-q', '--timestep', '1',
                          '--lammps-types', 'Li', 'O',
                          '--changing-atoms', 'truncate',
                          '--t-start-fit', '1', '--t-end-fit', '4',
                          '--t-unit', 'dt',
                          '--write', self.out('msd.csv')])
        self.assertTrue(os.path.exists(self.out('msd.csv')))


class TestTrajectoryOnlyOptions(CLITestCase):
    """
    Options that need atom-to-atom correspondence are not offered by
    the per-frame commands at all, rather than offered and rejected at
    run time.
    """

    TRAJECTORY_ONLY = ('--timestep', '--recenter', '--compute-velocities',
                       '--ignore-positions')
    PER_FRAME = ('rdf', 'adf')

    def test_the_per_frame_commands_do_not_offer_them(self):
        for command in self.PER_FRAME:
            help_text = _parser_help(getattr(cli, '_parser_' + command))
            for option in self.TRAJECTORY_ONLY:
                self.assertNotIn(option, help_text)

    def test_passing_one_anyway_is_an_argparse_error(self):
        for option in self.TRAJECTORY_ONLY:
            argv = [self.traj_path, '-r', '4', '-q', option]
            if option == '--timestep':
                argv.append('1')
            for main in (cli.main_rdf, cli.main_adf):
                with _silence_argparse(), self.assertRaises(
                        SystemExit, msg=option):
                    main(list(argv))

    def test_the_correlation_commands_still_offer_them(self):
        help_text = _parser_help(cli._parser_msd)
        for option in self.TRAJECTORY_ONLY:
            self.assertIn(option, help_text)

    def test_the_per_frame_commands_keep_what_does_work(self):
        for command in self.PER_FRAME:
            help_text = _parser_help(getattr(cli, '_parser_' + command))
            for option in ('--index', '--transform-species', '--units',
                           '--species'):
                self.assertIn(option, help_text)


def _parser_help(builder):
    """The --help text of a command parser, as a single string."""
    return builder().format_help()


class TestPrecisionFlag(CLITestCase):
    """One --precision, read on both sides: it decides what the
    trajectory is stored at and what the correlations are computed at.
    rdf and adf do not take _traj_parser, so it is not offered there."""

    def test_the_correlation_commands_take_it(self):
        for parser in (cli._parser_msd(), cli._parser_vaf(),
                       cli._parser_vdos()):
            self.assertEqual(
                parser.parse_args([self.traj_path]).precision, 'auto')
            self.assertEqual(
                parser.parse_args(
                    [self.traj_path, '--precision', 'fp32']).precision,
                'fp32')

    def test_rdf_and_adf_do_not(self):
        for parser in (cli._parser_rdf(), cli._parser_adf()):
            with _silence_argparse(), self.assertRaises(SystemExit):
                parser.parse_args(
                    [self.traj_path, '-r', '3', '--precision', 'fp32'])

    def test_an_unknown_value_is_refused(self):
        with _silence_argparse(), self.assertRaises(SystemExit):
            cli._parser_msd().parse_args(
                [self.traj_path, '--precision', 'single'])

    def test_fp32_narrows_what_is_loaded(self):
        args = cli._parser_vdos().parse_args(
            [self.traj_path, '--timestep', '1', '--precision', 'fp32'])
        self.assertEqual(cli._prepare(args).float_dtype, np.float32)

    def test_auto_leaves_the_file_alone(self):
        args = cli._parser_vdos().parse_args(
            [self.traj_path, '--timestep', '1'])
        self.assertEqual(cli._prepare(args).float_dtype, np.float64)

    def test_vdos_runs_in_fp32(self):
        cli.main_vdos([self.traj_path, '--timestep', '1',
                       '--compute-velocities', '--precision', 'fp32', '-q',
                       '--write', self.out('vdos32.csv')])
        self.assert_csv(self.out('vdos32.csv'),
                        'frequency_THz,vdos_Li,vdos_O')

    def test_msd_in_fp32_still_runs_and_says_it_used_fp64(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            cli.main_msd([self.traj_path, '--timestep', '1', '-n', '2',
                          '--t-unit', 'dt', '-ts', '5', '-te', '20', '-q',
                          '--precision', 'fp32',
                          '--write', self.out('msd32.csv')])
        self.assert_csv(self.out('msd32.csv'), 't_fs,msd_Li_A2,msd_O_A2')
        self.assertEqual(
            [str(w.message) for w in caught
             if 'precision' in str(w.message)],
            ['--precision fp32 was requested, but the MSD kernel needs '
             'to run at fp64; computing at fp64.'])


class TestIgnorePositions(CLITestCase):
    """
    The VAF and the VDOS read the velocities alone, so the positions
    can be left in the dump file.
    """

    def _dump(self, path, with_positions=True, nstep=40, nat=4):
        """Write a dump of *nat* atoms, two Li and two O, carrying
        velocities and optionally positions."""
        rng = np.random.default_rng(7)
        columns = ['id', 'type']
        if with_positions:
            columns += ['xu', 'yu', 'zu']
        columns += ['vx', 'vy', 'vz']
        header = 'ITEM: ATOMS ' + ' '.join(columns) + '\n'
        box = ('ITEM: BOX BOUNDS pp pp pp\n'
               '0.0 10.0\n0.0 10.0\n0.0 10.0\n')
        with open(path, 'w') as fh:
            for istep in range(nstep):
                fh.write('ITEM: TIMESTEP\n{}\n'
                         'ITEM: NUMBER OF ATOMS\n{}\n'.format(istep, nat)
                         + box + header)
                for iat in range(nat):
                    values = [str(iat + 1), str(1 + iat % 2)]
                    if with_positions:
                        values += ['{:.4f}'.format(v) for v
                                   in rng.random(3) * 10.0]
                    values += ['{:.4f}'.format(v) for v
                               in rng.normal(0, .01, 3)]
                    fh.write(' '.join(values) + '\n')
        return path

    def test_the_flag_drops_them_whatever_the_format(self):
        args = cli._parser_vdos().parse_args(
            [self.traj_path, '--timestep', '1', '--ignore-positions'])
        self.assertFalse(cli._prepare(args).has_positions)

    def test_vdos_runs_on_a_dump_whose_positions_are_ignored(self):
        path = self._dump(os.path.join(self.tmpdir, 'both.lammpstrj'))
        cli.main_vdos([path, '--timestep', '1', '-q',
                       '--lammps-types', 'Li', 'O', '--ignore-positions',
                       '--write', self.out('vdos.csv')])
        self.assert_csv(self.out('vdos.csv'),
                        'frequency_THz,vdos_Li,vdos_O')

    def test_vaf_runs_on_a_dump_that_never_held_them(self):
        path = self._dump(os.path.join(self.tmpdir, 'vel.lammpstrj'),
                          with_positions=False)
        cli.main_vaf([path, '--timestep', '1', '-q', '--t-unit', 'dt',
                      '-ts', '5', '-te', '20', '-n', '1',
                      '--lammps-types', 'Li', 'O',
                      '--write', self.out('vaf.csv')])
        self.assert_csv(self.out('vaf.csv'),
                        't_fs,vaf_Li_A2fs-2,vaf_O_A2fs-2')

    def test_msd_refuses_the_flag(self):
        with _silence_argparse(), self.assertRaises(SystemExit):
            cli.main_msd([self.traj_path, '--timestep', '1',
                          '--ignore-positions'])

    def test_recentering_a_trajectory_without_them_says_why(self):
        path = self._dump(os.path.join(self.tmpdir, 'vel.lammpstrj'),
                          with_positions=False)
        with self.assertRaises(ValueError) as ctx:
            cli.main_vdos.__wrapped__(
                [path, '--timestep', '1', '-q', '--recenter',
                 '--lammps-types', 'Li', 'O'])
        self.assertIn('--recenter', str(ctx.exception))



class TestExtxyzVelocities(CLITestCase):
    """
    A file whose Properties line carries a velocities column, which
    from_atoms used to drop, leaving the VDOS with no velocities at
    all.
    """

    def setUp(self):
        super().setUp()
        self.vel_path = self.out('withvel.extxyz')
        _write_extxyz(self.vel_path, velocities=True)

    def test_vdos_reads_the_velocities_column(self):
        cli.main_vdos([self.vel_path, '--timestep', '2', '-q',
                       '--write', self.out('vdos.csv')])
        self.assert_csv(self.out('vdos.csv'),
                        'frequency_THz,vdos_Li,vdos_O')

    def test_vdos_runs_with_the_angular_momentum_removed(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cli.main_vdos([self.vel_path, '--timestep', '2', '-q',
                           '--remove-angular-momentum',
                           '--write', self.out('vdos.csv')])
        self.assert_csv(self.out('vdos.csv'),
                        'frequency_THz,vdos_Li,vdos_O')

    def test_vaf_reads_the_velocities_column(self):
        cli.main_vaf([self.vel_path, '--timestep', '2', '-q',
                      '--t-unit', 'dt', '-ts', '5', '-te', '20',
                      '--write', self.out('vaf.csv')])
        self.assert_csv(self.out('vaf.csv'),
                        't_fs,vaf_Li_A2fs-2,vaf_O_A2fs-2')


class TestRigidBodyMotion(CLITestCase):
    """
    Every command that takes a real trajectory reports how much of the
    kinetic energy sits in the motion of the system as a whole.
    """

    def _run(self, drift=0.0, extra=()):
        """
        Run the VDOS on a 32-atom fixture and return what it printed.

        Thirty-two atoms because the threshold is ten times the 1/nat
        equipartition share, which no system of under ten atoms can
        reach.
        """
        path = self.out('rigid.extxyz')
        rng = np.random.default_rng(4)
        images = []
        for _ in range(60):
            atoms = Atoms('Li16O16', cell=np.eye(3) * 10.0, pbc=True)
            atoms.set_positions(rng.random((32, 3)) * 10.0)
            atoms.set_array('velocities',
                            rng.normal(scale=0.01, size=(32, 3)) + drift)
            images.append(atoms)
        ase_write(path, images, format='extxyz')
        out = io.StringIO()
        with contextlib.redirect_stdout(out), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cli.main_vdos([path, '--timestep', '2',
                           '--write', self.out('vdos.csv')] + list(extra))
        return out.getvalue()

    def test_the_shares_are_reported(self):
        printed = self._run()
        self.assertIn('rigid translation modes', printed)
        self.assertIn('equipartition', printed)

    def test_a_periodic_cell_says_nothing_about_rotation(self):
        self.assertNotIn('rotation', self._run())

    def test_a_quiet_run_says_nothing(self):
        self.assertEqual('', self._run(drift=0.5, extra=('-q',)))

    def test_a_drifting_centre_of_mass_warns(self):
        printed = self._run(drift=0.5)
        self.assertIn('--recenter', printed)

    def test_recentering_takes_the_drift_away(self):
        printed = self._run(drift=0.5, extra=('--recenter',))
        self.assertNotIn('--recenter to', printed)


class TestSpeciesValidation(CLITestCase):
    """
    A species named on the command line but absent from the file used
    to reach the analysis, where it became a CSV of nan, a dimension
    mismatch or an IndexError.
    """

    def test_msd_refuses_a_species_that_is_not_there(self):
        with self.assertRaises(ValueError) as caught:
            cli.main_msd.__wrapped__(
                [self.traj_path, '--timestep', '1', '-q',
                 '--t-unit', 'dt', '-ts', '5', '-te', '20',
                 '--species', 'Na',
                 '--write', self.out('msd.csv')])
        message = str(caught.exception)
        self.assertIn('Na', message)
        self.assertIn('Li', message)
        self.assertFalse(os.path.exists(self.out('msd.csv')))

    def test_vdos_refuses_it_too(self):
        with self.assertRaises(ValueError):
            cli.main_vdos.__wrapped__(
                [self.traj_path, '--timestep', '1', '-q',
                 '--compute-velocities', '--species', 'Na'])

    def test_rdf_refuses_half_of_a_pair(self):
        with self.assertRaises(ValueError):
            cli.main_rdf.__wrapped__(
                [self.traj_path, '-r', '4', '-b', '20', '-q',
                 '--species-pairs', 'Li-Na'])

    def test_adf_refuses_a_center(self):
        with self.assertRaises(ValueError):
            cli.main_adf.__wrapped__(
                [self.traj_path, '-r', '3', '-b', '20', '-q',
                 '--centers', 'Na'])

    def test_adf_refuses_a_member_of_a_triplet(self):
        with self.assertRaises(ValueError):
            cli.main_adf.__wrapped__(
                [self.traj_path, '-r', '3', '-b', '20', '-q',
                 '--species-triplets', 'O-Na-O'])

    def test_adf_refuses_a_bond_cutoff_species(self):
        with self.assertRaises(ValueError):
            cli.main_adf.__wrapped__([self.traj_path, '-b', '20', '-q',
                                      '--bonds', 'Na-O:1.0:2.0'])

    def test_a_pair_needs_two_species(self):
        with self.assertRaises(ValueError) as caught:
            cli.main_rdf.__wrapped__(
                [self.traj_path, '-r', '4', '-b', '20', '-q',
                 '--species-pairs', 'LiO'])
        self.assertIn('A-B', str(caught.exception))

    def test_the_species_that_are_there_can_be_analysed_alone(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            cli.main_msd([self.traj_path, '--timestep', '1', '-q',
                          '--t-unit', 'dt', '-ts', '5', '-te', '20',
                          '--species', 'Li', 'Na',
                          '--allow-missing-species',
                          '--write', self.out('msd.csv')])
        self.assert_csv(self.out('msd.csv'), 't_fs,msd_Li_A2')
        self.assertIn('Na', printed.getvalue())

    def test_a_file_holding_none_of_them_is_skipped(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            cli.main_msd([self.traj_path, '--timestep', '1', '-q',
                          '--species', 'Na', '--allow-missing-species',
                          '--write', self.out('msd.csv')])
        self.assertFalse(os.path.exists(self.out('msd.csv')))
        self.assertIn('Na', printed.getvalue())

    def test_a_skipped_file_is_reported_even_when_quiet(self):
        """
        What was not computed is not progress output, so --quiet does
        not silence it.
        """
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            cli.main_rdf([self.traj_path, '-r', '4', '-b', '20', '-q',
                          '--species-pairs', 'Li-Na', 'Li-O',
                          '--allow-missing-species',
                          '--write', self.out('rdf.csv')])
        self.assert_csv(
            self.out('rdf.csv'),
            'radius_A,rdf_Li_O,pairdens_Li_O_A-3,int_Li_O')
        self.assertIn('Li-Na', printed.getvalue())

    def test_the_check_runs_after_relabelling(self):
        cli.main_msd([self.traj_path, '--timestep', '1', '-q',
                      '--t-unit', 'dt', '-ts', '5', '-te', '20',
                      '--transform-species', 'X', '--species', 'X',
                      '--write', self.out('msd.csv')])
        self.assert_csv(self.out('msd.csv'), 't_fs,msd_X_A2')


class TestDensityCommand(CLITestCase):
    """samos-density, which the README promised an example of before it
    had a command at all."""

    def test_it_writes_an_xsf(self):
        cli.main_density([self.traj_path, '--species', 'Li', '-q',
                          '-o', self.out('density.xsf')])
        with open(self.out('density.xsf')) as f:
            head = f.read()
        self.assertIn('CRYSTAL', head)
        self.assertIn('DATAGRID_3D', head)

    def test_the_default_is_every_atom(self):
        cli.main_density([self.traj_path, '-q',
                          '-o', self.out('all.xsf')])
        self.assertTrue(os.path.exists(self.out('all.xsf')))

    def test_one_species_at_a_time(self):
        with _silence_argparse(), self.assertRaises(SystemExit):
            cli.main_density([self.traj_path, '--species', 'Li', 'O', '-q',
                              '-o', self.out('two.xsf')])

    def test_the_suffix_is_added(self):
        cli.main_density([self.traj_path, '-q', '-o', self.out('rho')])
        self.assertTrue(os.path.exists(self.out('rho.vtk')))

    def test_it_writes_a_vtk_grid_with_the_atoms_beside_it(self):
        cli.main_density([self.traj_path, '--species', 'Li', '-q',
                          '-o', self.out('density.vtk')])
        with open(self.out('density.vtk')) as f:
            head = f.read(200)
        self.assertIn('DATASET STRUCTURED_POINTS', head)
        with open(self.out('density-atoms.vtk')) as f:
            atoms = f.read()
        self.assertIn('DATASET POLYDATA', atoms)
        self.assertIn('SCALARS atomic_number', atoms)

    def test_the_default_output_is_a_vtk_grid(self):
        args = cli._parser_density().parse_args([self.traj_path])
        self.assertEqual(args.outfile, 'density.vtk')

    def test_a_format_it_cannot_write_is_refused(self):
        status, out, err = _run_cli(
            cli.main_density,
            [self.traj_path, '-q', '-o', self.out('density.cube')])
        self.assertEqual(status, 2)
        self.assertIn('.cube is not a format', err)
        self.assertIn('.vtk', err)

    def test_the_level_is_named_one_way_or_the_other(self):
        with _silence_argparse(), self.assertRaises(SystemExit):
            cli._parser_density().parse_args(
                [self.traj_path, '--isovalue', '1',
                 '--enclosed-fraction', '0.5'])

    def test_a_single_species_file_still_has_its_atoms(self):
        """The mobile species is left out of the structure so the
        density is not drawn on top of its own atoms, which for a
        single-species file would leave the xsf with no atom at all."""
        path = os.path.join(self.tmpdir, 'li.extxyz')
        rng = np.random.default_rng(1)
        ase_write(path, [Atoms('Li4', cell=np.eye(3) * 10, pbc=True,
                               positions=rng.random((4, 3)) * 10)
                         for _ in range(5)], format='extxyz')
        cli.main_density([path, '-q', '--grid-spacing', '0.5',
                          '-o', self.out('li.xsf')])
        with open(self.out('li.xsf')) as f:
            lines = f.read().splitlines()
        self.assertEqual(lines[lines.index('PRIMCOORD') + 1].split()[0],
                         '4')

    def test_it_writes_no_csv(self):
        """There is no curve to tabulate: the output is a grid."""
        with _silence_argparse(), self.assertRaises(SystemExit):
            cli._parser_density().parse_args([self.traj_path, '--write'])


class TestConvertCommand(CLITestCase):
    """samos-convert, which was reachable only as python -m
    samos.io.lammps."""

    def _dump(self):
        path = os.path.join(self.tmpdir, 'traj.lammpstrj')
        with open(path, 'w') as f:
            for step in (0, 100):
                f.write('ITEM: TIMESTEP\n{}\n'.format(step))
                f.write('ITEM: NUMBER OF ATOMS\n2\n')
                f.write('ITEM: BOX BOUNDS pp pp pp\n'
                        '0.0 10.0\n0.0 10.0\n0.0 10.0\n')
                f.write('ITEM: ATOMS id element xu yu zu\n'
                        '1 Li 0.0 0.0 0.0\n'
                        '2 O 1.0 1.0 1.0\n')
        return path

    def test_it_writes_a_trajectory(self):
        out = self.out('converted.tar.gz')
        self.assertIsNone(cli.main_convert(
            [self._dump(), '-o', out, '--timestep', '1', '-q']))
        from samos.trajectory import Trajectory
        traj = Trajectory.load_file(out)
        self.assertEqual(traj.get_positions().shape, (2, 2, 3))

    def test_its_help_names_the_command(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), \
                self.assertRaises(SystemExit):
            cli.main_convert(['--help'])
        self.assertIn('samos-convert', stdout.getvalue())


class TestReadmeExamples(CLITestCase):
    """The README used to name two example directories that do not
    exist, one of them in the line telling a new user what to run."""

    def _readme(self):
        path = os.path.join(os.path.dirname(__file__), '..', 'README.md')
        with open(path) as f:
            return f.read()

    def test_every_example_it_names_exists(self):
        import re
        root = os.path.join(os.path.dirname(__file__), '..')
        named = set(re.findall(r'ex\d+-[A-Za-z0-9-]+', self._readme()))
        self.assertTrue(named)
        for name in sorted(named):
            self.assertTrue(
                os.path.isdir(os.path.join(root, 'examples', name)),
                'examples/{} is named in the README and does not '
                'exist'.format(name))

    def test_every_command_it_names_is_installed(self):
        import re
        named = set(re.findall(r'samos-([a-z]+)', self._readme()))
        self.assertTrue(named)
        self.assertEqual(named - set(cli.MAINS), set())


class TestIsolatedRdfOutput(CLITestCase):
    """A molecule has no volume, so RDF.run reports the pair density
    and no g(r).  The CSV and the plot have to follow it there."""

    def setUp(self):
        super().setUp()
        self.mol_path = os.path.join(self.tmpdir, 'water.extxyz')
        rng = np.random.default_rng(1)
        images = []
        for _ in range(5):
            atoms = Atoms('H2O', pbc=False)
            atoms.set_positions(np.array([
                [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0], [0.0, 0.0, 0.0]])
                + rng.normal(scale=0.02, size=(3, 3)))
            images.append(atoms)
        ase_write(self.mol_path, images, format='extxyz')

    def test_the_csv_holds_the_pair_density(self):
        cli.main_rdf([self.mol_path, '-r', '2', '-b', '20',
                      '--species-pairs', 'H-O', '-q',
                      '--write', self.out('mol.csv')])
        self.assert_csv(self.out('mol.csv'),
                        'radius_A,pairdens_H_O_A-3,int_H_O')

    def test_it_says_there_is_no_g_of_r(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main_rdf([self.mol_path, '-r', '2', '-b', '20',
                          '--species-pairs', 'H-O',
                          '--write', self.out('mol.csv')])
        self.assertIn('no g(r)', out.getvalue())

    def test_quiet_says_nothing(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main_rdf([self.mol_path, '-r', '2', '-b', '20',
                          '--species-pairs', 'H-O', '-q',
                          '--write', self.out('mol.csv')])
        self.assertEqual(out.getvalue(), '')

    def test_it_plots(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main_rdf([self.mol_path, '-r', '2', '-b', '20',
                          '--species-pairs', 'H-O', '-q',
                          '--savefig', self.out('mol.png')])
        self.assertGreater(os.path.getsize(self.out('mol.png')), 0)
        self.assertNotIn('not calculated', out.getvalue())

    def test_a_periodic_run_writes_both(self):
        cli.main_rdf([self.traj_path, '-r', '4', '-b', '20',
                      '--species-pairs', 'Li-O', '-q',
                      '--write', self.out('rdf.csv')])
        self.assert_csv(
            self.out('rdf.csv'),
            'radius_A,rdf_Li_O,pairdens_Li_O_A-3,int_Li_O')


def _run_cli(main, argv):
    """
    Run an entry point as the shell does and collect what the user
    would see.

    :returns: ``(status, stdout, stderr)``
    """
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = main(argv)
    return status, out.getvalue(), err.getvalue()


class TestErrorReporting(CLITestCase):
    """
    An error a command raises on purpose reaches the user as its
    message and exit status 2.  Anything else keeps its traceback.
    """

    def test_a_missing_species_is_one_line(self):
        status, _, err = _run_cli(cli.main_rdf, [
            self.traj_path, '-r', '4', '-b', '20', '-q',
            '--species', 'Zr', '--write', self.out('rdf.csv')])
        self.assertEqual(status, 2)
        self.assertTrue(err.startswith('samos-rdf: error: '), err)
        self.assertIn('does not contain', err)
        self.assertNotIn('Traceback', err)
        self.assertEqual(len(err.splitlines()), 1)

    def test_a_missing_file_is_one_line(self):
        status, _, err = _run_cli(cli.main_rdf, [
            self.out('nowhere.extxyz'), '-r', '4', '-b', '20', '-q'])
        self.assertEqual(status, 2)
        self.assertNotIn('Traceback', err)
        self.assertIn('nowhere.extxyz', err)

    def test_a_ragged_file_is_one_line(self):
        path = os.path.join(self.tmpdir, 'mixed.extxyz')
        _write_mixed_extxyz(path)
        status, _, err = _run_cli(cli.main_msd, [
            path, '-q', '--timestep', '1', '--write', self.out('m.csv')])
        self.assertEqual(status, 2)
        self.assertIn('do not all hold the same atoms', err)
        self.assertNotIn('Traceback', err)

    def test_every_command_reports_a_missing_file(self):
        # samos-adf needs a bond cutoff before it will look at a file,
        # and samos-convert takes an output path.
        extras = {'adf': ['-r', '3'],
                  'convert': ['-o', self.out('converted.tar.gz')]}
        for name, main in sorted(cli.MAINS.items()):
            status, _, err = _run_cli(
                main, [self.out('nowhere.extxyz'), '-q']
                + extras.get(name, []))
            self.assertEqual(status, 2, name)
            self.assertNotIn('Traceback', err, name)
            self.assertTrue(
                err.startswith('samos-{}: error: '.format(name)), err)

    def test_the_dispatcher_passes_the_status_on(self):
        with _silence_argparse():
            status = cli.main(['rdf', self.out('nowhere.extxyz'), '-q'])
        self.assertEqual(status, 2)

    def test_an_unexpected_error_keeps_its_traceback(self):
        def boom(*args, **kwargs):
            raise ZeroDivisionError('from the kernel')

        original = cli.run_rdf
        cli.run_rdf = boom
        try:
            status, _, err = _run_cli(cli.main_rdf, [
                self.traj_path, '-r', '4', '-b', '20', '-q'])
        finally:
            cli.run_rdf = original
        self.assertEqual(status, 1)
        self.assertIn('serious error', err)
        self.assertIn('github.com/lekah/samos/issues', err)
        self.assertIn('\nTraceback', err)
        self.assertIn('ZeroDivisionError', err)

    def test_a_key_error_loses_its_quotes(self):
        path = os.path.join(self.tmpdir, 'novel.extxyz')
        _write_extxyz(path, nstep=4)
        status, _, err = _run_cli(cli.main_vdos, [
            path, '-q', '--timestep', '1', '--write', self.out('v.csv')])
        self.assertEqual(status, 2)
        self.assertNotIn("error: '", err)
        self.assertIn('velocities', err)

    def test_a_skipped_file_still_exits_zero(self):
        status, out, err = _run_cli(cli.main_rdf, [
            self.traj_path, '-r', '4', '-b', '20', '-q',
            '--species', 'Zr', '--allow-missing-species',
            '--write', self.out('rdf.csv')])
        self.assertIn(status, (0, None))
        self.assertEqual(err, '')
        self.assertIn('Zr', out)


class TestAutoWindow(CLITestCase):
    """
    The window and block count worked out from the trajectory, which is
    what msd and vaf do when no window is named.
    """

    def _msd(self, *extra):
        argv = [self.traj_path, '--timestep', '1', '--t-unit', 'dt']
        return _run_cli(cli.main_msd, argv + list(extra))

    def test_the_default_window_is_measured(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            status, out, _ = self._msd('--write', self.out('msd.csv'))
        self.assertIn(status, (0, None))
        self.assertIn('Window and blocks worked out', out)
        self.assertIn('local slope of the MSD', out)
        self.assert_csv(self.out('msd.csv'), 't_fs,msd_Li_A2,msd_O_A2')

    def test_quiet_says_nothing(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            status, out, _ = self._msd('-q')
        self.assertIn(status, (0, None))
        self.assertEqual(out, '')

    def test_an_explicit_start_with_a_measured_end(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            status, out, _ = self._msd('-ts', '5')
        self.assertIn(status, (0, None))
        self.assertIn('fit from 5', out)

    def test_a_measured_start_with_an_explicit_end(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            status, out, _ = self._msd('-te', '30')
        self.assertIn(status, (0, None))
        self.assertIn('to 30', out)

    def test_an_end_below_the_measured_start_is_refused(self):
        status, _, err = self._msd('-ts', 'auto', '-te', '2', '-q')
        self.assertEqual(status, 2)
        self.assertIn('No fit window is left', err)

    def test_the_block_count_is_reported(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            status, out, _ = self._msd('-n', 'auto')
        self.assertIn(status, (0, None))
        self.assertRegex(out, r'one sample is worth \d+ step')

    def test_an_explicit_window_keeps_its_numbers(self):
        status, out, _ = self._msd('-ts', '5', '-te', '20', '-n', '2', '-q')
        self.assertIn(status, (0, None))
        self.assertNotIn('worked out', out)

    def test_a_number_that_is_not_one_is_refused(self):
        with _silence_argparse(), self.assertRaises(SystemExit):
            cli._parser_msd().parse_args([self.traj_path, '-te', 'nonsense'])
        with self.assertRaises(ArgumentTypeError) as ctx:
            cli._auto_or(float, '--t-end-fit')('nonsense')
        self.assertIn('or auto', str(ctx.exception))

    def test_the_vdos_refuses_a_measured_block_count(self):
        with _silence_argparse(), self.assertRaises(SystemExit):
            cli._parser_vdos().parse_args([self.traj_path, '-n', 'auto'])
        with self.assertRaises(ArgumentTypeError) as ctx:
            cli._blocks_not_auto('auto')
        self.assertIn('frequency resolution', str(ctx.exception))

    def test_the_vaf_window_is_measured_too(self):
        path = os.path.join(self.tmpdir, 'vel.extxyz')
        _write_extxyz(path, nstep=400, velocities=True)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            status, out, _ = _run_cli(
                cli.main_vaf,
                [path, '--timestep', '1', '--t-unit', 'dt',
                 '--write', self.out('vaf.csv')])
        self.assertIn(status, (0, None))
        self.assertIn('average the integral', out)
        self.assert_csv(self.out('vaf.csv'),
                        't_fs,vaf_Li_A2fs-2,vaf_O_A2fs-2')


class TestFormatFlag(CLITestCase):
    """
    --format says how to read the file.  Without it the format is
    worked out from the LAMMPS options, from whether the file is a
    samos archive, and otherwise by ASE.
    """

    def _dump(self, name='traj.lammpstrj'):
        path = os.path.join(self.tmpdir, name)
        with open(path, 'w') as f:
            for step in (0, 100):
                f.write('ITEM: TIMESTEP\n{}\n'.format(step))
                f.write('ITEM: NUMBER OF ATOMS\n4\n')
                f.write('ITEM: BOX BOUNDS pp pp pp\n'
                        '0.0 10.0\n0.0 10.0\n0.0 10.0\n')
                f.write('ITEM: ATOMS id element xu yu zu\n'
                        '1 Li 0.0 0.0 0.0\n'
                        '2 Li 2.0 0.0 0.0\n'
                        '3 O 1.0 1.0 1.0\n'
                        '4 O 3.0 1.0 1.0\n')
        return path

    def test_an_unknown_format_is_refused(self):
        status, _, err = _run_cli(cli.main_rdf, [
            self.traj_path, '-r', '4', '-b', '20', '-q',
            '--format', 'nonsense'])
        self.assertEqual(status, 2)
        self.assertIn('nonsense', err)
        self.assertIn('samos', err)
        self.assertIn('lammps', err)

    def test_it_reads_a_misnamed_file(self):
        path = os.path.join(self.tmpdir, 'frames.dat')
        _write_extxyz(path, nstep=4)
        cli.main_rdf([path, '-r', '4', '-b', '20', '-q',
                      '--format', 'extxyz', '--species-pairs', 'Li-O',
                      '--write', self.out('rdf.csv')])
        self.assert_csv(
            self.out('rdf.csv'),
            'radius_A,rdf_Li_O,pairdens_Li_O_A-3,int_Li_O')

    def test_a_broken_archive_reports_itself(self):
        import tarfile
        path = os.path.join(self.tmpdir, 'broken.tar.gz')
        junk = os.path.join(self.tmpdir, 'junk.txt')
        with open(junk, 'w') as handle:
            handle.write('not a trajectory\n')
        with tarfile.open(path, 'w:gz') as tar:
            tar.add(junk, arcname='junk.txt')
        status, _, err = _run_cli(cli.main_rdf, [
            path, '-r', '4', '-b', '20', '-q'])
        self.assertEqual(status, 2)
        self.assertNotIn('xyz', err)

    def test_a_samos_archive_is_read_without_the_flag(self):
        from samos.trajectory import Trajectory
        archive = self.out('traj.tar.gz')
        cli.main_convert([self._dump(), '-o', archive,
                          '--timestep', '1', '-q'])
        self.assertIsInstance(Trajectory.load_file(archive), Trajectory)
        cli.main_rdf([archive, '-r', '4', '-b', '20', '-q',
                      '--species-pairs', 'Li-O',
                      '--write', self.out('rdf.csv')])
        self.assert_csv(
            self.out('rdf.csv'),
            'radius_A,rdf_Li_O,pairdens_Li_O_A-3,int_Li_O', min_rows=2)

    def test_format_samos_on_an_extxyz_file_says_so(self):
        status, _, err = _run_cli(cli.main_rdf, [
            self.traj_path, '-r', '4', '-b', '20', '-q',
            '--format', 'samos'])
        self.assertEqual(status, 2)
        self.assertIn('samos archive', err)
        self.assertNotIn('Traceback', err)

    def test_a_dump_needs_no_flag(self):
        cli.main_rdf([self._dump(), '-r', '4', '-b', '20', '-q',
                      '--species-pairs', 'Li-O',
                      '--write', self.out('rdf.csv')])
        self.assert_csv(
            self.out('rdf.csv'),
            'radius_A,rdf_Li_O,pairdens_Li_O_A-3,int_Li_O')

    def test_format_lammps_reads_a_dump_whatever_it_is_called(self):
        cli.main_rdf([self._dump('frames.out'), '-r', '4', '-b', '20',
                      '-q', '--format', 'lammps',
                      '--species-pairs', 'Li-O',
                      '--write', self.out('rdf.csv')])
        self.assert_csv(
            self.out('rdf.csv'),
            'radius_A,rdf_Li_O,pairdens_Li_O_A-3,int_Li_O')

    def test_a_format_that_contradicts_the_lammps_options(self):
        status, _, err = _run_cli(cli.main_rdf, [
            self._dump(), '-r', '4', '-b', '20', '-q',
            '--format', 'extxyz', '--lammps'])
        self.assertEqual(status, 2)
        self.assertIn('--format extxyz', err)

    def test_ase_reads_what_it_knows(self):
        path = os.path.join(self.tmpdir, 'frames.traj')
        rng = np.random.default_rng(3)
        images = []
        for _ in range(4):
            atoms = Atoms('Li4O4', cell=np.eye(3) * 10.0, pbc=True)
            atoms.set_positions(rng.random((8, 3)) * 10.0)
            images.append(atoms)
        ase_write(path, images, format='traj')
        for extra in ([], ['--format', 'traj']):
            cli.main_rdf([path, '-r', '4', '-b', '20', '-q',
                          '--species-pairs', 'Li-O',
                          '--write', self.out('rdf.csv')] + extra)
            self.assert_csv(
                self.out('rdf.csv'),
                'radius_A,rdf_Li_O,pairdens_Li_O_A-3,int_Li_O')

if __name__ == '__main__':
    # This file's argparse usage/error text (tested deliberately, see
    # TestFlags etc.) is bulky enough to bury unittest's own OK/FAILED
    # verdict: that goes out on stderr, unbuffered, while print()
    # output sits in a buffer until the process exits when stdout
    # isn't a terminal (piped, redirected, or run under a tool). Line-
    # buffering stdout here keeps the two interleaved in the order
    # they actually happened, so the verdict lands where it's expected
    # -- at the end -- no matter how this file is invoked.
    sys.stdout.reconfigure(line_buffering=True)
    unittest.main()
