# -*- coding: utf-8 -*-
"""
Working out the timestep of a trajectory that does not state one.

Three sources: the optional ``ITEM: TIME`` and ``ITEM: UNITS`` headers
of a dump, a LAMMPS input script, and a companion file with a time
column.  A dump always says how many MD steps lie between frames, so
each source only has to supply femtoseconds per step.
"""

import io
import os
import shutil
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout

import numpy as np

from samos.io.lammps import read_lammps_dump
from samos.io.lammps_input import read_lammps_input
from samos.io.timefile import read_step_time
from samos.io.timestep import TimestepConflict, resolve_timestep_fs


def dump_text(nframes=4, every=100, times=None, unit_style=None,
              start_step=0):
    """
    A small dump, with the optional headers where they are asked for.

    :param times: One simulation time per frame, or None for a dump
        without the ``ITEM: TIME`` header.
    :param str unit_style: Written as ``ITEM: UNITS``, or None.
    """
    frames = []
    for iframe in range(nframes):
        head = ''
        if unit_style is not None:
            head += 'ITEM: UNITS\n{}\n'.format(unit_style)
        if times is not None:
            head += 'ITEM: TIME\n{}\n'.format(times[iframe])
        frames.append(
            head +
            'ITEM: TIMESTEP\n{}\n'.format(start_step + iframe * every) +
            'ITEM: NUMBER OF ATOMS\n2\n'
            'ITEM: BOX BOUNDS pp pp pp\n0 5\n0 5\n0 5\n'
            'ITEM: ATOMS id element xu yu zu\n'
            '1 Li {} 0 0\n2 O 1 1 1\n'.format(0.01 * iframe))
    return ''.join(frames)


class FileTestCase(unittest.TestCase):
    """A temporary directory to write fixtures into."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        # What a read could not use is warned, not printed, so that a
        # quiet read still says it.  The tests that check for one use
        # assertWarns, which sets its own filter.
        self.warnings = warnings.catch_warnings()
        self.warnings.__enter__()
        warnings.simplefilter('ignore')

    def tearDown(self):
        self.warnings.__exit__(None, None, None)
        shutil.rmtree(self.dir)

    def path(self, name):
        return os.path.join(self.dir, name)

    def write(self, name, text):
        full = self.path(name)
        with open(full, 'w') as handle:
            handle.write(text)
        return full


class TestOptionalDumpHeaders(FileTestCase):
    """
    ``dump_modify time yes`` and ``units yes`` add header lines before
    ``ITEM: TIMESTEP``, which the reader used to refuse outright.
    """

    def test_a_dump_with_the_extra_headers_reads(self):
        path = self.write('traj.dump', dump_text(
            times=[0.0, 0.01, 0.02, 0.03], unit_style='metal'))
        traj = read_lammps_dump(path, quiet=True)
        self.assertEqual(traj.nstep, 4)
        self.assertEqual(traj.nat, 2)

    def test_the_timestep_comes_from_the_time_entries(self):
        path = self.write('traj.dump', dump_text(
            times=[0.0, 0.01, 0.02, 0.03], unit_style='metal'))
        traj = read_lammps_dump(path, quiet=True)
        self.assertAlmostEqual(traj.get_timestep(), 10.0)

    def test_every_second_frame_doubles_it(self):
        path = self.write('traj.dump', dump_text(
            nframes=6, times=[0.01 * i for i in range(6)],
            unit_style='metal'))
        traj = read_lammps_dump(path, quiet=True, istep=2)
        self.assertAlmostEqual(traj.get_timestep(), 20.0)

    def test_uneven_times_infer_nothing(self):
        path = self.write('traj.dump', dump_text(
            times=[0.0, 0.01, 0.03, 0.04], unit_style='metal'))
        traj = read_lammps_dump(path, quiet=True)
        with self.assertRaises(ValueError):
            traj.get_timestep()

    def test_a_time_without_a_unit_system_infers_nothing(self):
        path = self.write('traj.dump', dump_text(
            times=[0.0, 0.01, 0.02, 0.03]))
        traj = read_lammps_dump(path, quiet=True)
        with self.assertRaises(ValueError):
            traj.get_timestep()

    def test_the_units_argument_supplies_the_unit(self):
        path = self.write('traj.dump', dump_text(
            times=[0.0, 0.01, 0.02, 0.03]))
        traj = read_lammps_dump(path, quiet=True, units='metal')
        self.assertAlmostEqual(traj.get_timestep(), 10.0)

    def test_an_explicit_timestep_wins(self):
        path = self.write('traj.dump', dump_text(
            times=[0.0, 0.01, 0.02, 0.03], unit_style='metal'))
        traj = read_lammps_dump(path, quiet=True, timestep=1.0)
        self.assertAlmostEqual(traj.get_timestep(), 1.0)

    def test_a_dump_without_them_still_reads(self):
        path = self.write('traj.dump', dump_text())
        traj = read_lammps_dump(path, quiet=True)
        self.assertEqual(traj.nstep, 4)
        with self.assertRaises(ValueError):
            traj.get_timestep()


class TestLammpsInputScript(FileTestCase):
    """
    The script holds the one number no dump carries: femtoseconds per
    MD step, as ``timestep`` read in the style named by ``units``.
    """

    SCRIPT = ('units metal\n'
              'atom_style atomic\n'
              'timestep 0.001\n'
              'dump 1 all custom 100 traj.dump id element xu yu zu\n'
              'run 10000\n')

    def test_units_and_timestep_give_the_step(self):
        path = self.write('in.lmp', self.SCRIPT)
        read = read_lammps_input(path, dump_file='traj.dump')
        self.assertEqual(read.units, 'metal')
        self.assertAlmostEqual(read.fs_per_step, 1.0)
        self.assertEqual(read.dump_every, 100)

    def test_a_comment_and_a_continuation_are_handled(self):
        path = self.write('in.lmp',
                          'units metal  # the usual\n'
                          'timestep &\n'
                          '    0.002\n')
        read = read_lammps_input(path)
        self.assertAlmostEqual(read.fs_per_step, 2.0)

    def test_a_variable_is_resolved(self):
        path = self.write('in.lmp',
                          'units metal\n'
                          'variable dt equal 0.002\n'
                          'timestep ${dt}\n')
        read = read_lammps_input(path)
        self.assertAlmostEqual(read.fs_per_step, 2.0)

    def test_an_unresolved_variable_refuses(self):
        path = self.write('in.lmp',
                          'units metal\n'
                          'timestep ${dt}\n')
        read = read_lammps_input(path)
        self.assertIsNone(read.fs_per_step)
        self.assertIn('dt', ' '.join(read.notes))

    def test_two_different_timesteps_refuse(self):
        path = self.write('in.lmp',
                          'units metal\n'
                          'timestep 0.001\n'
                          'run 100\n'
                          'timestep 0.002\n')
        read = read_lammps_input(path)
        self.assertIsNone(read.fs_per_step)
        self.assertIn('timestep', ' '.join(read.notes))

    def test_the_same_timestep_twice_is_no_conflict(self):
        path = self.write('in.lmp',
                          'units metal\ntimestep 0.001\ntimestep 0.001\n')
        self.assertAlmostEqual(read_lammps_input(path).fs_per_step, 1.0)

    def test_a_jump_makes_the_file_untrustworthy(self):
        path = self.write('in.lmp',
                          'units metal\n'
                          'timestep 0.001\n'
                          'jump SELF loop\n')
        read = read_lammps_input(path)
        self.assertIsNone(read.fs_per_step)
        self.assertIn('jump', ' '.join(read.notes))

    def test_lj_units_are_refused(self):
        path = self.write('in.lmp', 'units lj\ntimestep 0.005\n')
        read = read_lammps_input(path)
        self.assertIsNone(read.fs_per_step)
        self.assertIn('lj', ' '.join(read.notes))

    def test_no_units_command_means_lj(self):
        path = self.write('in.lmp', 'timestep 0.005\n')
        self.assertIsNone(read_lammps_input(path).fs_per_step)

    def test_the_style_default_is_used_where_the_command_is_absent(self):
        path = self.write('in.lmp', 'units real\nrun 10\n')
        read = read_lammps_input(path)
        self.assertAlmostEqual(read.fs_per_step, 1.0)
        self.assertIn('default', ' '.join(read.notes))

    def test_an_include_is_followed(self):
        self.write('settings.lmp', 'timestep 0.004\n')
        path = self.write('in.lmp', 'units metal\ninclude settings.lmp\n')
        self.assertAlmostEqual(read_lammps_input(path).fs_per_step, 4.0)

    def test_the_dump_command_is_matched_by_filename(self):
        path = self.write('in.lmp',
                          'units metal\n'
                          'timestep 0.001\n'
                          'dump a all custom 50 other.dump id xu yu zu\n'
                          'dump b all custom 100 traj.dump id xu yu zu\n')
        self.assertEqual(
            read_lammps_input(path, dump_file='traj.dump').dump_every, 100)

    def test_dump_modify_every_overrides_the_interval(self):
        path = self.write('in.lmp',
                          'units metal\n'
                          'timestep 0.001\n'
                          'dump 1 all custom 50 traj.dump id xu yu zu\n'
                          'dump_modify 1 every 100\n')
        self.assertEqual(
            read_lammps_input(path, dump_file='traj.dump').dump_every, 100)

    def test_the_reader_takes_the_timestep_from_it(self):
        self.write('in.lmp', self.SCRIPT)
        path = self.write('traj.dump', dump_text())
        traj = read_lammps_dump(path, quiet=True,
                                lammps_input=self.path('in.lmp'))
        self.assertAlmostEqual(traj.get_timestep(), 100.0)

    def test_an_interval_the_dump_contradicts_is_refused(self):
        self.write('in.lmp',
                   'units metal\n'
                   'timestep 0.001\n'
                   'dump 1 all custom 50 traj.dump id element xu yu zu\n')
        path = self.write('traj.dump', dump_text(every=100))
        with self.assertRaises(ValueError) as caught:
            read_lammps_dump(path, quiet=True,
                             lammps_input=self.path('in.lmp'))
        self.assertIn('50', str(caught.exception))
        self.assertIn('100', str(caught.exception))


class TestTimeFile(FileTestCase):
    """
    Any companion table with a step column and a time column gives
    femtoseconds per step directly.
    """

    IPI = ('# column   1     --> step : The current step\n'
           '# column   2     --> time{picosecond} : Elapsed time\n'
           '0 0.0\n100 0.01\n200 0.02\n300 0.03\n')

    AVERAGES = ('# Time-averaged data for fix avg\n'
                '# TimeStep v_t c_temp\n'
                '0 0.0 300.0\n100 0.01 301.0\n'
                '200 0.02 299.0\n300 0.03 300.5\n')

    def test_an_ipi_header_names_the_column_and_its_unit(self):
        path = self.write('out', self.IPI)
        steps, times_fs = read_step_time(path)
        np.testing.assert_array_equal(steps, [0, 100, 200, 300])
        np.testing.assert_allclose(times_fs, [0.0, 10.0, 20.0, 30.0])

    def test_an_averages_header_needs_the_column_and_the_units(self):
        path = self.write('avg.dat', self.AVERAGES)
        steps, times_fs = read_step_time(path, time_column='v_t',
                                         units='metal')
        np.testing.assert_array_equal(steps, [0, 100, 200, 300])
        np.testing.assert_allclose(times_fs, [0.0, 10.0, 20.0, 30.0])

    def test_a_named_column_without_a_unit_is_refused(self):
        path = self.write('avg.dat', self.AVERAGES)
        with self.assertRaises(ValueError) as caught:
            read_step_time(path, time_column='v_t')
        self.assertIn('--units', str(caught.exception))

    def test_column_numbers_work_without_a_header(self):
        path = self.write('cp.evp', '0 300.0 0.0\n100 301.0 0.01\n'
                                    '200 299.0 0.02\n')
        steps, times_fs = read_step_time(path, step_column=1,
                                         time_column=3, units='metal')
        np.testing.assert_array_equal(steps, [0, 100, 200])
        np.testing.assert_allclose(times_fs, [0.0, 10.0, 20.0])

    def test_a_column_that_is_not_there_is_named(self):
        path = self.write('avg.dat', self.AVERAGES)
        with self.assertRaises(ValueError) as caught:
            read_step_time(path, time_column='v_nope', units='metal')
        self.assertIn('v_nope', str(caught.exception))

    def test_the_reader_takes_the_timestep_from_it(self):
        self.write('out', self.IPI)
        path = self.write('traj.dump', dump_text())
        traj = read_lammps_dump(path, quiet=True,
                                time_file=self.path('out'))
        self.assertAlmostEqual(traj.get_timestep(), 10.0)

    def test_a_frame_with_no_row_is_reported(self):
        self.write('out', self.IPI)
        path = self.write('traj.dump', dump_text(every=70))
        with self.assertRaises(ValueError) as caught:
            read_lammps_dump(path, quiet=True,
                             time_file=self.path('out'))
        self.assertIn('70', str(caught.exception))


class TestResolution(unittest.TestCase):
    """What happens when more than one source has something to say."""

    def test_one_source_is_taken(self):
        self.assertAlmostEqual(
            resolve_timestep_fs([('a dump header', 10.0)], quiet=True), 10.0)

    def test_agreeing_sources_are_accepted(self):
        self.assertAlmostEqual(
            resolve_timestep_fs([('a dump header', 10.0),
                                 ('an input script', 10.0)], quiet=True),
            10.0)

    def test_nothing_at_all_gives_nothing(self):
        self.assertIsNone(resolve_timestep_fs([], quiet=True))

    def test_disagreeing_sources_raise_and_name_both(self):
        with self.assertRaises(TimestepConflict) as caught:
            resolve_timestep_fs([('a dump header', 10.0),
                                 ('an input script', 1.0)], quiet=True)
        message = str(caught.exception)
        self.assertIn('a dump header', message)
        self.assertIn('an input script', message)

    def test_the_source_is_printed(self):
        printed = io.StringIO()
        with redirect_stdout(printed):
            resolve_timestep_fs([('an input script', 10.0)])
        self.assertIn('an input script', printed.getvalue())

    def test_quiet_silences_it(self):
        printed = io.StringIO()
        with redirect_stdout(printed):
            resolve_timestep_fs([('an input script', 10.0)], quiet=True)
        self.assertEqual(printed.getvalue(), '')


class TestMissingTimestepMessage(unittest.TestCase):
    """
    A bare ``KeyError: 'timestep_fs'`` named neither what was missing
    nor the flag that supplies it.
    """

    def _trajectory(self):
        from ase import Atoms
        from samos.trajectory import Trajectory
        traj = Trajectory()
        traj.set_atoms(Atoms('H2'))
        traj.set_positions(np.zeros((4, 2, 3)))
        return traj

    def test_the_message_names_the_flags(self):
        with self.assertRaises(ValueError) as caught:
            self._trajectory().get_timestep()
        message = str(caught.exception)
        self.assertIn('--timestep', message)
        self.assertIn('--lammps-input', message)
        self.assertIn('--time-file', message)

    def test_a_timestep_that_is_set_is_returned(self):
        traj = self._trajectory()
        traj.set_timestep(2.0)
        self.assertAlmostEqual(traj.get_timestep(), 2.0)


class TestExtxyzTimeEntries(FileTestCase):
    """
    extxyz has no timestep convention; a ``time=`` entry on the comment
    line is the nearest thing, and ASE round-trips it through
    ``atoms.info``.
    """

    def _write(self, name, times):
        from ase import Atoms
        from ase.io import write
        frames = []
        for time in times:
            atoms = Atoms('H2', positions=[[0, 0, 0], [0, 0, 1]],
                          cell=[5, 5, 5], pbc=True)
            if time is not None:
                atoms.info['time'] = time
            frames.append(atoms)
        path = self.path(name)
        write(path, frames, format='extxyz')
        return path

    def test_the_time_entries_are_read_as_femtoseconds(self):
        from samos.cli import load_trajectory
        path = self._write('traj.extxyz', [0.0, 10.0, 20.0, 30.0])
        traj = load_trajectory(path, quiet=True)
        self.assertAlmostEqual(traj.get_timestep(), 10.0)

    def test_without_them_the_error_names_the_flags(self):
        from samos.cli import load_trajectory
        path = self._write('traj.extxyz', [None] * 4)
        traj = load_trajectory(path, quiet=True)
        with self.assertRaises(ValueError) as caught:
            traj.get_timestep()
        self.assertIn('--timestep', str(caught.exception))

    def test_an_explicit_timestep_still_wins(self):
        from samos.cli import load_trajectory
        path = self._write('traj.extxyz', [0.0, 10.0, 20.0, 30.0])
        traj = load_trajectory(path, timestep=1.0, quiet=True)
        self.assertAlmostEqual(traj.get_timestep(), 1.0)

    def test_a_time_file_is_read_by_row(self):
        from samos.cli import load_trajectory
        self.write('out', TestTimeFile.IPI)
        path = self._write('traj.extxyz', [None] * 4)
        traj = load_trajectory(path, time_file=self.path('out'),
                               quiet=True)
        self.assertAlmostEqual(traj.get_timestep(), 10.0)


class TestTheFlags(FileTestCase):
    """The three sources reached from a command line."""

    def test_the_input_script_flag_carries_through(self):
        from samos import cli
        self.write('in.lmp', TestLammpsInputScript.SCRIPT)
        path = self.write('traj.dump', dump_text(nframes=8))
        out = self.path('vdos.csv')
        cli.main_vdos([path, '--lammps', '-q', '--compute-velocities',
                       '--lammps-input', self.path('in.lmp'),
                       '--write', out])
        self.assertTrue(os.path.exists(out))

    def test_the_time_file_flags_carry_through(self):
        from samos import cli
        self.write('avg.dat', TestTimeFile.AVERAGES)
        path = self.write('traj.dump', dump_text())
        traj = cli.load_trajectory(
            path, lammps=True, units='metal', quiet=True,
            time_file=self.path('avg.dat'), time_column='v_t')
        self.assertAlmostEqual(traj.get_timestep(), 10.0)

    def test_a_column_number_from_the_command_line_is_a_string(self):
        path = self.write('cp.evp', '0 300.0 0.0\n100 301.0 0.01\n')
        _, times_fs = read_step_time(path, step_column='1',
                                     time_column='3', units='metal')
        np.testing.assert_allclose(times_fs, [0.0, 10.0])

    def test_the_sources_are_checked_against_each_other(self):
        self.write('in.lmp',
                   'units metal\n'
                   'timestep 0.002\n'
                   'dump 1 all custom 100 traj.dump id element xu yu zu\n')
        path = self.write('traj.dump', dump_text(
            times=[0.0, 0.01, 0.02, 0.03], unit_style='metal'))
        with self.assertRaises(TimestepConflict) as caught:
            read_lammps_dump(path, quiet=True,
                             lammps_input=self.path('in.lmp'))
        message = str(caught.exception)
        self.assertIn('200', message)
        self.assertIn('10', message)


class TestWhatCouldNotBeUsed(FileTestCase):
    """
    A quiet read still has to say why a file the caller pointed at was
    passed over, so these are warnings and not progress output.
    """

    def test_a_rejected_script_warns_even_when_quiet(self):
        self.write('in.lmp', 'units metal\ntimestep 0.001\n'
                             'jump SELF loop\n')
        path = self.write('traj.dump', dump_text())
        with self.assertWarns(UserWarning) as caught:
            read_lammps_dump(path, quiet=True,
                             lammps_input=self.path('in.lmp'))
        self.assertIn('jump', str(caught.warning))

    def test_unusable_time_entries_warn_even_when_quiet(self):
        path = self.write('traj.dump', dump_text(
            times=[0.0, 0.01, 0.03, 0.04], unit_style='metal'))
        with self.assertWarns(UserWarning) as caught:
            read_lammps_dump(path, quiet=True)
        self.assertIn('evenly spaced', str(caught.warning))

    def test_a_time_without_a_unit_system_warns(self):
        path = self.write('traj.dump', dump_text(
            times=[0.0, 0.01, 0.02, 0.03]))
        with self.assertWarns(UserWarning) as caught:
            read_lammps_dump(path, quiet=True)
        self.assertIn('--units', str(caught.warning))

    def test_arrays_left_unconverted_warn(self):
        path = self.write('traj.dump', dump_text(unit_style='metal'))
        with self.assertWarns(UserWarning) as caught:
            read_lammps_dump(path, quiet=True)
        self.assertIn('--units metal', str(caught.warning))

    def test_a_unit_system_that_was_asked_for_does_not_warn(self):
        path = self.write('traj.dump', dump_text(unit_style='metal'))
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('always')
            read_lammps_dump(path, quiet=True, units='metal')
        self.assertEqual([str(w.message) for w in seen], [])


class TestWhichCommandsOfferThem(unittest.TestCase):
    """
    The RDF and the ADF never ask what a frame lasted, so the flags
    that only answer that are not offered there.
    """

    TIME_FLAGS = ('--timestep', '--time-file', '--time-column',
                  '--step-column')

    def _options(self, parser):
        return [option for action in parser._actions
                for option in action.option_strings]

    def test_a_trajectory_command_offers_them(self):
        from samos.cli import _parser_msd
        options = self._options(_parser_msd())
        for flag in self.TIME_FLAGS:
            self.assertIn(flag, options)

    def test_the_rdf_does_not(self):
        from samos.cli import _parser_rdf
        options = self._options(_parser_rdf())
        for flag in self.TIME_FLAGS:
            self.assertNotIn(flag, options)

    def test_the_rdf_still_takes_the_input_script(self):
        from samos.cli import _parser_rdf
        self.assertIn('--lammps-input', self._options(_parser_rdf()))


if __name__ == '__main__':
    unittest.main()
