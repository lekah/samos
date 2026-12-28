# -*- coding: utf-8 -*-

import unittest


class TestTrajectory(unittest.TestCase):

    def test_creation(self):
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        np.random.seed(2345)
        pos = np.random.random((10, 10, 3))
        frc = np.random.random((10, 10, 3))
        vel = np.random.random((10, 10, 3))

        t = Trajectory()
        t.set_atoms(Atoms('H'*10))
        t.set_positions(pos)
        t.set_velocities(vel)
        t.set_forces(frc)

        self.assertTrue(np.array_equal(pos, t.get_positions()))
        self.assertTrue(np.array_equal(vel, t.get_velocities()))
        self.assertTrue(np.array_equal(frc, t.get_forces()))

        atoms_step_3 = t.get_step_atoms(3)

        from ase.units import fs
        self.assertTrue(np.array_equal(atoms_step_3.get_positions(), pos[3]))
        # ASE velocities are Angstrom per ASE time unit.
        np.testing.assert_allclose(atoms_step_3.get_velocities() * fs,
                                   vel[3])

    def test_store_and_reload(self):
        import numpy as np
        import tempfile
        from ase import Atoms
        from samos.trajectory import Trajectory
        pos = np.random.random((10, 10, 3))
        vel = np.random.random((10, 10, 3))
        frc = np.random.random((10, 10, 3))
        xtr = np.random.random(10)
        t = Trajectory()
        t.set_atoms(Atoms('H'*10))
        t.set_positions(pos)
        t.set_velocities(vel)
        t.set_forces(frc)
        t.set_array('extra', xtr)
        with tempfile.NamedTemporaryFile() as f:
            t.save(f.name)
            tnew = Trajectory.load_file(f.name)

        self.assertTrue(np.array_equal(pos, tnew.get_positions()))
        self.assertTrue(np.array_equal(vel, tnew.get_velocities()))
        self.assertTrue(np.array_equal(frc, tnew.get_forces()))
        self.assertTrue(np.array_equal(xtr, tnew.get_array('extra')))

    def test_compatibility(self):
        from samos.trajectory import (
            Trajectory, check_trajectory_compatibility,
            IncompatibleTrajectoriesException)
        from ase import Atoms
        atoms1 = Atoms('H'*10+'O')
        atoms2 = Atoms('H'*11+'O')
        atoms3 = Atoms('O'+'H'*10)
        t1 = Trajectory(atoms=atoms1, timestep=1.)
        t2 = Trajectory(atoms=atoms2, timestep=1.)
        t3 = Trajectory(atoms=atoms3, timestep=1.)
        t4 = Trajectory(atoms=atoms3.copy(), timestep=1.)

        with self.assertRaises(IncompatibleTrajectoriesException):
            check_trajectory_compatibility([t1, t2])
        with self.assertRaises(IncompatibleTrajectoriesException):
            check_trajectory_compatibility([t2, t3])
        with self.assertRaises(IncompatibleTrajectoriesException):
            check_trajectory_compatibility([t1, t3])
        with self.assertRaises(TypeError):
            check_trajectory_compatibility([t1, t3, 3])
        self.assertTrue(check_trajectory_compatibility([t3, t4]))
        t4.set_timestep(3)
        with self.assertRaises(IncompatibleTrajectoriesException):
            self.assertTrue(check_trajectory_compatibility([t3, t4]))

    def test_store_and_reload_preserves_array_names(self):
        """Regression: load_file used rstrip('.npy'), which strips a
        character set rather than a suffix, so 'potential_energy.npy'
        came back as 'potential_energ'."""
        import numpy as np
        import tempfile
        from ase import Atoms
        from samos.trajectory import Trajectory
        t = Trajectory()
        t.set_atoms(Atoms('H'*4))
        t.set_positions(np.random.random((10, 4, 3)))
        t.set_pot_energies(np.arange(10.0))
        # names ending in any of '.npy' are the ones rstrip mangles
        t.set_array('energy', np.arange(10.0))
        t.set_array('nanny', np.arange(10.0))
        with tempfile.NamedTemporaryFile() as f:
            t.save(f.name)
            tnew = Trajectory.load_file(f.name)

        self.assertEqual(t.get_arraynames(), tnew.get_arraynames())
        self.assertTrue(np.array_equal(
            t.get_array(t._POT_ENER_KEY), tnew.get_array(t._POT_ENER_KEY)))

    def test_set_array_check_existing_raises_valueerror(self):
        """Regression: the duplicate-name branch called '...'.formamt(),
        so it raised AttributeError instead of ValueError."""
        import numpy as np
        from samos.utils.attributed_array import AttributedArray
        a = AttributedArray()
        a.set_array('x', np.arange(5))
        with self.assertRaises(ValueError):
            a.set_array('x', np.arange(5), check_existing=True)


class TestArrayShapeGuards(unittest.TestCase):
    """The wanted_shape_1 / wanted_shape_2 guards indexed into
    array.shape before confirming the rank, so a too-flat array raised a
    bare IndexError from the guard rather than a message saying what was
    wrong."""

    def setUp(self):
        from samos.utils.attributed_array import AttributedArray
        self.a = AttributedArray()

    def test_rank_too_low_reports_the_rank(self):
        import numpy as np
        with self.assertRaises(IndexError) as cm:
            self.a.set_array('x', np.arange(5), wanted_shape_1=3)
        msg = str(cm.exception)
        self.assertIn('dimension', msg)
        self.assertIn('1', msg)

    def test_wrong_size_still_rejected(self):
        import numpy as np
        with self.assertRaises(IndexError):
            self.a.set_array('x', np.zeros((4, 2)), wanted_shape_1=3)

    def test_correct_shape_accepted(self):
        import numpy as np
        self.a.set_array('x', np.zeros((4, 3, 3)), wanted_shape_len=3,
                         wanted_shape_1=3, wanted_shape_2=3)
        self.assertIn('x', self.a.get_arraynames())

    def test_wrong_rank_reports_both_ranks(self):
        import numpy as np
        with self.assertRaises(TypeError) as cm:
            self.a.set_array('x', np.zeros((4, 3)), wanted_shape_len=3)
        self.assertIn('3', str(cm.exception))


class TestAttributedArrayRoundTrip(unittest.TestCase):
    """Regression: load_file read cls._ATOMS_FILENAME, which only exists
    on Trajectory, so no plain AttributedArray or TimeSeries result
    could ever be reloaded.  Atoms handling now lives in a Trajectory
    _load_extra hook mirroring _save_atoms."""

    def _round_trip(self, obj):
        import tempfile
        with tempfile.NamedTemporaryFile() as f:
            obj.save(f.name)
            return type(obj).load_file(f.name)

    def test_attributed_array_round_trip(self):
        import numpy as np
        from samos.utils.attributed_array import AttributedArray
        a = AttributedArray()
        a.set_array('x', np.arange(5.))
        a.set_attr('note', 'hello')
        b = self._round_trip(a)
        self.assertTrue(np.array_equal(a.get_array('x'), b.get_array('x')))
        self.assertEqual(b.get_attr('note'), 'hello')

    def test_time_series_round_trip(self):
        import numpy as np
        from samos.analysis.dynamics import TimeSeries
        ts = TimeSeries()
        ts.set_array('msd_isotropic_H_mean', np.linspace(0., 1., 7))
        ts.set_attr('timestep_fs', 1.0)
        back = self._round_trip(ts)
        self.assertTrue(np.array_equal(
            ts.get_array('msd_isotropic_H_mean'),
            back.get_array('msd_isotropic_H_mean')))
        self.assertEqual(back.get_attr('timestep_fs'), 1.0)

    def test_trajectory_still_restores_atoms(self):
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        t = Trajectory()
        t.set_atoms(Atoms('H2O2'))
        t.set_positions(np.random.random((6, 4, 3)))
        back = self._round_trip(t)
        self.assertIsNotNone(back.get_atoms())
        self.assertEqual(list(back.get_types()), list(t.get_types()))
        self.assertTrue(np.array_equal(
            t.get_positions(), back.get_positions()))

    def test_trajectory_restores_its_step_count(self):
        # Regression: load_file restores arrays with set_array's
        # default check_nstep=False, so the step counter it normally
        # fills stayed unset and nstep came back None on a trajectory
        # whose arrays were all present.
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        t = Trajectory()
        t.set_atoms(Atoms('H2O2'))
        t.set_positions(np.random.random((6, 4, 3)))
        self.assertEqual(self._round_trip(t).nstep, 6)


class TestFromAtomsRefusesMismatchedFrames(unittest.TestCase):
    """
    from_atoms used to try to repair a symbol-list mismatch by sorting
    each frame by atomic number.  That makes the symbol lists agree
    without making atom i the same atom, so it could accept frames it
    had silently scrambled.  It now refuses, and such frames are a
    StructureList instead.
    """

    def test_differing_frames_are_refused(self):
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        frames = [Atoms('Si2O4', positions=np.zeros((6, 3))),
                  Atoms('Si3O6', positions=np.zeros((9, 3)))]
        with self.assertRaises(ValueError) as ctx:
            Trajectory.from_atoms(frames)
        self.assertIn('StructureList', str(ctx.exception))

    def test_reordered_frames_are_no_longer_silently_accepted(self):
        # One motionless structure written two ways.  The old repair
        # sorted both to H H O and reported a displacement of 1 A for
        # two of the three atoms -- motion that never happened.
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        f1 = Atoms('HOH', positions=[[0., 0, 0], [10., 0, 0], [1., 0, 0]],
                   cell=np.eye(3) * 20, pbc=True)
        f2 = Atoms('HHO', positions=[[1., 0, 0], [0., 0, 0], [10., 0, 0]],
                   cell=np.eye(3) * 20, pbc=True)
        with self.assertRaises(ValueError):
            Trajectory.from_atoms([f1, f2])

    def test_the_input_list_is_not_modified(self):
        # The repair reordered the caller's atoms in place, so a failed
        # call left the frames permuted behind it.
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        f1 = Atoms('HOH', positions=[[0., 0, 0], [10., 0, 0], [1., 0, 0]])
        f2 = Atoms('HHO', positions=[[1., 0, 0], [0., 0, 0], [10., 0, 0]])
        before = [a.get_chemical_symbols() for a in (f1, f2)]
        with self.assertRaises(ValueError):
            Trajectory.from_atoms([f1, f2])
        self.assertEqual([a.get_chemical_symbols() for a in (f1, f2)],
                         before)

    def test_matching_frames_still_work(self):
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        rng = np.random.default_rng(3)
        frames = [Atoms('Li2O4', positions=rng.random((6, 3)),
                        cell=np.eye(3) * 5.0, pbc=True)
                  for _ in range(4)]
        traj = Trajectory.from_atoms(frames)
        self.assertEqual(traj.nstep, 4)
        self.assertEqual(list(traj.get_types()),
                         ['Li', 'Li', 'O', 'O', 'O', 'O'])


class TestSingleBohrConstant(unittest.TestCase):
    """bohr_to_ang was defined in four modules with two different
    values; samos.utils.constants is now the only definition."""

    def test_all_modules_agree(self):
        from samos.utils.constants import bohr_to_ang
        from samos.io.xsf import bohr_to_ang as xsf_value
        from samos.utils.units import UNIT_SYSTEMS
        self.assertEqual(xsf_value, bohr_to_ang)
        self.assertEqual(UNIT_SYSTEMS['electron']['l_conv'], bohr_to_ang)

    def test_no_module_redefines_it(self):
        import os
        import re
        root = os.path.join(os.path.dirname(__file__), '..', 'samos')
        offenders = []
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                if not fn.endswith('.py'):
                    continue
                path = os.path.join(dirpath, fn)
                if os.path.samefile(
                        path, os.path.join(root, 'utils', 'constants.py')):
                    continue
                with open(path) as fh:
                    for line in fh:
                        if re.match(r'\s*bohr_to_ang\s*=', line):
                            offenders.append(path)
        self.assertEqual(offenders, [])


class TestSliceSteps(unittest.TestCase):
    """Trajectory.slice_steps, which backs the CLI's --index option."""

    def _traj(self, nstep=12, nat=6):
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        rng = np.random.default_rng(7)
        t = Trajectory(atoms=Atoms('H' * nat), timestep=2.0)
        t.set_positions(rng.random((nstep, nat, 3)))
        t.set_velocities(rng.random((nstep, nat, 3)))
        return t

    def test_arrays_are_sliced(self):
        import numpy as np
        t = self._traj()
        sliced = t.slice_steps(slice(2, 10, 3))
        np.testing.assert_array_equal(
            sliced.get_positions(), t.get_positions()[2:10:3])
        np.testing.assert_array_equal(
            sliced.get_velocities(), t.get_velocities()[2:10:3])
        self.assertEqual(sliced.nstep, 3)

    def test_types_are_per_atom_and_not_sliced(self):
        # nstep equals nat here, so a blanket slice over every array
        # would go unnoticed on shape alone.
        t = self._traj(nstep=6, nat=6)
        t.set_types(['H', 'H', 'H', 'Li', 'Li', 'Li'])
        sliced = t.slice_steps(slice(None, None, 2))
        self.assertEqual(len(sliced.get_types()), 6)
        self.assertEqual(list(sliced.get_types()), list(t.get_types()))
        self.assertEqual(sliced.nstep, 3)

    def test_stride_scales_the_timestep(self):
        t = self._traj()
        self.assertEqual(t.slice_steps(slice(None, None, 4)).get_timestep(),
                         8.0)
        # A negative stride keeps the spacing, only the order changes.
        self.assertEqual(t.slice_steps(slice(None, None, -2)).get_timestep(),
                         4.0)

    def test_contiguous_slice_keeps_the_timestep(self):
        t = self._traj()
        self.assertEqual(t.slice_steps(slice(3, 9)).get_timestep(), 2.0)

    def test_original_is_unchanged(self):
        t = self._traj()
        t.slice_steps(slice(None, None, 2))
        self.assertEqual(t.nstep, 12)
        self.assertEqual(t.get_timestep(), 2.0)

    def test_atoms_are_carried_over(self):
        t = self._traj()
        sliced = t.slice_steps(slice(0, 4))
        self.assertEqual(len(sliced.atoms), len(t.atoms))
        self.assertEqual(sliced.atoms.get_chemical_symbols(),
                         t.atoms.get_chemical_symbols())

    def test_empty_slice_raises(self):
        t = self._traj()
        with self.assertRaises(ValueError):
            t.slice_steps(slice(100, 200))

    def test_non_slice_raises(self):
        t = self._traj()
        with self.assertRaises(TypeError):
            t.slice_steps(3)


class TestConstructorArguments(unittest.TestCase):
    """The constructor used to apply setters in whatever order the
    keywords were typed, so correctness depended on argument order:
    positions before atoms raised 'Types have not been set', and a bare
    3x3 cell before positions raised a TypeError from inside np.tile.
    The keywords are explicit now and applied in dependency order."""

    NAT = 4
    NSTEP = 5

    def _kwargs(self):
        import numpy as np
        from ase import Atoms
        np.random.seed(7)
        return dict(
            atoms=Atoms('H2O2'),
            positions=np.random.random((self.NSTEP, self.NAT, 3)),
            cells=np.eye(3) * 10.,
            timestep=1.5,
        )

    def _fingerprint(self, traj):
        return (
            sorted(traj.get_arraynames()),
            {k: traj.get_array(k).tobytes()
             for k in traj.get_arraynames()},
            traj.get_attrs(),
            list(traj.get_types()),
            traj.nat,
            traj.nstep,
        )

    def test_result_is_independent_of_keyword_order(self):
        """The property the explicit signature establishes.  Only nine
        setters exist, so the four with a dependency between them can
        be tested exhaustively."""
        from itertools import permutations
        from samos.trajectory import Trajectory
        kwargs = self._kwargs()
        reference = None
        for order in permutations(kwargs):
            ordered = {key: kwargs[key] for key in order}
            fingerprint = self._fingerprint(Trajectory(**ordered))
            if reference is None:
                reference = fingerprint
            else:
                self.assertEqual(reference, fingerprint, msg=str(order))

    def test_positions_before_atoms(self):
        """The original report: this raised, the reverse worked."""
        from samos.trajectory import Trajectory
        kwargs = self._kwargs()
        traj = Trajectory(positions=kwargs['positions'],
                          atoms=kwargs['atoms'])
        self.assertEqual(traj.nat, self.NAT)
        self.assertEqual(traj.nstep, self.NSTEP)

    def test_fixed_cell_before_positions(self):
        """A bare 3x3 cell is broadcast over nstep, which positions
        establish, so this is the dependency running the other way."""
        from samos.trajectory import Trajectory
        kwargs = self._kwargs()
        traj = Trajectory(atoms=kwargs['atoms'], cells=kwargs['cells'],
                          positions=kwargs['positions'])
        self.assertEqual(traj.get_cells().shape, (self.NSTEP, 3, 3))

    def test_fixed_cell_without_any_per_step_array(self):
        """Unsatisfiable at any order: there is no step count to
        broadcast over.  Used to raise a TypeError from inside
        np.tile."""
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        with self.assertRaises(ValueError) as ctx:
            Trajectory(atoms=Atoms('H2'), cells=np.eye(3) * 10.)
        self.assertIn('number of steps', str(ctx.exception))

    def test_missing_atom_count_names_the_way_out(self):
        import numpy as np
        from samos.trajectory import Trajectory
        with self.assertRaises(ValueError) as ctx:
            Trajectory(positions=np.zeros((self.NSTEP, self.NAT, 3)))
        self.assertIn('set_atoms', str(ctx.exception))

    def test_misspelled_keyword(self):
        """Was AttributeError naming set_postions, a private method the
        caller never asked for."""
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        with self.assertRaises(TypeError) as ctx:
            Trajectory(atoms=Atoms('H2'),
                       postions=np.zeros((2, 2, 3)))
        self.assertIn('postions', str(ctx.exception))

    def test_analyzers_reject_unknown_keywords(self):
        from samos.analysis.dynamics import DynamicsAnalyzer
        from samos.analysis.rdf import RDF, ADF
        for cls in (DynamicsAnalyzer, RDF, ADF):
            with self.assertRaises(TypeError, msg=cls.__name__) as ctx:
                cls(trajectroy=None)
            self.assertIn('trajectroy', str(ctx.exception))

    def test_attributed_array_takes_no_keywords(self):
        from samos.utils.attributed_array import AttributedArray
        with self.assertRaises(TypeError):
            AttributedArray(array=[1, 2, 3])


class TestWithoutPositions(unittest.TestCase):
    """
    A trajectory of velocities alone, which a dump read without its
    position columns gives.  The VAF and the VDOS run on it; everything
    that follows an atom through the cell says why it cannot.
    """

    def _trajectory(self, nstep=6, nat=3):
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        rng = np.random.default_rng(3)
        t = Trajectory(atoms=Atoms('H' * nat, cell=np.eye(3) * 10),
                       timestep=1.)
        t.set_velocities(rng.normal(0, .1, (nstep, nat, 3)))
        return t

    def test_it_knows_it_has_none(self):
        t = self._trajectory()
        self.assertFalse(t.has_positions)
        self.assertEqual(t.nstep, 6)
        self.assertEqual(t.nat, 3)

    def test_asking_for_them_says_why(self):
        with self.assertRaises(ValueError) as ctx:
            self._trajectory().get_positions()
        self.assertIn('no positions', str(ctx.exception))

    def test_the_two_that_derive_from_them_are_refused(self):
        t = self._trajectory()
        with self.assertRaises(ValueError):
            t.recenter()
        with self.assertRaises(ValueError):
            t.calculate_velocities_from_positions(overwrite=True)

    def test_no_frame_is_handed_out_as_a_structure(self):
        t = self._trajectory()
        for call in (lambda: t.get_step_atoms(0),
                     lambda: t.get_ase_trajectory()):
            with self.assertRaises(ValueError) as ctx:
                call()
            self.assertIn('no positions', str(ctx.exception))

    def test_slicing_keeps_what_is_there(self):
        import numpy as np
        t = self._trajectory()
        sliced = t.slice_steps(slice(None, None, 2))
        self.assertFalse(sliced.has_positions)
        self.assertEqual(sliced.nstep, 3)
        np.testing.assert_array_equal(sliced.get_velocities(),
                                      t.get_velocities()[::2])

    def test_it_survives_save_and_load(self):
        import os
        import tempfile
        import numpy as np
        from samos.trajectory import Trajectory
        t = self._trajectory()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'traj.tar.gz')
            t.save(path)
            loaded = Trajectory.load_file(path)
        self.assertFalse(loaded.has_positions)
        self.assertEqual(loaded.nstep, 6)
        np.testing.assert_array_equal(loaded.get_velocities(),
                                      t.get_velocities())


class TestFromAtomsVelocities(unittest.TestCase):
    """
    What from_atoms makes of the velocities a frame carries.

    ASE has no name mapping for an extxyz velocities column, so the
    column arrives as a plain array while get_velocities reads momenta
    and returns zeros.
    """

    def _frames(self, nstep=4, seed=7):
        import numpy as np
        from ase import Atoms
        rng = np.random.default_rng(seed)
        frames = []
        for _ in range(nstep):
            atoms = Atoms('H2O3', cell=np.eye(3) * 8.0, pbc=True)
            atoms.set_positions(rng.random((5, 3)) * 8.0)
            frames.append(atoms)
        velocities = rng.normal(scale=0.01, size=(nstep, 5, 3))
        return frames, velocities

    def test_an_extxyz_velocities_column_is_read(self):
        import os
        import tempfile
        import numpy as np
        from ase.io import read, write
        from samos.trajectory import Trajectory
        frames, velocities = self._frames()
        for atoms, vel in zip(frames, velocities):
            atoms.set_array('velocities', vel)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'vel.extxyz')
            write(path, frames, format='extxyz')
            with open(path) as handle:
                self.assertIn('velocities:R:3', handle.read())
            back = read(path, format='extxyz', index=':')
        traj = Trajectory.from_atoms(back)
        np.testing.assert_allclose(traj.get_velocities(), velocities,
                                   rtol=0, atol=1e-7)

    def test_a_zero_velocity_column_is_not_stored(self):
        import numpy as np
        from samos.trajectory import Trajectory
        frames, _ = self._frames()
        for atoms in frames:
            atoms.set_array('velocities', np.zeros((5, 3)))
        traj = Trajectory.from_atoms(frames)
        self.assertNotIn('velocities', traj.get_arraynames())

    def test_an_extxyz_samos_wrote_reads_back_unchanged(self):
        """
        The write side hands ASE a velocity in ASE time units, so the
        two directions have to agree on the factor.
        """
        import os
        import tempfile
        import numpy as np
        from ase import Atoms
        from ase.io import read, write
        from samos.trajectory import Trajectory
        rng = np.random.default_rng(17)
        velocities = rng.normal(scale=0.01, size=(4, 5, 3))
        traj = Trajectory(
            atoms=Atoms('H2O3', cell=np.eye(3) * 8.0, pbc=True),
            positions=rng.random((4, 5, 3)) * 8.0,
            velocities=velocities)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'out.extxyz')
            write(path, traj.get_ase_trajectory(), format='extxyz')
            with open(path) as handle:
                self.assertIn('momenta:R:3', handle.read())
            back = Trajectory.from_atoms(read(path, format='extxyz',
                                              index=':'))
        np.testing.assert_allclose(back.get_velocities(), velocities,
                                   rtol=0, atol=1e-7)

    def test_momenta_are_converted_from_ase_time_units(self):
        import numpy as np
        from ase.units import fs
        from samos.trajectory import Trajectory
        frames, velocities = self._frames()
        for atoms, vel in zip(frames, velocities):
            atoms.set_momenta(atoms.get_masses()[:, None] * vel / fs)
        traj = Trajectory.from_atoms(frames)
        np.testing.assert_allclose(traj.get_velocities(), velocities,
                                   rtol=1e-10, atol=0)


class TestRemoveAngularMomentum(unittest.TestCase):
    """
    get_velocities(remove_angular_momentum=True), which went untested
    until NumPy 2 stopped reading a stacked right-hand side as a stack
    of vectors and broke the solve it rests on.
    """

    def _spinning(self, nstep=5, seed=11):
        """
        A body turning about its centre of mass, and the velocity it
        was given.
        """
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        rng = np.random.default_rng(seed)
        atoms = Atoms('H2O3', cell=np.eye(3) * 20.0,
                      pbc=False)
        pos = rng.normal(scale=2.0, size=(5, 3))
        masses = atoms.get_masses()
        pos -= np.einsum('i,ic->c', masses, pos) / masses.sum()
        atoms.set_positions(pos)
        velocities = np.cross(np.array([0.03, -0.02, 0.05]), pos)
        traj = Trajectory(
            atoms=atoms,
            positions=np.repeat(pos[None], nstep, axis=0),
            velocities=np.repeat(velocities[None], nstep, axis=0))
        return traj, velocities

    def test_a_rigid_rotation_is_removed(self):
        import numpy as np
        traj, _ = self._spinning()
        corrected = traj.get_velocities(remove_angular_momentum=True)
        self.assertEqual(corrected.shape, (5, 5, 3))
        np.testing.assert_allclose(corrected, 0.0, rtol=0, atol=1e-12)

    def test_motion_without_angular_momentum_is_left_alone(self):
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        rng = np.random.default_rng(13)
        atoms = Atoms('H2O3', cell=np.eye(3) * 20.0,
                      pbc=False)
        pos = rng.normal(scale=2.0, size=(5, 3))
        masses = atoms.get_masses()
        pos -= np.einsum('i,ic->c', masses, pos) / masses.sum()
        atoms.set_positions(pos)
        # A radial field carries no angular momentum.
        traj = Trajectory(atoms=atoms,
                          positions=np.repeat(pos[None], 4, axis=0),
                          velocities=np.repeat((0.01 * pos)[None], 4,
                                               axis=0))
        np.testing.assert_allclose(
            traj.get_velocities(remove_angular_momentum=True),
            traj.get_velocities(), rtol=0, atol=1e-12)

    def test_the_stored_array_is_untouched(self):
        import numpy as np
        traj, velocities = self._spinning()
        traj.get_velocities(remove_angular_momentum=True)
        np.testing.assert_array_equal(
            traj.get_velocities(), np.repeat(velocities[None], 5, axis=0))

    def test_a_uniform_translation_is_left_alone(self):
        """
        A translating body carries no angular momentum about its own
        centre of mass, however far that centre sits from the origin.
        """
        import numpy as np
        traj = _body(50.0 + _cloud(5, seed=5),
                     np.tile([0.01, -0.004, 0.002], (5, 1)))
        np.testing.assert_allclose(
            traj.get_velocities(remove_angular_momentum=True),
            traj.get_velocities(), rtol=0, atol=1e-12)

    def test_a_spin_about_a_displaced_centre_is_removed(self):
        import numpy as np
        pos = 50.0 + _cloud(5, seed=7)
        com = _com(pos)
        traj = _body(pos, np.cross([0.03, -0.02, 0.05], pos - com))
        np.testing.assert_allclose(
            traj.get_velocities(remove_angular_momentum=True),
            0.0, rtol=0, atol=1e-12)

    def test_a_translating_diatomic_is_left_alone(self):
        """
        A linear molecule has no moment of inertia about its own axis,
        so the inertia tensor about its centre of mass is singular.
        """
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        atoms = Atoms('HF', cell=np.eye(3) * 20.0, pbc=False)
        pos = np.array([[10.0, 10.0, 10.0], [10.5, 10.6, 10.4]])
        atoms.set_positions(pos)
        vel = np.tile([0.01, 0.0, 0.0], (2, 1))
        traj = Trajectory(atoms=atoms,
                          positions=np.repeat(pos[None], 3, axis=0),
                          velocities=np.repeat(vel[None], 3, axis=0))
        np.testing.assert_allclose(
            traj.get_velocities(remove_angular_momentum=True),
            np.repeat(vel[None], 3, axis=0), rtol=0, atol=1e-12)

    def test_a_periodic_cell_warns(self):
        import numpy as np
        pos = _cloud(5, seed=7)
        traj = _body(pos, np.cross([0.03, -0.02, 0.05], pos), pbc=True)
        with self.assertWarns(UserWarning) as caught:
            traj.get_velocities(remove_angular_momentum=True)
        self.assertIn('periodic', str(caught.warning))


def _cloud(nat, seed, scale=2.0):
    """A cloud of *nat* positions with its centre of mass at the origin."""
    import numpy as np
    rng = np.random.default_rng(seed)
    pos = rng.normal(scale=scale, size=(nat, 3))
    return pos - _com(pos)


def _com(pos, symbols='H2O3'):
    import numpy as np
    from ase import Atoms
    masses = Atoms(symbols).get_masses()
    return np.einsum('i,ic->c', masses, pos) / masses.sum()


def _body(pos, vel, nstep=3, pbc=False, symbols='H2O3'):
    """A trajectory repeating one set of positions and velocities."""
    import numpy as np
    from ase import Atoms
    from samos.trajectory import Trajectory
    atoms = Atoms(symbols, cell=np.eye(3) * 200.0, pbc=pbc)
    atoms.set_positions(pos)
    return Trajectory(atoms=atoms,
                      positions=np.repeat(pos[None], nstep, axis=0),
                      velocities=np.repeat(vel[None], nstep, axis=0))


class TestRigidBodyMotion(unittest.TestCase):
    """
    get_rigid_body_motion, which says how much of the kinetic energy
    sits in the motion of the system as a whole.
    """

    def test_a_drifting_system_is_all_translation(self):
        import numpy as np
        traj = _body(_cloud(5, seed=9),
                     np.tile([0.01, -0.004, 0.002], (5, 1)))
        translation, rotation = traj.get_rigid_body_motion()
        self.assertAlmostEqual(translation, 1.0, places=12)
        self.assertAlmostEqual(rotation, 0.0, places=12)

    def test_a_spinning_system_is_all_rotation(self):
        import numpy as np
        pos = _cloud(5, seed=9)
        traj = _body(pos, np.cross([0.03, -0.02, 0.05], pos))
        translation, rotation = traj.get_rigid_body_motion()
        self.assertAlmostEqual(translation, 0.0, places=12)
        self.assertAlmostEqual(rotation, 1.0, places=12)

    def test_a_periodic_cell_reports_no_rotation(self):
        import numpy as np
        traj = _body(_cloud(5, seed=9),
                     np.tile([0.01, -0.004, 0.002], (5, 1)), pbc=True)
        translation, rotation = traj.get_rigid_body_motion()
        self.assertAlmostEqual(translation, 1.0, places=12)
        self.assertIsNone(rotation)

    def test_wrapped_positions_report_no_rotation(self):
        import numpy as np
        traj = _body(_cloud(5, seed=9),
                     np.tile([0.01, -0.004, 0.002], (5, 1)))
        traj.set_positions_wrapped(True)
        self.assertIsNone(traj.get_rigid_body_motion()[1])

    def test_a_thermal_system_sits_near_the_equipartition_share(self):
        """
        The translation and the rotation of the system as a whole are
        3 degrees of freedom each out of 3*nat, so a thermal sample
        puts 1/nat of the kinetic energy in each.
        """
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        nat, nstep = 60, 300
        rng = np.random.default_rng(21)
        atoms = Atoms('H{}'.format(nat), cell=np.eye(3) * 50.0,
                      pbc=False)
        pos = rng.normal(scale=3.0, size=(nat, 3))
        atoms.set_positions(pos)
        traj = Trajectory(
            atoms=atoms,
            positions=np.repeat(pos[None], nstep, axis=0),
            velocities=rng.normal(scale=0.01, size=(nstep, nat, 3)))
        translation, rotation = traj.get_rigid_body_motion()
        for share in (translation, rotation):
            self.assertGreater(share, 0.3 / nat)
            self.assertLess(share, 3.0 / nat)

    def test_the_stored_arrays_are_untouched(self):
        import numpy as np
        pos = _cloud(5, seed=9)
        vel = np.tile([0.01, -0.004, 0.002], (5, 1))
        traj = _body(pos, vel)
        traj.get_rigid_body_motion()
        np.testing.assert_array_equal(traj.get_positions()[0], pos)
        np.testing.assert_array_equal(traj.get_velocities()[0], vel)


class TestWrappedPositions(unittest.TestCase):
    """
    Everything that follows an atom from one frame to the next, or
    takes a centre of mass, refuses positions that are wrapped into
    the cell.  The velocities themselves are unaffected and are still
    served.
    """

    def _trajectory(self, nstep=10, nat=4, seed=3, wrapped=True):
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        rng = np.random.default_rng(seed)
        return Trajectory(
            atoms=Atoms('H2O2', cell=np.eye(3) * 10, pbc=True),
            timestep=1.,
            positions=rng.random((nstep, nat, 3)) * 10,
            velocities=rng.normal(0, .01, (nstep, nat, 3)),
            positions_wrapped=wrapped)

    def test_deriving_velocities_refuses_them(self):
        with self.assertRaises(ValueError) as ctx:
            self._trajectory().calculate_velocities_from_positions(
                overwrite=True)
        self.assertIn('wrapped', str(ctx.exception))
        self.assertIn('ix iy iz', str(ctx.exception))

    def test_recentering_refuses_them(self):
        with self.assertRaises(ValueError):
            self._trajectory().recenter()

    def test_removing_the_angular_momentum_refuses_them(self):
        with self.assertRaises(ValueError):
            self._trajectory().get_velocities(
                remove_angular_momentum=True)

    def test_the_velocities_themselves_are_still_served(self):
        traj = self._trajectory()
        self.assertEqual(traj.get_velocities().shape, (10, 4, 3))

    def test_the_positions_themselves_are_still_served(self):
        traj = self._trajectory()
        self.assertEqual(traj.get_positions().shape, (10, 4, 3))

    def test_an_unmarked_trajectory_is_left_alone(self):
        import warnings
        traj = self._trajectory(wrapped=False)
        self.assertFalse(traj.positions_wrapped)
        traj.recenter()
        # The fixture is periodic, which the removal warns about.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            traj.get_velocities(remove_angular_momentum=True)
class TestTemporaryDirectories(unittest.TestCase):
    """
    One staging directory per call was left behind by every save, at
    the full uncompressed size of the arrays.
    """

    def _trajectory(self):
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        traj = Trajectory()
        traj.set_atoms(Atoms('H4'))
        traj.set_positions(np.zeros((5, 4, 3)))
        traj.set_velocities(np.ones((5, 4, 3)))
        return traj

    def _run_under_an_empty_tempdir(self, call):
        """
        Call *call* with ``tempfile.tempdir`` pointing at a directory
        of its own and return what is in there afterwards.
        """
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as own:
            previous = tempfile.tempdir
            tempfile.tempdir = own
            try:
                call(os.path.join(own, 'traj.tar.gz'))
                return os.listdir(own)
            finally:
                tempfile.tempdir = previous

    def test_save_leaves_nothing_behind(self):
        traj = self._trajectory()
        left = self._run_under_an_empty_tempdir(traj.save)
        self.assertEqual(left, ['traj.tar.gz'])

    def test_load_file_leaves_nothing_behind(self):
        import numpy as np
        from samos.trajectory import Trajectory
        traj = self._trajectory()
        read = []

        def save_and_load(path):
            traj.save(path)
            read.append(Trajectory.load_file(path))

        left = self._run_under_an_empty_tempdir(save_and_load)
        self.assertEqual(left, ['traj.tar.gz'])
        self.assertTrue(np.array_equal(traj.get_positions(),
                                       read[0].get_positions()))


if __name__ == '__main__':
    unittest.main()
