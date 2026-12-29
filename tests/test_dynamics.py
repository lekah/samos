# -*- coding: utf-8 -*-

import io
import os
import re
import unittest
import warnings
from contextlib import redirect_stdout
import numpy as np
from ase import Atoms
from samos.trajectory import Trajectory


class TestRecenter(unittest.TestCase):
    """Tests for Trajectory.recenter().

    It replaced the Fortran recenter_positions / recenter_velocities,
    which have since been deleted.  The cross-check against them went
    too; what is left states the property directly, which is the
    stronger test anyway: the centre of mass must come out at zero."""

    def _make_trajectory(self, seed=42):
        rng = np.random.default_rng(seed)
        # 5 atoms (3 H, 2 O), 20 steps
        atoms = Atoms('H3O2')
        pos = rng.random((20, 5, 3))
        vel = rng.random((20, 5, 3))
        t = Trajectory(atoms=atoms, timestep=1.0)
        t.set_positions(pos)
        t.set_velocities(vel)
        return t

    def _weighted_com(self, array, rel_masses):
        """array: (nstep, nat, 3), rel_masses: (nat,) normalised"""
        return np.einsum('a,sac->sc', rel_masses, array)  # (nstep, 3)

    def test_recenter_full_com_is_zero(self):
        t = self._make_trajectory()
        masses = t.atoms.get_masses()
        rel_masses = masses / masses.sum()

        t.recenter()

        com_pos = self._weighted_com(t.get_positions(), rel_masses)
        com_vel = self._weighted_com(t.get_velocities(), rel_masses)
        np.testing.assert_allclose(com_pos, 0.0, atol=1e-12)
        np.testing.assert_allclose(com_vel, 0.0, atol=1e-12)

    def test_recenter_geometric_com_is_zero(self):
        t = self._make_trajectory()
        nat = len(t.atoms)
        rel_masses = np.ones(nat) / nat

        t.recenter(mode='geometric')

        com_pos = self._weighted_com(t.get_positions(), rel_masses)
        np.testing.assert_allclose(com_pos, 0.0, atol=1e-12)

    def test_recenter_sublattice_com_is_zero(self):
        """Only the O sublattice COM should be zeroed."""
        t = self._make_trajectory()
        masses = t.atoms.get_masses()
        # O atoms are indices 3 and 4 in 'H3O2'
        factors = np.array([0, 0, 0, 1, 1], dtype=float)
        rel_masses = (factors * masses) / (factors * masses).sum()

        t.recenter(sublattice=['O'])

        com_pos = self._weighted_com(t.get_positions(), rel_masses)
        np.testing.assert_allclose(com_pos, 0.0, atol=1e-12)


class TestDynamics(unittest.TestCase):
    """
    stepsize_tau used to subsample time origins for speed; the FFT
    rewrite (issue #1) made that unnecessary, so it is now ignored
    (issue #6) and no longer passed here. Dropping it from the vaf
    and msd_iso_dec calls changed their reference values -- every
    origin is used now instead of one in twenty -- by up to ~11% on
    the (3,3) diffusion tensor's off-diagonal terms, and, for VAF, up
    to several-fold on H's std/sem (H moves faster and more
    intricately than O, so its statistics were more sensitive to
    heavy subsampling). Both are a real, expected improvement from
    better statistics, not a bug: verified by comparing the new numpy
    engine against samos.lib.mdutils directly, at stepsize_tau=1 on
    this exact trajectory, to roundoff. msd_iso needed no change: it
    never passed stepsize_tau to begin with.
    """

    def test_1(self):
        def compare_values(val1, val2, label):
            # print("Comparing {}: {} vs {}".format(label, val1, val2))
            # check if they are floats and compare approximately:
            if isinstance(val1, float) or isinstance(val2, float):
                if not np.isclose(val1, val2, atol=1e-6):
                    print(f"Float mismatch at '{label}': {val1} != {val2}")
                    return False
            elif isinstance(val1, (list, tuple, np.ndarray)
                            ) and isinstance(
                                val2, (list, tuple, np.ndarray)):
                if len(val1) != len(val2):
                    print(
                        "Length mismatch at "
                        f"'{label}': {len(val1)} != {len(val2)}")
                    return False
                for i, (v1, v2) in enumerate(zip(val1, val2)):
                    if not compare_values(v1, v2, f"{label}[{i}]"):
                        return False
            elif val1 != val2:
                print(f"Value mismatch at '{label}': {val1} != {val2}")
                return False
            return True

        def compare_dicts(d1, d2, name, path=''):
            """Recursively compare two dictionaries and print differences."""
            for key in d1:
                if key not in d2:
                    print(f"Key '{path + key}' missing in second dict")
                    return False
                val1 = d1[key]
                val2 = d2[key]
                if isinstance(val1, dict) and isinstance(val2, dict):
                    if not compare_dicts(val1, val2, name, path + key + '.'):
                        return False
                # not lists but iterable:
                elif hasattr(val1, '__iter__') and hasattr(val2, '__iter__'):
                    # loop and use compare_values for each element:
                    for i, (v1, v2) in enumerate(zip(val1, val2
                                                     )):
                        if not compare_values(v1, v2,
                                              f"{path + key}[{i}] in {name}"):
                            return False
                else:
                    if not compare_values(val1, val2,
                                          f"{path + key} in {name}"):
                        return False
                # check if these are floats and compare approximately:
            for key in d2:
                if key not in d1:
                    print(f"Key '{path + key}' missing in first dict")
                    return False
            return True
        from samos.trajectory import Trajectory
        from samos.analysis.dynamics import DynamicsAnalyzer
        from samos.utils.constants import bohr_to_ang
        import json
        t = Trajectory.load_file('data/H2O-64-300K.tar.gz')
        t.recenter()
        t.rescale_array(t._VELOCITIES_KEY, bohr_to_ang)
        t.rescale_array(t._POSITIONS_KEY, bohr_to_ang)
        d = DynamicsAnalyzer(verbosity=0)

        d.set_trajectories(t)

        pws = d.get_power_spectrum(smoothing=1, nr_of_blocks=6)

        vaf = d.get_vaf(t_start_fit=2., t_end_fit=4., t_unit='ps',
                        nr_of_blocks=12, species_of_interest=['O', 'H'])

        msd_iso = d.get_msd(
            t_start_fit=2., t_end_fit=4.,
            # block_length_dt=640 @ 12.5 fs/step = 8 ps
            block_length=8., t_unit='ps',
            species_of_interest=['O', 'H'])

        msd_iso_dec = d.get_msd(
            t_start_fit=2., t_end_fit=4., t_unit='ps',
            nr_of_blocks=12, decomposed=True)

        for attributed_array, name in ((msd_iso, 'msd_iso'),
                                       (msd_iso_dec, 'msd_iso_dec'),
                                       (vaf, 'vaf'), (pws, 'pws')):
            attrs = attributed_array.get_attrs()
            # ~ with open('ref/{}_H2O-64-300K.json'.format(name), 'w') as f:
            # ~ json.dump(attrs , f)
            with open('ref/{}_H2O-64-300K.json'.format(name), 'r') as f:
                ref_attrs = json.load(f)
            if ref_attrs != attrs:
                # compare key by key and value by value.
                # Since the dictionary is nested, I need a
                # recursive function to compare them.
                result = compare_dicts(ref_attrs, attrs, name)
                if not result:
                    self.fail(f"Attributes of {name} do not match reference.")


class TestMSDSingleBlock(unittest.TestCase):
    """A species with a single block has no spread to report, so the
    std/sem arrays are filled with NaN.  Regression: that path used
    np.NaN, which NumPy 2.0 removed, so any single-block MSD raised
    AttributeError.  Every other test here uses several blocks."""

    def _make_trajectory(self, seed=7, nstep=200, nat=4):
        rng = np.random.default_rng(seed)
        atoms = Atoms('H2O2')
        pos = np.cumsum(rng.normal(0., 0.1, (nstep, nat, 3)), axis=0)
        return Trajectory(atoms=atoms, positions=pos, timestep=1.)

    def test_single_block_msd_fills_nan(self):
        from samos.analysis.dynamics import DynamicsAnalyzer
        d = DynamicsAnalyzer(trajectories=[self._make_trajectory()],
                             verbosity=0)
        msd = d.get_msd(t_end_fit=100, t_unit='dt', nr_of_blocks=1)

        for species in ('H', 'O'):
            std = msd.get_array('msd_isotropic_{}_std'.format(species))
            sem = msd.get_array('msd_isotropic_{}_sem'.format(species))
            self.assertTrue(np.all(np.isnan(std)))
            self.assertTrue(np.all(np.isnan(sem)))
            mean = msd.get_array('msd_isotropic_{}_mean'.format(species))
            self.assertTrue(np.all(np.isfinite(mean)))
            attrs = msd.get_attr(species)
            self.assertTrue(np.isfinite(attrs['diffusion_mean_cm2_s']))
            self.assertTrue(np.isnan(attrs['diffusion_std_cm2_s']))
            self.assertTrue(np.isnan(attrs['diffusion_sem_cm2_s']))


class TestCenterOfMassAndKineticEnergies(unittest.TestCase):
    """Regression: DynamicsAnalyzer read self._atoms, which
    set_trajectories never assigns, so do_com and get_kinetic_energies
    both raised AttributeError -- reported as 'please call
    set_trajectories', which the caller had already done."""

    def _make_trajectory(self, seed=11, nstep=400):
        rng = np.random.default_rng(seed)
        # 2 H (light, fast) and 2 O (heavy, slow)
        atoms = Atoms('H2O2')
        steps = rng.normal(0., 1., (nstep, 4, 3))
        steps[:, :2, :] *= 0.20   # H
        steps[:, 2:, :] *= 0.05   # O
        pos = np.cumsum(steps, axis=0)
        t = Trajectory(atoms=atoms, timestep=1.)
        t.set_positions(pos)
        t.calculate_velocities_from_positions()
        return t

    def _analyzer(self, **kwargs):
        from samos.analysis.dynamics import DynamicsAnalyzer
        return DynamicsAnalyzer(trajectories=[self._make_trajectory()],
                                verbosity=0, **kwargs)

    def test_do_com_msd_runs(self):
        d = self._analyzer()
        msd = d.get_msd(t_end_fit=100, t_unit='dt', nr_of_blocks=4,
                        do_com=True)
        for species in ('H', 'O'):
            mean = msd.get_array('msd_isotropic_{}_mean'.format(species))
            self.assertTrue(np.all(np.isfinite(mean)))

    def test_do_com_msd_is_species_resolved(self):
        """The COM must be built from the species being analysed.  With
        factors=[1]*nat it was the COM of the whole system, so every
        species differed only by a constant prefactor."""
        d = self._analyzer()
        msd = d.get_msd(t_end_fit=100, t_unit='dt', nr_of_blocks=4,
                        do_com=True)
        h = msd.get_array('msd_isotropic_H_mean')
        o = msd.get_array('msd_isotropic_O_mean')
        # Same atom count, so a whole-system COM would make these two
        # curves identical.  H diffuses faster here by construction.
        self.assertFalse(np.allclose(h, o))
        self.assertGreater(h[-1], o[-1])

    def test_do_com_ignores_atom_indices(self):
        """atom_indices picks out individual atoms, and do_com leaves
        none -- the species has been collapsed onto a single centre of
        mass.  The filter used to run anyway and emptied the selection
        whenever atom_indices did not happen to contain index 1, which
        handed the Fortran kernel zero atoms."""
        d = self._analyzer()
        kw = dict(t_end_fit=100, t_unit='dt', nr_of_blocks=4, do_com=True)
        plain = d.get_msd(**kw)
        filtered = d.get_msd(atom_indices=[2, 3], **kw)
        for species in ('H', 'O'):
            key = 'msd_isotropic_{}_mean'.format(species)
            np.testing.assert_array_equal(
                plain.get_array(key), filtered.get_array(key))

    def test_do_com_vaf_runs(self):
        d = self._analyzer()
        vaf = d.get_vaf(t_end_fit=50, t_end=100, t_unit='dt',
                        nr_of_blocks=4, do_com=True)
        for species in ('H', 'O'):
            mean = vaf.get_array('vaf_isotropic_{}_mean'.format(species))
            self.assertTrue(np.all(np.isfinite(mean)))

    def test_kinetic_energies_species_decomposition(self):
        """Regression: the species branch stored the system-level kinE
        array under 'species_kinetic_energy_*'."""
        d = self._analyzer()
        ke = d.get_kinetic_energies(stepsize=10, decompose_species=True)
        system = ke.get_array('system_kinetic_energy_0')
        species = ke.get_array('species_kinetic_energy_0')
        self.assertEqual(species.ndim, 2)
        self.assertEqual(species.shape, (len(system), 2))
        self.assertTrue(np.all(np.isfinite(species)))
        # each column is a distinct species, not a copy of the system array
        self.assertFalse(np.allclose(species[:, 0], species[:, 1]))

    def test_missing_trajectories_message(self):
        from samos.analysis.dynamics import DynamicsAnalyzer
        from samos.utils.exceptions import InputError
        d = DynamicsAnalyzer(verbosity=0)
        with self.assertRaises(InputError) as cm:
            d.get_msd(t_end_fit=100, t_unit='dt')
        self.assertIn('set_trajectories', str(cm.exception))


class TestBlockLayoutAndSingleBlockStatistics(unittest.TestCase):
    """Block layouts that do not fit used to reach the compute kernels
    with a zero block length (the guard only tested `< 0`), and the VAF
    divided by `nblocks - 1` without a guard."""

    def _make_trajectory(self, seed=13, nstep=300, nat=4):
        rng = np.random.default_rng(seed)
        atoms = Atoms('H2O2')
        pos = np.cumsum(rng.normal(0., 0.1, (nstep, nat, 3)), axis=0)
        t = Trajectory(atoms=atoms, timestep=1.)
        t.set_positions(pos)
        t.calculate_velocities_from_positions()
        return t

    def _analyzer(self):
        from samos.analysis.dynamics import DynamicsAnalyzer
        return DynamicsAnalyzer(trajectories=[self._make_trajectory()],
                                verbosity=0)

    def test_too_many_blocks_msd_raises(self):
        from samos.utils.exceptions import InputError
        d = self._analyzer()
        # 300 steps, t_end_dt = 100 -> 200 usable, so 500 blocks of
        # length 0.  This used to be handed to the kernel as-is.
        with self.assertRaises(InputError) as cm:
            d.get_msd(t_end_fit=100, t_unit='dt', nr_of_blocks=500)
        self.assertIn('block', str(cm.exception).lower())

    def test_too_many_blocks_vaf_raises(self):
        from samos.utils.exceptions import InputError
        d = self._analyzer()
        with self.assertRaises(InputError):
            d.get_vaf(t_end_fit=50, t_end=100, t_unit='dt',
                      nr_of_blocks=500)

    def test_block_length_longer_than_trajectory_raises(self):
        from samos.utils.exceptions import InputError
        d = self._analyzer()
        with self.assertRaises(InputError):
            d.get_msd(t_end_fit=100, t_unit='dt', block_length=1000)

    def test_nr_of_blocks_zero_raises(self):
        from samos.utils.exceptions import InputError
        d = self._analyzer()
        with self.assertRaises(InputError):
            d.get_msd(t_end_fit=100, t_unit='dt', nr_of_blocks=0)

    def test_single_block_vaf_fills_nan_without_warning(self):
        import warnings
        d = self._analyzer()
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            vaf = d.get_vaf(t_end_fit=50, t_end=100, t_unit='dt',
                            nr_of_blocks=1)

        for species in ('H', 'O'):
            mean = vaf.get_array('vaf_isotropic_{}_mean'.format(species))
            std = vaf.get_array('vaf_isotropic_{}_std'.format(species))
            sem = vaf.get_array('vaf_isotropic_{}_sem'.format(species))
            self.assertTrue(np.all(np.isfinite(mean)))
            self.assertTrue(np.all(np.isnan(std)))
            self.assertTrue(np.all(np.isnan(sem)))
            attrs = vaf.get_attr(species)
            self.assertTrue(np.isfinite(attrs['diffusion_mean_cm2_s']))
            self.assertTrue(np.isnan(attrs['diffusion_std_cm2_s']))
            self.assertTrue(np.isnan(attrs['diffusion_sem_cm2_s']))


class TestPowerSpectrumSmoothing(unittest.TestCase):
    """Regression: the smoothing kernel was np.ones((nblocks, N)), a 2-D
    kernel that also convolved over the block axis, so each block's
    spectrum absorbed its neighbours' and the std/sem were meaningless.
    The existing reference test uses smoothing=1 and cannot see this."""

    def _analyzer(self, seed=17, nstep=600, nat=4):
        import numpy as np
        from samos.analysis.dynamics import DynamicsAnalyzer
        rng = np.random.default_rng(seed)
        atoms = Atoms('H2O2')
        t = Trajectory(atoms=atoms, timestep=1.)
        t.set_positions(np.cumsum(rng.normal(0., .1, (nstep, nat, 3)),
                                  axis=0))
        t.calculate_velocities_from_positions()
        return DynamicsAnalyzer(trajectories=[t], verbosity=0)

    def test_smoothing_preserves_each_block_integral(self):
        """A running mean over frequency bins must not move weight
        between blocks."""
        d = self._analyzer()
        raw = d.get_power_spectrum(nr_of_blocks=4, smoothing=1)
        smooth = d.get_power_spectrum(nr_of_blocks=4, smoothing=5)
        a = raw.get_array('periodogram_H_0')
        b = smooth.get_array('periodogram_H_0')
        self.assertEqual(a.shape, b.shape)
        # per-block sums survive smoothing up to the zero-padded edges
        np.testing.assert_allclose(a.sum(axis=1), b.sum(axis=1), rtol=5e-2)

    def test_blocks_stay_independent(self):
        """Scaling one block's velocities must not change the smoothed
        spectrum of the other blocks."""
        d = self._analyzer()
        base = d.get_power_spectrum(
            nr_of_blocks=2, smoothing=5).get_array('periodogram_H_0')

        traj = d._trajectories[0]
        vel = traj.get_velocities().copy()
        vel[:len(vel) // 2] *= 10.0          # perturb block 0 only
        traj.set_velocities(vel)
        perturbed = d.get_power_spectrum(
            nr_of_blocks=2, smoothing=5).get_array('periodogram_H_0')

        self.assertFalse(np.allclose(base[0], perturbed[0]))
        np.testing.assert_allclose(base[1], perturbed[1], rtol=1e-10)


class TestKineticEnergiesVectorized(unittest.TestCase):
    """get_kinetic_energies ran a Python loop over steps x atoms x
    polarizations.  The einsum replacement must reproduce it exactly."""

    def _analyzer(self, seed=23, nstep=40, stepsize=3):
        from samos.analysis.dynamics import DynamicsAnalyzer
        rng = np.random.default_rng(seed)
        atoms = Atoms('H2O2')
        t = Trajectory(atoms=atoms, timestep=1.)
        t.set_positions(rng.random((nstep, 4, 3)))
        t.set_velocities(rng.normal(0., 0.01, (nstep, 4, 3)))
        self.stepsize = stepsize
        self.traj = t
        return DynamicsAnalyzer(trajectories=[t], verbosity=0)

    def _reference(self, kind):
        """The original triple-nested loop, kept here as the oracle."""
        from samos.utils.constants import amu_kg, kB
        prefactor = amu_kg * 1e10 / kB
        masses = self.traj.atoms.get_masses()
        vel_array = self.traj.get_velocities()
        nstep, nat, _ = vel_array.shape
        steps = list(range(0, nstep, self.stepsize))
        if kind == 'system':
            out = np.zeros(len(steps))
            for i0, istep in enumerate(steps):
                for iat in range(nat):
                    for ipol in range(3):
                        out[i0] += (prefactor * masses[iat]
                                    * vel_array[istep, iat, ipol]**2)
            out /= nat * 3
            return out
        out = np.zeros((len(steps), nat))
        for i0, istep in enumerate(steps):
            for iat in range(nat):
                for ipol in range(3):
                    out[i0, iat] += (prefactor * masses[iat]
                                     * vel_array[istep, iat, ipol]**2 / 3.)
        return out

    def test_system_matches_the_loop(self):
        d = self._analyzer()
        ke = d.get_kinetic_energies(stepsize=self.stepsize)
        np.testing.assert_allclose(
            ke.get_array('system_kinetic_energy_0'),
            self._reference('system'), rtol=1e-12)

    def test_atoms_matches_the_loop(self):
        d = self._analyzer()
        ke = d.get_kinetic_energies(stepsize=self.stepsize,
                                    decompose_system=False,
                                    decompose_atoms=True)
        np.testing.assert_allclose(
            ke.get_array('atoms_kinetic_energy_0'),
            self._reference('atoms'), rtol=1e-12)

    def test_species_is_the_mean_over_its_atoms(self):
        d = self._analyzer()
        ke = d.get_kinetic_energies(stepsize=self.stepsize,
                                    decompose_species=True)
        per_atom = self._reference('atoms')
        species = ke.get_array('species_kinetic_energy_0')
        for ityp, sym in enumerate(ke.get_attr('species_of_interest')):
            idx = self.traj.get_indices_of_species(sym, start=0)
            np.testing.assert_allclose(
                species[:, ityp], per_atom[:, idx].mean(axis=1),
                rtol=1e-12)


class TestSmoothingRename(unittest.TestCase):
    """'smothening' was the public spelling; 'smoothing' replaces it and
    the old name is accepted with a DeprecationWarning."""

    def _analyzer(self):
        from samos.analysis.dynamics import DynamicsAnalyzer
        rng = np.random.default_rng(31)
        t = Trajectory(atoms=Atoms('H2O2'), timestep=1.)
        t.set_positions(np.cumsum(rng.normal(0., .1, (200, 4, 3)), axis=0))
        t.calculate_velocities_from_positions()
        return DynamicsAnalyzer(trajectories=[t], verbosity=0)

    def test_old_spelling_warns_but_works(self):
        import warnings
        d = self._analyzer()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            old = d.get_power_spectrum(nr_of_blocks=2, smothening=5)
        self.assertTrue(any(issubclass(w.category, DeprecationWarning)
                            for w in caught))
        new = d.get_power_spectrum(nr_of_blocks=2, smoothing=5)
        np.testing.assert_allclose(new.get_array('periodogram_H_0'),
                                   old.get_array('periodogram_H_0'))

    def test_too_many_blocks_rejected(self):
        from samos.utils.exceptions import InputError
        with self.assertRaises(InputError):
            self._analyzer().get_power_spectrum(nr_of_blocks=500)


class TestMSDPlottingFitWindows(unittest.TestCase):
    """get_msd accepts list-valued t_start_fit/t_end_fit, but the
    plotters divided those lists by stepsize (TypeError) and indexed the
    window axis of slopes_intercepts_* as if it were the block axis."""

    def _msd(self, decomposed=False, **fit):
        from samos.analysis.dynamics import DynamicsAnalyzer
        rng = np.random.default_rng(41)
        t = Trajectory(atoms=Atoms('H2O2'), timestep=1.)
        t.set_positions(np.cumsum(rng.normal(0., .1, (400, 4, 3)), axis=0))
        d = DynamicsAnalyzer(trajectories=[t], verbosity=0)
        return d.get_msd(t_unit='dt', nr_of_blocks=3,
                         decomposed=decomposed, **fit)

    def _axes(self):
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        fig = plt.figure()
        self.addCleanup(plt.close, fig)
        return fig.add_subplot(1, 1, 1)

    def test_single_window_still_plots(self):
        from samos.plotting.plot_dynamics import plot_msd_isotropic
        msd = self._msd(t_start_fit=10, t_end_fit=100)
        self.assertFalse(msd.get_attr('multiple_params_fit'))
        plot_msd_isotropic(msd, ax=self._axes())

    def test_multiple_windows_plot(self):
        from samos.plotting.plot_dynamics import plot_msd_isotropic
        msd = self._msd(t_start_fit=[10, 50], t_end_fit=[100, 150])
        self.assertTrue(msd.get_attr('multiple_params_fit'))
        ax = self._axes()
        plot_msd_isotropic(msd, ax=ax)
        # one dashed fit line per (window, block) per species
        dashed = [ln for ln in ax.get_lines() if ln.get_linestyle() == '--']
        self.assertEqual(len(dashed), 2 * 3 * 2)

    def test_multiple_windows_plot_decomposed(self):
        from samos.plotting.plot_dynamics import plot_msd_anisotropic
        msd = self._msd(decomposed=True,
                        t_start_fit=[10, 50], t_end_fit=[100, 150])
        plot_msd_anisotropic(msd, ax=self._axes(), diagonal_only=True)

    def test_scalar_window_keeps_its_result_shape(self):
        """The fit is built one way now, with a leading window axis.
        For a scalar fit window that axis is taken off again, so the
        stored shapes stay what a scalar window always produced."""
        iso = self._msd(t_start_fit=10, t_end_fit=100)
        self.assertEqual(
            iso.get_array('slopes_intercepts_isotropic_H_0').shape,
            (3, 2))
        dec = self._msd(decomposed=True, t_start_fit=10, t_end_fit=100)
        self.assertEqual(
            dec.get_array('slopes_intercepts_decomposed_H_0').shape,
            (3, 3, 3, 2))
        # One number per species, not a one-element array.
        self.assertEqual(
            np.shape(iso.get_attr('H')['diffusion_mean_cm2_s']), ())

    def test_list_window_adds_a_leading_axis(self):
        iso = self._msd(t_start_fit=[10, 50], t_end_fit=[100, 150])
        self.assertEqual(
            iso.get_array('slopes_intercepts_isotropic_H_0').shape,
            (2, 3, 2))
        dec = self._msd(decomposed=True,
                        t_start_fit=[10, 50], t_end_fit=[100, 150])
        self.assertEqual(
            dec.get_array('slopes_intercepts_decomposed_H_0').shape,
            (2, 3, 3, 3, 2))
        self.assertEqual(
            len(iso.get_attr('H')['diffusion_mean_cm2_s']), 2)


class TestPowerSpectrumSpread(unittest.TestCase):
    """
    The standard error was computed as std/sqrt(nblocks - 1), so the
    default single-block run divided by zero: numpy emitted a
    RuntimeWarning and the stored sem array was entirely NaN.  get_msd
    and get_vaf already filled NaN explicitly in that case.
    """

    def _spectrum(self, nr_of_blocks):
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        from samos.analysis.dynamics import DynamicsAnalyzer
        rng = np.random.default_rng(3)
        t = Trajectory(atoms=Atoms('H' * 4), timestep=1.0)
        t.set_velocities(rng.random((200, 4, 3)))
        return DynamicsAnalyzer(
            trajectories=[t], verbosity=0).get_power_spectrum(
            nr_of_blocks=nr_of_blocks)

    def test_single_block_does_not_warn(self):
        # Warnings are recorded rather than raised: the division sits
        # inside a bare `except Exception: print(e)`, which would
        # swallow an escalated warning before the test could see it.
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self._spectrum(1)
        divides = [w for w in caught
                   if issubclass(w.category, RuntimeWarning)
                   and 'divide' in str(w.message)]
        self.assertEqual(divides, [])

    def test_single_block_reports_no_spread(self):
        import numpy as np
        ps = self._spectrum(1)
        mean = ps.get_array('periodogram_H_mean')
        self.assertTrue(np.isfinite(mean).all())
        for name in ('periodogram_H_std', 'periodogram_H_sem'):
            spread = ps.get_array(name)
            self.assertEqual(spread.shape, mean.shape)
            self.assertTrue(np.isnan(spread).all(), name)

    def test_several_blocks_report_a_finite_spread(self):
        import numpy as np
        ps = self._spectrum(4)
        for name in ('periodogram_H_std', 'periodogram_H_sem'):
            self.assertTrue(np.isfinite(ps.get_array(name)).all(), name)
        np.testing.assert_allclose(
            ps.get_array('periodogram_H_sem'),
            ps.get_array('periodogram_H_std') / np.sqrt(3))


class TestSlicedTrajectoryTimeAxis(unittest.TestCase):
    """
    Striding a trajectory has to carry through to the analysis: the MSD
    builds its time axis from timestep_fs alone, so if slice_steps did
    not scale the timestep, every lag of a strided trajectory would be
    reported at a fraction of its real value.
    """

    def _traj(self, nstep=200, nat=4):
        import numpy as np
        from ase import Atoms
        from samos.trajectory import Trajectory
        rng = np.random.default_rng(11)
        walk = np.cumsum(rng.normal(scale=0.1, size=(nstep, nat, 3)), axis=0)
        t = Trajectory(atoms=Atoms('H' * nat), timestep=1.0)
        t.set_positions(walk)
        return t

    def _t_list(self, traj):
        from samos.analysis.dynamics import DynamicsAnalyzer
        dyn = DynamicsAnalyzer(trajectories=[traj], verbosity=0)
        msd = dyn.get_msd(t_start_fit=10., t_end_fit=50., t_unit='fs',
                          nr_of_blocks=1)
        return msd.get_array('t_list_fs')

    def test_stride_widens_the_lag_spacing(self):
        import numpy as np
        full = self._traj()
        sliced = full.slice_steps(slice(None, None, 2))
        self.assertEqual(sliced.get_timestep(), 2.0)

        t_full = self._t_list(full)
        t_sliced = self._t_list(sliced)
        # Lags are twice as far apart, and both axes are in the same
        # femtoseconds and start at the same place.
        self.assertAlmostEqual(np.diff(t_sliced)[0],
                               2.0 * np.diff(t_full)[0])
        self.assertAlmostEqual(t_sliced[0], t_full[0])
        # Every lag of the strided run coincides with one of the full run.
        np.testing.assert_allclose(t_sliced, t_full[::2][:len(t_sliced)])


class TestFitWindowRequirement(unittest.TestCase):
    """get_power_spectrum used to parse block_length/nr_of_blocks by
    itself because _get_running_params insists on a fit window.  That
    requirement is now driven by require_fitting, so the periodogram
    can share the parsing and the block layout with its siblings."""

    def _analyzer(self, nstep=600, nat=4, seed=17):
        import numpy as np
        from samos.analysis.dynamics import DynamicsAnalyzer
        rng = np.random.default_rng(seed)
        t = Trajectory(atoms=Atoms('H2O2'), timestep=1.)
        t.set_positions(np.cumsum(rng.normal(0., .1, (nstep, nat, 3)),
                                  axis=0))
        t.calculate_velocities_from_positions()
        return DynamicsAnalyzer(trajectories=[t], verbosity=0)

    def test_msd_still_requires_a_fit_window(self):
        from samos.utils.exceptions import InputError
        with self.assertRaises(InputError) as cm:
            self._analyzer().get_msd(nr_of_blocks=2)
        self.assertIn('t_end_fit', str(cm.exception))

    def test_vaf_still_requires_a_fit_window(self):
        from samos.utils.exceptions import InputError
        with self.assertRaises(InputError) as cm:
            self._analyzer().get_vaf(nr_of_blocks=2)
        self.assertIn('t_end_fit', str(cm.exception))

    def test_params_without_fitting_reserve_no_lag_window(self):
        d = self._analyzer()
        p = d._get_running_params(1., nr_of_blocks=3,
                                  require_fitting=False)
        self.assertIsNone(p.t_start_fit_dt)
        self.assertIsNone(p.t_end_fit_dt)
        # t_end_dt drives how many steps _resolve_blocks holds back.
        self.assertEqual(p.t_end_dt, 0)
        self.assertEqual(p.nr_of_blocks, 3)

    def test_fit_window_rejected_rather_than_ignored(self):
        from samos.utils.exceptions import InputError
        d = self._analyzer()
        with self.assertRaises(InputError):
            d._get_running_params(1., t_end_fit=10, t_unit='dt',
                                  require_fitting=False)

    def test_blocks_tile_the_whole_trajectory(self):
        """No lag window is reserved, so a block is nstep // nblocks
        steps long and the one-sided periodogram has half as many
        frequency bins plus one."""
        nstep = 600
        d = self._analyzer(nstep=nstep)
        for nr_of_blocks in (1, 2, 7, 13):
            pws = d.get_power_spectrum(nr_of_blocks=nr_of_blocks)
            expected = (nstep // nr_of_blocks) // 2 + 1
            self.assertEqual(len(pws.get_array('frequency_0')), expected,
                             'nr_of_blocks={}'.format(nr_of_blocks))
            self.assertEqual(
                pws.get_array('periodogram_H_0').shape,
                (nr_of_blocks, expected))

    def test_nr_of_blocks_and_block_length_agree(self):
        d = self._analyzer(nstep=600)
        by_count = d.get_power_spectrum(nr_of_blocks=4)
        by_length = d.get_power_spectrum(block_length=150, t_unit='dt')
        for name in ('frequency_0', 'periodogram_H_0', 'periodogram_O_0'):
            np.testing.assert_array_equal(by_count.get_array(name),
                                          by_length.get_array(name))

    def test_zero_blocks_rejected(self):
        """_resolve_blocks validates the request; the inline layout the
        periodogram used to carry did not."""
        from samos.utils.exceptions import InputError
        with self.assertRaises(InputError):
            self._analyzer().get_power_spectrum(nr_of_blocks=0)

    def test_too_many_blocks_message_omits_the_lag_hint(self):
        """Advising a smaller t_end would send the caller after a knob
        that does nothing for a periodogram."""
        from samos.utils.exceptions import InputError
        with self.assertRaises(InputError) as cm:
            self._analyzer().get_power_spectrum(nr_of_blocks=5000)
        self.assertNotIn('t_end', str(cm.exception))


class TestMsdVafUseNumpyEngine(unittest.TestCase):
    """get_msd/get_vaf now call samos.analysis._fft_dynamics
    unconditionally (issue #1, stage 3): the Fortran path, the
    _engine switch that used to choose between them, and
    samos.lib.mdutils's build are all gone -- see README.md.  The
    kernels' own correctness is covered by test_fft_dynamics.py
    (independent brute-force references, not the retired Fortran);
    this checks that the public API is still wired up to them
    properly -- block layout, do_com, do_long, every VAF integration
    method -- and that the two behaviour changes that came with the
    switch (lag axis starting at 0, stepsize_tau ignored) are visible
    through it too.
    """

    def _analyzer(self, seed=11, nstep=120, nat=6):
        from samos.analysis.dynamics import DynamicsAnalyzer
        rng = np.random.default_rng(seed)
        atoms = Atoms('H4O2')
        t = Trajectory(atoms=atoms, timestep=2.0)
        t.set_positions(
            np.cumsum(rng.normal(0, 0.3, (nstep, nat, 3)), axis=0))
        t.set_velocities(rng.normal(size=(nstep, nat, 3)))
        return DynamicsAnalyzer(trajectories=[t], verbosity=0)

    def _common(self):
        return dict(t_unit='dt', t_start_fit=0, block_length=25,
                    t_end_fit=20, t_end=20, species_of_interest=['H'])

    def test_msd_lag_zero_is_the_first_column(self):
        d = self._analyzer()
        msd = d.get_msd(**self._common())
        np.testing.assert_allclose(
            msd.get_array('msd_isotropic_H_0')[:, 0], 0.0, atol=1e-10)

    def test_msd_decompose_trace_matches_isotropic(self):
        d = self._analyzer()
        common = self._common()
        iso = d.get_msd(**common).get_array('msd_isotropic_H_0')
        dec = d.get_msd(decomposed=True, **common).get_array(
            'msd_decomposed_H_0')
        trace = dec[:, :, 0, 0] + dec[:, :, 1, 1] + dec[:, :, 2, 2]
        np.testing.assert_allclose(trace, iso, rtol=1e-9, atol=1e-10)

    def test_msd_do_com_runs_and_shares_shape(self):
        d = self._analyzer()
        common = self._common()
        without = d.get_msd(**common).get_array('msd_isotropic_H_0')
        with_com = d.get_msd(do_com=True, **common).get_array(
            'msd_isotropic_H_0')
        self.assertEqual(without.shape, with_com.shape)
        self.assertTrue(np.all(np.isfinite(with_com)))

    def test_msd_do_long_runs(self):
        d = self._analyzer()
        msd = d.get_msd(do_long=True, t_long_end=31, **self._common())
        arr = msd.get_array('msd_long_H_0')
        self.assertEqual(arr.shape, (31,))
        np.testing.assert_allclose(arr[0], 0.0, atol=1e-10)

    def test_vaf_every_integration_method_runs(self):
        d = self._analyzer()
        common = self._common()
        for method in ('trapezoid', 'trapezoid-simple', 'simpson'):
            vaf = d.get_vaf(integration=method, **common)
            arr = vaf.get_array('vaf_isotropic_H_0')
            self.assertTrue(np.all(np.isfinite(arr)), method)

    def test_stepsize_tau_warns_through_the_public_api(self):
        d = self._analyzer()
        with self.assertWarns(UserWarning):
            d.get_msd(stepsize_tau=5, **self._common())


class TestDiffusionIsPrinted(unittest.TestCase):
    """The analyzers used to announce at length what they were about to
    fit and then never say what came out of it, so the command-line
    tools printed nothing a user would call a result unless a figure or
    a CSV file was asked for as well."""

    def _make_trajectory(self, seed=11, nstep=300, nat=4):
        rng = np.random.default_rng(seed)
        atoms = Atoms('H2O2')
        steps = rng.normal(0., 0.1, (nstep, nat, 3))
        # The velocities are the steps themselves, so that the VAF sees
        # the same random walk the MSD does and both have something to
        # report; their agreement is not what is under test here.
        return Trajectory(atoms=atoms, positions=np.cumsum(steps, axis=0),
                          velocities=steps, timestep=1.)

    def _run(self, what, verbosity, **kwargs):
        from samos.analysis.dynamics import DynamicsAnalyzer
        d = DynamicsAnalyzer(trajectories=[self._make_trajectory()],
                             verbosity=verbosity)
        out = io.StringIO()
        with redirect_stdout(out):
            res = getattr(d, what)(t_end_fit=100, t_unit='dt', **kwargs)
        return res, out.getvalue()

    def _printed_values(self, text, moment='mean'):
        return [float(m) for m in re.findall(
            r'{}:\s+([0-9.e+-]+)'.format(moment), text)]

    def test_msd_prints_the_diffusion_coefficient(self):
        msd, text = self._run('get_msd', 1, nr_of_blocks=3)
        self.assertEqual(
            text.count('Fitted diffusion coefficient (cm^2/s):'), 2)
        for moment in ('mean', 'st. dev', 'st. error'):
            self.assertEqual(len(self._printed_values(text, moment)), 2)
        for species, value in zip(('H', 'O'),
                                  self._printed_values(text)):
            self.assertAlmostEqual(
                value, msd.get_attr(species)['diffusion_mean_cm2_s'],
                delta=1e-4 * value)

    def test_vaf_prints_the_diffusion_coefficient(self):
        vaf, text = self._run('get_vaf', 1, nr_of_blocks=3)
        printed = self._printed_values(text)
        self.assertEqual(len(printed), 2)
        for species, value in zip(('H', 'O'), printed):
            self.assertAlmostEqual(
                value, vaf.get_attr(species)['diffusion_mean_cm2_s'],
                delta=1e-4 * abs(value))

    def test_a_single_block_is_printed_without_an_error_bar(self):
        _, text = self._run('get_msd', 1, nr_of_blocks=1)
        self.assertEqual(len(self._printed_values(text)), 2)
        # NaN is what a lone block has for a spread, and printing it
        # would read as a failure rather than as nothing to report.
        self.assertNotIn('st. dev', text)
        self.assertNotIn('st. error', text)
        self.assertNotIn('nan', text.lower())

    def test_a_decomposed_msd_prints_the_diagonal(self):
        msd, text = self._run('get_msd', 1, nr_of_blocks=3,
                              decomposed=True)
        printed = self._printed_values(text)
        self.assertEqual(len(printed), 6)
        for pol in ('xx', 'yy', 'zz'):
            self.assertEqual(
                text.count('D_{} (cm^2/s):'.format(pol)), 2)
        for species, offset in (('H', 0), ('O', 3)):
            tensor = msd.get_attr(species)['diffusion_mean_cm2_s']
            for ipol in range(3):
                self.assertAlmostEqual(
                    printed[offset + ipol], tensor[ipol][ipol],
                    delta=1e-4 * tensor[ipol][ipol])

    def test_every_fit_window_is_printed_above_its_own_result(self):
        from samos.analysis.dynamics import DynamicsAnalyzer
        d = DynamicsAnalyzer(trajectories=[self._make_trajectory()],
                             verbosity=1)
        out = io.StringIO()
        with redirect_stdout(out):
            d.get_msd(t_start_fit=[10, 50], t_end_fit=[50, 100],
                      t_unit='dt', nr_of_blocks=3)
        text = out.getvalue()
        self.assertIn('I will fit from 10 (0.01 ps) to 50 (0.05 ps)',
                      text)
        self.assertIn('I will fit from 50 (0.05 ps) to 100 (0.1 ps)',
                      text)
        self.assertEqual(len(self._printed_values(text)), 4)

    def test_quiet_prints_nothing(self):
        _, text = self._run('get_msd', 0, nr_of_blocks=3)
        self.assertEqual(text, '')


class TestPrecision(unittest.TestCase):
    """The precision keyword through the public analyses: fp32 is
    honoured where the analysis can take it, refused where it cannot,
    and never changes the dtype of what comes back."""

    def _trajectory(self, dtype=np.float64, nstep=400, nat=6, seed=11):
        rng = np.random.default_rng(seed)
        t = Trajectory(atoms=Atoms('H2O2Li2', cell=np.eye(3) * 10),
                       timestep=1.)
        t.set_positions(
            np.cumsum(rng.normal(0, .1, (nstep, nat, 3)), axis=0))
        t.calculate_velocities_from_positions()
        t.cast_float_arrays(dtype)
        return t

    def _analyzer(self, *trajectories):
        from samos.analysis.dynamics import DynamicsAnalyzer
        return DynamicsAnalyzer(trajectories=list(trajectories),
                                verbosity=0)

    def test_the_floor_makes_msd_independent_of_how_it_was_stored(self):
        """An fp32 trajectory and the same numbers widened back to
        fp64 must give the same MSD to the bit: the floor casts the
        fp32 one up before any arithmetic happens."""
        narrow = self._trajectory(np.float32)
        widened = self._trajectory(np.float32)
        widened.cast_float_arrays(np.float64)
        kwargs = dict(t_end_fit=100, t_unit='dt', nr_of_blocks=2)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            got = self._analyzer(narrow).get_msd(precision='fp32', **kwargs)
        want = self._analyzer(widened).get_msd(**kwargs)
        for name in want.get_arraynames():
            np.testing.assert_array_equal(got.get_array(name),
                                          want.get_array(name))

    def test_msd_refuses_fp32_and_says_so_once(self):
        d = self._analyzer(self._trajectory(np.float32))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            d.get_msd(t_end_fit=100, t_unit='dt', nr_of_blocks=2,
                      precision='fp32')
        messages = [str(w.message) for w in caught
                    if 'precision' in str(w.message)]
        self.assertEqual(len(messages), 1)
        self.assertEqual(
            messages[0],
            '--precision fp32 was requested, but the MSD kernel needs '
            'to run at fp64; computing at fp64.')

    def test_msd_on_fp32_data_is_silent_without_a_request(self):
        """Widening something nobody asked to narrow is not news."""
        d = self._analyzer(self._trajectory(np.float32))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            d.get_msd(t_end_fit=100, t_unit='dt', nr_of_blocks=2)
        self.assertEqual([str(w.message) for w in caught
                          if 'precision' in str(w.message)], [])

    def test_vaf_and_vdos_honour_fp32_silently(self):
        d = self._analyzer(self._trajectory())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            vaf = d.get_vaf(t_end_fit=100, t_unit='dt', nr_of_blocks=2,
                            precision='fp32')
            vdos = d.get_power_spectrum(nr_of_blocks=2, precision='fp32')
        self.assertEqual([str(w.message) for w in caught
                          if 'precision' in str(w.message)], [])
        for series in (vaf, vdos):
            for name in series.get_arraynames():
                self.assertEqual(series.get_array(name).dtype,
                                 np.float64,
                                 '{} came back narrow'.format(name))

    def test_vaf_in_fp32_tracks_the_fp64_result(self):
        d = self._analyzer(self._trajectory())
        kwargs = dict(t_end_fit=100, t_unit='dt', nr_of_blocks=2)
        wide = d.get_vaf(**kwargs)
        narrow = d.get_vaf(precision='fp32', **kwargs)
        name = [n for n in wide.get_arraynames()
                if n.startswith('vaf_isotropic')][0]
        np.testing.assert_allclose(narrow.get_array(name),
                                   wide.get_array(name),
                                   rtol=1e-4, atol=1e-8)

    def test_mixed_precisions_need_an_explicit_choice(self):
        from samos.trajectory import IncompatibleTrajectoriesException
        d = self._analyzer(self._trajectory(np.float32),
                           self._trajectory(np.float64))
        with self.assertRaises(IncompatibleTrajectoriesException) as cm:
            d.get_vaf(t_end_fit=100, t_unit='dt', nr_of_blocks=2)
        self.assertIn('precision', str(cm.exception))

    def test_mixed_precisions_are_fine_once_one_is_named(self):
        d = self._analyzer(self._trajectory(np.float32),
                           self._trajectory(np.float64))
        d.get_vaf(t_end_fit=100, t_unit='dt', nr_of_blocks=2,
                  precision='fp32')

    def test_an_unknown_precision_is_refused(self):
        d = self._analyzer(self._trajectory())
        with self.assertRaises(ValueError):
            d.get_vaf(t_end_fit=100, t_unit='dt', nr_of_blocks=2,
                      precision='single')


class TestWithoutPositions(unittest.TestCase):
    """The VAF and the VDOS read the velocities alone, so a trajectory
    read without its positions is enough for them."""

    def _trajectory(self, nstep=400, nat=6, seed=5):
        rng = np.random.default_rng(seed)
        t = Trajectory(atoms=Atoms('H2O2Li2', cell=np.eye(3) * 10),
                       timestep=1.)
        t.set_velocities(rng.normal(0, .1, (nstep, nat, 3)))
        return t

    def _analyzer(self, *trajectories):
        from samos.analysis.dynamics import DynamicsAnalyzer
        return DynamicsAnalyzer(trajectories=list(trajectories),
                                verbosity=0)

    def test_the_vaf_runs(self):
        vaf = self._analyzer(self._trajectory()).get_vaf(
            t_end_fit=100, t_unit='dt', nr_of_blocks=2)
        self.assertTrue(any(name.startswith('vaf_isotropic')
                            for name in vaf.get_arraynames()))

    def test_the_power_spectrum_runs(self):
        vdos = self._analyzer(self._trajectory()).get_power_spectrum(
            nr_of_blocks=2)
        self.assertTrue(vdos.get_arraynames())

    def test_the_msd_says_what_is_missing(self):
        d = self._analyzer(self._trajectory(), self._trajectory(seed=6))
        with self.assertRaises(ValueError) as ctx:
            d.get_msd(t_end_fit=100, t_unit='dt', nr_of_blocks=2)
        self.assertIn('no positions', str(ctx.exception))
        self.assertIn('0', str(ctx.exception))


class TestWrappedPositions(unittest.TestCase):
    """
    The MSD refuses a trajectory whose positions are wrapped into the
    cell: an atom that leaves it reappears on the other side, and the
    jump is read as a displacement.  A dump of wrapped positions used
    to give a plausible diffusion coefficient 63% too high.
    """

    def _trajectory(self, nstep=40, nat=4, seed=3, wrapped=True):
        rng = np.random.default_rng(seed)
        return Trajectory(
            atoms=Atoms('H2O2', cell=np.eye(3) * 10, pbc=True),
            timestep=1.,
            positions=rng.random((nstep, nat, 3)) * 10,
            velocities=rng.normal(0, .01, (nstep, nat, 3)),
            positions_wrapped=wrapped)

    def _analyzer(self, traj):
        from samos.analysis.dynamics import DynamicsAnalyzer
        return DynamicsAnalyzer(trajectories=[traj], verbosity=0)

    def test_the_msd_refuses_them(self):
        with self.assertRaises(ValueError) as ctx:
            self._analyzer(self._trajectory()).get_msd(
                t_end_fit=20, t_unit='dt')
        self.assertIn('wrapped', str(ctx.exception))
        self.assertIn('ix iy iz', str(ctx.exception))

    def test_the_vaf_and_the_vdos_still_run(self):
        """Neither reads the positions, so neither is affected."""
        d = self._analyzer(self._trajectory())
        self.assertTrue(
            d.get_vaf(t_end_fit=20, t_unit='dt').get_arraynames())
        self.assertTrue(d.get_power_spectrum().get_arraynames())

    def test_an_unmarked_trajectory_is_left_alone(self):
        msd = self._analyzer(self._trajectory(wrapped=False)).get_msd(
            t_end_fit=20, t_unit='dt')
        self.assertTrue(msd.get_arraynames())

    def test_the_mark_can_be_overridden(self):
        """For a caller who knows no atom crosses a cell face."""
        traj = self._trajectory()
        traj.set_positions_wrapped(False)
        self.assertTrue(self._analyzer(traj).get_msd(
            t_end_fit=20, t_unit='dt').get_arraynames())
class TestAtomIndices(unittest.TestCase):
    """
    ``atom_indices`` used to be matched against the Fortran-indexed
    selection, so it was 1-based while the rest of the API is 0-based:
    index 0 selected nothing and index 4 selected atom 3.
    """

    def _trajectory(self, nstep=400, seed=7):
        rng = np.random.default_rng(seed)
        steps = rng.normal(0., 1., (nstep, 4, 3)) * 0.02
        # Atom 0 is the only mobile Li.
        steps[:, 0, :] *= 20.
        return Trajectory(atoms=Atoms('Li4'), timestep=1.,
                          positions=np.cumsum(steps, axis=0))

    def _analyzer(self, traj=None):
        from samos.analysis.dynamics import DynamicsAnalyzer
        return DynamicsAnalyzer(
            trajectories=[traj if traj is not None else self._trajectory()],
            verbosity=0)

    def _diffusion(self, **kwargs):
        msd = self._analyzer().get_msd(
            t_end_fit=100, t_unit='dt', nr_of_blocks=4, **kwargs)
        return msd.get_attr('Li')['diffusion_mean_cm2_s']

    def test_zero_selects_the_first_atom(self):
        fast = self._diffusion(atom_indices=[0])
        slow = self._diffusion(atom_indices=[1, 2, 3])
        self.assertTrue(np.isfinite(fast))
        self.assertGreater(fast, 10 * slow)

    def test_the_atom_count_is_out_of_range(self):
        with self.assertRaises(ValueError) as ctx:
            self._diffusion(atom_indices=[4])
        self.assertIn('atom_indices', str(ctx.exception))
        self.assertIn('Li', str(ctx.exception))

    def test_an_index_of_another_species_is_refused(self):
        rng = np.random.default_rng(5)
        traj = Trajectory(atoms=Atoms('Li2O2'), timestep=1.,
                          positions=rng.random((200, 4, 3)))
        with self.assertRaises(ValueError) as ctx:
            self._analyzer(traj).get_msd(
                t_end_fit=50, t_unit='dt', atom_indices=[2, 3],
                species_of_interest=['Li'])
        self.assertIn('atom_indices', str(ctx.exception))


def _walk(nstep, nat, rng, scale=1.0):
    """A random walk, diffusive at every lag."""
    return scale * np.cumsum(rng.normal(size=(nstep, nat, 3)), axis=0)


def _trapped(nstep, nat, rng, pull=0.3, tau=10.0):
    """
    A particle bound to its origin, diffusive at no lag.

    Its velocity stays correlated over *tau* steps, so it is ballistic
    below that and held by *pull* above it, as a caged atom is.
    """
    decay = np.exp(-1.0 / tau)
    noise = rng.normal(size=(nstep, nat, 3)) * np.sqrt(1 - decay ** 2)
    v = np.zeros((nstep, nat, 3))
    x = np.zeros((nstep, nat, 3))
    for i in range(1, nstep):
        v[i] = decay * v[i - 1] + noise[i]
        x[i] = (1 - pull) * x[i - 1] + v[i]
    return x


def _ballistic_then_diffusive(nstep, nat, rng, tau=20.0):
    """A walk whose velocity stays correlated over *tau* steps."""
    decay = np.exp(-1.0 / tau)
    noise = rng.normal(size=(nstep, nat, 3)) * np.sqrt(1 - decay ** 2)
    v = np.zeros((nstep, nat, 3))
    for i in range(1, nstep):
        v[i] = decay * v[i - 1] + noise[i]
    return np.cumsum(v, axis=0)


class TestAutoWindowAndBlocks(unittest.TestCase):
    """
    The window and the block layout worked out from the data.

    A random walk is diffusive at every lag, so its window is whatever
    the cap leaves; a trapped particle has none at all.
    """

    def _analyzer(self, positions, symbols, verbosity=0):
        from samos.analysis.dynamics import DynamicsAnalyzer
        traj = Trajectory(atoms=Atoms(symbols), timestep=1000.,
                          positions=positions)
        return DynamicsAnalyzer(trajectories=[traj], verbosity=verbosity)

    def test_a_random_walk_gets_a_window_and_five_blocks(self):
        from samos.analysis.dynamics import TARGET_BLOCKS
        rng = np.random.default_rng(0)
        out = io.StringIO()
        with redirect_stdout(out):
            msd = self._analyzer(_walk(1200, 20, rng), 'Li20',
                                 verbosity=1).get_msd(
                t_start_fit='auto', t_end_fit='auto', nr_of_blocks='auto')
        printed = out.getvalue()
        self.assertIn('Window and blocks worked out', printed)
        self.assertIn('local slope', printed)
        self.assertRegex(printed, r'{} block'.format(TARGET_BLOCKS))
        self.assertGreater(msd.get_attrs()['Li']['diffusion_mean_cm2_s'], 0)

    def test_a_trapped_particle_has_no_window(self):
        from samos.utils.exceptions import InputError
        rng = np.random.default_rng(1)
        with self.assertRaises(InputError) as ctx:
            self._analyzer(_trapped(1200, 20, rng), 'Li20').get_msd(
                t_start_fit='auto', t_end_fit='auto', nr_of_blocks='auto')
        self.assertIn('local slope', str(ctx.exception))
        self.assertIn('too short', str(ctx.exception))

    def test_an_immobile_species_does_not_vote(self):
        rng = np.random.default_rng(2)
        positions = np.concatenate(
            (_walk(1200, 10, rng), _trapped(1200, 10, rng)), axis=1)
        out = io.StringIO()
        with redirect_stdout(out):
            msd = self._analyzer(positions, 'Li10O10',
                                 verbosity=1).get_msd(
                t_start_fit='auto', t_end_fit='auto', nr_of_blocks='auto')
        printed = out.getvalue()
        self.assertRegex(printed, r'local slope.*Li 0\.9')
        self.assertRegex(printed, r'local slope.*O 0\.[0-5]')
        attrs = msd.get_attrs()
        self.assertGreater(attrs['Li']['diffusion_mean_cm2_s'],
                           10 * attrs['O']['diffusion_mean_cm2_s'])

    def test_blocks_alone_leave_the_window_alone(self):
        rng = np.random.default_rng(3)
        msd = self._analyzer(_walk(1200, 20, rng), 'Li20').get_msd(
            t_unit='dt', t_start_fit=50, t_end_fit=100,
            nr_of_blocks='auto')
        self.assertEqual(len(msd.get_array('t_list_fs')), 100)

    def test_an_early_explicit_start_warns(self):
        rng = np.random.default_rng(4)
        positions = _ballistic_then_diffusive(4000, 10, rng)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self._analyzer(positions, 'Li10').get_msd(
                t_unit='dt', t_start_fit=1, t_end_fit='auto',
                nr_of_blocks=2)
        messages = [str(w.message) for w in caught]
        self.assertTrue(any('becomes linear' in m for m in messages),
                        messages)

    def test_few_blocks_warn(self):
        rng = np.random.default_rng(5)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self._analyzer(_walk(1200, 20, rng), 'Li20').get_msd(
                t_unit='dt', t_start_fit=10, t_end_fit=500,
                nr_of_blocks='auto')
        messages = [str(w.message) for w in caught]
        self.assertTrue(any('indicative' in m for m in messages), messages)

    def test_the_power_spectrum_refuses_auto(self):
        from samos.utils.exceptions import InputError
        rng = np.random.default_rng(6)
        analyzer = self._analyzer(_walk(1200, 20, rng), 'Li20')
        with self.assertRaises(InputError) as ctx:
            analyzer.get_power_spectrum(nr_of_blocks='auto')
        self.assertIn('Pass a number', str(ctx.exception))

    def test_the_lag_window_follows_the_fit_window(self):
        rng = np.random.default_rng(7)
        msd = self._analyzer(_walk(1200, 20, rng), 'Li20').get_msd(
            t_start_fit='auto', t_end_fit='auto', nr_of_blocks='auto')
        # The cap leaves 1200 / (5 + 1) steps of lag.
        self.assertEqual(len(msd.get_array('t_list_fs')), 200)


class TestExplicitWindowGoldenValues(unittest.TestCase):
    """
    The numbers an explicit fit window gives, pinned.

    Auto windows were added beside this path; these values say that
    naming a window still goes through the same arithmetic it did
    before.
    """

    DATA = os.path.join(os.path.dirname(__file__), '..', 'examples',
                        'data', 'Al31-1200K-1ps.lammpstrj')

    def test_al_msd_fifty_to_hundred_ps_over_four_blocks(self):
        from samos.analysis.dynamics import DynamicsAnalyzer
        from samos.io.lammps import read_lammps_dump
        traj = read_lammps_dump(self.DATA, elements=['Al'] * 31,
                                timestep=1000.0, quiet=True)
        msd = DynamicsAnalyzer(trajectories=[traj], verbosity=0).get_msd(
            t_unit='ps', t_start_fit=50, t_end_fit=100, nr_of_blocks=4)
        found = msd.get_attrs()['Al']
        self.assertAlmostEqual(found['diffusion_mean_cm2_s'],
                               8.007480670764772e-07, places=15)
        self.assertAlmostEqual(found['diffusion_std_cm2_s'],
                               1.6573942526645767e-07, places=15)
        self.assertAlmostEqual(found['diffusion_sem_cm2_s'],
                               9.56897017929232e-08, places=15)
        self.assertAlmostEqual(found['slope_msd_mean'],
                               4.8044884024588636e-05, places=13)


if __name__ == '__main__':
    unittest.main()
