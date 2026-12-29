# -*- coding: utf-8 -*-
"""
Checks on the estimators that pick a fit window and a block length.

Each case is synthetic, so the answer is known in closed form: a random
walk is diffusive at every lag, velocities with a correlation time tau
are ballistic below it, a particle in a harmonic trap never diffuses,
and an AR(1) series of coefficient phi has statistical inefficiency
(1 + phi) / (1 - phi).
"""

import unittest

import numpy as np

from samos.analysis.autowindow import (
    decay_time, diffusive_window, mean_beta, statistical_inefficiency)


def msd_of(positions, npts=500):
    """
    MSD up to half the length of *positions*, over strided origins.

    Only used to feed the estimators, so a strided estimate is enough.

    :returns: ``(t_steps, msd)``.
    """
    nstep = positions.shape[0]
    half = nstep // 2
    stride = max(1, half // npts)
    lags = np.arange(0, half, stride)
    msd = np.empty(len(lags))
    for i, lag in enumerate(lags):
        displacement = (positions[lag:lag + half:stride]
                        - positions[0:half:stride])
        msd[i] = (displacement ** 2).sum(-1).mean()
    return lags.astype(float), msd


def ou_velocities(nstep, nat, tau, rng):
    """Velocities correlated over *tau* steps, of unit variance."""
    decay = np.exp(-1.0 / tau)
    noise = rng.normal(size=(nstep, nat, 3)) * np.sqrt(1 - decay ** 2)
    v = np.zeros((nstep, nat, 3))
    for i in range(1, nstep):
        v[i] = decay * v[i - 1] + noise[i]
    return v


def ar1(n, phi, rng):
    """An AR(1) series of coefficient *phi*."""
    noise = rng.normal(size=n)
    y = np.empty(n)
    y[0] = noise[0]
    for i in range(1, n):
        y[i] = phi * y[i - 1] + noise[i]
    return y


class TestDiffusiveWindow(unittest.TestCase):

    def test_a_random_walk_is_diffusive_throughout(self):
        rng = np.random.default_rng(0)
        positions = np.cumsum(rng.normal(size=(4000, 40, 3)), axis=0)
        t, msd = msd_of(positions)
        window = diffusive_window(t, msd)
        self.assertIsNotNone(window.start_fs)
        self.assertAlmostEqual(window.beta, 1.0, delta=0.05)
        # Every step is independent, so the window should reach into
        # the first few steps and out to the last lag computed.
        self.assertLess(window.start_fs, 20)
        self.assertGreater(window.end_fs, 0.9 * t[-1])

    def test_a_random_walk_slope_gives_back_its_diffusion(self):
        rng = np.random.default_rng(1)
        positions = np.cumsum(rng.normal(size=(4000, 40, 3)), axis=0)
        t, msd = msd_of(positions)
        window = diffusive_window(t, msd)
        inside = (t >= window.start_fs) & (t <= window.end_fs)
        slope = np.polyfit(t[inside], msd[inside], 1)[0]
        # One unit of variance per step per direction: MSD = 3t.
        self.assertAlmostEqual(slope / 3.0, 1.0, delta=0.1)

    def test_a_ballistic_start_is_left_out(self):
        rng = np.random.default_rng(2)
        tau = 50.0
        positions = np.cumsum(ou_velocities(20000, 40, tau, rng), axis=0)
        t, msd = msd_of(positions)
        window = diffusive_window(t, msd)
        self.assertIsNotNone(window.start_fs)
        self.assertGreater(window.start_fs, tau)
        self.assertAlmostEqual(window.beta, 1.0, delta=0.1)

    def test_a_trapped_particle_has_no_window(self):
        rng = np.random.default_rng(3)
        # Ballistic below tau, held by the trap above it: never linear.
        v = ou_velocities(20000, 40, 10.0, rng)
        x = np.zeros_like(v)
        for i in range(1, len(x)):
            x[i] = 0.95 * x[i - 1] + v[i]
        t, msd = msd_of(x)
        window = diffusive_window(t, msd)
        self.assertIsNone(window.start_fs)
        self.assertIsNone(window.beta)
        self.assertLess(window.beta_max, 0.9)

    def test_too_few_points_is_no_window(self):
        t = np.arange(4, dtype=float)
        window = diffusive_window(t, t.copy())
        self.assertIsNone(window.start_fs)


class TestMeanBeta(unittest.TestCase):

    def test_a_power_law_gives_back_its_exponent(self):
        t = np.arange(1, 1000, dtype=float)
        for exponent in (0.5, 1.0, 2.0):
            self.assertAlmostEqual(
                mean_beta(t, t ** exponent, 10, 900), exponent, places=6)

    def test_an_empty_window_is_nan(self):
        t = np.arange(1, 100, dtype=float)
        self.assertTrue(np.isnan(mean_beta(t, t, 200, 300)))


class TestDecayTime(unittest.TestCase):

    def test_an_exponential_decays_where_it_meets_the_noise(self):
        rng = np.random.default_rng(4)
        tau, nt, noise = 50.0, 2000, 0.003
        t = np.arange(nt, dtype=float)
        vaf = np.exp(-t / tau) + rng.normal(size=nt) * noise
        # exp(-t/tau) = 2 * sigma, with sigma the noise amplitude.
        expected = tau * np.log(1 / (2 * noise))
        self.assertAlmostEqual(decay_time(t, vaf), expected, delta=0.2 * tau)

    def test_a_curve_that_never_decays_is_none(self):
        t = np.arange(1000, dtype=float)
        self.assertIsNone(decay_time(t, np.ones(1000)))


class TestStatisticalInefficiency(unittest.TestCase):

    def test_an_uncorrelated_series_is_worth_one_step(self):
        rng = np.random.default_rng(5)
        self.assertAlmostEqual(
            statistical_inefficiency(rng.normal(size=200000)), 1.0,
            delta=0.2)

    def test_an_ar1_series_matches_its_closed_form(self):
        rng = np.random.default_rng(6)
        for phi in (0.5, 0.9, 0.95):
            expected = (1 + phi) / (1 - phi)
            found = statistical_inefficiency(ar1(200000, phi, rng))
            self.assertLess(abs(found - expected) / expected, 0.25,
                            'phi={}: {} vs {}'.format(phi, found, expected))

    def test_a_constant_series_is_worth_one_step(self):
        self.assertEqual(statistical_inefficiency(np.ones(1000)), 1.0)


if __name__ == '__main__':
    unittest.main()
