# -*- coding: utf-8 -*-
"""
Estimators that pick a fit window and a block length from the data.

The MSD window is found from the local slope of the MSD in log-log
coordinates, which is 1 while the motion is diffusive.  The VAF window
starts where the VAF has decayed into its own noise.  The block length
comes from the statistical inefficiency of the series whose mean is the
diffusion coefficient.

Every function here takes plain arrays and returns plain numbers, so
none of them needs a trajectory.
"""

from collections import namedtuple

import numpy as np


#: What :func:`diffusive_window` found.  *start_fs*, *end_fs* and
#: *beta* are None when no window qualified; *beta_max* is the largest
#: local slope seen either way, which says how close the trajectory
#: came.
DiffusiveWindow = namedtuple(
    'DiffusiveWindow', ['start_fs', 'end_fs', 'beta', 'beta_max'])


def _log_grid(n, npts):
    """*npts* indices into a length-*n* array, spaced evenly in log."""
    idx = np.unique(np.rint(np.logspace(0, np.log10(n - 1), npts)))
    return idx.astype(int)


def local_beta(t_fs, msd, half_decade=0.12, npts=200):
    """
    The local slope of *msd* against *t_fs* in log-log coordinates.

    :param t_fs: Lag times in femtoseconds, starting at 0.
    :param msd: Mean-square displacement at those lags.
    :param float half_decade:
        Half-width of the fitting window in decades of t.  Wider
        smooths more.
    :param int npts: How many points to evaluate the slope at.
    :returns: ``(t_grid_fs, beta)``, both of length <= *npts*.
    """
    ok = (np.asarray(t_fs) > 0) & (np.asarray(msd) > 0)
    lt = np.log(np.asarray(t_fs)[ok])
    lm = np.log(np.asarray(msd)[ok])
    if len(lt) < 3:
        return np.asarray(t_fs)[ok], np.zeros(len(lt))
    idx = _log_grid(len(lt), npts)
    span = half_decade * np.log(10.0)
    beta = np.empty(len(idx), dtype=float)
    for i, j in enumerate(idx):
        sel = np.abs(lt - lt[j]) <= span
        if sel.sum() < 3:
            sel = slice(max(0, j - 1), min(len(lt), j + 2))
        beta[i] = np.polyfit(lt[sel], lm[sel], 1)[0]
    return np.asarray(t_fs)[ok][idx], beta


def diffusive_window(t_fs, msd, tol=0.1, max_dev=0.15, min_span=4.0,
                     npts=200):
    """
    The widest lag window over which *msd* grows linearly with time.

    Windows are scored on the mean of ``beta - 1`` so that a single
    noisy point does not split one, with *max_dev* bounding how far any
    point inside may stray.

    :param t_fs: Lag times in femtoseconds, starting at 0.
    :param msd: Mean-square displacement at those lags.
    :param float tol: Bound on the mean of ``beta - 1``.
    :param float max_dev: Bound on ``abs(beta - 1)`` at any point.
    :param float min_span:
        Smallest end/start ratio a window may have.  A caged atom is
        free for a few steps before it feels the cage, which looks
        diffusive over a narrow range of lags.
    :param int npts: How many points to evaluate the slope at.
    :returns: :class:`DiffusiveWindow`.
    """
    t_grid, beta = local_beta(t_fs, msd, npts=npts)
    dev = beta - 1.0
    best = None
    for i in range(len(t_grid)):
        for j in range(len(t_grid) - 1, i, -1):
            span = t_grid[j] / t_grid[i]
            if span < min_span:
                break
            if best is not None and span <= best[2]:
                break
            inside = dev[i:j + 1]
            if (abs(inside.mean()) <= tol
                    and np.abs(inside).max() <= max_dev):
                best = (i, j, span)
                break
    beta_max = float(beta.max()) if len(beta) else float('nan')
    if best is None:
        return DiffusiveWindow(None, None, None, beta_max)
    i, j = best[0], best[1]
    return DiffusiveWindow(float(t_grid[i]), float(t_grid[j]),
                           float(beta[i:j + 1].mean()), beta_max)


def mean_beta(t_fs, msd, start_fs, end_fs):
    """
    The slope of *msd* against *t_fs* in log-log over one window.

    This is what a species scores inside the window the run settled on,
    including a species that has no window of its own.

    :returns: The slope, or NaN if the window holds too few points.
    """
    t_fs, msd = np.asarray(t_fs), np.asarray(msd)
    sel = (t_fs >= start_fs) & (t_fs <= end_fs) & (t_fs > 0) & (msd > 0)
    if sel.sum() < 3:
        return float('nan')
    return float(np.polyfit(np.log(t_fs[sel]), np.log(msd[sel]), 1)[0])


def decay_time(t_fs, vaf, k=2.0, nconsec=3):
    """
    The lag at which *vaf* has decayed into the noise of its own tail.

    The noise is taken from the last quarter of the curve, where the
    correlation is gone.

    :param float k: How many standard deviations count as decayed.
    :param int nconsec: How many points in a row must be that small.
    :returns: The lag in femtoseconds, or None if it never decays.
    """
    vaf = np.asarray(vaf)
    sigma = vaf[int(0.75 * len(vaf)):].std()
    if not sigma > 0:
        return None
    small = np.abs(vaf) < k * sigma
    run = 0
    for i, is_small in enumerate(small):
        run = run + 1 if is_small else 0
        if run >= nconsec:
            return float(t_fs[i - nconsec + 1])
    return None


def statistical_inefficiency(series, min_blocks=16):
    """
    How many steps of *series* a single independent sample is worth.

    Block means are taken at doubling block lengths; the ratio of their
    variance to the variance of the series, times the block length,
    rises and then levels off at twice the correlation time.  The first
    length whose value agrees with the next within the uncertainty of
    the variance estimate is taken as the onset.

    :param series:
        The series whose mean is the quantity of interest, one entry
        per time origin.
    :param int min_blocks:
        How many blocks the variance of the block means is still
        estimated from.
    :returns: The statistical inefficiency in steps, at least 1.
    """
    x = np.asarray(series, dtype=float)
    n = len(x)
    var = x.var(ddof=1) if n > 1 else 0.0
    if not var > 0:
        return 1.0

    def inefficiency(length):
        count = n // length
        means = x[:count * length].reshape(count, length).mean(axis=1)
        return length * means.var(ddof=1) / var, count

    length, value = 1, 1.0
    while 2 * length <= n // min_blocks:
        value, count = inefficiency(length)
        nxt, _ = inefficiency(2 * length)
        if nxt <= value * (1 + np.sqrt(2.0 / (count - 1))):
            return max(1.0, float(value))
        length *= 2
    return max(1.0, float(value))
