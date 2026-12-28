# -*- coding: utf-8 -*-
"""
Tests for samos.analysis.rdf.RDF.

The normalisation is the subject here: g(r) is defined as the mean of
the per-frame g(r), and the ideal-gas reference an atom is compared
against excludes the atom itself.
"""

import io
import unittest
import warnings
from contextlib import redirect_stdout

import numpy as np
from ase import Atoms

from samos.trajectory import Trajectory
from samos.analysis.rdf import RDF, MinimumImage


def _only_user_warnings():
    """Record only UserWarning inside a catch_warnings block.

    Newer numpy/ase combinations (Python 3.12+) raise their own
    DeprecationWarning from routine array-shape assignments deep
    inside ase, unrelated to anything under test here.  A plain
    ``simplefilter('always')`` would record that noise too and throw
    off counts/emptiness checks below, so ignore everything except
    the UserWarning the RDF/ADF radius guard actually raises.
    """
    warnings.simplefilter('ignore')
    warnings.simplefilter('always', category=UserWarning)


def _gas(nstep, symbols, length, seed=0, cells=None):
    """
    Build an ideal gas: positions drawn uniformly in the cell, so that
    g(r) is 1 everywhere and any deviation is a normalisation error.

    :param int nstep: Number of frames.
    :param str symbols: Chemical formula, e.g. ``'H100He100'``.
    :param float length: Edge of the cubic cell, in Angstrom.
    :param cells: Optional (nstep, 3, 3) array for a variable cell; the
        positions are then drawn in each frame's own cell.
    """
    rng = np.random.default_rng(seed)
    atoms = Atoms(symbols, cell=np.eye(3) * length, pbc=True)
    traj = Trajectory(atoms=atoms)
    frac = rng.random((nstep, len(atoms), 3))
    if cells is None:
        traj.set_positions(frac * length)
    else:
        traj.set_positions(np.einsum('sac,scd->sad', frac, cells))
        traj.set_cells(cells)
    return traj


def _breathing_cells(nstep, first, last):
    """Cubic cells whose edge grows linearly from *first* to *last*."""
    return np.array([np.eye(3) * length
                     for length in np.linspace(first, last, nstep)])


def _plateau(res, label, rmin):
    """Mean of g(r) beyond *rmin*, which should be 1 for an ideal gas."""
    radii = res.get_array('radii_{}'.format(label))
    return res.get_array('rdf_{}'.format(label))[radii > rmin].mean()


class TestVariableCellNormalisation(unittest.TestCase):
    """
    The density used to come from whichever frame happened to be
    sampled last, so reversing the frame order of an NPT trajectory
    rescaled g(r) by the ratio of the two end volumes.
    """

    def _traj(self, order):
        cells = _breathing_cells(40, 12.0, 18.0)
        traj = _gas(40, 'H30He30', 12.0, cells=cells)
        sliced = traj.slice_steps(order)
        return RDF(structures=sliced, verbosity=0).run(radius=5.0, nbins=50)

    def test_frame_order_does_not_change_the_rdf(self):
        forward = self._traj(slice(None))
        reverse = self._traj(slice(None, None, -1))
        for label in ('H_He', 'H_H', 'He_He'):
            np.testing.assert_allclose(
                forward.get_array('rdf_{}'.format(label)),
                reverse.get_array('rdf_{}'.format(label)),
                err_msg=label)

    def test_result_is_the_mean_of_the_per_frame_rdfs(self):
        # Two frames whose volumes differ by a factor of eight.  This is
        # what picks option C out of the alternatives: normalising the
        # summed histogram by the mean volume, or by the mean density,
        # gives a different answer here.
        cells = _breathing_cells(2, 10.0, 20.0)
        traj = _gas(2, 'H20He20', 10.0, cells=cells)
        both = RDF(structures=traj, verbosity=0).run(radius=4.0, nbins=40)
        singles = [
            RDF(structures=traj.slice_steps(slice(i, i + 1)), verbosity=0).run(
                radius=4.0, nbins=40)
            for i in (0, 1)
        ]
        np.testing.assert_allclose(
            both.get_array('rdf_H_He'),
            0.5 * (singles[0].get_array('rdf_H_He')
                   + singles[1].get_array('rdf_H_He')))


class TestIdealGasReference(unittest.TestCase):
    """
    An atom is not its own neighbour, so a species paired with itself
    has to be normalised by N-1.  Using N sent g(r) to (N-1)/N at large
    r -- a 1 % error for 100 atoms and 11 % for 10.
    """

    RADIUS, NBINS, LENGTH = 6.0, 60, 20.0

    def _reference(self, res, label):
        """
        Recover the ideal-gas neighbour count the normalisation used.

        ``rdf = counts / (4 pi r^2 dr) / (n_ideal / V)`` and ``counts``
        is the bin-by-bin difference of the running integral, so
        n_ideal follows exactly.  Reading it back is deterministic,
        unlike watching where g(r) plateaus, which needs far more
        sampling than a unit test can afford to resolve 1 %.
        """
        radii = res.get_array('radii_{}'.format(label))
        rdf = res.get_array('rdf_{}'.format(label))
        integral = res.get_array('int_{}'.format(label))
        counts = np.diff(np.concatenate(([0.0], integral)))
        binsize = self.RADIUS / self.NBINS
        shell = 4.0 * np.pi * radii**2 * binsize
        occupied = rdf > 0
        n_ideal = (counts[occupied] * self.LENGTH**3
                   / (shell[occupied] * rdf[occupied]))
        # One constant, whatever the bin.
        np.testing.assert_allclose(n_ideal, n_ideal[0])
        return n_ideal[0]

    def _run(self, symbols, **kwargs):
        traj = _gas(20, symbols, self.LENGTH)
        return RDF(structures=traj, verbosity=0).run(
            radius=self.RADIUS, nbins=self.NBINS, **kwargs)

    def test_like_pair_excludes_the_atom_itself(self):
        res = self._run('H100')
        self.assertAlmostEqual(self._reference(res, 'H_H'), 99.0, places=6)

    def test_unlike_pair_counts_every_atom(self):
        res = self._run('H100He80')
        self.assertAlmostEqual(self._reference(res, 'H_He'), 80.0, places=6)

    def test_overlapping_species_groups(self):
        # ind1 is H and He together, ind2 is He alone: they overlap
        # without being equal, so the reference is neither 100 nor 99
        # but 100 - 100/200, the chance that the centre atom is itself
        # one of the He atoms.
        res = self._run('H100He100',
                        species_pairs=[(('H', 'He'), 'He')])
        label = [name[len('rdf_'):] for name in res.get_arraynames()
                 if name.startswith('rdf_')][0]
        self.assertAlmostEqual(self._reference(res, label), 99.5, places=6)

    def test_ideal_gas_plateau_is_one(self):
        # The physics the above adds up to, at the sampling a unit test
        # can afford: loose, and only a smoke test.
        res = RDF(structures=_gas(60, 'H100He100', self.LENGTH),
                  verbosity=0).run(radius=self.RADIUS, nbins=self.NBINS)
        for label in ('H_H', 'H_He'):
            self.assertAlmostEqual(_plateau(res, label, 4.0), 1.0,
                                   delta=0.02)


class TestRunningIntegral(unittest.TestCase):
    """
    The int_* arrays are neighbour counts and carry no volume factor,
    so neither the per-frame normalisation nor the N-1 reference
    touches them.
    """

    def test_integral_counts_ideal_gas_neighbours(self):
        n, length = 100, 20.0
        res = RDF(structures=_gas(60, 'H{}'.format(n), length),
                  verbosity=0).run(radius=6.0, nbins=60)
        radii = res.get_array('radii_H_H')
        integral = res.get_array('int_H_H')
        # <n(r)> = rho * 4/3 pi r^3 with rho = (N - 1) / V.  The sum
        # includes every bin whole, so it is the count inside the outer
        # edge of the bin, half a binsize beyond the centre in radii.
        binsize = 6.0 / 60
        edges = radii + 0.5 * binsize
        expected = ((n - 1) / length**3) * (4. / 3.) * np.pi * edges**3
        np.testing.assert_allclose(integral[radii > 3], expected[radii > 3],
                                   rtol=0.03)


class TestMinimumImageInRDF(unittest.TestCase):
    """RDF.run used to test only the eight corners of the cell, which
    misses the nearest image when the basis is not reduced."""

    # The same simple cubic lattice, described twice.  Shearing b by
    # three lattice vectors changes no atom position and no volume, so
    # every physical result has to come out identical.
    CUBIC = np.eye(3) * 6.0
    SHEARED = np.array([[6., 0., 0.], [18., 6., 0.], [0., 0., 6.]])

    def _traj(self, cell, nstep=10, seed=12):
        rng = np.random.default_rng(seed)
        atoms = Atoms('H20He20', cell=self.CUBIC, pbc=True)
        positions = rng.random((nstep, len(atoms), 3)) @ self.CUBIC
        atoms.set_cell(cell)
        traj = Trajectory(atoms=atoms)
        traj.set_positions(positions)
        return traj

    def test_rdf_is_independent_of_the_cell_basis(self):
        """With the eight-corner scheme the sheared basis lost about a
        sixth of all pairs, because their nearest image lay further
        than one cell vector away."""
        # 2.9 A is inside max_radius (3.0 A) for both, so neither run
        # trips the radius guard.
        cubic = RDF(structures=self._traj(self.CUBIC), verbosity=0).run(
            radius=2.9, nbins=30)
        sheared = RDF(structures=self._traj(self.SHEARED), verbosity=0).run(
            radius=2.9, nbins=30)
        for name in cubic.get_arraynames():
            np.testing.assert_allclose(
                sheared.get_array(name), cubic.get_array(name),
                err_msg=name)

    def test_the_two_bases_really_are_the_same_lattice(self):
        """Guards the fixture itself: if the shear stopped being a
        lattice-preserving one, the test above would prove nothing."""
        self.assertAlmostEqual(np.linalg.det(self.CUBIC),
                               np.linalg.det(self.SHEARED), places=9)
        # Every sheared vector is an integer combination of cubic ones.
        coeffs = self.SHEARED @ np.linalg.inv(self.CUBIC)
        np.testing.assert_allclose(coeffs, np.round(coeffs), atol=1e-12)


class TestRadiusGuard(unittest.TestCase):
    """Past half the shortest lattice vector a pair has more than one
    image in range and only the nearest is counted, so g(r) is biased
    low.  That used to happen silently."""

    def _traj(self, length=10.0, nstep=5, seed=1):
        return _gas(nstep, 'H8He8', length, seed=seed)

    def test_radius_within_the_cell_is_quiet(self):
        with warnings.catch_warnings(record=True) as caught:
            _only_user_warnings()
            RDF(structures=self._traj(), verbosity=0).run(radius=4.0, nbins=20)
        self.assertEqual([str(w.message) for w in caught], [])

    def test_radius_beyond_half_the_lattice_vector_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            _only_user_warnings()
            RDF(structures=self._traj(), verbosity=0).run(radius=6.0, nbins=20)
        self.assertEqual(len(caught), 1)
        self.assertIn('biased low', str(caught[0].message))

    def test_warning_is_emitted_once_per_run(self):
        """The check runs per frame for a variable cell; the user
        should not get one warning per frame."""
        cells = _breathing_cells(20, 10.0, 12.0)
        traj = _gas(20, 'H8He8', 10.0, cells=cells)
        with warnings.catch_warnings(record=True) as caught:
            _only_user_warnings()
            RDF(structures=traj, verbosity=0).run(radius=6.0, nbins=20)
        self.assertEqual(len(caught), 1)

    def test_limit_is_the_lattice_not_the_supplied_basis(self):
        """An fcc primitive cell of a=8 has 4.6 A perpendicular widths
        but 5.66 A lattice vectors, so the limit is 2.83 A."""
        cell = 8.0*np.array([[0., .5, .5], [.5, 0., .5], [.5, .5, 0.]])
        self.assertAlmostEqual(MinimumImage(cell).max_radius,
                               0.5 * 8.0 / np.sqrt(2.), places=10)


def _gas_in_cell(nstep, symbols, cell, seed=0, cells=None):
    """
    Ideal gas in an arbitrary *cell*, given as a 3x3 matrix or as three
    edge lengths.  Positions are drawn uniformly in fractional
    coordinates, so they fill whatever cell shape is asked for.
    """
    cell = np.asarray(cell, dtype=float)
    if cell.shape == (3,):
        cell = np.diag(cell)
    rng = np.random.default_rng(seed)
    atoms = Atoms(symbols, cell=cell, pbc=True)
    traj = Trajectory(atoms=atoms)
    frac = rng.random((nstep, len(atoms), 3))
    if cells is None:
        traj.set_positions(np.einsum('sac,cd->sad', frac, cell))
    else:
        traj.set_positions(np.einsum('sac,scd->sad', frac, cells))
        traj.set_cells(cells)
    return traj


class TestOrthoSkewAgreement(unittest.TestCase):
    """
    The ortho algorithm (a periodic k-d tree) and the skew one (every
    pair against all 27 neighbour images) compute the same quantity:
    the distance to the nearest periodic image.  Everything the two
    produce therefore has to match, not just the histogram, so these
    tests compare every array and every attribute.
    """

    TRICLINIC = np.array([[10., 0., 0.], [3., 10., 0.], [2., 4., 10.]])

    def _assert_same_result(self, traj, **kwargs):
        """Run both algorithms and compare everything they return."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ortho = RDF(structures=traj, verbosity=0).run(
                method='ortho', **kwargs)
            skew = RDF(structures=traj, verbosity=0).run(
                method='skew', **kwargs)

        self.assertEqual(sorted(ortho.get_arraynames()),
                         sorted(skew.get_arraynames()))
        self.assertEqual(sorted(ortho.get_attrs()), sorted(skew.get_attrs()))
        # An empty result would pass every comparison below.
        self.assertTrue(ortho.get_arraynames())

        for name in ortho.get_arraynames():
            np.testing.assert_allclose(
                ortho.get_array(name), skew.get_array(name),
                rtol=1e-12, atol=0.0,
                err_msg='array {} differs'.format(name))
        for name, value in ortho.get_attrs().items():
            other = skew.get_attr(name)
            if isinstance(value, float):
                self.assertAlmostEqual(
                    value, other, places=10,
                    msg='attribute {} differs'.format(name))
            else:
                self.assertEqual(value, other,
                                 'attribute {} differs'.format(name))
        return ortho

    def test_cubic_cell(self):
        """Three species, so the pairs cover a species with itself, two
        different species, and a species that is in both lists."""
        traj = _gas_in_cell(15, 'H20He20Li10', [12.0] * 3)
        self._assert_same_result(traj, radius=5.0)

    def test_orthorhombic_with_unequal_edges(self):
        """Catches anywhere a single box length is assumed."""
        traj = _gas_in_cell(15, 'H20He20', [9.0, 13.0, 17.0])
        self._assert_same_result(traj, radius=4.0)

    def test_overlapping_species_groups(self):
        """A pair whose two index lists share atoms exercises the
        self-pair mask, which is what stops an atom being counted as
        its own neighbour at r=0."""
        traj = _gas_in_cell(10, 'H20He20Li10', [12.0] * 3)
        res = self._assert_same_result(
            traj, radius=5.0,
            species_pairs=[(('H', 'Li'), 'H'), ('He', ('H', 'He'))])
        # No spike in the first bin: an atom is not its own neighbour.
        self.assertEqual(res.get_array('rdf_spec_0_H')[0], 0.0)

    def test_variable_cell(self):
        traj = _gas_in_cell(12, 'H20He20', [12.0] * 3,
                            cells=_breathing_cells(12, 12.0, 18.0))
        self._assert_same_result(traj, radius=5.0)

    def test_sampling_window(self):
        traj = _gas_in_cell(30, 'H20He20', [12.0] * 3)
        self._assert_same_result(traj, radius=5.0,
                                 istart=3, istop=27, stepsize=4)

    def test_radius_beyond_the_minimum_image_limit(self):
        """Past half the shortest lattice vector both algorithms count
        only the nearest image and so are biased low.  They have to be
        biased identically, and the warning has to still fire."""
        traj = _gas_in_cell(10, 'H20He20', [10.0] * 3)
        with warnings.catch_warnings(record=True) as caught:
            _only_user_warnings()
            RDF(structures=traj, verbosity=0).run(radius=8.0, method='ortho')
        self.assertEqual(len(caught), 1)
        self.assertIn('biased low', str(caught[0].message))
        self._assert_same_result(traj, radius=8.0)

    def test_atoms_on_the_cell_boundary(self):
        """A coordinate a hair below zero folds to exactly the edge
        under a plain modulo, which cKDTree rejects outright.  Atoms
        sitting on 0 and on the far face must also not be doubled."""
        length = 10.0
        positions = np.array([[[-1e-17, 1.0, 1.0],
                               [0.0, 5.0, 5.0],
                               [length - 1e-13, 2.0, 2.0],
                               [-1e-9, 8.0, 8.0],
                               [3.0, 3.0, 3.0],
                               [7.0, 7.0, 7.0]]])
        atoms = Atoms('H3He3', cell=np.eye(3) * length, pbc=True)
        traj = Trajectory(atoms=atoms)
        traj.set_positions(positions)
        self._assert_same_result(traj, radius=4.0)

    def test_nearly_orthorhombic_cell_still_takes_ortho(self):
        """Rounding junk off the diagonal must not push a cubic cell
        onto the slow path, and must not change the answer either."""
        cell = np.eye(3) * 12.0
        cell[0, 1] = 1e-14
        traj = _gas_in_cell(10, 'H20He20', cell)
        buffer = io.StringIO()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with redirect_stdout(buffer):
                RDF(structures=traj).run(radius=4.0)
        self.assertIn('faster ortho algorithm', buffer.getvalue())
        self._assert_same_result(traj, radius=4.0)


class TestAlgorithmSelection(unittest.TestCase):
    """Which algorithm gets picked, and what is said about it."""

    TRICLINIC = np.array([[10., 0., 0.], [3., 10., 0.], [2., 4., 10.]])

    def _run_capturing_output(self, traj, **kwargs):
        buffer = io.StringIO()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with redirect_stdout(buffer):
                RDF(structures=traj).run(radius=4.0, **kwargs)
        return buffer.getvalue()

    def test_auto_picks_ortho_for_an_orthorhombic_cell(self):
        traj = _gas_in_cell(5, 'H10He10', [12.0] * 3)
        out = self._run_capturing_output(traj)
        self.assertIn('faster ortho algorithm', out)
        self.assertIn('detected as orthorhombic', out)

    def test_auto_picks_skew_for_a_triclinic_cell(self):
        traj = _gas_in_cell(5, 'H10He10', self.TRICLINIC)
        out = self._run_capturing_output(traj)
        self.assertIn('slower skew algorithm', out)
        self.assertIn('not orthorhombic', out)

    def test_forcing_skew_says_it_was_requested(self):
        traj = _gas_in_cell(5, 'H10He10', [12.0] * 3)
        out = self._run_capturing_output(traj, method='skew')
        self.assertIn('slower skew algorithm', out)
        self.assertIn('requested', out)

    def test_mixed_cell_shapes_report_both(self):
        """Half the frames orthorhombic, half not."""
        cells = np.array([np.eye(3) * 12.0] * 3
                         + [self.TRICLINIC] * 2)
        traj = _gas_in_cell(5, 'H10He10', np.eye(3) * 12.0, cells=cells)
        out = self._run_capturing_output(traj)
        self.assertIn('for 3 of 5 frames', out)
        self.assertIn('cell shape changes', out)

    def test_ortho_refuses_a_triclinic_cell(self):
        traj = _gas_in_cell(5, 'H10He10', self.TRICLINIC)
        with self.assertRaises(ValueError) as ctx:
            RDF(structures=traj, verbosity=0).run(radius=4.0, method='ortho')
        self.assertIn('5 sampled frames', str(ctx.exception))

    def test_unknown_method_is_rejected(self):
        traj = _gas_in_cell(5, 'H10He10', [12.0] * 3)
        with self.assertRaises(ValueError) as ctx:
            RDF(structures=traj, verbosity=0).run(radius=4.0, method='fast')
        self.assertIn("'auto', 'ortho', 'skew' or 'images'",
                      str(ctx.exception))


class TestPeriodicImages(unittest.TestCase):
    """
    ``method='images'`` tiles the cell instead of folding to the
    nearest image, so it is the one algorithm that stays unbiased past
    half the shortest lattice vector.  Inside that radius it has to
    agree with the other two, bar the one normalisation it defines
    differently; outside it, it is the only one that is right.
    """

    TRICLINIC = np.array([[10., 0., 0.], [3., 10., 0.], [2., 4., 10.]])

    def test_unlike_pair_matches_ortho_inside_the_cell(self):
        """Below half the cell an atom has exactly one image in range,
        so tiling can only find what folding already found."""
        traj = _gas_in_cell(8, 'H30He30', [12.0] * 3)
        kwargs = dict(radius=5.0, nbins=50)
        images = RDF(structures=traj, verbosity=0).run(
            method='images', **kwargs)
        ortho = RDF(structures=traj, verbosity=0).run(
            method='ortho', **kwargs)
        for name in ('rdf_H_He', 'int_H_He'):
            np.testing.assert_allclose(
                images.get_array(name), ortho.get_array(name),
                rtol=1e-12, atol=0.0, err_msg=name)

    def test_like_pair_differs_only_by_the_ideal_gas_reference(self):
        """The pairs found are the same; what they are divided by is
        not.  Tiling compares against all N atoms of the species and
        folding against N-1, so the two differ by exactly that ratio
        and by nothing else."""
        n_atoms = 30
        traj = _gas_in_cell(8, 'H{}He{}'.format(n_atoms, n_atoms),
                            [12.0] * 3)
        kwargs = dict(radius=5.0, nbins=50)
        images = RDF(structures=traj, verbosity=0).run(
            method='images', **kwargs)
        ortho = RDF(structures=traj, verbosity=0).run(
            method='ortho', **kwargs)
        np.testing.assert_allclose(
            images.get_array('rdf_H_H'),
            ortho.get_array('rdf_H_H') * (n_atoms - 1) / n_atoms,
            rtol=1e-12, atol=0.0)

    def test_skewed_cell_matches_skew_inside_the_cell(self):
        """Tiling counts perpendicular widths where folding reduces
        the basis, so the two agree on a triclinic cell only if the
        image count is worked out from the right lengths."""
        traj = _gas_in_cell(8, 'H30He30', self.TRICLINIC)
        kwargs = dict(radius=3.0, nbins=30)
        images = RDF(structures=traj, verbosity=0).run(
            method='images', **kwargs)
        skew = RDF(structures=traj, verbosity=0).run(
            method='skew', **kwargs)
        np.testing.assert_allclose(
            images.get_array('rdf_H_He'), skew.get_array('rdf_H_He'),
            rtol=1e-12, atol=0.0)

    def test_variable_cell_retiles_per_frame(self):
        """The number of images a radius needs depends on the cell, so
        an NPT trajectory has to be re-tiled frame by frame.  Holding
        the first frame's tiling would misplace every later frame."""
        cells = _breathing_cells(6, 12.0, 18.0)
        traj = _gas(6, 'H30He30', 12.0, cells=cells)
        kwargs = dict(radius=5.0, nbins=50)
        images = RDF(structures=traj, verbosity=0).run(
            method='images', **kwargs)
        ortho = RDF(structures=traj, verbosity=0).run(
            method='ortho', **kwargs)
        np.testing.assert_allclose(
            images.get_array('rdf_H_He'), ortho.get_array('rdf_H_He'),
            rtol=1e-12, atol=0.0)

    def test_ideal_gas_stays_flat_beyond_half_the_cell(self):
        """The point of the whole thing.  A gas has g(r) = 1 at every
        r; folding to the nearest image loses the pairs that sit in
        the corners of the box and so falls away past half the cell,
        and tiling does not.

        An unlike pair, because the atoms of the other species are
        randomly placed in every image.  A like pair would carry the
        peaks of the atom's own lattice of images on top of the
        plateau."""
        traj = _gas_in_cell(10, 'H200He200', [12.0] * 3)
        kwargs = dict(radius=10.0, nbins=100)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            images = RDF(structures=traj, verbosity=0).run(
                method='images', **kwargs)
            ortho = RDF(structures=traj, verbosity=0).run(
                method='ortho', **kwargs)
        # A band and not a tail, because the tail of the folded run
        # runs over the very region the two disagree in.
        def band(res, low, high):
            radii = res.get_array('radii_H_He')
            inside = (radii > low) & (radii < high)
            return res.get_array('rdf_H_He')[inside].mean()

        # Inside the cell both are flat, so what follows is about the
        # radius and not about the normalisation.
        self.assertAlmostEqual(band(images, 2.0, 5.5), 1.0, places=2)
        self.assertAlmostEqual(band(ortho, 2.0, 5.5), 1.0, places=2)
        # Past half the cell they part company: folding keeps only the
        # nearest image and so finds a fifth of the neighbours.
        self.assertAlmostEqual(band(images, 7.0, 10.0), 1.0, places=2)
        self.assertLess(band(ortho, 7.0, 10.0), 0.3)

    def test_a_lone_atom_sees_its_own_lattice(self):
        """One atom in a cubic cell is a simple cubic lattice, and the
        running integral has to count its shells: 6 face neighbours at
        a, 12 edge ones at a*sqrt(2), 8 corner ones at a*sqrt(3).

        Nothing else in the suite covers an atom's own images, and
        they are what carries the long-range order of a crystal."""
        edge = 6.0
        atoms = Atoms('H', cell=np.eye(3) * edge, pbc=True)
        traj = Trajectory(atoms=atoms)
        traj.set_positions(np.zeros((1, 1, 3)))
        res = RDF(structures=traj, verbosity=0).run(
            radius=11.0, nbins=1100, method='images')

        radii = res.get_array('radii_H_H')
        integral = res.get_array('int_H_H')
        outer_edge = radii + 0.5 * (radii[1] - radii[0])

        def within(radius):
            return integral[outer_edge <= radius][-1]

        # Each radius sits in the gap between two shells, so the count
        # there is exact and does not depend on the binning.
        self.assertAlmostEqual(within(5.5), 0.0, places=9)
        self.assertAlmostEqual(within(7.0), 6.0, places=9)
        self.assertAlmostEqual(within(9.0), 18.0, places=9)
        self.assertAlmostEqual(within(10.9), 26.0, places=9)

    def test_a_lone_atom_has_no_pairs_without_tiling(self):
        """The contrast to the test above: folding to the nearest
        image leaves a single atom with nobody to pair with, and the
        pair is dropped rather than reported as zeros."""
        atoms = Atoms('H', cell=np.eye(3) * 6.0, pbc=True)
        traj = Trajectory(atoms=atoms)
        traj.set_positions(np.zeros((1, 1, 3)))
        res = RDF(structures=traj, verbosity=0).run(radius=2.9, nbins=29)
        self.assertNotIn('rdf_H_H', res.get_arraynames())

    def test_radius_beyond_the_cell_does_not_warn(self):
        """The guard warns that only the nearest image is counted.
        Tiling counts all of them, so there is nothing to warn about
        and the warning would be wrong."""
        traj = _gas(5, 'H8He8', 10.0)
        with warnings.catch_warnings(record=True) as caught:
            _only_user_warnings()
            RDF(structures=traj, verbosity=0).run(
                radius=9.0, nbins=45, method='images')
        self.assertEqual([str(w.message) for w in caught], [])

    def test_images_says_it_was_requested(self):
        traj = _gas_in_cell(5, 'H10He10', [12.0] * 3)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            RDF(structures=traj).run(radius=4.0, method='images')
        self.assertIn('every periodic image', buffer.getvalue())

    def test_auto_never_picks_images(self):
        """It changes what is counted and not only how, so it is only
        ever used when asked for by name."""
        for cell in ([12.0] * 3, self.TRICLINIC):
            traj = _gas_in_cell(5, 'H10He10', cell)
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                RDF(structures=traj).run(radius=4.0, method='auto')
            self.assertNotIn('every periodic image', buffer.getvalue())


class TestPairDensity(unittest.TestCase):
    """
    The pair density is the local number density of species 2 at a
    distance r from an atom of species 1, in A^-3.  It needs no cell,
    which is what an isolated system has, and g(r) is it divided by the
    number density of the frame.
    """

    LENGTH = 20.0

    def _molecule(self, nstep=2, cell=None, pbc=False):
        """Water, optionally in a box of vacuum."""
        water = np.array([[0.0, 0.0, 0.0],
                          [0.96, 0.0, 0.0],
                          [-0.24, 0.93, 0.0]])
        atoms = Atoms('OH2', pbc=pbc,
                      cell=np.zeros((3, 3)) if cell is None else cell)
        traj = Trajectory(atoms=atoms)
        traj.set_positions(np.array([water] * nstep))
        return traj

    def test_it_is_g_of_r_times_the_density(self):
        """The identity the two arrays stand in, on a fixed cell."""
        traj = _gas(20, 'H60He40', self.LENGTH)
        res = RDF(structures=traj, verbosity=0).run(radius=6.0, nbins=60)
        volume = self.LENGTH ** 3
        for label, n_ideal in (('H_H', 60 - 1.0), ('H_He', 40.0)):
            np.testing.assert_allclose(
                res.get_array('rdf_{}'.format(label)),
                res.get_array('pairdens_{}'.format(label))
                * volume / n_ideal,
                rtol=1e-12)

    def test_an_ideal_gas_sits_at_the_number_density(self):
        traj = _gas(60, 'H100', self.LENGTH)
        res = RDF(structures=traj, verbosity=0).run(radius=6.0, nbins=60)
        radii = res.get_array('radii_H_H')
        plateau = res.get_array('pairdens_H_H')[radii > 4.0].mean()
        self.assertAlmostEqual(plateau, 99.0 / self.LENGTH ** 3,
                               delta=0.0005)

    def test_two_atoms_at_a_known_distance(self):
        """One neighbour in one bin, spread over that bin's shell."""
        atoms = Atoms('HHe', pbc=True, cell=np.eye(3) * 30.0)
        traj = Trajectory(atoms=atoms)
        traj.set_positions(np.array(
            [[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]]))
        res = RDF(structures=traj, verbosity=0).run(radius=10.0, nbins=20)
        radii = res.get_array('radii_H_He')
        pairdens = res.get_array('pairdens_H_He')
        binsize = 10.0 / 20
        filled = np.flatnonzero(pairdens)
        self.assertEqual(len(filled), 1)
        bin_centre = radii[filled[0]]
        self.assertAlmostEqual(
            pairdens[filled[0]],
            1.0 / (4.0 * np.pi * bin_centre ** 2 * binsize), places=12)

    def test_a_molecule_has_no_g_of_r(self):
        res = RDF(structures=self._molecule(), verbosity=0).run(
            radius=3.0, nbins=60)
        names = res.get_arraynames()
        self.assertIn('pairdens_H_O', names)
        self.assertNotIn('rdf_H_O', names)
        self.assertFalse(res.get_attr('periodic'))

    def test_a_molecule_still_counts_its_neighbours(self):
        """Counted per atom of the first species, so water gives one O
        per H and one other H per H."""
        res = RDF(structures=self._molecule(), verbosity=0).run(
            radius=3.0, nbins=60)
        self.assertAlmostEqual(res.get_array('int_H_O')[-1], 1.0,
                               places=12)
        self.assertAlmostEqual(res.get_array('int_H_H')[-1], 1.0,
                               places=12)

    def test_a_periodic_run_still_reports_g_of_r(self):
        res = RDF(structures=_gas(5, 'H20He20', self.LENGTH),
                  verbosity=0).run(radius=5.0, nbins=50)
        self.assertIn('rdf_H_He', res.get_arraynames())
        self.assertTrue(res.get_attr('periodic'))

    def test_a_padded_box_does_not_count_images(self):
        """Two atoms 9 A apart in a 10 A box of vacuum are 9 A apart,
        not 1 A: the box is padding, not a lattice."""
        positions = np.array([[[0.5, 0.5, 0.5], [9.5, 0.5, 0.5]]])
        cell = np.eye(3) * 10.0
        distances = {}
        for pbc in (True, False):
            traj = Trajectory(atoms=Atoms('HHe', pbc=pbc, cell=cell))
            traj.set_positions(positions)
            with warnings.catch_warnings():
                # The periodic half asks for 9.5 A in a 10 A cell,
                # which the radius guard rightly complains about.
                warnings.simplefilter('ignore')
                res = RDF(structures=traj, verbosity=0).run(
                    radius=9.5, nbins=95)
            distances[pbc] = res.get_attr('shortest_distance')
        self.assertAlmostEqual(distances[True], 1.0, places=6)
        self.assertAlmostEqual(distances[False], 9.0, places=6)

    def test_a_periodic_algorithm_is_refused_without_a_cell(self):
        for method in ('ortho', 'skew', 'images'):
            with self.assertRaises(ValueError) as ctx:
                RDF(structures=self._molecule(), verbosity=0).run(
                    radius=3.0, method=method)
            self.assertIn('isolated', str(ctx.exception))

    def test_the_isolated_run_says_what_it_did(self):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            RDF(structures=self._molecule()).run(radius=3.0)
        self.assertIn('isolated', buffer.getvalue())

    def test_frames_must_agree_on_the_boundary_conditions(self):
        from samos.structurelist import StructureList
        water = np.zeros((3, 3))
        water[1, 0] = 0.96
        structures = StructureList.from_frames(
            [water, water], [['O', 'H', 'H']] * 2,
            np.array([np.eye(3) * 10.0] * 2),
            pbc=[[True] * 3, [False] * 3])
        with self.assertRaises(ValueError) as ctx:
            RDF(structures=structures, verbosity=0).run(radius=3.0)
        self.assertIn('boundary conditions', str(ctx.exception))


class TestWrappedPositions(unittest.TestCase):
    """The RDF wraps every position into the cell itself, so a
    trajectory marked as holding wrapped positions is no obstacle to
    it."""

    def test_the_rdf_runs_on_wrapped_positions(self):
        rng = np.random.default_rng(3)
        traj = Trajectory(
            atoms=Atoms('H2O2', cell=np.eye(3) * 10, pbc=True),
            timestep=1.,
            positions=rng.random((10, 4, 3)) * 10,
            positions_wrapped=True)
        res = RDF(structures=traj, verbosity=0).run(radius=4.0, nbins=20)
        self.assertTrue(res.get_arraynames())
if __name__ == '__main__':
    unittest.main()
