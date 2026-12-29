# -*- coding: utf-8 -*-
"""Tests for the legacy VTK writers and the isosurface level."""

import os
import sys
import tempfile
import unittest

import numpy as np

from samos.io.vtk import grid_points, is_orthogonal, write_vtk, \
    write_vtk_points
from samos.plotting.plot_density import _pyvista, level_enclosing
from samos.utils.exceptions import InputError


def parse_vtk(path):
    """
    The header fields, the points and the scalars of a legacy VTK file.
    """
    with open(path) as f:
        lines = [line.strip() for line in f if line.strip()]
    parsed = {'dataset': lines[3].split()[1], 'points': [], 'scalars': []}
    index = 4
    while not lines[index].startswith(('POINTS', 'POINT_DATA')):
        key, _, rest = lines[index].partition(' ')
        parsed[key] = [float(v) for v in rest.split()]
        index += 1
    if lines[index].startswith('POINTS'):
        npoints = int(lines[index].split()[1])
        for line in lines[index + 1:index + 1 + npoints]:
            parsed['points'].append([float(v) for v in line.split()])
        index += 1 + npoints
    while not lines[index].startswith('LOOKUP_TABLE'):
        index += 1
    for line in lines[index + 1:]:
        if line[0].isalpha():
            break
        parsed['scalars'].extend(float(v) for v in line.split())
    parsed['points'] = np.array(parsed['points'])
    parsed['scalars'] = np.array(parsed['scalars'])
    return parsed


class TestOrthogonalGrid(unittest.TestCase):
    """An orthogonal cell needs no point coordinates, so the grid is
    written as a spacing and an origin."""

    def setUp(self):
        self.cell = np.diag([4.0, 6.0, 8.0])
        self.data = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'grid.vtk')
            write_vtk(self.cell, self.data, path)
            self.parsed = parse_vtk(path)

    def test_header_carries_the_spacing_and_the_wrapped_shape(self):
        self.assertEqual(self.parsed['dataset'], 'STRUCTURED_POINTS')
        self.assertEqual(self.parsed['DIMENSIONS'], [3.0, 4.0, 5.0])
        self.assertEqual(self.parsed['ORIGIN'], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(self.parsed['SPACING'], [2.0, 2.0, 2.0])

    def test_the_first_layer_is_repeated_at_the_far_end(self):
        # The values run with the first index fastest.
        written = self.parsed['scalars'].reshape((3, 4, 5), order='F')
        np.testing.assert_allclose(written[:2, :3, :4], self.data)
        np.testing.assert_allclose(written[-1], written[0])
        np.testing.assert_allclose(written[:, -1], written[:, 0])
        np.testing.assert_allclose(written[:, :, -1], written[:, :, 0])


class TestSkewedGrid(unittest.TestCase):
    """A skewed cell cannot be written as a spacing, so every point
    carries its own position."""

    def test_points_span_the_cell(self):
        cell = np.array([[4.0, 0.0, 0.0], [1.0, 4.0, 0.0], [0.0, 0.0, 4.0]])
        data = np.zeros((2, 2, 2))
        data[1, 1, 1] = 1.0
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'grid.vtk')
            write_vtk(cell, data, path)
            parsed = parse_vtk(path)
        self.assertEqual(parsed['dataset'], 'STRUCTURED_GRID')
        self.assertEqual(len(parsed['points']), 27)
        np.testing.assert_allclose(parsed['points'][0], [0.0, 0.0, 0.0])
        # The last point sits on the far corner, which the wrap adds.
        np.testing.assert_allclose(parsed['points'][-1], cell.sum(axis=0))
        # The first index runs fastest, so the second point is one
        # step along the first lattice vector.
        np.testing.assert_allclose(parsed['points'][1], cell[0] / 2)

    def test_a_cell_with_a_single_off_diagonal_is_not_orthogonal(self):
        cell = np.diag([4.0, 4.0, 4.0])
        self.assertTrue(is_orthogonal(cell))
        cell[2, 0] = 0.5
        self.assertFalse(is_orthogonal(cell))

    def test_grid_points_run_with_the_first_index_fastest(self):
        cell = np.diag([2.0, 4.0, 8.0])
        points = grid_points(cell, (3, 3, 3))
        np.testing.assert_allclose(points[1], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(points[3], [0.0, 2.0, 0.0])
        np.testing.assert_allclose(points[9], [0.0, 0.0, 4.0])


class TestAtoms(unittest.TestCase):
    """The atoms go beside the grid as points carrying their element."""

    def test_positions_and_atomic_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'atoms.vtk')
            write_vtk_points(
                ['Li', 'O'], [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], path)
            parsed = parse_vtk(path)
            with open(path) as f:
                text = f.read()
        self.assertEqual(parsed['dataset'], 'POLYDATA')
        np.testing.assert_allclose(
            parsed['points'], [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        np.testing.assert_allclose(parsed['scalars'], [3.0, 8.0])
        self.assertIn('VERTICES 2 4', text)

    def test_a_position_per_symbol_is_required(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                write_vtk_points(
                    ['Li', 'O'], [[0.0, 0.0, 0.0]],
                    os.path.join(d, 'atoms.vtk'))


class TestLevelEnclosing(unittest.TestCase):
    """The default isovalue is read off the density it encloses."""

    def test_half_of_a_two_valued_grid(self):
        data = np.array([4.0, 4.0, 1.0, 1.0, 1.0, 1.0])
        self.assertAlmostEqual(level_enclosing(data, 0.5), 4.0)
        self.assertAlmostEqual(level_enclosing(data, 1.0), 1.0)

    def test_everything_above_the_level_sums_to_the_fraction(self):
        rng = np.random.default_rng(0)
        data = rng.random((10, 10, 10))
        level = level_enclosing(data, 0.3)
        self.assertAlmostEqual(
            data[data >= level].sum() / data.sum(), 0.3, places=2)

    def test_an_empty_density_has_no_surface(self):
        with self.assertRaises(InputError):
            level_enclosing(np.zeros((3, 3, 3)), 0.5)

    def test_a_fraction_outside_zero_to_one_is_refused(self):
        with self.assertRaises(InputError):
            level_enclosing(np.ones((3, 3, 3)), 1.5)


class TestPyvistaReadsWhatWeWrite(unittest.TestCase):
    """The point of the format: pyvista opens the file and contours
    it."""

    def setUp(self):
        try:
            import pyvista
        except ImportError:
            self.skipTest('pyvista is not installed')
        self.pyvista = pyvista

    def grid(self, cell):
        shape = (12, 12, 12)
        frac = np.stack(np.meshgrid(
            *[np.arange(n) / n for n in shape], indexing='ij'), axis=-1)
        return np.exp(-40 * ((frac - 0.5) ** 2).sum(axis=-1))

    def test_both_cell_shapes_contour(self):
        cells = {
            'orthogonal': np.diag([6.0, 6.0, 6.0]),
            'skewed': np.array([[6.0, 0.0, 0.0], [2.0, 6.0, 0.0],
                                [0.0, 0.0, 6.0]]),
        }
        for name, cell in cells.items():
            with self.subTest(cell=name):
                data = self.grid(cell)
                with tempfile.TemporaryDirectory() as d:
                    path = os.path.join(d, 'grid.vtk')
                    write_vtk(cell, data, path)
                    mesh = self.pyvista.read(path)
                np.testing.assert_allclose(
                    mesh.point_data['density'].max(), data.max(), rtol=1e-3)
                surface = mesh.contour(
                    [level_enclosing(data, 0.5)], scalars='density')
                self.assertGreater(surface.n_points, 0)


class TestWithoutPyvista(unittest.TestCase):
    """pyvista is an optional dependency, so its absence has to say
    what to install."""

    def test_the_message_names_the_extra(self):
        saved = sys.modules.get('pyvista')
        sys.modules['pyvista'] = None
        try:
            with self.assertRaises(InputError) as cm:
                _pyvista()
        finally:
            if saved is None:
                del sys.modules['pyvista']
            else:
                sys.modules['pyvista'] = saved
        self.assertIn('samos[plot3d]', str(cm.exception))


if __name__ == '__main__':
    unittest.main()
