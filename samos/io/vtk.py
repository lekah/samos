# -*- coding: utf-8 -*-
"""
Writers for the legacy VTK format, which ParaView, PyVista and VisIt
read.  The format holds one dataset per file, so a grid and the atoms
it belongs to go into two files.
"""
import numpy as np

from ase.data import atomic_numbers


_HEADER = '# vtk DataFile Version 2.0\n{}\nASCII\n'


def is_orthogonal(cell):
    """Whether *cell* has its lattice vectors along x, y and z."""
    cell = np.asarray(cell, dtype=float)
    return np.allclose(cell, np.diag(np.diag(cell)))


def grid_points(cell, shape):
    """
    The absolute position of every point of a grid of *shape* spanning
    *cell*, ordered with the first index running fastest.
    """
    nx, ny, nz = shape
    kk, jj, ii = np.meshgrid(
        np.arange(nz) / (nz - 1), np.arange(ny) / (ny - 1),
        np.arange(nx) / (nx - 1), indexing='ij')
    fractional = np.stack([ii, jj, kk], axis=-1).reshape(-1, 3)
    return fractional @ np.asarray(cell, dtype=float)


def _write_values(f, values, fmt, vals_per_line):
    col = 0
    for value in values:
        f.write(' ' + fmt.format(value))
        col += 1
        if col == vals_per_line:
            f.write('\n')
            col = 0
    if col:
        f.write('\n')


def write_vtk(cell, data, outfilename, vals_per_line=6, name='density'):
    """
    Write a 3D grid spanning *cell* to a legacy VTK file.

    The first layer of the grid is repeated at the far end of each
    direction, so that a surface drawn through the grid closes across
    the periodic boundary.

    :param cell: The 3x3 cell in angstrom
    :param data: The grid, of shape (nx, ny, nz)
    :param str outfilename: The file to write to
    :param int vals_per_line: Values written per line of the grid
    :param str name: The name the grid is stored under
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 3:
        raise ValueError(
            'data must be a 3D grid, got shape {}'.format(data.shape))
    wrapped = np.pad(data, ((0, 1), (0, 1), (0, 1)), mode='wrap')
    shape = wrapped.shape
    cell = np.asarray(cell, dtype=float)
    with open(outfilename, 'w') as f:
        f.write(_HEADER.format('samos {}'.format(name)))
        if is_orthogonal(cell):
            spacing = np.diag(cell) / data.shape
            f.write('DATASET STRUCTURED_POINTS\n')
            f.write('DIMENSIONS {} {} {}\n'.format(*shape))
            f.write('ORIGIN 0.0 0.0 0.0\n')
            f.write('SPACING {:.9f} {:.9f} {:.9f}\n'.format(*spacing))
        else:
            f.write('DATASET STRUCTURED_GRID\n')
            f.write('DIMENSIONS {} {} {}\n'.format(*shape))
            f.write('POINTS {} float\n'.format(wrapped.size))
            for point in grid_points(cell, shape):
                f.write('{:.6f} {:.6f} {:.6f}\n'.format(*point))
        f.write('POINT_DATA {}\n'.format(wrapped.size))
        f.write('SCALARS {} float 1\nLOOKUP_TABLE default\n'.format(name))
        _write_values(f, wrapped.ravel(order='F'), '{:0.4E}', vals_per_line)


def write_vtk_points(symbols, positions, outfilename):
    """
    Write atoms to a legacy VTK file as points carrying their atomic
    number, which a viewer scales and colours spheres by.

    :param symbols: The chemical symbols, one per position
    :param positions: The absolute positions in angstrom
    :param str outfilename: The file to write to
    """
    symbols = list(symbols)
    positions = np.asarray(positions, dtype=float).reshape(-1, 3)
    if len(symbols) != len(positions):
        raise ValueError(
            'got {} symbols for {} positions'.format(
                len(symbols), len(positions)))
    with open(outfilename, 'w') as f:
        f.write(_HEADER.format('samos atoms'))
        f.write('DATASET POLYDATA\n')
        f.write('POINTS {} float\n'.format(len(symbols)))
        for position in positions:
            f.write('{:.6f} {:.6f} {:.6f}\n'.format(*position))
        f.write('VERTICES {} {}\n'.format(len(symbols), 2 * len(symbols)))
        for i in range(len(symbols)):
            f.write('1 {}\n'.format(i))
        f.write('POINT_DATA {}\n'.format(len(symbols)))
        f.write('SCALARS atomic_number int 1\nLOOKUP_TABLE default\n')
        _write_values(
            f, [atomic_numbers[s] for s in symbols], '{:d}', 10)
