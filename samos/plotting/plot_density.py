# -*- coding: utf-8 -*-
"""
Isosurface of a probability density, drawn with pyvista.  pyvista is an
optional dependency: pip install samos[plot3d].
"""
import numpy as np

from ase.data import atomic_numbers, covalent_radii
from ase.data.colors import jmol_colors

from samos.io.vtk import grid_points, is_orthogonal
from samos.utils.exceptions import InputError


def _pyvista():
    try:
        import pyvista
    except ImportError:
        raise InputError(
            'Drawing a density needs pyvista, which is not installed: '
            'pip install samos[plot3d]')
    return pyvista


def level_enclosing(data, fraction):
    """
    The isovalue that *fraction* of the summed density lies above, so
    that a surface drawn at it encloses that much of the density.

    :param data: The grid
    :param float fraction: The fraction to enclose, between 0 and 1
    """
    if not 0.0 < fraction <= 1.0:
        raise InputError(
            'The fraction of the density to enclose has to lie '
            'between 0 and 1, got {}'.format(fraction))
    ordered = np.sort(np.asarray(data, dtype=float).ravel())[::-1]
    total = ordered.sum()
    if not total > 0.0:
        raise InputError('The density is empty, so it has no surface.')
    index = np.searchsorted(np.cumsum(ordered), fraction * total)
    return float(ordered[min(index, ordered.size - 1)])


def _density_mesh(pyvista, cell, data):
    """The grid as a mesh, closed across the periodic boundary."""
    wrapped = np.pad(data, ((0, 1), (0, 1), (0, 1)), mode='wrap')
    if is_orthogonal(cell):
        mesh = pyvista.ImageData(
            dimensions=wrapped.shape,
            spacing=tuple(np.diag(np.asarray(cell, float)) / data.shape))
    else:
        mesh = pyvista.StructuredGrid()
        mesh.points = grid_points(cell, wrapped.shape)
        mesh.dimensions = wrapped.shape
    mesh.point_data['density'] = wrapped.ravel(order='F')
    return mesh


def _cell_edges(pyvista, cell):
    """The twelve edges of the cell, drawn from the origin."""
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1)
                        for k in (0, 1)], dtype=float) @ np.asarray(
                            cell, dtype=float)
    lines = []
    for first in range(8):
        for second in range(first + 1, 8):
            # Two corners share an edge if one index differs.
            if bin(first ^ second).count('1') == 1:
                lines.extend([2, first, second])
    return pyvista.PolyData(corners, lines=lines)


def _add_atoms(plotter, pyvista, symbols, positions, radius_scale):
    """One glyphed sphere per atom, in its element's colour and size."""
    symbols = np.asarray(list(symbols))
    positions = np.asarray(positions, dtype=float).reshape(-1, 3)
    for symbol in sorted(set(symbols.tolist())):
        number = atomic_numbers[symbol]
        cloud = pyvista.PolyData(positions[symbols == symbol])
        plotter.add_mesh(
            cloud.glyph(
                geom=pyvista.Sphere(
                    radius=radius_scale * covalent_radii[number]),
                scale=False, orient=False),
            color=tuple(jmol_colors[number]), smooth_shading=True)


def plot_density(density, isovalue=None, enclosed_fraction=0.5,
                 color='orange', opacity=0.45, radius_scale=0.5,
                 window_size=(1024, 768), savefig=None):
    """
    Draw an isosurface of a density with the atoms it belongs to.

    :param density:
        The :class:`~samos.analysis.get_gaussian_density.DensityResult`
        that :func:`~samos.analysis.get_gaussian_density
        .get_gaussian_density` returns.
    :param float isovalue:
        The level to draw the surface at.  None takes the level from
        *enclosed_fraction*.
    :param float enclosed_fraction:
        The fraction of the summed density the surface encloses.
    :param color: The colour of the surface
    :param float opacity: The opacity of the surface, 1 being opaque
    :param float radius_scale: Sphere radius per covalent radius
    :param window_size: The (width, height) of the figure in pixels
    :param str savefig:
        A png to write.  None opens an interactive window instead.
    :raises InputError: If pyvista is not installed.
    :returns: The level the surface was drawn at.
    """
    pyvista = _pyvista()
    if isovalue is None:
        isovalue = level_enclosing(density.grid, enclosed_fraction)
    mesh = _density_mesh(pyvista, density.cell, density.grid)
    plotter = pyvista.Plotter(
        off_screen=bool(savefig), window_size=tuple(window_size))
    plotter.add_mesh(
        mesh.contour([isovalue], scalars='density'),
        color=color, opacity=opacity, smooth_shading=True)
    if len(density.symbols):
        _add_atoms(plotter, pyvista, density.symbols, density.positions,
                   radius_scale)
    plotter.add_mesh(_cell_edges(pyvista, density.cell), color='black')
    if savefig:
        plotter.screenshot(savefig)
    else:
        plotter.show()
    return isovalue
