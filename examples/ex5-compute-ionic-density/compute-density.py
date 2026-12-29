# -*- coding: utf-8 -*-
"""
Gaussian-broadened probability density of a diffusing species.

Each sampled position is smeared into a gaussian and accumulated on a
grid spanning the cell, so the result shows where the species spends
its time: the sites it sits on and the paths between them.  The grid
goes to density.vtk, which ParaView and PyVista read, with the atoms
beside it in density-atoms.vtk.  Pass density.xsf to get an xsf file
for VESTA or XCrySDen instead, which carries the atoms itself.

Drawing the isosurface needs pyvista: pip install samos[plot3d].

The same thing from the command line:

    samos-density ../data/Al31-1200K-1ps.lammpstrj --lammps-elements Al31 \
        --grid-spacing 0.2 -o density.vtk --savefig density.png
"""

from samos.analysis.get_gaussian_density import get_gaussian_density
from samos.io.lammps import read_lammps_dump
from samos.plotting.plot_density import plot_density


def main():
    filename = '../data/Al31-1200K-1ps.lammpstrj'
    print(f'Set filename to {filename}')
    traj = read_lammps_dump(filename, elements=['Al'] * 31, quiet=True)

    # grid_spacing is the edge of a grid cell in Angstrom, so the grid
    # costs memory as its cube: 0.1 on this 8.1 A cell is 551k points.
    density = get_gaussian_density(
        traj,
        element='Al',
        outputfile='density.vtk',
        sigma=0.3,
        density=0.2,
        stepsize=1,
    )
    print('Wrote', ' and '.join(density.files))

    try:
        import pyvista  # noqa: F401
    except ImportError:
        print('Install pyvista to draw it: pip install samos[plot3d]')
        return
    # The surface is drawn at the level half the density lies above.
    level = plot_density(density, enclosed_fraction=0.5,
                         savefig='density.png')
    print(f'Wrote density.png, drawn at {level:.4E}')


if __name__ == '__main__':
    main()
