# -*- coding: utf-8 -*-
"""
Gaussian-broadened probability density of a diffusing species.

Each sampled position is smeared into a gaussian and accumulated on a
grid spanning the cell, so the result shows where the species spends
its time: the sites it sits on and the paths between them.  The output
is an xsf file, which VESTA, XCrySDen and OVITO all read.

The same thing from the command line:

    samos-density ../data/Al31-1200K-1ps.lammpstrj --lammps-elements Al31 \
        --grid-spacing 0.2 -o density.xsf
"""

from samos.analysis.get_gaussian_density import get_gaussian_density
from samos.io.lammps import read_lammps_dump


def main():
    filename = '../data/Al31-1200K-1ps.lammpstrj'
    print(f'Set filename to {filename}')
    traj = read_lammps_dump(filename, elements=['Al'] * 31, quiet=True)

    # grid_spacing is the edge of a grid cell in Angstrom, so the grid
    # costs memory as its cube: 0.1 on this 8.1 A cell is 551k points.
    get_gaussian_density(
        traj,
        element='Al',
        outputfile='density.xsf',
        sigma=0.3,
        density=0.2,
        stepsize=1,
    )
    print('Wrote density.xsf')


if __name__ == '__main__':
    main()
