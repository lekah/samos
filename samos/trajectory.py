# -*- coding: utf-8 -*-

import numpy as np
from warnings import warn

from samos.structurelist import StructureList, attach_arrays


class IncompatibleTrajectoriesException(Exception):
    pass


def check_trajectory_compatibility(trajectories):
    """
    Check whether the trajectories passed are compatible.
    They are compatible if they store the same arrays, the same
    chemical symbols in the same order, and the same timestep.
    The cells are not compared.
    """

    assert len(trajectories) >= 1, 'No trajectories passed'
    for t in trajectories:
        if not isinstance(t, Trajectory):
            raise TypeError('{} is not an instance of Trajectory'.format(t))
    array_names_set = set()
    types_set = set()
    timestep_set = set()
    for t in trajectories:
        array_names_set.add(frozenset(t.get_arraynames()))
        types_set.add(tuple(t.types))
        timestep_set.add(t.get_timestep())

    if len(array_names_set) > 1:
        raise IncompatibleTrajectoriesException(
            'Different arrays are set')
    if len(types_set) > 1:
        raise IncompatibleTrajectoriesException(
            'Different chemical symbols in trajectories')
    if len(timestep_set) > 1:
        raise IncompatibleTrajectoriesException(
            'Different timesteps in trajectories')
    return np.array(types_set.pop()), timestep_set.pop()


class Trajectory(StructureList):
    """
    Class defining our trajectories.
    A trajectory is a sequence of time-ordered points in phase space.

    A trajectory is the special case of a
    :class:`~samos.structurelist.StructureList` in which every frame
    holds the same atoms in the same order.  That promise is what makes
    the rectangular ``(nstep, nat, 3)`` storage below possible, and
    what the time-correlated analyses (MSD, VAF, VDOS) rely on: they
    follow atom *i* from frame to frame, so atom *i* has to mean the
    same atom throughout.

    The internal units of a trajectory:
    *   Femtoseconds for times
    *   Angstrom for coordinates
    *   eV for energies
    *   Masses and cells are set via the _atoms member, an ase.Atoms
        instance and units as in ase are used.
    """
    _TIMESTEP_KEY = 'timestep_fs'
    _POSITIONS_KEY = 'positions'
    _VELOCITIES_KEY = 'velocities'
    _STRESS_KEY = 'stress'
    _CELL_KEY = 'cells'
    _FORCES_KEY = 'forces'
    _POT_ENER_KEY = 'potential_energy'
    _ATOMS_FILENAME = 'atoms.traj'
    _TYPES_KEY = 'types'

    def __init__(self, *, atoms=None, types=None, timestep=None,
                 positions=None, velocities=None, forces=None,
                 stress=None, pot_energies=None, cells=None,
                 positions_wrapped=None, **kwargs):
        """
        Instantiate a trajectory.  Every keyword corresponds to the
        set-method of the same name and may be given in any
        combination; all are optional.

        The setters are applied in the fixed order below because two of
        them depend on earlier ones, and the caller should not have to
        know that.  ``positions``, ``velocities`` and ``forces`` are
        checked against the number of atoms, which comes from *atoms*
        or *types*; and a bare 3x3 *cells* entry is broadcast over all
        steps, so it needs a per-step array to have set the step count
        first.  Passing the keywords in the wrong order used to raise
        from deep inside the check that tripped.

        :param ase.Atoms atoms: Reference structure; supplies masses,
            chemical symbols and the fixed cell.
        :param array-like types: Chemical symbols, one per atom,
            overriding those of *atoms*.
        :param float timestep: Timestep in femtoseconds.
        :param array-like positions: Shape (nstep, nat, 3), Angstrom.
        :param array-like velocities: Shape (nstep, nat, 3), Ang/fs.
        :param array-like forces: Shape (nstep, nat, 3), eV/Angstrom.
        :param array-like stress: Shape (nstep, 6), Voigt order,
            eV/Angstrom^3.
        :param array-like pot_energies: Shape (nstep,), eV.
        :param array-like cells: Shape (nstep, 3, 3), or a single
            (3, 3) cell to broadcast over all steps, in Angstrom.
        :param bool positions_wrapped: Whether *positions* are wrapped
            into the cell; see :meth:`set_positions_wrapped`.
        :raises TypeError: On an unrecognised keyword argument.
        """
        self._atoms = None
        # Runs first so that the array store exists and an unknown
        # keyword is reported before any of it is populated.
        super().__init__(**kwargs)
        if atoms is not None:
            self.set_atoms(atoms)
        if types is not None:
            self.set_types(types)
        if timestep is not None:
            self.set_timestep(timestep)
        if positions is not None:
            self.set_positions(positions)
        if velocities is not None:
            self.set_velocities(velocities)
        if forces is not None:
            self.set_forces(forces)
        if stress is not None:
            self.set_stress(stress)
        if pot_energies is not None:
            self.set_pot_energies(pot_energies)
        if cells is not None:
            self.set_cells(cells)
        if positions_wrapped is not None:
            self.set_positions_wrapped(positions_wrapped)

    @classmethod
    def from_atoms(cls, atoms_list, timestep_fs=None, add_arrays=None):
        """
        Instantiate a new class instance given a set of atoms.

        Every frame must list the same atoms in the same order, because
        the time-correlated analyses follow atom *i* from frame to
        frame.  Frames that do not are a
        :class:`~samos.structurelist.StructureList`, not a trajectory.

        This used to try to repair a symbol-list mismatch by sorting
        each frame by atomic number.  That makes the symbol lists
        agree without making atom *i* the same atom: two frames holding
        one motionless structure, listed as ``H O H`` and ``H H O``,
        came out with a displacement of 1 A invented between them, and
        the guard here then passed.  The LAMMPS reader, which is what
        the repair was written for, never comes through here and sorts
        by atom id instead -- see ``read_lammps_dump``, where the id
        carries the identity that atomic number cannot.

        A ``velocities`` array on a frame is taken as Angstrom/fs,
        which is what the writers that emit the column mean by it.
        Momenta are converted from the ASE time unit.
        """
        from ase import Atoms
        from ase.units import fs
        chem_sym_set = set()
        for atoms in atoms_list:
            if not isinstance(atoms, Atoms):
                raise TypeError('I have to receive a list/iterable over '
                                '{}'.format(Atoms))
            chem_sym_set.add(tuple(atoms.get_chemical_symbols()))
        if len(chem_sym_set) < 1:
            raise ValueError('Empty list provided')
        elif len(chem_sym_set) > 1:
            raise ValueError(
                'The chemical symbols of the provided atoms are not the '
                'same for all frames, so this is not a trajectory. Use '
                'StructureList.from_atoms for frames that differ in '
                'their atoms; analyses that are per-frame, such as the '
                'RDF, accept one.')

        positions = np.array([atoms.get_positions() for atoms in atoms_list])
        new = cls(atoms=atoms_list[0])
        new.set_positions(positions)
        if 'velocities' in atoms_list[0].arrays:
            velocities = np.array([atoms.arrays['velocities']
                                   for atoms in atoms_list])
        else:
            # ASE velocities are Angstrom per ASE time unit.
            velocities = fs * np.array([atoms.get_velocities()
                                        for atoms in atoms_list])
        if (velocities**2).sum() > 1e-12:
            new.set_velocities(velocities)

        try:
            forces = np.array([atoms.get_forces() for atoms in atoms_list])
        except Exception:
            forces = None
        if forces is not None and (forces**2).sum() > 1e-12:
            new.set_forces(forces)

        cells = np.array([atoms.cell for atoms in atoms_list])
        if (cells.std(axis=0).sum()) > 1e-12:
            new.set_cells(cells)
        if timestep_fs is not None:
            new.set_timestep(timestep_fs)
        if add_arrays is not None:
            for key in add_arrays:
                array = np.array([atoms.get_array(key) for atoms
                                  in atoms_list])
                new.set_array(key, array,
                              check_existing=False,
                              check_nstep=True)
        return new

    def _save_atoms(self, folder_name):
        from os.path import join
        if self._atoms:
            from ase.io import write
            write(join(folder_name, self._ATOMS_FILENAME), self._atoms)

    def _load_extra(self, folder_name, files_in_tar):
        """Restore the ase.Atoms written by :meth:`_save_atoms`."""
        from os.path import join
        if self._ATOMS_FILENAME in files_in_tar:
            from ase.io import read
            self.set_atoms(read(join(folder_name, self._ATOMS_FILENAME)))
            files_in_tar.remove(self._ATOMS_FILENAME)

    def get_timestep(self):
        """
        Return the time between frames in femtoseconds.

        :raises ValueError: If it is not set and could not be worked
            out when the file was read.
        """
        try:
            return self.get_attr(self._TIMESTEP_KEY)
        except KeyError:
            raise ValueError(
                'The time between frames is not set. The file does not '
                'state it and it could not be worked out from the file '
                'itself. Pass --timestep with the time between frames '
                'in femtoseconds, --lammps-input with the LAMMPS input '
                'script that ran the dump, or --time-file with a file '
                'holding a time column.') from None

    def set_timestep(self, timestep_fs):
        """
        :param timestep: expects value of the timestep in femtoseconds
        """
        self.set_attr(self._TIMESTEP_KEY, float(timestep_fs))

    def get_atoms(self):
        """
        Return a copy of the reference :class:`~ase.Atoms` object, or
        None if atoms have not been set.

        A copy is returned so that modifications by the caller do not
        affect the stored atoms.
        """
        if self._atoms is not None:
            return self._atoms.copy()
        else:
            return None
            # raise ValueError('Atoms have not been set')

    def set_types(self, types):
        """
        Override the chemical-symbol list stored in this trajectory.

        Normally :meth:`get_types` reads symbols from the ASE
        :class:`~ase.Atoms` object set via :meth:`set_atoms`.  Calling
        this method stores a separate override array, which takes
        priority.  Useful when the trajectory has been relabelled (e.g.
        via :meth:`transform_species`) without changing the underlying
        atoms object.

        :param array-like types: 1-D sequence of chemical symbols,
            one per atom.
        """
        types = np.array(types, dtype=str)
        self.set_array(self._TYPES_KEY, types,
                       check_existing=False,
                       check_nat=False, check_nstep=False,)

    def get_types(self):
        """
        Return a 1-D array of chemical symbols, one per atom.

        Priority: the override array set by :meth:`set_types` is
        returned if present; otherwise symbols are taken from the ASE
        atoms object; returns None if neither is available.
        """
        if self._TYPES_KEY in self.get_arraynames():
            return self.get_array(self._TYPES_KEY)
        elif self._atoms is not None:
            return np.array(self._atoms.get_chemical_symbols())
        else:
            return None

    @property
    def types(self):
        return self.get_types()

    @property
    def atoms(self):
        return self.get_atoms()

    def set_atoms(self, atoms):
        from ase import Atoms
        if not isinstance(atoms, Atoms):
            raise ValueError('You have to pass an instance of ase.Atoms')
        self._atoms = atoms

    @property
    def nat(self):
        types = self.get_types()
        if types is None:
            # Reached from set_positions / set_velocities / set_forces,
            # which pass check_nat=self.nat.  Naming the two ways out
            # saves the caller from tracing the failure back here.
            raise ValueError(
                'The number of atoms is not known. Call set_atoms() or '
                'set_types() first, or pass atoms= or types= to the '
                'constructor.')
        else:
            return len(types)

    @property
    def cell(self):
        return self.atoms.cell

    # --- StructureList interface -------------------------------------
    # Everything below re-expresses the flat, per-frame layout of
    # StructureList in terms of the rectangular arrays this class
    # stores.  Nothing above or below this block changes because of it:
    # the storage, the saved file format, slice_steps and
    # get_step_atoms are all untouched.

    # Arrays whose first axis is the step, so that any one of them
    # answers how many steps there are.  types is absent on purpose:
    # it is per-atom.
    _PER_STEP_KEYS = (_POSITIONS_KEY, _VELOCITIES_KEY, _FORCES_KEY,
                      _CELL_KEY, _STRESS_KEY, _POT_ENER_KEY)

    @property
    def nstep(self):
        # StructureList counts frames from its offsets array, which
        # this class does not keep.  The rectangular storage says the
        # same thing in the first axis of every per-step array.
        if self._nstep is not None:
            return self._nstep
        # AttributedArray fills _nstep from the setters, but load_file
        # restores arrays without going through them, so a trajectory
        # read back from a file has the counter unset even though the
        # arrays are all there.  Fall back to the arrays themselves.
        for key in self._PER_STEP_KEYS:
            if key in self._arrays:
                return len(self._arrays[key])
        # Still None rather than 0 when nothing is stored: set_cells
        # tells a bare 3x3 cell apart from a per-step one by exactly
        # this.
        return None

    def _frame_slice(self, frame):
        # Frames are evenly spaced here, so the offsets StructureList
        # looks up are just multiples of the atom count.
        index = self._frame_index(frame)
        nat = self.nat
        return slice(index * nat, (index + 1) * nat)

    def _flat(self, name):
        # Reshaping a contiguous (nstep, nat, ...) array to
        # (nstep * nat, ...) is a view, so a frame taken through
        # _frame_slice costs no copy here either.  This is the whole
        # reason the rectangular layout can share StructureList's
        # per-atom accessors rather than reimplementing them.
        array = self.get_array(name)
        return array.reshape(self.nstep * self.nat, *array.shape[2:])

    def get_frame_types(self, frame):
        # Every frame holds the same atoms, so the symbols are stored
        # once rather than repeated per frame as StructureList does.
        self._frame_index(frame)  # bounds check only
        return self.get_types()

    def get_frame_natoms(self, frame):
        self._frame_index(frame)  # bounds check only
        return self.nat

    def get_frame_cell(self, frame):
        index = self._frame_index(frame)
        cells = self.get_cells()
        if cells is not None:
            return cells[index]
        if self._atoms is None:
            raise ValueError(
                'No cell available: the trajectory stores no per-step '
                'cells and no atoms have been set.')
        # self._atoms rather than self.atoms: the latter copies the
        # whole Atoms object, which an analyzer asking once per frame
        # would pay for on every frame.
        return np.asarray(self._atoms.cell, dtype=float)

    def get_frame_pbc(self, frame):
        self._frame_index(frame)  # bounds check only
        if self._atoms is None:
            raise ValueError(
                'No boundary conditions available: no atoms have been '
                'set.')
        return np.asarray(self._atoms.pbc, dtype=bool)

    def get_species(self):
        return np.unique(self.get_types())

    @property
    def has_uniform_composition(self):
        return True

    # --- end StructureList interface ---------------------------------

    def set_cells(self, array, check_existing=False):
        # make sure a list is converted to an array before
        # calling shape:

        array = np.array(array)
        if array.shape == (3, 3):
            # nstep is fixed by the first per-step array stored, so a
            # cell given on its own has nothing to be broadcast over.
            if self.nstep is None:
                raise ValueError(
                    'A single 3x3 cell is broadcast over all steps, but '
                    'the number of steps is not known yet. Set '
                    'positions (or another per-step array) first, or '
                    'pass a cell array of shape (nstep, 3, 3).')
            array = np.tile(array, (self.nstep, 1, 1))
        self.set_array(self._CELL_KEY, array,
                       check_existing=check_existing,
                       check_nat=False, check_nstep=True,
                       wanted_shape_len=3, wanted_shape_1=3,
                       wanted_shape_2=3)

    def get_cells(self):
        """
        Return the per-step cell array of shape (nstep, 3, 3) in
        Angstrom, or None if no time-varying cell has been stored.

        When the cell is constant throughout the trajectory it is not
        stored here; use :attr:`cell` (from the reference atoms object)
        instead.
        """
        if self._CELL_KEY in self.get_arraynames():
            return self.get_array(self._CELL_KEY)
        return None

    def get_volumes(self):
        """
        Return the cell volume at each step as a 1-D array of length
        nstep, in Angstrom^3.

        If no time-varying cell is stored, the constant volume from the
        reference atoms object is broadcast across all steps.
        """
        cells = self.get_cells()
        if cells is None:
            volume = self.atoms.get_volume()
            return np.array([volume]*self.nstep)
        volumes = [np.linalg.det(cell) for cell in cells]
        return np.array(volumes)

    def get_indices_of_species(self, species, start=0):
        """
        Convenience function to get all indices of a species.
        :param species:
            The identifier of a species. If this is a string,
            I assume the chemical symbol (abbreviation).
            I.e. Li for lithium, H for hydrogen.
            If it's an integer, I that only this integer is wanted.
        :param int start:
            The start of indexing, defaults to 0.
            For fortran indexing, set to 1.
        :return: A numpy array of indices
        """
        assert isinstance(start, int), 'Start is not an integer'
        types = self.get_types()
        if isinstance(species, str):
            msk = types == species
        elif isinstance(species, int):
            msk = np.zeros(len(types), dtype=bool)
            msk[species] = True
        else:
            raise TypeError('species  has  to be an integer or a string, '
                            'I got {}'.format(type(species)))
        return np.where(msk)[0] + start

    def set_positions(self, array, check_existing=False):
        """
        Set the positions of the trajectory.
        :param array:
            A numpy array with the positions in absolute
            values in units of angstrom
        :param bool check_existing:
            Check if the positions have been set, and
            raise in such case. Defaults to False.
        """
        self.set_array(self._POSITIONS_KEY, array,
                       check_existing=check_existing,
                       check_nat=self.nat, check_nstep=True,
                       wanted_shape_len=3, wanted_shape_2=3)

    @property
    def has_timestep(self):
        """
        Whether the time between frames is known.

        :returns: True when a timestep is set.
        """
        return self._TIMESTEP_KEY in self._attrs

    @property
    def has_positions(self):
        """
        Whether positions are stored.  A dump read without them holds
        the velocities, forces and cells alone.

        :returns: True when a positions array is set.
        """
        return self._POSITIONS_KEY in self._arrays

    def get_positions(self):
        """
        :returns: The positions, shape (nstep, nat, 3), in Angstrom.
        :raises ValueError: If no positions are stored.
        """
        if not self.has_positions:
            raise ValueError(
                'This trajectory holds no positions. Reading it '
                'without them leaves the velocities, forces and cells, '
                'and anything that follows an atom through the cell '
                'needs the positions.')
        return self.get_array(self._POSITIONS_KEY)

    def set_velocities(self, array, check_existing=False):
        """
        Set the velocites of the trajectory.
        :param array:
            A numpy array with the velocites in absolute
            values in units of angstrom/femtoseconds
        :param bool check_existing:
            Check if the velocities have been set, and
            raise in such case. Defaults to False.
        """
        self.set_array(self._VELOCITIES_KEY, array,
                       check_existing=check_existing, check_nat=self.nat,
                       check_nstep=True, wanted_shape_len=3, wanted_shape_2=3)

    def calculate_velocities_from_positions(self, overwrite=False):
        """
        Using positions-verlet update formula to infer
        velocities from positions
        """
        if self._VELOCITIES_KEY in self.get_arraynames():
            if not overwrite:
                raise Exception('I am overwriting an existing velocity array'
                                'Pass overwrite=True to allow')
        self.require_unwrapped_positions(
            'Computing velocities from positions')
        pos = self.get_positions()
        timestep_fs = self.get_timestep()
        vel_first = (pos[1] - pos[0]) / timestep_fs
        vel_last = (pos[-1] - pos[-2]) / timestep_fs
        vel_intermediate = (pos[2:] - pos[:-2]) / (2*timestep_fs)
        vel = np.vstack(([vel_first], vel_intermediate, [vel_last]))
        self.set_velocities(vel)
        return vel.copy()

    def _rigid_body_rotation(self, pos, vel, masses):
        """
        The rotation of the system as a whole, about its centre of
        mass.

        :returns: ``(r, angmom, omega)``, *r* the positions referred to
            the centre of mass, *angmom* the angular momentum and
            *omega* the angular velocity, one of each per step.
        """
        com = np.einsum('i,sic->sc', masses, pos) / masses.sum()
        r = pos - com[:, np.newaxis, :]
        r2 = np.einsum('sia,sia->si', r, r)
        inertia = (np.einsum('si,ab->sab', masses * r2, np.eye(3))
                   - np.einsum('i,sia,sib->sab', masses, r, r))
        angmom = np.einsum('i,sia->sa', masses, np.cross(r, vel))
        # The inertia tensor of a linear molecule is singular about
        # its own axis, which carries no angular momentum either.
        omega = np.einsum('sab,sb->sa', np.linalg.pinv(inertia), angmom)
        return r, angmom, omega

    def get_velocities(self, remove_angular_momentum=False):
        """
        Return the velocity array (nstep, nat, 3) in Angstrom/fs.

        :param bool remove_angular_momentum:
            If True, subtract the rigid-body rotational velocity
            ``omega(t) x r_i(t)`` from each atom at each timestep,
            about the centre of mass, without modifying the stored
            array.  Positions and masses are needed for this.

            Only an isolated molecule or cluster rotates as a whole.
            A periodic cell holds its orientation fixed, so there is
            nothing to remove there and the result depends on which
            periodic image each position sits in; a warning says so.

            :meth:`get_rigid_body_motion` reports how much of the
            kinetic energy this takes away.
        """
        vel = self.get_array(self._VELOCITIES_KEY)
        if not remove_angular_momentum:
            return vel
        self.require_unwrapped_positions('Removing the angular momentum')
        if self.get_frame_pbc(0).any():
            warn('The cell is periodic, and a periodic cell holds its '
                 'orientation fixed, so the system as a whole has no '
                 'rotation to remove: what is subtracted depends on '
                 'which periodic image each position sits in. Remove '
                 'the angular momentum of an isolated molecule or '
                 'cluster only.')
        r, _, omega = self._rigid_body_rotation(
            self.get_positions(), vel, self.atoms.get_masses())
        return vel - np.cross(omega[:, np.newaxis, :], r)

    def get_rigid_body_motion(self):
        """
        Report how much of the kinetic energy sits in the motion of
        the system as a whole, summed over the trajectory.

        The translation and the rotation of the whole system are three
        degrees of freedom each out of 3*nat, so a thermal sample
        holds 1/nat of the kinetic energy in each.  Much more than
        that is a drift or a spin left over from how the run was
        started, and it lands at the bottom of a vibrational spectrum
        and on top of an MSD.

        :returns: ``(translation, rotation)``, each a fraction of the
            kinetic energy.  *rotation* is None where it is not
            defined or cannot be had: a periodic cell, no positions,
            or positions wrapped into the cell.
        """
        vel = self.get_array(self._VELOCITIES_KEY)
        masses = self.atoms.get_masses()
        ekin = np.einsum('i,sia,sia->', masses, vel, vel)
        com_vel = np.einsum('i,sia->sa', masses, vel) / masses.sum()
        translation = (masses.sum()
                       * np.einsum('sa,sa->', com_vel, com_vel) / ekin)
        rotation = None
        if (self.has_positions and not self.positions_wrapped
                and not self.get_frame_pbc(0).any()):
            _, angmom, omega = self._rigid_body_rotation(
                self.get_positions(), vel, masses)
            rotation = np.einsum('sa,sa->', angmom, omega) / ekin
        return translation, rotation

    def set_forces(self, array, check_existing=False):
        """
        Set the forces of the trajectory.
        :param array:
            A numpy array with the forces in absolute
            values in units of eV/angstrom
        :param bool check_existing:
            Check if the forces have been set, and raise in
            such case. Defaults to False.
        """
        self.set_array(self._FORCES_KEY, array, check_existing=check_existing,
                       check_nat=self.nat, check_nstep=True,
                       wanted_shape_len=3, wanted_shape_2=3)

    def set_stress(self, array, order='voigt', check_existing=False):
        """
        order voigt expects keys ('xx', 'yy', 'zz', 'yz', 'xz', 'xy')
        """
        if order == 'voigt':
            self.set_array(self._STRESS_KEY, array,
                           check_existing=check_existing, check_nstep=True,
                           wanted_shape_1=6, wanted_shape_len=2)
        else:
            raise ValueError('Not implemented order {}'.format(order))

    def get_stress(self):
        return self.get_array(self._STRESS_KEY)

    def get_forces(self):
        return self.get_array(self._FORCES_KEY)

    def set_pot_energies(self, array, check_existing=False):

        self.set_array(self._POT_ENER_KEY, array,
                       check_existing=check_existing,
                       check_nat=False, check_nstep=True,
                       wanted_shape_len=1)

    def get_step_atoms(self, index, ignore_calculated=False,
                       warnings=True):
        """
        For a set stepindex, returns an atoms instance with all
        the settings from that step.

        The reference structure supplies the masses, the cell it was
        given and anything else set on it; the stored arrays are then
        put on top by
        :func:`~samos.structurelist.attach_arrays`, which a frame of a
        :class:`~samos.structurelist.StructureList` goes through as
        well so that the two reach a writer in the same shape.

        :param int index: The index of the step
        :param bool ignore_calculated:
            ignore the calculated values (forces, energies, stress)
        :returns: an ase.Atoms instance from the trajectory at step
        """
        assert isinstance(index, (int, np.int64)
                          ), 'step index has to be an integer'
        if not self.has_positions:
            raise ValueError(
                'This trajectory holds no positions, so its frames '
                'cannot be handed out as structures.')
        return attach_arrays(
            self.atoms.copy(),
            {name: array[index] for name, array in self._arrays.items()},
            ignore_calculated=ignore_calculated)

    def slice_steps(self, index):
        """
        Return a new trajectory holding only the steps selected by
        *index*.  The instance this is called on is left unchanged.

        Every per-step array is sliced.  The ``types`` override is
        per-atom rather than per-step and is carried over untouched, as
        is the reference atoms object.

        A stride of n multiplies the timestep by n.  The analyzers build
        their time axis from ``timestep_fs`` alone (see the
        ``timestep_fs * stepsize_t`` factor in
        :meth:`~samos.analysis.dynamics.DynamicsAnalyzer.get_msd`), so
        without that factor every time axis derived from a strided
        trajectory would come out short by exactly the stride.

        :param slice index: The steps to keep, e.g. ``slice(0, 500, 2)``.
        :returns: A new :class:`Trajectory`.
        :raises TypeError: If *index* is not a slice.
        :raises ValueError: If the slice selects no steps.
        """
        if not isinstance(index, slice):
            raise TypeError(
                'index has to be a slice, got {}'.format(type(index)))
        new = self.__class__()
        if self._atoms is not None:
            new.set_atoms(self._atoms.copy())
        for name, array in self._arrays.items():
            if name == self._TYPES_KEY:
                new.set_array(name, array)
                continue
            sliced = array[index]
            if not len(sliced):
                raise ValueError(
                    'Slicing {} steps with {} leaves nothing to '
                    'analyse'.format(len(array), index))
            new.set_array(name, sliced, check_nstep=True)
        for key, value in self._attrs.items():
            new.set_attr(key, value)
        if (index.step is not None and abs(index.step) != 1
                and self._TIMESTEP_KEY in self._attrs):
            # A trajectory with no timestep has no time axis to get
            # wrong, so there is nothing to rescale in that case.
            new.set_timestep(self.get_timestep() * abs(index.step))
        return new

    def get_ase_trajectory(self, start=0, end=None, stepsize=1):
        """
        :param int stepsize: A step size, defaults to 1
        :param int start: The start step, defaults to 0
        :param int end: The last step defaults to length of trajectory

        :returns: a list of atoms instances of this trajectory
        """
        if end is None:
            end = self.nstep
        assert isinstance(
            start, int) and start >= 0, 'start has to be a positive integer'
        assert isinstance(
            end, int) and end >= 0, 'end has to be a positive integer'
        assert isinstance(
            stepsize, int
        ) and stepsize >= 0, 'stepsize has to be a positive integer'
        if end > self.nstep:
            raise ValueError(
                'End > nsteps, leave None and it will be set to nstep')
        indices = np.arange(start, end, stepsize)

        if len(indices) < 1:
            raise ValueError('No indices for trajectory')
        assert isinstance(
            start, int) and start >= 0, 'start has to be a positive integer'
        atomslist = [self.get_step_atoms(idx) for idx in indices]

        return atomslist

    def recenter(self, sublattice=None, mode=None):
        """
        Recenter positions and velocities in-place
        :param tuple sublattice:
            A tuple or list of element names or indices that
            define a sublattice of the structure.
            If given, the trajectory will be centered on the
            center of mass of that sublattice.
        """
        self.require_unwrapped_positions('Recentering')
        # masses are either set to 1.0 (all) or to the actual masses
        # of the atoms
        # Setting to 1 means that the mass is not accounted for and the
        # the center is purely geometric.
        if mode == 'geometric':
            masses = [1.0] * len(self.atoms)
        else:
            masses = self.atoms.get_masses()

        if sublattice is not None:
            if not isinstance(sublattice, (tuple, list, set)):
                raise TypeError(
                    'You have to pass a tuple/list/set as sublattice')
            factors = [0]*len(masses)
            for item in sublattice:
                if isinstance(item, int):
                    try:
                        factors[item] = 1
                    except IndexError:
                        raise IndexError(
                            'You passed an integer for the sublattice, '
                            'but it is out of range')
                elif isinstance(item, str):
                    for index in self.get_indices_of_species(item):
                        factors[index] = 1
                else:
                    raise TypeError(
                        'You passed {} {} as a sublattice specifier, '
                        'this is not recognized'.format(type(item), item))
        else:
            factors = [1] * len(self.atoms)

        rel_masses = np.array(factors, dtype=float
                              ) * np.array(masses, dtype=float)
        rel_masses /= rel_masses.sum()
        # com shape: (nstep, 3)
        com = np.einsum('a,sac->sc', rel_masses, self.get_positions())
        self.set_positions(self.get_positions() - com[:, np.newaxis, :])
        if 'velocities' in self.get_arraynames():
            com_vel = np.einsum('a,sac->sc', rel_masses, self.get_velocities())
            self.set_velocities(
                self.get_velocities() - com_vel[:, np.newaxis, :])

    def transform_species(self, target):
        """
        Relabel every atom in the trajectory as *target* in-place.

        This is useful when the analysis should treat a multi-species
        trajectory as a single-component system - for example, computing
        a collective MSD for a sublattice without filtering by element.

        Two storage locations must be kept in sync:

        * ``self._atoms`` the ASE :class:`~ase.Atoms` object that
          holds chemical symbols and masses.  Setting new symbols here
          also updates per-atom masses via ASE's internal table, which
          matters for mass-weighted operations such as :meth:`recenter`.
        * The ``_TYPES_KEY`` array, an optional override stored in the
          :class:`~samos.utils.attributed_array.AttributedArray` that
          :meth:`get_types` checks before falling back to ``_atoms``.
          If present it must be overwritten; otherwise callers going
          through :meth:`get_types` would still see the old labels.

        :param str target:
            Chemical symbol of the target species (e.g. ``'H'``).
        """
        nat = len(self._atoms)
        self._atoms.set_chemical_symbols([target] * nat)
        if self._TYPES_KEY in self.get_arraynames():
            self.set_types([target] * nat)
