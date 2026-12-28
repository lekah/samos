# -*- coding: utf-8 -*-

import numpy as np
from ase.geometry import minkowski_reduce
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from samos.structurelist import StructureList
from samos.utils.attributed_array import AttributedArray

import itertools
from abc import ABCMeta, abstractmethod
from collections import defaultdict
from warnings import warn


class MinimumImage:
    """
    Shortest periodic distances and displacement vectors for one cell.

    The cell is Minkowski-reduced at construction, which puts the
    nearest image among the 27 immediate neighbours, and every call
    tests those.  The reduction is the expensive part, so it happens
    once here; ase.geometry.find_mic is exact in the same way and
    redoes it on every call.

    Distances hold up to :attr:`max_radius`.  An isolated system, which
    is what an absent *cell* and a False *pbc* each mean, has no images
    to look for, and every method then reports the displacement it was
    handed.
    """

    # Offsets of the 27 immediate neighbour cells, origin included.
    _OFFSETS = np.array(list(itertools.product((-1, 0, 1), repeat=3)))

    def __init__(self, cell=None, pbc=None):
        """
        :param cell:
            The 3x3 cell, rows being the lattice vectors.  None for an
            isolated system.
        :param pbc:
            The boundary conditions, as one flag or three.  None, the
            default, reads them off *cell*: a cell that spans a volume
            is taken to be periodic and anything else isolated.
        :raises ValueError:
            If *pbc* is periodic in some directions but not all, or if
            it says the system is periodic and *cell* does not span a
            volume.
        """
        cell = None if cell is None else np.asarray(cell, dtype=float)
        # The volume against the cube of the longest lattice vector,
        # which is the largest volume those lengths could enclose.
        # A ratio, so the test is independent of the scale of the cell.
        has_valid_cell = cell is not None and abs(np.linalg.det(cell)) > (
            1e-10 * np.linalg.norm(cell, axis=1).max() ** 3)

        if pbc is not None:
            pbc = np.broadcast_to(np.asarray(pbc, dtype=bool), (3,))
            if pbc.any() and not pbc.all():
                raise ValueError(
                    'pbc is periodic in {} of the three directions. '
                    'Only a fully periodic or a fully isolated system '
                    'is supported.'.format(int(pbc.sum())))

        self._periodic = bool(pbc.all() if pbc is not None
                              else has_valid_cell)
        if self._periodic and not has_valid_cell:
            raise ValueError(
                'pbc says the system is periodic and the cell given '
                'does not span a volume. A periodic system needs three '
                'lattice vectors that do.')
        if not self._periodic:
            return

        reduced, _ = minkowski_reduce(cell)
        self._cell = reduced
        self._cellI = np.linalg.inv(reduced)
        self._images = self._OFFSETS @ reduced
        lengths = np.linalg.norm(self._images, axis=1)
        self._shortest_lattice_vector = lengths[lengths > 0.0].min()

    @property
    def max_radius(self):
        """
        Largest distance at which minimum-image counting is unbiased:
        half the shortest lattice vector of the reduced basis, so a
        property of the lattice rather than of the cell as supplied.

        Two copies of one atom are a lattice vector t apart, so both
        are within r of another atom once |t| <= 2r, and counting the
        nearest alone then loses pairs.

        Infinite for an isolated system.
        """
        if not self._periodic:
            return np.inf
        return 0.5 * self._shortest_lattice_vector

    def _wrapped(self, diff):
        return ((np.asarray(diff) @ self._cellI) % 1.0) @ self._cell

    def distances(self, diff):
        """Shortest periodic distance for each row of *diff*."""
        if not self._periodic:
            return np.linalg.norm(np.asarray(diff, dtype=float), axis=1)
        return cdist(self._wrapped(diff), self._images).min(axis=1)

    def vectors(self, diff):
        """
        Shortest periodic displacement vector for each row of *diff*.

        Ties -- a displacement of exactly half a cell vector -- resolve
        to the first of the equidistant images, which is the one with
        the most negative offset.
        """
        if not self._periodic:
            return np.asarray(diff, dtype=float)
        wrapped = self._wrapped(diff)
        closest = cdist(wrapped, self._images).argmin(axis=1)
        return wrapped - self._images[closest]


def frames_are_periodic(structures, frames):
    """
    Whether the sampled frames are periodic, as one flag for the run.

    :param structures: The :class:`~samos.structurelist.StructureList`.
    :param frames: Indices of the frames that will be sampled.
    :raises ValueError:
        If the frames do not agree, or if a frame is periodic in some
        directions but not all.
    """
    pbc = np.array([structures.get_frame_pbc(frame) for frame in frames])
    periodic = pbc.all(axis=1)
    if not (periodic | ~pbc.any(axis=1)).all():
        raise ValueError(
            'A frame is periodic in some directions but not all. Only '
            'a fully periodic or a fully isolated system is '
            'supported.')
    if periodic.any() and not periodic.all():
        raise ValueError(
            'The sampled frames do not agree on their boundary '
            'conditions: {} of {} are periodic. Analyse them '
            'separately.'.format(int(periodic.sum()), len(frames)))
    return bool(periodic.all())


def is_orthorhombic(cell, rtol=1e-10):
    """
    Whether *cell* is diagonal with positive edge lengths.

    A cell that came out of a relaxation carries rounding junk off the
    diagonal, so an exact test would send almost every "cubic" cell
    down the slow path.  *rtol* is relative to the largest entry of the
    cell: treating an off-diagonal of that size as zero displaces a
    position by at most ``rtol`` times the cell size, which is 5e-9 A
    for the default on a 50 A cell.
    """
    cell = np.asarray(cell, dtype=float)
    off_diagonal = cell - np.diag(np.diag(cell))
    scale = np.abs(cell).max()
    return bool(np.all(np.abs(off_diagonal) <= rtol * scale)
                and np.all(np.diag(cell) > 0.0))


def _wrap_into_box(positions, edges):
    """
    Fold *positions* into ``[0, edge)`` along each axis.

    ``positions % edges`` is not enough on its own: for a coordinate a
    hair below zero the remainder rounds up to exactly the edge, and
    :class:`scipy.spatial.cKDTree` then rejects the whole array with
    "some input data are greater than the size of the periodic box".
    Unwrapped MD coordinates hit this routinely.
    """
    wrapped = np.asarray(positions, dtype=float) % edges
    wrapped[wrapped >= edges] = 0.0
    return wrapped


def _wrap_into_cell(positions, cell):
    """
    Fold *positions* into the cell, whatever its shape.

    :func:`_wrap_into_box` is the orthorhombic special case and is
    kept because it is the cheaper of the two: no inverse and no two
    matrix products per call.  The guard against a coordinate landing
    exactly on the far edge is there for the same reason as in that
    function.
    """
    cell = np.asarray(cell, dtype=float)
    frac = np.asarray(positions, dtype=float) @ np.linalg.inv(cell)
    frac -= np.floor(frac)
    frac[frac >= 1.0] = 0.0
    return frac @ cell


def _image_offsets(cell, radius):
    """
    Lattice translations of every cell that can hold a neighbour
    within *radius* of the home cell, the home cell included.

    How many repeats a direction needs is set by the cell's
    perpendicular width there -- the volume over the area of the
    opposite face -- which is the spacing of the lattice planes that
    direction stacks.
    """
    cell = np.asarray(cell, dtype=float)
    volume = abs(np.linalg.det(cell))
    widths = np.array([
        volume / np.linalg.norm(np.cross(cell[(axis + 1) % 3],
                                         cell[(axis + 2) % 3]))
        for axis in range(3)])
    repeats = np.ceil(radius / widths).astype(int)
    grid = itertools.product(*[range(-n, n + 1) for n in repeats])
    return np.array(list(grid), dtype=float) @ cell


def pairs_within(positions_1, positions_2, radius, algorithm,
                 cell=None, mic=None, wrapped=False):
    """
    Every periodic pair closer than *radius*, and how far apart it is.

    Four algorithms:

    ``'free'``
        A pair of k-d trees in open space, for an isolated system.  No
        cell is read and no *radius* is too large.
    ``'ortho'``
        A pair of k-d trees over the periodic box, O(N) in time and
        memory, for an orthorhombic *cell*.
    ``'skew'``
        Every pair against all 27 neighbour images via *mic*, exact for
        any cell shape and O(N^2) in time and memory.
    ``'images'``
        Species 2 tiled over every periodic image that reaches within
        *radius*, then one k-d tree query against the untiled species
        1.  Exact for any cell shape and at any radius, at one copy of
        species 2 per image: a radius of twice the cell width is 125
        copies.

    ``'ortho'`` and ``'skew'`` report the distance to the nearest image
    alone, so they agree with each other and are biased low beyond
    ``MinimumImage.max_radius`` -- see
    :meth:`BaseAnalyzer._check_radius`.  ``'images'`` counts every
    image in range and holds at any radius.

    :param bool wrapped:
        For ``'ortho'`` and ``'images'``: *positions_1* and
        *positions_2* are already folded into the cell.  A caller that
        queries one frame for several species pairs folds every atom
        once and passes the same arrays in for each.  Ignored for
        ``'skew'``, which reads unwrapped positions.

    :returns:
        ``(i, j, d)``.  *i* indexes *positions_1* and *j* indexes
        *positions_2*, both locally; *d* holds the distances.  Under
        ``'images'`` a row of *positions_2* appears once per image of
        it in range, so a *j* can repeat with several different *d*.
        Pairs of an atom with itself are left in, since whether two
        rows are the same atom is the caller's bookkeeping.
    """
    if algorithm == 'free':
        found = cKDTree(np.asarray(positions_1, dtype=float)
                        ).sparse_distance_matrix(
            cKDTree(np.asarray(positions_2, dtype=float)), radius,
            output_type='ndarray')
        return found['i'], found['j'], found['v']

    if algorithm == 'images':
        cell = np.asarray(cell, dtype=float)
        p1 = positions_1 if wrapped else _wrap_into_cell(positions_1, cell)
        p2 = positions_2 if wrapped else _wrap_into_cell(positions_2, cell)
        p2 = np.asarray(p2, dtype=float)
        tiled = (p2[None, :, :]
                 + _image_offsets(cell, radius)[:, None, :]).reshape(-1, 3)
        found = cKDTree(np.asarray(p1, dtype=float)).sparse_distance_matrix(
            cKDTree(tiled), radius, output_type='ndarray')
        # j runs over the tiled copies.  Taking it back to the row of
        # positions_2 that the copy is an image of lets the caller
        # index its own arrays with it exactly as for the other two
        # algorithms, at the price of no longer being able to tell
        # which image a pair came from -- which no caller asks.
        return found['i'], found['j'] % len(p2), found['v']

    if algorithm == 'ortho':
        edges = np.diag(np.asarray(cell, dtype=float))
        p1 = positions_1 if wrapped else _wrap_into_box(positions_1, edges)
        p2 = positions_2 if wrapped else _wrap_into_box(positions_2, edges)
        tree_1 = cKDTree(p1, boxsize=edges)
        tree_2 = cKDTree(p2, boxsize=edges)
        found = tree_1.sparse_distance_matrix(
            tree_2, radius, output_type='ndarray')
        return found['i'], found['j'], found['v']

    if algorithm != 'skew':
        raise ValueError(
            "algorithm must be 'free', 'ortho', 'skew' or 'images', "
            'got {!r}'.format(algorithm))

    n_1, n_2 = len(positions_1), len(positions_2)
    i, j = np.divmod(np.arange(n_1 * n_2), n_2)
    d = mic.distances(np.asarray(positions_2)[j] - np.asarray(positions_1)[i])
    close = d <= radius
    return i[close], j[close], d[close]


class BaseAnalyzer(metaclass=ABCMeta):
    def __init__(self, *, structures=None, verbosity=None, **kwargs):
        """
        :param StructureList structures:
            The frames to analyse.  A
            :class:`~samos.trajectory.Trajectory` is one, so either
            works wherever the analysis is per-frame.
        :param int verbosity: 0 silences the progress printing.
        :raises TypeError: On an unrecognised keyword argument.
        """
        self._structures = None
        self._verbosity = 1
        self._radius_warned = False
        if kwargs:
            raise TypeError(
                '{} got unexpected keyword argument(s): {}'.format(
                    type(self).__name__, ', '.join(sorted(kwargs))))
        if structures is not None:
            self.set_structures(structures)
        if verbosity is not None:
            self.set_verbosity(verbosity)

    def set_verbosity(self, verbosity):
        if not isinstance(verbosity, int):
            raise TypeError('Verbosity is an integer')
        self._verbosity = verbosity

    def set_structures(self, structures):
        if not isinstance(structures, StructureList):
            raise TypeError(
                'You need to pass a {} as structures'.format(StructureList))
        self._structures = structures

    @property
    def structures(self):
        """
        The frames set with :meth:`set_structures`.

        :raises ValueError: If none were set.
        """
        if self._structures is None:
            raise ValueError(
                'No structures have been set. Use the set_structures '
                'method, or pass structures=... to the constructor.')
        return self._structures

    def _select_frames(self, istart, istop, stepsize):
        """
        The frame indices a run samples, and the start of that run:
        the radius warning is armed again here, so each run warns at
        most once.

        :param int istart: The first frame, inclusive.
        :param int istop: The last frame, exclusive, or None for the
            end of the trajectory.
        :param int stepsize: The stride over frames.
        :returns: The indices, as an integer array.
        :raises ValueError:
            If *istop* is past the last frame, or the range holds no
            frame at all.
        """
        self._radius_warned = False
        nstep = self.structures.nstep
        if istop is None:
            istop = nstep
        elif istop > nstep:
            raise ValueError('Istop ({}) is higher than the number of '
                             'frames ({})'.format(istop, nstep))
        frames = np.arange(istart, istop, stepsize)
        if not len(frames):
            raise ValueError(
                'No frames selected: istart={}, istop={}, stepsize={} '
                'over {} frame(s).'.format(
                    istart, istop, stepsize, nstep))
        return frames

    def _periodicity(self, frames):
        """
        Whether the sampled frames are periodic, saying so when they
        are not.

        :param frames: The indices to read, as :meth:`_select_frames`
            returns them.
        :returns: One flag for the run.
        :raises ValueError: As :func:`frames_are_periodic`.
        """
        periodic = frames_are_periodic(self.structures, frames)
        if not periodic and self._verbosity > 0:
            print('{}: measuring in open space, because the system is '
                  'isolated.'.format(type(self).__name__))
        return periodic

    def _check_radius(self, max_radius, radius, what='radius'):
        """
        Warn, at most once per run, if *radius* exceeds *max_radius*.

        Takes *max_radius* as a number rather than a
        :class:`MinimumImage`, because the orthorhombic path knows it
        is half the shortest cell edge and so never builds one.
        """
        if radius <= max_radius:
            return
        if self._radius_warned:
            return
        self._radius_warned = True
        warn('{} of {:.3f} A exceeds half the shortest lattice vector '
             '({:.3f} A). Beyond that, an atom has more than one '
             'periodic image in range and only the nearest is counted, '
             'so the result is biased low. Use a larger cell or a '
             'smaller radius.'.format(what, radius, max_radius),
             stacklevel=3)

    @staticmethod
    def _choose_algorithm(structures, frames, method, periodic=True):
        """
        Pick the pair-finding algorithm for each sampled frame.

        The choice is made from the cells alone, before any distance is
        computed, so ``method='ortho'`` on a skewed cell fails at once
        rather than partway through a long trajectory.

        :param structures:
            The :class:`~samos.structurelist.StructureList` to read the
            per-frame cells from.
        :param frames: Indices of the frames that will be sampled.
        :param str method:
            ``'auto'``, ``'ortho'``, ``'skew'`` or ``'images'``.
            ``'auto'`` picks between the first two; ``'images'``
            changes what is counted, so it is used only when named.
        :param bool periodic:
            Whether the frames have a lattice to find images in.  False
            leaves ``'free'`` as the only algorithm there is.
        :returns:
            ``(algorithms, message)`` -- one algorithm name per entry
            of *frames*, and the line to print saying what was chosen.
            The message is None for an isolated system, which
            :meth:`_periodicity` has already reported.
        """
        if method not in ('auto', 'ortho', 'skew', 'images'):
            raise ValueError(
                "method must be 'auto', 'ortho', 'skew' or 'images', "
                'got {!r}'.format(method))

        if not periodic:
            if method != 'auto':
                raise ValueError(
                    "method={!r} counts periodic images, and this "
                    'system is isolated. Use the default '
                    "method='auto'.".format(method))
            return np.full(len(frames), 'free'), None

        if method == 'skew':
            # No need to look at the cells at all.
            return (np.full(len(frames), 'skew'),
                    'using the slower skew algorithm, because it was '
                    'requested.')

        if method == 'images':
            # Tiling works for any cell shape, so the cells say
            # nothing about this choice either.
            return (np.full(len(frames), 'images'),
                    'counting every periodic image within the radius, '
                    'because it was requested.')

        if structures.has_fixed_cell:
            # One cell for every frame, so one test for it.
            ortho = np.full(len(frames), is_orthorhombic(
                structures.get_frame_cell(frames[0])))
        else:
            ortho = np.array([is_orthorhombic(
                structures.get_frame_cell(frame)) for frame in frames])
        if method == 'ortho':
            if not ortho.all():
                raise ValueError(
                    "method='ortho' needs a cell that is diagonal with "
                    'positive edges, but {} of the {} sampled frames do '
                    'not have one. Use method=\'auto\' or '
                    "method='skew'.".format(
                        int((~ortho).sum()), len(frames)))
            return (np.full(len(frames), 'ortho'),
                    'using the faster ortho algorithm, because it was '
                    'requested.')

        algorithms = np.where(ortho, 'ortho', 'skew')
        if ortho.all():
            message = ('using the faster ortho algorithm, because the '
                       'cell was detected as orthorhombic.')
        elif not ortho.any():
            message = ('using the slower skew algorithm, because the '
                       'cell is not orthorhombic.')
        else:
            message = ('using the faster ortho algorithm for {} of {} '
                       'frames and the slower skew algorithm for the '
                       'rest, because the cell shape changes.'.format(
                           int(ortho.sum()), len(frames)))
        return algorithms, message

    @abstractmethod
    def run(self, *args, **kwargs):
        pass


class RDF(BaseAnalyzer):
    def run(self, radius, species_pairs=None,
            istart=0, istop=None, stepsize=1, nbins=100, method='auto'):
        """
        Calculate a RDF, also searching periodic images.

        Each sampled frame is normalised by its own number density and
        the results are averaged, so g(r) is the mean of the per-frame
        g(r).  The ideal-gas reference an atom is compared against
        excludes the atom itself, so a species paired with itself is
        normalised by N-1.

        Frames need not hold the same atoms: the species indices and
        the normalisation are worked out per frame.  A frame that holds
        none of a pair's species contributes nothing to that pair and
        still counts in the average, so over frames of mixed
        composition g(r) is scaled by the fraction of frames holding
        both species.

        Four arrays come out per pair: ``radii_*``, the bin centres;
        ``pairdens_*``, the number density of species 2 at a distance r
        from an atom of species 1, in A^-3; ``int_*``, the running
        neighbour count inside the outer edge of each bin, half a
        binsize beyond the matching ``radii_*``; and ``rdf_*``, the
        pair density over the mean density of species 2.  An isolated
        system has no mean density, so it reports the first three and
        sets the ``periodic`` attribute of the result to False.

        Distances come from :func:`pairs_within`, which under the
        default methods reports the distance to the nearest periodic
        image.  A *radius* beyond ``MinimumImage.max_radius`` then
        biases g(r) low and warns.

        ``method='images'`` lifts that limit by tiling the cell out to
        *radius*, which changes three things: an atom's own images are
        neighbours, all but the copy at zero separation in the home
        cell; the ideal-gas reference is the full count of species 2
        rather than N-1, lowering a like pair's g(r) by N/(N-1); and a
        single atom of a species has a g(r) with itself, the lattice it
        generates.  The tiling costs one copy of species 2 per image,
        and the number of images grows as the cube of the radius over
        the cell width.

        :param float radius:
            The radius for the calculation of the RDF
        :param int istart: where to start sampling
        :param int istop: where to stop sampling (trajectory index)
        :param int stepsize:
            Sampling steps to take, defaults to 1.
            A stepsize=10 takes every 10th step for trajectory calculation.
        :param in binsize:
            Number of bins to use in histogram, defaults to 100.
            Increasing this means finer resolution but also more noise.
        :param str method:
            Which pair-finding algorithm to use: ``'auto'`` (default)
            takes ``'ortho'`` wherever the cell allows it, ``'ortho'``
            demands it and raises if the cell is skewed, and ``'skew'``
            forces the exact-for-any-cell path even when the cell is
            orthorhombic.  The two agree to rounding, so ``'skew'`` is
            useful as a check on ``'ortho'``.  ``'images'`` counts
            every periodic image within *radius*; see above.  All three
            count periodic images, so an isolated system takes
            ``'auto'`` alone, which measures in open space.  See
            :func:`pairs_within`.
        :raises ValueError:
            On an unknown *method*, on ``method='ortho'`` with a cell
            that is not diagonal with positive edges, on any *method*
            but ``'auto'`` for an isolated system, and on frames that
            do not agree on their boundary conditions.
        """
        def get_indices(spec, chem_sym):
            """
            get the indices for specification spec
            """
            if isinstance(spec, str):
                return np.where(chem_sym == spec)[0].tolist()
            elif isinstance(spec, int):
                return [spec]
            elif isinstance(spec, (tuple, list)):
                list_ = []
                for item in spec:
                    list_ += get_indices(item, chem_sym)
                return list_
            else:
                raise TypeError(
                    '{} can not be transformed to index'.format(spec))

        def get_label(spec, ispec):
            """
            Get a good label for specification spec. If none can be found
            give one based on iteration counter ispec
            """
            if isinstance(spec, str):
                return spec
            elif isinstance(spec, (tuple, list)):
                return 'spec_{}'.format(ispec)
            elif isinstance(spec, int):
                # Used to fall through to the else below, which printed
                # the type and returned None, so a single-atom spec
                # labelled its output arrays 'None_O'.
                return 'atom{}'.format(spec)
            else:
                raise TypeError(
                    '{} can not be turned into a label'.format(spec))

        structures = self.structures
        fixed_cell = structures.has_fixed_cell
        frames = self._select_frames(istart, istop, stepsize)
        periodic = self._periodicity(frames)
        algorithms, message = self._choose_algorithm(
            structures, frames, method, periodic)
        if message and self._verbosity > 0:
            print('RDF: ' + message)

        if species_pairs is None:
            species_pairs = sorted(list(
                itertools.combinations_with_replacement(
                    sorted(structures.get_species()), 2)))
        if not structures.has_uniform_composition:
            # An atom index picks a different atom in each frame once
            # the frames stop agreeing on their atoms, so there is no
            # sensible answer to give.  Chemical symbols still are.
            for spec in itertools.chain.from_iterable(species_pairs):
                if isinstance(spec, int) or (
                        isinstance(spec, (tuple, list))
                        and any(isinstance(s, int) for s in spec)):
                    raise ValueError(
                        'Species given as an atom index ({}) needs every '
                        'frame to hold the same atoms; this structure '
                        'list does not. Use chemical symbols '
                        'instead.'.format(spec))

        labels = [
            '{}_{}'.format(get_label(spec1, ispec), get_label(spec2, ispec))
            for ispec, (spec1, spec2) in enumerate(species_pairs)]
        binsize = float(radius)/nbins
        bin_edges = np.histogram([], bins=nbins, range=(0, radius))[1]

        # One accumulator set per requested pair, allocated once and
        # summed over frames.  The indices and the normalisation that
        # used to be worked out here now live in the frame loop, since
        # both depend on which atoms a frame actually holds.  n_pairs
        # is counted rather than enumerated: listing every index pair
        # is what used to make this function quadratic in memory even
        # before any distance was computed.
        plan = [dict(label=label, spec1=spec1, spec2=spec2,
                     n_pairs=0,
                     hist=np.zeros(nbins, dtype=float),
                     # Second accumulator, weighted by each frame's
                     # volume and divided by that frame's ideal-gas
                     # reference, so the g(r) below is the mean of the
                     # per-frame g(r).  hist itself stays a plain
                     # neighbour count, which the running integral
                     # reports.
                     hist_by_density=np.zeros(nbins, dtype=float),
                     shortest=np.inf)
                for label, (spec1, spec2) in zip(labels, species_pairs)]

        # Frames outermost so that the cell work -- the Minkowski
        # reduction above all, which the MinimumImage docstring calls
        # the expensive part -- happens once per frame instead of once
        # per frame per species pair.
        def prepare_cell(cell, algorithm):
            """Cell-dependent work: the reduction, and the radius check.

            Only the skew path needs a MinimumImage; for an
            orthorhombic cell the shortest lattice vector is the
            shortest edge, so the ortho path gets its radius limit
            without reducing anything.
            """
            if algorithm == 'images':
                # Tiling reaches every image in range, so the limit
                # the guard warns about is not one this path has.
                return None
            mic = (None if algorithm == 'ortho'
                   else MinimumImage(cell, pbc=periodic))
            max_radius = (0.5 * np.diag(cell).min() if algorithm == 'ortho'
                          else mic.max_radius)
            self._check_radius(max_radius, radius, 'RDF radius')
            return mic

        def frame_volume(cell):
            """The volume g(r) of that frame is normalised by, or None
            for an isolated system, which has no density to compare
            against."""
            if not periodic:
                return None
            return abs(np.dot(cell[0], np.cross(cell[1], cell[2])))

        if fixed_cell:
            cell = structures.get_frame_cell(frames[0])
            volume = frame_volume(cell)
            mic = prepare_cell(cell, algorithms[0])

        # Kept inside the per-frame weight rather than applied at the
        # end, so that a fixed-composition run sums in exactly the
        # order it always did.
        frame_factor = 1.0 / float(len(frames))

        for iframe, index in enumerate(frames):
            algorithm = algorithms[iframe]
            if not fixed_cell:
                cell = structures.get_frame_cell(index)
                volume = frame_volume(cell)
                mic = prepare_cell(cell, algorithm)
            types = structures.get_frame_types(index)
            positions = structures.get_frame_positions(index)

            # Every species pair that shares a species would otherwise
            # fold that species' atoms into the box again for each
            # pair it appears in.  Folding the whole frame once here
            # instead means every atom is wrapped exactly once per
            # frame, however many pairs it takes part in.
            if algorithm == 'ortho':
                wrapped_positions = _wrap_into_box(
                    positions, np.diag(cell))
            elif algorithm == 'images':
                wrapped_positions = _wrap_into_cell(positions, cell)

            for entry in plan:
                ind1 = np.asarray(get_indices(entry['spec1'], types),
                                  dtype=int)
                ind2 = np.asarray(get_indices(entry['spec2'], types),
                                  dtype=int)
                if not len(ind1) or not len(ind2):
                    # A species this frame does not contain.  It
                    # contributes nothing and still counts in the
                    # average over frames.
                    continue
                same_list = np.array_equal(ind1, ind2)
                n_shared = len(np.intersect1d(ind1, ind2))
                if algorithm == 'images':
                    # Every image of species 2 is counted outwards
                    # from each home atom of species 1, so the sum
                    # already runs over both ends of every pair and
                    # there is no factor of two to put back.
                    #
                    # The ideal-gas reference is the whole of species
                    # 2, with no N-1.  Tiling makes the system
                    # infinite, and leaving one atom out of an
                    # infinite system changes nothing; an atom's own
                    # images are part of the density it sits in, and
                    # in a crystal they are what the Bragg peaks are
                    # made of.  Against 'ortho' and 'skew' this makes
                    # a like pair's g(r) lower by N/(N-1).
                    n_pairs = len(ind1) * len(ind2)
                    pair_factor = 1.0
                    n_neighbours_ideal = float(len(ind2))
                else:
                    if same_list:
                        # Each unordered pair once, then counted from
                        # both ends by the factor of two.
                        n_pairs = len(ind1) * (len(ind1) - 1) // 2
                        pair_factor = 2.0
                    else:
                        n_pairs = len(ind1) * len(ind2) - n_shared
                        pair_factor = 1.0
                    # An atom of species 1 that is itself one of the
                    # species-2 atoms is not its own neighbour, so the
                    # ideal-gas count it is compared against is
                    # len(ind2) minus the chance of that coincidence.
                    # For a pair of a species with itself this is the
                    # familiar N-1; for disjoint species it is
                    # len(ind2).
                    n_neighbours_ideal = (
                        len(ind2) - n_shared / float(len(ind1)))
                if not n_pairs or n_neighbours_ideal <= 0:
                    # e.g. a lone atom of a species paired with itself:
                    # the histogram would be empty and its
                    # normalisation a division by zero.
                    continue
                entry['n_pairs'] += n_pairs

                if algorithm in ('ortho', 'images'):
                    pos1 = wrapped_positions[ind1]
                    pos2 = wrapped_positions[ind2]
                else:
                    pos1 = positions[ind1, :]
                    pos2 = positions[ind2, :]
                i, j, distances = pairs_within(
                    pos1, pos2, radius, algorithm, cell=cell, mic=mic,
                    wrapped=(algorithm in ('ortho', 'images')))
                # An atom is not its own neighbour.  For a species
                # against itself, i < j additionally keeps each
                # unordered pair once, which pair_factor doubles back.
                global_i, global_j = ind1[i], ind2[j]
                if algorithm == 'images':
                    # Here an atom meets itself once per image, and
                    # all but one of those are neighbours at a real
                    # distance.  The exception is the copy in the home
                    # cell, which is the atom, at zero separation.
                    keep = ~((global_i == global_j) & (distances == 0.0))
                else:
                    keep = (global_i < global_j if same_list
                            else global_i != global_j)
                distances = distances[keep]
                if len(distances):
                    entry['shortest'] = min(entry['shortest'],
                                            distances.min())
                counts = (pair_factor * frame_factor / float(len(ind1))
                          * np.histogram(distances, bins=nbins,
                                         range=(0, radius))[0])
                entry['hist'] += counts
                if periodic:
                    entry['hist_by_density'] += (
                        counts * volume / n_neighbours_ideal)

        radii = 0.5*(bin_edges[:-1]+bin_edges[1:])
        shortest_distance_all = np.inf
        # A pair no frame could contribute to is dropped rather than
        # reported as zeros -- a species absent throughout, or a lone
        # atom paired with itself.
        plan = [entry for entry in plan if entry['n_pairs']]
        if self._verbosity > 0:
            for label in set(labels) - {entry['label'] for entry in plan}:
                print('Warning: no atom pairs for {}, skipping'
                      ''.format(label))
        rdf_res = AttributedArray()
        rdf_res.set_attr('species_pairs',
                         [(entry['spec1'], entry['spec2'])
                          for entry in plan])
        rdf_res.set_attr('periodic', periodic)
        # The surface of the sphere a bin sits on, times its width.
        shell = 4.0 * np.pi * radii**2 * binsize
        for entry in plan:
            label = entry['label']
            integral = np.cumsum(entry['hist'])

            # The local number density of species 2 at a distance r
            # from an atom of species 1, in A^-3.  g(r) is this divided
            # by the mean density of species 2, which is where the
            # volume of the frame comes in.
            rdf_res.set_array('pairdens_{}'.format(label),
                              entry['hist'] / shell)
            if periodic:
                rdf_res.set_array('rdf_{}'.format(label),
                                  entry['hist_by_density'] / shell)
            rdf_res.set_array('int_{}'.format(label), integral)
            rdf_res.set_array('radii_{}'.format(label), radii)
            # n_pairs is now the number in a single frame for a fixed
            # composition, and the mean over sampled frames otherwise.
            rdf_res.set_attr('n_pairs_{}'.format(label),
                             entry['n_pairs'] // len(frames))
            # Summed over the frames actually sampled.  This used to be
            # n_pairs * ((istop - istart) // stepsize), which floors
            # where len(frames) ceils and so undercounted whenever the
            # stride did not divide the range evenly.
            rdf_res.set_attr('n_data_{}'.format(label), entry['n_pairs'])
            rdf_res.set_attr('shortest_distance_{}'.format(label),
                             float(entry['shortest']))
            shortest_distance_all = min(shortest_distance_all,
                                        entry['shortest'])
        # One global value, after every pair has contributed.  This used
        # to be written inside the loop, so it held the running minimum
        # over the pairs seen so far under a name that reads per-pair.
        rdf_res.set_attr('shortest_distance', float(shortest_distance_all))
        return rdf_res


class BondAnalyzer(BaseAnalyzer):
    """
    Base class for analyzers that need bond topology.

    Bond topology can come from three sources, checked in priority order
    by get_bonds():

      1. Explicit list set via set_bonds() or load_bonds_lammps() --
         static, used as-is for every frame.
      2. Per-frame detection via a 'bonds' cutoff dict passed to run() --
         re-evaluated each frame by default.
      3. One-time detection from the first sampled frame when
         static_bonds=True is passed to run() -- result is frozen via
         set_bonds() before the main loop.
    """

    def __init__(self, *, bonds=None, **kwargs):
        """
        :param array-like bonds: Explicit bond topology, shape
            (N_bonds, 2), 0-based atom indices.  See :meth:`set_bonds`.
        """
        self._bonds = None
        super().__init__(**kwargs)
        if bonds is not None:
            self.set_bonds(bonds)

    def _require_stable_indices(self, what, structures=None):
        """
        Raise unless atom *i* is the same atom in every frame.

        Explicit bond topology is a list of global atom indices, so
        this tests
        :attr:`~samos.structurelist.StructureList.has_uniform_composition`
        rather than the class of the frames.  Cutoff detection reads
        each frame's own atoms, so the check sits on the three sources
        of explicit topology.

        :param str what: The source being refused, for the message.
        :param structures:
            The frames to test, when they are not yet the ones stored.
        :raises TypeError: If the frames do not agree on their atoms.
        """
        if structures is None:
            structures = self._structures
        # Nothing to contradict yet: whichever of the two is set second
        # runs this check with the other already in place.
        if structures is None or structures.has_uniform_composition:
            return
        raise TypeError(
            '{} needs every frame to hold the same atoms in the same '
            'order, and these frames do not: it identifies atoms by a '
            'global index, so atom i has to be the same atom '
            'throughout. Detect the bonds per frame instead, by '
            'passing bonds= cutoffs to run() (--radius or --bonds on '
            'the command line).'.format(what))

    def set_structures(self, structures):
        """
        As :meth:`BaseAnalyzer.set_structures`, except that frames
        which do not agree on their atoms are refused once explicit
        bond topology has been set; see
        :meth:`_require_stable_indices`.
        """
        if self._bonds is not None and isinstance(
                structures, StructureList):
            # Guarded by the isinstance check so that something which
            # is not a set of frames at all still gets the type error
            # from the parent rather than an AttributeError from here.
            self._require_stable_indices('Explicit bond topology',
                                         structures)
        super().set_structures(structures)

    def set_bonds(self, bonds):
        """
        Set explicit bond topology.

        :param array-like bonds:
            Shape (N_bonds, 2), 0-based atom indices.  Canonical ordering
            (i < j) is enforced and duplicate entries are removed.
        :raises TypeError:
            If the frames do not agree on their atoms; see
            :meth:`_require_stable_indices`.
        """
        self._require_stable_indices('Explicit bond topology')
        arr = np.asarray(bonds, dtype=int)
        arr = np.sort(arr, axis=1)
        self._bonds = np.unique(arr, axis=0)

    def load_bonds_lammps(self, path):
        """
        Read bond topology from the Bonds section of a LAMMPS data file.

        Atom indices in the file are 1-based; stored here as 0-based.
        Bond type (column 2 of the Bonds section) is ignored.

        :param str path: path to the LAMMPS data file.
        :raises TypeError:
            If the frames do not agree on their atoms; see
            :meth:`_require_stable_indices`.
        """
        self._require_stable_indices(
            'Bond topology read from a LAMMPS data file')
        bonds = []
        in_bonds = False
        with open(path) as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped or stripped.startswith('#'):
                    continue
                # Section header: first token is all letters.
                first = stripped.split()[0]
                if first.isalpha():
                    if stripped.lower().startswith('bonds'):
                        in_bonds = True
                    elif in_bonds:
                        break  # different section -- Bonds block ended
                    continue
                if not in_bonds:
                    continue
                parts = stripped.split()
                if len(parts) >= 4:
                    # Format: bond_id  bond_type  atom_i  atom_j
                    i = int(parts[2]) - 1
                    j = int(parts[3]) - 1
                    bonds.append((min(i, j), max(i, j)))
        if bonds:
            self._bonds = np.array(sorted(set(bonds)), dtype=int)
        else:
            self._bonds = np.empty((0, 2), dtype=int)

    def get_bonds(self, cutoffs=None, frame=None):
        """
        Return bond list as an (N_bonds, 2) integer array.

        Explicit stored bonds take priority over cutoff detection.

        :param dict cutoffs:
            {'Spec1-Spec2': (r_min, r_max)} -- required when no explicit
            bonds have been set.
        :param int frame:
            Trajectory frame index for on-the-fly detection.  Required
            when cutoffs is not None and no stored bonds are available.
        """
        if self._bonds is not None:
            return self._bonds
        if cutoffs is not None:
            if frame is None:
                raise ValueError(
                    "frame must be provided for cutoff-based bond "
                    "detection.")
            return self._detect_bonds(cutoffs, frame)
        raise ValueError(
            "No bond topology available.  Call set_bonds(), "
            "load_bonds_lammps(), or pass bonds= cutoffs to run().")

    @staticmethod
    def _parse_cutoffs(cutoffs):
        """
        Normalize cutoff dict from 'A-B' string keys to ('A','B') tuples.
        """
        result = {}
        for key, val in cutoffs.items():
            parts = key.split('-')
            if len(parts) != 2:
                raise ValueError(
                    "Bond key must be 'Spec1-Spec2', "
                    "got '{}'.".format(key))
            if len(val) != 2:
                raise ValueError(
                    "Cutoff for '{}' must be (r_min, r_max), "
                    "got {}.".format(key, val))
            result[tuple(parts)] = (float(val[0]), float(val[1]))
        return result

    @staticmethod
    def _lookup_cutoff(cutoffs_parsed, spec1, spec2):
        """
        Return (r_min, r_max) for bond spec1-spec2, accepting either
        ordering.  Raises ValueError if the bond type is undefined.
        """
        if (spec1, spec2) in cutoffs_parsed:
            return cutoffs_parsed[(spec1, spec2)]
        if (spec2, spec1) in cutoffs_parsed:
            return cutoffs_parsed[(spec2, spec1)]
        raise ValueError(
            "No cutoff defined for bond '{}-{}'.  "
            "Available: {}.".format(
                spec1, spec2,
                ', '.join('-'.join(k) for k in cutoffs_parsed)))

    def _detect_bonds(self, cutoffs, frame):
        """
        Detect bonds in a single frame via distance cutoffs.

        Returns an (N_bonds, 2) int array with canonical i < j ordering.
        A set is used internally to deduplicate same-species pairs.
        """
        cutoffs_parsed = self._parse_cutoffs(cutoffs)
        # Read the frame's own atoms rather than slicing a rectangular
        # (nstep, nat, 3) array, so that frames of differing atom count
        # work.  The indices returned are therefore frame-local, which
        # is what ADF.run and _build_adjacency consume; they coincide
        # with the global ones exactly when the composition is uniform,
        # which is the only case where explicit topology is allowed.
        structures = self.structures
        positions = structures.get_frame_positions(frame)
        types = structures.get_frame_types(frame)
        cell = structures.get_frame_cell(frame)
        periodic = frames_are_periodic(structures, [frame])
        mic = MinimumImage(cell, pbc=periodic)
        self._check_radius(mic.max_radius,
                           max(r for _, r in cutoffs_parsed.values()),
                           'Bond cutoff')
        algorithm = self._choose_algorithm(
            structures, [frame], 'auto', periodic)[0][0]
        wrapped = algorithm == 'ortho'
        if wrapped:
            positions = _wrap_into_box(positions, np.diag(cell))

        found = []
        for (sp1, sp2), (r_min, r_max) in cutoffs_parsed.items():
            ind1 = np.where(types == sp1)[0]
            ind2 = np.where(types == sp2)[0]
            if not len(ind1) or not len(ind2):
                continue
            i, j, dists = pairs_within(
                positions[ind1], positions[ind2], r_max, algorithm,
                cell=cell, mic=mic, wrapped=wrapped)
            first, second = ind1[i], ind2[j]
            keep = (dists >= r_min) & (first != second)
            found.append(np.stack([np.minimum(first[keep], second[keep]),
                                   np.maximum(first[keep], second[keep])],
                                  axis=1))

        found = [pairs for pairs in found if len(pairs)]
        if found:
            return np.unique(np.concatenate(found), axis=0)
        return np.empty((0, 2), dtype=int)

    @staticmethod
    def _build_adjacency(bond_array):
        """
        Build {atom_idx: set(bonded_atom_indices)} from a canonical
        (i < j) bond array.  Adjacency is stored bidirectionally so
        both directions can be looked up in O(1).
        """
        adjacency = defaultdict(set)
        for i, j in bond_array:
            adjacency[int(i)].add(int(j))
            adjacency[int(j)].add(int(i))
        return adjacency


class ADF(BondAnalyzer):
    """
    Angular distribution function.

    Computes the distribution of bond angles A-B-C where B is the center
    atom.  Neighbors are identified via bond topology (explicit or
    cutoff-detected); the angle is the one subtended at B.
    """

    def run(self, species_triplets=None, centers=None,
            istart=0, istop=None, stepsize=1, nbins=100,
            bonds=None, static_bonds=False):
        """
        Compute the angular distribution function.

        Each sampled frame is normalised by its own number of center
        atoms and the results are averaged, so the ADF is the mean of
        the per-frame ADFs.  A frame holding no center atom of a
        triplet contributes nothing to it and still counts in the
        average, so over frames of mixed composition a triplet's ADF is
        scaled by the fraction of frames holding its center species.

        Frames need not hold the same atoms where the topology is
        detected per frame from *bonds* cutoffs.  Explicit topology --
        :meth:`~BondAnalyzer.set_bonds`,
        :meth:`~BondAnalyzer.load_bonds_lammps`, or *static_bonds* --
        is a list of global atom indices; see
        :meth:`~BondAnalyzer._require_stable_indices`.

        :param list species_triplets:
            List of (spec_left, spec_center, spec_right) tuples.
            Mutually exclusive with centers.
        :param list centers:
            Center species symbols.  Expands to all (*,center,*)
            combinations for species present in the trajectory.
            Mutually exclusive with species_triplets.
        :param int istart: first frame index (inclusive).
        :param int istop:
            Last frame index (exclusive).  Defaults to trajectory end.
        :param int stepsize: frame stride.
        :param int nbins: number of bins over [0, 180] degrees.
        :param dict bonds:
            Per-bond cutoffs {'Spec1-Spec2': (r_min, r_max)}.  Used for
            on-the-fly neighbor detection; ignored if explicit topology
            was already set via set_bonds() or load_bonds_lammps().
        :param bool static_bonds:
            When True and bonds cutoffs are given (no explicit topology
            set), detect topology once from the first sampled frame and
            reuse it for all frames.
        :return:
            AttributedArray with arrays adf_A_B_C (normalized, per
            center atom per frame per degree) and angles_A_B_C (bin
            centres in degrees) for each triplet.
        :rtype: AttributedArray
        """
        if species_triplets is not None and centers is not None:
            raise ValueError(
                "Pass species_triplets or centers, not both.")

        structures = self.structures
        fixed_cell = structures.has_fixed_cell
        uniform = structures.has_uniform_composition
        frames = self._select_frames(istart, istop, stepsize)

        # One-time detection: freeze topology from the first sampled frame.
        if static_bonds and bonds is not None and self._bonds is None:
            # Checked before detecting rather than after: freezing one
            # frame's bonds is meaningless when the next frame holds
            # different atoms, and set_bonds below would refuse it
            # anyway, but only after the detection work was done.
            self._require_stable_indices('static_bonds=True')
            self.set_bonds(self._detect_bonds(bonds, int(frames[0])))

        use_static = self._bonds is not None
        if use_static:
            static_adjacency = self._build_adjacency(self._bonds)
        elif bonds is None:
            raise ValueError(
                "No bond topology available.  Provide bonds= cutoffs "
                "or call set_bonds() / load_bonds_lammps() first.")

        # Build species triplet list.
        all_species = sorted(structures.get_species())
        if centers is not None:
            species_triplets = [
                (s1, c, s2)
                for c in centers
                for s1, s2 in itertools.combinations_with_replacement(
                    all_species, 2)
            ]
        elif species_triplets is None:
            species_triplets = [
                (s1, c, s2)
                for c in all_species
                for s1, s2 in itertools.combinations_with_replacement(
                    all_species, 2)
            ]

        def triplet_indices(types):
            """Per-species atom indices of one frame, per triplet."""
            return {
                (sl, sc, sr): (
                    np.where(types == sl)[0],
                    np.where(types == sc)[0],
                    np.where(types == sr)[0],
                )
                for sl, sc, sr in species_triplets
            }

        # Hoisted out of the frame loop when every frame holds the same
        # atoms in the same order, which is what that flag is for: the
        # lookup gives the same answer for every frame then, and
        # repeating it per frame is pure overhead on a long trajectory.
        if uniform:
            fixed_triplet_idx = triplet_indices(
                structures.get_frame_types(frames[0]))

        binsize = 180.0 / nbins
        bin_centers = (np.arange(nbins) + 0.5) * binsize
        hists = {t: np.zeros(nbins, dtype=float) for t in species_triplets}
        # Counted over every sampled frame, not read off the first one:
        # a triplet whose center species appears only later would
        # otherwise be dropped from the output.
        n_centers = {t: 0 for t in species_triplets}
        frame_factor = 1.0 / float(len(frames))

        periodic = self._periodicity(frames)

        # Reduce the cell only once when it does not change.  This used
        # to key off there being no stored cells at all, so a
        # fixed-cell trajectory still paid for a Minkowski reduction
        # per frame -- the expensive part, see MinimumImage.
        if fixed_cell:
            mic = MinimumImage(structures.get_frame_cell(frames[0]),
                               pbc=periodic)

        for frame in frames:
            if not fixed_cell:
                mic = MinimumImage(structures.get_frame_cell(frame),
                                   pbc=periodic)
            pos = structures.get_frame_positions(frame)
            triplet_idx = (
                fixed_triplet_idx if uniform
                else triplet_indices(structures.get_frame_types(frame)))

            # Bond detection is per-frame for dynamic mode; static mode
            # reuses the frozen adjacency built before the loop.
            if use_static:
                adjacency = static_adjacency
            else:
                adjacency = self._build_adjacency(
                    self._detect_bonds(bonds, int(frame)))

            for triplet in species_triplets:
                sl, sc, sr = triplet
                idx_l, idx_c, idx_r = triplet_idx[triplet]
                if not len(idx_c):
                    continue
                n_centers[triplet] += len(idx_c)
                same = (sl == sr)
                # Accumulated per frame so that the division by this
                # frame's center count happens once, on the finished
                # frame histogram, rather than once per center atom.
                hist_frame = np.zeros(nbins, dtype=float)

                for j in idx_c:
                    bonded = adjacency[j]
                    left = [i for i in idx_l
                            if i in bonded and i != j]
                    right = (left if same else
                             [k for k in idx_r
                              if k in bonded and k != j])
                    if not left or not right:
                        continue

                    r_l = mic.vectors(pos[left] - pos[j])
                    r_r = r_l if same else mic.vectors(
                        pos[right] - pos[j])

                    nl = np.linalg.norm(r_l, axis=1)
                    nr = np.linalg.norm(r_r, axis=1)
                    if np.any(nl == 0) or np.any(nr == 0):
                        continue

                    cos_t = (r_l @ r_r.T) / (
                        nl[:, None] * nr[None, :])
                    np.clip(cos_t, -1.0, 1.0, out=cos_t)
                    theta = np.degrees(np.arccos(cos_t))

                    if same:
                        n = len(left)
                        # Upper triangle avoids counting (i,k) and (k,i)
                        # as separate pairs for same-species neighbors.
                        mask = np.triu(
                            np.ones((n, n), dtype=bool), k=1)
                        theta = theta[mask]

                    hist_frame += np.histogram(
                        theta.ravel(), bins=nbins,
                        range=(0.0, 180.0))[0]

                hists[triplet] += hist_frame * (
                    frame_factor / (len(idx_c) * binsize))

        res = AttributedArray()
        res.set_attr('species_triplets', species_triplets)

        for triplet in species_triplets:
            if not n_centers[triplet]:
                continue
            label = '{}_{}_{}'.format(*triplet)
            res.set_array('adf_{}'.format(label), hists[triplet])
            res.set_array('angles_{}'.format(label), bin_centers)

        return res


class TorsionAnalyzer(BondAnalyzer):
    """Torsion (dihedral) angle distribution.  Not yet implemented."""

    def run(self, *args, **kwargs):
        raise NotImplementedError(
            "TorsionAnalyzer is not yet implemented.")


def pairs_with_other_species(structures, species):
    """
    Build the ``(requested, other)`` species pairs for an RDF.

    Every entry of *species* is paired with every distinct species
    present in *structures* that was not itself requested.

    :param structures:
        :class:`~samos.structurelist.StructureList` to inspect.
    :param list species: Chemical symbols of interest.
    :returns: List of ``(spec, other)`` tuples, deterministically ordered.
    """
    others = sorted(set(structures.get_species()) - set(species))
    return [(spec, other) for spec in species for other in others]
