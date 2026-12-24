# -*- coding: utf-8 -*-
"""
Working precision, for storage and for arithmetic.

One name, ``--precision``, is read on both sides of samos: the dump
reader stores its arrays at that precision, and the dynamics analyses
compute at it.  ``auto`` parses to None, which lets each side give its
own meaning to a caller with no opinion -- fp64 for the reader, which
never narrows what goes to disk unasked, and the dtype already stored
for the analyses.

New widths are added by extending _NAMES and _RANK.
"""

import numpy as np

PRECISIONS = ('auto', 'fp32', 'fp64')

_NAMES = {'auto': None, 'fp32': np.float32, 'fp64': np.float64}

_RANK = {np.float32: 0, np.float64: 1}

#: The narrowest dtype each analysis may run at.  MSD is held at fp64
#: because it forms ``sw[0] + sw - 2*c``, two quantities of size
#: ``nstep * |r|^2`` whose difference at short lag is smaller than the
#: error an fp32 FFT leaves in either one.
_MIN_DTYPE = {
    'msd': np.float64,
    'vaf': np.float32,
    'vdos': np.float32,
}

_FLOOR_MESSAGE = (
    '--precision {asked} was requested, but the {kernel} kernel needs '
    'to run at {used}; computing at {used}.')


def dtype_name(dtype):
    """
    :param dtype: One of the dtypes :func:`parse_precision` returns.
    :returns: The name this dtype is spelled with on the command line.
    """
    return 'fp{}'.format(8 * np.dtype(dtype).itemsize)


def parse_precision(value):
    """
    Turn a precision as the user spells it into a dtype.

    :param value: ``'auto'``, ``'fp32'``, ``'fp64'``, a numpy floating
        dtype, or None.
    :returns: ``numpy.float32``, ``numpy.float64``, or None for
        ``'auto'``, meaning the caller decides.
    :raises ValueError: For any other value.
    """
    if value is None:
        return None
    if isinstance(value, str):
        try:
            return _NAMES[value]
        except KeyError:
            raise ValueError(
                'Unknown precision {!r}, expected one of {}'.format(
                    value, ', '.join(PRECISIONS)))
    dtype = np.dtype(value).type
    if dtype not in _RANK:
        raise ValueError(
            'Unknown precision {!r}, expected one of {}'.format(
                value, ', '.join(PRECISIONS)))
    return dtype


def resolve_dtype(kernel, requested, stored):
    """
    Decide the dtype one analysis runs at.

    The dtype asked for wins unless it is narrower than the analysis
    can take, in which case the floor in :data:`_MIN_DTYPE` wins and
    the reason says so.  A caller who asked for nothing is never told
    about a widening it did not request.

    :param str kernel: Key into :data:`_MIN_DTYPE`, naming the analysis.
    :param requested: A dtype from :func:`parse_precision`, or None.
    :param stored: The dtype the arrays are stored at.
    :returns: ``(dtype, reason)``, *reason* being None unless the dtype
        returned is not the one requested.
    :raises KeyError: If *kernel* names no analysis.
    """
    try:
        floor = _MIN_DTYPE[kernel]
    except KeyError:
        raise KeyError(
            'No precision floor is registered for {!r}, expected one '
            'of {}'.format(kernel, ', '.join(sorted(_MIN_DTYPE))))
    stored = np.dtype(stored).type
    if stored not in _RANK:
        stored = np.float64
    want = stored if requested is None else requested
    if _RANK[want] >= _RANK[floor]:
        return want, None
    if requested is None:
        return floor, None
    return floor, _FLOOR_MESSAGE.format(
        asked=dtype_name(want), kernel=kernel.upper(),
        used=dtype_name(floor))
