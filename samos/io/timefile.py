# -*- coding: utf-8 -*-
"""
A step column and a time column from a file written beside a
trajectory: a LAMMPS ``fix ave/time`` table, a Quantum ESPRESSO
``cp.x`` ``.evp`` file, an i-PI output file.

Only what a file states about itself is used.  i-PI names its columns
and their units in the header; everything else needs the column and,
unless the header gives one, the unit system.
"""

import re

import numpy as np

from samos.utils.time_units import FS_PER_NAMED_UNIT
from samos.utils.units import FS_PER_TIME_UNIT

#: i-PI writes one of these per column, the unit in braces.
_IPI_COLUMN = re.compile(
    r'#\s*col(?:umn)?s?\s+(\d+)\s*-+>\s*([^\s:{]+)(?:\{([^}]+)\})?')

#: Column names taken to hold the step and the time where no column
#: was named.  Extend here for a format that uses another.
COLUMN_ALIASES = {
    'step': ('step', 'Step', 'TimeStep', 'timestep', 'Timestep', 'nfi'),
    'time': ('time', 'Time', 'time_ps', 'elapsed'),
}


def _header(path):
    """
    The column names of a table, and the unit each one states.

    :returns: ``(names, units)``, both lists as long as the columns
        that were named, or ``([], [])`` for a file with no header.
    """
    comments = []
    with open(path) as handle:
        for line in handle:
            if not line.lstrip().startswith('#'):
                break
            comments.append(line)
    by_index = {}
    for line in comments:
        match = _IPI_COLUMN.match(line.strip())
        if match:
            by_index[int(match.group(1))] = (match.group(2),
                                             match.group(3))
    if by_index:
        last = max(by_index)
        names, units = [], []
        for index in range(1, last + 1):
            name, unit = by_index.get(index, (None, None))
            names.append(name)
            units.append(unit)
        return names, units
    if comments:
        names = comments[-1].lstrip('#').split()
        return names, [None] * len(names)
    return [], []


def _column_index(spec, names, role, path):
    """
    Which column to read, counting from zero.

    :param spec: A column name, a 1-based column number, or None to
        look for one of :data:`COLUMN_ALIASES`.
    :param str role: 'step' or 'time', for the message.
    """
    if spec is not None:
        text = str(spec)
        if text.isdigit():
            return int(text) - 1
        if text in names:
            return names.index(text)
        raise ValueError(
            "{} has no column named '{}'. It has {}.".format(
                path, text,
                ', '.join(name for name in names if name) or
                'no named columns'))
    for alias in COLUMN_ALIASES[role]:
        if alias in names:
            return names.index(alias)
    return None


def read_step_time(path, step_column=None, time_column=None, units=None):
    """
    The step and the elapsed time of every row of *path*.

    :param str path: The file to read.
    :param step_column: Name or 1-based number of the step column, or
        None to look for a column named like one.
    :param time_column: The same for the time column.
    :param str units: Unit system the time is written in, for a file
        that does not state its own.
    :returns: ``(steps, times_fs)``, *steps* being None where the file
        has no step column.
    :raises ValueError: If a named column is absent, if no time column
        can be found, or if nothing says what the time means.
    """
    names, column_units = _header(path)
    time_index = _column_index(time_column, names, 'time', path)
    if time_index is None:
        raise ValueError(
            '{} has no column named like a time. Pass --time-column '
            'with its name or its number.'.format(path))
    step_index = _column_index(step_column, names, 'step', path)

    stated = (column_units[time_index]
              if time_index < len(column_units) else None)
    if stated is not None:
        if stated not in FS_PER_NAMED_UNIT:
            raise ValueError(
                "{} writes its time in '{}', which samos does not "
                'know.'.format(path, stated))
        to_fs = FS_PER_NAMED_UNIT[stated]
    elif units is not None:
        to_fs = FS_PER_TIME_UNIT[units]
    else:
        raise ValueError(
            '{} does not say what unit its time column is in. Pass '
            '--units.'.format(path))

    table = np.loadtxt(path, comments='#', ndmin=2)
    if time_index >= table.shape[1]:
        raise ValueError(
            '{} has {} columns, so there is no column {}.'.format(
                path, table.shape[1], time_index + 1))
    steps = (np.array(table[:, step_index], dtype=int)
             if step_index is not None else None)
    return steps, table[:, time_index] * to_fs
