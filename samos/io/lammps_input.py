# -*- coding: utf-8 -*-
"""
The few things a LAMMPS input script can tell samos about a dump.

A dump file never states how long an MD step was; the input script
does, as ``timestep`` read in the style named by ``units``.  The script
is a program, not a data file, so this reader is deliberately narrow:
it resolves literal variables, follows ``include``, and where anything
is defined twice or cannot be resolved it returns nothing for that
command and says so in a note.
"""

import os
import re
from collections import namedtuple
from fnmatch import fnmatch

from samos.utils.units import FS_PER_TIME_UNIT

#: What was read, with *notes* saying what could not be and why.
LammpsInput = namedtuple('LammpsInput',
                         'units fs_per_step dump_every notes')

#: The timestep LAMMPS uses when the command is absent, in the time
#: unit of the style.  'micro' and 'nano' are left out because their
#: documented defaults could not be confirmed.
#: https://docs.lammps.org/timestep.html
DEFAULT_TIMESTEP = {
    'real': 1.0,
    'metal': 0.001,
    'electron': 0.001,
    'si': 1e-8,
    'cgs': 1e-8,
}

#: A script holding one of these can redefine anything below it, so
#: nothing is taken from it.
UNTRUSTWORTHY_COMMANDS = ('jump', 'next')

#: The unit style of a script with no ``units`` command.
DEFAULT_UNITS = 'lj'

_VARIABLE = re.compile(r'\$\{(\w+)\}|\$(\w)')

#: Marks a command whose value was given more than once, differently.
_AMBIGUOUS = object()


def _commands(path, seen, notes):
    """
    Every command of the script, as a list of tokens.

    Comments are dropped, continuation lines joined, and ``include``
    followed relative to the file holding it.
    """
    try:
        with open(path) as handle:
            raw_lines = handle.read().splitlines()
    except OSError as exc:
        notes.append('{} could not be read: {}'.format(path, exc))
        return
    lines = []
    carried = ''
    for raw in raw_lines:
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        if line.endswith('&'):
            carried += line[:-1] + ' '
            continue
        lines.append(carried + line)
        carried = ''
    if carried:
        lines.append(carried)
    for line in lines:
        tokens = line.split()
        if tokens[0] == 'include' and len(tokens) > 1:
            included = os.path.join(os.path.dirname(path), tokens[1])
            full = os.path.abspath(included)
            if full in seen:
                continue
            seen.add(full)
            for inner in _commands(included, seen, notes):
                yield inner
            continue
        yield tokens


def _substitute(tokens, variables, unresolved):
    """
    Replace ``${name}`` and ``$n`` by the variables defined so far.

    :param set unresolved: Names with no literal definition are added
        here, so the caller can refuse the command that used them.
    """
    def replace(match):
        name = match.group(1) or match.group(2)
        if name in variables:
            return variables[name]
        unresolved.add(name)
        return match.group(0)
    return [_VARIABLE.sub(replace, token) for token in tokens]


def _record(values, command, value):
    """Keep *value* for *command*, or mark the command ambiguous."""
    if command not in values:
        values[command] = value
    elif values[command] != value:
        values[command] = _AMBIGUOUS


def _pick_dump(dumps, every_by_id, dump_file, notes):
    """
    The dump interval of the command that wrote *dump_file*.

    :param dumps: ``(id, every, filename)`` of every dump command.
    :param every_by_id: Interval set later by ``dump_modify``.
    :returns: The interval in steps, or None.
    """
    if not dumps:
        return None
    chosen = dumps
    if dump_file is not None:
        wanted = os.path.basename(dump_file)
        matching = [d for d in dumps
                    if fnmatch(wanted, os.path.basename(d[2]))]
        if matching:
            chosen = matching
        elif len(dumps) > 1:
            notes.append(
                'none of the dump commands names {}, and the script has '
                '{} of them, so the dump interval was not read'.format(
                    wanted, len(dumps)))
            return None
    if len(chosen) > 1:
        notes.append(
            'the script has {} dump commands writing {}, so the dump '
            'interval was not read'.format(
                len(chosen), ', '.join(d[2] for d in chosen)))
        return None
    dump_id, every, _ = chosen[0]
    return every_by_id.get(dump_id, every)


def read_lammps_input(path, dump_file=None):
    """
    Read ``units``, ``timestep`` and the dump interval from a script.

    :param str path: The input script.
    :param str dump_file: The dump being read, which picks the dump
        command when the script holds several.
    :returns: :data:`LammpsInput`.  ``fs_per_step`` is None wherever
        the script does not settle the question, with the reason in
        ``notes``.
    """
    notes = []
    variables = {}
    values = {}
    dumps = []
    every_by_id = {}
    unresolved_for = {}

    for tokens in _commands(path, {os.path.abspath(path)}, notes):
        command = tokens[0]
        if command in UNTRUSTWORTHY_COMMANDS:
            notes.append(
                "the script runs a '{}' command, which can redefine "
                'anything below it, so nothing was read from '
                'it'.format(command))
            return LammpsInput(None, None, None, notes)
        if command == 'variable' and len(tokens) > 3:
            if tokens[2] in ('equal', 'index', 'string'):
                variables[tokens[1]] = tokens[3]
            continue
        if command not in ('units', 'timestep', 'dump', 'dump_modify'):
            continue
        unresolved = set()
        tokens = _substitute(tokens, variables, unresolved)
        if unresolved:
            unresolved_for.setdefault(command, set()).update(unresolved)
            continue
        if command == 'units' and len(tokens) > 1:
            _record(values, 'units', tokens[1])
        elif command == 'timestep' and len(tokens) > 1:
            try:
                _record(values, 'timestep', float(tokens[1]))
            except ValueError:
                notes.append(
                    "the timestep command reads '{}', which is not a "
                    'number'.format(tokens[1]))
                values['timestep'] = _AMBIGUOUS
        elif command == 'dump' and len(tokens) > 5:
            try:
                dumps.append((tokens[1], int(tokens[4]), tokens[5]))
            except ValueError:
                notes.append(
                    "the dump command of '{}' has no integer "
                    'interval'.format(tokens[1]))
        elif command == 'dump_modify' and len(tokens) > 2:
            for position, token in enumerate(tokens[2:-1], start=2):
                if token == 'every':
                    try:
                        every_by_id[tokens[1]] = int(tokens[position + 1])
                    except ValueError:
                        pass

    for command, names in unresolved_for.items():
        notes.append(
            'the {} command uses {}, which the script does not define '
            'as a literal'.format(
                command, ', '.join(sorted(names))))
        values[command] = _AMBIGUOUS

    for command in ('units', 'timestep'):
        if values.get(command) is _AMBIGUOUS:
            notes.append(
                'the {} command is given more than once with different '
                'values'.format(command))

    units = values.get('units')
    if units is _AMBIGUOUS:
        units = None
    elif units is None:
        units = DEFAULT_UNITS
        notes.append(
            'the script has no units command, so LAMMPS used {}'.format(
                DEFAULT_UNITS))

    dump_every = _pick_dump(dumps, every_by_id, dump_file, notes)

    if units not in FS_PER_TIME_UNIT:
        if units is not None:
            notes.append(
                'samos has no time factor for the {} unit '
                'system'.format(units))
        return LammpsInput(units, None, dump_every, notes)

    timestep = values.get('timestep')
    if timestep is _AMBIGUOUS:
        return LammpsInput(units, None, dump_every, notes)
    if timestep is None:
        timestep = DEFAULT_TIMESTEP.get(units)
        if timestep is None:
            notes.append(
                'the script has no timestep command and samos has no '
                'default for the {} unit system'.format(units))
            return LammpsInput(units, None, dump_every, notes)
        notes.append(
            'the script has no timestep command, so the LAMMPS default '
            'for {} was used'.format(units))

    return LammpsInput(units, timestep * FS_PER_TIME_UNIT[units],
                       dump_every, notes)
