# -*- coding: utf-8 -*-
"""Tests for samos.utils.precision, which decides the dtype an
analysis runs at from three things: what the arrays are stored at,
what the caller asked for, and the floor the analysis cannot go
below.

The floor is the point of the module: the MSD identity subtracts two
quantities of size nstep*|r|^2 whose difference at short lag is
smaller than the error an fp32 FFT leaves in either one, so fp32 is
refused there and honoured for VAF and VDOS.
"""

import unittest

import numpy as np

from samos.utils.precision import (
    PRECISIONS, dtype_name, parse_precision, resolve_dtype)


class TestParsePrecision(unittest.TestCase):

    def test_names(self):
        self.assertIsNone(parse_precision('auto'))
        self.assertIs(parse_precision('fp32'), np.float32)
        self.assertIs(parse_precision('fp64'), np.float64)

    def test_none_is_auto(self):
        self.assertIsNone(parse_precision(None))

    def test_dtypes_are_accepted(self):
        """The API takes a dtype as readily as a name, so a caller
        already holding one need not spell it back as a string."""
        self.assertIs(parse_precision(np.float32), np.float32)
        self.assertIs(parse_precision(np.dtype('float64')), np.float64)

    def test_unknown_name(self):
        with self.assertRaises(ValueError) as cm:
            parse_precision('single')
        self.assertIn('fp32', str(cm.exception))

    def test_unknown_width(self):
        with self.assertRaises(ValueError):
            parse_precision(np.float16)

    def test_every_advertised_name_parses(self):
        for name in PRECISIONS:
            parse_precision(name)

    def test_dtype_name_round_trip(self):
        for name in ('fp32', 'fp64'):
            self.assertEqual(dtype_name(parse_precision(name)), name)


class TestResolveDtype(unittest.TestCase):
    """The six rows of the resolution matrix."""

    def _resolve(self, kernel, requested, stored):
        return resolve_dtype(kernel, parse_precision(requested), stored)

    def test_fp32_stored_auto_vaf_stays_fp32(self):
        dtype, reason = self._resolve('vaf', 'auto', np.float32)
        self.assertIs(dtype, np.float32)
        self.assertIsNone(reason)

    def test_fp32_stored_auto_msd_is_widened_silently(self):
        """Nobody asked for fp32 here, so nobody is told it was not
        used."""
        dtype, reason = self._resolve('msd', 'auto', np.float32)
        self.assertIs(dtype, np.float64)
        self.assertIsNone(reason)

    def test_widening_on_request_is_silent(self):
        dtype, reason = self._resolve('vaf', 'fp64', np.float32)
        self.assertIs(dtype, np.float64)
        self.assertIsNone(reason)

    def test_narrowing_on_request_is_silent(self):
        """A requested downcast is what was asked for, not a problem
        to report: a warning here would fire on every run."""
        dtype, reason = self._resolve('vaf', 'fp32', np.float64)
        self.assertIs(dtype, np.float32)
        self.assertIsNone(reason)

    def test_floor_overrides_request_and_says_so(self):
        dtype, reason = self._resolve('msd', 'fp32', np.float64)
        self.assertIs(dtype, np.float64)
        self.assertEqual(
            reason,
            '--precision fp32 was requested, but the MSD kernel needs '
            'to run at fp64; computing at fp64.')

    def test_floor_wins_even_when_the_data_is_already_narrow(self):
        dtype, reason = self._resolve('msd', 'fp32', np.float32)
        self.assertIs(dtype, np.float64)
        self.assertIsNotNone(reason)

    def test_vdos_honours_fp32(self):
        dtype, reason = self._resolve('vdos', 'fp32', np.float64)
        self.assertIs(dtype, np.float32)
        self.assertIsNone(reason)

    def test_stored_may_be_given_as_a_dtype_object(self):
        dtype, _ = self._resolve('vaf', 'auto', np.dtype('float32'))
        self.assertIs(dtype, np.float32)

    def test_unregistered_width_stored_is_treated_as_fp64(self):
        """A width the module does not rank cannot be narrowed into,
        so it is read as the widest it knows."""
        dtype, _ = self._resolve('vaf', 'auto', np.float16)
        self.assertIs(dtype, np.float64)

    def test_unknown_kernel(self):
        with self.assertRaises(KeyError) as cm:
            resolve_dtype('rdf', np.float32, np.float64)
        self.assertIn('msd', str(cm.exception))


if __name__ == '__main__':
    unittest.main()
