#!/usr/bin/env python
import unittest

import numpy as np

from asammdf import MDF, Signal
from asammdf.blocks.utils import MdfException


class TestFilterConfigRestore(unittest.TestCase):
    def setUp(self) -> None:
        self.mdf = MDF(version="4.10", raise_on_multiple_occurrences=True)
        t = np.arange(3, dtype="<f8")
        self.mdf.append(Signal(np.array([1, 2, 3]), t, name="dup"))
        self.mdf.append(Signal(np.array([4, 5, 6]), t, name="dup"))

    def tearDown(self) -> None:
        self.mdf.close()

    def test_flag_restored_after_filter_error(self) -> None:
        self.assertTrue(self.mdf._mdf._raise_on_multiple_occurrences)

        with self.assertRaises(MdfException):
            self.mdf.filter(["missing_channel"])

        self.assertTrue(self.mdf._mdf._raise_on_multiple_occurrences)
        with self.assertRaises(MdfException):
            self.mdf.get("dup")

    def test_flag_preserved_after_successful_filter(self) -> None:
        self.mdf.configure(raise_on_multiple_occurrences=False)

        out = self.mdf.filter(["dup"])
        try:
            self.assertFalse(self.mdf._mdf._raise_on_multiple_occurrences)
        finally:
            out.close()
