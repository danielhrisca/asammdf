#!/usr/bin/env python
import unittest

from asammdf.blocks.utils import pandas_query_compatible


class TestPandasQueryCompatible(unittest.TestCase):
    def test_pandas_attribute_suffix(self) -> None:
        self.assertEqual(pandas_query_compatible("concat"), "concat__")
        self.assertEqual(pandas_query_compatible("DataFrame"), "DataFrame__")

    def test_regular_name_unchanged(self) -> None:
        self.assertEqual(pandas_query_compatible("vehicleSpeed"), "vehicleSpeed")

    def test_special_characters(self) -> None:
        self.assertEqual(pandas_query_compatible("A.B$C[D]E:F G"), "A_B_C_D_E_F_G")

    def test_digit_prefix(self) -> None:
        self.assertEqual(pandas_query_compatible("1speed"), "file_1speed")

    def test_names_with_python_syntax_are_supported(self) -> None:
        # channel names are untrusted input and must not be evaluated as code
        self.assertEqual(pandas_query_compatible("a-b"), "a-b")
        self.assertEqual(pandas_query_compatible("class"), "class")
        self.assertEqual(pandas_query_compatible("x;exec('print(1)')"), "x;exec('print(1)')")

    def test_name_that_could_escape_expression(self) -> None:
        name = "x;exec(chr(112)+chr(114)+chr(105)+chr(110)+chr(116)+chr(40)+chr(49)+chr(41))"
        self.assertEqual(pandas_query_compatible(name), name)
