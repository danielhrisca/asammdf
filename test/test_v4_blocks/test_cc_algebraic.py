#!/usr/bin/env python
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np

from asammdf.blocks import v2_v3_blocks, v4_blocks
from asammdf.blocks.conversion_utils import conversion_transfer, from_dict


class TestAlgebraicConversion(unittest.TestCase):
    raw = np.array([1.0, 2.0, 3.0])

    @unittest.skipIf(v4_blocks.lambdify is None, "sympy is not installed")
    def test_formula_evaluated_by_sympy(self) -> None:
        # numexpr knows neither atan nor ln, sympy maps them to NumPy
        conversion = from_dict({"formula": "atan(X) + ln(X)"})
        expected = (np.arctan(self.raw) + np.log(self.raw)).tolist()

        self.assertEqual(conversion.convert(self.raw).tolist(), expected)
        # MDF 3 uses the same fallback
        self.assertEqual(conversion_transfer(conversion, version=3).convert(self.raw).tolist(), expected)

    def test_product_of_integer_raw_values(self) -> None:
        for formula, dtype, raw, expected in (
            ("X**2", np.uint16, [3, 50000], [9.0, 2.5e9]),
            ("X*X/1000", np.uint16, [3, 50000], [0.009, 2.5e6]),
            ("X*100000", np.int16, [-3, 30000], [-3e5, 3e9]),
            ("X**2", np.uint32, [3, 4000000000], [9.0, 1.6e19]),
            # & and | also combine comparisons, that doesn't need integers
            ("where((X >= 3) & (X <= 60000), X**2, 0)", np.uint16, [3, 50000], [9.0, 2.5e9]),
            ("where((X < 3) | (X > 10), X*X, 0)", np.uint16, [3, 50000], [0.0, 2.5e9]),
        ):
            conversion = from_dict({"formula": formula})
            values = np.array(raw, dtype=dtype)
            with self.subTest(formula=formula, dtype=dtype):
                self.assertEqual(conversion.convert(values).tolist(), expected)
                # MDF 3 uses the same formula
                self.assertEqual(conversion_transfer(conversion, version=3).convert(values).tolist(), expected)

    @unittest.skipIf(v4_blocks.lambdify is None, "sympy is not installed")
    def test_pow_of_integer_raw_values(self) -> None:
        # numexpr doesn't know pow, the sympy fallback computes it with NumPy
        conversion = from_dict({"formula": "pow(X, 2)"})
        values = np.array([3, 200], dtype=np.uint8)

        self.assertEqual(conversion.convert(values).tolist(), [9.0, 40000.0])
        self.assertEqual(conversion_transfer(conversion, version=3).convert(values).tolist(), [9.0, 40000.0])

    @unittest.skipIf(v4_blocks.lambdify is None, "sympy is not installed")
    def test_sum_of_integer_raw_values_in_fallback(self) -> None:
        # numexpr doesn't know atan, NumPy would compute X - 128 in uint8
        values = np.array([100, 200], dtype=np.uint8)
        for formula, expected in (("atan(X - 128)", [-28, 72]), ("atan(X - 300)", [-200, -100])):
            conversion = from_dict({"formula": formula})
            with self.subTest(formula=formula):
                np.testing.assert_allclose(conversion.convert(values), np.arctan(expected))
                np.testing.assert_allclose(
                    conversion_transfer(conversion, version=3).convert(values), np.arctan(expected)
                )

    def test_bit_operators_need_integer_raw_values(self) -> None:
        values = np.array([18, 35], dtype=np.uint8)
        for formula, expected in (
            ("(X & 15) * 2", [4, 6]),
            ("(X >> 4) * 0.5", [0.5, 1.0]),
            ("~X*2", [-38, -72]),
        ):
            conversion = from_dict({"formula": formula})
            with self.subTest(formula=formula):
                self.assertEqual(conversion.convert(values).tolist(), expected)
                self.assertEqual(conversion_transfer(conversion, version=3).convert(values).tolist(), expected)

    def test_formula_passed_to_lambdify(self) -> None:
        formulas: list[str] = []

        def lambdify(args: Any, expr: str, **kwargs: Any) -> Any:
            formulas.append(expr)
            return lambda values: values

        with (
            patch.object(v4_blocks, "lambdify", lambdify),
            patch.object(v4_blocks, "symbols", str),
            patch.object(v2_v3_blocks, "lambdify", lambdify),
            patch.object(v2_v3_blocks, "symbols", str),
        ):
            conversion = from_dict({"formula": "atan(X) + ln(X)"})
            conversion.convert(self.raw)
            conversion_transfer(conversion, version=3).convert(self.raw)
            self.assertEqual(formulas, ["atan(X) + ln(X)", "atan(X1) + ln(X1)"])

            # names outside the known functions, calls of the variable, attributes and subscripts never reach lambdify
            formulas.clear()
            for formula in ("unknown_name(X)", "X(1)", "X.conjugate()", "X[0]"):
                conversion = from_dict({"formula": formula})
                for version, conv in ((4, conversion), (3, conversion_transfer(conversion, version=3))):
                    with self.subTest(formula=formula, version=version), self.assertLogs("asammdf", "WARNING"):
                        self.assertEqual(conv.convert(self.raw).tolist(), self.raw.tolist())
            self.assertEqual(formulas, [])


if __name__ == "__main__":
    unittest.main()
