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

    def test_formula_transfer_to_mdf3(self) -> None:
        # MDF 4 formulas can use X or X1, a formula transferred from MDF 3 has X1
        for formula in ("2 * X + 1", "2 * X1 + 1"):
            with self.subTest(formula=formula):
                conversion = conversion_transfer(from_dict({"formula": formula}), version=3)
                self.assertEqual(conversion.formula, "2 * X1 + 1")
                self.assertEqual(conversion.convert(self.raw).tolist(), [3.0, 5.0, 7.0])


if __name__ == "__main__":
    unittest.main()
