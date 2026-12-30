#!/usr/bin/env python
from pathlib import Path
import tempfile
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np

from asammdf import MDF, Signal
from asammdf.blocks import v2_v3_blocks, v2_v3_constants, v4_blocks
from asammdf.blocks.conversion_utils import conversion_transfer, from_dict


class TestAlgebraicConversion(unittest.TestCase):
    raw = np.array([1.0, 2.0, 3.0])

    def test_variable_of_formula_read_from_file(self) -> None:
        # x and x1 are read as X and X1, the x in function names and hexadecimal numbers is kept
        for formula, mdf4_formula, mdf3_formula, expected in (
            ("exp(X)", "exp(X)", "exp(X1)", np.exp(self.raw)),
            ("2*exp(x) + x", "2*exp(X) + X", "2*exp(X1) + X1", 2 * np.exp(self.raw) + self.raw),
            ("exp(x1)", "exp(X1)", "exp(X1)", np.exp(self.raw)),
            ("max(x, 2)", "max(X, 2)", "max(X1, 2)", np.maximum(self.raw, 2)),
            ("maximum(x, 2)", "maximum(X, 2)", "maximum(X1, 2)", np.maximum(self.raw, 2)),
            ("0x1F + x", "0x1F + X", "0x1F + X1", 31 + self.raw),
        ):
            mdf3_conversion = v2_v3_blocks.ChannelConversion(
                conversion_type=v2_v3_constants.CONVERSION_TYPE_FORMULA, formula=formula
            )
            for version, conversion, read_formula in (
                ("3.30", mdf3_conversion, mdf3_formula),
                ("4.10", from_dict({"formula": formula}), mdf4_formula),
            ):
                with self.subTest(formula=formula, version=version), tempfile.TemporaryDirectory() as folder:
                    with MDF(version=version) as mdf:
                        mdf.append(Signal(self.raw, self.raw, name="channel", conversion=conversion))
                        path = mdf.save(Path(folder) / "formula", overwrite=True)

                    with MDF(path) as mdf:
                        self.assertEqual(mdf.get("channel", raw=True).conversion.formula, read_formula)
                        np.testing.assert_allclose(mdf.get("channel").samples, expected)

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
            for formula in ("unknown_name(X)", "max(X, 1, 2)", "maximum(ln(X), 2)", "X(1)", "X.conjugate()", "X[0]"):
                conversion = from_dict({"formula": formula})
                for version, conv in ((4, conversion), (3, conversion_transfer(conversion, version=3))):
                    with self.subTest(formula=formula, version=version), self.assertLogs("asammdf", "WARNING"):
                        self.assertEqual(conv.convert(self.raw).tolist(), self.raw.tolist())
            self.assertEqual(formulas, [])


if __name__ == "__main__":
    unittest.main()
