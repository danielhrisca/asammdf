#!/usr/bin/env python
import unittest

import numpy as np

from asammdf.blocks.conversion_utils import from_dict


class TestValueRangeToValue(unittest.TestCase):
    def test_integer_raw_values_include_both_bounds(self) -> None:
        conversion = from_dict({"lower_0": 10.0, "upper_0": 20.0, "phys_0": 42.0, "default": -1.0})
        raw = [9, 10, 15, 20, 21]

        values = conversion.convert(np.array(raw, dtype=np.int16))
        self.assertEqual(values.tolist(), [-1.0, 42.0, 42.0, 42.0, -1.0])

        # float raw values exclude the upper bound
        values = conversion.convert(np.array(raw, dtype=np.float64))
        self.assertEqual(values.tolist(), [-1.0, 42.0, 42.0, -1.0, -1.0])

    def test_integer_raw_value_on_a_shared_bound(self) -> None:
        conversion = from_dict(
            {"lower_0": 0, "upper_0": 10, "phys_0": 1, "lower_1": 10, "upper_1": 20, "phys_1": 2, "default": -1}
        )
        values = conversion.convert(np.array([5, 10, 11, 20, 21], dtype=np.uint8))
        self.assertEqual(values.tolist(), [1, 2, 2, 2, -1])

    def test_nan_default_with_integer_table_value(self) -> None:
        conversion = from_dict({"lower_0": 10, "upper_0": 20, "phys_0": 42, "default": float("nan")})
        values = conversion.convert(np.array([9, 15], dtype=np.int16))
        self.assertTrue(np.isnan(values[0]))
        self.assertEqual(values[1], 42)


if __name__ == "__main__":
    unittest.main()
