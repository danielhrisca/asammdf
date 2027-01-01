#!/usr/bin/env python
from typing import Any
import unittest

import numpy as np
from numpy.typing import NDArray

from asammdf import Signal
from asammdf.blocks.conversion_utils import from_dict
from asammdf.blocks.utils import MdfException
from asammdf.signal import convert, has_conversion


class TestSignal(unittest.TestCase):
    def test_convert_structure_array_members(self) -> None:
        # each record holds two objects whose state has a value to text conversion
        text = from_dict({"val_0": 0, "text_0": b"Off", "val_1": 1, "text_1": b"On"})
        state = np.dtype(np.uint8, metadata={"conversion": text})
        samples = np.zeros(3, dtype=[("objects", [("state", state)], (2,))])
        samples["objects"]["state"] = [[0, 1], [1, 1], [0, 0]]

        converted = convert(samples)["objects"]

        self.assertEqual(converted.shape, (3, 2))
        self.assertEqual(converted["state"].tolist(), [[b"Off", b"On"], [b"On", b"On"], [b"Off", b"Off"]])
        self.assertTrue(has_conversion(samples.dtype))

    def test_init_empty(self) -> None:
        s = Signal([], [], name="s")
        self.assertEqual(len(s), 0)

    def test_init_errors(self) -> None:
        with self.assertRaises(MdfException):
            Signal([], [1], name="s")
        with self.assertRaises(MdfException):
            Signal([1], [], name="s")
        with self.assertRaises(MdfException):
            Signal([1, 2, 3], [1, 2], name="s")
        with self.assertRaises(MdfException):
            Signal(np.array([]), np.array([1]), name="s")
        with self.assertRaises(MdfException):
            Signal(np.array([1]), np.array([]), name="s")
        with self.assertRaises(MdfException):
            Signal(np.array([1, 2, 3]), np.array([1, 2]), name="s")
        with self.assertRaises(MdfException):
            Signal(np.array([]), np.array([]))

    def test_getitem_integer_index(self) -> None:
        signal = Signal(
            np.arange(1000, 1300),
            np.arange(300.0),
            name="x",
            invalidation_bits=np.arange(300) % 2 == 0,
        )

        for index, position in ((-1, 299), (-300, 0), (2, 2), (np.int64(-1), 299), (np.uint8(255), 255)):
            item = signal[index]
            self.assertEqual(item.samples.tolist(), [1000 + position])
            self.assertEqual(item.timestamps.tolist(), [position])
            self.assertEqual(item.invalidation_bits.tolist(), [position % 2 == 0])

        self.assertEqual(len(signal[300]), 0)

    def test_cut_int(self) -> None:
        s = Signal(np.arange(5), np.arange(5, dtype="<f8"), name="S")

        res = s.cut()
        self.assertTrue(np.array_equal(np.arange(5), res.samples))
        self.assertTrue(np.array_equal(np.arange(5, dtype="<f8"), res.timestamps))

        # stop == None

        res = s.cut(start=-1)
        self.assertTrue(np.array_equal(np.arange(5), res.samples))
        self.assertTrue(np.array_equal(np.arange(5, dtype="<f8"), res.timestamps))

        res = s.cut(start=-1, include_ends=False)
        self.assertTrue(np.array_equal(np.arange(5), res.samples))
        self.assertTrue(np.array_equal(np.arange(5, dtype="<f8"), res.timestamps))

        res = s.cut(start=0)
        self.assertTrue(np.array_equal(np.arange(5), res.samples))
        self.assertTrue(np.array_equal(np.arange(5, dtype="<f8"), res.timestamps))

        res = s.cut(start=0, include_ends=False)
        self.assertTrue(np.array_equal(np.arange(5), res.samples))
        self.assertTrue(np.array_equal(np.arange(5, dtype="<f8"), res.timestamps))

        res = s.cut(start=0.5)
        self.assertTrue(np.array_equal([0, 1, 2, 3, 4], res.samples))
        self.assertTrue(np.array_equal(np.array([0.5, 1, 2, 3, 4], dtype="<f8"), res.timestamps))

        res = s.cut(start=0.5, include_ends=False)
        self.assertTrue(np.array_equal([1, 2, 3, 4], res.samples))
        self.assertTrue(np.array_equal(np.array([1, 2, 3, 4], dtype="<f8"), res.timestamps))

        res = s.cut(start=4)
        self.assertTrue(np.array_equal([4], res.samples))
        self.assertTrue(np.array_equal(np.array([4], dtype="<f8"), res.timestamps))

        res = s.cut(start=4, include_ends=False)
        self.assertTrue(np.array_equal([4], res.samples))
        self.assertTrue(np.array_equal(np.array([4], dtype="<f8"), res.timestamps))

        res = s.cut(start=4.1)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(start=4.1, include_ends=False)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        # start == None

        res = s.cut(stop=-1)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(stop=-1, include_ends=False)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(stop=0)
        self.assertTrue(np.array_equal([0], res.samples))
        self.assertTrue(np.array_equal(np.array([0], dtype="<f8"), res.timestamps))

        res = s.cut(stop=0, include_ends=False)
        self.assertTrue(np.array_equal([0], res.samples))
        self.assertTrue(np.array_equal(np.array([0], dtype="<f8"), res.timestamps))

        res = s.cut(stop=0.5)
        self.assertTrue(np.array_equal([0, 0], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 0.5], dtype="<f8"), res.timestamps))

        res = s.cut(stop=0.5, include_ends=False)
        self.assertTrue(np.array_equal([0], res.samples))
        self.assertTrue(np.array_equal(np.array([0], dtype="<f8"), res.timestamps))

        res = s.cut(stop=4)
        self.assertTrue(np.array_equal([0, 1, 2, 3, 4], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1, 2, 3, 4], dtype="<f8"), res.timestamps))

        res = s.cut(stop=4, include_ends=False)
        self.assertTrue(np.array_equal([0, 1, 2, 3, 4], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1, 2, 3, 4], dtype="<f8"), res.timestamps))

        res = s.cut(stop=4.1)
        self.assertTrue(np.array_equal([0, 1, 2, 3, 4], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1, 2, 3, 4], dtype="<f8"), res.timestamps))

        res = s.cut(stop=4.1, include_ends=False)
        self.assertTrue(np.array_equal([0, 1, 2, 3, 4], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1, 2, 3, 4], dtype="<f8"), res.timestamps))

        # with start and stop

        res = s.cut(start=-2, stop=-1)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=-1, include_ends=False)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=0)
        self.assertTrue(np.array_equal([0], res.samples))
        self.assertTrue(np.array_equal(np.array([0], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=0, include_ends=False)
        self.assertTrue(np.array_equal([0], res.samples))
        self.assertTrue(np.array_equal(np.array([0], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=0.5)
        self.assertTrue(np.array_equal([0, 0], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 0.5], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=0.5, include_ends=False)
        self.assertTrue(np.array_equal([0], res.samples))
        self.assertTrue(np.array_equal(np.array([0], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=1.1)
        self.assertTrue(np.array_equal([0, 1, 1], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1, 1.1], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=1.1, include_ends=False)
        self.assertTrue(np.array_equal([0, 1], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1], dtype="<f8"), res.timestamps))

        res = s.cut(start=0, stop=1)
        self.assertTrue(np.array_equal([0, 1], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1], dtype="<f8"), res.timestamps))

        res = s.cut(start=0, stop=1, include_ends=False)
        self.assertTrue(np.array_equal([0, 1], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1], dtype="<f8"), res.timestamps))

        res = s.cut(start=0.1, stop=3.5)
        self.assertTrue(np.array_equal([0, 1, 2, 3, 3], res.samples))
        self.assertTrue(np.array_equal(np.array([0.1, 1, 2, 3, 3.5], dtype="<f8"), res.timestamps))

        res = s.cut(start=0.1, stop=3.5, include_ends=False)
        self.assertTrue(np.array_equal([1, 2, 3], res.samples))
        self.assertTrue(np.array_equal(np.array([1, 2, 3], dtype="<f8"), res.timestamps))

        res = s.cut(start=1.1, stop=1.9)
        self.assertTrue(np.array_equal([1, 1], res.samples))
        self.assertTrue(np.array_equal(np.array([1.1, 1.9], dtype="<f8"), res.timestamps))

        res = s.cut(start=1.1, stop=1.9, include_ends=False)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(start=3.5, stop=4.5)
        self.assertTrue(np.array_equal([3, 4], res.samples))
        self.assertTrue(np.array_equal(np.array([3.5, 4], dtype="<f8"), res.timestamps))

        res = s.cut(start=3.5, stop=4.5, include_ends=False)
        self.assertTrue(np.array_equal([4], res.samples))
        self.assertTrue(np.array_equal(np.array([4], dtype="<f8"), res.timestamps))

        res = s.cut(start=4, stop=4.5)
        self.assertTrue(np.array_equal([4], res.samples))
        self.assertTrue(np.array_equal(np.array([4], dtype="<f8"), res.timestamps))

        res = s.cut(start=4, stop=4.5, include_ends=False)
        self.assertTrue(np.array_equal([4], res.samples))
        self.assertTrue(np.array_equal(np.array([4], dtype="<f8"), res.timestamps))

        res = s.cut(start=4.1, stop=4.2)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(start=4.1, stop=4.2, include_ends=False)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

    def test_cut_float(self) -> None:
        s = Signal(np.arange(5, dtype="<f4"), np.arange(5, dtype="<f8"), name="S")

        res = s.cut()
        self.assertTrue(np.array_equal(np.arange(5), res.samples))
        self.assertTrue(np.array_equal(np.arange(5, dtype="<f8"), res.timestamps))

        # stop == None

        res = s.cut(start=-1)
        self.assertTrue(np.array_equal(np.arange(5), res.samples))
        self.assertTrue(np.array_equal(np.arange(5, dtype="<f8"), res.timestamps))

        res = s.cut(start=-1, include_ends=False)
        self.assertTrue(np.array_equal(np.arange(5), res.samples))
        self.assertTrue(np.array_equal(np.arange(5, dtype="<f8"), res.timestamps))

        res = s.cut(start=0)
        self.assertTrue(np.array_equal(np.arange(5), res.samples))
        self.assertTrue(np.array_equal(np.arange(5, dtype="<f8"), res.timestamps))

        res = s.cut(start=0, include_ends=False)
        self.assertTrue(np.array_equal(np.arange(5), res.samples))
        self.assertTrue(np.array_equal(np.arange(5, dtype="<f8"), res.timestamps))

        res = s.cut(start=0.5)
        self.assertTrue(np.allclose([0.5, 1, 2, 3, 4], res.samples))
        self.assertTrue(np.array_equal(np.array([0.5, 1, 2, 3, 4], dtype="<f8"), res.timestamps))

        res = s.cut(start=0.5, include_ends=False)
        self.assertTrue(np.array_equal([1, 2, 3, 4], res.samples))
        self.assertTrue(np.array_equal(np.array([1, 2, 3, 4], dtype="<f8"), res.timestamps))

        res = s.cut(start=4)
        self.assertTrue(np.array_equal([4], res.samples))
        self.assertTrue(np.array_equal(np.array([4], dtype="<f8"), res.timestamps))

        res = s.cut(start=4, include_ends=False)
        self.assertTrue(np.array_equal([4], res.samples))
        self.assertTrue(np.array_equal(np.array([4], dtype="<f8"), res.timestamps))

        res = s.cut(start=4.1)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(start=4.1, include_ends=False)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        # start == None

        res = s.cut(stop=-1)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(stop=-1, include_ends=False)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(stop=0)
        self.assertTrue(np.array_equal([0], res.samples))
        self.assertTrue(np.array_equal(np.array([0], dtype="<f8"), res.timestamps))

        res = s.cut(stop=0, include_ends=False)
        self.assertTrue(np.array_equal([0], res.samples))
        self.assertTrue(np.array_equal(np.array([0], dtype="<f8"), res.timestamps))

        res = s.cut(stop=0.5)
        self.assertTrue(np.allclose([0, 0.5], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 0.5], dtype="<f8"), res.timestamps))

        res = s.cut(stop=0.5, include_ends=False)
        self.assertTrue(np.array_equal([0], res.samples))
        self.assertTrue(np.array_equal(np.array([0], dtype="<f8"), res.timestamps))

        res = s.cut(stop=4)
        self.assertTrue(np.array_equal([0, 1, 2, 3, 4], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1, 2, 3, 4], dtype="<f8"), res.timestamps))

        res = s.cut(stop=4, include_ends=False)
        self.assertTrue(np.array_equal([0, 1, 2, 3, 4], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1, 2, 3, 4], dtype="<f8"), res.timestamps))

        res = s.cut(stop=4.1)
        self.assertTrue(np.array_equal([0, 1, 2, 3, 4], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1, 2, 3, 4], dtype="<f8"), res.timestamps))

        res = s.cut(stop=4.1, include_ends=False)
        self.assertTrue(np.array_equal([0, 1, 2, 3, 4], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1, 2, 3, 4], dtype="<f8"), res.timestamps))

        # with start and stop

        res = s.cut(start=-2, stop=-1)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=-1, include_ends=False)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=0)
        self.assertTrue(np.array_equal([0], res.samples))
        self.assertTrue(np.array_equal(np.array([0], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=0, include_ends=False)
        self.assertTrue(np.array_equal([0], res.samples))
        self.assertTrue(np.array_equal(np.array([0], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=0.5)
        self.assertTrue(np.allclose([0, 0.5], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 0.5], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=0.5, include_ends=False)
        self.assertTrue(np.array_equal([0], res.samples))
        self.assertTrue(np.array_equal(np.array([0], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=1.1)
        self.assertTrue(np.allclose([0, 1, 1.1], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1, 1.1], dtype="<f8"), res.timestamps))

        res = s.cut(start=-2, stop=1.1, include_ends=False)
        self.assertTrue(np.array_equal([0, 1], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1], dtype="<f8"), res.timestamps))

        res = s.cut(start=0, stop=1)
        self.assertTrue(np.array_equal([0, 1], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1], dtype="<f8"), res.timestamps))

        res = s.cut(start=0, stop=1, include_ends=False)
        self.assertTrue(np.array_equal([0, 1], res.samples))
        self.assertTrue(np.array_equal(np.array([0, 1], dtype="<f8"), res.timestamps))

        res = s.cut(start=0.1, stop=3.5)
        self.assertTrue(np.allclose([0.1, 1, 2, 3, 3.5], res.samples))
        self.assertTrue(np.allclose(np.array([0.1, 1, 2, 3, 3.5], dtype="<f8"), res.timestamps))

        res = s.cut(start=0.1, stop=3.5, include_ends=False)
        self.assertTrue(np.array_equal([1, 2, 3], res.samples))
        self.assertTrue(np.array_equal(np.array([1, 2, 3], dtype="<f8"), res.timestamps))

        res = s.cut(start=1.1, stop=1.9)
        self.assertTrue(np.allclose([1.1, 1.9], res.samples))
        self.assertTrue(np.allclose(np.array([1.1, 1.9], dtype="<f8"), res.timestamps))

        res = s.cut(start=1.1, stop=1.9, include_ends=False)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(start=3.5, stop=4.5)
        self.assertTrue(np.allclose([3.5, 4], res.samples))
        self.assertTrue(np.allclose(np.array([3.5, 4], dtype="<f8"), res.timestamps))

        res = s.cut(start=3.5, stop=4.5, include_ends=False)
        self.assertTrue(np.array_equal([4], res.samples))
        self.assertTrue(np.array_equal(np.array([4], dtype="<f8"), res.timestamps))

        res = s.cut(start=4, stop=4.5)
        self.assertTrue(np.array_equal([4], res.samples))
        self.assertTrue(np.array_equal(np.array([4], dtype="<f8"), res.timestamps))

        res = s.cut(start=4, stop=4.5, include_ends=False)
        self.assertTrue(np.array_equal([4], res.samples))
        self.assertTrue(np.array_equal(np.array([4], dtype="<f8"), res.timestamps))

        res = s.cut(start=4.1, stop=4.2)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

        res = s.cut(start=4.1, stop=4.2, include_ends=False)
        self.assertTrue(np.array_equal([], res.samples))
        self.assertTrue(np.array_equal(np.array([], dtype="<f8"), res.timestamps))

    def test_interp_index_cache(self) -> None:
        timestamps = np.arange(5, dtype="<f8")
        first = Signal(np.arange(5, dtype="<i4"), timestamps, name="first")
        second = Signal(np.arange(5, dtype="<i4") * 10, timestamps, name="second")
        raster_a = np.array([0.5, 2.5])
        raster_b = np.array([1.5, 3.5])
        cache: dict[tuple[int, int], tuple[Any, Any, NDArray[np.intp]]] = {}
        for sig, raster in ((first, raster_a), (second, raster_a), (second, raster_b)):
            np.testing.assert_array_equal(
                sig.interp(raster, index_cache=cache).samples, sig.interp(raster).samples, strict=True
            )

    def test_linear_interp_invalid_neighbours(self) -> None:
        invalidation_bits = np.array([False, True, False, False])
        new_timestamps = np.array([-1, 0, 0.5, 1, 1.5, 2, 2.5, 3, 4])
        for dtype in ("<f8", "<i4"):
            samples = np.array([0, 1000, 4, 6], dtype=dtype)
            s = Signal(samples, np.arange(4.0), name="S", invalidation_bits=invalidation_bits)
            res = s.interp(new_timestamps, integer_interpolation_mode=1, float_interpolation_mode=1)
            # between 0 and 2 only the valid samples 0 and 4 are used
            self.assertEqual(res.validate().timestamps.tolist(), [-1, 0, 0.5, 2, 2.5, 3, 4])
            self.assertEqual(res.validate().samples.tolist(), [0, 0, 1, 4, 5, 6, 6])

    def test_add(self) -> None:
        s = Signal(np.arange(5, dtype="<f4"), np.arange(5, dtype="<f8"), name="S")

        target = np.arange(0, 10, 2, dtype="<f4")

        res = s + s
        self.assertTrue(np.array_equal(res.samples, target))

        s += s
        res = s
        self.assertTrue(np.array_equal(res.samples, target))

        # + 2
        s = Signal(np.arange(5, dtype="<f4"), np.arange(5, dtype="<f8"), name="S")

        target = np.arange(2, 7, dtype="<f4")

        res = s + 2
        self.assertTrue(np.array_equal(res.samples, target))

        res = 2 + s
        self.assertTrue(np.array_equal(res.samples, target))

        s += 2
        res = s
        self.assertTrue(np.array_equal(res.samples, target))

    def test_sub(self) -> None:
        s = Signal(np.arange(5, dtype="<f4"), np.arange(5, dtype="<f8"), name="S")

        target = np.zeros(5, dtype="<f4")

        res = s - s
        self.assertTrue(np.array_equal(res.samples, target))

        s -= s
        res = s
        self.assertTrue(np.array_equal(res.samples, target))

        # - 2
        s = Signal(np.arange(5, dtype="<f4"), np.arange(5, dtype="<f8"), name="S")

        target = np.arange(-2, 3, dtype="<f4")

        res = s - 2
        self.assertTrue(np.array_equal(res.samples, target))

        res = -(2 - s)
        self.assertTrue(np.array_equal(res.samples, target))

        s -= 2
        res = s
        self.assertTrue(np.array_equal(res.samples, target))

    def test_mul(self) -> None:
        s = Signal(np.arange(5, dtype="<f4"), np.arange(5, dtype="<f8"), name="S")

        target = np.arange(5, dtype="<f4") ** 2

        res = s * s
        self.assertTrue(np.array_equal(res.samples, target))

        s *= s
        res = s
        self.assertTrue(np.array_equal(res.samples, target))

        s = Signal(np.arange(5, dtype="<f4"), np.arange(5, dtype="<f8"), name="S")
        target = np.arange(0, 10, 2, dtype="<f4")

        res = s * 2
        self.assertTrue(np.array_equal(res.samples, target))

        res = 2 * s
        self.assertTrue(np.array_equal(res.samples, target))

        s *= 2
        res = s
        self.assertTrue(np.array_equal(res.samples, target))

    def test_div(self) -> None:
        s = Signal(np.arange(1, 5, dtype="<f4"), np.arange(1, 5, dtype="<f8"), name="S")

        target = np.ones(4, dtype="<f4")

        res = s / s
        self.assertTrue(np.array_equal(res.samples, target))

        s /= s
        res = s
        self.assertTrue(np.array_equal(res.samples, target))

        s = Signal(np.arange(1, 5, dtype="<f4"), np.arange(1, 5, dtype="<f8"), name="S")
        target = np.arange(2, 10, 2, dtype="<f4")

        res = 1 / (0.5 / s)
        self.assertTrue(np.array_equal(res.samples, target))

        s /= 0.5
        res = s
        self.assertTrue(np.array_equal(res.samples, target))

    def test_floordiv(self) -> None:
        s = Signal(np.array([5, 7, 9], dtype="<i4"), np.arange(3, dtype="<f8"), name="S")

        res = s // 2
        self.assertTrue(np.array_equal(res.samples, np.array([2, 3, 4], dtype="<i4")))

        s_inplace = s.copy()
        s_inplace //= 2
        self.assertTrue(np.array_equal(s_inplace.samples, np.array([2, 3, 4], dtype="<i4")))
        self.assertEqual(s_inplace.samples.dtype, np.dtype("<i4"))

        s2 = Signal(np.array([2, 3, 4], dtype="<i4"), np.arange(3, dtype="<f8"), name="S")
        res = 10 // s2
        self.assertTrue(np.array_equal(res.samples, np.array([5, 3, 2], dtype="<i4")))
        self.assertEqual(res.samples.dtype, np.dtype("<i4"))

    def test_pow(self) -> None:
        s = Signal(np.arange(1, 5, dtype="<f4"), np.arange(1, 5, dtype="<f8"), name="S")

        target = np.arange(1, 5, dtype="<f4") ** 3

        res = s**3
        self.assertTrue(np.array_equal(res.samples, target))

    def test_unary_operators_use_physical_values(self) -> None:
        s = Signal(np.array([1, 2], dtype="u1"), np.arange(2.0), name="S", conversion={"a": 0.3, "b": -0.5})
        physical = s.physical().samples

        for result, target in (
            (-s, -physical),
            (abs(s), np.fabs(physical)),
            (round(s, 0), np.around(physical, 0)),
        ):
            self.assertIsNone(result.conversion)
            np.testing.assert_allclose(result.physical().samples, target)


if __name__ == "__main__":
    unittest.main()
