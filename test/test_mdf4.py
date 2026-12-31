#!/usr/bin/env python
from collections.abc import Callable, Iterator
import csv
from datetime import timedelta
import importlib.util
from io import BytesIO
import os
from pathlib import Path
import struct
import tempfile
import tracemalloc
from typing import Any, cast
import unittest
from unittest.mock import patch

import numpy as np
from pandas import DataFrame

from asammdf import MDF, Signal
from asammdf.blocks import cutils
from asammdf.blocks import v4_blocks as v4b
from asammdf.blocks import v4_constants as v4c
from asammdf.blocks.conversion_utils import from_dict
from asammdf.blocks.mdf_v4 import MDF4
from asammdf.blocks.source_utils import Source
from asammdf.blocks.utils import get_fmt_v4, MdfException
from asammdf.blocks.v4_blocks import EventBlock, TextBlock
from asammdf.signal import InvalidationArray

CHANNEL_LEN = 100000


class TestMDF4(unittest.TestCase):
    tempdir: tempfile.TemporaryDirectory[str]

    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory()

    def test_save_without_adding_file_history(self) -> None:
        directory = Path(self.tempdir.name)
        with MDF(version="4.10") as mdf:
            mdf.append(Signal(np.array([42]), np.array([0.0]), name="value"))
            path = mdf.save(directory / "created.mf4", add_history_block=False)

        with MDF(path) as mdf:
            self.assertEqual(len(mdf.file_history), 1)
            created = mdf.file_history[0]
            self.assertIn("<TX>created</TX>", created.comment)
            copy = mdf.save(directory / "copy.mf4", add_history_block=False)

        with MDF(copy) as mdf:
            self.assertEqual(len(mdf.file_history), 1)
            self.assertEqual(mdf.file_history[0].comment, created.comment)
            self.assertEqual(mdf.file_history[0].abs_time, created.abs_time)
            np.testing.assert_array_equal(mdf.get("value").samples, [42])

    def test_invalidation_channel_flags(self) -> None:
        timestamps = np.arange(5, dtype=np.float64)
        invalid = np.array([False, True, False, True, False])
        signals = [
            Signal(np.arange(5, dtype=np.int16), timestamps, name="masked", invalidation_bits=invalid),
            Signal(np.arange(5, dtype=np.int16) + 10, timestamps, name="plain"),
        ]
        with MDF(version="4.10") as mdf:
            mdf.append(signals, common_timebase=True)
            path = mdf.save(Path(self.tempdir.name) / "invalidation_flags.mf4", overwrite=True)

        # Exercise the large-file path without creating a 200 MiB fixture.
        with (
            MDF(path) as mdf,
            patch("asammdf.blocks.mdf_v4.validate_blocks", return_value=True),
            patch("asammdf.mdf.validate_blocks", return_value=True),
        ):
            for expected in signals:
                for validate in (False, True):
                    signal = mdf.get(expected.name, raw=True, ignore_invalidation_bits=True)
                    actual = [
                        signal.validate() if validate else signal,
                        mdf.select([expected.name], raw=True, validate=validate)[0],
                    ]
                    keep = ~invalid if validate and expected.name == "masked" else slice(None)
                    for signal in actual:
                        np.testing.assert_array_equal(signal.samples, expected.samples[keep], strict=True)
                        np.testing.assert_array_equal(signal.timestamps, timestamps[keep], strict=True)
                        if validate or expected.name == "plain":
                            self.assertIsNone(signal.invalidation_bits)
                        else:
                            np.testing.assert_array_equal(signal.invalidation_bits, invalid, strict=True)

    def test_partial_get_skips_unrelated_blocks(self) -> None:
        inspected: list[Any] = []

        class Blocks(list[Any]):
            def __iter__(self) -> Iterator[Any]:
                for item in super().__iter__():
                    inspected.append(item)
                    yield item

            def __getitem__(self, index: Any) -> Any:
                item = super().__getitem__(index)
                inspected.append(item)
                return item

        samples = np.arange(100, dtype=np.float64)
        timestamps = samples * 0.25
        with MDF(version="4.10") as out:
            out.append(Signal(samples, timestamps, name="value"))
            out.configure(write_fragment_size=128)  # eight records per block
            path = out.save(Path(self.tempdir.name) / "indexed.mf4", overwrite=True)

        with MDF(path) as mdf:
            group = mdf.groups[0]
            group.data_blocks = Blocks(group.data_blocks)
            self.assertEqual(len(group.data_blocks), 13)
            mdf.get("value", record_offset=12, record_count=3)
            for start, count in ((88, 8), (87, 4), (97, 8), (100, 1), (102, 3)):
                with self.subTest(start=start, count=count):
                    inspected.clear()
                    result = mdf.get("value", record_offset=start, record_count=count)
                    np.testing.assert_array_equal(result.samples, samples[start : start + count], strict=True)
                    np.testing.assert_array_equal(result.timestamps, timestamps[start : start + count], strict=True)
                    self.assertLessEqual(len(inspected), 2)
            self.assertEqual(mdf._mdf._disk_cache.size, 0)
            np.testing.assert_array_equal(mdf.get("value").samples, samples, strict=True)

    def test_partial_get_native_blocks(self) -> None:
        samples = np.arange(100, dtype=np.float64)
        timestamps = samples * 0.25
        for compression in (0, 1, 2):
            with MDF(version="4.10") as out:
                out.append(Signal(samples, timestamps, name="value"))
                out.configure(write_fragment_size=128)
                path = out.save(Path(self.tempdir.name) / "native_window.mf4", compression=compression, overwrite=True)

            with (
                MDF(path) as mdf,
                patch("asammdf.blocks.mdf_v4.validate_blocks", return_value=True),
                patch(
                    "asammdf.blocks.mdf_v4.get_channel_raw_bytes_complete",
                    wraps=cutils.get_channel_raw_bytes_complete,
                ) as read,
            ):
                for start, count, cycles in ((0, 3, 8), (88, 8, 8), (87, 4, 16), (97, 8, 4)):
                    with self.subTest(compression=compression, start=start, count=count):
                        result = mdf.get("value", record_offset=start, record_count=count)
                        np.testing.assert_array_equal(result.samples, samples[start : start + count], strict=True)
                        np.testing.assert_array_equal(result.timestamps, timestamps[start : start + count], strict=True)
                        self.assertEqual(read.call_args.args[3], cycles)
                        values, _ = mdf.get("value", record_offset=start, record_count=count, samples_only=True)
                        np.testing.assert_array_equal(values, result.samples, strict=True)
                        self.assertEqual(read.call_args.args[3], cycles)
                tail = mdf.get("value", record_offset=97)
                np.testing.assert_array_equal(tail.samples, samples[97:], strict=True)
                self.assertEqual(read.call_args.args[3], 4)
                np.testing.assert_array_equal(mdf.get("value").samples, samples, strict=True)

    def test_partial_get_native_mask_outside_window(self) -> None:
        samples = np.arange(32, dtype=np.float64)
        invalid = samples == 30
        with MDF(version="4.10") as out:
            out.append(Signal(samples, samples, name="masked", invalidation_bits=invalid))
            out.configure(write_fragment_size=136)
            path = out.save(Path(self.tempdir.name) / "native_mask.mf4", overwrite=True)

        with MDF(path) as mdf, patch("asammdf.blocks.mdf_v4.validate_blocks", return_value=True):
            result = mdf.get("masked", record_offset=1, record_count=2, ignore_invalidation_bits=True)
            np.testing.assert_array_equal(result.invalidation_bits, invalid[1:3], strict=True)
            np.testing.assert_array_equal(result.samples, samples[1:3], strict=True)

    def test_partial_get_after_extending_and_shortening(self) -> None:
        samples = np.arange(24, dtype=np.float64)
        with MDF(version="4.10") as mdf:
            mdf.append(Signal(samples[:8], samples[:8], name="value"))
            for start in (8, 16):
                part = samples[start : start + 8]
                mdf.extend(0, [(part, None), (part, None)])
                values = mdf.get("value", record_offset=start + 2, record_count=4)
                np.testing.assert_array_equal(values.samples, part[2:6], strict=True)

            mdf.groups[0].adjust_cycles(12)  # type: ignore[no-untyped-call]
            values = mdf.get("value", record_offset=11, record_count=6)
            np.testing.assert_array_equal(values.samples, samples[11:12], strict=True)

    def test_partial_get_numpy_indices(self) -> None:
        # The file address can exceed the range of the index dtype even when
        # the requested record numbers and byte counts fit in it.
        samples = np.arange(5000, dtype=np.float64)
        with MDF(version="4.10") as out:
            out.append(Signal(samples, samples, name="value"))
            path = out.save(Path(self.tempdir.name) / "numpy_indices.mf4", overwrite=True)

        with MDF(path) as mdf:
            group = mdf.groups[0]
            record_size = 2 * samples.itemsize  # float64 timestamps and values
            near_limit = (65536 - group.data_blocks[0].address) // record_size - 3
            for start, count in (
                (cast(int, np.uint8(1)), 2),
                (1, cast(int, np.uint8(2))),
                (near_limit, cast(int, np.uint16(500))),
            ):
                with self.subTest(start=repr(start), count=repr(count)):
                    expected = samples[int(start) : int(start) + int(count)]
                    signal = mdf.get("value", record_offset=start, record_count=count)
                    np.testing.assert_array_equal(signal.samples, expected, strict=True)
                    np.testing.assert_array_equal(signal.timestamps, expected, strict=True)
                    master = mdf.get_master(0, record_offset=start, record_count=count)
                    np.testing.assert_array_equal(master, expected, strict=True)
                    selected = mdf.select(["value"], record_offset=start, record_count=count)
                    np.testing.assert_array_equal(selected[0].samples, expected, strict=True)

    def test_large_group_options(self) -> None:
        timestamps = np.arange(10, dtype=np.float64)
        invalid = timestamps % 3 == 0
        signals = [
            Signal(np.arange(10, dtype=np.int16), timestamps, name="sig", invalidation_bits=invalid),
            Signal(np.arange(10, dtype=np.uint8) % 2, timestamps, name="bit", bit_count=1),
        ]
        with MDF(version="4.10") as mdf:
            mdf.append(signals, common_timebase=True)
            path = mdf.save(Path(self.tempdir.name) / "large_group_options.mf4", overwrite=True)

        options: list[dict[str, Any]] = [
            {},
            {"samples_only": True},
            {"samples_only": True, "record_offset": 2, "record_count": 5},
            {"record_offset": 2, "record_count": 5},
            {"record_offset": 2, "record_count": 5, "ignore_invalidation_bits": True},
            {"raster": 2.0},
        ]
        for flag in (False, True):
            with MDF(path, ignore_invalidation_bits=flag) as mdf:  # type: ignore[call-arg]
                mdf.configure(single_bit_uint_as_bool=flag)
                for name in ("sig", "bit"):
                    for kwargs in options:
                        with self.subTest(name=name, options=flag, get=kwargs):
                            expected = mdf.get(name, **kwargs)
                            # the reader for groups of 200 MiB and more
                            with patch("asammdf.blocks.mdf_v4.validate_blocks", return_value=True):
                                actual = mdf.get(name, **kwargs)
                            if isinstance(expected, Signal):
                                expected = expected.samples, expected.timestamps, expected.invalidation_bits
                                actual = actual.samples, actual.timestamps, actual.invalidation_bits
                            for value, reference in zip(actual, expected, strict=True):
                                if reference is None:
                                    self.assertIsNone(value)
                                else:
                                    np.testing.assert_array_equal(value, reference, strict=True)
                expected = mdf.select(["sig", "bit"])
                with patch("asammdf.mdf.validate_blocks", return_value=True):
                    actual = mdf.select(["sig", "bit"])
                for signal, reference in zip(actual, expected, strict=True):
                    np.testing.assert_array_equal(signal.samples, reference.samples, strict=True)
                    self.assertEqual(signal.invalidation_bits is None, reference.invalidation_bits is None)

    def test_large_group_relative_path_float32_master(self) -> None:
        timestamps = np.arange(10, dtype=np.float32)
        with MDF(version="4.10") as mdf:
            mdf.append([Signal(np.arange(10, dtype=np.int16), timestamps, name="sig")])
            mdf.save(Path(self.tempdir.name) / "relative.mf4", overwrite=True)

        cwd = os.getcwd()
        os.chdir(self.tempdir.name)
        try:
            mdf = MDF("relative.mf4")
        finally:
            os.chdir(cwd)
        with mdf:
            expected = [mdf.get("sig"), *mdf.select(["sig"])]
            # the reader for groups of 200 MiB and more opens the file again by name
            with (
                patch("asammdf.blocks.mdf_v4.validate_blocks", return_value=True),
                patch("asammdf.mdf.validate_blocks", return_value=True),
            ):
                actual = [mdf.get("sig"), *mdf.select(["sig"])]
        for signal, reference in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(signal.samples, reference.samples, strict=True)
            np.testing.assert_array_equal(signal.timestamps, reference.timestamps, strict=True)

    def test_all_values_invalid_flag(self) -> None:
        timestamps = np.arange(5, dtype=np.float64)
        samples = np.arange(5, dtype=np.int16)
        masked = np.array([False, True, False, True, False])
        for with_invalidation_bytes in (True, False):
            signals = [Signal(samples, timestamps, name="flagged")]
            if with_invalidation_bytes:
                signals.append(Signal(samples, timestamps, name="masked", invalidation_bits=masked))
            with MDF(version="4.10") as mdf:
                mdf.append(signals, common_timebase=True)
                path = mdf.save(Path(self.tempdir.name) / "all_values_invalid.mf4", overwrite=True)
            with MDF(path) as mdf:
                address = next(ch.address for ch in mdf.groups[0].channels if ch.name == "flagged")

            # set cn_flags to bit 0 only and leave cn_inval_bit_pos unused
            data = bytearray(path.read_bytes())
            links_nr = struct.unpack_from("<Q", data, address + 16)[0]
            struct.pack_into("<2I", data, address + 24 + 8 * links_nr + 12, v4c.FLAG_CN_ALL_INVALID, 0xFFFFFFFF)
            path.write_bytes(data)

            for large_file in (False, True):
                with (
                    self.subTest(with_invalidation_bytes=with_invalidation_bytes, large_file=large_file),
                    MDF(path) as mdf,
                    patch("asammdf.blocks.mdf_v4.validate_blocks", return_value=large_file),
                    patch("asammdf.mdf.validate_blocks", return_value=large_file),
                ):
                    self.assertEqual(len(mdf.get("flagged")), 0)
                    for signal in mdf.get("flagged", ignore_invalidation_bits=True), mdf.select(["flagged"])[0]:
                        np.testing.assert_array_equal(signal.samples, samples, strict=True)
                        np.testing.assert_array_equal(signal.invalidation_bits, np.ones(5, dtype=bool), strict=True)
                    if with_invalidation_bytes:
                        signal = mdf.get("masked", ignore_invalidation_bits=True)
                        np.testing.assert_array_equal(signal.invalidation_bits, masked, strict=True)
                    with MDF(path, ignore_invalidation_bits=True) as unmasked:  # type: ignore[call-arg]
                        self.assertEqual(len(unmasked.get("flagged")), 5)
                        self.assertEqual(len(unmasked.select(["flagged"], validate=True)[0]), 5)

    def test_virtual_channels_large_group(self) -> None:
        timestamps = np.arange(5) * 0.001
        values = np.arange(5, dtype=np.float32)
        with MDF(version="4.10") as mdf:
            mdf.append(
                Signal(
                    values,
                    timestamps,
                    name="value",
                    flags=Signal.Flags.virtual_master,
                    virtual_master_conversion={"a": 0.001, "b": 0.0},
                )
            )
            mdf.append(Signal(np.arange(5, dtype=np.uint64), timestamps, name="bus", flags=Signal.Flags.virtual))
            path = mdf.save(Path(self.tempdir.name) / "virtual_channels.mf4", overwrite=True)

        with MDF(path) as mdf:
            expected = [mdf.get("value"), mdf.get("bus")]
            # the reader for groups of 200 MiB and more
            with (
                patch("asammdf.blocks.mdf_v4.validate_blocks", return_value=True),
                patch("asammdf.mdf.validate_blocks", return_value=True),
            ):
                for reference in expected:
                    for signal in mdf.get(reference.name), mdf.select([reference.name])[0]:
                        np.testing.assert_array_equal(signal.samples, reference.samples, strict=True)
                        np.testing.assert_array_equal(signal.timestamps, reference.timestamps, strict=True)

    def test_invalidation_bit_outside_invalidation_bytes(self) -> None:
        timestamps = np.arange(5, dtype=np.float64)
        samples = np.arange(5, dtype=np.int16)
        invalid = np.array([False, True, False, True, False])
        with MDF(version="4.10") as mdf:
            mdf.append(Signal(samples, timestamps, name="masked", invalidation_bits=invalid))
            path = mdf.save(Path(self.tempdir.name) / "invalidation_bit_outside.mf4", overwrite=True)
        with MDF(path) as mdf:
            address = next(ch.address for ch in mdf.groups[0].channels if ch.name == "masked")

        # point cn_inval_bit_pos past the single invalidation byte of the record
        data = bytearray(path.read_bytes())
        links_nr = struct.unpack_from("<Q", data, address + 16)[0]
        struct.pack_into("<I", data, address + 24 + 8 * links_nr + 16, 0xFFFF0004)
        path.write_bytes(data)

        for large_file in (False, True):
            with (
                self.subTest(large_file=large_file),
                MDF(path) as mdf,
                patch("asammdf.blocks.mdf_v4.validate_blocks", return_value=large_file),
                patch("asammdf.mdf.validate_blocks", return_value=large_file),
                self.assertLogs("asammdf", "WARNING") as logs,
            ):
                for signal in mdf.get("masked"), mdf.select(["masked"], validate=True)[0]:
                    np.testing.assert_array_equal(signal.samples, samples, strict=True)
                    np.testing.assert_array_equal(signal.timestamps, timestamps, strict=True)
            self.assertIn("Invalidation bit position 4294901764 is outside", logs.output[0])

    def test_invalidation_buffers_are_released(self) -> None:
        cycles = 100_000
        timestamps = np.arange(cycles, dtype=np.float64)
        some_invalid = np.zeros(cycles, dtype=bool)
        some_invalid[::2] = True
        for invalid in (some_invalid, np.zeros(cycles, dtype=bool)):
            with self.subTest(any_invalid=invalid.any()):
                self.check_invalidation_buffers_are_released(cycles, timestamps, invalid)

    def check_invalidation_buffers_are_released(self, cycles, timestamps, invalid) -> None:
        with MDF(version="4.10") as mdf:
            mdf.append([Signal(np.arange(cycles, dtype=np.int16), timestamps, name="sig", invalidation_bits=invalid)])
            path = mdf.save(Path(self.tempdir.name) / "invalidation_buffer.mf4", overwrite=True)

        # Exercise the large-file path without creating a 200 MiB fixture.
        with (
            MDF(path) as mdf,
            patch("asammdf.blocks.mdf_v4.validate_blocks", return_value=True),
            patch("asammdf.mdf.validate_blocks", return_value=True),
        ):
            mdf.get("sig")
            tracemalloc.start()
            try:
                before = tracemalloc.get_traced_memory()[0]
                for _ in range(10):
                    mdf.get("sig")
                grown = tracemalloc.get_traced_memory()[0] - before
            finally:
                tracemalloc.stop()
        self.assertLess(grown, 5 * cycles)

    def test_concatenate_invalidation_bits(self) -> None:
        timestamps = np.arange(10, dtype=np.float64)
        invalid = timestamps == 3
        # each pair gives the channels with an invalid sample in the first and in the second file
        for case, (first, second) in enumerate((({0}, {1}), ({0}, set()), ({0}, set(range(9))), (set(), {1}))):
            with self.subTest(first=first, second=second):
                paths = []
                for part, invalid_channels in enumerate((first, second)):
                    signals = [
                        Signal(
                            timestamps, timestamps, name=f"sig{i}", invalidation_bits=invalid & (i in invalid_channels)
                        )
                        for i in range(9)
                    ]
                    with MDF(version="4.10") as mdf:
                        mdf.append(signals, common_timebase=True)
                        paths.append(
                            mdf.save(Path(self.tempdir.name) / f"concatenate_{case}_{part}.mf4", overwrite=True)
                        )

                with MDF.concatenate(paths) as mdf:
                    for i in range(9):
                        bits = mdf.get(f"sig{i}", raw=True, ignore_invalidation_bits=True).invalidation_bits
                        expected = np.concatenate((invalid & (i in first), invalid & (i in second)))
                        np.testing.assert_array_equal(
                            np.zeros_like(expected) if bits is None else bits, expected, strict=True
                        )

    def test_concatenate_shared_invalidation_bit(self) -> None:
        timestamps = np.arange(10, dtype=np.float64)
        # both channels share one bit in the first file, only the first channel has a bit in the second file
        shared = InvalidationArray(timestamps == 3, (0, 0))
        paths = []
        for part, masks in enumerate(((shared, shared), (timestamps == 6, None))):
            signals = [
                Signal(timestamps, timestamps, name=f"sig{i}", invalidation_bits=mask) for i, mask in enumerate(masks)
            ]
            with MDF(version="4.10") as mdf:
                mdf.append(signals, common_timebase=True)
                paths.append(mdf.save(Path(self.tempdir.name) / f"concatenate_shared_{part}.mf4", overwrite=True))

        with MDF.concatenate(paths) as mdf:
            bits = mdf.get("sig0", raw=True, ignore_invalidation_bits=True).invalidation_bits
        np.testing.assert_array_equal(np.flatnonzero(bits), [3, 16])

    def test_measurement(self) -> None:
        self.assertTrue(MDF4)

    def test_export_csv_defaults(self) -> None:
        path = Path(self.tempdir.name) / "export.csv"
        with MDF(version="4.10") as mdf:
            mdf.append(Signal(np.array([7.0, 9.0]), [0.0, 1.0], name='sig,"a"'))
            mdf.export("csv", filename=path, single_time_base=True)

        with open(path, newline="") as csv_file:
            rows = list(csv.reader(csv_file))
        self.assertEqual(rows[0][-1], 'sig,"a"')
        self.assertEqual([float(row[-1]) for row in rows[1:]], [7.0, 9.0])

    def test_export_csv_text(self) -> None:
        timestamps = np.arange(3, dtype=np.float64)
        gear = {"val_0": 0, "text_0": "Park", "val_1": 1, "text_1": "Drive", "default_addr": "Fault"}
        state = np.array([b"ok", b"", "Grün".encode("latin-1")])
        labels = ["5 Ω", "温度", ""]
        label = np.array([text.encode("utf-8") for text in labels])
        with MDF(version="4.10") as mdf:
            mdf.append(
                [
                    Signal(np.array([0, 1, 5], dtype=np.uint8), timestamps, name="gear", conversion=gear),
                    Signal(state, timestamps, name="state", encoding="latin-1"),
                    Signal(label, timestamps, name="label", encoding="utf-8"),
                ]
            )
            for single_time_base in (True, False):
                with self.subTest(single_time_base=single_time_base):
                    path = Path(self.tempdir.name) / f"text_{single_time_base}.csv"
                    mdf.export("csv", filename=path, single_time_base=single_time_base)
                    path = next(path.parent.glob(f"{path.stem}*.csv"))

                    with open(path, newline="") as csv_file:
                        rows = list(csv.DictReader(csv_file))
                        encoding = csv_file.encoding
                    self.assertEqual([row["gear"] for row in rows], ["Park", "Drive", "Fault"])
                    # the CSV uses the system encoding and replaces what it cannot represent
                    for name, texts in (("state", ["ok", "", "Grün"]), ("label", labels)):
                        expected = [text.encode(encoding, "replace").decode(encoding) for text in texts]
                        self.assertEqual([row[name] for row in rows], expected)

    def test_export_csv_xml_group_comment(self) -> None:
        # the CSV of a group is named after the text of its XML comment, not the whole XML
        properties = "".join(f'<e name="property_{i}">{"x" * 20}</e>' for i in range(10))
        comment = f"<CGcomment><TX>raster 10 ms</TX><common_properties>{properties}</common_properties></CGcomment>"
        path = Path(self.tempdir.name) / "xml_comment.csv"
        with MDF(version="4.10") as mdf:
            mdf.append(Signal(np.array([7.0, 9.0]), [0.0, 1.0], name="sig"), comment=comment)
            mdf.export("csv", filename=path)

        self.assertTrue(path.with_name("xml_comment.ChannelGroup_0_raster_10_ms.csv").exists())

    def test_array_elements_in_group_exports(self) -> None:
        # the reader adds the elements of an array as channels of their own
        samples = np.zeros(2, dtype=[("arr", "<u2", (2,))])
        samples["arr"] = [[1, 2], [3, 4]]
        path = Path(self.tempdir.name) / "array_elements.mf4"
        with MDF(version="4.10") as mdf:
            mdf.append(Signal(samples, [0.0, 1.0], name="arr", unit="V"))
            mdf.save(path, overwrite=True)

        with MDF(path) as mdf:
            self.assertEqual([signal.name for signal in mdf.iter_channels()], ["arr", "arr[0]", "arr[1]"])
            for single_time_base in (True, False):
                with self.subTest(single_time_base=single_time_base):
                    csv_path = path.with_name(f"array_elements_{single_time_base}.csv")
                    mdf.export("csv", filename=csv_path, single_time_base=single_time_base, add_units=True)
                    csv_path = next(csv_path.parent.glob(f"{csv_path.stem}*.csv"))
                    with open(csv_path, newline="") as csv_file:
                        rows = list(csv.reader(csv_file))
                    self.assertEqual(rows[0], ["timestamps", "arr", "arr[0]", "arr[1]"])
                    self.assertEqual(rows[1:3], [["s", "V", "V", "V"], ["0.0", "[1 2]", "1", "2"]])

    def test_export_csv_units_with_structure(self) -> None:
        frame = np.array([(1, 10), (2, 20)], dtype=[("a", "u1"), ("b", "u1")])
        t = [0.0, 1.0]
        path = Path(self.tempdir.name) / "structure_units.csv"
        with MDF(version="4.10") as mdf:
            speed = Signal(np.array([5, 6], dtype="u1"), t, name="speed", unit="km/h")
            mdf.append([Signal(frame, t, name="frame"), speed])
            for single_time_base in (True, False):
                with self.subTest(single_time_base=single_time_base):
                    csv_path = path.with_name(f"structure_units_{single_time_base}.csv")
                    mdf.export("csv", filename=csv_path, single_time_base=single_time_base, add_units=True)
                    with open(next(path.parent.glob(f"{csv_path.stem}*.csv")), newline="") as csv_file:
                        units, first = list(csv.DictReader(csv_file))[:2]
                    self.assertEqual((units["timestamps"], units["frame.a"], units["speed"]), ("s", "", "km/h"))
                    self.assertEqual((first["frame.a"], first["frame.b"], first["speed"]), ("1", "10", "5"))

    @unittest.skipIf(
        importlib.util.find_spec("scipy") is None or importlib.util.find_spec("h5py") is None,
        "scipy or h5py is not installed",
    )
    def test_member_names_in_group_exports(self) -> None:
        import h5py
        from scipy.io import loadmat

        # members and elements get a free name, the master, the primary channels and their fields keep theirs
        frame = np.array(
            [(1, 11, 7, (21,)), (2, 12, 8, (22,))],
            dtype=[("ecu/time", "u1"), ("frame.a", "u1"), ("curve_0_", "u1"), ("panel", [("level", "u1")])],
        )
        curve = np.array([([0, 1],), ([2, 3],)], dtype=[("curve", "u1", (2,))])
        t = [0.0, 1.0]
        path = Path(self.tempdir.name) / "member_names.mf4"
        with MDF(version="4.10") as mdf:
            mdf.append(
                [
                    Signal(frame, t, name="frame", master_metadata=("ecu_time", 1)),
                    Signal(np.array([100, 101], dtype="u1"), t, name="frame_a"),
                    Signal(curve, t, name="curve"),
                    Signal(np.array([30, 31], dtype="u1"), t, name="level"),
                ]
            )
            ecu = np.array([(1,), (2,)], dtype=[("ecu", "u1")])
            mdf.append(Signal(ecu, t, name="status", master_metadata=("ecu/time", 1)))
            ecu = np.array([(3,), (4,)], dtype=[("ecu/time", "u1")])
            mdf.append(
                [
                    Signal(ecu, t, name="status", master_metadata=("ecu_time_0", 1)),
                    Signal(np.array([5, 6], dtype="u1"), t, name="ecu_time"),
                ]
            )
            long = "s_" + "x" * 54  # MATLAB keeps 63 characters of a name
            fields = np.array([(1, 11), (2, 12)], dtype=[(long[2:], "u1"), (long + "_0", "u1")])
            mdf.append([Signal(fields, t, name="s"), Signal(np.array([100, 101], dtype="u1"), t, name=long)])
            mdf.save(path, overwrite=True)

        with MDF(path) as mdf:
            mdf.export("mat", filename=path.with_name("member_names_mat.mat"), single_time_base=False)
            mat = loadmat(next(path.parent.glob("member_names_mat*.mat")))
            names = {"DG0_frame_a": [100, 101], "DG0_curve_0_": [7, 8], "DG0_curve_0__1": [0, 2]}
            names |= {"DG0_level": [30, 31], "DG0_frame_panel_level": [21, 22]}
            names |= {f"DG3_{long}": [100, 101], f"DG3_{long}__1": [1, 2]}
            for name, values in names.items():
                self.assertEqual(mat[name].ravel().tolist(), values, name)
            self.assertNotIn("DG0_level_1", mat)
            self.assertLessEqual(max(map(len, mat)), 63)

            hdf_path = path.with_name("member_names_hdf.hdf")
            mdf.export("hdf5", filename=hdf_path, single_time_base=False, use_display_names=False)
            with h5py.File(hdf_path) as hdf:
                names = {"ChannelGroup_0/ecu_time": [0.0, 1.0], "ChannelGroup_0/ecu_time_1": [1, 2]}
                names |= {"ChannelGroup_1/ecu/time": [0.0, 1.0], "ChannelGroup_1/ecu_1": [1, 2]}
                names |= {"ChannelGroup_2/ecu_time": [5, 6], "ChannelGroup_2/ecu_time_0_1": [3, 4]}
                for name, values in names.items():
                    self.assertEqual(hdf[name][()].tolist(), values, name)

    @unittest.skipIf(importlib.util.find_spec("pyarrow") is None, "pyarrow is not installed")
    def test_export_parquet_text_and_arrays(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        timestamps = np.arange(2, dtype=np.float64)
        gear = {"val_0": 0, "text_0": "Park", "default_addr": "Fault"}
        counts = np.array([([1, -2],), ([3, 4],)], dtype=[("counts", "<i2", (2,))])
        maps = np.zeros(2, dtype=[("map", "<f8", (2, 2))])
        with MDF(version="4.10") as mdf:
            mdf.append(
                [
                    Signal(np.array([0, 5], dtype=np.uint8), timestamps, name="gear", conversion=gear),
                    Signal(np.array([[1, 2], [3, 4]], dtype=np.uint8), timestamps, name="data_bytes"),
                    Signal(np.array([True, False]), timestamps, name="flag"),
                    Signal(counts, timestamps, name="counts"),
                    Signal(maps, timestamps, name="map"),
                    Signal(np.array([1j, 2j], dtype=np.complex64), timestamps, name="phase"),
                ]
            )
            path = Path(self.tempdir.name) / "export.parquet"
            mdf.export("parquet", filename=path)

        table = pq.read_table(path)
        # pyarrow cannot write the 2D map values and complex numbers
        self.assertEqual(table.column("gear").to_pylist(), [b"Park", b"Fault"])
        self.assertEqual(table.column("data_bytes").to_pylist(), [bytes([1, 2]), bytes([3, 4])])
        self.assertEqual(table.schema.field("flag").type, pa.bool_())
        self.assertEqual(table.column("flag").to_pylist(), [True, False])
        self.assertEqual(table.column("counts").to_pylist(), [[1, -2], [3, 4]])

    @unittest.skipIf(importlib.util.find_spec("h5py") is None, "h5py is not installed")
    def test_export_hdf5_single_time_base_text_and_arrays(self) -> None:
        import h5py

        timestamps = np.array([1.0, 2.0])
        gear = {"val_0": 0, "text_0": "Park", "default_addr": "Fault"}
        maps = np.rec.fromarrays([np.arange(12.0).reshape(2, 2, 3)], dtype=[("map", "<f8", (2, 3))])
        with MDF(version="4.10") as mdf:
            mdf.append(
                [
                    Signal(np.array([0, 5], dtype=np.uint8), timestamps, name="gear", conversion=gear),
                    Signal(np.array([b"ok", "Grün".encode()]), timestamps, name="state", encoding="utf-8"),
                    Signal(maps, timestamps, name="map"),
                ]
            )
            path = Path(self.tempdir.name) / "export.hdf"
            mdf.export("hdf5", filename=path, single_time_base=True, time_from_zero=False)

        with h5py.File(path, "r") as hdf:
            group = hdf[str(path)]
            self.assertEqual(group["gear"][()].tolist(), [b"Park", b"Fault"])
            self.assertEqual(group["state"][()].tolist(), [b"ok", "Grün".encode()])
            np.testing.assert_array_equal(group["map"][()], maps["map"], strict=True)

    def test_extend_canopen(self) -> None:
        dates = np.array(
            [
                (1000, 10, 8, 1, 1, 26, 0, 4),
                (2000, 20, 9, 2, 6, 26, 1, 5),
                (3000, 30, 10, 3, 11, 26, 1, 6),
                (4000, 40, 11, 4, 12, 26, 0, 7),
            ],
            dtype=[
                ("ms", "<u2"),
                ("min", "u1"),
                ("hour", "u1"),
                ("day", "u1"),
                ("month", "u1"),
                ("year", "u1"),
                ("summer_time", "u1"),
                ("day_of_week", "u1"),
            ],
        )
        times = np.array(
            [(1000, 17000), (2000, 17001), (3000, 17002), (4000, 17003)], dtype=[("ms", "<u4"), ("days", "<u2")]
        )
        counter = np.arange(4, dtype=np.int16)
        timestamps = np.arange(4, dtype=np.float64)

        for version, column in (("4.00", False), ("4.10", False), ("4.20", False), ("4.20", True)):
            for stride in (1, 2):
                with self.subTest(version=version, column=column, stride=stride):
                    arrays = [np.repeat(values, stride)[::stride] for values in (timestamps, dates, times, counter)]
                    originals = [values.copy() for values in arrays]
                    if stride == 2:
                        self.assertTrue(all(not values.flags["C_CONTIGUOUS"] for values in arrays))

                    # Column storage is enabled when opening an existing 4.20 file.
                    with MDF(version=version) as mdf:
                        mdf.append(Signal(counter, timestamps, name="reference"))
                        seed = mdf.save(Path(self.tempdir.name) / "canopen_seed.mf4", overwrite=True)

                    names = ("canopen_date", "canopen_time", "counter")
                    with MDF(seed, columnar_storage=column) as mdf:  # type: ignore[call-arg]
                        signals = [
                            Signal(values[:2], arrays[0][:2], name=name)
                            for name, values in zip(names, arrays[1:], strict=True)
                        ]
                        group = mdf.append(signals, common_timebase=True)
                        mdf.extend(group, [(values[2:], None) for values in arrays])
                        for name, expected in zip(names, (dates, times, counter), strict=True):
                            actual = mdf.get(name)
                            np.testing.assert_array_equal(actual.samples, expected, strict=True)
                            np.testing.assert_array_equal(actual.timestamps, timestamps)
                        saved = mdf.save(Path(self.tempdir.name) / "canopen_extended.mf4", overwrite=True)

                    with MDF(saved) as mdf:
                        for name, expected in zip(names, (dates, times, counter), strict=True):
                            actual = mdf.get(name)
                            np.testing.assert_array_equal(actual.samples, expected, strict=True)
                            np.testing.assert_array_equal(actual.timestamps, timestamps)
                        np.testing.assert_array_equal(mdf.get("reference").samples, counter, strict=True)
                    for values, original in zip(arrays, originals, strict=True):
                        np.testing.assert_array_equal(values, original, strict=True)

    def test_canopen_date_bit_fields(self) -> None:
        # CANopen DATE keeps hour and day of month in bits 0 to 4, summer time in
        # bit 7 of the hour byte and the day of week in bits 5 to 7 of the day byte
        index = np.arange(31 * 24)
        dates = np.zeros(
            len(index), dtype=[(name, "<u2" if name == "ms" else "u1") for name in v4c.CANOPEN_DATE_FIELDS]
        )
        dates["ms"] = 59999
        dates["min"] = 59
        dates["hour"] = index % 24
        dates["day"] = index // 24 + 1
        dates["month"] = 12
        dates["year"] = 99
        dates["summer_time"] = index % 2
        dates["day_of_week"] = index % 7 + 1

        with MDF(version="4.10") as mdf:
            mdf.append(Signal(dates, index.astype(np.float64), name="date"))
            data = b"".join(bytes(fragment.data) for fragment in mdf._mdf._load_data(mdf.groups[0]))
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "canopen_date.mf4", overwrite=True)

        # last record: 31st, 23:59:59.999, summer time, day of week 2
        self.assertEqual(data[-7:], bytes([0x5F, 0xEA, 59, 0x80 | 23, 2 << 5 | 31, 12, 99]))

        with MDF(outfile) as mdf:
            np.testing.assert_array_equal(mdf.get("date").samples, dates, strict=True)
            np.testing.assert_array_equal(mdf.select(["date"])[0].samples, dates, strict=True)
            df = mdf.to_dataframe()
            for name in ("hour", "day", "summer_time", "day_of_week"):
                np.testing.assert_array_equal(df[f"date.{name}"].to_numpy(), dates[name], strict=True)

    def test_extend_rejects_short_samples(self) -> None:
        initial = np.array([1.0, 2.0])
        timestamps = np.array([0.0, 1.0, 2.0, 3.0])
        # The hidden second value must not be read through the one-element view.
        backing = np.array([11.0, 999.0])
        for version in ("4.00", "4.10", "4.20"):
            with self.subTest(version=version), MDF(version=version) as mdf:
                group = mdf.append(Signal(initial, timestamps[:2], name="value"))
                with self.assertRaisesRegex(ValueError, "data block size.+does not match"):
                    mdf.extend(group, [(timestamps[2:], None), (backing[:1], None)])
                np.testing.assert_array_equal(mdf.get("value").samples, initial)
                mdf.extend(group, [(timestamps[2:], None), (backing, None)])
                saved = mdf.save(Path(self.tempdir.name) / "extended_samples.mf4", overwrite=True)
                with MDF(saved) as reopened:
                    actual = reopened.get("value")
                    np.testing.assert_array_equal(actual.samples, np.concatenate((initial, backing)))
                    np.testing.assert_array_equal(actual.timestamps, timestamps)

    def test_extend_record_by_record(self) -> None:
        # a single record is joined in Python, more records are copied by cutils
        t = np.arange(5, dtype="<f8")
        frame = np.zeros(5, dtype=[("frame.ID", "<u4"), ("frame.DataBytes", "(8,)u1")])
        frame["frame.ID"] = np.arange(5) + 0x100
        frame["frame.DataBytes"] = np.arange(40).reshape(5, 8)
        dates = np.zeros(5, dtype=[(name, "<u2" if name == "ms" else "u1") for name in v4c.CANOPEN_DATE_FIELDS])
        dates["day"] = np.arange(5) + 1
        dates["day_of_week"] = 3
        columns = {
            "text": np.array([b"a", b"bcd", b"", b"ef", b"ghi"]),
            "frame": frame,
            "strided": np.arange(10, dtype=">i2")[::2],
            "date": dates,
        }
        invalid = np.array([False, True, False, True, False])

        def load(mdf: Any) -> bytes:
            return b"".join(bytes(fragment.data) for fragment in mdf._mdf._load_data(mdf.groups[0]))

        for version in ("4.10", "4.20"):
            for mask in (None, invalid):
                with (
                    self.subTest(version=version, invalidation=mask is not None),
                    MDF(version=version) as single,
                    MDF(version=version) as block,
                ):

                    def rows(part: slice, mask: Any = mask) -> list[tuple[Any, Any]]:
                        bits = None if mask is None else mask[part]
                        return [(t[part], None), *((samples[part], bits) for samples in columns.values())]

                    for mdf in (single, block):
                        mdf.append(
                            [
                                Signal(
                                    samples[:1],
                                    t[:1],
                                    name=name,
                                    encoding="utf-8" if name == "text" else None,
                                    invalidation_bits=None if mask is None else mask[:1],
                                )
                                for name, samples in columns.items()
                            ],
                            common_timebase=True,
                        )
                    for i in range(1, 5):
                        single.extend(0, rows(slice(i, i + 1)))
                    block.extend(0, rows(slice(1, 5)))

                    self.assertEqual(load(single), load(block))
                    for name in columns:
                        actual, expected = single.get(name), block.get(name)
                        np.testing.assert_array_equal(actual.samples, expected.samples, strict=True)
                        np.testing.assert_array_equal(actual.timestamps, expected.timestamps, strict=True)

    def test_extend_single_record_rejects_other_lengths(self) -> None:
        for length in (0, 2):
            with self.subTest(length=length), MDF(version="4.10") as mdf:
                mdf.append(Signal(np.array([1.0]), np.array([0.0]), name="value"))
                with self.assertRaisesRegex(ValueError, "data block size.+does not match"):
                    mdf.extend(0, [(np.array([1.0]), None), (np.zeros(length), None)])
                np.testing.assert_array_equal(mdf.get("value").samples, [1.0])

    def test_extend_canopen_rejects_wrong_record_size(self) -> None:
        dtype = [(name, "<u2" if name == "ms" else "u1") for name in v4c.CANOPEN_DATE_FIELDS]
        samples = np.zeros(2, dtype=dtype)
        malformed_dtype = [(name, "<u4" if name == "ms" else "u1") for name in v4c.CANOPEN_DATE_FIELDS]
        malformed = samples.astype(malformed_dtype)
        with MDF(version="4.10") as mdf:
            group = mdf.append(Signal(samples, np.array([0.0, 1.0]), name="date"))
            with self.assertRaisesRegex(MdfException, "canopen signal has 9 B/record, expected 7"):
                mdf.extend(group, [(np.array([2.0, 3.0]), None), (malformed, None)])
            np.testing.assert_array_equal(mdf.get("date").samples, samples, strict=True)

    def test_cut_keeps_text_encoding(self) -> None:
        for encoding in ("latin-1", "utf-16-le", "utf-16-be"):
            samples = np.array([word.encode(encoding) for word in ("Café", "été")])
            source = Path(self.tempdir.name) / f"text_{encoding}.mf4"
            with MDF(version="4.10") as mdf:
                mdf.append(Signal(samples, [1.0, 2.0], name="text", encoding=encoding))
                mdf.save(source, overwrite=True)

            with MDF(source) as mdf, mdf.cut(start=0) as cut:
                saved = cut.save(Path(self.tempdir.name) / f"cut_{encoding}.mf4", overwrite=True)
            with MDF(saved) as mdf:
                signal = mdf.get("text")
                self.assertEqual(signal.encoding, encoding)
                self.assertEqual(signal.samples.tolist(), samples.tolist(), encoding)
                self.assertEqual(mdf.select(["text"])[0].encoding, encoding)

    def test_derived_files_keep_dst_offset(self) -> None:
        with MDF(version="4.10") as mdf, MDF(version="4.10") as later:
            for source in (mdf, later):
                source.append(Signal(np.arange(4, dtype="f8"), np.arange(4, dtype="f8"), name="x"))
            header, later_header = mdf.header, later.header
            assert isinstance(header, v4b.HeaderBlock) and isinstance(later_header, v4b.HeaderBlock)
            # Central European Summer Time, the later measurement in UTC
            header.tz_offset, header.daylight_save_time = 60, 60
            later_header.tz_offset, later_header.daylight_save_time = 0, 0
            later_header.abs_time = header.abs_time + 10 * 10**9
            operations: dict[str, Callable[[], MDF]] = {
                "convert": lambda: mdf.convert("4.00"),
                "filter": lambda: mdf.filter(["x"]),
                "cut": lambda: mdf.cut(start=1),
                "resample": lambda: mdf.resample(0.5),
                # the oldest measurement is not the first one
                "concatenate": lambda: MDF.concatenate([later, mdf]),
                "stack": lambda: MDF.stack([later, mdf]),
            }
            for name, operation in operations.items():
                with self.subTest(name), operation() as out:
                    out_header = out.header
                    assert isinstance(out_header, v4b.HeaderBlock)
                    self.assertEqual(
                        (out_header.start_time, out_header.tz_offset, out_header.daylight_save_time),
                        (header.start_time, 60, 60),
                    )

    def test_time_from_zero_keeps_time_zone(self) -> None:
        with MDF(version="4.10") as mdf:
            mdf.append(Signal(np.arange(4, dtype="f8"), np.arange(4, dtype="f8"), name="x"))
            header = mdf.header
            assert isinstance(header, v4b.HeaderBlock)
            # Central European Summer Time
            header.tz_offset, header.daylight_save_time = 60, 60
            operations: dict[str, Callable[[], MDF]] = {
                "cut": lambda: mdf.cut(start=1, time_from_zero=True),
                "resample": lambda: mdf.resample(np.array([1.0, 2.0, 3.0]), time_from_zero=True),
            }
            for name, operation in operations.items():
                with self.subTest(name), operation() as out:
                    out_header = out.header
                    assert isinstance(out_header, v4b.HeaderBlock)
                    self.assertEqual(
                        (out_header.start_time, out_header.tz_offset, out_header.daylight_save_time),
                        (header.start_time + timedelta(seconds=1), 60, 60),
                    )

    def test_dataframe_text_stays_utf8(self) -> None:
        df = DataFrame({"city": ["M\u00fcnchen", "Z\u00fcrich"]}, index=[1.0, 2.0])
        with MDF(version="4.10") as mdf:
            mdf.append(df)
            source = mdf.save(Path(self.tempdir.name) / "df_text.mf4", overwrite=True)
        with MDF(source) as mdf:
            signal = mdf.get("city")
            self.assertEqual(signal.encoding, "utf-8")
            self.assertEqual(
                [value.decode(signal.encoding) for value in signal.samples], ["M\u00fcnchen", "Z\u00fcrich"]
            )

    def test_derived_files_keep_channel_limits(self) -> None:
        source = Path(self.tempdir.name) / "limits.mf4"
        flags = v4c.FLAG_CN_LIMIT_RANGE | v4c.FLAG_CN_EXTENDED_LIMIT_RANGE
        # one group with repeated names, a channel without limits and a value to text conversion
        names = ["speed", "rpm", "speed", "gear", "mode"]
        expected = [(-5, 5, -8, 8), (0, 9000, -1, 9500), (-1, 1, -2, 2), (0, 0, 0, 0), (0, 1, 0, 2)]
        mode = {"val_0": 0, "text_0": "off", "val_1": 1, "text_1": "on", "default_addr": "fault"}
        with MDF(version="4.10") as mdf:
            mdf.append(
                [Signal(np.arange(5.0), np.arange(5.0), name=name) for name in names[:4]]
                + [Signal(np.arange(5) % 2, np.arange(5.0), name="mode", conversion=mode)]
            )
            for channel, limits in zip(mdf.groups[0].channels[1:], expected, strict=True):
                if any(limits):
                    channel.lower_limit, channel.upper_limit, channel.lower_ext_limit, channel.upper_ext_limit = limits
                    channel.flags |= flags
            mdf.save(source, overwrite=True)

        with MDF(source) as mdf:
            derived = {
                "cut": mdf.cut(start=1),
                "filter": mdf.filter([(None, 0, index) for index in range(1, 6)]),
                "convert": mdf.convert("4.20"),
                "resample": mdf.resample(0.5),
                "concatenate": MDF.concatenate([source, source]),
                "stack": MDF.stack([source, source]),
            }
            # the large file select path reads the limits itself
            with patch("asammdf.mdf.validate_blocks", return_value=True):
                selected = mdf.select([(None, 0, index) for index in range(1, 6)], raw=True)
            text, raw = mdf.get("mode"), mdf.get("mode", raw=True)
        for name, out in derived.items():
            with self.subTest(name), out, MDF(out.save(Path(self.tempdir.name) / name, overwrite=True)) as reloaded:
                for result in (out, reloaded):
                    channels = result.groups[0].channels[1:]
                    self.assertEqual([channel.flags & flags for channel in channels], [flags, flags, flags, 0, flags])
                    limits = [(c.lower_limit, c.upper_limit, c.lower_ext_limit, c.upper_ext_limit) for c in channels]
                    self.assertEqual(limits, expected)

        pairs = [(limits[:2], limits[2:]) if any(limits) else (None, None) for limits in expected]
        self.assertEqual([(signal.limits, signal.extended_limits) for signal in selected], pairs)
        # computed values do not keep the limits of the source channel
        self.assertIsNone((selected[1] * 2).limits)

        # value to text converted samples are written as text without limits, raw samples keep them
        with MDF(version="4.10") as mdf:
            mdf.append([text, raw])
            path = mdf.save(Path(self.tempdir.name) / "text", overwrite=True)
        with MDF(path) as mdf:
            self.assertEqual([channel.flags & flags for channel in mdf.groups[0].channels[1:]], [0, flags])

    def test_display_name_equal_to_name_is_one_occurrence(self) -> None:
        # a display name that repeats the channel name registers the same entry
        # again, the channel must still be found once by that name
        samples = np.arange(3, dtype=np.float64)
        with MDF(version="4.10") as mdf:
            mdf.append(Signal(samples, [0.0, 1.0, 2.0], name="speed", display_names={"speed": "display"}))
            mdf.append(Signal(samples, [0.0, 1.0, 2.0], name="rpm"))
            mdf.append(Signal(samples + 1, [0.0, 1.0, 2.0], name="rpm"))
            self.assertEqual(mdf.channels_db["speed"], [(0, 1),])
            # the reader adds a display name "name\device" before the name itself
            mdf.channels_db.add("speed\\ECU", (0, 1))
            mdf.channels_db.add("speed", (0, 1))
            self.assertEqual(mdf.channels_db["speed"], [(0, 1),])
            self.assertEqual(mdf.get("speed").samples.tolist(), samples.tolist())
            with self.assertRaisesRegex(MdfException, "Multiple occurrences"):
                mdf.get("rpm")

    def test_read_mdf4_00(self) -> None:
        seed = np.random.randint(0, 2**31)

        np.random.seed(seed)
        print("Read 4.00 using seed =", seed)

        sig_int = Signal(
            np.random.randint(-(2**31), 2**31, CHANNEL_LEN),
            np.arange(CHANNEL_LEN),
            name="Integer Channel",
            unit="unit1",
        )

        sig_float = Signal(
            np.random.random(CHANNEL_LEN),
            np.arange(CHANNEL_LEN),
            name="Float Channel",
            unit="unit2",
        )

        with MDF(version="4.00") as mdf:
            mdf.append([sig_int, sig_float], common_timebase=True)
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "tmp", overwrite=True)

        with MDF(outfile) as mdf:
            ret_sig_int = mdf.get(sig_int.name)
            ret_sig_float = mdf.get(sig_float.name)

        self.assertTrue(np.array_equal(ret_sig_int.samples, sig_int.samples))
        self.assertTrue(np.array_equal(ret_sig_float.samples, sig_float.samples))

    def test_read_mdf4_10(self) -> None:
        seed = np.random.randint(0, 2**31)

        np.random.seed(seed)
        print("Read 4.10 using seed =", seed)

        sig_int = Signal(
            np.random.randint(-(2**31), 2**31, CHANNEL_LEN),
            np.arange(CHANNEL_LEN),
            name="Integer Channel",
            unit="unit1",
        )

        sig_float = Signal(
            np.random.random(CHANNEL_LEN),
            np.arange(CHANNEL_LEN),
            name="Float Channel",
            unit="unit2",
        )

        with MDF(version="4.10") as mdf:
            mdf.append([sig_int, sig_float], common_timebase=True)
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "tmp", overwrite=True)

        with MDF(outfile) as mdf:
            ret_sig_int = mdf.get(sig_int.name)
            ret_sig_float = mdf.get(sig_float.name)

        self.assertTrue(np.array_equal(ret_sig_int.samples, sig_int.samples))
        self.assertTrue(np.array_equal(ret_sig_float.samples, sig_float.samples))

    def test_read_mdf4_20_columnar_storage(self) -> None:
        # regression test: 4.20 column storage wraps data in LDBLOCKs, whose
        # parsing raised AttributeError ('ListData' object has no attribute 'self')
        seed = np.random.randint(0, 2**31)

        np.random.seed(seed)
        print("Read 4.20 using seed =", seed)

        sig_int = Signal(
            np.random.randint(-(2**31), 2**31, CHANNEL_LEN),
            np.arange(CHANNEL_LEN),
            name="Integer Channel",
            unit="unit1",
        )

        sig_float = Signal(
            np.random.random(CHANNEL_LEN),
            np.arange(CHANNEL_LEN),
            name="Float Channel",
            unit="unit2",
        )

        with MDF(version="4.20") as mdf:
            mdf.append([sig_int], common_timebase=True)
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "tmp", overwrite=True)

        # column storage (and therefore LDBLOCK output) only engages for
        # column-oriented groups, appended when the file was opened with
        # columnar_storage=True
        with MDF(outfile, columnar_storage=True) as mdf:
            mdf.append([sig_float], common_timebase=True)
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "tmp_ld", overwrite=True)

        with open(outfile, "rb") as ld_stream:
            self.assertIn(b"##LD", ld_stream.read())

        with MDF(outfile) as mdf:
            ret_sig_int = mdf.get(sig_int.name)
            ret_sig_float = mdf.get(sig_float.name)

        self.assertTrue(np.array_equal(ret_sig_int.samples, sig_int.samples))
        self.assertTrue(np.array_equal(ret_sig_float.samples, sig_float.samples))

    def test_read_vlsd_records_sharing_signal_data(self) -> None:
        # in a finalized file several records may point to the same VLSD entry,
        # so the signal data has fewer entries than the channel group has records
        payloads = [b"\x01\x02", b"\x01\x02", b"\x03\x04"]
        offsets = [0, 0, 6]
        timestamps = np.arange(3) * 0.1
        records = b"".join(t.tobytes() + o.to_bytes(8, "little") for t, o in zip(timestamps, offsets, strict=True))

        hd = v4b.HeaderBlock()
        dg = v4b.DataGroup()
        cg = v4b.ChannelGroup(cycles_nr=3, samples_byte_nr=16)
        time_ch = v4b.Channel(
            channel_type=v4c.CHANNEL_TYPE_MASTER,
            sync_type=v4c.SYNC_TYPE_TIME,
            data_type=v4c.DATA_TYPE_REAL_INTEL,
            bit_count=64,
        )
        data_ch = v4b.Channel(
            channel_type=v4c.CHANNEL_TYPE_VLSD, data_type=v4c.DATA_TYPE_BYTEARRAY, byte_offset=8, bit_count=64
        )
        time_name = v4b.TextBlock(text="t")
        data_name = v4b.TextBlock(text="DataBytes")
        dt = v4b.DataBlock(data=records)
        sd = v4b.DataBlock(type="SD", data=b"".join(len(p).to_bytes(4, "little") + p for p in payloads[1:]))

        blocks: list[Any] = [hd, dg, cg, time_ch, data_ch, time_name, data_name, dt, sd]
        address = 64
        for block in blocks:
            block.address = address
            address += len(bytes(block))
        hd.first_dg_addr = dg.address
        dg.first_cg_addr, dg.data_block_addr = cg.address, dt.address
        cg.first_ch_addr = time_ch.address
        time_ch.next_ch_addr, time_ch.name_addr = data_ch.address, time_name.address
        data_ch.data_block_addr, data_ch.name_addr = sd.address, data_name.address

        outfile = Path(TestMDF4.tempdir.name) / "vlsd_shared_entries.mf4"
        outfile.write_bytes(
            bytes(v4b.FileIdentificationBlock(version="4.10")) + b"".join(bytes(block) for block in blocks)
        )

        with MDF(outfile) as mdf:
            signal = mdf.get("DataBytes")

        np.testing.assert_array_equal(signal.samples, np.array([[1, 2], [1, 2], [3, 4]], dtype=np.uint8), strict=True)
        np.testing.assert_array_equal(signal.timestamps, timestamps, strict=True)

    def test_read_vlsd_invalid_record_with_any_offset(self) -> None:
        # the offset of an invalid VLSD record may point outside the signal data
        payloads = [b"%PDF-1.7", b"\x00\xff\x00\xff\x00", b"%%EOF"]
        offsets = [0, 12, 0xFFFF_FFFF_FFFF_0000, 21]
        timestamps = np.arange(4) * 0.1
        records = b"".join(
            t.tobytes() + o.to_bytes(8, "little") + bytes([i == 2])
            for i, (t, o) in enumerate(zip(timestamps, offsets, strict=True))
        )

        hd = v4b.HeaderBlock()
        dg = v4b.DataGroup()
        cg = v4b.ChannelGroup(cycles_nr=4, samples_byte_nr=16, invalidation_bytes_nr=1)
        time_ch = v4b.Channel(
            channel_type=v4c.CHANNEL_TYPE_MASTER,
            sync_type=v4c.SYNC_TYPE_TIME,
            data_type=v4c.DATA_TYPE_REAL_INTEL,
            bit_count=64,
        )
        data_ch = v4b.Channel(
            channel_type=v4c.CHANNEL_TYPE_VLSD,
            data_type=v4c.DATA_TYPE_BYTEARRAY,
            byte_offset=8,
            bit_count=64,
            flags=v4c.FLAG_CN_INVALIDATION_PRESENT,
        )
        time_name = v4b.TextBlock(text="t")
        data_name = v4b.TextBlock(text="DataBytes")
        dt = v4b.DataBlock(data=records)
        sd = v4b.DataBlock(type="SD", data=b"".join(len(p).to_bytes(4, "little") + p for p in payloads))

        blocks: list[Any] = [hd, dg, cg, time_ch, data_ch, time_name, data_name, dt, sd]
        address = 64
        for block in blocks:
            block.address = address
            address += len(bytes(block))
        hd.first_dg_addr = dg.address
        dg.first_cg_addr, dg.data_block_addr = cg.address, dt.address
        cg.first_ch_addr = time_ch.address
        time_ch.next_ch_addr, time_ch.name_addr = data_ch.address, time_name.address
        data_ch.data_block_addr, data_ch.name_addr = sd.address, data_name.address

        outfile = Path(TestMDF4.tempdir.name) / "vlsd_invalid_offset.mf4"
        outfile.write_bytes(
            bytes(v4b.FileIdentificationBlock(version="4.10")) + b"".join(bytes(block) for block in blocks)
        )

        with MDF(outfile) as mdf:
            signal = mdf.get("DataBytes")

        expected = np.zeros((3, 8), dtype=np.uint8)
        for row, payload in zip(expected, payloads, strict=True):
            row[: len(payload)] = list(payload)
        np.testing.assert_array_equal(signal.samples, expected, strict=True)
        np.testing.assert_array_equal(signal.timestamps, timestamps[[0, 1, 3]], strict=True)

    def test_partial_read_of_vlsd_channel_reads_signal_data_in_parts(self) -> None:
        # the longest sample sets the width of every read, but a partial read of a large
        # VLSD channel (video frames) must not join all signal data to find it
        # the length field of the longest frame lies across a block boundary
        frames = np.array([b"A" * ((1 << 20) - 16)] + [bytes([65 + i]) * ((1 << 20) + i) for i in range(1, 4)])
        with MDF(version="4.10", compact_vlsd=True) as mdf:
            mdf.append(Signal(frames, np.arange(4, dtype=np.float64), name="frames", encoding="latin-1"))
            mdf.configure(write_fragment_size=1 << 20)
            path = mdf.save(Path(self.tempdir.name) / "vlsd_parts.mf4", overwrite=True)

        with (
            MDF(path) as mdf,
            patch("asammdf.blocks.mdf_v4.get_vlsd_max_sample_size", wraps=cutils.get_vlsd_max_sample_size) as scan,
        ):
            signal = mdf.get("frames", record_offset=1, record_count=2)

        np.testing.assert_array_equal(signal.samples, frames[1:3], strict=True)
        self.assertLess(max(len(call.args[0]) for call in scan.call_args_list), 2 << 20)

    def test_open_sync_channel_linked_to_attachment(self) -> None:
        # the data link of a sync channel points to the attachment, not to signal data
        records = b"".join(np.float64(i * 0.1).tobytes() + i.to_bytes(4, "little") for i in range(3))
        for flags in (0, v4c.FLAG_UNFIN_UPDATE_CG_COUNTER):
            with self.subTest(unfinalized_flags=flags):
                hd = v4b.HeaderBlock()
                dg = v4b.DataGroup()
                cg = v4b.ChannelGroup(cycles_nr=3, samples_byte_nr=12)
                time_ch = v4b.Channel(
                    channel_type=v4c.CHANNEL_TYPE_MASTER,
                    sync_type=v4c.SYNC_TYPE_TIME,
                    data_type=v4c.DATA_TYPE_REAL_INTEL,
                    bit_count=64,
                )
                frame_ch = v4b.Channel(
                    channel_type=v4c.CHANNEL_TYPE_SYNC,
                    sync_type=v4c.SYNC_TYPE_INDEX,
                    data_type=v4c.DATA_TYPE_UNSIGNED_INTEL,
                    byte_offset=8,
                    bit_count=32,
                )
                time_name = v4b.TextBlock(text="t")
                frame_name = v4b.TextBlock(text="frame")
                at = v4b.AttachmentBlock(data=b"\0" * 8, file_name="video.avi", embedded=True, compression=False)
                dt = v4b.DataBlock(data=records)

                blocks: list[Any] = [hd, dg, cg, time_ch, frame_ch, time_name, frame_name, at, dt]
                address = 64
                for block in blocks:
                    block.address = address
                    address += len(bytes(block))
                hd.first_dg_addr, hd.first_attachment_addr = dg.address, at.address
                dg.first_cg_addr, dg.data_block_addr = cg.address, dt.address
                cg.first_ch_addr = time_ch.address
                time_ch.next_ch_addr, time_ch.name_addr = frame_ch.address, time_name.address
                frame_ch.data_block_addr, frame_ch.name_addr = at.address, frame_name.address

                identification = v4b.FileIdentificationBlock(version="4.10")
                identification.unfinalized_standard_flags = flags
                outfile = Path(TestMDF4.tempdir.name) / f"sync_attachment_{flags}.mf4"
                outfile.write_bytes(bytes(identification) + b"".join(bytes(block) for block in blocks))

                with MDF(outfile) as mdf:
                    self.assertEqual(mdf.groups[0].channel_group.cycles_nr, 3)

    def test_read_ld_transposed_invalidation_block(self) -> None:
        # the DI block of an LD channel group is transposed with its own column count,
        # the channel uses bit 1 of the second invalidation byte
        invalidation = b"\x00\x00\x00\x02\x01\x00\x00\x02"
        records = b"".join(np.float64(i * 0.1).tobytes() + i.to_bytes(4, "little") for i in range(4))

        hd = v4b.HeaderBlock()
        dg = v4b.DataGroup()
        cg = v4b.ChannelGroup(cycles_nr=4, samples_byte_nr=12, invalidation_bytes_nr=2)
        time_ch = v4b.Channel(
            channel_type=v4c.CHANNEL_TYPE_MASTER,
            sync_type=v4c.SYNC_TYPE_TIME,
            data_type=v4c.DATA_TYPE_REAL_INTEL,
            bit_count=64,
        )
        value_ch = v4b.Channel(
            data_type=v4c.DATA_TYPE_UNSIGNED_INTEL,
            byte_offset=8,
            bit_count=32,
            flags=v4c.FLAG_CN_INVALIDATION_PRESENT,
            pos_invalidation_bit=9,
        )
        time_name = v4b.TextBlock(text="t")
        value_name = v4b.TextBlock(text="value")
        dv = v4b.DataBlock(data=records, type="DV")
        di = v4b.DataZippedBlock(
            data=invalidation, zip_type=v4c.FLAG_DZ_TRANSPOSED_DEFLATE, param=2, original_type=b"DI"
        )

        blocks: list[Any] = [hd, dg, cg, time_ch, value_ch, time_name, value_name, dv, di]
        address = 64
        for block in blocks:
            block.address = address
            address += len(bytes(block))
        hd.first_dg_addr = dg.address
        dg.first_cg_addr, dg.data_block_addr = cg.address, address
        cg.first_ch_addr = time_ch.address
        time_ch.next_ch_addr, time_ch.name_addr = value_ch.address, time_name.address
        value_ch.name_addr = value_name.address
        # LDBLOCK: next LD, DV and DI links, flags, zip infos, extended flags, block count, offset
        ld = struct.pack(
            "<4sI2Q3Q4BIQ", b"##LD", 0, 64, 3, 0, dv.address, di.address, 0, 0, 0,
            v4c.FLAG_LD_EXT_INVALIDATION_PRESENT, 1, 0,
        )  # fmt: skip

        outfile = Path(TestMDF4.tempdir.name) / "ld_transposed_invalidation.mf4"
        outfile.write_bytes(
            bytes(v4b.FileIdentificationBlock(version="4.20")) + b"".join(bytes(block) for block in blocks) + ld
        )

        with MDF(outfile) as mdf:
            signal = mdf.get("value", ignore_invalidation_bits=True)
            saved = mdf.save(Path(TestMDF4.tempdir.name) / "ld_transposed_invalidation_saved.mf4", overwrite=True)
        with MDF(saved) as mdf:
            saved_signal = mdf.get("value", ignore_invalidation_bits=True)

        for sig in (signal, saved_signal):
            np.testing.assert_array_equal(sig.samples, np.arange(4, dtype="<u4"), strict=True)
            np.testing.assert_array_equal(sig.invalidation_bits, np.array([0, 1, 0, 1], dtype=bool), strict=True)

    def test_read_unsorted_vlsd_channel_group(self) -> None:
        # bus loggers such as mdflib store the frame bytes as VLSD records of a
        # second channel group in the same unsorted data group. All frames must
        # be read from the DTBLOCK, also a single long frame or empty frames.
        for payloads in ([bytes(range(64))], [b""] * 50):
            with self.subTest(frames=len(payloads)):
                cycles = len(payloads)
                timestamps = 1 + np.arange(cycles) * 0.1
                records = b""
                offset = 0
                for payload, timestamp in zip(payloads, timestamps, strict=True):
                    records += b"\x02" + len(payload).to_bytes(4, "little") + payload
                    records += b"\x01" + timestamp.tobytes() + offset.to_bytes(8, "little")
                    offset += 4 + len(payload)

                hd = v4b.HeaderBlock()
                dg = v4b.DataGroup(record_id_len=1)
                cg = v4b.ChannelGroup(record_id=1, cycles_nr=cycles, samples_byte_nr=16)
                # cg_data_bytes of a VLSD channel group is the total payload size
                vlsd_cg = v4b.ChannelGroup(
                    record_id=2, cycles_nr=cycles, flags=v4c.FLAG_CG_VLSD, samples_byte_nr=len(b"".join(payloads))
                )
                time_ch = v4b.Channel(
                    channel_type=v4c.CHANNEL_TYPE_MASTER,
                    sync_type=v4c.SYNC_TYPE_TIME,
                    data_type=v4c.DATA_TYPE_REAL_INTEL,
                    bit_count=64,
                )
                data_ch = v4b.Channel(
                    channel_type=v4c.CHANNEL_TYPE_VLSD,
                    data_type=v4c.DATA_TYPE_BYTEARRAY,
                    byte_offset=8,
                    bit_count=64,
                )
                time_name = v4b.TextBlock(text="t")
                data_name = v4b.TextBlock(text="DataBytes")
                dt = v4b.DataBlock(data=records)

                blocks = [hd, dg, cg, vlsd_cg, time_ch, data_ch, time_name, data_name, dt]
                address = 64
                for block in blocks:
                    block.address = address
                    address += len(bytes(block))
                hd.first_dg_addr = dg.address
                dg.first_cg_addr, dg.data_block_addr = cg.address, dt.address
                cg.next_cg_addr, cg.first_ch_addr = vlsd_cg.address, time_ch.address
                time_ch.next_ch_addr, time_ch.name_addr = data_ch.address, time_name.address
                data_ch.data_block_addr, data_ch.name_addr = vlsd_cg.address, data_name.address

                outfile = Path(TestMDF4.tempdir.name) / f"unsorted_vlsd_{cycles}.mf4"
                outfile.write_bytes(
                    bytes(v4b.FileIdentificationBlock(version="4.10")) + b"".join(bytes(block) for block in blocks)
                )

                with MDF(outfile) as mdf:
                    signal = mdf.get("DataBytes")
                    # the record numbers of the VLSD channel group are no time base
                    index = mdf.to_dataframe(time_from_zero=False).index
                    chunks = [df.index for df in mdf.iter_to_dataframe(time_from_zero=False)]
                    raster = mdf.master_using_raster(0.1)
                    # whence=1 counts from the first timestamp, not from record 0
                    with mdf.cut(start=0, stop=0.25, whence=1) as cut:
                        relative_cut = cut.get("DataBytes").timestamps
                    with mdf.cut(start=timestamps[0], stop=timestamps[0] + 0.25) as cut:
                        absolute_cut = cut.get("DataBytes").timestamps

                self.assertEqual([bytes(frame) for frame in signal.samples], payloads)
                np.testing.assert_array_equal(signal.timestamps, timestamps, strict=True)
                np.testing.assert_array_equal(index, timestamps)
                np.testing.assert_array_equal(np.concatenate(chunks), timestamps)
                self.assertEqual(raster[0], timestamps[0])
                np.testing.assert_array_equal(relative_cut, absolute_cut, strict=True)

    def test_to_dataframe_group_without_time_channel(self) -> None:
        # a group without a time channel keeps its record numbers as master,
        # also when its channels are not loaded
        for version in ("3.30", "4.10"):
            with self.subTest(version=version):
                with MDF(version=version) as mdf:
                    mdf.append([Signal(np.arange(3.0), 10 + np.arange(3.0), name="a")])
                    mdf.append([Signal(np.arange(2.0), np.arange(2.0), name="b")])
                    path = mdf.save(Path(self.tempdir.name) / f"no_time_channel.{version}.mf4", overwrite=True)

                with MDF(path) as mdf:
                    group = mdf.groups[1]
                    # first channel link of the CGBLOCK
                    offset, fmt = (8, "<I") if version < "4" else (32, "<Q")
                    link = group.channel_group.address + offset
                    data_channel = group.channels[1].address

                # let the channel group start at the data channel, skipping the time channel
                with open(path, "r+b") as file:
                    file.seek(link)
                    file.write(struct.pack(fmt, data_channel))

                with MDF(path) as mdf:
                    self.assertEqual(len(mdf.groups[1].channels), 1)
                    index = mdf.to_dataframe(time_from_zero=False).index.tolist()
                    chunks = [t for df in mdf.iter_to_dataframe(time_from_zero=False) for t in df.index]

                self.assertEqual(index, [0.0, 1.0, 10.0, 11.0, 12.0])
                self.assertEqual(chunks, index)

    def test_truncated_data_block_raises(self) -> None:
        # a finalized file whose last DTBLOCK is cut off, for example by an aborted
        # copy, must raise with the default raise_on_incomplete_blocks, not read as empty
        for record_id_len in (0, 1):
            with self.subTest(record_id_len=record_id_len):
                record_id = b"\x01" * record_id_len
                records = b"".join(record_id + t.tobytes() for t in np.arange(100, dtype="<f8"))

                hd = v4b.HeaderBlock()
                dg = v4b.DataGroup(record_id_len=record_id_len)
                cg = v4b.ChannelGroup(record_id=1, cycles_nr=100, samples_byte_nr=8)
                time_ch = v4b.Channel(
                    channel_type=v4c.CHANNEL_TYPE_MASTER,
                    sync_type=v4c.SYNC_TYPE_TIME,
                    data_type=v4c.DATA_TYPE_REAL_INTEL,
                    bit_count=64,
                )
                time_name = v4b.TextBlock(text="t")
                dt = v4b.DataBlock(data=records)

                blocks = [hd, dg, cg, time_ch, time_name, dt]
                address = 64
                for block in blocks:
                    block.address = address
                    address += len(bytes(block))
                hd.first_dg_addr = dg.address
                dg.first_cg_addr, dg.data_block_addr = cg.address, dt.address
                cg.first_ch_addr, time_ch.name_addr = time_ch.address, time_name.address

                outfile = Path(TestMDF4.tempdir.name) / f"truncated_{record_id_len}.mf4"
                data = bytes(v4b.FileIdentificationBlock(version="4.10")) + b"".join(bytes(block) for block in blocks)
                # keep the first 50 records of the DTBLOCK
                outfile.write_bytes(data[: len(data) - len(records) // 2])

                if record_id_len:
                    # unsorted data is sorted when the file is opened
                    with self.assertRaises(MdfException):
                        MDF(outfile)
                else:
                    with MDF(outfile) as mdf:
                        for _ in range(2):
                            with self.assertRaises(MdfException):
                                mdf.get("t")
                    # filter, cut and convert read through _yield_selected_signals
                    with MDF(outfile) as mdf, self.assertRaises(MdfException):
                        mdf.filter(["t"])

    def test_select_with_fewer_records_than_cycle_count(self) -> None:
        # some writers leave cg_cycle_count higher than the records in the data block
        # or set cg_data_bytes to 0, select must return only the records get finds
        timestamps = np.arange(10) * 0.1
        values = np.arange(10, dtype="<f8") + 100
        invalid = np.arange(10) % 3 == 0
        with MDF(version="4.10") as mdf:
            mdf.append([Signal(values, timestamps, name="v", invalidation_bits=invalid)])
            source = mdf.save(Path(self.tempdir.name) / "fewer_records.mf4", overwrite=True)
        with MDF(source) as mdf:
            address = mdf.groups[0].channel_group.address

        # cg_cycle_count and cg_data_bytes with cg_inval_bytes follow the six links of the CGBLOCK
        for offset, fmt, fields, count in ((80, "<Q", (15,), 10), (96, "<II", (0, 0), 0)):
            with self.subTest(fields=fields):
                data = bytearray(source.read_bytes())
                struct.pack_into(fmt, data, address + offset, *fields)
                outfile = source.with_name(f"fewer_records_{count}.mf4")
                outfile.write_bytes(data)

                with MDF(outfile) as mdf:
                    signals = [mdf.select(["v"])[0], next(mdf.iter_channels())]

                if count:
                    # the large-file path without creating a 200 MiB fixture
                    with (
                        MDF(outfile) as mdf,
                        patch("asammdf.blocks.mdf_v4.validate_blocks", return_value=True),
                        patch("asammdf.mdf.validate_blocks", return_value=True),
                    ):
                        signals += [mdf.get("v", ignore_invalidation_bits=True), mdf.select(["v"])[0]]

                for signal in signals:
                    np.testing.assert_array_equal(signal.timestamps, timestamps[:count], strict=True)
                    np.testing.assert_array_equal(signal.samples, values[:count], strict=True)
                    if count:
                        np.testing.assert_array_equal(np.asarray(signal.invalidation_bits), invalid, strict=True)

    def test_select_100_channels_with_invalidation_bits(self) -> None:
        # from 100 channels of a group select slices the records itself
        timestamps = np.arange(3, dtype=np.float64)
        invalid = np.array([False, True, False])
        signals = [
            Signal(np.arange(3, dtype=np.int32) + i, timestamps, name=f"s{i}", invalidation_bits=invalid)
            for i in range(100)
        ]
        with MDF(version="4.10") as mdf:
            mdf.append(signals)
            source = mdf.save(Path(self.tempdir.name) / "select_100.mf4", overwrite=True)

        with MDF(source) as mdf:
            selected = mdf.select([f"s{i}" for i in range(100)])

        np.testing.assert_array_equal(selected[99].samples, np.array([99, 100, 101], dtype=np.int32), strict=True)
        np.testing.assert_array_equal(np.asarray(selected[99].invalidation_bits), invalid, strict=True)

    def test_get_after_interrupted_select(self) -> None:
        # Ctrl+C during select must not leave the time base of that group for later calls
        t = np.arange(5, dtype="<f8")
        for version in ("3.30", "4.10"):
            with self.subTest(version=version), MDF(version=version) as mdf:
                mdf.append([Signal(t, t, name="a")])
                mdf.append([Signal(t, t + 100, name="b")])
                with patch.object(mdf._mdf, "get", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                    mdf.select(["a"])

                np.testing.assert_array_equal(mdf.get_master(1), t + 100, strict=True)
                np.testing.assert_array_equal(mdf.get("b").timestamps, t + 100, strict=True)

    def test_attachment_blocks_with_padded_block_len(self) -> None:
        original_data = [f"attachment {i}".encode() for i in range(3)]
        with MDF() as mdf:
            for i, data in enumerate(original_data):
                mdf.attach(data, file_name=f"file{i}.txt", compression=False)
            source = mdf.save(Path(TestMDF4.tempdir.name) / "padded_attachments.mf4", overwrite=True)

        # some writers round the AT block_len up to the 8 byte alignment that follows each block
        with MDF(source) as mdf:
            blocks = [(at.address, at.block_len) for at in mdf.attachments]
        with open(source, "r+b") as file:
            for address, block_len in blocks:
                self.assertNotEqual(block_len % 8, 0)
                file.seek(address + 8)
                file.write(struct.pack("<Q", block_len + (-block_len) % 8))

        with MDF(source) as mdf:
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "padded_attachments_copy.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            self.assertEqual([mdf.extract_attachment(index=i)[0] for i in range(len(mdf.attachments))], original_data)

    def test_attachment_blocks_wo_filename(self) -> None:
        original_data = b"Testing attachemnt block\nTest line 1"
        mdf = MDF()
        mdf.attach(
            original_data,
            file_name=None,
            comment="",
            compression=True,
            mime=r"text/plain",
            embedded=True,
        )
        outfile = mdf.save(Path(TestMDF4.tempdir.name) / "attachment.mf4", overwrite=True)

        with MDF(outfile) as attachment_mdf:
            data, filename, _md5_sum = attachment_mdf.extract_attachment(index=0)
            self.assertEqual(data, original_data)
            self.assertEqual(filename, Path("bin.bin"))

        mdf.close()

    def test_attachment_blocks_w_filename(self) -> None:
        original_data = b"Testing attachemnt block\nTest line 1"
        original_file_name = "file.txt"

        mdf = MDF()
        mdf.attach(
            original_data,
            file_name=original_file_name,
            comment="",
            compression=True,
            mime=r"text/plain",
            embedded=True,
        )
        outfile = mdf.save(Path(TestMDF4.tempdir.name) / "attachment.mf4", overwrite=True)

        with MDF(outfile) as attachment_mdf:
            data, filename, _md5_sum = attachment_mdf.extract_attachment(index=0)
            self.assertEqual(data, original_data)
            self.assertEqual(filename, Path(original_file_name))

        mdf.close()

    @unittest.skipIf(importlib.util.find_spec("ldfparser") is None, "ldfparser is not installed")
    def test_lin_database_attachment(self) -> None:
        folder = Path(self.tempdir.name)

        def ldf(signal: str) -> bytes:
            return (
                'LIN_description_file;\nLIN_protocol_version = "1.3";\nLIN_language_version = "1.3";\n'
                "LIN_speed = 19.2 kbps;\nNodes {\n  Master: Commander, 5 ms, 0.1 ms;\n  Slaves: Responder;\n}\n"
                f"Signals {{\n  {signal}: 8, 0, Responder, Commander;\n}}\n"
                f"Frames {{\n  Status: 0x10, Responder, 1 {{\n    {signal}, 0;\n  }}\n}}\n"
            ).encode()

        (folder / "other.ldf").write_bytes(ldf("Other"))

        dtype = np.dtype([("LIN_Frame.BusChannel", "u1"), ("LIN_Frame.ID", "u1"), ("LIN_Frame.DataBytes", "u1", (1,))])
        rec = np.zeros(3, dtype=dtype)
        rec["LIN_Frame.ID"] = 0x10
        rec["LIN_Frame.DataBytes"][:, 0] = [1, 2, 3]
        source = Source(name="LIN", path="LIN", comment="", source_type=v4c.SOURCE_BUS, bus_type=v4c.BUS_TYPE_LIN)

        # an embedded .ldf is loaded from its data, not from a file of that name
        for name in ("embedded.ldf", str(folder / "other.ldf")):
            with self.subTest(name=name):
                data = ldf("Embedded")
                with MDF() as mdf:
                    signal = Signal(
                        rec, np.arange(3, dtype="f8"), name="LIN_Frame", attachment=(data, Path(name), None)
                    )
                    index = mdf.append(signal, acq_source=source)
                    # attach keeps only the bare name, a file can hold any name
                    mdf.attachments[0].file_name = name
                    mdf.groups[index].channel_group.flags = v4c.FLAG_CG_BUS_EVENT
                    outfile = mdf.save(folder / "lin.mf4", overwrite=True)

                with MDF(outfile) as mdf:
                    self.assertIn("Embedded", mdf.channels_db)
                    self.assertNotIn("Other", mdf.channels_db)

    def test_text_to_text_conversion_with_nil_links(self) -> None:
        # In a text to text conversion (CC type 10) a NIL output or default link
        # keeps the input text, a link to an empty TXBLOCK gives an empty text.
        samples = np.array([text.encode("latin-1") for text in ("on", "off", "été")])
        with MDF(version="4.10") as mdf:
            mdf.append(Signal(samples, [0.0, 1.0, 2.0], name="state", encoding="latin-1"))
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "cc_trans.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            # the conversion is the 5th link of a CNBLOCK
            conversion_link = mdf.groups[0].channels[1].address + 24 + 4 * 8

        data = bytearray(Path(outfile).read_bytes())
        data += bytes(-len(data) % 8)
        texts = {}
        for text in (b"on", b"off", b""):
            texts[text] = len(data)
            data += bytes(TextBlock(text=text))
        # "on" -> NIL, "off" -> empty TXBLOCK, default NIL
        links = (0, 0, 0, 0, texts[b"on"], 0, texts[b"off"], texts[b""], 0)
        cc_address = len(data)
        data += struct.pack("<4sI11Q2B3H2d", b"##CC", 0, 120, 9, *links, v4c.CONVERSION_TYPE_TRANS, 0, 0, 5, 0, 0, 0)
        data[conversion_link : conversion_link + 8] = cc_address.to_bytes(8, "little")
        Path(outfile).write_bytes(data)

        expected = ["on", "", "été"]
        with MDF(outfile) as mdf:
            signal = mdf.get("state")
            self.assertEqual([text.decode(signal.encoding) for text in signal.samples.tolist()], expected)
            saved = mdf.save(Path(TestMDF4.tempdir.name) / "cc_trans_saved.mf4", overwrite=True)

        with MDF(saved) as mdf:
            signal = mdf.get("state")
            self.assertEqual([text.decode(signal.encoding) for text in signal.samples.tolist()], expected)

    def test_row_oriented_array_components(self) -> None:
        # regression test: element offsets of non-square row oriented arrays
        # used the wrong stride and could point outside of the record
        rows, cols = 7, 6
        expected = (10 * np.arange(rows)[:, None] + np.arange(cols)).astype("<f4")
        samples = np.zeros(2, dtype=[("matrix", "<f4", (rows, cols))])
        samples["matrix"] = expected

        with MDF(version="4.10") as mdf:
            mdf.append([Signal(samples, timestamps=[0.0, 1.0], name="matrix")])
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "array.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            record_size = mdf.groups[0].channel_group.samples_byte_nr
            for channel in mdf.groups[0].channels:
                self.assertLessEqual(channel.byte_offset + channel.bit_count // 8, record_size)

            names = [f"matrix[{r}][{c}]" for r in range(rows) for c in range(cols)]
            signals = mdf.select(names)

        for signal, value in zip(signals, expected.ravel(), strict=True):
            self.assertTrue(np.array_equal(signal.samples, [value, value]), signal.name)

    def test_array_axis_in_other_group(self) -> None:
        curve = np.rec.fromarrays(
            [np.ones((3, 3), dtype="<f4"), np.zeros((3, 3), dtype="<f4")],
            dtype=[("curve", "<f4", (3,)), ("axis", "<f4", (3,))],
        )
        axis = np.rec.fromarrays([np.array([[0, 1, 2], [0, 2, 4]], dtype="<f4")], dtype=[("axis", "<f4", (3,))])

        with MDF(version="4.10") as mdf:
            mdf.append([Signal(curve, [0.0, 1.0, 2.0], name="curve")])
            mdf.append([Signal(axis, [0.0, 1.5], name="axis")])
            mdf.groups[0].channels[1].composition[0].axis_channels[0] = (1, 1)
            signal = mdf.select([("curve", 0, 1)])[0]

        expected = np.array([[0, 1, 2], [0, 1, 2], [0, 2, 4]], dtype="<f4")
        np.testing.assert_array_equal(signal.samples["axis"], expected, strict=True)

    def test_appended_map_keeps_axis_values(self) -> None:
        samples = np.rec.fromarrays(
            [
                np.ones((2, 2, 3), dtype="<f4"),
                np.array([[0, 10], [0, 20]], dtype="<f4"),
                np.array([[1, 2, 3], [1, 2, 4]], dtype="<f4"),
            ],
            dtype=[("map", "<f4", (2, 3)), ("x", "<f4", (2,)), ("y", "<f4", (3,))],
        )

        with MDF(version="4.10") as mdf:
            mdf.append([Signal(samples, [0.0, 1.0], name="map")])
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "map.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            signal = mdf.get("map")

        for name in samples.dtype.names:
            np.testing.assert_array_equal(signal.samples[name], samples[name], strict=True)

    def test_classification_result_with_interval_axes(self) -> None:
        # the interval axes of a classification result hold the class boundaries,
        # one value more than the classes in their dimension
        samples = np.rec.fromarrays(
            [
                np.arange(6, dtype="<u4").reshape(1, 2, 3),
                np.array([[0.0, 10.0, 20.0]]),
                np.array([[-np.inf, 0.0, 1.0, np.inf]]),
            ],
            dtype=[("counts", "<u4", (2, 3)), ("speed", "<f8", (3,)), ("torque", "<f8", (4,))],
        )

        with MDF(version="4.10") as mdf:
            mdf.append([Signal(samples, [0.0], name="counts")])
            counts, speed, torque = (channel.composition[0] for channel in mdf.groups[0].channels[1:])
            counts.ca_type = 4  # classification result
            speed.ca_type = torque.ca_type = 3  # interval axis
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "classification.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            signals = [mdf.get("counts"), mdf.select(["counts"])[0]]

        for signal in signals:
            for name in samples.dtype.names:
                np.testing.assert_array_equal(signal.samples[name], samples[name], strict=True)

    def test_real_channel_wider_than_128_bits(self) -> None:
        # regression test: some measurement systems store a whole array (here
        # 100 float32 values) as one REAL channel of 3200 bits without a CA
        # block. get_fmt_v4 returned "<f400", so the file could not be opened
        # at all. REAL channels wider than any numpy float type are now read as
        # raw bytes, like integer channels wider than 64 bits.
        self.assertEqual(get_fmt_v4(v4c.DATA_TYPE_REAL_INTEL, 128), "<f16")
        self.assertEqual(get_fmt_v4(v4c.DATA_TYPE_REAL_MOTOROLA, 3200), "(400,)u1")

        payload = (np.arange(3)[:, None] + np.linspace(0, 1, 100)).astype("<f4").view("u1")
        reference = np.array([1.5, 2.5, 3.5])

        for data_type in (v4c.DATA_TYPE_REAL_INTEL, v4c.DATA_TYPE_REAL_MOTOROLA):
            with self.subTest(data_type=data_type):
                with MDF(version="4.10") as mdf:
                    mdf.append(
                        [
                            Signal(payload, timestamps=[0.0, 1.0, 2.0], name="payload"),
                            Signal(reference, timestamps=[0.0, 1.0, 2.0], name="reference"),
                        ]
                    )
                    outfile = mdf.save(Path(TestMDF4.tempdir.name) / "wide_real.mf4", overwrite=True)

                with MDF(outfile) as mdf:
                    address = mdf.groups[0].channels[1].address
                    self.assertEqual(mdf.groups[0].channels[1].name, "payload")

                # change cn_data_type from byte array to REAL
                with open(outfile, "r+b") as stream:
                    stream.seek(address + 16)
                    links_nr = int.from_bytes(stream.read(8), "little")
                    stream.seek(address + 24 + 8 * links_nr + 2)
                    self.assertEqual(stream.read(1), bytes([v4c.DATA_TYPE_BYTEARRAY]))
                    stream.seek(-1, 1)
                    stream.write(bytes([data_type]))

                with MDF(outfile) as mdf:
                    self.assertEqual(mdf.groups[0].channels[1].data_type, data_type)
                    self.assertEqual(mdf.groups[0].channels[1].bit_count, 3200)
                    ret_payload = mdf.get("payload")
                    ret_reference = mdf.get("reference")

                self.assertTrue(np.array_equal(ret_reference.samples, reference))
                self.assertEqual(ret_payload.samples.dtype, np.uint8)
                self.assertTrue(np.array_equal(ret_payload.samples, payload))

    def test_structure_with_bit_fields(self) -> None:
        # two 4 bit members share the only byte of the structure,
        # like the bit fields of CAN bus logging frames
        t = np.arange(3, dtype="<f8")
        record = np.zeros(3, dtype=[("frame.low", "u1"), ("frame.high", "u1")])
        record["frame.low"] = [0x21, 0x43, 0x65]

        with MDF(version="4.10") as mdf:
            mdf.append(Signal(record, t, name="frame"))
            channels = mdf.groups[0].channels
            structure, low, high = channels[1], channels[2], channels[3]
            structure.bit_count = 8
            low.bit_count = 4
            high.byte_offset = low.byte_offset
            high.bit_offset = 4
            high.bit_count = 4
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "bit_fields.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            for samples in (mdf.get("frame").samples, mdf.select(["frame"])[0].samples):
                np.testing.assert_array_equal(samples["frame.low"], [1, 3, 5])
                np.testing.assert_array_equal(samples["frame.high"], [2, 4, 6])

    def test_structure_with_bit_fields_of_the_same_name(self) -> None:
        # without the source both bit fields are named "frame", the field
        # names follow the structure dtype as for byte aligned members
        t = np.arange(3, dtype="<f8")
        record = np.zeros(3, dtype=[("frame.low", "u1"), ("frame.high", "u1")])
        record["frame.low"] = [0x21, 0x43, 0x65]

        with MDF(version="4.10") as mdf:
            mdf.append(Signal(record, t, name="frame"))
            channels = mdf.groups[0].channels
            structure, low, high = channels[1], channels[2], channels[3]
            structure.bit_count = 8
            low.bit_count = 4
            high.byte_offset = low.byte_offset
            high.bit_offset = 4
            high.bit_count = 4
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "bit_fields_same_name.mf4", overwrite=True)

        with MDF(outfile, remove_source_from_channel_names=True) as mdf:
            for samples in (mdf.get(group=0, index=1).samples, mdf.select([(None, 0, 1)])[0].samples):
                self.assertEqual(samples.dtype.names, ("low", "high"))
                np.testing.assert_array_equal(samples["low"], [1, 3, 5])
                np.testing.assert_array_equal(samples["high"], [2, 4, 6])

    def test_structure_bit_field_members_from_dtype_metadata(self) -> None:
        """
        Test Scope:
            Bit-field members of structure channels, declared with numpy dtype metadata.
        Preconditions:
            - A structure "S" with a 32-bit member "S.ID", a 1-bit member "S.IDE" on bit 31 of "S.ID",
              and a 4-bit unsigned member "S.LO" and a 4-bit signed member "S.HI" sharing one byte.
            - A structure "W" whose only bit field is an 8-bit member "W.A" in a 16-bit field.
            - A scalar signal "P" whose dtype carries the same metadata as "S.IDE".
        Events:
            Append the three signals to an MDF 4.10 object, save it and open it again.
        Evaluate:
            - Each member, read alone and as a field of its structure, has its bit-field value after
              append and after reloading.
            - "P" keeps its full values.
            - After reloading, the member channels of "S" have the numpy field byte offsets and the
              metadata bit offsets and bit counts.
        """
        ide = np.dtype("u1", metadata={"bit_offset": 7, "bit_count": 1})
        dtype = np.dtype(
            {
                "names": ["S.ID", "S.IDE", "S.LO", "S.HI"],
                "formats": [
                    "<u4",
                    ide,
                    np.dtype("u1", metadata={"bit_count": 4}),
                    np.dtype("i1", metadata={"bit_offset": 4}),
                ],
                "offsets": [0, 3, 4, 4],
                "itemsize": 5,
            }
        )
        ids = [0x123, 0x80000456, 0x7FF, 0x9ABCDEF0]
        lo = [1, 15, 0, 7]
        hi = [-8, 7, -1, 0]
        s_samples = np.zeros(4, dtype=dtype)
        s_samples["S.ID"] = ids
        s_samples["S.LO"] = np.array(lo, dtype="u1") | (np.array(hi, dtype="i1").view("u1") << 4)
        w_samples = np.zeros(4, dtype=[("W.A", np.dtype("<u2", metadata={"bit_count": 8})), ("W.B", "u1")])
        w_samples["W.A"] = [0x1234, 0xABCD, 0x00FF, 0xFF00]
        p_samples = np.array([0, 0x80, 0x81, 1], dtype=ide)
        expected = {
            "S.ID": ids,
            "S.IDE": [value >> 31 for value in ids],
            "S.LO": lo,
            "S.HI": hi,
            "W.A": [0x34, 0xCD, 0xFF, 0x00],
        }
        t = np.arange(4, dtype="<f8")

        mdf = MDF(version="4.10")
        mdf.append([Signal(s_samples, t, name="S"), Signal(w_samples, t, name="W"), Signal(p_samples, t, name="P")])
        structures = {"S": mdf.get("S").samples, "W": mdf.get("W").samples}
        for name, values in expected.items():
            self.assertEqual(mdf.get(name).samples.tolist(), values)
            self.assertEqual(structures[name[0]][name].tolist(), values)
        self.assertEqual(mdf.get("P").samples.tolist(), [0, 0x80, 0x81, 1])

        outfile = mdf.save(Path(TestMDF4.tempdir.name) / "bit_fields_from_metadata.mf4", overwrite=True)
        mdf.close()

        with MDF(outfile) as reloaded:
            structures = {"S": reloaded.get("S").samples, "W": reloaded.get("W").samples}
            for name, values in expected.items():
                self.assertEqual(reloaded.get(name).samples.tolist(), values)
                self.assertEqual(structures[name[0]][name].tolist(), values)

            group_index, channel_index = reloaded.whereis("S")[0]
            structure = reloaded.groups[group_index].channels[channel_index]
            layout = {
                member.name: (member.byte_offset - structure.byte_offset, member.bit_offset, member.bit_count)
                for member in structure.composition
                if isinstance(member, v4b.Channel)
            }
            self.assertEqual(layout, {"S.ID": (0, 0, 32), "S.IDE": (3, 7, 1), "S.LO": (4, 0, 4), "S.HI": (4, 4, 4)})

    def test_structure_invalid_bit_field_metadata(self) -> None:
        """
        Test Scope:
            Rejection of bit-field metadata that a channel block cannot represent.
        Preconditions:
            Structured arrays whose second member declares a bit field on a float field, with a bit
            offset above 7 or not an integer, with zero bits or more bits than the field holds, on a
            multi-byte big-endian field, on a float member of a nested structure, or on a sub-array
            member, and a valid channel "ok".
        Events:
            Append each structured array to one MDF 4.10 object, then append "ok", save the file and
            open it again.
        Evaluate:
            - Each append of a structured array raises MdfException.
            - The saved file holds only the time channel and "ok".
        """
        invalid = {
            "float field": np.dtype("<f4", metadata={"bit_count": 3}),
            "bit offset above 7": np.dtype("<u2", metadata={"bit_offset": 8, "bit_count": 1}),
            "non-integer bit offset": np.dtype("u1", metadata={"bit_offset": 6.5, "bit_count": 1}),
            "zero bits": np.dtype("u1", metadata={"bit_count": 0}),
            "too many bits": np.dtype("u1", metadata={"bit_offset": 6, "bit_count": 3}),
            "big-endian field": np.dtype(">u2", metadata={"bit_offset": 1, "bit_count": 3}),
            "nested member": np.dtype([("Y.A", np.dtype("<f4", metadata={"bit_count": 3}))]),
            "sub-array field": np.dtype((np.dtype("u1", metadata={"bit_count": 3}), (2,))),
        }
        t = np.arange(2, dtype="<f8")
        mdf = MDF(version="4.10")
        for label, member in invalid.items():
            with self.subTest(label):
                samples = np.zeros(2, dtype=[("X.A", "u1"), ("X.B", member)])
                with self.assertRaises(MdfException):
                    mdf.append([Signal(samples, t, name="X")])

        mdf.append([Signal(np.arange(2, dtype="u2"), t, name="ok")])
        outfile = mdf.save(Path(TestMDF4.tempdir.name) / "rejected_bit_fields.mf4", overwrite=True)
        mdf.close()

        with MDF(outfile) as reloaded:
            self.assertEqual(set(reloaded.channels_db), {"time", "ok"})

    def test_structure_with_24_bit_and_virtual_members(self) -> None:
        # the record bytes of a 24 bit member include the next byte and
        # a virtual member has no bytes, its value is the record index
        t = np.arange(3, dtype="<f8")
        record = np.zeros(3, dtype=[("frame.count", "<u4"), ("frame.index", "<u8")])
        record["frame.count"] = [0xAA000001, 0xAA000002, 0xAA000003]
        record["frame.index"] = 9

        with MDF(version="4.10") as mdf:
            mdf.append(Signal(record, t, name="frame"))
            channels = mdf.groups[0].channels
            count, index = channels[2], channels[3]
            count.bit_count = 24
            index.channel_type = v4c.CHANNEL_TYPE_VIRTUAL
            index.bit_count = 0
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "24_bit_and_virtual.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            for samples in (mdf.get("frame").samples, mdf.select(["frame"])[0].samples):
                np.testing.assert_array_equal(samples["frame.count"], [1, 2, 3])
                np.testing.assert_array_equal(samples["frame.index"], [0, 1, 2])

    def test_appended_structure(self) -> None:
        # filter and to_dataframe(channels=...) append the structure to a new file in memory
        t = np.arange(3, dtype="<f8")
        record = np.zeros(3, dtype=[("frame.a", "<u2"), ("frame.b", "u1")])
        record["frame.a"] = [10, 20, 30]
        record["frame.b"] = [1, 2, 3]

        with MDF(version="4.10") as mdf:
            mdf.append(Signal(record, t, name="frame"))
            np.testing.assert_array_equal(mdf.get("frame").samples, record)
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "structure.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            df = mdf.to_dataframe(channels=["frame"])
            self.assertEqual(list(df.columns), ["frame.frame.a", "frame.frame.b", "frame.a", "frame.b"])
            self.assertEqual(df["frame.b"].tolist(), [1, 2, 3])
            self.assertEqual(df["frame.frame.a"].tolist(), [10, 20, 30])

    def test_extend_structure_invalidation_bits(self) -> None:
        # append gives the structure and each member a bit, extend gets one mask per signal
        t = np.arange(4, dtype="<f8")
        invalid = np.array([False, True, False, True])
        record = np.zeros(4, dtype=[("frame.a", "u1"), ("frame.b", "<u4")])
        record["frame.b"] = [10, 11, 12, 13]
        plain = np.arange(4, dtype=np.int16)
        raw = {"plain": ~invalid, "frame": invalid}

        # the first case writes the file, the others read its masks, which keep their origin
        for case in ("raw", "extend from file", "append from file"):
            with self.subTest(case), MDF(version="4.10") as mdf:
                if case != "raw":
                    with MDF(Path(TestMDF4.tempdir.name) / "extended_raw.mf4") as source:
                        from_file = {
                            name: source.get(name, ignore_invalidation_bits=True).invalidation_bits for name in raw
                        }
                first = from_file if case == "append from file" else raw
                rest = from_file if case == "extend from file" else raw
                mdf.append(
                    [
                        Signal(record[:2], t[:2], name="frame", invalidation_bits=first["frame"][:2]),
                        Signal(plain[:2], t[:2], name="plain", invalidation_bits=first["plain"][:2]),
                    ]
                )
                mdf.extend(0, [(t[2:], None), (record[2:], rest["frame"][2:]), (plain[2:], rest["plain"][2:])])
                name = case.replace(" ", "_")
                outfile = mdf.save(Path(TestMDF4.tempdir.name) / f"extended_{name}.mf4", overwrite=True)

                with MDF(outfile) as saved:
                    self.assertEqual(saved.get("frame").samples["frame.b"].tolist(), [10, 12])
                    np.testing.assert_array_equal(
                        saved.get("frame.b").samples, np.array([10, 12], dtype="<u4"), strict=True
                    )
                    np.testing.assert_array_equal(
                        saved.get("plain").samples, np.array([1, 3], dtype=np.int16), strict=True
                    )

    def test_nested_structure_save(self) -> None:
        t = np.arange(3, dtype="<f8")
        raw = np.array([0, 1, 2], dtype=np.uint8)
        inner = np.rec.fromarrays([raw], dtype=[("outer.inner.x", "u1")])
        nested = np.rec.fromarrays([inner, raw * 2], dtype=[("outer.inner", inner.dtype), ("outer.plain", "u1")])

        with MDF(version="4.10") as mdf:
            mdf.append(Signal(nested, t, name="outer"))
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "nested.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            np.testing.assert_array_equal(mdf.get("outer.plain").samples, [0, 2, 4])
            self.assertEqual(len(mdf.select(["outer"])[0].samples), 3)

    def test_padded_structure(self) -> None:
        # numpy pads "s.sub" to 8 bytes, the members are written back to back in 9 bytes
        t = np.arange(4, dtype="<f8")
        inner = np.dtype({"names": ["s.sub.a", "s.sub.b"], "formats": ["<u4", "u1"], "offsets": [0, 4], "itemsize": 8})
        record = np.zeros(4, dtype=[("s.sub", inner), ("s.x", "<f4")])
        record["s.sub"]["s.sub.a"] = [10, 20, 30, 40]
        record["s.x"] = t / 2

        with MDF(version="4.10") as mdf:
            mdf.append(Signal(record, t, name="s"))
            with mdf.cut(start=1, stop=2) as cut:
                np.testing.assert_array_equal(cut.get("s").samples["s.sub"]["s.sub.a"], [20, 30])
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "padded.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            np.testing.assert_array_equal(mdf.get("s").samples["s.x"], t / 2)
            address = next(ch.address for ch in mdf.groups[0].channels if ch.name == "s")

        # 8.8 and earlier write the padded size as bit_count of "s", beyond the end of the record
        with open(outfile, "r+b") as f:
            f.seek(address + 16)
            (links_nr,) = struct.unpack("<Q", f.read(8))
            f.seek(address + 24 + 8 * links_nr + 8)
            f.write(struct.pack("<I", record.itemsize * 8))

        with MDF(outfile) as mdf:
            for samples in (mdf.get("s").samples, mdf.select(["s"])[0].samples):
                np.testing.assert_array_equal(samples["s.sub"]["s.sub.a"], [10, 20, 30, 40])
                np.testing.assert_array_equal(samples["s.x"], t / 2)

    def test_structure_member_invalidation_bits(self) -> None:
        # the bit fields are read member by member, an invalid member sample
        # must not drop the record, only the invalidation bit of the structure
        t = np.arange(3, dtype="<f8")
        record = np.zeros(3, dtype=[("frame.low", "u1"), ("frame.high", "u1")])
        record["frame.low"] = [0x21, 0x43, 0x65]
        invalid = np.array([False, True, False])
        masked = Signal(np.zeros(3, dtype="u1"), t, name="masked", invalidation_bits=invalid)
        low_values, high_values = np.array([1, 3, 5], dtype="u1"), np.array([2, 4, 6], dtype="u1")

        for structure_bit in (False, True):
            with MDF(version="4.10") as mdf:
                mdf.append([Signal(record, t, name="frame"), masked], common_timebase=True)
                channels = mdf.groups[0].channels
                structure, low, high = channels[1], channels[2], channels[3]
                structure.bit_count = 8
                low.bit_count = 4
                high.byte_offset = low.byte_offset
                high.bit_offset = 4
                high.bit_count = 4
                for channel in (low, high, structure) if structure_bit else (low, high):
                    channel.flags = v4c.FLAG_CN_INVALIDATION_PRESENT
                    channel.pos_invalidation_bit = channels[4].pos_invalidation_bit
                outfile = mdf.save(Path(TestMDF4.tempdir.name) / "member_invalidation.mf4", overwrite=True)

            with self.subTest(structure_bit=structure_bit), MDF(outfile) as mdf:
                # one record per fragment, the first fragment has no invalid record
                mdf.configure(read_fragment_size=1)
                keep = ~invalid if structure_bit else slice(None)
                signal = mdf.get("frame")
                np.testing.assert_array_equal(signal.timestamps, t[keep], strict=True)
                np.testing.assert_array_equal(signal.samples["frame.low"], low_values[keep], strict=True)
                np.testing.assert_array_equal(signal.samples["frame.high"], high_values[keep], strict=True)
                np.testing.assert_array_equal(mdf.get("frame.low").samples, low_values[~invalid], strict=True)

    def test_structure_canopen_member(self) -> None:
        # the members of a structure with a bit field are read fragment by fragment,
        # the CANopen date has to be decoded in every fragment
        t = np.arange(3, dtype="<f8")
        record = np.zeros(3, dtype=[("frame.nibble", "u1"), ("frame.date", "(7,)u1")])
        record["frame.nibble"] = [0x21, 0x43, 0x65]
        record["frame.date"] = np.frombuffer(b"\x09\x00\x01\x82\x61\x02\x25" * 3, dtype="(7,)u1")

        with MDF(version="4.10") as mdf:
            mdf.append(Signal(record, t, name="frame"))
            channels = mdf.groups[0].channels
            channels[2].bit_count = 4
            channels[3].data_type = v4c.DATA_TYPE_CANOPEN_DATE
            channels[3].bit_count = 56
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "canopen_member.mf4", overwrite=True)

        nibbles = np.array([1, 3, 5], dtype="u1")
        with MDF(outfile) as mdf:
            mdf.configure(read_fragment_size=1)
            for signal in (mdf.get("frame"), mdf.get("frame"), mdf.select(["frame"])[0]):
                np.testing.assert_array_equal(signal.samples["frame.nibble"], nibbles, strict=True)
                date = signal.samples["frame.date"]
                self.assertEqual(date.dtype.names, v4c.CANOPEN_DATE_FIELDS)
                self.assertEqual(date[0].tolist(), (9, 1, 2, 1, 2, 37, 1, 3))

    def test_virtual_channel_keeps_values(self) -> None:
        # a virtual data channel has no bits in the record (cn_bit_count 0) and
        # its raw value is the record index. Copying it to a new file stores
        # these values in a normal channel, which needs a real bit count.
        timestamps = np.arange(5) * 0.5
        with MDF(version="4.10") as mdf:
            mdf.append([Signal(np.zeros(5, "<u4"), timestamps, name="down", conversion={"a": -1.0, "b": 100.0})])
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "virtual.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            address = mdf.groups[0].channels[1].address

        # change cn_type to virtual and cn_bit_count to 0
        with open(outfile, "r+b") as stream:
            stream.seek(address + 16)
            links_nr = int.from_bytes(stream.read(8), "little")
            stream.seek(address + 24 + 8 * links_nr)
            stream.write(bytes([v4c.CHANNEL_TYPE_VIRTUAL]))
            stream.seek(7, 1)
            stream.write(bytes(4))

        expected = 100.0 - np.arange(5)
        with MDF(outfile) as mdf:
            np.testing.assert_array_equal(mdf.get("down").samples, expected, strict=True)
            np.testing.assert_array_equal(mdf.cut(start=1.0).get("down").samples, expected[2:], strict=True)

            for version in ("4.10", "3.30"):
                with self.subTest(version=version):
                    converted = mdf.convert(version)
                    np.testing.assert_array_equal(converted.get("down").samples, expected, strict=True)
                    copy = converted.save(Path(TestMDF4.tempdir.name) / "virtual_copy", overwrite=True)
                    with MDF(copy) as copy_mdf:
                        np.testing.assert_array_equal(copy_mdf.get("down").samples, expected, strict=True)

            raw = mdf.get("down", raw=True)

        # 4.20 files opened with columnar_storage=True append column oriented groups
        with MDF(version="4.20") as mdf:
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "virtual_column", overwrite=True)
        with MDF(outfile, columnar_storage=True) as mdf:
            mdf.append([raw])
            np.testing.assert_array_equal(mdf.get("down").samples, expected, strict=True)

    def test_append_plain_2d_array(self) -> None:
        timestamps = np.arange(5, dtype="f8")
        samples = np.arange(15, dtype="<f8").reshape(5, 3)

        with MDF(version="4.10") as mdf:
            mdf.append(
                [
                    Signal(samples, timestamps, name="arr"),
                    Signal(timestamps * 2, timestamps, name="x"),
                    Signal(samples[:, :1], timestamps, name="col"),
                ]
            )
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "plain_2d.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            self.assertTrue(np.array_equal(mdf.get("arr").samples["arr"], samples))
            self.assertTrue(np.array_equal(mdf.get("x").samples, timestamps * 2))
            # a column vector stays a scalar channel
            np.testing.assert_array_equal(mdf.get("col").samples, samples[:, 0], strict=True)

    def test_event_with_nil_scope(self) -> None:
        # ETAS mdfCombine writes events with a single NIL scope link
        path = Path(self.tempdir.name) / "event_nil_scope.mf4"
        with MDF(version="4.10") as mdf:
            mdf.append([Signal(np.arange(5.0), np.arange(5.0), name="x")])
            mdf.events.append(EventBlock(scope_0_addr=0))
            mdf.save(path, overwrite=True)

        resaved = Path(self.tempdir.name) / "event_nil_scope_resaved.mf4"
        with MDF(path) as mdf:
            self.assertEqual(mdf.events[0].scopes, [])
            self.assertTrue(np.array_equal(mdf.get("x").samples, np.arange(5.0)))
            mdf.save(resaved, overwrite=True)

        with MDF(resaved) as mdf:
            self.assertEqual(len(mdf.events), 1)
            self.assertEqual(mdf.events[0].scope_nr, 0)

        # a NIL link before a valid one: the block keeps the valid link
        event = EventBlock(scope_0_addr=0, scope_1_addr=0x100)
        event.update_references({}, {0x100: 0})
        self.assertEqual(event.scopes, [0])
        self.assertEqual(event.scope_nr, 1)
        block = bytes(event)
        self.assertEqual(len(block), event.block_len)
        self.assertEqual(struct.unpack_from("<Q", block, 24 + 5 * 8)[0], 0x100)

    def test_save_event_with_attachment(self) -> None:
        path = Path(self.tempdir.name) / "event_attachment.mf4"
        with MDF(version="4.20") as mdf:
            mdf.append([Signal(np.arange(5.0), np.arange(5.0), name="x")])
            mdf.attach(b"note", file_name="note.txt", compression=False)
            mdf.save(path, overwrite=True)

        # link an event to the attachment, leave a NIL attachment link and give it a
        # group name, as other writers do
        with MDF(path) as mdf:
            event = EventBlock(range_type=v4c.EVENT_RANGE_TYPE_BEGINNING)
            event.attachment_nr = 2
            event["attachment_0_addr"] = mdf.attachments[0].address
            event["attachment_1_addr"] = 0
            event.flags |= v4c.FLAG_EV_GROUP_NAME
            event.group_name = "group"
            event.links_nr += 3
            event.block_len += 24
            mdf.events.append(event)
            # the end of a range links the event that starts it
            range_end = EventBlock(range_type=v4c.EVENT_RANGE_TYPE_END)
            range_end.range_start = 0
            mdf.events.append(range_end)
            # a channel hierarchy link of the source, the CHBLOCKs are not written
            assert isinstance(mdf.header, v4b.HeaderBlock)
            mdf.header.channel_tree_addr = mdf.attachments[0].address
            mdf.attach(b"other", file_name="other.txt", compression=False)
            resaved = mdf.save(path.with_name("event_attachment_resaved.mf4"), overwrite=True)

        # save over the open file, the event must still point to valid blocks
        with MDF(resaved) as mdf:
            mdf.save(resaved, overwrite=True)

        with MDF(resaved) as mdf:
            self.assertEqual(mdf.events[0].attachment_nr, 2)
            self.assertEqual(mdf.events[0]["attachment_0_addr"], mdf.attachments[0].address)
            self.assertEqual(mdf.events[0]["attachment_1_addr"], 0)
            self.assertEqual(mdf.extract_attachment(index=0)[0], b"note")
            self.assertEqual(mdf.events[0].group_name, "group")
            self.assertEqual(mdf.events[1].range_start, 0)
            self.assertEqual(mdf.events[1].range_start_ev_addr, mdf.events[0].address)
            assert isinstance(mdf.header, v4b.HeaderBlock)
            self.assertEqual(mdf.header.channel_tree_addr, 0)

            # cut and resample do not copy event attachments, their events keep no link
            for name, out in (("cut", mdf.cut(start=1.0)), ("resample", mdf.resample(0.5))):
                with out:
                    out_path = out.save(path.with_name(f"event_attachment_{name}.mf4"), overwrite=True)
                with MDF(out_path) as copy:
                    self.assertEqual(len(copy.events), 2)
                    self.assertEqual(copy.events[0].attachment_nr, 0)
            self.assertEqual(mdf.events[0]["attachment_0_addr"], mdf.attachments[0].address)

    def test_unit_in_md_block(self) -> None:
        # MDF 4 allows the unit of a channel or conversion to be an MDBLOCK
        # with CNunit or CCunit XML instead of a TXBLOCK (unreleased mdflib wrote
        # it that way). The unit is the text of its <TX> element, not the XML.
        with MDF(version="4.10") as mdf:
            mdf.append(
                Signal(
                    np.arange(3, dtype=np.float64),
                    timestamps=[0.0, 1.0, 2.0],
                    name="speed",
                    unit="km/h",
                    conversion={"a": 2.0, "b": 0.0, "unit": "km/h"},
                )
            )
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "md_unit.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            channel = mdf.groups[0].channels[1]
            conversion = channel.conversion
            assert conversion is not None
            # the unit is the 7th link of a CNBLOCK and the 2nd link of a CCBLOCK
            unit_links = {channel.address + 24 + 6 * 8: "CNunit", conversion.address + 24 + 8: "CCunit"}

        # append an MDBLOCK for each unit and point the unit link at it,
        # an empty <TX> element means no unit
        original = Path(outfile).read_bytes()
        for unit in ("km/h", ""):
            data = bytearray(original)
            for link, tag in unit_links.items():
                tx_address = int.from_bytes(data[link : link + 8], "little")
                self.assertEqual(data[tx_address : tx_address + 4], b"##TX")
                data += bytes(-len(data) % 8)
                md_address = len(data)
                data += bytes(TextBlock(text=f"<{tag}><TX>{unit}</TX></{tag}>", meta=True))
                data[link : link + 8] = md_address.to_bytes(8, "little")
            Path(outfile).write_bytes(data)

            # a file name is read through mmap, a file object is not
            for source in (outfile, BytesIO(data)):
                with MDF(source) as mdf:
                    channel = mdf.groups[0].channels[1]
                    conversion = channel.conversion
                    assert conversion is not None
                    self.assertEqual(channel.unit, unit)
                    self.assertEqual(conversion.unit, unit)
                    self.assertEqual(mdf.get("speed").unit, unit)
                    self.assertEqual(mdf.select(["speed"])[0].unit, unit)

    def test_unit_only_in_conversion(self) -> None:
        # a NIL unit link in the CNBLOCK means the unit of the conversion rule
        # applies, a link to an empty text means the channel has no unit
        with MDF(version="4.10") as mdf:
            mdf.append(
                [
                    Signal(
                        np.arange(3, dtype=np.uint32),
                        timestamps=[0.0, 1.0, 2.0],
                        name=name,
                        conversion={"a": 0.5, "b": 0.0, "unit": "V"},
                    )
                    for name in ("voltage", "unitless")
                ]
            )
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "cc_unit.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            link = mdf.groups[0].channels[2].address + 24 + 6 * 8

        # point the unit link of the second channel at an empty TXBLOCK
        data = bytearray(Path(outfile).read_bytes())
        self.assertEqual(int.from_bytes(data[link : link + 8], "little"), 0)
        data += bytes(-len(data) % 8)
        data[link : link + 8] = len(data).to_bytes(8, "little")
        data += bytes(TextBlock(text="", meta=False))
        Path(outfile).write_bytes(data)

        with MDF(outfile) as mdf:
            self.assertEqual(mdf.get("voltage").unit, "V")
            self.assertEqual(mdf.get("unitless").unit, "")

    def test_structure_member_conversions(self) -> None:
        # the conversions belong to the structure members, not to the structure
        linear = from_dict({"a": 2.0, "b": 1.0})
        text = from_dict({"val_0": 0, "text_0": b"Off", "val_1": 1, "text_1": b"On"})
        raw = np.array([0, 1, 2], dtype=np.uint8)
        samples = np.rec.fromarrays(
            [raw, raw % 2],
            dtype=[
                ("frame.scaled", np.dtype(np.uint8, metadata={"conversion": linear})),
                ("frame.state", np.dtype(np.uint8, metadata={"conversion": text})),
            ],
        )
        lookup = np.zeros(3, dtype=[("lookup", "<f4", (2,)), ("axis", "<f8", (2,))])
        with MDF(version="4.10") as mdf:
            mdf.append([Signal(samples, timestamps=[0.0, 1.0, 2.0], name="frame")])
            mdf.append([Signal(lookup, timestamps=[0.0, 1.0, 2.0], name="lookup")])
            outfile = mdf.save(Path(TestMDF4.tempdir.name) / "structure.mf4", overwrite=True)

        with MDF(outfile) as mdf:
            structure = mdf.get("frame").samples
            selected = mdf.select(["frame"])[0].samples
            df = mdf.to_dataframe()
            chunk = next(mdf.iter_to_dataframe())
            # an array channel is not a structure and keeps its axes
            axes = mdf.select(["lookup"])[0].samples.dtype["lookup"].metadata["axes"]

        self.assertEqual([axis["type"] for axis in axes], ["REF_AXIS"])

        for way, scaled, state in (
            ("get", structure["frame.scaled"], structure["frame.state"]),
            ("select", selected["frame.scaled"], selected["frame.state"]),
            ("to_dataframe", df["frame.frame.scaled"].to_numpy(), df["frame.frame.state"]),
            ("iter_to_dataframe", chunk["frame.frame.scaled"].to_numpy(), chunk["frame.frame.state"]),
        ):
            with self.subTest(way=way):
                np.testing.assert_array_equal(scaled, [1.0, 3.0, 5.0], strict=True)
                self.assertEqual(list(state), [b"Off", b"On", b"Off"])

    @unittest.skip("temporary skip")
    def test_channel_with_boolean_array(self) -> None:
        timestamps = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32)

        samples = [np.ones((5, 2), dtype=np.uint8)]
        types = [("boolean_array_channel", "(2, )<u1")]
        record = np.rec.fromarrays(samples, dtype=np.dtype(types))
        boolean_array_channel = Signal(
            record,
            timestamps=timestamps,
            name="boolean_array_channel",
        )

        mdf4 = MDF(version="4.10")
        mdf4.append(signals=[boolean_array_channel])
        # set bit count to 1 to indicate that each uint8 value is a boolean flag in boolean_array_channel
        mdf4.groups[0].channels[1].bit_count = 1
        signal = mdf4.select([("boolean_array_channel", 0, 1)])[0]

        self.assertTrue((record == signal.samples).all())

    @unittest.skipIf(importlib.util.find_spec("pyarrow") is None, "pyarrow is not installed")
    def test_append_dataframe_text_columns_with_missing_value(self) -> None:
        df = DataFrame(
            {"text": ["München", None, "Aus"], "bytes": [b"Ein", None, b"Aus"]},
            index=[0.0, 0.25, 0.5],
        ).astype({"text": "string[pyarrow]", "bytes": "binary[pyarrow]"})

        with MDF(version="4.10") as mdf:
            mdf.append(df)
            self.assertEqual(mdf.get("text").samples.tolist(), ["München".encode(), b"<NA>", b"Aus"])
            self.assertEqual(mdf.get("bytes").samples.tolist(), [b"Ein", b"<NA>", b"Aus"])

    def test_append_dataframe_text_columns_are_utf_8(self) -> None:
        texts = ["München", "Aus", "Störung"]
        encoded = [text.encode("utf-8") for text in texts]
        df = DataFrame({"str_column": texts, "bytes_column": encoded}, index=[0.0, 0.25, 0.5])

        with MDF(version="4.10") as mdf:
            mdf.append(df)
            path = mdf.save(Path(self.tempdir.name) / "dataframe_text.mf4", overwrite=True)

        with MDF(path) as mdf:
            for name in ("str_column", "bytes_column"):
                group, index = mdf.whereis(name)[0]
                self.assertEqual(mdf.groups[group].channels[index].data_type, v4c.DATA_TYPE_STRING_UTF_8)
                self.assertEqual(mdf.get(name).samples.tolist(), encoded)

        with MDF(version="4.10") as mdf, self.assertRaises(UnicodeDecodeError):
            mdf.append(DataFrame({"latin_1": ["München".encode("latin-1")]}))

    def test_append_dataframe_writes_records_once(self) -> None:
        df = DataFrame({"value": np.arange(1000, dtype=np.float64)}, index=np.arange(1000) * 0.1)
        with MDF(version="4.10") as mdf:
            start = mdf._mdf._tempfile.seek(0, 2)
            mdf.append(df)
            # one record per row: float64 time and float64 value
            block = mdf._mdf.groups[0].data_blocks[0]
            self.assertEqual(block.original_size, 1000 * 16)
            self.assertEqual(mdf._mdf._tempfile.seek(0, 2) - start, block.compressed_size)

    def test_save_with_data_block_limit(self) -> None:
        """Regression for #1298: save must tolerate DataBlockInfo.block_limit.

        When block_limit truncates a data block without shrinking original_size,
        ``_load_data`` used to assign a short slice into a full-size memoryview
        and raise ValueError during ``save`` (introduced by 71f03b74).
        """
        n = 20_000
        t = np.arange(n, dtype=np.float64) * 0.001
        samples = np.sin(t).astype(np.float64)
        record_size = 16  # time float64 + signal float64
        keep_cycles = 5_000
        block_limit = keep_cycles * record_size

        for compression in (0, 1, 2):
            with self.subTest(compression=compression, invalidation=False):
                mdf = MDF(version="4.10")
                mdf.configure(write_fragment_size=64 * 1024)
                mdf.append([Signal(samples, t, name="x", unit="V")], common_timebase=True)

                info = mdf.groups[0].data_blocks[0]
                self.assertGreater(info.original_size, block_limit)
                info.block_limit = block_limit
                mdf.groups[0].channel_group.cycles_nr = keep_cycles

                outfile = Path(self.tempdir.name) / f"block_limit_{compression}.mf4"
                mdf.save(outfile, overwrite=True, compression=compression)
                mdf.close()

                with MDF(outfile) as reopened:
                    ret = reopened.get("x")
                self.assertEqual(len(ret.samples), keep_cycles)
                self.assertTrue(np.allclose(ret.samples, samples[:keep_cycles]))

        # With invalidation bits (inline, non-LD): record grows by invalidation bytes.
        for compression in (0, 1, 2):
            with self.subTest(compression=compression, invalidation=True):
                mdf = MDF(version="4.10")
                mdf.configure(write_fragment_size=64 * 1024)
                sig = Signal(samples, t, name="x", unit="V")
                sig.invalidation_bits = np.zeros(n, dtype=bool)
                sig.invalidation_bits[::100] = True
                mdf.append([sig], common_timebase=True)

                gp = mdf.groups[0]
                samples_byte_nr = gp.channel_group.samples_byte_nr
                invalidation_bytes_nr = gp.channel_group.invalidation_bytes_nr
                self.assertGreater(invalidation_bytes_nr, 0)
                record_size_inval = samples_byte_nr + invalidation_bytes_nr
                keep = 5_000
                limit = keep * record_size_inval

                info = gp.data_blocks[0]
                self.assertGreater(info.original_size, limit)
                info.block_limit = limit
                gp.channel_group.cycles_nr = keep

                outfile = Path(self.tempdir.name) / f"block_limit_inval_{compression}.mf4"
                mdf.save(outfile, overwrite=True, compression=compression)
                mdf.close()

                with MDF(outfile) as reopened:
                    ret = reopened.get("x")
                # get() drops samples marked invalid; 1-in-100 were flagged above
                expected = samples[:keep][~sig.invalidation_bits[:keep]]
                self.assertEqual(len(ret.samples), len(expected))
                self.assertTrue(np.allclose(ret.samples, expected))

    def test_save_without_fragments_with_read_fragment_size(self) -> None:
        samples = np.arange(500, dtype=np.float64)
        with MDF(version="4.10") as mdf:
            mdf.append(Signal(samples, samples * 0.01, name="sig"))
            mdf.configure(read_fragment_size=2048, write_fragment_size=0)
            path = mdf.save(Path(self.tempdir.name) / "single.mf4", overwrite=True)
            self.assertEqual(mdf._mdf._read_fragment_size, 2048)

        with MDF(path) as mdf:
            self.assertTrue(np.array_equal(mdf.get("sig").samples, samples))

    def test_concatenate_different_channel_names(self) -> None:
        t = np.arange(3, dtype="f8")
        with MDF() as first, MDF() as second:
            first.append(Signal(t, t, name="a"))
            second.append(Signal(t, t, name="b"))
            with self.assertRaisesRegex(MdfException, "different channels"):
                MDF.concatenate([first, second])

    def test_export_csv_can_frames(self) -> None:
        timestamps = np.array([0.0, 1.0])
        data_bytes = np.array([[0x86, 0, 0x13, 0xFF, 0x7D, 0xAD, 0x19, 0xFF], range(8)], dtype="u1")
        with MDF(version="4.10") as mdf:
            # two CAN groups, the second stores its ID as a linear conversion (float64 samples)
            conversions: list[tuple[int, dict[str, object] | None]] = [(0x18FEDF00, None), (0, {"a": 0.0, "b": 0x7E4})]
            for raw_id, conversion in conversions:
                mdf.append(
                    [
                        Signal(np.full(2, raw_id, "<u4"), timestamps, name="CAN_DataFrame.ID", conversion=conversion),
                        Signal(data_bytes, timestamps, name="CAN_DataFrame.DataBytes"),
                        Signal(np.full(2, 8, "u1"), timestamps, name="CAN_DataFrame.DLC"),
                    ]
                )
            names = ["CAN_DataFrame.ID", "CAN_DataFrame.DataBytes", "CAN_DataFrame.DLC"]
            bytes_rows = ["86 00 13 FF 7D AD 19 FF", "00 01 02 03 04 05 06 07"]
            first, second = ([[can_id, row, "8"] for row in bytes_rows] for can_id in ("18FEDF00", "7E4"))

            for single_time_base in (True, False):
                with self.subTest(single_time_base=single_time_base):
                    path = Path(self.tempdir.name) / f"can_{single_time_base}.csv"
                    mdf.export("csv", filename=path, single_time_base=single_time_base)
                    rows: list[list[str]] = []
                    for group_path in sorted(path.parent.glob(f"{path.stem}*.csv")):
                        with open(group_path, newline="") as csv_file:
                            rows.extend(row[1:] for row in csv.reader(csv_file))

                    if single_time_base:
                        header = names + [f"{name}_0" for name in names]
                        expected = [header] + [a + b for a, b in zip(first, second, strict=True)]
                    else:
                        expected = [names, *first, names, *second]
                    self.assertEqual(rows, expected)

    def test_export_csv_missing_can_id(self) -> None:
        with MDF(version="4.10") as mdf:
            mdf.append(Signal(np.array([0x7E0, np.nan]), [0.0, 1.0], name="CAN_DataFrame.ID"))
            for single_time_base in (True, False):
                with self.subTest(single_time_base=single_time_base):
                    path = Path(self.tempdir.name) / f"missing_id_{single_time_base}.csv"
                    mdf.export("csv", filename=path, single_time_base=single_time_base)
                    path = next(path.parent.glob(f"{path.stem}*.csv"))
                    with open(path, newline="") as csv_file:
                        rows = list(csv.DictReader(csv_file))
                    self.assertEqual([row["CAN_DataFrame.ID"] for row in rows], ["7E0", "nan"])

    def test_columnar_master_writeable(self) -> None:
        t = np.arange(500, dtype="f8") * 0.01
        with MDF(version="4.20", columnar_storage=True) as mdf:  # type: ignore[call-arg]
            mdf.append(Signal(t * 2, t, name="sig"))
            path = mdf.save(Path(self.tempdir.name) / "columnar_master.mf4", overwrite=True)

        with MDF(path) as mdf:
            self.assertTrue(mdf.get(group=0, index=0).timestamps.flags.writeable)
            mdf.configure(read_fragment_size=3000)
            for sig in mdf.iter_get(group=0, index=0):
                self.assertTrue(sig.timestamps.flags.writeable)

    def test_same_block_address_in_file_and_temporary_file(self) -> None:
        """Cached blocks of the file must not be used for appended groups."""
        t = np.arange(1000, dtype=np.float64)
        path = Path(self.tempdir.name) / "same_address.mf4"
        with MDF(version="4.10") as mdf:
            mdf.append(Signal(np.full(1000, 1.0), t, name="a"))
            mdf.save(path, overwrite=True)

        with MDF(path) as mdf:
            address = next(mdf.groups[0].get_data_blocks()).address
            # pad the temporary file, so that the next block gets the same address
            tempfile_size = mdf._mdf._tempfile.seek(0, 2)
            mdf._mdf._tempfile.write(b"\0" * (address - tempfile_size))
            mdf.append(Signal(np.full(1000, 2.0), t, name="b"))
            self.assertEqual(next(mdf.groups[1].get_data_blocks()).address, address)

            self.assertTrue(np.array_equal(mdf.get("a").samples, np.full(1000, 1.0)))
            self.assertTrue(np.array_equal(mdf.get("b").samples, np.full(1000, 2.0)))

    def test_load_data_ld_separate_invalidation(self) -> None:
        """LD + separate invalidation must not reuse data original_size.

        When ``uses_ld`` stores invalidation in a separate DI block,
        ``_load_data`` used to overwrite the data block's ``original_size``
        with the invalidation block size, so only
        ``invalidation_bytes_nr * cycles`` bytes of sample data were kept.
        """
        n = 20_000
        t = np.arange(n, dtype=np.float64) * 0.001
        samples = np.sin(t).astype(np.float64)
        sig = Signal(samples, t, name="x", unit="V")
        sig.invalidation_bits = np.zeros(n, dtype=bool)
        sig.invalidation_bits[::100] = True

        # use_ld_blocks is only honored when opening an existing >=4.20 file
        seed = Path(self.tempdir.name) / "ld_inval_seed.mf4"
        with MDF(version="4.20") as mdf:
            mdf.append(
                [Signal(samples[:10], t[:10], name="seed")],
                common_timebase=True,
            )
            mdf.save(seed, overwrite=True)

        with MDF(seed, use_ld_blocks=True) as mdf:
            mdf.configure(write_fragment_size=64 * 1024)
            mdf.append([sig], common_timebase=True)
            gp = next(g for g in mdf.groups if any(ch.name == "x" for ch in g.channels))
            self.assertTrue(gp.uses_ld)
            self.assertGreater(gp.channel_group.invalidation_bytes_nr, 0)
            info = gp.data_blocks[0]
            self.assertIsNotNone(info.invalidation_block)
            self.assertFalse(info.invalidation_block.all_valid)
            self.assertNotEqual(info.original_size, info.invalidation_block.original_size)

            frags = list(mdf._mdf._load_data(gp))
            total_data = sum(len(f.data) for f in frags if f.data is not None)
            total_inval = sum(len(f.invalidation_data) for f in frags if f.invalidation_data is not None)
            self.assertEqual(total_data, gp.channel_group.samples_byte_nr * n)
            self.assertEqual(total_inval, gp.channel_group.invalidation_bytes_nr * n)

            # Content check without going through get() (separate LD read bugs).
            data = b"".join(bytes(f.data) for f in frags if f.data is not None)
            recs = np.frombuffer(data, dtype=np.dtype([("t", "<f8"), ("x", "<f8")]))
            self.assertEqual(len(recs), n)
            self.assertTrue(np.allclose(recs["x"], samples))
            self.assertTrue(np.allclose(recs["t"], t))

            # Same path with block_limit truncation on data + invalidation.
            keep = 5_000
            info.block_limit = keep * gp.channel_group.samples_byte_nr
            info.invalidation_block.block_limit = keep * gp.channel_group.invalidation_bytes_nr
            gp.channel_group.cycles_nr = keep

            frags = list(mdf._mdf._load_data(gp))
            total_data = sum(len(f.data) for f in frags if f.data is not None)
            total_inval = sum(len(f.invalidation_data) for f in frags if f.invalidation_data is not None)
            self.assertEqual(total_data, gp.channel_group.samples_byte_nr * keep)
            self.assertEqual(total_inval, gp.channel_group.invalidation_bytes_nr * keep)
            data = b"".join(bytes(f.data) for f in frags if f.data is not None)
            recs = np.frombuffer(data, dtype=np.dtype([("t", "<f8"), ("x", "<f8")]))
            self.assertEqual(len(recs), keep)
            self.assertTrue(np.allclose(recs["x"], samples[:keep]))

    def test_get_master_fast_paths(self) -> None:
        timestamps = np.linspace(0.0, 4.99, 500)
        path = Path(self.tempdir.name) / "get_master_fast.mf4"
        # compression None keeps the appended data in the temporary file
        for use_ld in (False, True):
            for compression, use_native in ((2, False), (0, True), (None, True)):
                mdf = MDF(version="4.20", use_ld_blocks=use_ld)  # type: ignore[call-arg]
                mdf.append(Signal(np.arange(500, dtype=np.float32), timestamps, name="sig"))
                if compression is not None:
                    mdf.save(path, overwrite=True, compression=compression)
                    mdf.close()
                    mdf = MDF(path)
                with (
                    mdf,
                    patch("asammdf.blocks.mdf_v4.validate_blocks", return_value=use_native),
                    patch.object(mdf._mdf, "_load_data", side_effect=AssertionError("unexpected _load_data")),
                ):
                    self.assertEqual(mdf.groups[0].uses_ld, use_ld)
                    master = mdf.get_master(0)
                np.testing.assert_array_equal(master, timestamps, strict=True)
                self.assertTrue(master.flags.writeable)


if __name__ == "__main__":
    unittest.main()
