#!/usr/bin/env python
from pathlib import Path
import sys
import tempfile
import tracemalloc
from typing import Any
import unittest

import numpy as np

from asammdf.blocks import v4_constants as v4c
from asammdf.blocks.compression_utils import compress
from asammdf.blocks.cutils import (
    data_block_from_arrays,
    extract,
    get_channel_raw_bytes,
    get_channel_raw_bytes_complete,
    get_channel_raw_bytes_parallel,
    get_invalidation_bits_array,
    sort_data_block,
)
from asammdf.blocks.utils import DataBlockInfo, validate_blocks


class TestDataBlockFromArrays(unittest.TestCase):
    def test_short_array_view(self) -> None:
        # Keep the backing allocation alive so the old unchecked read is safe.
        backing = np.array([1, 2, 3, 4], dtype=np.uint8)
        for width in (1, 2):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "data block size.+does not match"):
                data_block_from_arrays([(backing[:width], width)], 2)

    def test_interleaved_records(self) -> None:
        arrays: list[Any] = [b"\x01\x02", bytearray(b"\x01\x02"), np.array([1, 2], dtype=np.uint8)]
        arrays.append(np.array([[1, 9], [2, 9]], dtype=np.uint8)[:, 0])
        for array in arrays:
            for threads in (1, 2, 11):
                with self.subTest(array=type(array), threads=threads):
                    self.assertEqual(
                        data_block_from_arrays([(array, 1), (b"\x03\x04", 1)], 2, threads),
                        b"\x01\x03\x02\x04",
                    )

    def test_empty_output(self) -> None:
        self.assertEqual(data_block_from_arrays([], 3), b"")
        self.assertEqual(data_block_from_arrays([(b"", 1)], 0), b"")

    def test_short_buffers(self) -> None:
        buffers: tuple[Any, ...] = (b"\x01", bytearray(b"\x01"), np.arange(4, dtype=np.uint8)[::2])
        for data in buffers:
            with self.subTest(buffer=type(data)), self.assertRaisesRegex(ValueError, "data block size.+does not match"):
                data_block_from_arrays([(data, 2)], 2)

    def test_invalid_counts(self) -> None:
        cases: list[tuple[Any, int, int]] = [
            ([(b"", 0)], -1, 1),
            ([(b"", -1)], 0, 1),
            ([(b"", 0)], 0, 0),
            ([(b"", 0)], 0, -1),
        ]
        for blocks, cycles, threads in cases:
            with self.subTest(cycles=cycles, threads=threads, blocks=blocks), self.assertRaises(ValueError):
                data_block_from_arrays(blocks, cycles, threads)

    def test_large_counts(self) -> None:
        with self.assertRaisesRegex(ValueError, f"does not match {sys.maxsize} records of 1 bytes"):
            data_block_from_arrays([(b"", 1)], sys.maxsize)
        with self.assertRaises(OverflowError):
            data_block_from_arrays([(b"", 0)], sys.maxsize + 1)
        with self.assertRaises(OverflowError):
            data_block_from_arrays([(b"", sys.maxsize + 1)], 0)
        with self.assertRaisesRegex(OverflowError, "record size"):
            data_block_from_arrays([(b"", sys.maxsize), (b"", 1)], 0)
        self.assertEqual(data_block_from_arrays([(b"\x01", 1)], 1, sys.maxsize), b"\x01")

    def test_invalid_blocks(self) -> None:
        cases: list[tuple[Any, type[Exception]]] = [
            (None, TypeError),
            ([None], TypeError),
            ([(object(), 1)], TypeError),
            ([(b"", "one")], TypeError),
            ([(b"",)], ValueError),
            ([(b"", 0, 1)], ValueError),
            ([[b""]], ValueError),
        ]
        for blocks, error in cases:
            with self.subTest(blocks=blocks), self.assertRaises(error):
                data_block_from_arrays(blocks, 1)

    def test_tuple_and_list_blocks(self) -> None:
        blocks: Any = ([b"\x01\x02", 1],)
        self.assertEqual(data_block_from_arrays(blocks, 2), b"\x01\x02")


class TestGetInvalidationBitsArray(unittest.TestCase):
    def test_all_valid_array_is_released(self) -> None:
        cycles = 100_000
        data = bytes(cycles)
        tracemalloc.start()
        try:
            for _ in range(10):
                self.assertIsNone(get_invalidation_bits_array(data, 1, 0, cycles, True))
            grown = tracemalloc.get_traced_memory()[0]
        finally:
            tracemalloc.stop()
        self.assertLess(grown, 5 * cycles)

    def test_bit_outside_invalidation_bytes(self) -> None:
        data = b"\x01\x02"  # two records of 1 invalidation byte
        np.testing.assert_array_equal(get_invalidation_bits_array(data, 1, 1, 2, False), [False, True], strict=True)
        for position in (-1, 8, 0xFFFF0004):
            with self.subTest(position=position), self.assertRaisesRegex(ValueError, "invalidation bit position"):
                get_invalidation_bits_array(data, 1, position, 2, False)


class TestGetChannelRawBytes(unittest.TestCase):
    data = bytes(range(1, 9))  # two records of 4 bytes

    def test_channel_inside_record(self) -> None:
        self.assertEqual(get_channel_raw_bytes(self.data, 4, 1, 2), b"\x02\x03\x06\x07")

    def test_channel_partially_outside_record(self) -> None:
        self.assertEqual(
            get_channel_raw_bytes(self.data, 4, 2, 4),
            b"\x03\x04\x00\x00\x07\x08\x00\x00",
        )

    def test_channel_outside_record(self) -> None:
        # used to write past the output buffer, run with PYTHONMALLOC=debug to detect it
        self.assertEqual(get_channel_raw_bytes(self.data, 4, 6, 2), b"\x00" * 4)

    def test_record_size_zero(self) -> None:
        self.assertEqual(get_channel_raw_bytes(self.data, 0, 0, 1), b"")
        self.assertEqual([bytes(raw) for raw in get_channel_raw_bytes_parallel(self.data, 0, [(0, 1)], 1)], [b""])


class TestGetChannelRawBytesComplete(unittest.TestCase):
    data = bytes(range(1, 9))  # two records of 4 bytes

    @classmethod
    def setUpClass(cls) -> None:
        cls.tempdir = tempfile.TemporaryDirectory()
        cls.file_name = str(Path(cls.tempdir.name) / "records.bin")
        Path(cls.file_name).write_bytes(cls.data)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tempdir.cleanup()

    def read(self, signal: tuple[int, int, int], invalidation_bytes: int = 0) -> Any:
        block = DataBlockInfo(
            address=0,
            block_type=v4c.DT_BLOCK,
            original_size=len(self.data),
            compressed_size=len(self.data),
            param=0,
        )
        ((raw, bits),) = get_channel_raw_bytes_complete([block], [signal], self.file_name, 2, 4, invalidation_bytes, 0)
        return raw, bits

    def raw_bytes(self, byte_offset: int, byte_count: int) -> bytearray:
        return self.read((byte_offset, byte_count, -1))[0]

    def test_channel_inside_record(self) -> None:
        self.assertEqual(self.raw_bytes(1, 2), b"\x02\x03\x06\x07")

    def test_channel_partially_outside_record(self) -> None:
        self.assertEqual(self.raw_bytes(2, 4), b"\x03\x04\x00\x00\x07\x08\x00\x00")

    def test_channel_outside_record(self) -> None:
        # used to read the next record, and past the end of the block buffer for the last one
        self.assertEqual(self.raw_bytes(6, 2), b"\x00" * 4)

    def test_transposed_dz_direct_extraction(self) -> None:
        # 5 records of 6 bytes (4B payload + 1B flag + 1B invalidation), transposed with cols == record_size
        raw_records = b"".join(bytes([r * 10 + 1, r * 10 + 2, r * 10 + 3, r * 10 + 4, r * 10 + 5, r & 1]) for r in range(5))
        transposed = np.frombuffer(raw_records, dtype=np.uint8).reshape((5, 6)).T.tobytes()
        signals = [(0, 4, -1), (4, 1, 0), (5, 2, -1), (8, 2, -1)]
        for block_type in (v4c.DZ_BLOCK_TRANSPOSED, v4c.DZ_BLOCK_LZ_TRANSPOSED, v4c.DZ_BLOCK_ZSTD_TRANSPOSED):
            with self.subTest(block_type=block_type):
                compressed = compress(transposed, block_type)
                path = Path(self.tempdir.name) / f"direct_{block_type}.bin"
                path.write_bytes(compressed)
                blocks = [
                    DataBlockInfo(0, block_type, len(raw_records), len(compressed), 6),
                    DataBlockInfo(0, block_type, len(raw_records), len(compressed), 6, block_limit=18),
                ]
                res = get_channel_raw_bytes_complete(blocks, signals, str(path), 8, 6, 1, 0, 1)
                full = raw_records + raw_records[:18]
                self.assertEqual(res[0][0], b"".join(full[i * 6 : i * 6 + 4] for i in range(8)))
                self.assertEqual(res[1][0], b"".join(full[i * 6 + 4 : i * 6 + 5] for i in range(8)))
                self.assertEqual(res[2][0], b"".join(full[i * 6 + 5 : i * 6 + 6] + b"\x00" for i in range(8)))
                self.assertEqual(res[3][0], b"\x00" * 16)
                np.testing.assert_array_equal(res[1][1], np.array([(full[i * 6 + 5] & 1) != 0 for i in range(8)]))

    def test_transposed_dz_trailing_bytes(self) -> None:
        raw_records = bytes(range(1, 19))  # 3 records of 6 bytes, cols=4 leaves 2 trailing bytes
        cols = 4
        lines = len(raw_records) // cols
        matrix_size = cols * lines
        transposed = (
            np.frombuffer(raw_records[:matrix_size], dtype=np.uint8).reshape((lines, cols)).T.tobytes()
            + raw_records[matrix_size:]
        )
        for block_type in (v4c.DZ_BLOCK_TRANSPOSED, v4c.DZ_BLOCK_LZ_TRANSPOSED, v4c.DZ_BLOCK_ZSTD_TRANSPOSED):
            with self.subTest(block_type=block_type):
                compressed = compress(transposed, block_type)
                path = Path(self.tempdir.name) / f"trailing_{block_type}.bin"
                path.write_bytes(compressed)
                block = DataBlockInfo(0, block_type, len(raw_records), len(compressed), cols)
                ((raw, _),) = get_channel_raw_bytes_complete([block], [(0, 6, -1)], str(path), 3, 6, 0, 0, 1)
                self.assertEqual(raw, raw_records)

    def test_lz4_block_after_cut_frame(self) -> None:
        # the thread reuses its LZ4 context, a cut frame must not break the next block
        raw_records = bytes(range(60))
        transposed = np.frombuffer(raw_records, dtype=np.uint8).reshape((10, 6)).T.tobytes()
        compressed = compress(transposed, v4c.DZ_BLOCK_LZ_TRANSPOSED)
        path = Path(self.tempdir.name) / "lz4_cut.bin"
        path.write_bytes(compressed * 2)
        blocks = [
            DataBlockInfo(0, v4c.DZ_BLOCK_LZ_TRANSPOSED, 60, len(compressed) - 4, 6),
            DataBlockInfo(len(compressed), v4c.DZ_BLOCK_LZ_TRANSPOSED, 60, len(compressed), 6),
        ]
        ((raw, _),) = get_channel_raw_bytes_complete(blocks, [(0, 6, -1)], str(path), 20, 6, 0, 0, 1)
        self.assertEqual(raw[60:], raw_records)

    def test_damaged_block(self) -> None:
        raw_records = bytes(range(256)) * 4
        path = Path(self.tempdir.name) / "damaged.bin"
        for block_type in (v4c.DZ_BLOCK_TRANSPOSED, v4c.DZ_BLOCK_LZ_TRANSPOSED, v4c.DZ_BLOCK_ZSTD_TRANSPOSED):
            with self.subTest(block_type=block_type):
                compressed = compress(raw_records, block_type)
                path.write_bytes(compressed)
                # one thread reads all three blocks, it must not wait forever after the first one failed
                blocks = [DataBlockInfo(0, block_type, 1024, len(compressed) // 2, 8)] * 3
                with self.assertRaisesRegex(ValueError, "decompress"):
                    get_channel_raw_bytes_complete(blocks, [(0, 8, -1)], str(path), 384, 8, 0, 0, 1)

    def test_lz4_block_longer_than_original_size(self) -> None:
        raw_records = bytes(range(256)) * 4
        path = Path(self.tempdir.name) / "long.bin"
        compressed = compress(raw_records, v4c.DZ_BLOCK_LZ)
        path.write_bytes(compressed)
        block = DataBlockInfo(0, v4c.DZ_BLOCK_LZ, 512, len(compressed), 0)
        with self.assertRaisesRegex(ValueError, "more than 512 bytes"):
            get_channel_raw_bytes_complete([block], [(0, 8, -1)], str(path), 64, 8, 0, 0, 1)

    def test_missing_file(self) -> None:
        block = DataBlockInfo(address=0, block_type=v4c.DT_BLOCK, original_size=8, compressed_size=8, param=0)
        with self.assertRaises(ValueError):
            get_channel_raw_bytes_complete([block], [(0, 4, -1)], self.file_name + "x", 2, 4, 0, 0)

    def invalidation_bits(self, position: int) -> Any:
        # the last byte of each record is its invalidation byte, 0x04 and 0x08
        return self.read((0, 3, position), invalidation_bytes=1)[1]

    def test_invalidation_bit_outside_invalidation_bytes(self) -> None:
        for position in (8, 0xFFFF0004):
            with self.subTest(position=position), self.assertRaisesRegex(ValueError, "invalidation bit position"):
                self.invalidation_bits(position)
        with self.assertRaises(OverflowError):
            self.invalidation_bits(2**63)

    def test_outputs_that_do_not_fit(self) -> None:
        block = DataBlockInfo(address=0, block_type=v4c.DT_BLOCK, original_size=8, compressed_size=8, param=0)
        # cycles times the byte count wraps around in 64 bit, or the invalidation bytes are larger than the record
        for signal, cycles, invalidation_bytes in (((0, 8, -1), 2**61, 0), ((0, 1, -1), 2**62, 4), ((0, 1, -1), 2, 5)):
            with self.subTest(cycles=cycles, invalidation_bytes=invalidation_bytes), self.assertRaises(ValueError):
                get_channel_raw_bytes_complete([block], [signal], self.file_name, cycles, 4, invalidation_bytes, 0)


@unittest.skipUnless(sys.platform == "win32", "Windows wait handle limit")
class TestManyThreads(unittest.TestCase):
    def test_more_threads_than_wait_objects(self) -> None:
        # one thread per field, WaitForMultipleObjects takes at most 64 handles
        count = 65
        cycles = 100 * count  # one block of 100 records per thread
        arrays = [np.arange(cycles, dtype="<u8") * count + i for i in range(count)]
        records = np.column_stack(arrays).tobytes()
        self.assertEqual(data_block_from_arrays([(a, 8) for a in arrays], cycles, count), records)

        channels = get_channel_raw_bytes_parallel(records, 8 * count, [[8 * i, 8] for i in range(count)], count)
        self.assertEqual([bytes(c) for c in channels], [a.tobytes() for a in arrays])

        with tempfile.TemporaryDirectory() as tempdir:
            file_name = str(Path(tempdir) / "records.bin")
            Path(file_name).write_bytes(records)
            size = len(records) // count
            blocks = [
                DataBlockInfo(
                    address=i * size, block_type=v4c.DT_BLOCK, original_size=size, compressed_size=size, param=0
                )
                for i in range(count)
            ]
            ((raw, _),) = get_channel_raw_bytes_complete(
                blocks, [(8, 8, -1)], file_name, cycles, 8 * count, 0, 0, count
            )
        self.assertEqual(bytes(raw), arrays[1].tobytes())


class TestSortDataBlock(unittest.TestCase):
    def test_vlsd_length_beyond_data(self) -> None:
        for length in (0xFFFFFFFC, 0xFFFFFFFF):
            data = b"\x01" + length.to_bytes(4, "little") + b"abc"
            partial_records: dict[int, list[bytes]] = {1: []}
            with self.subTest(length=length):
                # the record is incomplete, all bytes stay for the next block
                self.assertEqual(sort_data_block(data, partial_records, {1: 0}, 1, None), data)
                self.assertEqual(partial_records, {1: []})

    def test_eight_byte_record_id(self) -> None:
        record_id = 2**32 + 1
        partial_records: dict[int, list[bytes]] = {record_id: []}
        data = record_id.to_bytes(8, "little") + b"ab"
        self.assertEqual(sort_data_block(data, partial_records, {record_id: 2}, 8, None), b"")
        self.assertEqual(partial_records, {record_id: [b"ab"]})

    def test_one_bytes_object_per_record_id(self) -> None:
        # id 1 has 2 byte records, id 2 has VLSD records, the last record is incomplete
        data = b"\x01AA\x02\x03\x00\x00\x00xyz\x01BB\x02\x00\x00\x00\x00\x01C"
        partial_records: dict[int, list[bytes]] = {1: [], 2: []}
        self.assertEqual(sort_data_block(data, partial_records, {2: 0, 1: 2}, 1, None), b"\x01C")
        self.assertEqual(partial_records, {1: [b"AABB"], 2: [b"\x03\x00\x00\x00xyz\x00\x00\x00\x00"]})

    def test_unknown_record_id(self) -> None:
        # the records before the unknown ID are kept
        partial_records: dict[int, list[bytes]] = {1: []}
        self.assertEqual(sort_data_block(b"\x01AA\x09BB\x01CC", partial_records, {1: 2}, 1, None), b"")
        self.assertEqual(partial_records, {1: [b"AA"]})


class TestExtract(unittest.TestCase):
    def test_vlsd_length_beyond_data(self) -> None:
        for length in (0x80000000, 0xFFFFFFFC, 0xFFFFFFFF):
            data = length.to_bytes(4, "little") + bytes(8)
            for offsets in (None, np.array([0], dtype="<u8")):
                for is_byte_array in (False, True):
                    with self.subTest(length=length, offsets=offsets, is_byte_array=is_byte_array):
                        self.assertEqual(len(extract(data, is_byte_array, offsets)), 0)

    def test_offset_before_data(self) -> None:
        # offsets past the data, also those that wrap around to 2**64 - n in the offsets array
        for offset in (2**63 - 1, 2**64 - 1):
            offsets = np.array([0, offset], dtype="<u8")
            self.assertEqual(extract(b"\x01\x00\x00\x00a", False, offsets).tolist(), [b"a"])


class TestValidateBlocks(unittest.TestCase):
    def test_broken_block_sizes(self) -> None:
        def block(**fields: int) -> DataBlockInfo:
            info = {
                "address": 0,
                "block_type": v4c.DZ_BLOCK_TRANSPOSED,
                "original_size": 200 * 1024 * 1024,
                "compressed_size": 100,
                "param": 4,
            }
            return DataBlockInfo(**(info | fields))

        self.assertTrue(validate_blocks([block()], 4, 100))
        # the native reader would copy past the end of the file, divide by zero or get sizes of -1
        for fields in (
            {"compressed_size": 101},
            {"param": 0},
            {"original_size": 2**64 - 4},
            {"block_type": v4c.DT_BLOCK, "compressed_size": -24},
        ):
            with self.subTest(**fields):
                self.assertFalse(validate_blocks([block(**fields)], 4, 100))

                
if __name__ == "__main__":
    unittest.main()
