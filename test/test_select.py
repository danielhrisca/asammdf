from io import BytesIO
import unittest

import numpy as np

from asammdf import MDF, Signal


class TestSelect(unittest.TestCase):
    def test_fallback_invalidation_bits_across_fragments(self) -> None:
        timestamps = np.arange(64, dtype=np.float64)
        masks = {"early": timestamps == 3, "late": timestamps == 60, "valid": np.zeros(len(timestamps), dtype=bool)}
        with BytesIO() as stream:
            with MDF(version="4.10") as mdf:
                mdf.append(
                    [Signal(timestamps, timestamps, name=name, invalidation_bits=mask) for name, mask in masks.items()]
                )
                mdf.save(stream)

            with MDF(stream) as mdf:
                mdf.configure(read_fragment_size=256)
                signals = mdf.select(list(masks), raw=True)

        for signal in signals:
            with self.subTest(channel=signal.name):
                np.testing.assert_array_equal(signal.samples, timestamps, strict=True)
                mask = masks[signal.name]
                if not mask.any():
                    self.assertIsNone(signal.invalidation_bits)
                else:
                    np.testing.assert_array_equal(signal.invalidation_bits, mask, strict=True)

    def test_record_offset_past_the_end_of_a_shorter_group(self) -> None:
        # reading a file in chunks goes past the end of the shorter groups first
        fast = Signal(np.arange(100), np.arange(100) * 0.01, name="fast")
        slow = Signal(np.arange(10), np.arange(10) * 0.1, name="slow")
        for version in ("3.30", "4.10"):
            with MDF(version=version) as mdf:
                mdf.append([fast])
                mdf.append([slow])

                for offset, count in ((11, None), (50, 20), (200, None), (200, 20)):
                    end = None if count is None else offset + count

                    for sources in ((fast, slow), (slow, fast)):
                        names = [source.name for source in sources]
                        signals = mdf.select(names, record_offset=offset, record_count=count)

                        for signal, source in zip(signals, sources, strict=True):
                            with self.subTest(
                                version=version, offset=offset, count=count, names=names, name=signal.name
                            ):
                                np.testing.assert_array_equal(signal.samples, source.samples[offset:end], strict=True)
                                np.testing.assert_array_equal(
                                    signal.timestamps, source.timestamps[offset:end], strict=True
                                )
