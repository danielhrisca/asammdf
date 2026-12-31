#!/usr/bin/env python
import unittest

import numpy as np

from asammdf import MDF, Signal


class TestCleanupTimestampsProgress(unittest.TestCase):
    def test_progress_uses_group_index_with_multiple_fragments(self) -> None:
        mdf = MDF(version="4.10")
        t = np.arange(10, dtype="<f8")
        t[8] = 1e20
        samples = np.arange(10, dtype="<f8")
        mdf.append(
            [
                Signal(samples, t, name="sig1"),
                Signal(samples + 100, t, name="sig2"),
            ],
            common_timebase=True,
            acq_name="group",
        )
        # force reading the group in two fragments so the multi-fragment
        # code path is used during timestamp cleanup
        mdf.configure(read_fragment_size=128)

        calls: list[tuple[int, int]] = []
        out = mdf.cleanup_timestamps(
            -1e6,
            1e9,
            progress=lambda i, n: calls.append((i, n)),
        )
        try:
            self.assertEqual(calls, [(0, 1), (1, 1)])
            self.assertEqual(len(out.get("sig1")), 9)
            self.assertEqual(len(out.get("sig2")), 9)
        finally:
            out.close()
            mdf.close()
