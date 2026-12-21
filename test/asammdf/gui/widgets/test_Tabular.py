from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd
from PySide6 import QtCore, QtWidgets

from asammdf import MDF, Signal
from asammdf.gui.widgets.file import FileWidget


class TestTabularChannelAlignment(TestCase):
    def test_incremental_matches_combined(self):
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        settings = QtCore.QSettings()
        key = "tabular/interpolation"
        if settings.contains(key):
            self.addCleanup(settings.setValue, key, settings.value(key))
        else:
            self.addCleanup(settings.remove, key)
        path = Path(self.enterContext(TemporaryDirectory())) / "samples.mf4"
        with MDF(version="4.10") as mdf:
            times = np.arange(4.0)
            mdf.append(
                [
                    Signal(np.arange(4), times, name="clock"),
                    Signal(np.array([b"OFF", b"RUN", b"RUN", b"OFF"]), times, name="mode", encoding="utf-8"),
                ],
                common_timebase=True,
            )
            mdf.append(Signal(np.array([10.0, 30.0]), np.array([1.0, 3.0]), name="late"))
            mdf.save(path)
        file = FileWidget(path, with_dots=False, subplots=True)
        self.addCleanup(file.close)
        entries = []
        for name in ("clock", "mode", "late"):
            group, channel = file.mdf.whereis(name)[0]
            entries.append(
                {
                    "name": name,
                    "group_index": group,
                    "channel_index": channel,
                    "origin_uuid": file.uuid,
                    "type": "channel",
                    "ranges": [],
                }
            )

        def open_table(selection):
            file.add_window(("Tabular", selection))
            return file.mdi_area.subWindowList()[-1].widget()

        for interpolate in (False, True):
            settings.setValue(key, interpolate)
            for first, second in ((entries[:2], entries[2:]), (entries[2:], entries[:2])):
                with self.subTest(interpolate=interpolate, first=first[0]["name"]):
                    expected = open_table(first + second)
                    actual = open_table(first)
                    file.add_new_channels(second, actual)
                    # Keep user column order independent of the order in which MDF returns groups.
                    pd.testing.assert_frame_equal(
                        actual.tree.pgdf.df.sort_index(axis=1), expected.tree.pgdf.df.sort_index(axis=1)
                    )
                    self.assertEqual(actual.tree.pgdf.df["mode"].tolist(), [b"OFF", b"RUN", b"RUN", b"OFF"])
                    values = [10.0, 10.0, 20.0, 30.0] if interpolate else [np.nan, 10.0, np.nan, 30.0]
                    np.testing.assert_equal(actual.tree.pgdf.df["late"].to_numpy(), values)
