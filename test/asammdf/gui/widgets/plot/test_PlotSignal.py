from datetime import datetime, UTC
from unittest import mock

import numpy as np
from PySide6 import QtCore, QtGui

from asammdf import Signal
from asammdf.blocks.conversion_utils import from_dict
from asammdf.gui.utils import BLUE
from asammdf.gui.widgets.plot import Plot, PlotSignal, positions_with_gaps
from asammdf.gui.widgets.signal_scale import ScaleDialog
from test.asammdf.gui.test_base import Pixmap, TestBase


class TestPlotSignal(TestBase):
    """Conversions that return text for some samples and scale the others, see
    https://github.com/danielhrisca/asammdf/issues/1322"""

    def signal(self, samples, factor=0.25):
        samples = np.array(samples, dtype="<u2")
        conversion = from_dict(
            {
                "lower_0": 65535.0,
                "upper_0": 65535.0,
                "text_0": b"invalid",
                "default_addr": from_dict({"a": factor, "b": 0.0}),
            }
        )
        signal = Signal(samples, np.arange(len(samples), dtype="f8"), name="voltage", conversion=conversion)
        signal.color = "#ff0000"
        signal.computation = {}
        signal.precision = 3
        signal.origin_uuid = "0" * 12
        signal.group_index = signal.channel_index = 0
        return signal

    def plot(self, sig):
        plot = Plot({}, origin=datetime.now(UTC))
        self.addCleanup(plot.deleteLater)
        plot.add_new_channels({sig.name: sig})
        self.processEvents(0.1)
        return plot

    def test_physical_samples(self):
        sig = PlotSignal(self.signal([1380, 1384, 1388, 65535]))

        np.testing.assert_array_equal(sig.plot_samples, [345, 346, 347, np.nan])
        self.assertEqual((sig.min, sig.max), (345, 347))
        self.assertEqual(sig.value_at_timestamp(0)[:3:2], (1380, 345))
        self.assertEqual(sig.value_at_timestamp(3, numeric=True)[2], "n.a.")

        sig.mode = "raw"
        np.testing.assert_array_equal(sig.plot_samples, [1380, 1384, 1388, 65535])

    def test_physical_samples_without_scaling(self):
        """The raw samples are already the physical samples, so the samples with
        text stay visible and are labeled on the axis"""
        sig = PlotSignal(self.signal([1, 2, 3, 65535], factor=1.0))

        np.testing.assert_array_equal(sig.plot_samples, [1, 2, 3, 65535])
        self.assertIs(sig.axis_text_conversion, sig.conversion)

    def test_unscaled_conversions(self):
        """Also if some of the texts look like numbers"""
        parameters = (0, 2, 0, 0, 0, 2), (2, 0, 0, 0, 2, 0)
        rational = [{f"P{i}": float(p) for i, p in enumerate(ps, 1)} for ps in parameters]
        for default in (None, {"a": 1.0, "b": 0.0}, *rational, b"unknown"):
            with self.subTest(default=default):
                signal = self.signal([0, 1, 2, 3])
                signal.conversion = from_dict(
                    {
                        "val_0": 0.0,
                        "text_0": b"Off",
                        "val_1": 1.0,
                        "text_1": b"100",
                        "default_addr": default,
                    }
                )
                sig = PlotSignal(signal)

                np.testing.assert_array_equal(sig.plot_samples, [0, 1, 2, 3])
                self.assertIs(sig.axis_text_conversion, sig.conversion)

    def test_axis_texts_without_text_samples(self):
        """The axis can show values that are not in the samples"""
        sig = PlotSignal(self.signal([1, 2, 3], factor=1.0))

        self.assertIs(sig.axis_text_conversion, sig.conversion)

    def test_infinite_samples(self):
        """There is no Y range without a finite value, so the raw samples are plotted"""
        signal = self.signal([0, 0, 65535])
        reciprocal = from_dict({"P1": 0.0, "P2": 0.0, "P3": 1.0, "P4": 0.0, "P5": 1.0, "P6": 0.0})
        signal.conversion.referenced_blocks["default_addr"] = reciprocal
        sig = PlotSignal(signal)

        np.testing.assert_array_equal(sig.plot_samples, [0, 0, 65535])

    def test_scaling_detected_for_zero_samples(self):
        sig = PlotSignal(self.signal([0, 0, 65535]))

        np.testing.assert_array_equal(sig.plot_samples, [0, 0, np.nan])

    def test_next_different_value(self):
        sig = PlotSignal(self.signal([1380, 65535, 65535, 1384]))

        self.assertEqual(sig.timestamp_of_next_different_value(0, mode="different"), 1)
        self.assertEqual(sig.timestamp_of_next_different_value(1, mode="different"), 3)

    def test_stats(self):
        sig = PlotSignal(self.signal([1388, 65535, 1380]))

        stats = sig.get_stats(cursor=1, region=(0, 2), view_region=(0, 2))
        self.assertEqual(stats["cursor_value"], "n.a.")
        for part in ("overall", "selected", "visible"):
            with self.subTest(part=part):
                self.assertEqual(stats[f"{part}_max"], "347.000000")
                self.assertEqual(stats[f"{part}_delta"], "-2.000000")
                self.assertEqual(stats[f"{part}_gradient"], "-1.000000")
                self.assertEqual(stats[f"{part}_integral"], "692.000000")

        sig.mode = "raw"
        stats = sig.get_stats(cursor=1, region=(0, 2), view_region=(0, 2))
        self.assertEqual(stats["cursor_value"], "65535")
        self.assertEqual(stats["overall_delta"], "-8")

    def test_stats_of_cut_with_only_text(self):
        sig = PlotSignal(self.signal([1380, 65535, 65535])).cut(1, 2)

        stats = sig.get_stats(region=(1, 2), view_region=(1, 2))
        for part in ("overall", "selected", "visible"):
            with self.subTest(part=part):
                self.assertEqual(stats[f"{part}_delta"], "n.a.")
                self.assertEqual(stats[f"{part}_gradient"], "n.a.")
                self.assertEqual(stats[f"{part}_integral"], "n.a.")

    def test_only_text_samples(self):
        sig = PlotSignal(self.signal([65535, 65535]))

        np.testing.assert_array_equal(sig.plot_samples, [65535, 65535])
        self.assertIs(sig.axis_text_conversion, sig.conversion)

    def test_cut_keeps_physical_samples(self):
        sig = PlotSignal(self.signal([1380, 0, 65535, 65535]))

        np.testing.assert_array_equal(sig.cut(1, 3).phys_samples, [0, np.nan, np.nan])
        np.testing.assert_array_equal(sig.cut(2, 3).phys_samples, [np.nan, np.nan])

    def test_trim_keeps_samples_next_to_text(self):
        samples = np.full(100_000, 1380)
        samples[::10] = 65535
        samples[50_005] = 4000
        sig = PlotSignal(self.signal(samples))
        sig.enable = True

        sig.trim(0, 100_000, 100, force=True)

        self.assertLess(sig.plot_samples.size, 1000)
        self.assertEqual(np.nanmin(sig.plot_samples), 345)
        self.assertEqual(np.nanmax(sig.plot_samples), 1000)
        # the values stay at their own time stamps, which are the indexes here
        np.testing.assert_array_equal(sig.plot_samples, sig.phys_samples[sig.plot_timestamps.astype(int)])

    def test_trim_keeps_wide_gap(self):
        """One text sample, but a pause before the next sample"""
        signal = self.signal([1380] * 3000 + [1384, 65535, 1388])
        signal.timestamps = np.append(np.arange(3000) / 300, [20, 40, 60])
        sig = PlotSignal(signal)
        sig.enable = True

        sig.trim(0, 60, 1000, force=True)

        self.assertLess(sig.plot_samples.size, 3000)
        np.testing.assert_array_equal(sig.plot_timestamps[-3:], [20, 40, 60])
        np.testing.assert_array_equal(sig.plot_samples[-3:], [346, np.nan, 347])

        signal.samples[-3:] = [1384, 1384, 65535]
        sig = PlotSignal(signal)
        sig.enable = True

        sig.trim(0, 60, 1000, force=True)

        np.testing.assert_array_equal(sig.plot_timestamps[-2:], [20, 40])

    def test_positions_with_gaps(self):
        nan = np.nan
        samples = np.array([nan, 2, 1, 3, 4, nan, 5, nan, nan, nan, nan, 6])
        timestamps = np.arange(12.0)

        # the gap at index 5 is not wider than a bucket of 3 samples
        np.testing.assert_array_equal(positions_with_gaps(samples, timestamps, 3), [1, 2, 3, 4, 6, 7, 10, 11])

        timestamps[6:] += 10
        np.testing.assert_array_equal(positions_with_gaps(samples, timestamps, 3), [1, 2, 3, 4, 5, 6, 11])

    def test_gap_with_color_range(self):
        plot = self.plot(PlotSignal(self.signal([1380, 1384, 65535, 65535, 1388, 1384])))
        item = plot.channel_selection.topLevelItem(0)
        item.setCheckState(item.NameColumn, QtCore.Qt.CheckState.Checked)
        color = "#00ffff"
        item.set_ranges(
            [
                {
                    "background_color": QtGui.QColor("#000000"),
                    "font_color": QtGui.QColor(color),
                    "op1": "<",
                    "op2": "<",
                    "value1": 0.0,
                    "value2": 1000.0,
                }
            ]
        )
        plot.show()

        for step_mode in ("", "left", "right"):
            with self.subTest(step_mode=step_mode):
                plot.plot.set_line_interconnect(step_mode)
                self.processEvents(0.1)
                pixmap = plot.plot.viewport().grab()
                left, right = (int(plot.plot.viewbox.mapViewToScene(QtCore.QPointF(x, 345)).x()) for x in (2.1, 2.9))
                self.assertTrue(Pixmap.has_color(pixmap, color))
                self.assertFalse(Pixmap.has_color(pixmap.copy(left, 0, right - left, pixmap.height()), color))

    def test_equal_physical_samples(self):
        """The Y range gets a height, so the curve is drawn although the channel is
        not selected"""
        signals = [self.signal(samples) for samples in ([1, 2, 3], [1380, 1380, 65535], [3, 2, 1])]
        for signal, name, color in zip(signals, "abc", ("#ff0000", "#00ffff", "#ff0000"), strict=True):
            signal.name, signal.color = name, color
        plot = Plot({}, origin=datetime.now(UTC))
        self.addCleanup(plot.deleteLater)
        plot.add_new_channels({signal.name: signal for signal in signals})
        for i in range(3):
            item = plot.channel_selection.topLevelItem(i)
            item.setCheckState(item.NameColumn, QtCore.Qt.CheckState.Checked)
        plot.show()
        self.processEvents(0.1)

        self.assertEqual(plot.plot.signals[1].y_range, (344.5, 345.5))
        self.assertTrue(Pixmap.has_color(plot.plot.viewport().grab(), "#00ffff"))

    def test_gap_in_scale_dialog(self):
        sig = PlotSignal(self.signal([1380, 1384, 65535, 65535, 1388, 1384]))
        dialog = ScaleDialog({sig.name: sig}, (344, 348))
        self.addCleanup(dialog.deleteLater)

        # the 5 s are drawn on 600 pixels, with a margin of 50 pixels
        pixmap = dialog.plot.pixmap()
        self.assertTrue(Pixmap.has_color(pixmap, BLUE))
        self.assertFalse(Pixmap.has_color(pixmap.copy(300, 0, 100, 600), BLUE))

    def test_zoom_with_cursor_on_text(self):
        """There is no value to center on, so the center of the range is kept"""
        settings = QtCore.QSettings()
        settings.setValue("plot/zoom/y_mode", "center_on_cursor")
        self.addCleanup(settings.remove, "plot/zoom/y_mode")
        wheel_event = mock.Mock(**{"delta.return_value": 120, "pos.return_value": QtCore.QPointF(0, 0)})

        plot = self.plot(PlotSignal(self.signal([1380, 1384, 65535])))
        plot.plot.cursor1.setPos(2)
        viewbox = plot.plot.viewbox
        axis = plot.plot.get_axis(0)

        for name, zoom, y_range in (
            ("keyboard", viewbox.vertical_zoom, lambda: viewbox.viewRange()[1]),
            ("wheel on the individual axis", lambda: axis.wheelEvent(wheel_event), lambda: axis.range),
        ):
            with self.subTest(name=name):
                bottom, top = y_range()
                zoom()
                new_bottom, new_top = y_range()
                self.assertLess(new_top - new_bottom, top - bottom)
                self.assertAlmostEqual(new_top + new_bottom, top + bottom)

    def test_displayed_values(self):
        sig = PlotSignal(self.signal([1380, 1384, 1388, 65535]))
        plot = self.plot(sig)

        item = plot.channel_selection.topLevelItem(0)
        for timestamp, raw, value in ((0, "1380", "345.000"), (3, "65535", "invalid")):
            with self.subTest(timestamp=timestamp):
                plot.plot.cursor1.setPos(timestamp)
                self.processEvents(0.1)
                self.assertEqual(item.text(item.RawColumn), raw)
                self.assertEqual(item.text(item.ValueColumn), value)

        # the ticks are already physical values
        plot.plot.set_current_uuid(sig.uuid)
        self.assertNotIn("=", plot.plot.y_axis.tickStrings([345], 1, 1)[0])
