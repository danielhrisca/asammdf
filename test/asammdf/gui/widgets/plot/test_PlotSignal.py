from datetime import datetime, UTC

import numpy as np

from asammdf import Signal
from asammdf.blocks.conversion_utils import from_dict
from asammdf.gui.widgets.plot import fill_bucket_starts, Plot, PlotSignal
from test.asammdf.gui.test_base import TestBase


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

    def test_scaling_detected_for_zero_samples(self):
        sig = PlotSignal(self.signal([0, 0, 65535]))

        np.testing.assert_array_equal(sig.plot_samples, [0, 0, np.nan])

    def test_next_different_value(self):
        sig = PlotSignal(self.signal([1380, 65535, 65535, 1384]))

        self.assertEqual(sig.timestamp_of_next_different_value(0, mode="different"), 1)
        self.assertEqual(sig.timestamp_of_next_different_value(1, mode="different"), 3)

    def test_stats(self):
        sig = PlotSignal(self.signal([1380, 1384, 65535]))

        stats = sig.get_stats(cursor=2, region=(0, 2), view_region=(0, 2))
        self.assertEqual(stats["cursor_value"], "n.a.")
        self.assertEqual(stats["selected_max"], "346.000000")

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

    def test_fill_bucket_starts(self):
        nan = np.nan
        samples = np.array([nan, 1, 2, nan, nan, nan, 3, nan, nan])

        np.testing.assert_array_equal(fill_bucket_starts(samples, 3), [1, 1, 2, nan, nan, nan, 3, nan, nan])

    def test_displayed_values(self):
        sig = PlotSignal(self.signal([1380, 1384, 1388, 65535]))
        plot = Plot({}, origin=datetime.now(UTC))
        self.addCleanup(plot.deleteLater)
        plot.add_new_channels({sig.name: sig})
        self.processEvents(0.1)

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
