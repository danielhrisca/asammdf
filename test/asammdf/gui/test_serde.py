from pathlib import Path
import tempfile
import unittest
from unittest import mock

from asammdf.gui.serde import load_channel_names_from_file, load_lab, save_channel_list


class TestChannelListEncoding(unittest.TestCase):
    def setUp(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        self.lab = Path(tempdir.name, "channels.lab")
        self.txt = Path(tempdir.name, "channels.txt")

    def set_locale_encoding(self, encoding):
        patcher = mock.patch("asammdf.gui.serde.locale.getpreferredencoding", return_value=encoding)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_name_missing_in_the_locale_encoding(self):
        """The file is saved as UTF-8 when the locale encoding cannot hold the names."""
        self.set_locale_encoding("cp932")
        channels = ["Current_µA", "速度"]

        save_channel_list(self.lab, channels, "Section µ")
        save_channel_list(self.txt, channels)

        self.assertIn("Current_µA", self.lab.read_text(encoding="utf-8"))
        self.assertEqual(load_lab(self.lab), {"Section µ": channels})
        self.assertEqual(load_channel_names_from_file(str(self.lab)), channels)
        self.assertEqual(load_channel_names_from_file(str(self.txt)), channels)

    def test_locale_encoding_is_kept(self):
        """Other tools still get the locale encoding, and older files can be loaded."""
        self.set_locale_encoding("cp1252")
        channels = ["Current_µA", "Temperature_°C"]

        save_channel_list(self.lab, channels, "Section")

        self.assertIn("Current_µA", self.lab.read_text(encoding="cp1252"))
        self.assertEqual(load_lab(self.lab), {"Section": channels})

    def test_byte_order_mark(self):
        self.txt.write_text("Current_µA\nSpeed\n", encoding="utf-8-sig")

        self.assertEqual(load_channel_names_from_file(str(self.txt)), ["Current_µA", "Speed"])


if __name__ == "__main__":
    unittest.main()
