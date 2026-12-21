import importlib

importlib.asammdf_allow_imports = True

old_import_module = importlib.import_module
old___import__ = importlib.__import__

def new_import_module(name, package=None):
    if importlib.asammdf_allow_imports:
        return old_import_module(name, package)
    else:
        raise Exception('cannot use imports in virtual function definition')

def new___import__(name, globals=None, locals=None, fromlist=(), level=0):
    if importlib.asammdf_allow_imports:
        return old___import__(name, globals, locals, fromlist, level)
    else:
        raise Exception('cannot use imports in virtual function definition')

importlib.import_module = new_import_module
importlib.__import__ = new___import__


import argparse
import os
import sys


def _cmd_line_parser():
    """"""

    parser = argparse.ArgumentParser()
    parser.add_argument("--measurements", nargs="*", help="list of measurement files")
    parser.add_argument("--reset", action="store_true", help="reset all the settings")
    return parser


def main(measurements=None):
    os.environ["QT_API"] = "pyside6"
    os.environ["PYQTGRAPH_QT_LIB"] = "PySide6"
    if "QT_ENABLE_HIGHDPI_SCALING" not in os.environ:
        os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "1"

    alternative_sitepacakges = os.environ.get("ASAMMDF_PYTHONPATH", "")

    if alternative_sitepacakges:
        os.environ["PYTHONPATH"] = alternative_sitepacakges
        sys.path.insert(0, alternative_sitepacakges)

    from PySide6 import QtCore, QtWidgets

    from asammdf.gui.utils import excepthook, set_app_user_model_id
    from asammdf.gui.widgets.main import MainWindow
    from asammdf.gui.widgets.plot import monkey_patch_pyqtgraph

    sys.excepthook = excepthook

    monkey_patch_pyqtgraph()
    parser = _cmd_line_parser()
    args = parser.parse_args(sys.argv[1:])

    qt_qpa_platform = os.getenv("QT_QPA_PLATFORM")
    if not qt_qpa_platform:
        platform_map = {"linux": "xcb", "win32": "windows", "darwin": "cocoa"}
        qt_qpa_platform = platform_map.get(sys.platform, "windows")

    argv = [*sys.argv, "-platform", f"{qt_qpa_platform}:darkmode=1"]

    app = QtWidgets.QApplication(argv)
    app.setOrganizationName("py-asammdf")
    app.setOrganizationDomain("py-asammdf")
    app.setApplicationName("py-asammdf")
    set_app_user_model_id("py-asammdf")

    if args.reset:
        QtCore.QSettings().clear()

    _main_window = MainWindow(measurements or args.measurements)
    app.setStyle(QtWidgets.QStyleFactory.create("Fusion"))

    app.exec()


if __name__ == "__main__":
    print(os.getpid())
    main()
