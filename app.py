"""Launch the PyQt5 image enhancement workspace."""

import sys
from pathlib import Path

# Load the optional native runtime before Qt on Windows. The reverse order
# can prevent ONNX Runtime's DLL from initializing in the desktop process.
# The recognition session and its weights are still loaded on demand.
if sys.platform == "win32":
    try:
        __import__("onnxruntime")
    except (ImportError, OSError):
        pass

import PyQt5
from PyQt5.QtCore import QCoreApplication, Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication

from algorithms import SYSTEM_TITLE
from gui.main_window import MainWindow
from gui.style import STYLESHEET, palette


def make_application(args: list[str]) -> QApplication:
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
    # Qt's Windows wheel can lose Unicode characters when resolving its own prefix.
    plugins = Path(PyQt5.__file__).resolve().parent / "Qt5" / "plugins"
    if plugins.is_dir():
        QCoreApplication.addLibraryPath(str(plugins))
    app = QApplication(args)
    app.setApplicationName(SYSTEM_TITLE)
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI" if sys.platform == "win32" else "sans-serif", 10))
    app.setPalette(palette())
    app.setStyleSheet(STYLESHEET)
    return app


def main() -> int:
    app = make_application(sys.argv)
    window = MainWindow()
    area = app.primaryScreen().availableGeometry()
    window.resize(min(1320, area.width() - 32), min(820, area.height() - 56))
    window.show()
    if len(app.arguments()) > 1:
        window.import_paths([Path(arg) for arg in app.arguments()[1:]])
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
