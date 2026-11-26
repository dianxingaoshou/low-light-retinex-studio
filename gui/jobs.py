"""Worker objects for enhancement, exports, and thumbnail decoding."""

import logging
from collections.abc import Callable

from PIL import Image
from PyQt5.QtCore import QObject, QRunnable, pyqtSignal, pyqtSlot

from image_io import read_thumbnail
from processing import Processor


class Worker(QObject):
    finished = pyqtSignal(object, str)
    progress = pyqtSignal(int, int, str)

    def __init__(self):
        super().__init__()
        self.processor = Processor()

    @pyqtSlot(object)
    def execute(self, task: Callable):
        try:
            result = task(self.processor)
        except Exception as error:
            if not isinstance(error, (ValueError, OSError, MemoryError)):
                logging.exception("后台任务失败")
            self.finished.emit(None, str(error) or type(error).__name__)
        else:
            self.finished.emit(result, "")


class Thumbnails(QRunnable):
    class Signals(QObject):
        decoded = pyqtSignal(object, object)

    def __init__(self, paths, cancel):
        super().__init__()
        self.paths = paths
        self.cancel = cancel
        self.signals = self.Signals()

    def run(self):
        for path in self.paths:
            if self.cancel.is_set():
                return
            try:
                pixels = read_thumbnail(path)
            except (Image.DecompressionBombError, OSError, ValueError, MemoryError):
                continue
            self.signals.decoded.emit(path, pixels)
