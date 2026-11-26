"""Dialogs for selecting comparison methods and batch destinations."""

from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QPushButton, QVBoxLayout,
)

from algorithms import ALGORITHMS, DEFAULT_ALGORITHM
from .controls import muted_label


class CompareDialog(QDialog):
    def __init__(self, current: str, choices: list[str], parent):
        super().__init__(parent)
        self.setWindowTitle("多算法对比")
        self.resize(340, 370)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        layout.addWidget(QLabel("选择两到三种算法"))
        note = muted_label("当前算法使用参数面板中的设置，其他算法使用默认值。")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.methods = QListWidget()
        if current in ("unified_local_rule", "unified_local_cnn"):
            exposure_methods = ("adaptive_unified", "unified_local_rule", "unified_local_cnn")
        elif current == "adaptive_unified":
            exposure_methods = (DEFAULT_ALGORITHM, "constrained_cnn", current)
        else:
            cnn_method = "constrained_cnn" if current == "constrained_cnn" else "exposure_cnn"
            exposure_methods = (DEFAULT_ALGORITHM, "exposure_rule", cnn_method)
        defaults = choices or (exposure_methods if current in exposure_methods else (current, DEFAULT_ALGORITHM))
        for key, method in ALGORITHMS.items():
            item = QListWidgetItem(method.name, self.methods)
            item.setData(Qt.UserRole, key)
            item.setCheckState(Qt.Checked if key in defaults else Qt.Unchecked)
        layout.addWidget(self.methods)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        confirm = buttons.button(QDialogButtonBox.Ok)
        confirm.setText("运行对比")
        confirm.setProperty("primary", True)
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.methods.itemChanged.connect(lambda: confirm.setEnabled(2 <= len(self.selected()) <= 3))
        layout.addWidget(buttons)

    def selected(self) -> list[str]:
        items = (self.methods.item(i) for i in range(self.methods.count()))
        return [item.data(Qt.UserRole) for item in items if item.checkState() == Qt.Checked]


class BatchDialog(QDialog):
    def __init__(self, count: int, algorithm: str, directory: Path, parent):
        super().__init__(parent)
        self.setWindowTitle("批量处理")
        self.setMinimumWidth(510)
        self.destination = QLineEdit(str(directory))
        self.reference = QLineEdit()
        self.reference.setPlaceholderText("可选，按文件名匹配参考图")
        self.message = muted_label()
        self.message.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        layout.addWidget(QLabel(f"处理 {count} 张图像 · {ALGORITHMS[algorithm].name}"))
        controls = QFormLayout()
        controls.addRow("输出目录", self._path_row(self.destination))
        controls.addRow("参考图目录", self._path_row(self.reference))
        layout.addLayout(controls)
        layout.addWidget(self.message)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("开始处理")
        buttons.button(QDialogButtonBox.Ok).setProperty("primary", True)
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._confirm)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _path_row(self, text: QLineEdit):
        row = QHBoxLayout()
        row.addWidget(text, 1)
        browse = QPushButton("浏览…")
        browse.clicked.connect(lambda: self._choose(text))
        row.addWidget(browse)
        return row

    def _choose(self, text: QLineEdit):
        path = QFileDialog.getExistingDirectory(self, "选择文件夹", text.text())
        if path:
            text.setText(path)

    def _confirm(self):
        if not self.destination.text().strip():
            self.message.setText("请选择输出目录。")
            return
        reference = self.reference.text().strip()
        if reference and not Path(reference).is_dir():
            self.message.setText("参考图目录不存在。")
            return
        self.accept()

    def directories(self) -> tuple[Path, Path | None]:
        reference = self.reference.text().strip()
        return Path(self.destination.text()).resolve(), Path(reference).resolve() if reference else None
