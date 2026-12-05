"""Dialogs for selecting comparison methods and batch destinations."""

from pathlib import Path

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QVBoxLayout,
)

from algorithms import ALGORITHMS, DEFAULT_ALGORITHM
from algorithms.text_views import LABELS
from .canvas import qimage
from .controls import muted_label


_TEXT_ROUTES = {
    "rescued": "已采用 PP-OCR 的补救读法。",
    "baseline_confident": "Tesseract 已达到置信度要求，保留首轮读法。",
    "unavailable": "此语言沿用 Tesseract 读法。",
    "model_unavailable": "本机 PP-OCR 当前不可用，保留首轮读法。",
    "policy_declined": "首轮读法适用保留规则。",
    "low_confidence": "PP-OCR 的读法未达到采纳门槛，保留首轮结果。",
    "disagreement": "PP-OCR 的两种输入读法不同，保留首轮结果。",
    "identical_views": "PP-OCR 的两种输入像素相同，保留首轮结果。",
    "same_reading": "PP-OCR 与首轮读法一致，保留首轮证据。",
    "formatting_difference": "两种读法的文字和数字相同，保留首轮写法。",
    "replacement_disagreement": "两种读法的字符差异未达到替换条件，保留首轮结果。",
    "character_evidence_weak": "分歧字符及多视图证据未达到采纳条件，保留首轮读法。",
    "calibrated_evidence_weak": "本次字符分歧未达到校准后的替换条件，保留首轮读法。",
    "candidate_error": "PP-OCR 识读未完成，保留首轮读法。",
}


class TextReadingDialog(QDialog):
    def __init__(self, selection, parent):
        super().__init__(parent)
        result = selection.result
        self.setWindowTitle("选区文字识读")
        self.resize(510, 400)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        if not result.selected.text:
            status = "未读出文字，可重新框选完整的一行。"
        elif result.needs_review:
            status = "待核对。建议对照下方选区和各候选读法。"
        else:
            status = f"有 {result.agreement} 种处理得到相同的候选读法。"
        layout.addWidget(muted_label(status))
        layout.addWidget(muted_label(_TEXT_ROUTES[selection.reason]))

        selected = QLineEdit(result.selected.text)
        selected.setAccessibleName("候选读法")
        selected.setPlaceholderText("暂无候选")
        selected.setReadOnly(True)
        layout.addWidget(selected)

        layout.addWidget(muted_label(f"候选来自「{LABELS[result.selected.view]}」"))
        evidence = QLabel()
        evidence.setAlignment(Qt.AlignCenter)
        pixmap = QPixmap.fromImage(qimage(np.asarray(result.evidence)))
        evidence.setPixmap(pixmap.scaled(460, 140, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        layout.addWidget(evidence)

        layout.addWidget(muted_label("各处理结果"))
        readings = QPlainTextEdit()
        readings.setReadOnly(True)
        observations = (*selection.baseline.readings, *selection.candidates)
        readings.setPlainText("\n".join(
            f"{LABELS[item.view]}　{item.text or '未读出'}" + (f"（{item.confidence:.0f}）" if item.text else "")
            for item in observations
        ))
        readings.setMinimumHeight(len(observations) * readings.fontMetrics().lineSpacing() + 20)
        layout.addWidget(readings, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.button(QDialogButtonBox.Close).setText("关闭")
        buttons.rejected.connect(self.reject)
        copy = buttons.addButton("复制文字", QDialogButtonBox.ActionRole)
        copy.setProperty("primary", True)
        copy.setEnabled(bool(result.selected.text))
        copy.clicked.connect(lambda: QApplication.clipboard().setText(result.selected.text))
        layout.addWidget(buttons)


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
