"""Parameter controls generated from the shared algorithm schema."""

from decimal import Decimal

from PyQt5.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractSpinBox, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSlider,
    QSpinBox, QVBoxLayout, QWidget,
)

from algorithms import ALGORITHMS, DEFAULT_APP_ALGORITHM, resolve_parameters
from algorithms.registry import Choice, Number


def muted_label(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setProperty("muted", True)
    return label


class NumericInput(QWidget):
    changed = pyqtSignal()
    dragging = pyqtSignal(bool)

    def __init__(self, spec: Number, value: float):
        super().__init__()
        digits = max(0, -Decimal(str(spec.step)).normalize().as_tuple().exponent)
        multiplier = 10**digits
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName(spec.label)
        self.slider.setRange(round(spec.minimum * multiplier), round(spec.maximum * multiplier))
        self.slider.setSingleStep(round(spec.step * multiplier))
        if isinstance(spec.default, int):
            self.spin = QSpinBox()
        else:
            self.spin = QDoubleSpinBox()
            self.spin.setDecimals(digits)
        self.spin.setAccessibleName(spec.label)
        self.spin.setRange(spec.minimum, spec.maximum)
        self.spin.setSingleStep(spec.step)
        self.spin.setKeyboardTracking(False)
        self.spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.spin.setFixedWidth(66)
        self.spin.setValue(value)
        self.slider.setValue(round(value * multiplier))

        def slide(position):
            with QSignalBlocker(self.spin):
                value = position if isinstance(spec.default, int) else position / multiplier
                self.spin.setValue(value)
            self.changed.emit()

        def type_value(value):
            with QSignalBlocker(self.slider):
                self.slider.setValue(round(value * multiplier))
            self.changed.emit()

        self.slider.valueChanged.connect(slide)
        self.spin.valueChanged.connect(type_value)
        self.slider.sliderPressed.connect(lambda: self.dragging.emit(True))
        self.slider.sliderReleased.connect(lambda: self.dragging.emit(False))
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(self.slider, 1)
        row.addWidget(self.spin)

    def value(self):
        return self.spin.value()


class ParameterPanel(QFrame):
    changed = pyqtSignal()
    dragging = pyqtSignal(bool)
    load_requested = pyqtSignal()
    save_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setProperty("panel", True)
        self.setMinimumWidth(270)
        self._algorithm = DEFAULT_APP_ALGORITHM
        self._inputs: dict[str, NumericInput | QComboBox] = {}
        self._history: dict[str, dict] = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("算法参数")
        title.setProperty("section", True)
        header.addWidget(title)
        header.addStretch()
        reset = QPushButton("恢复默认")
        reset.clicked.connect(self.reset)
        header.addWidget(reset)
        root.addLayout(header)

        self.algorithms = QComboBox()
        self.algorithms.setAccessibleName("增强算法")
        for key, method in ALGORITHMS.items():
            self.algorithms.addItem(method.name, key)
        self.algorithms.currentIndexChanged.connect(self._switch)
        root.addWidget(self.algorithms)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        root.addWidget(self.scroll, 1)

        presets = QHBoxLayout()
        load = QPushButton("加载预设…")
        save = QPushButton("保存预设…")
        load.clicked.connect(self.load_requested)
        save.clicked.connect(self.save_requested)
        presets.addWidget(load)
        presets.addWidget(save)
        root.addLayout(presets)
        self.show_settings(DEFAULT_APP_ALGORITHM, resolve_parameters(DEFAULT_APP_ALGORITHM))

    @property
    def algorithm(self) -> str:
        return self._algorithm

    def values(self) -> dict:
        return {key: widget.currentData() if isinstance(widget, QComboBox) else widget.value()
                for key, widget in self._inputs.items()}

    def params(self) -> dict:
        return resolve_parameters(self.algorithm, self.values())

    def _switch(self):
        key = self.algorithms.currentData()
        self.show_settings(key, self._history.get(key, resolve_parameters(key)))
        self.changed.emit()

    def select_algorithm(self, algorithm: str):
        self.algorithms.setCurrentIndex(self.algorithms.findData(algorithm))

    def reset(self):
        self.show_settings(self.algorithm, resolve_parameters(self.algorithm))
        self.changed.emit()

    def show_settings(self, algorithm: str, values: dict):
        self._history[self._algorithm] = self.values()
        self._algorithm = algorithm
        with QSignalBlocker(self.algorithms):
            self.algorithms.setCurrentIndex(self.algorithms.findData(algorithm))
        body = QWidget()
        body.setObjectName("parameterBody")
        container = QVBoxLayout(body)
        container.setContentsMargins(0, 0, 4, 4)
        container.setSpacing(16)
        self._inputs.clear()
        groups = ALGORITHMS[algorithm].groups
        for group, fields in groups:
            layout = QVBoxLayout()
            layout.setSpacing(5)
            heading = QLabel(group)
            heading.setProperty("group", True)
            layout.addWidget(heading)
            for field in fields:
                label = muted_label(field.label)
                label.setToolTip(field.hint)
                if isinstance(field, Choice):
                    control = QComboBox()
                    control.setAccessibleName(field.label)
                    for key, title in field.options:
                        control.addItem(title, key)
                    control.setCurrentIndex(control.findData(values.get(field.key, field.default)))
                    control.currentIndexChanged.connect(self._updated)
                else:
                    control = NumericInput(field, values.get(field.key, field.default))
                    control.changed.connect(self._updated)
                    control.dragging.connect(self.dragging)
                self._inputs[field.key] = control
                control.setToolTip(field.hint)
                row = QHBoxLayout()
                row.setSpacing(8)
                label.setMinimumWidth(82)
                row.addWidget(label)
                row.addWidget(control, 1)
                layout.addLayout(row)
            container.addLayout(layout)
        if not groups:
            container.addWidget(muted_label("此方法使用全局直方图。"))
        container.addStretch(1)
        self.scroll.setWidget(body)
        self._sync_enabled()

    def _updated(self):
        self._sync_enabled()
        self.changed.emit()

    def _sync_enabled(self):
        if self.algorithm != "proposed":
            return
        values = self.values()
        enabled = values["denoiser"] != "none"
        self._inputs["denoise_mode"].setEnabled(enabled)
        self._inputs["noise_adaptive"].setEnabled(enabled)
        self._inputs["beta"].setEnabled(enabled and values["denoise_mode"] == "continuous")
