"""Desktop image workspace with debounced preview and original-size processing."""

from collections.abc import Callable
from math import isinf
from pathlib import Path
from threading import Event

from PyQt5.QtCore import QSize, QThread, QThreadPool, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QIcon, QKeySequence, QPixmap
from PyQt5.QtWidgets import (
    QAction, QActionGroup, QButtonGroup, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QProgressBar, QPushButton, QSizePolicy, QSplitter,
    QStyle, QTabBar, QToolButton, QVBoxLayout, QWidget,
)

from algorithms import ALGORITHMS, SYSTEM_TITLE, resolve_parameters
from algorithms.adaptive import NOISE_VIEW_MAX
from algorithms.exposure_correction import STOP_LIMIT
from image_io import IMAGE_FILTER, discover_images
from processing import (
    Run, batch_process, display_map, export_run, load_preset, metrics_row, read_run_text_region, save_preset, write_csv,
)
from .canvas import ImageCanvas, qimage
from .controls import ParameterPanel, muted_label
from .dialogs import BatchDialog, CompareDialog, TextReadingDialog
from .jobs import Thumbnails, Worker


class MainWindow(QMainWindow):
    start_task = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(SYSTEM_TITLE)
        self.setMinimumSize(980, 680)
        self.resize(1320, 820)
        self.setAcceptDrops(True)
        self._items: dict[Path, QListWidgetItem] = {}
        self._references: dict[Path, Path] = {}
        self._source: Path | None = None
        self._shown: Run | None = None
        self._ready: Run | None = None
        self._revision = 0
        self._dragging = False
        self._pending: str | None = None
        self._running: str | None = None
        self._choosing_batch = False
        self._callback: Callable | None = None
        self._closing = False
        self._comparison = None
        self._compare_choices: list[str] = []
        self._view_images = {}
        self._batch_cancel: Event | None = None
        self._thumbnail_cancel = Event()
        self.thumbnail_pool = QThreadPool(self)
        self.thumbnail_pool.setMaxThreadCount(2)

        self.worker = Worker()
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.finished.connect(self.worker.deleteLater)
        self.start_task.connect(self.worker.execute)
        self.worker.finished.connect(self._task_finished)
        self.worker.progress.connect(self._batch_progress)
        self.preview_timer = self._timer(lambda: self._queue("preview"))
        self.full_timer = self._timer(lambda: self._queue("full"))
        self._build_workspace()
        self._build_menu()
        self._reset_metrics()
        self._render()
        self._refresh_actions()
        self.statusBar().showMessage("导入图像后自动处理")
        self.thread.start()

    def _timer(self, callback) -> QTimer:
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(callback)
        return timer

    def _button(self, title: str, callback: Callable, primary: bool = False) -> QPushButton:
        button = QPushButton(title)
        if primary:
            button.setProperty("primary", True)
        button.clicked.connect(callback)
        return button

    def _build_workspace(self):
        self.files = QListWidget()
        self.files.setAccessibleName("已导入图像")
        self.files.setIconSize(QSize(52, 42))
        self.files.setSpacing(3)
        self.files.currentItemChanged.connect(self._select_source)
        self.file_count = muted_label("0 张")
        library = QFrame()
        library.setProperty("panel", True)
        library.setMinimumWidth(150)
        layout = QVBoxLayout(library)
        layout.setContentsMargins(8, 12, 8, 8)
        layout.setSpacing(10)
        library_head = QHBoxLayout()
        library_head.setContentsMargins(4, 0, 4, 0)
        images = QLabel("图像")
        images.setProperty("section", True)
        library_head.addWidget(images)
        library_head.addStretch()
        library_head.addWidget(self.file_count)
        layout.addLayout(library_head)
        layout.addWidget(self.files, 1)

        self.parameters = ParameterPanel()
        self.parameters.changed.connect(self._settings_changed)
        self.parameters.dragging.connect(self._dragging_changed)
        self.parameters.load_requested.connect(self._load_preset)
        self.parameters.save_requested.connect(self._save_preset)

        panes = QSplitter(Qt.Horizontal)
        panes.setChildrenCollapsible(False)
        panes.setHandleWidth(8)
        panes.addWidget(library)
        panes.addWidget(self._build_stage())
        panes.addWidget(self.parameters)
        panes.setStretchFactor(0, 0)
        panes.setStretchFactor(1, 1)
        panes.setStretchFactor(2, 0)
        panes.setSizes([194, 794, 288])

        workspace = QWidget()
        workspace.setObjectName("workspace")
        outer = QVBoxLayout(workspace)
        outer.setContentsMargins(16, 12, 16, 8)
        outer.setSpacing(12)
        head = QHBoxLayout()
        head.setSpacing(8)
        title = QLabel(SYSTEM_TITLE)
        title.setWordWrap(True)
        title.setObjectName("title")
        subtitle = QLabel("Retinex 算法对比工作台")
        subtitle.setObjectName("subtitle")
        branding = QVBoxLayout()
        branding.setSpacing(2)
        branding.addWidget(title)
        branding.addWidget(subtitle)
        head.addLayout(branding)
        head.addStretch(1)
        head.addWidget(self._button("导入图像…", self._open_images, primary=True))
        head.addWidget(self._button("打开文件夹…", self._open_folder))
        self.batch_button = self._button("批量处理…", self._batch)
        self.export_button = self._button("导出结果…", self._export)
        head.addWidget(self.batch_button)
        head.addWidget(self.export_button)
        outer.addLayout(head)
        outer.addWidget(panes, 1)
        outer.addWidget(self._build_metrics())
        self.setCentralWidget(workspace)

        self.progress = QProgressBar()
        self.progress.setFixedWidth(116)
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.cancel_button = self._button("停止批处理", self._cancel_batch)
        self.cancel_button.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().addPermanentWidget(self.cancel_button)

    def _build_stage(self) -> QFrame:
        stage = QFrame()
        stage.setObjectName("stage")
        layout = QVBoxLayout(stage)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        heading = QHBoxLayout()
        heading.setContentsMargins(4, 0, 4, 0)
        self.filename = QLabel("图像预览")
        self.filename.setTextFormat(Qt.PlainText)
        self.filename.setProperty("section", True)
        self.filename.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.dimensions = muted_label()
        heading.addWidget(self.filename, 1)
        heading.addWidget(self.dimensions)
        layout.addLayout(heading)
        self.tabs = QTabBar()
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        for title in ("结果对比", "光照图", "增益图", "去噪强度", "去噪对比"):
            self.tabs.addTab(title)
        self.tabs.currentChanged.connect(self._render)
        layout.addWidget(self.tabs)

        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.modes = QButtonGroup(self)
        self.modes.setExclusive(True)
        self.mode_buttons = []
        for index, title in enumerate(("并排", "滑动分割", "多算法")):
            control = QToolButton()
            control.setText(title)
            control.setCheckable(True)
            control.setChecked(index == 0)
            self.modes.addButton(control, index)
            self.mode_buttons.append(control)
            bar.addWidget(control)
        self.modes.idClicked.connect(self._set_mode)
        self.compare_button = self._button("选择算法…", self._compare)
        bar.addWidget(self.compare_button)
        self.map_info = muted_label()
        bar.addWidget(self.map_info, 1)
        self.text_button = self._button("识读选区", self._recognize_crop)
        self.text_button.setToolTip("框选一行文字后，比较原图与不同处理的本地识读结果。")
        self.text_button.setEnabled(False)
        bar.addWidget(self.text_button)
        self.reset_crop_button = self._button("还原区域", self._reset_crop)
        self.reset_crop_button.setEnabled(False)
        bar.addWidget(self.reset_crop_button)
        layout.addLayout(bar)

        self.canvas = ImageCanvas()
        self.canvas.setAccessibleName("图像对比与局部放大")
        self.canvas.crop_changed.connect(self.reset_crop_button.setEnabled)
        self.canvas.crop_changed.connect(self._refresh_actions)
        layout.addWidget(self.canvas, 1)
        self.canvas_hint = muted_label()
        self.canvas_hint.setWordWrap(True)
        self.canvas_hint.setContentsMargins(4, 0, 4, 0)
        layout.addWidget(self.canvas_hint)
        return stage

    def _build_metrics(self) -> QFrame:
        metrics = QFrame()
        metrics.setProperty("panel", True)
        layout = QVBoxLayout(metrics)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(4)
        row = QHBoxLayout()
        row.setSpacing(12)
        self.metric_values = {}
        for key, title in (("psnr", "PSNR"), ("ssim", "SSIM"), ("loe", "LOE"), ("niqe", "NIQE"), ("time", "算法耗时")):
            cell = QVBoxLayout()
            cell.setSpacing(2)
            label, value = QLabel(title), QLabel("—")
            label.setProperty("metricName", True)
            value.setProperty("metricValue", True)
            value.setMinimumWidth(66)
            self.metric_values[key] = value
            cell.addWidget(label)
            cell.addWidget(value)
            row.addLayout(cell, 1)
        self.reference_button = self._button("选择参考图…", self._choose_reference)
        self.clear_reference_button = self._button("清除参考", self._clear_reference)
        self.csv_button = self._button("导出 CSV…", self._export_csv)
        row.addWidget(self.reference_button)
        row.addWidget(self.clear_reference_button)
        row.addWidget(self.csv_button)
        layout.addLayout(row)
        self.quality_note = muted_label()
        self.quality_note.setTextFormat(Qt.PlainText)
        self.quality_note.setWordWrap(True)
        layout.addWidget(self.quality_note)
        return metrics

    def _action(self, menu, name: str, callback, shortcut=None) -> QAction:
        action = menu.addAction(name)
        action.triggered.connect(callback)
        if shortcut:
            action.setShortcut(shortcut)
        return action

    def _build_menu(self):
        files = self.menuBar().addMenu("文件")
        self._action(files, "导入图像…", self._open_images, QKeySequence.Open)
        self._action(files, "打开文件夹…", self._open_folder, "Ctrl+Shift+O")
        files.addSeparator()
        self.export_action = self._action(files, "导出结果…", self._export, "Ctrl+E")
        self._action(files, "退出", self.close, QKeySequence.Quit)
        algorithms = self.menuBar().addMenu("算法")
        self.algorithm_actions = {}
        group = QActionGroup(self)
        group.setExclusive(True)
        for key, method in ALGORITHMS.items():
            action = self._action(algorithms, method.name, lambda checked=False, name=key: self.parameters.select_algorithm(name))
            action.setCheckable(True)
            action.setChecked(key == self.parameters.algorithm)
            group.addAction(action)
            self.algorithm_actions[key] = action
        view = self.menuBar().addMenu("视图")
        for index, title in enumerate(("并排对比", "滑动分割", "多算法对比")):
            self._action(view, title, lambda checked=False, mode=index: self._show_comparison_mode(mode))
        self._action(view, "还原区域", self._reset_crop, "R")
        tools = self.menuBar().addMenu("工具")
        self.batch_action = self._action(tools, "批量处理…", self._batch)
        self.reference_action = self._action(tools, "选择参考图…", self._choose_reference)
        self.clear_reference_action = self._action(tools, "清除参考图", self._clear_reference)
        tools.addSeparator()
        self._action(tools, "加载参数预设…", self._load_preset)
        self._action(tools, "保存参数预设…", self._save_preset)
        help_menu = self.menuBar().addMenu("帮助")
        self._action(help_menu, "使用说明", self._help)

    def _help(self):
        QMessageBox.information(
            self, "使用说明",
            "导入图像后，默认按画面调整补光、去噪和白平衡。需要微调时，拖动右侧的整体强度。\n\n"
            "在图上拖拽框选区域可同步放大各结果，双击还原。框选一行文字后，点击「识读选区」查看候选。\n\n"
            "选择同尺寸、同视角的正常曝光参考图可计算 PSNR 与 SSIM。LOE 和 NIQE 在原始尺寸处理后计算。",
        )

    def _alert(self, title: str, message: str):
        alert = QMessageBox(QMessageBox.Warning, title, message, QMessageBox.Ok, self)
        alert.setTextFormat(Qt.PlainText)
        alert.exec_()

    def _open_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "导入图像", "", IMAGE_FILTER)
        if paths:
            self.import_paths([Path(p) for p in paths])

    def _open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "打开图像文件夹")
        if folder:
            self.import_paths([Path(folder)])

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.import_paths([Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()])
        event.acceptProposedAction()

    def import_paths(self, paths: list[Path]):
        try:
            sources = discover_images(paths)
        except OSError as error:
            self._alert("无法导入", str(error))
            return
        if not sources:
            self.statusBar().showMessage("未找到支持的图像文件", 6000)
            return
        new = [path for path in sources if path not in self._items]
        icon = self.style().standardIcon(QStyle.SP_FileIcon)
        for path in new:
            item = QListWidgetItem(icon, path.name)
            item.setData(Qt.UserRole, path)
            item.setToolTip(str(path))
            item.setSizeHint(QSize(130, 50))
            self.files.addItem(item)
            self._items[path] = item
        if new:
            task = Thumbnails(new, self._thumbnail_cancel)
            task.signals.decoded.connect(self._thumbnail)
            self.thumbnail_pool.start(task)
        self.file_count.setText(f"{len(self._items)} 张")
        if self.files.currentItem() is None or not new:
            self.files.setCurrentItem(self._items[sources[0]])
        self._refresh_actions()

    def _thumbnail(self, path, pixels):
        item = self._items.get(path)
        if item is not None:
            item.setIcon(QIcon(QPixmap.fromImage(qimage(pixels))))

    def _select_source(self, item, previous=None):
        self._source = item.data(Qt.UserRole) if item is not None else None
        self.filename.setText(self._source.name if self._source else "图像预览")
        self.filename.setToolTip(str(self._source) if self._source else "")
        self.dimensions.clear()
        self._shown = None
        self._view_images.clear()
        self.canvas.reset_crop()
        self._invalidate()

    def _settings_changed(self):
        self.algorithm_actions[self.parameters.algorithm].setChecked(True)
        if self._shown is not None and self._shown.algorithm != self.parameters.algorithm:
            self._shown = None
            self._view_images.clear()
        self._invalidate()

    def _dragging_changed(self, dragging: bool):
        self._dragging = dragging
        if dragging:
            self.full_timer.stop()
            self._pending = None
        elif self._source and self._ready is None:
            self.full_timer.start(260)

    def _invalidate(self, preview: bool = True):
        self._revision += 1
        self._ready = None
        self._pending = None
        if preview:
            self._comparison = None
        self._reset_metrics()
        self._refresh_actions()
        self._render()
        if self._source is None:
            return
        if preview and (not self._dragging or not self.preview_timer.isActive()):
            self.preview_timer.start(100)
        if not self._dragging:
            self.full_timer.start(420 if preview else 70)
        if self._running is None:
            self.statusBar().showMessage("等待更新预览…" if preview else "更新质量指标…")

    def _queue(self, kind: str):
        if kind == "full":
            self.preview_timer.stop()
        if self._pending != "full":
            self._pending = kind
        self._dispatch()

    def _dispatch(self):
        if self._running or self._choosing_batch or self._closing or not self._pending or self._source is None:
            return
        preview = self._pending == "preview"
        self._pending = None
        source, algorithm = self._source, self.parameters.algorithm
        reference = self._references.get(source)
        revision = self._revision
        try:
            params = self.parameters.params()
        except ValueError as error:
            self.statusBar().showMessage(str(error))
            return

        def apply_result(run: Run | None, error: str):
            if revision != self._revision:
                return
            if error:
                self.statusBar().showMessage(error)
                if self._shown is None:
                    self.canvas.set_content([], empty="无法读取或处理这张图像")
                return
            self._shown = run
            self._view_images.clear()
            w, h = run.source_size
            self.dimensions.setText(f"{w} × {h}" + (" · 预览" if run.preview else ""))
            if not preview:
                self._ready = run
                self._show_metrics(run)
            self._render()
            message = "预览已更新，正在准备原始尺寸结果" if preview else "原始尺寸处理完成"
            self.statusBar().showMessage(message)

        self._submit(
            "preview" if preview else "full", "正在生成预览…" if preview else "正在处理原始尺寸图像…",
            lambda processor: processor.run(source, algorithm, params, preview=preview, reference=reference), apply_result,
        )

    def _submit(self, kind: str, status: str, operation, callback):
        self._running, self._callback = kind, callback
        self.progress.setRange(0, 0)
        self.progress.show()
        self.statusBar().showMessage(status)
        self._refresh_actions()
        self.start_task.emit(operation)

    def _task_finished(self, value, error: str):
        callback = self._callback
        self._running = self._callback = None
        self.progress.hide()
        if self._closing:
            self.close()
            return
        callback(value, error)
        self._refresh_actions()
        self._dispatch()

    def _refresh_actions(self):
        ready = self._ready is not None and self._running is None
        for control in (self.export_button, self.export_action, self.csv_button):
            control.setEnabled(ready)
        for control in (self.batch_button, self.batch_action):
            control.setEnabled(bool(self._items) and self._running is None)
        for control in (self.reference_button, self.reference_action):
            control.setEnabled(self._source is not None)
        has_reference = self._source in self._references
        self.clear_reference_button.setVisible(has_reference)
        self.clear_reference_action.setEnabled(has_reference)
        self.compare_button.setEnabled(ready)
        self.text_button.setEnabled(ready and self.canvas.selected_region(*self._ready.source_size) is not None)

    def _view_image(self, key: str, get_pixels):
        if key not in self._view_images:
            self._view_images[key] = qimage(get_pixels())
        return self._view_images[key]

    def _render(self):
        run = self._shown
        intermediates = run is not None and "illumination" in run.intermediates
        for index in range(1, self.tabs.count()):
            self.tabs.setTabEnabled(index, intermediates)
        if not intermediates and self.tabs.currentIndex() != 0:
            self.tabs.setCurrentIndex(0)
        tab = self.tabs.currentIndex()
        mode = self.modes.checkedId()
        for button in self.mode_buttons:
            button.setVisible(tab == 0)
            button.setEnabled(run is not None)
        self.compare_button.setVisible(tab == 0 and mode == 2)
        self.text_button.setVisible(tab == 0)
        self.map_info.clear()
        if run is None:
            self.canvas.set_content([], empty="拖入图像或文件夹" if self._source is None else "正在打开图像…")
            self.canvas_hint.clear()
            return

        self.canvas_hint.setText("在图像上框选区域以同步放大，双击还原。")
        if tab == 0:
            original = ("原图", self._view_image("original", lambda: run.original))
            if mode == 2:
                panels = [original, *self._comparison] if self._comparison else [original]
                self.map_info.setText("" if self._comparison else "选择要对比的算法")
                self.canvas.set_content(panels)
            else:
                result = self._view_image("output", lambda: run.output)
                if mode == 1:
                    self.canvas_hint.setText("拖动分割线查看原图和结果，框选区域可放大。")
                self.canvas.set_content([original, (ALGORITHMS[run.algorithm].name, result)], split=mode == 1)
        elif tab == 1:
            exposure = run.intermediates.get("exposure_gain")
            if exposure is None:
                self.map_info.setText(f"全局伽马 {run.intermediates['global_gamma']:.3f}")
            else:
                self.map_info.setText(f"全局曲线起始增益 {exposure:.2f}×")
            images = (("初始光照", "illumination_initial"), ("细化光照", "illumination"), ("调整后光照", "illumination_adjusted"))
            self.canvas.set_content([(label, self._view_image(key, lambda: display_map(run, key))) for label, key in images])
        elif tab == 2:
            gain = self._view_image("gain", lambda: display_map(run, "gain"))
            if "exposure_correction" in run.intermediates:
                correction = self._view_image("exposure_correction", lambda: display_map(run, "exposure_correction"))
                self.map_info.setText(f"修正图　黑 −{STOP_LIMIT:g} 档　灰 0 档　白 +{STOP_LIMIT:g} 档")
                self.canvas_hint.setText("以自适应 Retinex 为基准，+1 档增益翻倍，−1 档增益减半。")
                panels = [(f"最终增益 · 1 至 {run.gain_limit:g}×", gain), ("曝光修正", correction)]
                if "relight_weight" in run.intermediates:
                    weight = self._view_image("relight_weight", lambda: display_map(run, "relight_weight"))
                    balance = self._view_image("white_balance_shift", lambda: display_map(run, "white_balance_shift"))
                    panels.extend((("补光参与度 · 黑色为保护区", weight), ("白平衡调整幅度", balance)))
                    self.canvas_hint.setText("补光参与度越亮，融合算法的调整保留得越多。白平衡图越亮，颜色修正越多。")
                self.canvas.set_content(panels)
            else:
                self.map_info.setText(f"黑色 1×   白色 {run.gain_limit:g}×")
                self.canvas.set_content([("增益图", gain)])
        elif tab == 3:
            weight = self._view_image("denoise_weight", lambda: display_map(run, "denoise_weight"))
            if "amplified_noise" in run.intermediates:
                noise = self._view_image("amplified_noise", lambda: display_map(run, "amplified_noise"))
                legend = f"噪声图白色 ≥ {NOISE_VIEW_MAX:g}"
                confidence = run.intermediates.get("fusion_noise_confidence")
                if confidence is not None and run.params.get("fusion_strength", 0) > 0:
                    legend += f"　噪声特征得分 {confidence:.2f} / 1"
                    self.canvas_hint.setText("得分越高，暗部额外提亮越少。开启去噪时，算法也会加强暗部降噪。")
                panels = [("亮度去噪权重", weight), ("放大后噪声估计", noise)]
                if "regional_denoise_control" in run.intermediates:
                    key = "regional_denoise_control"
                    control = self._view_image(key, lambda: display_map(run, key))
                    split = "regional_chroma_control" in run.intermediates
                    panels.append(("亮度区域调节" if split else "实际区域调节 · 中灰为原融合", control))
                    self.canvas_hint.setText("框选同一区域放大。调节图越亮，去噪相对原融合越强；越暗则保留更多细节。")
                    if split:
                        key = "regional_chroma_control"
                        control = self._view_image(key, lambda: display_map(run, key))
                        panels.append(("色度区域调节", control))
                if "stroke_protection" in run.intermediates:
                    strokes = self._view_image("stroke_protection", lambda: display_map(run, "stroke_protection"))
                    panels.append(("笔画保护 · 越亮越强", strokes))
                self.map_info.setText(legend)
                self.canvas.set_content(panels)
            else:
                method, mode = run.params["denoiser"], run.params["denoise_mode"]
                meaning = "去噪已关闭" if method == "none" else ("弱 / 强混合权重 α" if mode == "mix" else "归一化连续去噪强度")
                self.map_info.setText(meaning)
                self.canvas.set_content([("黑色较弱 · 白色较强", weight)])
        else:
            original = self._view_image("original", lambda: run.original)
            denoised = self._view_image("denoised", lambda: run.intermediates["denoised"])
            self.canvas.set_content([("去噪前", original), ("去噪后 · 增益应用前", denoised)])

    def _set_mode(self, mode: int):
        self.mode_buttons[mode].setChecked(True)
        self._render()

    def _show_comparison_mode(self, mode: int):
        self.tabs.setCurrentIndex(0)
        self._set_mode(mode)

    def _reset_crop(self):
        self.canvas.reset_crop()

    def _recognize_crop(self):
        run = self._ready
        if run is None or self._running is not None:
            return
        bounds = self.canvas.selected_region(*run.source_size)
        if bounds is None:
            return
        x0, y0, x1, y1 = bounds
        roi = (slice(y0, y1), slice(x0, x1))

        def done(result, error):
            if self._ready is not run or self.canvas.selected_region(*run.source_size) != bounds:
                return
            if error:
                self.statusBar().showMessage("文字识读未完成")
                self._alert("文字识读", error)
            else:
                self.statusBar().showMessage("选区文字识读完成")
                TextReadingDialog(result, self).exec_()

        self._submit("text", "正在识读选区…", lambda _: read_run_text_region(run, roi), done)

    def _compare(self):
        if self._ready is None or self._running is not None:
            return
        try:
            params = self.parameters.params()
        except ValueError as error:
            self._alert("参数无效", str(error))
            return
        source, current, revision = self._source, self.parameters.algorithm, self._revision
        dialog = CompareDialog(current, self._compare_choices, self)
        if dialog.exec_() != QDialog.Accepted or self._running:
            return
        chosen = dialog.selected()
        self._compare_choices = chosen
        ready = self._ready

        def compare(processor):
            images = []
            for algorithm in chosen:
                selected = params if algorithm == current else resolve_parameters(algorithm)
                if ready is not None and ready.algorithm == algorithm and ready.params == selected:
                    output = ready.output
                else:
                    output = processor.run(source, algorithm, selected, report=False).output
                images.append((ALGORITHMS[algorithm].name, qimage(output)))
            return images

        def done(images, error):
            if revision != self._revision:
                return
            if error:
                self.statusBar().showMessage(error)
                return
            self._comparison = images
            self._render()
            self.statusBar().showMessage("多算法对比已更新")

        self._submit("compare", "正在生成多算法对比…", compare, done)

    def _reference_note(self) -> str:
        reference = self._references.get(self._source)
        return f"参考图 · {reference.name}" if reference else "选取参考图可计算 PSNR 和 SSIM"

    def _reset_metrics(self):
        for label in self.metric_values.values():
            label.setText("—")
        self.quality_note.setText(self._reference_note())

    def _show_metrics(self, run: Run):
        scores = run.scores
        specs = (("psnr", scores.psnr, 2, " dB"), ("ssim", scores.ssim, 4, ""),
                 ("loe", scores.loe, 2, ""), ("niqe", scores.niqe, 3, ""), ("time", run.seconds, 3, " s"))
        for key, score, digits, unit in specs:
            value = "—" if score is None else ("∞" if isinf(score) else f"{score:.{digits}f}") + unit
            self.metric_values[key].setText(value)
        note = self._reference_note()
        self.quality_note.setText(f"{note}  ·  {scores.note}" if scores.note else note)

    def _choose_reference(self):
        if self._source is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择正常曝光参考图", str(self._source.parent), IMAGE_FILTER)
        if path:
            self._references[self._source] = Path(path)
            self._invalidate(preview=False)

    def _clear_reference(self):
        if self._references.pop(self._source, None) is not None:
            self._invalidate(preview=False)

    def _save_preset(self):
        try:
            params = self.parameters.params()
            path, _ = QFileDialog.getSaveFileName(self, "保存参数预设", "preset.json", "JSON (*.json)")
            if path:
                save_preset(Path(path), self.parameters.algorithm, params)
                self.statusBar().showMessage("参数预设已保存", 5000)
        except (OSError, ValueError) as error:
            self._alert("无法保存参数预设", str(error))

    def _load_preset(self):
        path, _ = QFileDialog.getOpenFileName(self, "加载参数预设", "", "JSON (*.json)")
        if not path:
            return
        try:
            algorithm, params = load_preset(Path(path))
            self.parameters.show_settings(algorithm, params)
            self._settings_changed()
            if self._source is None:
                self.statusBar().showMessage("参数预设已加载", 5000)
        except (OSError, ValueError) as error:
            self._alert("无法加载参数预设", str(error))

    def _export(self):
        if self._ready is None or self._running:
            return
        run = self._ready
        reference = self._references.get(run.source)
        folder = QFileDialog.getExistingDirectory(self, "选择结果导出目录", str(run.source.parent))
        if folder and self._running is None:
            self._submit("export", "正在写入 PNG、CSV 和参数文件…",
                         lambda _: export_run(run, Path(folder), reference), self._export_finished)

    def _export_finished(self, folder, error):
        if error:
            self._alert("导出失败", error)
            self.statusBar().showMessage("导出失败")
        else:
            self.statusBar().showMessage(f"结果已导出到 {folder}", 15000)

    def _export_csv(self):
        run = self._ready
        if run is None:
            return
        filename, _ = QFileDialog.getSaveFileName(self, "导出指标 CSV", "metrics.csv", "CSV (*.csv)")
        if filename:
            try:
                write_csv(Path(filename), [metrics_row(run, self._references.get(run.source))])
                self.statusBar().showMessage("指标 CSV 已保存", 5000)
            except OSError as error:
                self._alert("无法导出 CSV", str(error))

    def _batch(self):
        if not self._items or self._running:
            return
        try:
            params = self.parameters.params()
        except ValueError as error:
            self._alert("参数无效", str(error))
            return
        algorithm = self.parameters.algorithm
        directory = Path(__file__).resolve().parents[1] / "results"
        dialog = BatchDialog(len(self._items), algorithm, directory, self)
        self._choosing_batch = True
        try:
            accepted = dialog.exec_() == QDialog.Accepted
        finally:
            self._choosing_batch = False
        if not accepted:
            self._dispatch()
            return
        output, ref_dir = dialog.directories()
        sources, references = list(self._items), dict(self._references)
        cancel = self._batch_cancel = Event()
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self._submit("batch", "正在启动批处理…", lambda _: batch_process(
            sources, output, algorithm, params, reference_directory=ref_dir, references=references,
            progress=self.worker.progress.emit, cancel=cancel,
        ), self._batch_finished)

    def _batch_progress(self, index: int, total: int, name: str):
        self.progress.setRange(0, total)
        self.progress.setValue(index)
        self.statusBar().showMessage(f"批量处理 {index + 1}/{total} · {name}")

    def _cancel_batch(self):
        if self._batch_cancel is not None:
            self._batch_cancel.set()
            self.cancel_button.setEnabled(False)
            self.statusBar().showMessage("将在当前图像处理结束后停止")

    def _batch_finished(self, result, error: str):
        self.cancel_button.hide()
        self._batch_cancel = None
        if error:
            self._alert("批处理失败", error)
            self.statusBar().showMessage("批处理失败")
            return
        processed = result.succeeded + result.failed
        state = "批处理已停止" if processed < result.total else "批处理完成"
        self.statusBar().showMessage(f"{state} · 成功 {result.succeeded} 张 · 失败 {result.failed} 张")
        message = f"成功 {result.succeeded} 张，失败 {result.failed} 张。\n\n结果目录\n{result.directory}"
        box = QMessageBox(QMessageBox.Information, state, message, QMessageBox.Ok, self)
        box.setTextFormat(Qt.PlainText)
        box.exec_()

    def closeEvent(self, event):
        self.preview_timer.stop()
        self.full_timer.stop()
        self._thumbnail_cancel.set()
        self.thumbnail_pool.clear()
        if self._running:
            self._closing = True
            self._cancel_batch()
            self.setEnabled(False)
            self.statusBar().showMessage("正在结束当前任务…")
            event.ignore()
            return
        self.thread.quit()
        self.thread.wait()
        event.accept()
