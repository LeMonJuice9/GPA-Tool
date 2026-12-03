from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QDialog, QFrame, QGroupBox, QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSplitter,
    QScrollArea, QTabWidget, QToolButton, QVBoxLayout, QWidget, QWidgetAction,
)

from .preview_workspace import PreviewWorkspace
from .project import Project, SUPPORTED
from .results_view import ResultsView
from .science_config import dump_run_config, prepare_run_config
from .science_form import ScienceForm
from .scale_calculator import ScaleCalculator
from .stage_preview import FFTPreviewLoader
from .task_runner import TaskRunner

IMAGE_FILTER = "图像 (*.dm3 *.png *.jpg *.jpeg *.npy *.tif *.tiff)"
WORKFLOWS = ("GPA1st", "Merge1st", "GPAOnly", "MergeOnly")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.project = Project()
        self.project_path: Path | None = None
        self._dirty = False
        self._run_temp: tempfile.TemporaryDirectory | None = None
        self._run_active = False
        self._run_started_at = 0.0
        self._shown_stage_files: set[Path] = set()
        self._fft_loaders: dict[Path, FFTPreviewLoader] = {}
        self.stage_timer = QTimer(self)
        self.stage_timer.setInterval(1200)
        self.stage_timer.timeout.connect(self._poll_stage_outputs)
        self.runner = TaskRunner(self)
        self.runner.message.connect(self._run_log)
        self.runner.completed.connect(self._run_completed)
        self.runner.failed.connect(self._run_failed)
        self.resize(1440, 900)
        self.setMinimumSize(1020, 640)
        self.setAcceptDrops(True)
        self._build_ui()
        self._apply_style()
        self._sync_to_ui(reload_form=True)

    def _build_ui(self) -> None:
        toolbar = self.addToolBar("常用操作")
        toolbar.setMovable(False)
        file_menu = self.menuBar().addMenu("文件")
        for label, slot, shortcut in [
            ("新建项目", self.new_project, QKeySequence.New),
            ("打开项目", self.open_project, QKeySequence.Open),
            ("保存项目", self.save_project, QKeySequence.Save),
            ("导入图像", self.import_files, None),
            ("批量导入文件夹", self.import_folder, None),
            ("预览结果…", self.open_result, None),
        ]:
            action = QAction(label, self)
            action.triggered.connect(slot)
            if shortcut is not None:
                action.setShortcut(shortcut)
            file_menu.addAction(action)
            if label == "导入图像":
                toolbar.addAction(action)
        toolbar.addAction("平铺预览", lambda: self.preview_workspace.tileSubWindows())
        draw_menu = self.menuBar().addMenu("工具")
        draw_button = QToolButton()
        draw_button.setText("绘图 ▾")
        draw_button.setPopupMode(QToolButton.InstantPopup)
        draw_button.setMenu(draw_menu)
        toolbar.addWidget(draw_button)
        draw_group = QActionGroup(self)
        draw_group.setExclusive(True)
        shape_row = QWidget()
        shape_layout = QHBoxLayout(shape_row)
        shape_layout.setContentsMargins(4, 4, 4, 4)
        for label in ("平移", "选择/移动标注", "直线", "矩形", "圆形"):
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(label == "平移")
            action.triggered.connect(lambda _checked=False, name=label: self.preview_workspace.set_tool(name))
            draw_group.addAction(action)
            if label in {"直线", "矩形", "圆形"}:
                action.triggered.connect(draw_menu.close)
                button = QToolButton()
                button.setDefaultAction(action)
                shape_layout.addWidget(button)
            else:
                draw_menu.addAction(action)
        shape_action = QWidgetAction(self)
        shape_action.setDefaultWidget(shape_row)
        draw_menu.addAction(shape_action)
        draw_menu.addSeparator()
        delete_action = draw_menu.addAction("删除选中标注")
        delete_action.triggered.connect(lambda: self.preview_workspace.delete_selected_annotations())

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        left = QWidget()
        left.setMinimumWidth(250)
        left_layout = QVBoxLayout(left)
        input_heading = QLabel("输入图像")
        input_heading.setObjectName("sectionTitle")
        left_layout.addWidget(input_heading)
        input_hint = QLabel("同一批次使用同一种格式；列表顺序即拼接顺序")
        input_hint.setObjectName("muted")
        input_hint.setWordWrap(True)
        left_layout.addWidget(input_hint)
        add_row = QHBoxLayout()
        for label, slot in [("＋ 导入", self.import_files), ("导入文件夹", self.import_folder)]:
            button = QPushButton(label)
            button.clicked.connect(slot)
            add_row.addWidget(button)
        left_layout.addLayout(add_row)
        self.file_list = QListWidget()
        self.file_list.setAlternatingRowColors(True)
        self.file_list.currentRowChanged.connect(self.preview_selected)
        self.file_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.file_list.customContextMenuRequested.connect(self._input_context_menu)
        self.file_list.setToolTip("选择图像预览；鼠标点击列表项后可调整拼接顺序")
        left_layout.addWidget(self.file_list)
        row = QHBoxLayout()
        for label, slot in [("上移", lambda: self.move_selected(-1)), ("下移", lambda: self.move_selected(1)), ("移除", self.remove_selected)]:
            button = QPushButton(label)
            button.clicked.connect(slot)
            row.addWidget(button)
        left_layout.addLayout(row)
        self.input_info = QLabel("尚未导入图像")
        self.input_info.setObjectName("muted")
        self.input_info.setWordWrap(True)
        left_layout.addWidget(self.input_info)

        center = QTabWidget()
        self.preview_workspace = PreviewWorkspace()
        self.results_view = ResultsView()
        self.results_view.closed.connect(self._on_hdf5_closed)
        self.results_view.open_requested.connect(self.open_hdf5)
        self.task_log = QPlainTextEdit()
        self.task_log.setReadOnly(True)
        self.task_log.document().setMaximumBlockCount(2000)
        center.addTab(self.preview_workspace, "多图预览")
        center.addTab(self.results_view, "HDF5 数值场")
        center.addTab(self.task_log, "任务日志")
        self.tabs = center
        self.preview_info = QLabel("选择图像进行预览；子窗口可拖动、调大小。滚轮缩放，工具栏可画线、框、圆。")
        self.preview_info.setObjectName("muted")
        middle = QWidget()
        middle_layout = QVBoxLayout(middle)
        middle_layout.addWidget(center)
        middle_layout.addWidget(self.preview_info)
        fit_button = QPushButton("适合窗口")
        fit_button.clicked.connect(self.fit_current_view)
        middle_layout.addWidget(fit_button)

        right = QWidget()
        right.setMinimumWidth(390)
        right_outer = QVBoxLayout(right)
        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        right_outer.addWidget(settings_scroll, 1)
        right_body = QWidget()
        right_layout = QVBoxLayout(right_body)
        settings_scroll.setWidget(right_body)
        settings_heading = QLabel("项目设置")
        settings_heading.setObjectName("sectionTitle")
        right_layout.addWidget(settings_heading)
        self.project_name = QLabel()
        self.project_name.setObjectName("projectName")
        right_layout.addWidget(self.project_name)
        basic_group = QGroupBox("输入与工作流")
        form = QFormLayout(basic_group)
        self.workflow = QComboBox()
        self.workflow.addItems(["GPA1st · 逐图后拼接", "Merge1st · 先拼原图",
                                "GPAOnly · 单图 GPA", "MergeOnly · 仅拼原图"])
        form.addRow("工作流", self.workflow)
        self.dx = self._scale_spin()
        self.dy = self._scale_spin()
        form.addRow("dx (nm/px)", self.dx)
        form.addRow("dy (nm/px)", self.dy)
        self.interface_detect = QCheckBox("检测非晶/晶体材料界面")
        self.interface_detect.setToolTip("仅真实存在材料界面时开启；下方 x 范围用于选取拟合列。")
        form.addRow(self.interface_detect)
        right_layout.addWidget(basic_group)
        scale_hint = QLabel("非 DM3 图像运行前须填写本批数据的真实像素标尺。")
        scale_hint.setObjectName("muted")
        scale_hint.setWordWrap(True)
        right_layout.addWidget(scale_hint)
        separator = QFrame()
        separator.setFrameShape(QFrame.HLine)
        right_layout.addWidget(separator)
        self.science_form = ScienceForm("GPA1st")
        self.science_form.changed.connect(self._mark_dirty)
        self._form_interface = self.science_form.controls[("gpa", "interface", "enabled")]
        self.interface_detect.toggled.connect(self._interface_changed)
        self._form_interface.toggled.connect(self._form_interface_changed)
        right_layout.addWidget(self.science_form)
        options_group = QGroupBox("计算选项")
        self.options_group = options_group
        options_layout = QVBoxLayout(options_group)
        self.system_corrected = QCheckBox("系统校正")
        self.self_corrected = QCheckBox("逐图自校正")
        self.relative_detrended = QCheckBox("相对应变去趋势")
        self.analysis_enabled = QCheckBox("运行后统计分析")
        for checkbox in [self.system_corrected, self.self_corrected, self.relative_detrended, self.analysis_enabled]:
            options_layout.addWidget(checkbox)
            checkbox.toggled.connect(self._mark_dirty)
        right_layout.addWidget(options_group)
        self.overwrite_hdf5 = QCheckBox("允许覆盖同名结果")
        self.overwrite_hdf5.toggled.connect(self._mark_dirty)
        right_layout.addWidget(self.overwrite_hdf5)
        self.workflow.currentIndexChanged.connect(self._workflow_changed)
        self.dx.valueChanged.connect(self._mark_dirty)
        self.dy.valueChanged.connect(self._mark_dirty)
        note = QLabel("参数表单和导入 YAML 共同形成运行配置。结果写入本项目 Results。")
        note.setObjectName("muted")
        note.setWordWrap(True)
        right_layout.addWidget(note)
        check_button = QPushButton("检查项目输入")
        check_button.clicked.connect(self.check_project)
        right_outer.addWidget(check_button)
        self.run_button = QPushButton("运行所选工作流")
        self.run_button.clicked.connect(self.run_analysis)
        right_outer.addWidget(self.run_button)
        self.run_progress = QProgressBar()
        self.run_progress.setRange(0, 0)
        self.run_progress.setVisible(False)
        right_outer.addWidget(self.run_progress)
        right_layout.addStretch()

        splitter.addWidget(left)
        splitter.addWidget(middle)
        splitter.addWidget(right)
        splitter.setSizes([280, 730, 430])
        self.setCentralWidget(splitter)
        self.statusBar().showMessage("就绪 · 可拖入图像、文件夹、项目或 HDF5 结果")

    @staticmethod
    def _scale_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(12)
        spin.setRange(0, 1_000_000)
        spin.setSingleStep(0.001)
        spin.setSpecialValueText("未设置")
        return spin

    def _apply_style(self) -> None:
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #171b24; color: #ecf0f6; font-size: 13px; }
            QToolBar { background: #202633; border-bottom: 1px solid #303848; spacing: 5px; padding: 7px; }
            QToolButton, QPushButton { background: #2a3342; color: #edf2fa; border: 1px solid #384357;
                border-radius: 6px; padding: 7px 10px; }
            QToolButton:hover, QPushButton:hover { background: #36445a; }
            QPushButton:disabled { color: #8791a2; background: #242b37; border-color: #313947; }
            QLabel#sectionTitle { font-size: 17px; font-weight: 700; padding: 4px 0; }
            QLabel#projectName { font-size: 14px; color: #8ec6ed; padding-bottom: 6px; }
            QLabel#muted { color: #aab6c7; }
            QListWidget, QGraphicsView { background: #11151d; border: 1px solid #303848; border-radius: 6px; }
            QListWidget::item { padding: 6px; }
            QListWidget::item:selected { background: #245782; }
            QGroupBox { border: 1px solid #384357; border-radius: 7px; margin-top: 12px; padding: 10px 7px 7px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: #d8e7f5; }
            QComboBox, QDoubleSpinBox { background: #242d3b; color: #edf2fa; border: 1px solid #414d60;
                border-radius: 5px; padding: 5px; min-height: 23px; }
            QTabWidget::pane { border: 1px solid #303848; }
            QTabBar::tab { background: #252d3a; padding: 9px 15px; border: 1px solid #303848; }
            QTabBar::tab:selected { background: #345879; }
            QStatusBar { background: #202633; color: #c1cbda; }
            QSplitter::handle { background: #303848; width: 2px; }
        """)

    def _mark_dirty(self, *_args) -> None:
        self._dirty = True
        if hasattr(self, "_form_interface"):
            self._sync_interface_toggle()
        self._update_title()

    def _update_title(self) -> None:
        self.setWindowTitle(f"GPATool 2.0 · {self.project.name}{' *' if self._dirty else ''}")

    def _workflow_changed(self) -> None:
        workflow = WORKFLOWS[self.workflow.currentIndex()]
        self.project.workflow = workflow
        if workflow != "GPA1st" and self.self_corrected.isChecked():
            self.self_corrected.setChecked(False)
        self.self_corrected.setEnabled(workflow == "GPA1st")
        self.self_corrected.setVisible(workflow == "GPA1st")
        self.options_group.setVisible(workflow != "MergeOnly")
        self.analysis_enabled.setEnabled(workflow != "MergeOnly")
        for widget in (self.system_corrected, self.relative_detrended):
            widget.setEnabled(workflow != "MergeOnly")
        self.science_form.set_workflow(workflow)
        self.interface_detect.setVisible(workflow != "MergeOnly")
        self._sync_interface_toggle()
        self._mark_dirty()

    def _interface_changed(self, checked: bool) -> None:
        with QSignalBlocker(self._form_interface):
            self._form_interface.setChecked(checked)
        self._mark_dirty()

    def _form_interface_changed(self, checked: bool) -> None:
        with QSignalBlocker(self.interface_detect):
            self.interface_detect.setChecked(checked)

    def _sync_interface_toggle(self) -> None:
        with QSignalBlocker(self.interface_detect):
            self.interface_detect.setChecked(self._form_interface.isChecked())

    def _sync_from_ui(self) -> None:
        self.project.workflow = WORKFLOWS[self.workflow.currentIndex()]
        self.project.dx_nm = self.dx.value() or None
        self.project.dy_nm = self.dy.value() or None
        self.project.system_corrected = self.system_corrected.isChecked()
        self.project.self_corrected = self.self_corrected.isChecked()
        self.project.relative_detrended = self.relative_detrended.isChecked()
        self.project.analysis_enabled = self.analysis_enabled.isChecked()
        self.project.overwrite_hdf5 = self.overwrite_hdf5.isChecked()
        self.project.science_yaml = self.science_form.dump_yaml()
        self.project.science_source = self.science_form.source

    def _sync_to_ui(self, *, reload_form: bool = False) -> None:
        blockers = [QSignalBlocker(widget) for widget in (
            self.workflow, self.dx, self.dy, self.system_corrected, self.self_corrected,
            self.relative_detrended, self.analysis_enabled,
            self.overwrite_hdf5,
        )]
        self.workflow.setCurrentIndex(WORKFLOWS.index(self.project.workflow))
        self.dx.setValue(self.project.dx_nm or 0)
        self.dy.setValue(self.project.dy_nm or 0)
        for widget, value in [
            (self.system_corrected, self.project.system_corrected),
            (self.self_corrected, self.project.self_corrected),
            (self.relative_detrended, self.project.relative_detrended),
            (self.analysis_enabled, self.project.analysis_enabled),
            (self.overwrite_hdf5, self.project.overwrite_hdf5),
        ]:
            widget.setChecked(value)
        del blockers
        if reload_form:
            with QSignalBlocker(self.science_form):
                self.science_form.reset(self.project.workflow)
                if self.project.science_yaml:
                    self.science_form.load_yaml(self.project.science_yaml, self.project.science_source)
        self._sync_interface_toggle()
        self.interface_detect.setVisible(self.project.workflow != "MergeOnly")
        self.self_corrected.setEnabled(self.project.workflow == "GPA1st")
        self.self_corrected.setVisible(self.project.workflow == "GPA1st")
        self.options_group.setVisible(self.project.workflow != "MergeOnly")
        self.analysis_enabled.setEnabled(self.project.workflow != "MergeOnly")
        for widget in (self.system_corrected, self.relative_detrended):
            widget.setEnabled(self.project.workflow != "MergeOnly")
        with QSignalBlocker(self.file_list):
            self.file_list.clear()
            for index, value in enumerate(self.project.files, 1):
                path = Path(value)
                item = QListWidgetItem(f"{index:02d}   {path.name}")
                item.setToolTip(str(path))
                self.file_list.addItem(item)
        self.input_info.setText(f"{len(self.project.files)} 个文件 · 拖动图像或文件夹到窗口也可导入")
        self.project_name.setText(self.project.name)
        self.run_button.setEnabled(not self.runner.running)
        self._update_title()

    def new_project(self) -> None:
        if not self._confirm_discard():
            return
        name, ok = QInputDialog.getText(self, "新建项目", "项目名称（用于后端输出目录）：")
        if not ok:
            return
        name = name.strip()
        if not name or Path(name).name != name or name in {".", ".."}:
            QMessageBox.warning(self, "项目名称无效", "请输入单个文件夹名。")
            return
        self.project = Project(name=name)
        self.project_path = None
        self._shown_stage_files.clear()
        self.results_view.close_hdf5()
        self._dirty = True
        self._sync_to_ui(reload_form=True)
        self.preview_workspace.clear_views()
        self.preview_info.setText("选择图像进行预览；滚轮缩放，拖动平移。")

    def open_project(self) -> None:
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(self, "打开项目", "", "GPATool 项目 (*.gpa.json *.json)")
        if not path:
            return
        self._load_project(path)

    def _load_project(self, path: str) -> None:
        try:
            project = Project.load(path)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "无法打开项目", str(exc))
            return
        self.results_view.close_hdf5()
        self.project = project
        self.project_path = Path(path)
        self._shown_stage_files.clear()
        self._dirty = False
        self._sync_to_ui(reload_form=True)
        self.preview_workspace.clear_views()
        if project.result_hdf5:
            self._show_hdf5(project.result_hdf5, remember=False)
        if project.result_image:
            self._show_result_image(project.result_image, remember=False)
        self.statusBar().showMessage(f"已打开项目：{path}", 5000)

    def save_project(self) -> bool:
        try:
            self._sync_from_ui()
        except ValueError as exc:
            QMessageBox.warning(self, "参数格式错误", str(exc))
            return False
        target = self.project_path
        if target is None:
            path, _ = QFileDialog.getSaveFileName(self, "保存项目", f"{self.project.name}.gpa.json", "GPATool 项目 (*.gpa.json)")
            if not path:
                return False
            target = Path(path)
        try:
            self.project.save(target)
        except OSError as exc:
            QMessageBox.critical(self, "保存失败", str(exc))
            return False
        self.project_path = target
        self._dirty = False
        self._update_title()
        self.statusBar().showMessage(f"项目已保存：{target}", 5000)
        return True

    def _confirm_discard(self) -> bool:
        if not self._dirty:
            return True
        answer = QMessageBox.question(
            self, "未保存的项目", "当前项目有未保存的更改。要先保存吗？",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if answer == QMessageBox.Cancel:
            return False
        if answer == QMessageBox.Save:
            return self.save_project()
        return True

    def import_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "导入图像", "", IMAGE_FILTER)
        self._add_files(paths)

    def import_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "批量导入文件夹")
        if folder:
            self._add_folder(Path(folder))

    def _add_folder(self, folder: Path) -> None:
        paths = [str(p) for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in SUPPORTED]
        if paths:
            self._add_files(paths)
        else:
            QMessageBox.information(self, "没有可导入的图像", "所选文件夹第一层没有支持的图像文件。")

    def _add_files(self, paths: list[str]) -> None:
        if not paths:
            return
        self._sync_from_ui()
        try:
            added = self.project.add_files(paths)
        except ValueError as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        if added:
            self._mark_dirty()
        self._sync_to_ui()
        if self.project.files and self.file_list.currentRow() < 0:
            self.file_list.setCurrentRow(0)
        self.statusBar().showMessage(f"已导入 {added} 个图像；项目共有 {len(self.project.files)} 个", 5000)

    def move_selected(self, direction: int) -> None:
        self._sync_from_ui()
        row = self.file_list.currentRow()
        target = row + direction
        if row < 0 or not 0 <= target < len(self.project.files):
            return
        self.project.files[row], self.project.files[target] = self.project.files[target], self.project.files[row]
        self._mark_dirty()
        self._sync_to_ui()
        self.file_list.setCurrentRow(target)

    def remove_selected(self) -> None:
        self._sync_from_ui()
        row = self.file_list.currentRow()
        if row >= 0:
            removed = Path(self.project.files.pop(row))
            self._mark_dirty()
            self._sync_to_ui()
            self.preview_workspace.close_file(removed)
            if self.project.files:
                self.file_list.setCurrentRow(min(row, len(self.project.files) - 1))
            else:
                self.preview_info.setText("选择图像进行预览；滚轮缩放，拖动平移。")

    def preview_selected(self, row: int) -> None:
        if row < 0 or row >= len(self.project.files):
            return
        path = self.project.files[row]
        try:
            view = self.preview_workspace.show_file(path, title=f"原子像 · {Path(path).name}")
        except (OSError, ValueError, RuntimeError) as exc:
            self.preview_info.setText(f"预览失败：{exc}")
            self.statusBar().showMessage("图像预览失败", 5000)
            return
        self.tabs.setCurrentIndex(0)
        size = view.scene().sceneRect().size().toSize()
        self.preview_info.setText(f"{Path(path).name}  ·  {size.width()} × {size.height()} 预览像素（大图会抽样）")
        folder = self._stage_folder()
        if folder is not None:
            self._shown_stage_files = {item for item in self._shown_stage_files if not item.is_relative_to(folder)}
        self._poll_stage_outputs()

    def _input_context_menu(self, point) -> None:
        row = self.file_list.indexAt(point).row()
        if row < 0:
            return
        from PySide6.QtWidgets import QMenu
        menu = QMenu(self)
        calculator = menu.addAction("标尺计算器")
        remove = menu.addAction("从项目移除")
        chosen = menu.exec(self.file_list.mapToGlobal(point))
        self.file_list.setCurrentRow(row)
        if chosen == calculator:
            self._calculate_scale(row)
        elif chosen == remove:
            self.remove_selected()

    def _calculate_scale(self, row: int) -> None:
        path = Path(self.project.files[row])
        if path.suffix.lower() == ".dm3":
            QMessageBox.information(self, "DM3 标尺", "DM3 优先由文件内标尺读取；主界面允许显式覆盖。")
            return
        dialog = ScaleCalculator(path, self)
        if dialog.exec() != QDialog.Accepted:
            return
        dx, dy = dialog.scales()
        self.dx.setValue(dx)
        self.dy.setValue(dy)
        self.project.dx_nm, self.project.dy_nm = dx, dy
        self._mark_dirty()
        self.statusBar().showMessage(f"已应用标尺：dx={dx:.12g}、dy={dy:.12g} nm/px", 8000)

    def _stage_folder(self) -> Path | None:
        if self.file_list.currentRow() < 0 or not self.project.files:
            return None
        root = Path(__file__).resolve().parents[2] / "Results" / self.project.name
        if self.project.workflow in {"GPAOnly", "MergeOnly"}:
            root /= self.project.workflow
        if self.project.workflow in {"GPA1st", "GPAOnly"}:
            return root / "Individual" / Path(self.project.files[self.file_list.currentRow()]).stem
        return root / "TEM_merge" / "merged_tem"

    def _poll_stage_outputs(self) -> None:
        folder = self._stage_folder()
        if folder is None:
            return
        candidates = [folder / "input_fft" / "fft_log_power.png"]
        candidates += sorted((folder / "raw").glob("raw_g*_unwrapped.png"))
        for category in ("raw", "system_corrected", "self_corrected", "relative_detrended"):
            candidates += sorted((folder / category).glob("strain_*.png"))
        if self.project.workflow in {"Merge1st", "MergeOnly"}:
            candidates.insert(0, folder.parent / "merged_tem.png")
        shown_this_tick = 0
        for path in candidates:
            if path in self._shown_stage_files or not path.is_file():
                continue
            if self._run_active and path.stat().st_mtime < self._run_started_at:
                continue
            try:
                if path.stat().st_size == 0:
                    continue
                status = "本次阶段结果" if self._run_active else "已有阶段结果"
                self.preview_workspace.show_file(path, title=f"{status} · {path.stem}")
            except (OSError, ValueError, RuntimeError):
                continue  # Export may still be writing this PNG; retry at next poll.
            self._shown_stage_files.add(path)
            shown_this_tick += 1
            if shown_this_tick >= 3 and self._run_active:
                break
        if self._run_active and self.project.workflow != "MergeOnly":
            root = Path(__file__).resolve().parents[2] / "Results" / "HDF5" / "_working"
            base = root / self.project.workflow / self.project.name
            for h5 in base.glob(f"*/{folder.name}/input_fft/data.h5"):
                if h5 in self._shown_stage_files or h5 in self._fft_loaders:
                    continue
                worker = FFTPreviewLoader(h5, self)
                worker.loaded.connect(self._fft_loaded)
                worker.finished.connect(lambda path=h5: self._fft_loaders.pop(path, None))
                self._fft_loaders[h5] = worker
                worker.start()

    def _fft_loaded(self, path: Path, image) -> None:
        self.preview_workspace.show_image(image, path, "FFT · g1 红 / g2 青 · 半高光圈",
                                          key=f"fft-mask:{path}")
        self._shown_stage_files.add(path)

    def open_result(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "预览结果", "",
                                               "结果 (*.png *.jpg *.jpeg *.tif *.tiff *.h5 *.hdf5)")
        if not path:
            return
        if Path(path).suffix.lower() in {".h5", ".hdf5"}:
            self._show_hdf5(path)
        else:
            self._show_result_image(path)

    def _show_result_image(self, path: str, *, remember: bool = True) -> None:
        try:
            self.preview_workspace.show_file(path, title=f"阶段结果 · {Path(path).name}")
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.critical(self, "结果图片读取失败", str(exc))
            return
        self.tabs.setCurrentIndex(0)
        self.preview_info.setText(f"结果图片：{path}（仅供查看，数值分析应读取 HDF5）")
        if remember and self.project.result_image != str(Path(path).resolve()):
            self.project.result_image = str(Path(path).resolve())
            self._mark_dirty()

    def open_hdf5(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "打开 HDF5 数值结果", "", "HDF5 结果 (*.h5 *.hdf5)")
        if path:
            self._show_hdf5(path)

    def _show_hdf5(self, path: str, *, remember: bool = True) -> None:
        try:
            self.results_view.open_hdf5(path)
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.critical(self, "HDF5 读取失败", str(exc))
            return
        self.tabs.setCurrentIndex(1)
        self.preview_info.setText(f"HDF5 数值结果：{path}")
        if remember:
            selected = str(Path(path).resolve())
            if self.project.result_hdf5 != selected:
                self.project.result_hdf5 = selected
                self._mark_dirty()

    def close_hdf5(self) -> None:
        self.results_view.close_hdf5()

    def _on_hdf5_closed(self) -> None:
        if self.project.result_hdf5 is not None:
            self.project.result_hdf5 = None
            self._mark_dirty()
        self.tabs.setCurrentIndex(0)
        self.preview_info.setText("HDF5 结果已关闭；原始数值文件未修改。")

    def fit_current_view(self) -> None:
        if self.tabs.currentIndex() == 0:
            self.preview_workspace.fit_active()
        elif self.tabs.currentIndex() == 1:
            self.results_view.view.fit_image()

    def check_project(self) -> None:
        try:
            self._sync_from_ui()
            if not self.project.files:
                raise ValueError("请先导入至少一张图像。")
            self.project.validate()
        except ValueError as exc:
            QMessageBox.warning(self, "输入检查未通过", str(exc))
            return
        QMessageBox.information(self, "输入检查通过", "文件、工作流和像素标尺的基本检查已通过。运行前仍需完整科学参数。")

    def run_analysis(self) -> None:
        if self.runner.running:
            return
        try:
            self._sync_from_ui()
        except ValueError as exc:
            QMessageBox.warning(self, "参数格式错误", str(exc))
            return
        app_root = Path(__file__).resolve().parents[2]
        backend_root = app_root
        backend_python = Path(sys.executable)
        if backend_python.name.lower() == "pythonw.exe":
            backend_python = backend_python.with_name("python.exe")
        backend_entry = app_root / "Scripts" / "Workflow" / "RunGPA.py"
        if not backend_python.is_file() or not backend_entry.is_file():
            QMessageBox.critical(self, "后端不可用", f"请检查计算入口和当前 Python 环境：{backend_entry}，{backend_python}")
            return
        output_root = app_root / "Results"
        try:
            config = prepare_run_config(self.project, output_root)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "运行前检查未通过", str(exc))
            return
        final_result = (output_root / self.project.name / "MergeOnly" / "TEM_merge" / "merged_tem.tif"
                        if self.project.workflow == "MergeOnly" else
                        output_root / "HDF5" / self.project.workflow / f"{self.project.name}.h5")
        if final_result.exists():
            if not self.project.overwrite_hdf5:
                QMessageBox.warning(self, "结果已存在", f"同名结果已存在：{final_result}\n如需替换，请显式勾选允许覆盖。")
                return
            answer = QMessageBox.question(self, "确认覆盖结果", f"分析将覆盖已有结果：\n{final_result}\n确认继续？",
                                          QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                return
        vectors = config.get("gpa", {}).get("g_vectors", {})
        scale_text = (f"dx={self.project.dx_nm}、dy={self.project.dy_nm} nm/px" if self.project.dx_nm and self.project.dy_nm
                      else "DM3 文件内标尺")
        summary = (f"项目：{self.project.name}\n工作流：{self.project.workflow}\n"
                   f"输入：{len(self.project.files)} 张\n"
                   f"标尺：{scale_text}\n"
                   + (f"倒易矢量模长：a={vectors.get('a_inv_nm')}、b={vectors.get('b_inv_nm')} 1/nm\n"
                      f"光圈 FWHM：{config['gpa']['mask'].get('spatial_resolution_fwhm_nm')} nm\n"
                      f"材料界面检测：{'开启' if config['gpa']['interface'].get('enabled') else '关闭'}\n"
                      if vectors else "")
                   + f"输出：{final_result}\n\n确认已核对晶格与科学参数并继续运行？")
        if QMessageBox.question(self, "运行前核对", summary, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            self._run_temp = tempfile.TemporaryDirectory(prefix="gpatool-run-")
            config_path = Path(self._run_temp.name) / "config.yaml"
            config_path.write_text(dump_run_config(config), encoding="utf-8")
        except OSError as exc:
            if self._run_temp is not None:
                self._run_temp.cleanup()
                self._run_temp = None
            QMessageBox.critical(self, "无法准备运行配置", str(exc))
            return
        self.task_log.clear()
        self._run_log(f"开始：{self.project.name} / {self.project.workflow}")
        self._run_log(f"后端：{backend_root}")
        self._run_log(f"结果目录：{output_root}")
        self.tabs.setCurrentIndex(2)
        self._run_active = True
        self._run_started_at = time.time()
        self._shown_stage_files.clear()
        self.stage_timer.start()
        self.run_button.setEnabled(False)
        self.run_progress.setVisible(True)
        self.runner.start(backend_python, backend_root, config_path)

    def _run_log(self, message: str) -> None:
        self.task_log.appendPlainText(message)

    def _finish_run(self) -> bool:
        if not self._run_active:
            return False
        self._run_active = False
        self.stage_timer.stop()
        self._poll_stage_outputs()
        self.run_progress.setVisible(False)
        self.run_button.setEnabled(True)
        if self._run_temp is not None:
            self._run_temp.cleanup()
            self._run_temp = None
        return True

    def _run_completed(self, path: str) -> None:
        if not self._finish_run():
            return
        self._run_log(f"完成：{path}")
        self.statusBar().showMessage("任务完成", 10000)
        self.results_view.shutdown()
        if Path(path).suffix.lower() in {".h5", ".hdf5"}:
            self.project.result_image = None
            self._show_hdf5(path)
        else:
            self.project.result_hdf5 = None
            self._show_result_image(path)

    def _run_failed(self, message: str) -> None:
        if not self._finish_run():
            return
        self._run_log(f"失败：{message}")
        self.statusBar().showMessage("GPA 分析失败", 10000)
        QMessageBox.critical(self, "分析失败", f"{message}\n详见任务日志。")

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls() and any(url.isLocalFile() for url in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        images: list[str] = []
        for path in paths:
            if path.is_dir():
                images.extend(str(p) for p in sorted(path.iterdir()) if p.is_file() and p.suffix.lower() in SUPPORTED)
            elif path.suffix.lower() in SUPPORTED:
                images.append(str(path))
            elif path.name.endswith(".gpa.json"):
                if self._confirm_discard():
                    self._load_project(str(path))
            elif path.suffix.lower() in {".h5", ".hdf5"}:
                self._show_hdf5(str(path))
        if images:
            self._add_files(images)
        event.acceptProposedAction()

    def closeEvent(self, event) -> None:
        if self.runner.running:
            QMessageBox.information(self, "分析仍在运行", "请等待当前 GPA 分析结束后再关闭窗口。")
            event.ignore()
            return
        if not self._confirm_discard():
            event.ignore()
            return
        self.results_view.shutdown()
        for worker in self._fft_loaders.values():
            worker.wait()
        super().closeEvent(event)
