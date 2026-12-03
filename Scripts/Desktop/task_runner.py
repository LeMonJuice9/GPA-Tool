"""Keep backend calculation in a separate process from the Qt interface."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal


class TaskRunner(QObject):
    message = Signal(str)
    completed = Signal(str)
    failed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read_output)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)
        self._buffer = ""
        self._output: str | None = None
        self._error: str | None = None

    @property
    def running(self) -> bool:
        return self.process.state() != QProcess.NotRunning

    def start(self, python: Path, backend_root: Path, config_path: Path) -> None:
        if self.running:
            raise RuntimeError("已有分析任务正在运行。")
        self._buffer = ""
        self._output = None
        self._error = None
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONDONTWRITEBYTECODE", "1")
        env.insert("MPLBACKEND", "Agg")
        self.process.setProcessEnvironment(env)
        self.process.setProgram(str(python))
        self.process.setArguments(["-u", str(Path(__file__).with_name("run_backend.py")),
                                   str(backend_root), str(config_path)])
        self.process.start()

    def _read_output(self) -> None:
        self._buffer += bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            line = line.rstrip("\r")
            if line.startswith("GPATOOL_RESULT:"):
                self._output = line.removeprefix("GPATOOL_RESULT:")
            elif line.startswith("GPATOOL_ERROR:"):
                self._error = line.removeprefix("GPATOOL_ERROR:")
            elif line:
                self.message.emit(line)

    def _finished(self, exit_code: int, _exit_status) -> None:
        self._read_output()
        if exit_code == 0 and self._output:
            self.completed.emit(self._output)
        else:
            self.failed.emit(self._error or f"后端进程结束，退出码 {exit_code}。请查看任务日志。")

    def _process_error(self, error) -> None:
        if error == QProcess.FailedToStart:
            self.failed.emit(f"无法启动后端 Python：{self.process.program()}")
