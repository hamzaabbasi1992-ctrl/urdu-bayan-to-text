"""Application entry point."""

from __future__ import annotations

import sys

from app.bootstrap import ensure_bundled_ffmpeg_on_path, ensure_cuda_dll_directories

ensure_bundled_ffmpeg_on_path()
ensure_cuda_dll_directories()

from PySide6.QtWidgets import QApplication  # noqa: E402

from app.core.logging_setup import setup_app_logging  # noqa: E402
from app.gui.main_window import MainWindow  # noqa: E402
from app.gui.theme import DARK_STYLESHEET  # noqa: E402


def main() -> int:
    setup_app_logging()
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_STYLESHEET)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
