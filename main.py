"""AETHER — Touchless Computer Control System entry point."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import traceback
from pathlib import Path

from src.config_loader import load_config, resolve_path
from src.diagnostics.logger import setup_logging
from src.engine.runtime import AetherRuntime
from src.mathematics.coordinate_mapping import enable_dpi_awareness


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AETHER — Touchless Computer Control System")
    parser.add_argument("--config", type=Path, default=None, help="Path to custom JSON config file.")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run in simulation mode (log intended OS actions without moving mouse or clicking).",
    )
    parser.add_argument("--no-overlay", action="store_true", help="Disable transparent cursor overlay.")
    parser.add_argument("--minimized", action="store_true", help="Start minimized to the system tray.")
    return parser.parse_args()


def load_stylesheet(theme_name: str = "aether_dark") -> str:
    path = resolve_path(f"assets/themes/{theme_name}.qss")
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


def load_bundled_fonts(log) -> list[str]:
    """Load bundled open-source TTF/OTF fonts (Inter, JetBrains Mono) when present."""
    from PySide6.QtGui import QFontDatabase

    fonts_dir = resolve_path("assets/fonts")
    loaded: list[str] = []
    if not fonts_dir.exists():
        return loaded
    for font_path in sorted(fonts_dir.glob("*.[to]tf")):
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        if font_id >= 0:
            loaded.extend(QFontDatabase.applicationFontFamilies(font_id))
        else:
            log.debug("Failed to load bundled font: %s", font_path)
    if loaded:
        log.info("Loaded bundled UI fonts: %s", ", ".join(dict.fromkeys(loaded)))
    return loaded


def _install_crash_hook(log) -> None:
    def _hook(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        detail = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        log.critical("Unhandled exception:\n%s", detail)
        if getattr(sys, "frozen", False):
            try:
                from PySide6.QtWidgets import QApplication, QMessageBox

                if QApplication.instance() is not None:
                    QMessageBox.critical(None, "AETHER Fatal Error", f"{exc_type.__name__}: {exc_value}")
            except Exception:
                pass

    sys.excepthook = _hook


def main() -> int:
    enable_dpi_awareness()
    args = parse_args()

    overrides: dict = {}
    if args.simulate:
        overrides.setdefault("app", {})["simulation_mode"] = True
    if args.no_overlay:
        overrides.setdefault("app", {})["show_overlay"] = False

    config = load_config(args.config, overrides=overrides)
    log_cfg = config.get("logging", {})
    log = setup_logging(
        level=str(log_cfg.get("level", "INFO")),
        log_file=log_cfg.get("file", "logs/aether.log"),
        max_bytes=int(log_cfg.get("max_bytes", 5_242_880)),
        backup_count=int(log_cfg.get("backup_count", 3)),
    )
    _install_crash_hook(log)
    log.info("Starting AETHER v%s", config.get("app", {}).get("version", "1.0.0"))

    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from src.ui.dashboard import AetherDashboard

    app = QApplication(sys.argv)
    app.setApplicationName("AETHER")
    app.setQuitOnLastWindowClosed(False)

    loaded_families = load_bundled_fonts(log)
    preferred_ui = "Inter" if "Inter" in loaded_families else "Segoe UI Variable Text"
    ui_font = QFont(preferred_ui, 10)
    ui_font.setFamilies([preferred_ui, "Segoe UI Variable Text", "Segoe UI", "sans-serif"])
    app.setFont(ui_font)

    qss = load_stylesheet(str(config.get("app", {}).get("theme", "aether_dark")))
    if qss:
        app.setStyleSheet(qss)

    runtime = AetherRuntime(config=config)
    window = AetherDashboard(
        runtime=runtime,
        show_overlay=bool(config.get("app", {}).get("show_overlay", True)),
        minimize_to_tray=bool(config.get("app", {}).get("minimize_to_tray", True)),
    )

    # Poll a signal flag from a Qt timer so Ctrl+C never invokes GUI calls inside a signal handler.
    sigint_flag = {"requested": False}

    def _handle_sigint(signum, frame):
        sigint_flag["requested"] = True

    signal.signal(signal.SIGINT, _handle_sigint)
    sig_timer = QTimer()
    sig_timer.setInterval(150)

    def _poll_sigint() -> None:
        if sigint_flag["requested"]:
            sigint_flag["requested"] = False
            window._quit_app()

    sig_timer.timeout.connect(_poll_sigint)
    sig_timer.start()

    if args.minimized:
        runtime.set_preview_enabled(False)
        window.hide()
    else:
        window.show()

    # Start camera & MediaPipe off the startup path so the dashboard renders immediately.
    startup_thread = threading.Thread(target=runtime.start, name="AetherStartup", daemon=True)
    startup_thread.start()

    exit_code = app.exec()
    sig_timer.stop()
    startup_thread.join(timeout=3.0)
    window._shutdown_once()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
