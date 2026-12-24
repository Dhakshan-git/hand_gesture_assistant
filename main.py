"""AETHER — Touchless Computer Control System entry point."""

from __future__ import annotations

import argparse
import signal
import sys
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
    log.info("Starting AETHER v%s", config.get("app", {}).get("version", "1.0.0"))

    from PySide6.QtWidgets import QApplication

    from src.ui.dashboard import AetherDashboard

    app = QApplication(sys.argv)
    app.setApplicationName("AETHER")
    app.setQuitOnLastWindowClosed(False)

    qss = load_stylesheet(str(config.get("app", {}).get("theme", "aether_dark")))
    if qss:
        app.setStyleSheet(qss)

    runtime = AetherRuntime(config=config)
    runtime.start()

    window = AetherDashboard(
        runtime=runtime,
        show_overlay=bool(config.get("app", {}).get("show_overlay", True)),
        minimize_to_tray=bool(config.get("app", {}).get("minimize_to_tray", True)),
    )

    # Ensure Ctrl+C cleanly releases buttons and shuts down
    def _handle_sigint(signum, frame):
        window._quit_app()

    signal.signal(signal.SIGINT, _handle_sigint)

    if args.minimized:
        window.hide()
    else:
        window.show()

    exit_code = app.exec()
    runtime.stop()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
