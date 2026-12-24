"""Thread-safe rotating logging setup for AETHER."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from ..config_loader import resolve_user_path

_CONFIGURED = False


def setup_logging(
    level: str = "INFO",
    log_file: str | Path | None = "logs/aether.log",
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
) -> logging.Logger:
    """Configure root AETHER logger once with console + rotating file handlers."""
    global _CONFIGURED
    root = logging.getLogger("aether")
    level_name = level.upper() if isinstance(level, str) else "INFO"
    root.setLevel(getattr(logging, level_name, logging.INFO))
    if _CONFIGURED:
        return root

    fmt = logging.Formatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] [%(threadName)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    if log_file:
        try:
            path = resolve_user_path(log_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(
                path,
                maxBytes=int(max_bytes),
                backupCount=int(backup_count),
                encoding="utf-8",
            )
            fh.setFormatter(fmt)
            root.addHandler(fh)
        except OSError:
            root.warning("Could not open log file %s; continuing with console only.", log_file)

    root.propagate = False
    _CONFIGURED = True
    return root


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the ``aether`` namespace."""
    return logging.getLogger(f"aether.{name}")
