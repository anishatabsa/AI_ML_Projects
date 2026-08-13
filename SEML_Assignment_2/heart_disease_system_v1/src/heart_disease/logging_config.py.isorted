"""Application-wide logging configuration.

The Assignment I notebook communicates status purely via ``print()``
statements, which is fine for an interactive research prototype but
unusable in production (no levels, no timestamps, no routing to files/
monitoring systems). This module centralizes structured logging setup.
"""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging once for the whole application.

    Safe to call multiple times; only configures handlers on first call.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.addHandler(stream_handler)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger, ensuring logging is configured."""
    setup_logging()
    return logging.getLogger(name)
