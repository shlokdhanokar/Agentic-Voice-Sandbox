"""
Voice AI Agent — Structured Logging System
==========================================
Provides file + console logging with timestamps, module names,
and structured formatting for pipeline tracing.
Compatible with Windows cp1252 console encoding.
"""

import io
import logging
import sys
from pathlib import Path


_initialized = False


def setup_logging(level: str = "INFO", log_file: str = "voice_agent.log"):
    """Initialize the logging system with file and console handlers."""
    global _initialized
    if _initialized:
        return
    _initialized = True

    root_logger = logging.getLogger("voice_agent")
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # ── Console Handler (UTF-8 safe for Windows) ──
    console_stream = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    console_handler = logging.StreamHandler(console_stream)
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s",
        datefmt="%H:%M:%S",
    )
    console_handler.setFormatter(console_fmt)

    # ── File Handler ──
    log_path = Path(__file__).parent.parent / log_file
    file_handler = logging.FileHandler(str(log_path), encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-25s | %(funcName)-20s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_fmt)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    root_logger.info("Logging system initialized (level=%s, file=%s)", level, log_path)


def get_logger(name: str) -> logging.Logger:
    """Get a child logger under the voice_agent namespace."""
    return logging.getLogger(f"voice_agent.{name}")
