"""
Voice AI Agent — Path Sandbox
=============================
Ensures ALL file system operations are strictly confined
to the /output/ directory. Prevents path traversal attacks,
symlink escapes, and writes outside the sandbox.
"""

import os
from pathlib import Path
from utils.logger import get_logger

logger = get_logger("sandbox")


class SandboxError(Exception):
    """Raised when a path operation violates sandbox constraints."""
    pass


def _get_output_dir(config: dict = None) -> Path:
    """Get the resolved output directory path."""
    if config and "paths" in config:
        output_dir = Path(config["paths"]["output_dir"])
    else:
        output_dir = Path(__file__).parent.parent / "output"

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def safe_path(filename: str, config: dict = None) -> Path:
    """
    Resolve a filename into a safe, sandboxed absolute path.

    Security checks:
    1. Reject absolute paths in input
    2. Normalize and resolve against output directory
    3. Verify resolved path is within output directory
    4. Block path traversal (../)

    Args:
        filename: The requested filename/path (relative)
        config: Application config dict

    Returns:
        Resolved Path object within the output directory

    Raises:
        SandboxError: If the path violates sandbox constraints
    """
    output_dir = _get_output_dir(config)

    # ── Block obvious attacks ──
    if not filename or not filename.strip():
        raise SandboxError("Filename cannot be empty.")

    cleaned = filename.strip().replace("\\", "/")

    # Block absolute paths
    if os.path.isabs(cleaned) or cleaned.startswith("/"):
        raise SandboxError(
            f"Absolute paths are not allowed: '{filename}'. "
            f"All files must be created inside the output directory."
        )

    # Block path traversal
    if ".." in cleaned.split("/"):
        raise SandboxError(
            f"Path traversal detected: '{filename}'. "
            f"The '..' sequence is not allowed."
        )

    # ── Resolve and verify containment ──
    requested = (output_dir / cleaned).resolve()

    if not str(requested).startswith(str(output_dir)):
        raise SandboxError(
            f"Path escape detected: '{filename}' resolves to '{requested}' "
            f"which is outside the sandbox '{output_dir}'."
        )

    logger.debug("Sandbox OK: '%s' → '%s'", filename, requested)
    return requested


def safe_mkdir(dirname: str, config: dict = None) -> Path:
    """Create a directory safely within the sandbox."""
    path = safe_path(dirname, config)
    path.mkdir(parents=True, exist_ok=True)
    logger.info("Created directory: %s", path)
    return path
