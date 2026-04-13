"""
Voice AI Agent — File Operations Tool
=======================================
Create files and folders within the sandboxed /output/ directory.
All paths are validated through the sandbox module.
"""

from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

from utils.sandbox import safe_path, safe_mkdir, SandboxError
from utils.logger import get_logger

logger = get_logger("tools.file_ops")


@dataclass
class ToolResult:
    """Standard result from any tool execution."""
    success: bool
    message: str
    output: str = ""
    files_created: list = field(default_factory=list)
    error: Optional[str] = None


def create_file(filename: str, content: str = "", config: dict = None) -> ToolResult:
    """
    Create a file in the sandboxed output directory.

    Args:
        filename: Target filename (relative to output/)
        content: File content to write
        config: App configuration

    Returns:
        ToolResult with status and created file path
    """
    try:
        filepath = safe_path(filename, config)

        # Ensure parent directories exist
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Write file
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)

        logger.info("Created file: %s (%d bytes)", filepath, len(content))

        return ToolResult(
            success=True,
            message=f"✅ File created: {filename}",
            output=f"File saved at: {filepath}\nContent length: {len(content)} characters",
            files_created=[str(filepath)],
        )

    except SandboxError as e:
        logger.error("Sandbox violation in create_file: %s", e)
        return ToolResult(
            success=False,
            message=f"🔒 Security Error: {e}",
            error=str(e),
        )
    except Exception as e:
        logger.error("Failed to create file '%s': %s", filename, e)
        return ToolResult(
            success=False,
            message=f"❌ Failed to create file: {e}",
            error=str(e),
        )


def create_folder(foldername: str, config: dict = None) -> ToolResult:
    """
    Create a folder in the sandboxed output directory.

    Args:
        foldername: Target folder name (relative to output/)
        config: App configuration

    Returns:
        ToolResult with status
    """
    try:
        dirpath = safe_mkdir(foldername, config)

        logger.info("Created folder: %s", dirpath)

        return ToolResult(
            success=True,
            message=f"📁 Folder created: {foldername}",
            output=f"Folder created at: {dirpath}",
            files_created=[str(dirpath)],
        )

    except SandboxError as e:
        logger.error("Sandbox violation in create_folder: %s", e)
        return ToolResult(
            success=False,
            message=f"🔒 Security Error: {e}",
            error=str(e),
        )
    except Exception as e:
        logger.error("Failed to create folder '%s': %s", foldername, e)
        return ToolResult(
            success=False,
            message=f"❌ Failed to create folder: {e}",
            error=str(e),
        )
