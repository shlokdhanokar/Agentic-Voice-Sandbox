"""
Voice AI Agent — Configuration Loader
======================================
Loads config.yaml with sensible defaults.
Supports environment variable overrides via .env file.
"""

import os
from pathlib import Path
import yaml
from dotenv import load_dotenv


# Load .env from project root
_project_root = Path(__file__).parent.parent
load_dotenv(_project_root / ".env")


# ── Default Configuration ──
DEFAULTS = {
    "stt": {
        "provider": "groq",
        "local_model": "base",
        "groq_model": "whisper-large-v3-turbo",
    },
    "llm": {
        "provider": "groq",
        "ollama_model": "llama3.2",
        "groq_model": "llama-3.3-70b-versatile",
        "temperature": 0.0,
    },
    "paths": {
        "output_dir": "./output",
    },
    "features": {
        "human_in_the_loop": True,
        "session_memory": True,
        "compound_commands": True,
        "latency_tracking": True,
    },
    "logging": {
        "level": "INFO",
        "log_file": "voice_agent.log",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str = None) -> dict:
    """
    Load configuration from YAML file with defaults.

    Priority: config.yaml values > defaults
    Environment variable GROQ_API_KEY is loaded via .env automatically.
    """
    if config_path is None:
        config_path = _project_root / "config.yaml"

    config = DEFAULTS.copy()

    path = Path(config_path)
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            file_config = yaml.safe_load(f) or {}
        config = _deep_merge(DEFAULTS, file_config)

    # Resolve output directory relative to project root
    output_dir = Path(config["paths"]["output_dir"])
    if not output_dir.is_absolute():
        config["paths"]["output_dir"] = str((_project_root / output_dir).resolve())

    return config
