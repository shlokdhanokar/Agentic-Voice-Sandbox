"""
Voice AI Agent — Audio Validator
================================
Validates audio files by extension and binary header (magic bytes).
Accepts only .wav and .mp3 — rejects everything else with clear error messages.
Does NOT require ffmpeg for validation (uses raw header checks).
"""

from pathlib import Path

ALLOWED_EXTENSIONS = {".wav", ".mp3"}

# WAV: starts with RIFF....WAVE
WAV_RIFF = b"RIFF"
WAV_WAVE = b"WAVE"

# MP3: ID3 tag header or MPEG sync bytes
MP3_HEADERS = [b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2", b"\xff\xe0"]


class AudioValidationError(Exception):
    """Raised when audio validation fails."""
    pass


def validate_audio_bytes(data: bytes, filename: str) -> bool:
    """
    Validate audio data by checking extension and file header.

    Args:
        data: Raw audio bytes
        filename: Original filename (used for extension check)

    Returns:
        True if valid

    Raises:
        AudioValidationError: If validation fails
    """
    if not data or len(data) < 12:
        raise AudioValidationError("Audio data is empty or too small to be a valid file.")

    ext = Path(filename).suffix.lower()

    # ── Extension Check ──
    if ext not in ALLOWED_EXTENSIONS:
        raise AudioValidationError(
            f"Invalid file format: '{ext}'. Only .wav and .mp3 files are accepted."
        )

    # ── Header Check ──
    if ext == ".wav":
        if not (data[:4] == WAV_RIFF and data[8:12] == WAV_WAVE):
            raise AudioValidationError(
                "File has .wav extension but does not contain a valid WAV header (RIFF/WAVE)."
            )
    elif ext == ".mp3":
        if not any(data[:4].startswith(h) for h in MP3_HEADERS):
            raise AudioValidationError(
                "File has .mp3 extension but does not contain a valid MP3 header (ID3/MPEG sync)."
            )

    return True


def validate_uploaded_file(uploaded_file) -> tuple[bytes, str]:
    """
    Validate a Streamlit UploadedFile or audio_input result.

    Returns:
        Tuple of (audio_bytes, filename)
    """
    if uploaded_file is None:
        raise AudioValidationError("No audio file provided.")

    filename = getattr(uploaded_file, "name", "recording.wav")
    data = uploaded_file.getvalue()

    validate_audio_bytes(data, filename)
    return data, filename
