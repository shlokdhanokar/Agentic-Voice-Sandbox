"""
Voice AI Agent — Speech-to-Text Engine
=======================================
Dual-provider STT with automatic fallback:
  PRIMARY:  Local OpenAI Whisper (base model)
  FALLBACK: Groq API (whisper-large-v3-turbo)

Provider selection is driven by config.yaml.
If the primary provider fails, the engine automatically
falls back to the secondary with full logging.
"""

import os
import tempfile
from pathlib import Path
from utils.logger import get_logger

logger = get_logger("stt")


class STTError(Exception):
    """Raised when speech-to-text transcription fails."""
    pass


class STTEngine:
    """
    Speech-to-Text engine with local Whisper + Groq API fallback.

    Usage:
        engine = STTEngine(config)
        text = engine.transcribe(audio_bytes, "recording.wav")
    """

    def __init__(self, config: dict):
        self.config = config
        self.stt_config = config.get("stt", {})
        self.provider = self.stt_config.get("provider", "groq")
        self._whisper_model = None
        logger.info("STT Engine initialized (provider=%s)", self.provider)

    def _load_whisper_model(self):
        """Lazy-load the Whisper model (cached after first load)."""
        if self._whisper_model is None:
            import whisper

            model_size = self.stt_config.get("local_model", "base")
            logger.info("Loading Whisper model: %s (this may take a moment)...", model_size)
            self._whisper_model = whisper.load_model(model_size)
            logger.info("Whisper model '%s' loaded successfully.", model_size)
        return self._whisper_model

    def transcribe(self, audio_bytes: bytes, filename: str = "recording.wav") -> str:
        """
        Transcribe audio bytes to text.

        Args:
            audio_bytes: Raw audio file bytes
            filename: Original filename (for format detection)

        Returns:
            Transcribed text string

        Raises:
            STTError: If all transcription attempts fail
        """
        if self.provider == "local":
            return self._try_with_fallback(
                primary=lambda: self._transcribe_local(audio_bytes, filename),
                fallback=lambda: self._transcribe_groq(audio_bytes, filename),
                primary_name="Local Whisper",
                fallback_name="Groq API",
            )
        elif self.provider == "groq":
            return self._try_with_fallback(
                primary=lambda: self._transcribe_groq(audio_bytes, filename),
                fallback=lambda: self._transcribe_local(audio_bytes, filename),
                primary_name="Groq API",
                fallback_name="Local Whisper",
            )
        else:
            raise STTError(f"Unknown STT provider: {self.provider}")

    def _try_with_fallback(self, primary, fallback, primary_name, fallback_name) -> str:
        """Try primary provider, fall back on failure."""
        try:
            result = primary()
            if result and result.strip():
                return result.strip()
            raise STTError("Transcription returned empty text.")
        except Exception as e:
            logger.warning(
                "%s failed: %s. Falling back to %s.", primary_name, e, fallback_name
            )
            try:
                result = fallback()
                if result and result.strip():
                    logger.info("Fallback %s succeeded.", fallback_name)
                    return result.strip()
                raise STTError("Fallback transcription returned empty text.")
            except Exception as e2:
                raise STTError(
                    f"All STT providers failed.\n"
                    f"  {primary_name}: {e}\n"
                    f"  {fallback_name}: {e2}"
                ) from e2

    def _transcribe_local(self, audio_bytes: bytes, filename: str) -> str:
        """Transcribe using local Whisper model."""
        logger.info("Transcribing with local Whisper...")

        suffix = Path(filename).suffix or ".wav"
        tmp_path = None
        try:
            # Write audio bytes to a temp file (Whisper needs a file path)
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name

            model = self._load_whisper_model()
            result = model.transcribe(tmp_path)
            text = result.get("text", "").strip()

            logger.info("Local Whisper transcribed: '%s'", text[:120])
            return text

        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def _transcribe_groq(self, audio_bytes: bytes, filename: str) -> str:
        """Transcribe using Groq API."""
        logger.info("Transcribing with Groq API...")

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise STTError(
                "GROQ_API_KEY not set. Add it to your .env file or environment variables."
            )

        from groq import Groq

        client = Groq(api_key=api_key)
        model = self.stt_config.get("groq_model", "whisper-large-v3-turbo")

        transcription = client.audio.transcriptions.create(
            file=(filename, audio_bytes),
            model=model,
            response_format="json",
            temperature=0.0,
        )

        text = transcription.text.strip()
        logger.info("Groq API transcribed: '%s'", text[:120])
        return text
