"""
Voice AI Agent — LLM Engine
============================
Dual-provider LLM with automatic fallback:
  PRIMARY:  Ollama (local, e.g. llama3.2)
  FALLBACK: Groq API (llama-3.3-70b-versatile)

Provides:
  - Intent classification with structured JSON output (Pydantic)
  - General text generation (code, summaries, chat)
"""

import os
import json
from typing import Optional
from pydantic import BaseModel, Field
from typing import Literal

from utils.logger import get_logger

logger = get_logger("llm")


# ═══════════════════════════════════════════════════════════
# Pydantic Models for Structured Output
# ═══════════════════════════════════════════════════════════

class SubIntent(BaseModel):
    """A single sub-intent within a compound command."""
    intent: str
    action: str
    parameters: dict = Field(default_factory=dict)


class IntentResult(BaseModel):
    """Structured output from intent classification."""
    intent: Literal["create_file", "write_code", "summarize", "general_chat", "compound"]
    action: str
    parameters: dict = Field(default_factory=dict)
    sub_intents: Optional[list[SubIntent]] = None


# ═══════════════════════════════════════════════════════════
# LLM Engine
# ═══════════════════════════════════════════════════════════

class LLMEngine:
    """
    LLM engine with Ollama + Groq fallback for intent classification
    and general text generation.

    Usage:
        engine = LLMEngine(config)
        intent = engine.classify_intent("Create a file called todo.txt")
        code = engine.generate_response("Write a Python sort function", system_prompt)
    """

    def __init__(self, config: dict):
        self.config = config
        self.llm_config = config.get("llm", {})
        self.provider = self.llm_config.get("provider", "groq")
        logger.info("LLM Engine initialized (provider=%s)", self.provider)

    # ─── Intent Classification ────────────────────────────

    def classify_intent(self, text: str, history: list = None) -> IntentResult:
        """
        Classify user intent from transcribed text.

        Args:
            text: Transcribed speech text
            history: Conversation history for context

        Returns:
            IntentResult with structured intent data
        """
        from .prompts import INTENT_SYSTEM_PROMPT

        messages = [{"role": "system", "content": INTENT_SYSTEM_PROMPT}]

        # Add conversation history for context (last 6 messages max)
        if history:
            messages.extend(history[-6:])

        messages.append({"role": "user", "content": text})

        logger.info("Classifying intent for: '%s'", text[:100])

        if self.provider == "ollama":
            return self._classify_with_fallback(
                primary=lambda: self._classify_ollama(messages),
                fallback=lambda: self._classify_groq(messages),
                primary_name="Ollama",
                fallback_name="Groq",
            )
        else:
            return self._classify_with_fallback(
                primary=lambda: self._classify_groq(messages),
                fallback=lambda: self._classify_ollama(messages),
                primary_name="Groq",
                fallback_name="Ollama",
            )

    def _classify_with_fallback(self, primary, fallback, primary_name, fallback_name) -> IntentResult:
        """Try primary classification, fall back on failure."""
        try:
            return primary()
        except Exception as e:
            logger.warning("%s intent classification failed: %s. Trying %s...", primary_name, e, fallback_name)
            try:
                return fallback()
            except Exception as e2:
                logger.error("All LLM providers failed for intent classification.")
                # Return a safe default
                return IntentResult(
                    intent="general_chat",
                    action="Respond to user query (classification failed)",
                    parameters={"query": "I couldn't understand the request clearly. Could you rephrase?"},
                )

    def _classify_ollama(self, messages: list) -> IntentResult:
        """Classify intent using local Ollama."""
        import ollama

        model = self.llm_config.get("ollama_model", "llama3.2")
        logger.info("Classifying with Ollama model: %s", model)

        response = ollama.chat(
            model=model,
            messages=messages,
            format=IntentResult.model_json_schema(),
            options={"temperature": 0},
        )

        result = IntentResult.model_validate_json(response.message.content)
        logger.info("Ollama classified intent: %s (action: %s)", result.intent, result.action)
        return result

    def _classify_groq(self, messages: list) -> IntentResult:
        """Classify intent using Groq API with JSON mode."""
        from groq import Groq

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set.")

        client = Groq(api_key=api_key)
        model = self.llm_config.get("groq_model", "llama-3.3-70b-versatile")

        # Enhance system prompt with schema for Groq
        enhanced_messages = messages.copy()
        schema_hint = (
            "\n\nYou MUST respond with a JSON object matching this exact schema:\n"
            + json.dumps(IntentResult.model_json_schema(), indent=2)
        )
        enhanced_messages[0] = {
            "role": "system",
            "content": enhanced_messages[0]["content"] + schema_hint,
        }

        logger.info("Classifying with Groq model: %s", model)

        response = client.chat.completions.create(
            model=model,
            messages=enhanced_messages,
            temperature=0,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content
        result = IntentResult.model_validate_json(raw)
        logger.info("Groq classified intent: %s (action: %s)", result.intent, result.action)
        return result

    # ─── General Text Generation ──────────────────────────

    def generate_response(self, prompt: str, system_prompt: str = None) -> str:
        """
        Generate a text response (for code, summaries, chat).

        Args:
            prompt: User prompt
            system_prompt: Optional system instruction

        Returns:
            Generated text string
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if self.provider == "ollama":
            return self._generate_with_fallback(
                primary=lambda: self._generate_ollama(messages),
                fallback=lambda: self._generate_groq(messages),
                primary_name="Ollama",
                fallback_name="Groq",
            )
        else:
            return self._generate_with_fallback(
                primary=lambda: self._generate_groq(messages),
                fallback=lambda: self._generate_ollama(messages),
                primary_name="Groq",
                fallback_name="Ollama",
            )

    def _generate_with_fallback(self, primary, fallback, primary_name, fallback_name) -> str:
        """Try primary generation, fall back on failure."""
        try:
            return primary()
        except Exception as e:
            logger.warning("%s generation failed: %s. Trying %s...", primary_name, e, fallback_name)
            try:
                return fallback()
            except Exception as e2:
                logger.error("All LLM providers failed for generation.")
                return f"⚠️ I encountered an error generating a response. Please try again.\nError: {e2}"

    def _generate_ollama(self, messages: list) -> str:
        """Generate text using local Ollama."""
        import ollama

        model = self.llm_config.get("ollama_model", "llama3.2")
        response = ollama.chat(model=model, messages=messages)
        return response.message.content

    def _generate_groq(self, messages: list) -> str:
        """Generate text using Groq API."""
        from groq import Groq

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set.")

        client = Groq(api_key=api_key)
        model = self.llm_config.get("groq_model", "llama-3.3-70b-versatile")

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.7,
        )
        return response.choices[0].message.content
