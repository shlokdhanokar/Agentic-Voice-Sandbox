"""
Voice AI Agent — Text Summarization Tool
==========================================
Uses LLM to produce concise summaries of provided text.
"""

from utils.logger import get_logger
from tools.file_ops import ToolResult

logger = get_logger("tools.summarizer")


def summarize_text(text: str, config: dict, llm_engine) -> ToolResult:
    """
    Summarize text using the LLM engine.

    Args:
        text: Text to summarize
        config: App configuration
        llm_engine: LLM engine instance

    Returns:
        ToolResult with the summary
    """
    try:
        if not text or not text.strip():
            return ToolResult(
                success=False,
                message="⚠️ No text provided to summarize.",
                error="Empty text input",
            )

        from llm.prompts import SUMMARIZATION_PROMPT

        prompt = f"Please summarize the following text:\n\n{text}"

        logger.info("Summarizing text (%d characters)...", len(text))
        summary = llm_engine.generate_response(prompt, SUMMARIZATION_PROMPT)

        logger.info("Summary generated (%d chars → %d chars)", len(text), len(summary))

        return ToolResult(
            success=True,
            message="📋 Text summarized successfully.",
            output=summary.strip(),
        )

    except Exception as e:
        logger.error("Summarization failed: %s", e)
        return ToolResult(
            success=False,
            message=f"❌ Summarization failed: {e}",
            error=str(e),
        )
