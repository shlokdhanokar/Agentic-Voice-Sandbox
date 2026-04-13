"""
Voice AI Agent — General Chat Tool
====================================
Handles general conversational responses (no tool execution).
Supports session memory by accepting conversation history.
"""

from utils.logger import get_logger
from tools.file_ops import ToolResult

logger = get_logger("tools.chat")


def chat_response(
    message: str,
    config: dict,
    llm_engine,
    history: list = None,
) -> ToolResult:
    """
    Generate a conversational response.

    Args:
        message: User message
        config: App configuration
        llm_engine: LLM engine instance
        history: Conversation history for context

    Returns:
        ToolResult with the chat response
    """
    try:
        from llm.prompts import CHAT_SYSTEM_PROMPT

        # Build context-aware prompt
        prompt = message
        if history and config.get("features", {}).get("session_memory", True):
            context_lines = []
            for h in history[-4:]:  # Last 4 exchanges
                if isinstance(h, dict):
                    context_lines.append(f"User: {h.get('user', '')}")
                    context_lines.append(f"Assistant: {h.get('agent', '')}")
            if context_lines:
                context = "\n".join(context_lines)
                prompt = (
                    f"Previous conversation:\n{context}\n\n"
                    f"Current message: {message}"
                )

        logger.info("Generating chat response for: '%s'", message[:80])
        response = llm_engine.generate_response(prompt, CHAT_SYSTEM_PROMPT)

        logger.info("Chat response generated (%d chars)", len(response))

        return ToolResult(
            success=True,
            message="💬 Response generated.",
            output=response.strip(),
        )

    except Exception as e:
        logger.error("Chat response failed: %s", e)
        return ToolResult(
            success=False,
            message=f"❌ Chat failed: {e}",
            error=str(e),
        )
