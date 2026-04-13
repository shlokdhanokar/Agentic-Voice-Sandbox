"""
Voice AI Agent — Tool Dispatcher
==================================
Routes classified intents to the appropriate tool function.
Handles compound commands by iterating sub-intents.
"""

from utils.logger import get_logger
from tools.file_ops import ToolResult, create_file, create_folder
from tools.code_gen import generate_code
from tools.summarizer import summarize_text
from tools.chat import chat_response

logger = get_logger("tools.dispatcher")


def dispatch(
    intent_result,
    config: dict,
    llm_engine,
    original_text: str,
    history: list = None,
) -> ToolResult:
    """
    Route an IntentResult to the correct tool.

    Args:
        intent_result: Classified IntentResult from LLM
        config: App configuration
        llm_engine: LLM engine instance
        original_text: Original transcribed text
        history: Conversation history

    Returns:
        ToolResult from the executed tool
    """
    intent = intent_result.intent
    params = intent_result.parameters or {}
    action = intent_result.action

    logger.info(
        "Dispatching intent=%s action='%s' params=%s",
        intent, action, params,
    )

    try:
        if intent == "compound":
            return _handle_compound(intent_result, config, llm_engine, original_text, history)

        elif intent == "create_file":
            return _handle_create_file(params, config)

        elif intent == "write_code":
            return _handle_write_code(params, original_text, config, llm_engine)

        elif intent == "summarize":
            return _handle_summarize(params, original_text, config, llm_engine)

        elif intent == "general_chat":
            return _handle_chat(params, original_text, config, llm_engine, history)

        else:
            logger.warning("Unknown intent: %s", intent)
            return ToolResult(
                success=False,
                message=f"⚠️ Unknown intent: {intent}",
                error=f"The intent '{intent}' is not recognized.",
            )

    except Exception as e:
        logger.error("Dispatch error for intent '%s': %s", intent, e)
        return ToolResult(
            success=False,
            message=f"❌ Execution error: {e}",
            error=str(e),
        )


def _handle_create_file(params: dict, config: dict) -> ToolResult:
    """Handle file/folder creation."""
    file_type = params.get("type", "file")

    if file_type == "folder":
        foldername = params.get("foldername") or params.get("filename", "new_folder")
        return create_folder(foldername, config)
    else:
        filename = params.get("filename", "untitled.txt")
        content = params.get("content", "")
        return create_file(filename, content, config)


def _handle_write_code(params: dict, original_text: str, config: dict, llm_engine) -> ToolResult:
    """Handle code generation."""
    description = params.get("description") or original_text
    filename = params.get("filename", "generated_code.py")
    language = params.get("language", "python")
    return generate_code(description, filename, language, config, llm_engine)


def _handle_summarize(params: dict, original_text: str, config: dict, llm_engine) -> ToolResult:
    """Handle text summarization."""
    text = params.get("text") or original_text
    return summarize_text(text, config, llm_engine)


def _handle_chat(params: dict, original_text: str, config: dict, llm_engine, history) -> ToolResult:
    """Handle general chat."""
    query = params.get("query") or original_text
    return chat_response(query, config, llm_engine, history)


def _handle_compound(intent_result, config, llm_engine, original_text, history) -> ToolResult:
    """
    Handle compound commands by executing sub-intents sequentially.
    Combines all results into a single ToolResult.
    """
    sub_intents = intent_result.sub_intents or []

    if not sub_intents:
        logger.warning("Compound intent has no sub_intents, falling back to chat.")
        return chat_response(original_text, config, llm_engine, history)

    logger.info("Executing compound command with %d sub-intents", len(sub_intents))

    results = []
    all_files = []
    all_outputs = []
    all_success = True

    for i, sub in enumerate(sub_intents):
        logger.info("  Sub-intent %d/%d: %s", i + 1, len(sub_intents), sub.intent)

        # Create a mock IntentResult for the sub-intent
        from llm.engine import IntentResult as IR
        sub_result = IR(
            intent=sub.intent,
            action=sub.action,
            parameters=sub.parameters,
        )

        result = dispatch(sub_result, config, llm_engine, original_text, history)
        results.append(result)
        all_files.extend(result.files_created)
        all_outputs.append(f"**Step {i+1} ({sub.intent}):** {result.message}\n{result.output}")
        if not result.success:
            all_success = False

    combined_output = "\n\n---\n\n".join(all_outputs)

    return ToolResult(
        success=all_success,
        message=f"🔗 Compound command: {len(results)} actions executed.",
        output=combined_output,
        files_created=all_files,
    )
