"""
Voice AI Agent — Code Generation Tool
=======================================
Uses LLM to generate code and saves it to the sandboxed /output/ directory.
"""

from utils.sandbox import safe_path, SandboxError
from utils.logger import get_logger
from tools.file_ops import ToolResult

logger = get_logger("tools.code_gen")


def generate_code(
    description: str,
    filename: str,
    language: str,
    config: dict,
    llm_engine,
) -> ToolResult:
    """
    Generate code using LLM and save to a file in /output/.

    Args:
        description: What the code should do
        filename: Target filename (e.g., "sort.py")
        language: Programming language
        config: App configuration
        llm_engine: LLM engine instance

    Returns:
        ToolResult with generated code and file path
    """
    try:
        from llm.prompts import CODE_GENERATION_PROMPT

        # ── Generate code via LLM ──
        prompt = (
            f"Write {language} code for the following requirement:\n\n"
            f"{description}\n\n"
            f"The filename will be: {filename}\n"
            f"Return ONLY the code, no markdown fences or explanations."
        )

        logger.info("Generating %s code: %s", language, description[:80])
        code = llm_engine.generate_response(prompt, CODE_GENERATION_PROMPT)

        # Clean up code (remove markdown fences if LLM added them)
        code = _clean_code_output(code, language)

        # ── Save to sandboxed file ──
        filepath = safe_path(filename, config)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(code)

        logger.info("Code saved to: %s (%d bytes)", filepath, len(code))

        return ToolResult(
            success=True,
            message=f"💻 Code generated and saved: {filename}",
            output=f"```{language}\n{code}\n```\n\n📁 Saved to: {filepath}",
            files_created=[str(filepath)],
        )

    except SandboxError as e:
        logger.error("Sandbox violation in code_gen: %s", e)
        return ToolResult(
            success=False,
            message=f"🔒 Security Error: {e}",
            error=str(e),
        )
    except Exception as e:
        logger.error("Code generation failed: %s", e)
        return ToolResult(
            success=False,
            message=f"❌ Code generation failed: {e}",
            error=str(e),
        )


def _clean_code_output(code: str, language: str) -> str:
    """Remove markdown fences and extra whitespace from LLM output."""
    lines = code.strip().split("\n")

    # Remove opening fence
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]

    # Remove closing fence
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]

    return "\n".join(lines).strip() + "\n"
