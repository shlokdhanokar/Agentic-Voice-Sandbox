"""
Voice AI Agent — Streamlit UI
==============================
Production-grade voice-controlled AI agent interface.
Displays the full pipeline: Audio → STT → Intent → Tool → Result.
Features: mic recording, file upload, human-in-the-loop, session memory, latency metrics.
"""

import sys
import os
from pathlib import Path

# ── Ensure project root is on sys.path ──
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

# ═══════════════════════════════════════════════════════════
# Page Configuration (MUST be first Streamlit call)
# ═══════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Voice AI Agent",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Now import project modules ──
from utils.config import load_config
from utils.logger import setup_logging, get_logger
from utils.audio_validator import validate_audio_bytes, AudioValidationError
from utils.latency import LatencyTracker
from utils.sandbox import SandboxError
from stt.engine import STTEngine
from llm.engine import LLMEngine
from tools.dispatcher import dispatch

# ═══════════════════════════════════════════════════════════
# Initialize
# ═══════════════════════════════════════════════════════════
config = load_config()
setup_logging(
    level=config.get("logging", {}).get("level", "INFO"),
    log_file=config.get("logging", {}).get("log_file", "voice_agent.log"),
)
logger = get_logger("app")


# ── Cache engine initialization ──
@st.cache_resource
def get_stt_engine():
    return STTEngine(load_config())


@st.cache_resource
def get_llm_engine():
    return LLMEngine(load_config())


stt_engine = get_stt_engine()
llm_engine = get_llm_engine()

# ═══════════════════════════════════════════════════════════
# Custom CSS — Premium Dark Theme
# ═══════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Global Overrides ── */
.stApp {
    font-family: 'Inter', sans-serif;
}

/* ── Header ── */
.main-header {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.main-header h1 {
    color: #ffffff;
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.5px;
}
.main-header p {
    color: rgba(255,255,255,0.7);
    font-size: 1rem;
    margin: 0;
    font-weight: 300;
}

/* ── Pipeline Step Cards ── */
.pipeline-card {
    background: linear-gradient(145deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 16px rgba(0,0,0,0.2);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.pipeline-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(0,0,0,0.3);
}
.pipeline-card h3 {
    color: #e0e0ff;
    font-size: 1.1rem;
    font-weight: 600;
    margin: 0 0 0.8rem 0;
}
.pipeline-card .content {
    color: rgba(255,255,255,0.85);
    font-size: 0.95rem;
    line-height: 1.6;
}

/* ── Status Badge ── */
.status-badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.5px;
}
.status-success {
    background: rgba(0, 200, 117, 0.15);
    color: #00c875;
    border: 1px solid rgba(0, 200, 117, 0.3);
}
.status-error {
    background: rgba(255, 68, 68, 0.15);
    color: #ff4444;
    border: 1px solid rgba(255, 68, 68, 0.3);
}
.status-pending {
    background: rgba(255, 187, 51, 0.15);
    color: #ffbb33;
    border: 1px solid rgba(255, 187, 51, 0.3);
}

/* ── Intent Badge ── */
.intent-badge {
    display: inline-block;
    padding: 0.3rem 1rem;
    border-radius: 8px;
    font-size: 0.9rem;
    font-weight: 600;
    margin: 0.3rem 0;
}
.intent-create_file { background: linear-gradient(135deg, #667eea, #764ba2); color: white; }
.intent-write_code  { background: linear-gradient(135deg, #f093fb, #f5576c); color: white; }
.intent-summarize   { background: linear-gradient(135deg, #4facfe, #00f2fe); color: white; }
.intent-general_chat { background: linear-gradient(135deg, #43e97b, #38f9d7); color: #1a1a2e; }
.intent-compound    { background: linear-gradient(135deg, #fa709a, #fee140); color: #1a1a2e; }

/* ── Latency Metrics ── */
.latency-item {
    display: flex;
    justify-content: space-between;
    padding: 0.5rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    font-size: 0.85rem;
}
.latency-label { color: rgba(255,255,255,0.6); }
.latency-value { color: #4facfe; font-weight: 600; font-family: 'JetBrains Mono', monospace; }

/* ── Sidebar Styling ── */
.sidebar-section {
    background: rgba(255,255,255,0.03);
    border-radius: 10px;
    padding: 1rem;
    margin-bottom: 1rem;
    border: 1px solid rgba(255,255,255,0.05);
}

/* ── Audio Input Containers ── */
.audio-container {
    background: linear-gradient(145deg, #1e1e3f 0%, #2d2d5e 100%);
    border-radius: 14px;
    padding: 1.5rem;
    border: 1px solid rgba(255,255,255,0.08);
    text-align: center;
    min-height: 160px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.audio-container h3 {
    color: #e0e0ff;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
# Session State Initialization
# ═══════════════════════════════════════════════════════════
def init_session_state():
    defaults = {
        "history": [],
        "pipeline_results": [],
        "latency_reports": [],
        "pending_confirmation": False,
        "pending_intent": None,
        "pending_text": None,
        "pending_tracker": None,
        "last_result": None,
        "input_key_counter": 0,
        "start_pipeline": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ═══════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ System Config")

    with st.expander("🔧 Model Configuration", expanded=False):
        st.markdown(f"""
        | Setting | Value |
        |---------|-------|
        | **STT Provider** | `{config.get('stt', {}).get('provider', 'N/A')}` |
        | **STT Model** | `{config.get('stt', {}).get('groq_model', 'N/A')}` |
        | **LLM Provider** | `{config.get('llm', {}).get('provider', 'N/A')}` |
        | **LLM Model** | `{config.get('llm', {}).get('groq_model', 'N/A')}` |
        """)

    with st.expander("🎛️ Feature Flags", expanded=False):
        features = config.get("features", {})
        for feat, enabled in features.items():
            icon = "✅" if enabled else "❌"
            st.markdown(f"{icon} **{feat.replace('_', ' ').title()}**")

    st.markdown("---")

    # ── Latency Metrics ──
    if st.session_state.latency_reports:
        st.markdown("## ⏱️ Last Pipeline Latency")
        latest = st.session_state.latency_reports[-1]
        for stage, duration in latest.items():
            col1, col2 = st.columns([3, 2])
            with col1:
                st.markdown(f"<span class='latency-label'>{stage}</span>", unsafe_allow_html=True)
            with col2:
                st.markdown(f"<span class='latency-value'>{duration}</span>", unsafe_allow_html=True)
        st.markdown("---")

    # ── Session History ──
    st.markdown("## 📜 Session History")
    if not st.session_state.history:
        st.caption("No interactions yet. Record or upload audio to start.")
    else:
        for i, item in enumerate(reversed(st.session_state.history[-10:])):
            with st.expander(f"🗣️ {item['user'][:50]}...", expanded=(i == 0)):
                st.markdown(f"**Intent:** `{item.get('intent', 'N/A')}`")
                st.markdown(f"**Response:** {item['agent'][:200]}...")

    st.markdown("---")
    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.history = []
        st.session_state.pipeline_results = []
        st.session_state.latency_reports = []
        st.session_state.last_result = None
        st.rerun()


# ═══════════════════════════════════════════════════════════
# Main Content
# ═══════════════════════════════════════════════════════════

# ── Header ──
st.markdown("""
<div class="main-header">
    <h1>🎙️ Voice-Controlled AI Agent</h1>
    <p>Speak or upload audio → Transcribe → Classify Intent → Execute Action → See Results</p>
</div>
""", unsafe_allow_html=True)

# ── Audio Input Section ──
col_mic, col_upload = st.columns(2, gap="large")

with col_mic:
    st.markdown("""<div class="audio-container"><h3>🎤 Microphone</h3></div>""", unsafe_allow_html=True)
    audio_mic = st.audio_input("Record your voice", key=f"mic_input_{st.session_state.input_key_counter}")

with col_upload:
    st.markdown("""<div class="audio-container"><h3>📁 Upload Audio</h3></div>""", unsafe_allow_html=True)
    audio_file = st.file_uploader(
        "Upload .wav or .mp3 file",
        type=["wav", "mp3"],
        key=f"file_input_{st.session_state.input_key_counter}",
    )

st.markdown("---")
process_clicked = st.button("🚀 Process Audio Request", use_container_width=True, type="primary", disabled=bool(st.session_state.pending_confirmation))

if process_clicked:
    if not audio_mic and not audio_file:
        st.warning("⚠️ Please record or upload audio first before processing.")
    else:
        st.session_state.start_pipeline = True
        st.session_state.last_result = None
        st.rerun()

# ═══════════════════════════════════════════════════════════
# Pipeline Execution
# ═══════════════════════════════════════════════════════════

if st.session_state.get("start_pipeline") and not st.session_state.pending_confirmation:
    st.session_state.start_pipeline = False  # Reset trigger immediately

    # ── Step 0: Validate Audio ──
    try:
        if audio_file:
            validate_audio_bytes(audio_file.getvalue(), audio_file.name)
        if audio_mic:
            validate_audio_bytes(audio_mic.getvalue(), "recording.wav")
    except AudioValidationError as e:
        st.error(f"❌ **Audio Validation Failed:** {e}")
        logger.error("Audio validation failed: %s", e)
        st.stop()

    # Show audio playback
    if audio_mic:
        st.audio(audio_mic.getvalue(), format="audio/wav")
    if audio_file:
        st.audio(audio_file.getvalue(), format=f"audio/{Path(audio_file.name).suffix.lstrip('.')}")

    tracker = LatencyTracker()

    with st.status("🔄 Running AI pipeline...", expanded=True) as status:

        # ── Step 1: Speech-to-Text ──
        st.write("📝 **Step 1/4:** Transcribing audio...")
        try:
            with tracker.track("Speech-to-Text"):
                transcribed_parts = []
                
                if audio_file:
                    st.write("... Transcribing uploaded file ...")
                    file_text = stt_engine.transcribe(audio_file.getvalue(), audio_file.name)
                    if file_text:
                        transcribed_parts.append(f"====== [CONTEXT FILE] ======\n{file_text}")
                        
                if audio_mic:
                    st.write("... Transcribing microphone command ...")
                    mic_text = stt_engine.transcribe(audio_mic.getvalue(), "recording.wav")
                    if mic_text:
                        transcribed_parts.append(f"====== [VOICE COMMAND] ======\n{mic_text}")
                        
                transcribed_text = "\n\n".join(transcribed_parts)
                
        except Exception as e:
            status.update(label="❌ STT Failed", state="error")
            st.error(f"Speech-to-Text failed: {e}")
            logger.error("STT failed: %s", e)
            st.stop()

        if not transcribed_text.strip():
            status.update(label="⚠️ No speech detected", state="error")
            st.warning("Could not detect any speech in the audio. Please try again with clearer audio.")
            st.stop()

        st.success(f"✅ Transcribed: *\"{transcribed_text}\"*")

        # ── Step 2: Intent Classification ──
        st.write("🎯 **Step 2/4:** Classifying intent...")
        try:
            # Build history messages for context
            history_messages = []
            if config.get("features", {}).get("session_memory", True):
                for h in st.session_state.history[-4:]:
                    history_messages.append({"role": "user", "content": h["user"]})
                    history_messages.append({"role": "assistant", "content": h["agent"]})

            with tracker.track("Intent Classification"):
                intent_result = llm_engine.classify_intent(transcribed_text, history_messages)
        except Exception as e:
            status.update(label="❌ Intent Classification Failed", state="error")
            st.error(f"Intent classification failed: {e}")
            logger.error("Intent classification failed: %s", e)
            st.stop()

        st.success(f"✅ Intent: **{intent_result.intent}** — {intent_result.action}")

        # ── Step 3: Human-in-the-Loop Check ──
        needs_confirmation = (
            config.get("features", {}).get("human_in_the_loop", True)
            and intent_result.intent in ("create_file", "write_code", "compound")
        )

        if needs_confirmation:
            st.session_state.pending_confirmation = True
            st.session_state.pending_intent = intent_result
            st.session_state.pending_text = transcribed_text
            st.session_state.pending_tracker = tracker
            status.update(label="⏸️ Awaiting confirmation...", state="running")
            st.rerun()

        # ── Step 4: Execute Tool ──
        st.write("⚙️ **Step 3/4:** Executing action...")
        try:
            with tracker.track("Tool Execution"):
                tool_result = dispatch(
                    intent_result, config, llm_engine,
                    transcribed_text, st.session_state.history,
                )
        except SandboxError as e:
            status.update(label="🔒 Security Block", state="error")
            st.error(f"Sandbox security error: {e}")
            st.stop()
        except Exception as e:
            status.update(label="❌ Execution Failed", state="error")
            st.error(f"Tool execution failed: {e}")
            st.stop()

        st.success(f"✅ {tool_result.message}")
        status.update(label="✅ Pipeline complete!", state="complete")

    # ── Store Results ──
    report = tracker.get_report()
    st.session_state.latency_reports.append(report)
    st.session_state.last_result = {
        "transcribed": transcribed_text,
        "intent": intent_result,
        "tool_result": tool_result,
        "latency": report,
    }
    st.session_state.history.append({
        "user": transcribed_text,
        "agent": tool_result.output or tool_result.message,
        "intent": intent_result.intent,
    })


# ═══════════════════════════════════════════════════════════
# Human-in-the-Loop Confirmation
# ═══════════════════════════════════════════════════════════

if st.session_state.pending_confirmation:
    intent_result = st.session_state.pending_intent
    transcribed_text = st.session_state.pending_text

    st.markdown("---")
    st.markdown("""
    <div class="pipeline-card">
        <h3>⚠️ Action Requires Confirmation</h3>
        <div class="content">The agent wants to perform a file system operation. Please review and confirm.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"**Intent:** `{intent_result.intent}`")
    st.markdown(f"**Action:** {intent_result.action}")
    st.json(intent_result.model_dump(), expanded=False)

    col_yes, col_no = st.columns(2)
    with col_yes:
        if st.button("✅ Confirm & Execute", use_container_width=True, type="primary"):
            tracker = LatencyTracker()
            try:
                with tracker.track("Tool Execution"):
                    tool_result = dispatch(
                        intent_result, config, llm_engine,
                        transcribed_text, st.session_state.history,
                    )
            except Exception as e:
                st.error(f"Execution failed: {e}")
                tool_result = None

            if tool_result:
                report = tracker.get_report()
                st.session_state.latency_reports.append(report)
                st.session_state.last_result = {
                    "transcribed": transcribed_text,
                    "intent": intent_result,
                    "tool_result": tool_result,
                    "latency": report,
                }
                st.session_state.history.append({
                    "user": transcribed_text,
                    "agent": tool_result.output or tool_result.message,
                    "intent": intent_result.intent,
                })

            st.session_state.pending_confirmation = False
            st.session_state.pending_intent = None
            st.session_state.pending_text = None
            st.rerun()

    with col_no:
        if st.button("❌ Cancel", use_container_width=True):
            st.session_state.pending_confirmation = False
            st.session_state.pending_intent = None
            st.session_state.pending_text = None
            st.toast("Action cancelled.", icon="🚫")
            st.rerun()


# ═══════════════════════════════════════════════════════════
# Results Display
# ═══════════════════════════════════════════════════════════

last = st.session_state.last_result

if last:
    st.markdown("---")
    st.markdown("## 📊 Pipeline Results")

    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        # ── Transcribed Text ──
        st.markdown("""
        <div class="pipeline-card">
            <h3>📝 Transcribed Text</h3>
        </div>
        """, unsafe_allow_html=True)
        st.info(last["transcribed"])

        # ── Detected Intent ──
        intent = last["intent"]
        intent_name = intent.intent if hasattr(intent, 'intent') else str(intent)
        st.markdown(f"""
        <div class="pipeline-card">
            <h3>🎯 Detected Intent</h3>
            <span class="intent-badge intent-{intent_name}">{intent_name.upper().replace('_', ' ')}</span>
        </div>
        """, unsafe_allow_html=True)
        if hasattr(intent, 'model_dump'):
            st.json(intent.model_dump(), expanded=True)
        else:
            st.json(intent)

    with col_right:
        # ── Action Taken ──
        tool_result = last["tool_result"]
        success_class = "status-success" if tool_result.success else "status-error"
        success_text = "SUCCESS" if tool_result.success else "FAILED"
        st.markdown(f"""
        <div class="pipeline-card">
            <h3>⚙️ Action Taken</h3>
            <span class="status-badge {success_class}">{success_text}</span>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(tool_result.message)

        if tool_result.files_created:
            st.markdown("**📁 Files Created:**")
            for f in tool_result.files_created:
                st.code(f, language=None)

        # ── Final Output ──
        st.markdown("""
        <div class="pipeline-card">
            <h3>📄 Final Output</h3>
        </div>
        """, unsafe_allow_html=True)
        if tool_result.output:
            st.markdown(tool_result.output)
        elif tool_result.error:
            st.error(tool_result.error)
        else:
            st.caption("No output generated.")

    # ── Latency Report ──
    if last.get("latency"):
        st.markdown("---")
        st.markdown("### ⏱️ Pipeline Latency")
        latency_cols = st.columns(len(last["latency"]))
        for i, (stage, duration) in enumerate(last["latency"].items()):
            with latency_cols[i]:
                st.metric(label=stage, value=duration)

    # ── Execution Logs ──
    with st.expander("📋 Execution Logs", expanded=False):
        log_path = PROJECT_ROOT / config.get("logging", {}).get("log_file", "voice_agent.log")
        if log_path.exists():
            with open(log_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            # Show last 30 lines
            st.code("".join(lines[-30:]), language="log")
        else:
            st.caption("No log file found yet.")

    # ── Action Buttons ──
    st.markdown("---")
    col_new, col_reset = st.columns(2)
    with col_new:
        if st.button("🎤 Start New Command (Keep Context)", use_container_width=True, type="primary"):
            st.session_state.input_key_counter += 1
            st.session_state.last_result = None
            st.rerun()
    with col_reset:
        if st.button("🗑️ Reset Entire Session", use_container_width=True):
            st.session_state.input_key_counter += 1
            st.session_state.history = []
            st.session_state.pipeline_results = []
            st.session_state.latency_reports = []
            st.session_state.last_result = None
            st.rerun()


# ═══════════════════════════════════════════════════════════
# Footer
# ═══════════════════════════════════════════════════════════

if not audio_mic and not audio_file and not last:
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; padding: 3rem; color: rgba(255,255,255,0.4);">
        <p style="font-size: 3rem; margin-bottom: 0.5rem;">🎤</p>
        <p style="font-size: 1.1rem;">Record audio or upload a file to get started</p>
        <p style="font-size: 0.85rem; margin-top: 1rem;">
            Supported intents: <b>Create File</b> · <b>Write Code</b> · <b>Summarize Text</b> · <b>General Chat</b> · <b>Compound Commands</b>
        </p>
    </div>
    """, unsafe_allow_html=True)
