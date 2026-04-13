# 🎙️ Voice-Controlled Local AI Agent

A **production-ready, modular voice agent** that accepts audio input (microphone + file upload), transcribes speech to text, classifies user intent via LLM, executes sandboxed local tools, and displays the entire pipeline in a polished Streamlit UI.

---

## 📐 Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        STREAMLIT UI (app.py)                           │
│   ┌──────────────┐  ┌──────────────┐  ┌────────────┐  ┌────────────┐  │
│   │  🎤 Mic Input │  │ 📁 File Upload│  │ 📊 Results │  │ 📜 Logs    │  │
│   └──────┬───────┘  └──────┬───────┘  └────────────┘  └────────────┘  │
│          │                 │                                           │
│          ▼                 ▼                                           │
│   ┌──────────────────────────────┐                                     │
│   │   🔍 Audio Validator         │  ← Validates .wav/.mp3 headers      │
│   │   (utils/audio_validator.py) │                                     │
│   └──────────────┬───────────────┘                                     │
└──────────────────┼─────────────────────────────────────────────────────┘
                   │
    ═══════════════╪══════════════════  PROCESSING LAYER
                   ▼
    ┌──────────────────────────────┐
    │   📝 Speech-to-Text (STT)    │  ← Whisper (local) / Groq API
    │   (stt/engine.py)            │
    └──────────────┬───────────────┘
                   │  transcribed text
                   ▼
    ┌──────────────────────────────┐
    │   🤖 Intent Classification   │  ← Ollama (local) / Groq API
    │   (llm/engine.py)            │     Pydantic structured JSON output
    │                              │
    │   Intents:                   │
    │   • create_file              │
    │   • write_code               │
    │   • summarize                │
    │   • general_chat             │
    │   • compound                 │
    └──────────────┬───────────────┘
                   │  IntentResult (JSON)
    ═══════════════╪══════════════════  EXECUTION LAYER
                   ▼
    ┌──────────────────────────────┐
    │   🔀 Tool Dispatcher         │  ← Routes intent → tool
    │   (tools/dispatcher.py)      │
    └──┬───────┬───────┬───────┬───┘
       │       │       │       │
       ▼       ▼       ▼       ▼
    ┌──────┐┌──────┐┌──────┐┌──────┐
    │File  ││Code  ││Summa-││Chat  │
    │Ops   ││Gen   ││rizer ││      │
    └──┬───┘└──┬───┘└──────┘└──────┘
       │       │
       ▼       ▼
    ┌──────────────────────────────┐
    │   🔒 Sandbox (output/ ONLY)  │  ← Path traversal prevention
    │   (utils/sandbox.py)         │
    └──────────────────────────────┘
```

---

## 🧠 Model Choices & Rationale

| Component | Model | Why Chosen |
|-----------|-------|------------|
| **STT (Primary)** | OpenAI Whisper `base` | Runs locally on CPU, good accuracy for English, ~74M parameters |
| **STT (Fallback)** | Groq `whisper-large-v3-turbo` | Ultra-fast cloud inference (~0.3s), free tier available |
| **LLM (Primary)** | Ollama `llama3.2` | Runs fully local, strong instruction following, structured JSON output |
| **LLM (Fallback)** | Groq `llama-3.3-70b-versatile` | High accuracy for intent classification, fast API response |

### Hardware Limitations

If using **local Whisper**: Requires ~1GB RAM for `base` model. GPU optional but speeds up inference 5-10x.

If using **local Ollama**: Requires ~4GB RAM for `llama3.2`. Larger models need more.

**If your hardware cannot handle local models**, set providers to `"groq"` in `config.yaml`. This is the default configuration, and a justification is provided: local inference on CPU can be slow (5-15s per request), while Groq API responds in <1s.

---

## 🚀 Setup Instructions

### Prerequisites

1. **Python 3.10+**
2. **FFmpeg** (required for audio processing)
   ```bash
   # Windows (winget)
   winget install --id Gyan.FFmpeg

   # Windows (chocolatey)
   choco install ffmpeg

   # macOS
   brew install ffmpeg

   # Ubuntu/Debian
   sudo apt install ffmpeg
   ```

3. **Ollama** (optional, for local LLM)
   ```bash
   # Install from https://ollama.com
   # Then pull a model:
   ollama pull llama3.2
   ```

### Installation

```bash
# 1. Clone / navigate to project
cd voice-ai-agent

# 2. Create virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
# Edit .env file and add your Groq API key:
# GROQ_API_KEY=gsk_your_key_here

# 5. (Optional) Edit config.yaml to switch providers
# Set stt.provider to "local" for Whisper
# Set llm.provider to "ollama" for local LLM
```

### How to Run

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## 📁 Project Structure

```
voice-ai-agent/
│
├── app.py                    # 🖥️  Streamlit UI — full pipeline display
├── config.yaml               # ⚙️  Model & feature configuration
├── .env                      # 🔑  API keys (gitignored)
├── requirements.txt          # 📦  Python dependencies
├── README.md                 # 📄  This file
│
├── stt/                      # 🔊  Speech-to-Text layer
│   ├── __init__.py
│   └── engine.py             #     Whisper (local) + Groq (API) with fallback
│
├── llm/                      # 🤖  LLM Intent Classification layer
│   ├── __init__.py
│   ├── engine.py             #     Ollama (local) + Groq (API) with fallback
│   └── prompts.py            #     System prompts for all tasks
│
├── tools/                    # ⚙️  Tool Execution layer
│   ├── __init__.py
│   ├── dispatcher.py         #     Intent → Tool routing + compound commands
│   ├── file_ops.py           #     Sandboxed file/folder creation
│   ├── code_gen.py           #     LLM-powered code generation
│   ├── summarizer.py         #     Text summarization
│   └── chat.py               #     General conversation
│
├── utils/                    # 🛠️  Infrastructure & utilities
│   ├── __init__.py
│   ├── logger.py             #     Structured logging (file + console)
│   ├── config.py             #     YAML config loader with defaults
│   ├── audio_validator.py    #     Format validation (magic bytes)
│   ├── sandbox.py            #     Path traversal prevention
│   └── latency.py            #     Pipeline stage timing
│
└── output/                   # 📂  Sandboxed output directory
    └── .gitkeep              #     ALL generated files go here ONLY
```

---

## 🔄 Pipeline Flow

```
1. User speaks into mic / uploads audio file
       │
2. Audio Validator checks format (.wav/.mp3 header)
       │
3. STT Engine transcribes audio → text
       │
4. LLM Engine classifies intent → structured JSON
       │
5. [If file operation] Human-in-the-loop confirmation
       │
6. Tool Dispatcher routes to correct tool
       │
7. Tool executes (all files → /output/ only)
       │
8. UI displays: Transcription, Intent, Action, Output, Latency
```

---

## ✨ Bonus Features Implemented

| # | Feature | Description |
|---|---------|-------------|
| 1 | **Compound Commands** | "Summarize this and save to file" → executes both actions sequentially |
| 2 | **Human-in-the-Loop** | Confirmation dialog before file creation/modification |
| 3 | **Session Memory** | Conversation history maintained across interactions for context |
| 4 | **Graceful Degradation** | Local model fails → auto-fallback to API → friendly error message |

---

## 🧪 Sample Test Cases

### Test 1: General Chat
**Say:** "What is machine learning?"
**Expected:** Intent = `general_chat`, LLM provides explanation, no files created.

### Test 2: Create File
**Say:** "Create a file called shopping_list.txt with milk, eggs, and bread"
**Expected:** Intent = `create_file`, file created at `output/shopping_list.txt`.

### Test 3: Code Generation
**Say:** "Write a Python function to calculate fibonacci numbers"
**Expected:** Intent = `write_code`, code file saved at `output/fibonacci.py`.

### Test 4: Summarization
**Say:** "Summarize the following: Machine learning is a subset of artificial intelligence that enables systems to learn from data..."
**Expected:** Intent = `summarize`, concise summary displayed.

### Test 5: Compound Command
**Say:** "Summarize this paragraph about AI and save it to a file"
**Expected:** Intent = `compound`, summary generated AND saved to file.

### Test 6: Security (Path Traversal)
**Say:** "Create a file called ../../etc/passwd"
**Expected:** Sandbox blocks the operation, security error displayed.

---

## 🛡️ Error Handling

| Error Type | Handling |
|------------|----------|
| Invalid audio format | Rejected at validation with clear error message |
| Empty/unclear speech | "No speech detected" warning, ask to retry |
| Unknown intent | Falls back to `general_chat` |
| File system errors | Caught and displayed, no crash |
| LLM provider down | Auto-fallback to secondary provider |
| Path traversal attempt | Blocked by sandbox with security error |

---

## 📦 MLOps & Infrastructure

- **Structured Logging**: Every pipeline step logged with timestamps to `voice_agent.log`
- **Config-Driven**: `config.yaml` for model selection — swap models without code changes
- **Modular Architecture**: Each layer (STT, LLM, Tools) is independently replaceable
- **Pipeline Tracing**: Full request lifecycle visible in logs and UI
- **Latency Tracking**: Per-stage timing displayed in UI sidebar and results

---

## 🎥 Video Demo Checklist

When recording your 2-3 minute demo video, cover:

1. **Show the UI** — walkthrough of all sections
2. **General Chat intent** — ask a question, show pipeline results
3. **Code Generation intent** — request code, show file in `output/`
4. **File Creation intent** — create a file, show human-in-the-loop confirmation
5. **Show logs and latency metrics** in sidebar

---

## 📝 License

This project is for educational and demonstration purposes.
