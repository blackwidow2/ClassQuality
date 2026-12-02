# 8x8 Online Class Quality Assessor

An AI-powered multimodal Streamlit application that evaluates online children's class recordings across **audio** and **visual** tracks using **Gemini** (`google-genai` SDK — configurable across `gemini-3.5-flash-lite`, `gemini-2.5-flash`, and `gemini-2.5-pro`), classifying sessions as **Poor**, **Average**, **Good**, or **Excellent** with structured, timestamped pedagogical observations.

---

## Project Overview & Architecture

```text
┌───────────────────────────────┐
│   Streamlit Dual-Input UI     │
│  • 📁 Upload (MP4/MOV/WEBM/MKV)│
│  • 🔗 URL (Direct or yt-dlp)   │
└───────────────┬───────────────┘
                │ Ephemeral tempfile (.mp4)
                ▼
┌───────────────────────────────┐
│     Gemini File API Upload    │
│  • Poll until state == ACTIVE │
└───────────────┬───────────────┘
                │ Multimodal Audio + Video
                ▼
┌───────────────────────────────┐
│   Calibrated Gemini Assessor  │
│  • Evidence-First JSON Schema │
│  • Misleading-Signal Guardrails│
│  • Thinking + Score Gate      │
└───────────────┬───────────────┘
                │ finally: cleanup
                ▼
┌───────────────────────────────┐
│  Guaranteed Privacy Cleanup   │
│  • client.files.delete(...)   │
│  • os.remove(tmp_path)        │
└───────────────────────────────┘
```

### Key Capabilities
- **True Multimodal Evaluation**: Inspects both vocal warmth, turn-taking, and dead air (audio) alongside facial visibility, lighting, virtual-background clarity, props, screen-sharing, and student camera engagement (video).
- **Anti-Inflation Calibration & Misleading-Signal Guardrails**:
  - Evidence-first `ClassAssessment` schema emits `key_observations` and 1–10 `DimensionScore`s before `overall_rating`, paired with deterministic calibration (`temperature=0.0`, `top_p=0.8`, `top_k=20`, `seed=42`, `MEDIUM` reasoning depth, and `calibrate_overall_rating` consistency checks).
  - Distinguishes teacher monologuing from genuine student engagement, productive thinking wait-time from technical dead air, and purposeful board/slide visuals from chaotic tab switching.
- **Interactive Streamlit Dashboard**:
  - Live sidebar controls for Gemini model selection, temperature, top-p, top-k, reasoning depth, and video frame resolution.
  - Hoverable Altair dimension-score bar chart, signal/dimension/keyword observation filters, `▶ MM:SS` video preview jump buttons for uploaded recordings, and one-click JSON / Markdown coaching report downloads.

---

## Local Setup

1. **Create and activate a virtual environment**

   ```bash
   python -m venv .venv
   ```

   - **Windows (PowerShell)**:
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux**:
     ```bash
     source .venv/bin/activate
     ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure your Gemini API key**

   Copy `.env.example` to `.env` and add your Google AI Studio key:

   ```bash
   cp .env.example .env
   ```

   ```env
   GEMINI_API_KEY=your_google_ai_studio_api_key_here
   ```

   *(Alternatively, paste your key directly into the Streamlit sidebar password input at runtime.)*

4. **Run the application**

   ```bash
   streamlit run app.py
   ```

---

## Deployment on Streamlit Community Cloud

1. Push this repository (without `.env`, `.streamlit/secrets.toml`, or video files) to GitHub.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app pointing to `app.py` on your repository branch.
3. Open **App Settings → Secrets** and add:

   ```toml
   GEMINI_API_KEY = "your_google_ai_studio_api_key_here"
   ```

4. Deploy. `maxUploadSize = 500` MB is pre-configured in `.streamlit/config.toml` to support full-length class recordings.

---

## Privacy & Data Handling Guarantees

Online children's class recordings are sensitive and confidential. This application enforces strict ephemeral handling:

- **Ephemeral Local Storage**: Uploaded or link-fetched recordings are written only to a temporary file via `tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")` for the duration of the analysis request.
- **Immediate Dual Cleanup (`finally:` block)**: Regardless of whether evaluation succeeds or raises an error, the `finally:` block guarantees deletion of:
  1. The remote file on Gemini via `client.files.delete(name=uploaded_video.name)`.
  2. The local temporary file via `os.remove(tmp_path)`.
- **Repository Safeguards**: `.gitignore` excludes `.env`, `.streamlit/secrets.toml`, the local `classrecordings/` folder, and all common video/transcript extensions (`*.mp4`, `*.mov`, `*.webm`, `*.mkv`, `*.avi`, `*.vtt`) while keeping `.env.example` commit-ready so recordings and credentials are never committed to version control.
