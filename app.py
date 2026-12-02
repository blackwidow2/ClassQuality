"""8x8 Online Class Quality Assessor — Multimodal Streamlit Application."""

from __future__ import annotations

import html
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Literal

import altair as alt
import pandas as pd
import streamlit as st
import yt_dlp
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

DIRECT_VIDEO_EXTENSIONS = (".mp4", ".mov", ".webm")
UPLOAD_MIME_TYPES = {
    "mp4": "video/mp4",
    "mov": "video/quicktime",
    "webm": "video/webm",
    "mkv": "video/x-matroska",
}

RATING_STYLES: dict[str, tuple[str, str, str]] = {
    "Excellent": ("#ECFDF5", "#065F46", "#10B981"),
    "Good": ("#EFF6FF", "#1E40AF", "#3B82F6"),
    "Average": ("#FFFBEB", "#92400E", "#F59E0B"),
    "Poor": ("#FEF2F2", "#991B1B", "#EF4444"),
}

SIGNAL_BADGE_STYLES: dict[str, tuple[str, str]] = {
    "Strength": ("#DCFCE7", "#166534"),
    "Weakness": ("#FEE2E2", "#991B1B"),
    "Misleading Signal Check": ("#FEF3C7", "#92400E"),
}

SYSTEM_PROMPT = """You are an expert pedagogical evaluator for 8x8, an online children's education platform (including interactive classes and chess instruction). You are evaluating a real online class recording using BOTH the audio track and the visual video track.

### Multimodal Evaluation Criteria
1. **Audio Track**:
   - Vocal warmth, enthusiasm, pitch variation, clarity, and child-friendly encouragement.
   - Student verbal responses, laughter, turn-taking, and individual check-ins by name.
   - Background noise, echo, microphone clipping, or awkward unguided dead air.
2. **Visual & Screen Track**:
   - Teacher facial expressions, eye contact with the camera, lighting, framing, and consistent camera presence (e.g., flag if the tutor turns off their camera or sits in darkness/off-frame).
   - 8x8 classroom setup (e.g., branded 8x8 virtual background without distracting visual artifacts), physical props, screen-sharing clarity, live board/slide annotations, or topic-relevant media.
   - Student camera engagement, attentiveness, posture, and visual responsiveness.

### Strict Rating Anchors & Anti-Inflation Calibration
Do NOT default to **Good** simply because the teacher is polite, uses an 8x8 virtual background, and asks students individual questions. Many **Average** classes have those baseline elements yet fall short on energy, A/V clarity, or lesson bookends.

- **Excellent** (dimension scores typically 8–10, average >= 8.5, no dimension below 7): Warm, energetic, and joyful rapport-building from the start (welcoming returning students and new joiners). Calls on every student individually by name, balances teacher guidance with active student participation, uses purposeful visuals/annotations/props cleanly, maintains steady pacing with clear transitions and wrap-up/homework, and shows zero major audio/video quality breakdowns.
- **Good** (dimension scores typically 7–8, average >= 7.0, no dimension <= 5): Must have ALL of: solid intro & rapport, crisp lighting & clear camera/virtual background without flickering or clarity issues, pleasant/energetic vocal delivery, consistent individual check-ins, AND a clear conclusion/homework prompt—with at most ONE minor polish gap.
- **Average** (affected dimensions 4–6, average 5.0–6.9): Functional instruction (often WITH individual questioning and an 8x8 background) that exhibits TWO or more moderate gaps—such as lukewarm/low-energy/monotonous vocal tone, dim face lighting or virtual background edge/clarity glitches, mild audio clarity issues, uneven turn-taking, or missing/rushed intro or homework wrap-up. If 2 or more dimensions score <= 6, the overall rating MUST be **Average** (not Good).
- **Poor** (affected dimensions 1–4, average < 5.0): Major instructional or quality failures—such as skipping rapport and jumping straight into material, teacher monologuing without checking understanding, ignoring quiet or new students, tutor camera turned off or face not visible, severe audio/dead-air issues, or chaotic/unprepared screen sharing.

### Mandatory Guardrails Against Misleading Signals
1. **High Teacher Word Count != Engagement**: Continuous teacher lecturing or rapid talking without waiting for student input is a NEGATIVE signal (monologuing), not high engagement. Explicitly call this out under `Misleading Signal Check` if present.
2. **Productive Wait-Time vs. Technical Dead Air**: Distinguish purposeful thinking silence (e.g., students solving a puzzle or formulating an answer after a clear prompt) from unguided dead air, frozen screens, or disconnected audio.
3. **Purposeful Visuals vs. Chaotic Tab Switching**: Distinguish intentional slide/board annotations, demos, or topic videos from frantic window/tab switching, cluttered screens, or unreadable shared views.
4. **Concrete Timestamp Grounding**: Every single observation MUST cite an exact `MM:SS` timestamp observed in the recording and describe specific audible or visible evidence—never generic filler.

### Output Requirements
- First evaluate talk-time balance and log 5 to 8 concrete `key_observations` spanning the full recording (explicitly capturing any lighting, background clarity, vocal energy, or missing-wrap-up flaws before scoring).
- Score all 4 dimensions strictly from 1 to 10 (do not inflate flawed dimensions to 7+).
- Assign `overall_rating` strictly consistent with the dimension scores and anchors above.
- Provide 2 to 3 concrete, immediately actionable coaching steps in `actionable_recommendations`."""

ANALYSIS_PROMPT = (
    "Analyze both the audio and visual tracks of this 8x8 online children's class recording. "
    "Log specific strengths, weaknesses, and misleading signal checks with exact MM:SS timestamps first, "
    "score each dimension strictly against the anchors without leniency bias, and return the calibrated JSON assessment."
)


@dataclass(frozen=True)
class ModelParams:
    """Inference and calibration parameters for Gemini multimodal evaluation."""

    model_name: str = "gemini-3.5-flash-lite"
    temperature: float = 0.0
    top_p: float = 0.8
    top_k: int = 20
    seed: int = 42
    thinking_level: str = "MEDIUM"
    media_resolution: str = "MEDIA_RESOLUTION_MEDIUM"


class Observation(BaseModel):
    """Timestamped pedagogical or technical observation from the recording."""

    timestamp: str = Field(
        ...,
        description="Exact timestamp in MM:SS format where the observed behavior occurs.",
    )
    dimension: Literal[
        "Student Engagement",
        "Teacher Delivery & Tone",
        "Visual & Screen Usage",
        "Pacing & Classroom Management",
    ] = Field(..., description="Pedagogical dimension evaluated.")
    signal_type: Literal["Strength", "Weakness", "Misleading Signal Check"] = Field(
        ...,
        description="Whether this observation is a Strength, Weakness, or Misleading Signal Check.",
    )
    evidence: str = Field(
        ...,
        description="Specific audio and/or visual behavior observed at this timestamp.",
    )


class DimensionScore(BaseModel):
    """Numeric 1-10 scores across the four evaluation dimensions."""

    engagement_score: int = Field(..., ge=1, le=10, description="Student Engagement score (1-10).")
    delivery_score: int = Field(..., ge=1, le=10, description="Teacher Delivery & Tone score (1-10).")
    visual_score: int = Field(..., ge=1, le=10, description="Visual & Screen Usage score (1-10).")
    pacing_score: int = Field(..., ge=1, le=10, description="Pacing & Classroom Management score (1-10).")


class ClassAssessment(BaseModel):
    """Complete structured quality assessment of an online class recording."""

    # Evidence and numeric scores precede overall_rating so structured decoding
    # anchors the classification on observed flaws rather than optimistic priors.
    teacher_student_talk_estimate: str = Field(
        ...,
        description="Estimated teacher-to-student talk-time ratio and conversational balance.",
    )
    key_observations: list[Observation] = Field(
        ...,
        description="5 to 8 timestamped observations grounded in audio and visual evidence.",
    )
    scores: DimensionScore
    overall_rating: Literal["Poor", "Average", "Good", "Excellent"] = Field(
        ..., description="Overall calibrated class quality rating consistent with scores."
    )
    executive_summary: str = Field(
        ..., description="Concise, evidence-backed summary of overall class quality."
    )
    actionable_recommendations: list[str] = Field(
        ...,
        description="2 to 3 concrete, actionable coaching steps for the teacher.",
    )


def build_thinking_config(model_name: str, thinking_level: str) -> types.ThinkingConfig:
    """Build a model-compatible ThinkingConfig for Gemini 2.5 vs Gemini 3.x models."""
    normalized = thinking_level.upper()
    if "gemini-2.5" in model_name.lower():
        budgets = {"MINIMAL": 0, "LOW": 1024, "MEDIUM": 4096, "HIGH": 8192}
        return types.ThinkingConfig(thinking_budget=budgets.get(normalized, 4096))
    level_enum = getattr(types.ThinkingLevel, normalized, types.ThinkingLevel.MEDIUM)
    return types.ThinkingConfig(thinking_level=level_enum)


def calibrate_overall_rating(assessment: ClassAssessment) -> ClassAssessment:
    """Prevent optimistic rating drift when overall_rating exceeds numeric dimension scores."""
    vals = [
        assessment.scores.engagement_score,
        assessment.scores.delivery_score,
        assessment.scores.visual_score,
        assessment.scores.pacing_score,
    ]
    avg = sum(vals) / len(vals)
    min_score = min(vals)
    moderate_or_lower = sum(1 for v in vals if v <= 6)

    if avg < 4.5 or min_score <= 3:
        calibrated = "Poor"
    elif assessment.overall_rating in ("Good", "Excellent") and (
        avg < 7.0 or min_score <= 5 or moderate_or_lower >= 2
    ):
        calibrated = "Average"
    elif assessment.overall_rating == "Excellent" and (avg < 8.5 or min_score < 7):
        calibrated = "Good"
    else:
        calibrated = assessment.overall_rating

    if calibrated != assessment.overall_rating:
        return assessment.model_copy(update={"overall_rating": calibrated})
    return assessment


def resolve_api_key() -> str:
    """Resolve GEMINI_API_KEY from environment, Streamlit secrets, or sidebar input."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret_key:
            return secret_key
    except Exception:
        pass

    return st.sidebar.text_input(
        "Gemini API Key",
        type="password",
        placeholder="Paste your GEMINI_API_KEY...",
        help="Required if GEMINI_API_KEY is not set in .env or Streamlit secrets.",
    ).strip()


def save_uploaded_to_temp(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> tuple[str, str]:
    """Write an uploaded Streamlit file to a temporary .mp4 path and return (path, mime_type)."""
    ext = os.path.splitext(uploaded_file.name)[1].lstrip(".").lower()
    mime_type = UPLOAD_MIME_TYPES.get(ext, "video/mp4")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp_path = tmp.name

    try:
        uploaded_file.seek(0)
        with open(tmp_path, "wb") as out:
            while chunk := uploaded_file.read(1024 * 1024):
                out.write(chunk)
        return tmp_path, mime_type
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def is_direct_video_url(url: str) -> bool:
    """Return True when the URL path ends with a direct video file extension."""
    parsed = urllib.parse.urlparse(url)
    return parsed.path.lower().endswith(DIRECT_VIDEO_EXTENSIONS)


def download_url_to_temp(url: str) -> tuple[str, str]:
    """Download a direct video URL or public YouTube/media link into a temporary .mp4 file."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Please enter a valid http:// or https:// video URL.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp_path = tmp.name

    try:
        if is_direct_video_url(url):
            ext = os.path.splitext(parsed.path)[1].lstrip(".").lower()
            mime_type = UPLOAD_MIME_TYPES.get(ext, "video/mp4")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out:
                while chunk := resp.read(1024 * 1024):
                    out.write(chunk)
        else:
            mime_type = "video/mp4"
            ydl_opts = {
                "format": "best[height<=720][ext=mp4]/bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720]/best",
                "outtmpl": tmp_path,
                "overwrites": True,
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])

        if not os.path.exists(tmp_path) or os.path.getsize(tmp_path) == 0:
            raise RuntimeError("Downloaded video file is empty.")

        return tmp_path, mime_type
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def analyze_video_file(
    api_key: str,
    tmp_path: str,
    mime_type: str,
    params: ModelParams | None = None,
) -> ClassAssessment:
    """Upload a temporary video to Gemini File API, run assessment, and guarantee full cleanup."""
    cfg = params or ModelParams()
    client = genai.Client(api_key=api_key)
    uploaded_video = None

    try:
        with st.status("Analyzing class recording...", expanded=True) as status:
            st.write("Uploading video securely to Gemini File API...")
            uploaded_video = client.files.upload(
                file=tmp_path,
                config=types.UploadFileConfig(mime_type=mime_type),
            )

            st.write("Waiting for Gemini multimodal processing...")
            while uploaded_video.state.name == "PROCESSING":
                time.sleep(3)
                uploaded_video = client.files.get(name=uploaded_video.name)

            if uploaded_video.state.name != "ACTIVE":
                raise RuntimeError(
                    f"Gemini file processing failed with state: {uploaded_video.state.name}"
                )

            st.write(f"Evaluating audio and visual pedagogy with `{cfg.model_name}`...")
            media_res = getattr(
                types.MediaResolution,
                cfg.media_resolution,
                types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
            )
            response = client.models.generate_content(
                model=cfg.model_name,
                contents=[uploaded_video, ANALYSIS_PROMPT],
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=ClassAssessment,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    top_k=cfg.top_k,
                    seed=cfg.seed,
                    media_resolution=media_res,
                    thinking_config=build_thinking_config(cfg.model_name, cfg.thinking_level),
                ),
            )

            assessment = (
                response.parsed
                if isinstance(response.parsed, ClassAssessment)
                else ClassAssessment.model_validate_json(response.text)
            )
            assessment = calibrate_overall_rating(assessment)
            status.update(label="Assessment complete. Cleaning up temporary files...", state="complete")
            return assessment
    finally:
        if uploaded_video is not None and getattr(uploaded_video, "name", None):
            try:
                client.files.delete(name=uploaded_video.name)
            except Exception:
                pass
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


def timestamp_to_seconds(timestamp: str) -> int:
    """Convert an MM:SS or HH:MM:SS timestamp string into integer seconds."""
    parts = [int(p) for p in timestamp.strip().split(":") if p.isdigit()]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return 0


def format_markdown_report(assessment: ClassAssessment, source_label: str) -> str:
    """Format a ClassAssessment into a clean Markdown coaching report."""
    lines = [
        "# 8x8 Online Class Quality Assessment",
        f"- **Source:** {source_label}",
        f"- **Overall Rating:** {assessment.overall_rating}",
        f"- **Talk-Time Balance:** {assessment.teacher_student_talk_estimate}",
        "",
        "## Executive Summary",
        assessment.executive_summary,
        "",
        "## Dimension Scores",
        f"- Student Engagement: {assessment.scores.engagement_score} / 10",
        f"- Teacher Delivery & Tone: {assessment.scores.delivery_score} / 10",
        f"- Visual & Screen Usage: {assessment.scores.visual_score} / 10",
        f"- Pacing & Classroom Management: {assessment.scores.pacing_score} / 10",
        "",
        "## Timestamped Observations",
    ]
    for obs in assessment.key_observations:
        lines.append(f"- **[{obs.timestamp}] {obs.dimension} ({obs.signal_type}):** {obs.evidence}")
    lines.extend(["", "## Actionable Coaching Recommendations"])
    for rec in assessment.actionable_recommendations:
        lines.append(f"- {rec}")
    return "\n".join(lines)


def render_score_chart(scores: DimensionScore) -> None:
    """Render an interactive horizontal Altair chart for dimension scores."""
    score_df = pd.DataFrame(
        [
            {"Dimension": "Student Engagement", "Score": scores.engagement_score},
            {"Dimension": "Teacher Delivery & Tone", "Score": scores.delivery_score},
            {"Dimension": "Visual & Screen Usage", "Score": scores.visual_score},
            {"Dimension": "Pacing & Classroom Management", "Score": scores.pacing_score},
        ]
    )
    chart = (
        alt.Chart(score_df)
        .mark_bar(cornerRadiusEnd=6, height=24)
        .encode(
            x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 10]), title="Score (1–10)"),
            y=alt.Y("Dimension:N", sort=None, title=None),
            color=alt.Color(
                "Score:Q",
                scale=alt.Scale(domain=[1, 5, 8, 10], range=["#EF4444", "#F59E0B", "#3B82F6", "#10B981"]),
                legend=None,
            ),
            tooltip=["Dimension", "Score"],
        )
        .properties(height=180)
    )
    st.altair_chart(chart, use_container_width=True)


def render_assessment(
    assessment: ClassAssessment,
    source_label: str = "Uploaded Recording",
    has_video_preview: bool = False,
) -> None:
    """Render the structured class quality assessment with interactive filters and export."""
    bg_color, text_color, border_color = RATING_STYLES[assessment.overall_rating]
    safe_rating = html.escape(assessment.overall_rating)

    header_col, export_col = st.columns([3, 2])
    with header_col:
        st.markdown(
            f"""
            <div style="
                display: inline-block;
                padding: 0.45rem 1.1rem;
                border-radius: 9999px;
                background-color: {bg_color};
                color: {text_color};
                border: 1.5px solid {border_color};
                font-weight: 700;
                font-size: 1.05rem;
                margin-bottom: 0.75rem;
            ">
                Overall Quality: {safe_rating}
            </div>
            """,
            unsafe_allow_html=True,
        )
    with export_col:
        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button(
            "JSON",
            data=assessment.model_dump_json(indent=2),
            file_name="class_assessment.json",
            mime="application/json",
            use_container_width=True,
        )
        dl2.download_button(
            "Markdown",
            data=format_markdown_report(assessment, source_label),
            file_name="class_assessment.md",
            mime="text/markdown",
            use_container_width=True,
        )
        if dl3.button("Clear", use_container_width=True):
            st.session_state.pop("assessment", None)
            st.session_state.pop("video_seek_seconds", None)
            st.rerun()

    st.subheader("Executive Summary")
    st.write(assessment.executive_summary)

    st.subheader("Dimension Scores")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Student Engagement", f"{assessment.scores.engagement_score} / 10")
    col2.metric("Teacher Delivery & Tone", f"{assessment.scores.delivery_score} / 10")
    col3.metric("Visual & Screen Usage", f"{assessment.scores.visual_score} / 10")
    col4.metric("Pacing & Management", f"{assessment.scores.pacing_score} / 10")

    render_score_chart(assessment.scores)

    st.info(f"**Talk-Time Balance:** {assessment.teacher_student_talk_estimate}")

    st.subheader("Timestamped Observations")
    all_signals = ["Strength", "Weakness", "Misleading Signal Check"]
    all_dimensions = [
        "Student Engagement",
        "Teacher Delivery & Tone",
        "Visual & Screen Usage",
        "Pacing & Classroom Management",
    ]
    f_col1, f_col2, f_col3 = st.columns([2, 2, 2])
    selected_signals = f_col1.multiselect(
        "Filter by Signal Type",
        options=all_signals,
        default=all_signals,
    )
    selected_dimensions = f_col2.multiselect(
        "Filter by Dimension",
        options=all_dimensions,
        default=all_dimensions,
    )
    search_query = f_col3.text_input(
        "Search evidence",
        placeholder="e.g., camera, puzzle, monologue...",
    ).strip().lower()

    filtered_observations = [
        obs
        for obs in assessment.key_observations
        if obs.signal_type in selected_signals
        and obs.dimension in selected_dimensions
        and (not search_query or search_query in obs.evidence.lower() or search_query in obs.timestamp.lower())
    ]

    if not filtered_observations:
        st.warning("No observations match the current filter selection.")

    for idx, obs in enumerate(filtered_observations):
        badge_bg, badge_fg = SIGNAL_BADGE_STYLES[obs.signal_type]
        safe_ts = html.escape(obs.timestamp)
        safe_dim = html.escape(obs.dimension)
        safe_sig = html.escape(obs.signal_type)

        with st.container(border=True):
            top_left, top_right = st.columns([5, 1])
            with top_left:
                st.markdown(
                    f"""
                    <div style="display:flex; align-items:center; gap:0.5rem; flex-wrap:wrap; margin-bottom:0.4rem;">
                        <span style="background:#E2E8F0; color:#0F172A; padding:0.15rem 0.55rem; border-radius:6px; font-family:monospace; font-weight:700;">
                            {safe_ts}
                        </span>
                        <span style="font-weight:600; color:#1E293B;">{safe_dim}</span>
                        <span style="background:{badge_bg}; color:{badge_fg}; padding:0.15rem 0.6rem; border-radius:9999px; font-size:0.82rem; font-weight:600;">
                            {safe_sig}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with top_right:
                if has_video_preview and st.button(f"▶ {obs.timestamp}", key=f"seek_{idx}_{obs.timestamp}"):
                    st.session_state["video_seek_seconds"] = timestamp_to_seconds(obs.timestamp)
                    st.rerun()
            st.write(obs.evidence)

    st.subheader("Actionable Coaching Recommendations")
    for rec in assessment.actionable_recommendations:
        st.markdown(f"- {rec}")

    st.caption(
        "Privacy confirmation: Both the remote Gemini uploaded file and the local temporary video file were deleted immediately after evaluation."
    )


def main() -> None:
    """Configure page layout, handle dual inputs, and run multimodal assessment."""
    st.set_page_config(
        page_title="8x8 Online Class Quality Assessor",
        page_icon="🎓",
        layout="wide",
    )

    st.title("🎓 8x8 Online Class Quality Assessor")
    st.caption(
        "Multimodal audio + visual pedagogical evaluation powered by Gemini."
    )

    with st.sidebar:
        st.header("Configuration")
        api_key = resolve_api_key()
        if api_key:
            st.success("Gemini API key configured.")
        else:
            st.warning("Enter your Gemini API key above or set GEMINI_API_KEY.")

        with st.expander("Model & Calibration Parameters", expanded=True):
            model_name = st.selectbox(
                "Gemini Model",
                options=["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.5-pro"],
                index=0,
            )
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.05,
                help="0.0 keeps grading deterministic and reduces optimistic score drift.",
            )
            top_p = st.slider(
                "Top-P",
                min_value=0.1,
                max_value=1.0,
                value=0.8,
                step=0.05,
            )
            top_k = st.slider(
                "Top-K",
                min_value=1,
                max_value=64,
                value=20,
                step=1,
            )
            thinking_level = st.selectbox(
                "Reasoning Depth (Thinking)",
                options=["MINIMAL", "LOW", "MEDIUM", "HIGH"],
                index=2,
                help="MEDIUM/HIGH lets the model weigh lighting, energy, and wrap-up gaps before rating.",
            )
            media_resolution = st.selectbox(
                "Video Frame Resolution",
                options=["MEDIA_RESOLUTION_LOW", "MEDIA_RESOLUTION_MEDIUM", "MEDIA_RESOLUTION_HIGH"],
                index=1,
                format_func=lambda v: v.replace("MEDIA_RESOLUTION_", "").title(),
                help="Medium captures face lighting and virtual background glitches; use Low for 60+ min videos.",
            )
            model_params = ModelParams(
                model_name=model_name,
                temperature=temperature,
                top_p=top_p,
                top_k=int(top_k),
                seed=42,
                thinking_level=thinking_level,
                media_resolution=media_resolution,
            )

        with st.expander("Rubric & Guardrails Reference"):
            st.markdown(
                "- **Excellent**: Warm rapport, individual check-ins, active participation, purposeful visuals, clear wrap-up.\n"
                "- **Good**: Clear structure & setup, minor energy or turn-taking gaps.\n"
                "- **Average**: Lukewarm delivery, uneven inclusion, lighting/background clarity issues.\n"
                "- **Poor**: Monologuing, skipped rapport, camera off, dead air, or chaotic screens.\n\n"
                "**Misleading Signals Checked:**\n"
                "1. Teacher word count != engagement\n"
                "2. Thinking wait-time vs. technical dead air\n"
                "3. Purposeful props/annotations vs. chaotic tab switching"
            )

        st.divider()
        st.markdown(
            "**Privacy Guarantee**\n\n"
            "Recordings are stored only in an ephemeral temp file during analysis "
            "and deleted from both local disk and Gemini File API immediately afterward."
        )

    tab_upload, tab_link = st.tabs(["📁 Upload Recording", "🔗 Paste Video Link"])

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Upload an online class recording (up to 500 MB)",
            type=["mp4", "mov", "webm", "mkv"],
            help="Supported formats: MP4, MOV, WEBM, MKV.",
        )
        if uploaded_file is not None:
            with st.expander("Preview Uploaded Recording", expanded=st.session_state.get("video_seek_seconds") is not None):
                st.video(uploaded_file, start_time=st.session_state.get("video_seek_seconds", 0))
        run_upload = st.button(
            "Assess Uploaded Recording",
            type="primary",
            disabled=uploaded_file is None,
            use_container_width=True,
        )

    with tab_link:
        video_url = st.text_input(
            "Paste a direct video URL (.mp4, .mov, .webm) or YouTube/public video URL",
            placeholder="https://example.com/class-recording.mp4",
        )
        run_link = st.button(
            "Assess Video Link",
            type="primary",
            disabled=not video_url.strip(),
            use_container_width=True,
        )

    if run_upload and uploaded_file is not None:
        if not api_key:
            st.error("Please provide a valid GEMINI_API_KEY in the environment or sidebar.")
            return
        try:
            tmp_path, mime_type = save_uploaded_to_temp(uploaded_file)
            st.session_state["assessment"] = analyze_video_file(
                api_key, tmp_path, mime_type, params=model_params
            )
            st.session_state["source_label"] = uploaded_file.name
            st.session_state["video_seek_seconds"] = 0
        except Exception as exc:
            st.error(f"Failed to process uploaded recording: {exc}")

    elif run_link and video_url.strip():
        if not api_key:
            st.error("Please provide a valid GEMINI_API_KEY in the environment or sidebar.")
            return
        try:
            with st.spinner("Downloading video from link..."):
                tmp_path, mime_type = download_url_to_temp(video_url.strip())
            st.session_state["assessment"] = analyze_video_file(
                api_key, tmp_path, mime_type, params=model_params
            )
            st.session_state["source_label"] = video_url.strip()
            st.session_state.pop("video_seek_seconds", None)
        except urllib.error.URLError as exc:
            st.error(f"Network error downloading direct video URL: {exc}")
        except Exception as exc:
            st.error(f"Failed to download or assess video link: {exc}")

    saved_assessment = st.session_state.get("assessment")
    if saved_assessment is not None:
        st.divider()
        render_assessment(
            saved_assessment,
            source_label=st.session_state.get("source_label", "Class Recording"),
            has_video_preview=uploaded_file is not None,
        )


if __name__ == "__main__":
    main()
