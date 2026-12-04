import base64
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

# 1. API Key Priority: (1) User custom key in Settings, (2) .env / os.getenv, (3) st.secrets
load_dotenv()

def get_active_api_key():
    custom_key = (st.session_state.get("custom_api_key") or "").strip()
    if custom_key:
        return custom_key
    env_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if env_key:
        return env_key
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        return str(secret_key).strip() if secret_key else None
    except Exception:
        return None

def get_gemini_client():
    active_key = get_active_api_key()
    if not active_key:
        return None
    cached = st.session_state.get("_gemini_client_cache")
    if cached and cached.get("key") == active_key:
        return cached["client"]
    new_client = genai.Client(api_key=active_key, http_options={"api_version": "v1beta"})
    st.session_state["_gemini_client_cache"] = {"key": active_key, "client": new_client}
    return new_client

# 2. Gemini client helper & resilient generate_content wrapper
api_key = get_active_api_key()
client = get_gemini_client()

def _is_server_unavailable_error(exc):
    if isinstance(exc, genai_errors.ServerError):
        return True
    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "")).upper()
    msg = str(exc).upper()
    return code == 503 or "503" in msg or "UNAVAILABLE" in msg or "UNAVAILABLE" in status

def _format_short_error(exc, max_len=280):
    detail = " ".join(str(exc).split())
    if len(detail) > max_len:
        detail = detail[: max_len - 1].rstrip() + "…"
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__

def safe_generate_content(
    contents,
    config=None,
    model="gemini-2.5-flash",
    fallback_model="gemini-2.5-flash-lite",
    max_retries=2,
    retry_delay=2,
):
    """Call Gemini generate_content with 503/ServerError retries and lite-model fallback."""
    active_client = get_gemini_client()
    if active_client is None:
        st.warning(
            "⚠️ `GEMINI_API_KEY` nahi mili. Kripya `⚙️ Settings` mein apni custom key daalein, "
            "ya `.env` / Streamlit Secrets mein `GEMINI_API_KEY` configure karein."
        )
        return None

    def _call(target_model):
        kwargs = {"model": target_model, "contents": contents}
        if config is not None:
            kwargs["config"] = config
        return active_client.models.generate_content(**kwargs)

    for attempt in range(max_retries + 1):
        try:
            return _call(model)
        except Exception as exc:
            if _is_server_unavailable_error(exc):
                if attempt < max_retries:
                    time.sleep(retry_delay)
                    continue
                # Primary model busy after retries -> fall back to lite model
                try:
                    return _call(fallback_model)
                except Exception as fallback_exc:
                    err_info = _format_short_error(fallback_exc)
                    if _is_server_unavailable_error(fallback_exc):
                        st.warning(
                            "⚠️ AI server abhi thoda busy hai (503 Unavailable). "
                            "Primary aur backup dono models overload hain — kripya kuch seconds baad dobara try karein.\n\n"
                            f"`{err_info}`"
                        )
                    else:
                        st.warning(
                            "⚠️ AI response generate karte waqt ek error aaya. "
                            "Kripya thodi der baad dobara try karein.\n\n"
                            f"`{err_info}`"
                        )
                    return None
            err_info = _format_short_error(exc)
            st.warning(
                "⚠️ AI request complete nahi ho paayi. Kripya apna prompt, rate limit, ya API key check karein.\n\n"
                f"`{err_info}`"
            )
            return None
    return None

# 3. Page setup (Minimalist SaaS Dark Portal — No Sidebar)
LOGO_FILE = "logo.jpeg"
LOGO_PATH = Path(__file__).resolve().parent / LOGO_FILE


@st.cache_data(show_spinner=False)
def get_logo_data_uri() -> str:
    if not LOGO_PATH.exists():
        return ""
    encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


st.set_page_config(
    page_title="AnalyticsSathi",
    page_icon=LOGO_FILE,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Minimalist SaaS Dark Portal CSS (#0b1120 Navy, #131b2e Slate Cards, #3b82f6 Royal Blue)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-canvas: #0b1120;
        --bg-card: #131b2e;
        --bg-card-hover: #172138;
        --bg-input: #0e1628;
        --border-subtle: #1e293b;
        --border-hover: #334155;
        --accent-primary: #3b82f6;
        --accent-hover: #2563eb;
        --accent-soft: rgba(59, 130, 246, 0.14);
        --text-heading: #f8fafc;
        --text-sub: #94a3b8;
        --text-muted: #64748b;
    }

    @keyframes micPulseRed {
        0%, 100% {
            box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.55), 0 0 18px rgba(239, 68, 68, 0.45);
        }
        50% {
            box-shadow: 0 0 0 6px rgba(239, 68, 68, 0), 0 0 26px rgba(239, 68, 68, 0.78);
        }
    }

    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(8px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* 1. Hide Default Streamlit Header, Footer, Menu & Sidebar */
    #MainMenu,
    footer,
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stAppDeployButton"],
    .stDeployButton,
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="stSidebar"],
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stExpandSidebarButton"] {
        display: none !important;
        visibility: hidden !important;
    }

    /* 2. Base Canvas & Centered 1100px Portal Container */
    html, body, .stApp {
        background-color: var(--bg-canvas) !important;
        color: var(--text-heading) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        -webkit-font-smoothing: antialiased;
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background-color: var(--bg-canvas) !important;
    }

    .stApp [data-testid="stMainBlockContainer"],
    .stApp .main .block-container {
        max-width: 1100px !important;
        width: 100% !important;
        margin: 0 auto !important;
        padding: 2rem 24px 7.5rem 24px !important;
        box-sizing: border-box !important;
    }

    h1, h2, h3, h4 {
        color: var(--text-heading) !important;
        letter-spacing: -0.02em;
    }

    p, li, label, span {
        color: var(--text-heading);
    }

    /* 3. Top Portal Header Bar */
    .portal-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: var(--accent-primary) !important;
        margin: 0 0 0.3rem 0;
        line-height: 1.2;
    }

    .portal-title-row {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin: 0 0 0.4rem 0;
    }

    .portal-logo {
        width: 45px;
        height: 45px;
        border-radius: 50%;
        object-fit: cover;
        flex-shrink: 0;
        display: block;
    }

    .portal-title {
        font-size: clamp(1.75rem, 3.2vw, 2.25rem);
        font-weight: 700;
        color: var(--text-heading) !important;
        letter-spacing: -0.035em;
        line-height: 1.15;
        margin: 0;
    }

    .portal-subtitle {
        font-size: 0.94rem;
        color: var(--text-sub) !important;
        line-height: 1.5;
        margin: 0 0 0.9rem 0;
        max-width: 640px;
    }

    .portal-badges-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.5rem;
    }

    .portal-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.28rem 0.7rem;
        border-radius: 9999px;
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        color: var(--text-sub) !important;
        font-size: 0.76rem;
        font-weight: 500;
        white-space: nowrap;
        line-height: 1.25;
    }

    .portal-badge-accent {
        background: var(--accent-soft);
        border-color: rgba(59, 130, 246, 0.35);
        color: #93c5fd !important;
        font-weight: 600;
    }

    .portal-badge-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: var(--accent-primary);
        display: inline-block;
    }

    /* Header Action Buttons (New Chat & Settings Popover) — Scoped to .st-key-header_actions */
    .st-key-header_actions [data-testid="stHorizontalBlock"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        align-items: center !important;
        justify-content: flex-end !important;
        gap: 0.6rem !important;
    }

    .st-key-header_actions [data-testid="stHorizontalBlock"] > div {
        flex: 0 0 auto !important;
        width: auto !important;
        min-width: fit-content !important;
    }

    .st-key-header_actions button,
    [data-testid="stPopover"] > button {
        min-height: 38px !important;
        height: 38px !important;
        padding: 0.42rem 0.95rem !important;
        border-radius: 10px !important;
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        white-space: nowrap !important;
    }

    /* 4. Horizontal Navigation Tabs (Clean Royal Blue Underline) — Scoped to .st-key-nav_tabs_bar */
    .st-key-nav_tabs_bar {
        gap: 0 !important;
        margin-top: 1.1rem !important;
        margin-bottom: 1.4rem !important;
    }

    .st-key-nav_tabs_bar [data-testid="stHorizontalBlock"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        align-items: flex-end !important;
        gap: 0.25rem !important;
        border-bottom: 1px solid var(--border-subtle) !important;
        padding-bottom: 0 !important;
        overflow-x: auto !important;
        scrollbar-width: none !important;
    }

    .st-key-nav_tabs_bar [data-testid="stHorizontalBlock"]::-webkit-scrollbar {
        display: none;
    }

    .st-key-nav_tabs_bar [data-testid="stHorizontalBlock"] > div {
        flex: 0 0 auto !important;
        width: auto !important;
        min-width: fit-content !important;
    }

    .st-key-nav_tabs_bar [data-testid="stHorizontalBlock"] > div:last-child {
        flex: 1 1 auto !important;
        min-width: 0 !important;
    }

    .stApp .st-key-nav_tabs_bar [data-testid="stButton"] button {
        background: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 8px 8px 0 0 !important;
        color: var(--text-sub) !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
        padding: 0.55rem 1.05rem 0.7rem 1.05rem !important;
        min-height: 38px !important;
        height: auto !important;
        box-shadow: none !important;
        white-space: nowrap !important;
        margin-bottom: -1px !important;
        transition: color 0.18s ease, background-color 0.18s ease, border-color 0.18s ease !important;
    }

    .stApp .st-key-nav_tabs_bar [data-testid="stButton"] button p {
        color: inherit !important;
        font-size: 0.9rem !important;
        white-space: nowrap !important;
    }

    .stApp .st-key-nav_tabs_bar [data-testid="stButton"] button:hover:not(:disabled) {
        background: rgba(59, 130, 246, 0.06) !important;
        color: var(--text-heading) !important;
        border-bottom-color: rgba(59, 130, 246, 0.45) !important;
        box-shadow: none !important;
    }

    .stApp .st-key-nav_tabs_bar [data-testid="stButton"] button[kind="primary"],
    .stApp .st-key-nav_tabs_bar [data-testid="stButton"] button[data-testid="stBaseButton-primary"],
    .stApp .st-key-nav_tabs_bar [data-testid="stButton"] button[data-testid="baseButton-primary"] {
        background: transparent !important;
        border: none !important;
        border-bottom: 2px solid var(--accent-primary) !important;
        color: var(--text-heading) !important;
        font-weight: 600 !important;
        box-shadow: none !important;
    }

    .stApp .st-key-nav_tabs_bar [data-testid="stButton"] button[kind="primary"]:hover:not(:disabled),
    .stApp .st-key-nav_tabs_bar [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
    .stApp .st-key-nav_tabs_bar [data-testid="stButton"] button[data-testid="baseButton-primary"]:hover:not(:disabled) {
        background: rgba(59, 130, 246, 0.08) !important;
        border-bottom-color: var(--accent-primary) !important;
        box-shadow: none !important;
    }

    /* 5. Global Buttons & Royal Blue Primary Accent */
    .stApp [data-testid="stButton"] button,
    .stApp [data-testid="stDownloadButton"] button,
    .stApp [data-testid="stPopover"] > button {
        background: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        color: var(--text-heading) !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    }

    .stApp [data-testid="stButton"] button p,
    .stApp [data-testid="stDownloadButton"] button p,
    .stApp [data-testid="stPopover"] > button p {
        color: inherit !important;
    }

    .stApp [data-testid="stButton"] button:hover:not(:disabled),
    .stApp [data-testid="stDownloadButton"] button:hover:not(:disabled),
    .stApp [data-testid="stPopover"] > button:hover:not(:disabled) {
        background: var(--bg-card-hover) !important;
        border-color: var(--border-hover) !important;
    }

    .stApp [data-testid="stButton"] button[kind="primary"],
    .stApp [data-testid="stButton"] button[data-testid="stBaseButton-primary"],
    .stApp [data-testid="stButton"] button[data-testid="baseButton-primary"] {
        background: var(--accent-primary) !important;
        border: 1px solid var(--accent-primary) !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 12px rgba(59, 130, 246, 0.28) !important;
    }

    .stApp [data-testid="stButton"] button[kind="primary"]:hover:not(:disabled),
    .stApp [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
    .stApp [data-testid="stButton"] button[data-testid="baseButton-primary"]:hover:not(:disabled) {
        background: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
        box-shadow: 0 4px 18px rgba(37, 99, 235, 0.42) !important;
    }

    [data-testid="stButton"] button:disabled {
        opacity: 0.45 !important;
        cursor: not-allowed !important;
    }

    /* 6. Portal Card Containers (#131b2e, 1px solid #1e293b, 12px radius) */
    [data-testid="stVerticalBlockBorderWrapper"],
    [class*="st-key-portal_card_"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        padding: 1.35rem 1.4rem !important;
        box-shadow: 0 6px 24px rgba(0, 0, 0, 0.25) !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] > div {
        background: transparent !important;
    }

    .st-key-data_workflow_grid [data-testid="stHorizontalBlock"] {
        align-items: stretch !important;
    }

    .card-header-eyebrow {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--accent-primary) !important;
        margin: 0 0 0.25rem 0;
    }

    .card-header-title {
        font-size: 1.08rem;
        font-weight: 600;
        color: var(--text-heading) !important;
        margin: 0 0 0.25rem 0;
        line-height: 1.3;
    }

    .card-header-sub {
        font-size: 0.84rem;
        color: var(--text-sub) !important;
        margin: 0 0 1rem 0;
        line-height: 1.45;
    }

    .portal-section-label {
        display: block;
        margin: 0.9rem 0 0.45rem 0;
        font-size: 0.73rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-sub) !important;
    }

    /* Popover Surface */
    [data-testid="stPopoverBody"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        color: var(--text-heading) !important;
        min-width: 320px !important;
        max-width: 92vw !important;
    }

    /* 7. Inputs, Selectbox, Radio, Toggles & File Uploader */
    [data-baseweb="select"] > div {
        background-color: var(--bg-input) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px !important;
        color: var(--text-heading) !important;
        font-size: 0.85rem !important;
        transition: border-color 0.2s ease;
    }

    [data-baseweb="select"] > div:hover,
    [data-baseweb="select"] > div:focus-within {
        border-color: var(--accent-primary) !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    ul[role="listbox"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px !important;
    }

    ul[role="listbox"] li {
        color: var(--text-heading) !important;
        font-size: 0.85rem !important;
    }

    ul[role="listbox"] li:hover {
        background-color: var(--accent-soft) !important;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea {
        background-color: var(--bg-input) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px !important;
        color: var(--text-heading) !important;
        font-size: 0.84rem !important;
    }

    [data-testid="stTextInput"] input:focus,
    [data-testid="stTextArea"] textarea:focus {
        border-color: var(--accent-primary) !important;
        box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.3) !important;
    }

    [data-testid="stRadio"] > div {
        gap: 0.4rem !important;
    }

    [data-testid="stRadio"] label {
        background: var(--bg-input) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 8px !important;
        padding: 0.3rem 0.6rem !important;
        margin-right: 0 !important;
        transition: all 0.18s ease !important;
    }

    [data-testid="stRadio"] label:has(input:checked) {
        background: var(--accent-soft) !important;
        border-color: rgba(59, 130, 246, 0.65) !important;
    }

    [data-testid="stRadio"] label p {
        font-size: 0.79rem !important;
        color: var(--text-heading) !important;
    }

    /* File Uploader */
    [data-testid="stFileUploaderDropzone"] {
        background: var(--bg-input) !important;
        border: 1px dashed var(--border-hover) !important;
        border-radius: 12px !important;
        padding: 0.9rem 1rem !important;
        transition: border-color 0.2s ease, background 0.2s ease !important;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        background: #10192d !important;
        border-color: var(--accent-primary) !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: var(--text-sub) !important;
        font-size: 0.78rem !important;
    }

    [data-testid="stFileUploader"] button {
        background: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        color: var(--text-heading) !important;
        border-radius: 8px !important;
        font-size: 0.78rem !important;
        padding: 0.28rem 0.7rem !important;
    }

    [data-testid="stFileUploader"] button:hover {
        border-color: var(--accent-primary) !important;
        color: #ffffff !important;
    }

    /* 8. Workflow Progress Bar */
    .step-progress-wrap {
        margin-top: 0.5rem;
        margin-bottom: 0.75rem;
        padding: 0.75rem 0.9rem;
        background: var(--bg-input);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
    }

    .step-progress-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.45rem;
    }

    .step-progress-label {
        font-size: 0.76rem;
        font-weight: 500;
        color: var(--text-sub);
    }

    .step-progress-count {
        font-size: 0.76rem;
        font-weight: 600;
        color: #60a5fa;
        font-family: 'JetBrains Mono', monospace;
    }

    .step-progress-track {
        width: 100%;
        height: 6px;
        background: #1e293b;
        border-radius: 9999px;
        overflow: hidden;
    }

    .step-progress-fill {
        height: 100%;
        background: linear-gradient(90deg, #2563eb, #3b82f6, #60a5fa);
        border-radius: 9999px;
        transition: width 0.3s cubic-bezier(0.16, 1, 0.3, 1);
    }

    /* 9. Metrics, KPIs, Health Score, Join Hints */
    .health-score-card,
    .sim-kpi-card {
        background: var(--bg-input);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: center;
        transition: border-color 0.2s ease;
    }

    .sim-kpi-card:hover {
        border-color: var(--border-hover);
    }

    .health-score-label,
    .sim-kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-sub);
        margin-bottom: 0.28rem;
    }

    .health-score-row {
        display: flex;
        align-items: baseline;
        flex-wrap: wrap;
        gap: 0.5rem;
    }

    .health-score-num {
        font-size: 1.4rem;
        font-weight: 700;
        line-height: 1.1;
    }

    .health-score-badge {
        font-size: 0.71rem;
        font-weight: 600;
        padding: 0.14rem 0.5rem;
        border-radius: 9999px;
    }

    .sim-kpi-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: var(--text-heading);
        letter-spacing: -0.02em;
        line-height: 1.2;
    }

    .sim-kpi-delta {
        display: inline-block;
        width: fit-content;
        margin-top: 0.35rem;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.14rem 0.5rem;
        border-radius: 9999px;
    }

    .join-hint-box {
        margin-top: 0.65rem;
        padding: 0.65rem 0.85rem;
        background: var(--accent-soft);
        border: 1px solid rgba(59, 130, 246, 0.32);
        border-radius: 10px;
    }

    .join-hint-title {
        font-size: 0.71rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #93c5fd;
        margin-bottom: 0.28rem;
    }

    .join-hint-item {
        font-size: 0.78rem;
        color: var(--text-sub);
        line-height: 1.45;
        margin-bottom: 0.12rem;
    }

    .join-hint-item code {
        color: var(--text-heading) !important;
        background: rgba(255, 255, 255, 0.08);
        padding: 0.06rem 0.3rem;
        border-radius: 4px;
        font-size: 0.74rem;
    }

    [data-testid="stMetric"] {
        background: var(--bg-input) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        padding: 0.85rem 1rem !important;
        transition: border-color 0.2s ease !important;
    }

    [data-testid="stMetric"]:hover {
        border-color: var(--border-hover) !important;
    }

    [data-testid="stMetricLabel"] p {
        color: var(--text-sub) !important;
        font-size: 0.72rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    [data-testid="stMetricValue"] {
        color: var(--text-heading) !important;
        font-weight: 700 !important;
        font-size: 1.38rem !important;
    }

    /* Expanders, Sub-Tabs, Dataframes, Code */
    [data-testid="stExpander"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        margin-bottom: 0.65rem !important;
    }

    [data-testid="stExpander"] summary {
        color: var(--text-heading) !important;
        font-size: 0.86rem !important;
        font-weight: 500 !important;
    }

    [data-baseweb="tab-list"] {
        border-bottom: 1px solid var(--border-subtle) !important;
        gap: 0.5rem !important;
    }

    [data-baseweb="tab"] {
        color: var(--text-sub) !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
    }

    [aria-selected="true"][data-baseweb="tab"] {
        color: var(--text-heading) !important;
        font-weight: 600 !important;
    }

    [data-baseweb="tab-highlight"] {
        background-color: var(--accent-primary) !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px !important;
        overflow: hidden;
    }

    [data-testid="stCode"],
    pre {
        background-color: #090e1a !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px !important;
        font-family: 'JetBrains Mono', monospace !important;
    }

    code {
        font-family: 'JetBrains Mono', monospace !important;
        color: #93c5fd !important;
    }

    /* Alerts */
    [data-testid="stAlert"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-left: 3px solid var(--accent-primary) !important;
        border-radius: 10px !important;
        padding: 0.7rem 0.9rem !important;
    }

    [data-testid="stAlert"] p {
        color: var(--text-heading) !important;
        font-size: 0.83rem !important;
    }

    /* Interview Viva Mode Pill */
    .viva-banner {
        display: flex;
        align-items: center;
        justify-content: flex-start;
        margin-bottom: 0.85rem;
        animation: fadeInUp 0.25s ease both;
    }

    .viva-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.34rem 0.9rem;
        border-radius: 9999px;
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #fcd34d;
        font-size: 0.78rem;
        font-weight: 600;
    }

    .viva-pill-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #ef4444;
        box-shadow: 0 0 8px rgba(239, 68, 68, 0.85);
        animation: micPulseRed 1.5s ease-in-out infinite;
    }

    /* 10. Workspace & Chat Empty-State Hero + 2x2 Quick-Action Cards */
    .workspace-welcome {
        text-align: center;
        padding: 1.5rem 1rem 1.35rem 1rem;
        animation: fadeInUp 0.35s cubic-bezier(0.16, 1, 0.3, 1) both;
    }

    .workspace-welcome-title {
        margin: 0 0 0.4rem 0;
        font-size: 1.38rem;
        font-weight: 700;
        color: var(--text-heading) !important;
    }

    .workspace-welcome-sub {
        margin: 0 auto;
        max-width: 520px;
        font-size: 0.9rem;
        color: var(--text-sub) !important;
        line-height: 1.55;
    }

    .st-key-quick_cards_grid [data-testid="stButton"] button {
        width: 100% !important;
        min-height: 92px !important;
        padding: 1.05rem 1.2rem !important;
        background: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        color: var(--text-heading) !important;
        text-align: left !important;
        display: flex !important;
        justify-content: flex-start !important;
        align-items: flex-start !important;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
        animation: fadeInUp 0.4s cubic-bezier(0.16, 1, 0.3, 1) both;
    }

    .st-key-quick_cards_grid [data-testid="stButton"] button > div,
    .st-key-quick_cards_grid [data-testid="stButton"] button [data-testid="stMarkdownContainer"] {
        width: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: flex-start !important;
        text-align: left !important;
        gap: 0.28rem !important;
    }

    .st-key-quick_cards_grid [data-testid="stButton"] button p {
        width: 100% !important;
        margin: 0 !important;
        text-align: left !important;
        line-height: 1.42 !important;
    }

    .st-key-quick_cards_grid [data-testid="stButton"] button p:first-child {
        font-size: 0.91rem !important;
        font-weight: 600 !important;
        color: var(--text-heading) !important;
    }

    .st-key-quick_cards_grid [data-testid="stButton"] button p:last-child {
        font-size: 0.8rem !important;
        font-weight: 400 !important;
        color: var(--text-sub) !important;
    }

    .st-key-quick_cards_grid [data-testid="stButton"] button:hover {
        background: var(--bg-card-hover) !important;
        border-color: var(--accent-primary) !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35), 0 0 0 1px rgba(59, 130, 246, 0.28) !important;
        transform: translateY(-2px) !important;
    }

    /* 11. Chat Bubbles & Edit Control */
    [data-testid="stChatMessage"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        padding: 1.05rem 1.25rem !important;
        margin-bottom: 0.85rem !important;
        animation: fadeInUp 0.25s cubic-bezier(0.16, 1, 0.3, 1) both !important;
        transition: border-color 0.2s ease !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #10182b !important;
        border-color: var(--border-subtle) !important;
    }

    [data-testid="stChatMessage"]:hover {
        border-color: var(--border-hover) !important;
    }

    [data-testid="stChatMessageAvatarCustom"],
    [data-testid="stChatMessageAvatarCustom"] img {
        border-radius: 50% !important;
        object-fit: cover !important;
    }

    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li {
        color: var(--text-heading) !important;
        font-size: 0.94rem !important;
        line-height: 1.65 !important;
    }

    [data-testid="stChatMessage"] strong {
        color: #ffffff !important;
    }

    [data-testid="stChatMessage"] [data-testid="stExpander"],
    [data-testid="stChatMessage"] [data-testid="stDataFrame"] {
        margin-top: 0.35rem !important;
        margin-bottom: 0.7rem !important;
    }

    /* Minimal Edit (✎) button inside user chat bubbles */
    [data-testid="stChatMessage"] [data-testid="stHorizontalBlock"]:has(> div:nth-child(2):last-child) {
        align-items: flex-start !important;
        gap: 0.5rem !important;
    }

    [data-testid="stChatMessage"] [data-testid="stHorizontalBlock"]:has(> div:nth-child(2):last-child) > div:last-child {
        display: flex !important;
        justify-content: flex-end !important;
        align-items: center !important;
        min-width: 32px !important;
        flex: 0 0 auto !important;
    }

    [data-testid="stChatMessage"] [data-testid="stHorizontalBlock"]:has(> div:nth-child(2):last-child) > div:last-child button {
        width: 28px !important;
        height: 28px !important;
        min-width: 28px !important;
        min-height: 28px !important;
        padding: 0 !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        border-radius: 7px !important;
        color: var(--text-sub) !important;
        opacity: 0.65 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
    }

    [data-testid="stChatMessage"] [data-testid="stHorizontalBlock"]:has(> div:nth-child(2):last-child) > div:last-child button:hover {
        opacity: 1 !important;
        background: rgba(59, 130, 246, 0.14) !important;
        color: var(--text-heading) !important;
    }

    /* 12. Floating Centered Chat Input & Anchored Mic Button (max-width: 1100px) */
    .stApp [data-testid="stBottom"] {
        background: linear-gradient(to top, #0b1120 75%, rgba(11, 17, 32, 0)) !important;
        padding: 0 !important;
        margin: 0 !important;
    }

    .stApp [data-testid="stBottom"] > div,
    .stApp [data-testid="stBottomBlockContainer"] {
        background: transparent !important;
        max-width: 1100px !important;
        width: 100% !important;
        margin: 0 auto !important;
        padding: 0 24px 18px 24px !important;
        box-sizing: border-box !important;
    }

    .stApp [data-testid="stBottom"] > div > div {
        max-width: 100% !important;
        width: 100% !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    .stApp [data-testid="stChatInput"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 14px !important;
        width: 100% !important;
        min-height: 52px !important;
        padding: 7px 8px 7px 16px !important;
        box-sizing: border-box !important;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.48) !important;
        display: flex !important;
        align-items: center !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
    }

    .stApp [data-testid="stChatInput"] > div {
        width: 100% !important;
        min-height: 36px !important;
        padding: 0 !important;
        margin: 0 !important;
        border: none !important;
        background: transparent !important;
        display: flex !important;
        align-items: center !important;
    }

    .stApp [data-testid="stChatInput"] > div > div:last-child {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        align-self: flex-end !important;
        padding: 0 !important;
        margin: 0 !important;
        height: 36px !important;
    }

    .stApp [data-testid="stChatInput"]:focus-within {
        border-color: var(--accent-primary) !important;
        box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.35), 0 12px 32px rgba(0, 0, 0, 0.58) !important;
    }

    .stApp [data-testid="stChatInput"] textarea {
        color: var(--text-heading) !important;
        font-size: 0.93rem !important;
        min-height: 36px !important;
        line-height: 22px !important;
        padding-top: 7px !important;
        padding-bottom: 7px !important;
        padding-right: 62px !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--text-sub) !important;
    }

    .stApp [data-testid="stChatInputSubmitButton"] {
        width: 36px !important;
        height: 36px !important;
        min-width: 36px !important;
        min-height: 36px !important;
        max-width: 36px !important;
        max-height: 36px !important;
        background: var(--accent-primary) !important;
        color: #ffffff !important;
        border-radius: 50% !important;
        padding: 0 !important;
        margin: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        align-self: center !important;
        transition: background-color 0.2s ease, transform 0.15s ease !important;
    }

    .stApp [data-testid="stChatInputSubmitButton"]:hover {
        background: var(--accent-hover) !important;
        transform: scale(1.04);
    }

    /* Voice Input: 36x36 Circular Mic Anchored Inside Centered Chat Input Bar */
    .stApp [data-testid="stAudioInput"] {
        position: fixed !important;
        bottom: 26px !important;
        right: max(84px, calc(50vw - 550px + 84px)) !important;
        left: auto !important;
        width: 36px !important;
        min-width: 36px !important;
        max-width: 36px !important;
        height: 36px !important;
        min-height: 36px !important;
        max-height: 36px !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: visible !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        z-index: 99999 !important;
    }

    .stApp [data-testid="stAudioInput"] > label {
        display: none !important;
    }

    .stApp [data-testid="stAudioInput"] div {
        width: 36px !important;
        min-width: 36px !important;
        max-width: 36px !important;
        height: 36px !important;
        min-height: 36px !important;
        max-height: 36px !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        margin: 0 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        gap: 0 !important;
    }

    .stApp [data-testid="stAudioInput"] div:not(:has(button)),
    .stApp [data-testid="stAudioInput"] [data-testid="stAudioInputWaveformTimeCode"],
    .stApp [data-testid="stAudioInput"] canvas,
    .stApp [data-testid="stAudioInput"] span:not(:has(svg)) {
        display: none !important;
    }

    .stApp [data-testid="stAudioInput"] button {
        width: 36px !important;
        height: 36px !important;
        min-width: 36px !important;
        min-height: 36px !important;
        max-width: 36px !important;
        max-height: 36px !important;
        flex: 0 0 36px !important;
        box-sizing: border-box !important;
        border-radius: 50% !important;
        padding: 0 !important;
        margin: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        background: rgba(59, 130, 246, 0.1) !important;
        border: 1px solid var(--border-subtle) !important;
        color: #93c5fd !important;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    }

    .stApp [data-testid="stAudioInput"] button:hover {
        background: var(--accent-soft) !important;
        border-color: var(--accent-primary) !important;
        color: #ffffff !important;
        box-shadow: 0 0 12px rgba(59, 130, 246, 0.35) !important;
    }

    .stApp [data-testid="stAudioInput"] button svg {
        width: 17px !important;
        height: 17px !important;
        color: currentColor !important;
        fill: currentColor !important;
    }

    .stApp [data-testid="stAudioInput"]:has(button[aria-label*="Stop" i]) button,
    .stApp [data-testid="stAudioInput"]:has(button[title*="Stop" i]) button,
    .stApp [data-testid="stAudioInput"]:has([data-testid="stAudioInputStopButton"]) button,
    .stApp [data-testid="stAudioInput"]:has(button[aria-pressed="true"]) button {
        background: rgba(239, 68, 68, 0.22) !important;
        border: 1px solid #ef4444 !important;
        color: #ef4444 !important;
        animation: micPulseRed 1.4s ease-in-out infinite !important;
    }

    /* 13. Responsive Mobile & Tablet Adjustments */
    @media (max-width: 768px) {
        .stApp [data-testid="stMainBlockContainer"],
        .stApp .main .block-container {
            padding: 1.25rem 14px 7.5rem 14px !important;
        }

        .st-key-portal_header_row > [data-testid="stHorizontalBlock"],
        .st-key-data_workflow_grid > [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            gap: 1rem !important;
        }

        .st-key-portal_header_row > [data-testid="stHorizontalBlock"] > div,
        .st-key-data_workflow_grid > [data-testid="stHorizontalBlock"] > div {
            width: 100% !important;
            flex: 1 1 100% !important;
        }

        .st-key-header_actions [data-testid="stHorizontalBlock"] {
            justify-content: flex-start !important;
            margin-top: 0.25rem !important;
        }

        [data-testid="stVerticalBlockBorderWrapper"],
        [class*="st-key-portal_card_"] {
            padding: 1.05rem 1rem !important;
        }

        .stApp [data-testid="stBottom"] > div,
        .stApp [data-testid="stBottomBlockContainer"] {
            padding: 0 14px 14px 14px !important;
        }

        .stApp [data-testid="stAudioInput"] {
            right: 74px !important;
            bottom: 22px !important;
        }
    }

    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }
    ::-webkit-scrollbar-track {
        background: var(--bg-canvas);
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(148, 163, 184, 0.22);
        border-radius: 9999px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(59, 130, 246, 0.6);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# 12-Step Data Analytics Checklist
WORKFLOW_STEPS = [
    "1. Business Context & Goal",
    "2. Data Inspection (First Look)",
    "3. Problem Framing",
    "4. Tool Selection",
    "5. Data Cleaning",
    "6. Feature Creation",
    "7. Exploratory Data Analysis (EDA)",
    "8. Visualization & Charts",
    "9. Key Insights",
    "10. Business Recommendations",
    "11. Documentation (README)",
    "12. Presentation & Portfolio Summary",
]

# Helper function: Result table se automatic Plotly chart banana
def create_auto_chart(df):
    if df is None or df.empty or len(df) < 2 or len(df) > 50 or len(df.columns) < 2:
        return None

    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols]

    if not num_cols or not cat_cols:
        return None

    x_col = cat_cols[0]
    y_col = num_cols[0]

    if any(word in x_col.lower() for word in ["date", "month", "year", "time", "day"]):
        fig = px.line(
            df, x=x_col, y=y_col, markers=True,
            title=f"{y_col} over {x_col}", template="plotly_dark",
            color_discrete_sequence=["#3b82f6"],
        )
    else:
        fig = px.bar(
            df, x=x_col, y=y_col,
            title=f"{y_col} by {x_col}", template="plotly_dark",
            color_discrete_sequence=["#3b82f6"],
        )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19, 27, 46, 0.65)",
        font=dict(color="#f8fafc", family="Inter, sans-serif"),
        title_font=dict(size=15, color="#f8fafc"),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.1)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.1)"),
        margin=dict(l=20, r=20, t=48, b=20),
    )
    return fig

# 4. DuckDB connection aur memory (session_state) setup
CHAT_HISTORY_FILE = Path(__file__).resolve().parent / "chat_history.json"

def load_chat_history():
    if not CHAT_HISTORY_FILE.exists():
        return {}
    try:
        raw = json.loads(CHAT_HISTORY_FILE.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        loaded = {}
        for cid, sess in raw.items():
            if not isinstance(sess, dict):
                continue
            msgs = []
            for m in sess.get("messages", []):
                if isinstance(m, dict) and "role" in m and "content" in m:
                    entry = {"role": m["role"], "content": m["content"]}
                    if m.get("sql"):
                        entry["sql"] = m["sql"]
                    msgs.append(entry)
            loaded[cid] = {
                "id": sess.get("id", cid),
                "title": sess.get("title", "Saved Chat"),
                "messages": msgs,
            }
        return loaded
    except Exception:
        return {}

def save_chat_history(chat_sessions):
    serializable = {}
    for cid, sess in chat_sessions.items():
        clean_msgs = []
        for m in sess.get("messages", []):
            entry = {
                "role": m.get("role", "user"),
                "content": m["content"] if m.get("content") is not None else "",
            }
            if m.get("sql"):
                entry["sql"] = m["sql"]
            clean_msgs.append(entry)
        serializable[cid] = {
            "id": sess.get("id", cid),
            "title": sess.get("title", "Saved Chat"),
            "messages": clean_msgs,
        }
    try:
        CHAT_HISTORY_FILE.write_text(
            json.dumps(serializable, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass

if "con" not in st.session_state:
    st.session_state.con = duckdb.connect(database=":memory:")
if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = load_chat_history()
if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False
if "data_context" not in st.session_state:
    st.session_state.data_context = ""
if "last_audio_bytes" not in st.session_state:
    st.session_state.last_audio_bytes = None
if "voice_widget_key" not in st.session_state:
    st.session_state.voice_widget_key = 0
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "interview_viva_mode" not in st.session_state:
    st.session_state.interview_viva_mode = False
if "viva_question_count" not in st.session_state:
    st.session_state.viva_question_count = 0
if "viva_active_prev" not in st.session_state:
    st.session_state.viva_active_prev = False
if "portfolio_pack" not in st.session_state:
    st.session_state.portfolio_pack = None
if "coaching_mode" not in st.session_state:
    st.session_state.coaching_mode = "⚡ Direct Mode"
if "audience_view" not in st.session_state:
    st.session_state.audience_view = "💻 Analyst View"
if "preferred_language" not in st.session_state:
    st.session_state.preferred_language = "Auto"
if "custom_api_key" not in st.session_state:
    st.session_state.custom_api_key = ""
if "what_if_simulator_mode" not in st.session_state:
    st.session_state.what_if_simulator_mode = False
if "anomaly_radar_mode" not in st.session_state:
    st.session_state.anomaly_radar_mode = False
if "sim_volume_pct" not in st.session_state:
    st.session_state.sim_volume_pct = 0
if "sim_price_pct" not in st.session_state:
    st.session_state.sim_price_pct = 0
if "loaded_tables" not in st.session_state:
    st.session_state.loaded_tables = {}
if "last_files_sig" not in st.session_state:
    st.session_state.last_files_sig = []
if "active_table_name" not in st.session_state:
    st.session_state.active_table_name = None
if "join_hints" not in st.session_state:
    st.session_state.join_hints = []
if "renaming_chat_id" not in st.session_state:
    st.session_state.renaming_chat_id = None
if "editing_msg_idx" not in st.session_state:
    st.session_state.editing_msg_idx = None
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Workspace & Chat"
if "workflow_step" not in st.session_state:
    st.session_state.workflow_step = WORKFLOW_STEPS[6]  # Default: Step 7 (EDA)
if "uploader_active_with_files" not in st.session_state:
    st.session_state.uploader_active_with_files = False

def sanitize_table_name(filename, used_names):
    stem = os.path.splitext(filename)[0].lower()
    cleaned = re.sub(r"[^a-z0-9_]+", "_", stem).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}" if cleaned else "table_data"
    candidate = cleaned
    suffix = 2
    while candidate in used_names:
        candidate = f"{cleaned}_{suffix}"
        suffix += 1
    used_names.add(candidate)
    return candidate

def detect_join_keys(loaded_tables):
    if len(loaded_tables) < 2:
        return []
    col_map = {}
    for tname, info in loaded_tables.items():
        for col in info["columns"]:
            norm = col.strip().lower()
            col_map.setdefault(norm, []).append((tname, col))

    candidates = []
    for norm, occurrences in col_map.items():
        unique_tables = []
        for tname, _ in occurrences:
            if tname not in unique_tables:
                unique_tables.append(tname)
        if len(unique_tables) >= 2:
            is_key_like = (
                norm == "id"
                or norm.endswith("_id")
                or norm.endswith("id")
                or any(k in norm for k in ["key", "code", "sku", "email", "user", "customer", "order", "item", "product"])
            )
            display_col = occurrences[0][1]
            candidates.append((not is_key_like, -len(unique_tables), norm, display_col, unique_tables))

    candidates.sort()
    return [(item[3], item[4]) for item in candidates[:6]]

def build_multi_table_context(loaded_tables, active_table, join_hints):
    sections = [
        f"Loaded SQL Tables in DuckDB ({len(loaded_tables)}): {', '.join(loaded_tables.keys())}",
        f"Primary Active Table: `{active_table}`",
    ]
    if join_hints:
        hints_str = "; ".join(f"`{col}` ({' ↔ '.join(tbls)})" for col, tbls in join_hints)
        sections.append(f"Detected Common Join Keys: {hints_str}")

    for tname, info in loaded_tables.items():
        sections.append(info["context"])
    return "\n\n" + ("\n" + "=" * 48 + "\n\n").join(sections)

def sync_active_table_state(active_table):
    info = st.session_state.loaded_tables.get(active_table)
    if not info:
        return
    st.session_state.last_file = info["filename"]
    st.session_state.row_count = info["row_count"]
    st.session_state.duplicate_count = info["duplicate_count"]
    st.session_state.health_df = info["health_df"]
    st.session_state.preview_df = info["preview_df"]
    st.session_state.health_score = info["health_score"]
    st.session_state.overall_missing_pct = info["overall_missing_pct"]
    st.session_state.duplicate_pct = info["duplicate_pct"]
    st.session_state.empty_cols_dropped = info["empty_cols_dropped"]
    st.session_state.cleaned_csv_bytes = info["cleaned_csv_bytes"]
    st.session_state.raw_df = info["raw_df"]
    st.session_state.data_loaded = True
    if "data" not in st.session_state.loaded_tables:
        try:
            st.session_state.con.execute(f'CREATE OR REPLACE VIEW data AS SELECT * FROM "{active_table}"')
        except Exception:
            pass
    st.session_state.data_context = build_multi_table_context(
        st.session_state.loaded_tables,
        active_table,
        st.session_state.join_hints,
    )

def clear_loaded_data():
    st.session_state.con = duckdb.connect(database=":memory:")
    st.session_state.loaded_tables = {}
    st.session_state.last_files_sig = []
    st.session_state.active_table_name = None
    st.session_state.join_hints = []
    st.session_state.data_loaded = False
    st.session_state.data_context = ""
    st.session_state.portfolio_pack = None
    st.session_state.uploader_active_with_files = False
    st.session_state.what_if_simulator_mode = False
    st.session_state.anomaly_radar_mode = False

def render_html(html: str):
    """Render multi-line HTML cleanly without leading spaces so Markdown never turns tags into code blocks."""
    cleaned = "\n".join(line.lstrip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)

def set_active_tab(tab_name):
    st.session_state.active_tab = tab_name

def reset_simulation():
    st.session_state.sim_volume_pct = 0
    st.session_state.sim_price_pct = 0

def format_sim_number(val):
    if abs(val) >= 1 and float(val).is_integer():
        return f"{val:,.0f}"
    return f"{val:,.2f}"

def queue_quick_prompt(text):
    st.session_state.pending_prompt = text

def make_chat_title(text, max_len=32):
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= max_len:
        return cleaned or "New Chat"
    return cleaned[: max_len - 1].rstrip() + "…"

def ensure_chat_session(seed_title):
    if (
        st.session_state.current_chat_id is None
        or st.session_state.current_chat_id not in st.session_state.chat_sessions
    ):
        new_cid = uuid.uuid4().hex[:8]
        st.session_state.current_chat_id = new_cid
        st.session_state.chat_sessions[new_cid] = {
            "id": new_cid,
            "title": make_chat_title(seed_title),
            "messages": st.session_state.messages,
        }

def build_analysis_summary(messages):
    if not messages:
        return "Abhi tak is chat mein koi SQL query ya analysis run nahi hua hai."
    parts = []
    for idx, msg in enumerate(messages[-12:], start=1):
        role = msg.get("role", "user").upper()
        content = (msg.get("content") or "").strip()
        sql = msg.get("sql")
        df = msg.get("df")
        entry = [f"[{idx}] {role}: {content[:600]}"]
        if sql:
            entry.append(f"SQL:\n{sql}")
        if df is not None and not df.empty:
            entry.append(f"Result Sample ({len(df)} rows):\n{df.head(8).to_string(index=False)}")
        parts.append("\n".join(entry))
    return "\n\n---\n\n".join(parts)

def build_viva_transcript(messages):
    if not messages:
        return "No prior conversation yet."
    lines = []
    for msg in messages[-10:]:
        role = "Hiring Manager" if msg.get("role") == "assistant" else "Candidate"
        text = (msg.get("content") or "").strip()
        if msg.get("sql"):
            text = f"[Ran SQL: {msg['sql']}]\n{text}"
        lines.append(f"{role}: {text[:700]}")
    return "\n\n".join(lines)

def parse_portfolio_pack(raw_text):
    def _extract(tag):
        match = re.search(rf"==={tag}_START===\s*(.*?)\s*==={tag}_END===", raw_text, re.DOTALL)
        return match.group(1).strip() if match else ""

    readme = _extract("README")
    resume = _extract("RESUME")
    script = _extract("SCRIPT")
    if not (readme or resume or script):
        readme = raw_text.strip()
        resume = "Could not separate resume bullets cleanly; please inspect the README tab or regenerate."
        script = "Could not separate video script cleanly; please inspect the README tab or regenerate."
    return {"readme": readme, "resume": resume, "script": script}

def start_new_chat():
    st.session_state.current_chat_id = None
    st.session_state.messages = []
    st.session_state.pending_prompt = None
    st.session_state.renaming_chat_id = None
    st.session_state.editing_msg_idx = None
    st.session_state.viva_question_count = 0
    st.session_state.active_tab = "Workspace & Chat"
    if st.session_state.interview_viva_mode:
        st.session_state.viva_active_prev = False

def select_chat(chat_id):
    if chat_id in st.session_state.chat_sessions:
        st.session_state.current_chat_id = chat_id
        st.session_state.messages = st.session_state.chat_sessions[chat_id]["messages"]
        st.session_state.pending_prompt = None
        st.session_state.renaming_chat_id = None
        st.session_state.editing_msg_idx = None
        st.session_state.active_tab = "Workspace & Chat"

def start_rename_chat(chat_id):
    st.session_state.renaming_chat_id = chat_id

def save_chat_rename(chat_id):
    new_title = (st.session_state.get(f"rename_input_{chat_id}") or "").strip()
    if new_title and chat_id in st.session_state.chat_sessions:
        st.session_state.chat_sessions[chat_id]["title"] = new_title
        save_chat_history(st.session_state.chat_sessions)
    st.session_state.renaming_chat_id = None

def cancel_chat_rename():
    st.session_state.renaming_chat_id = None

def delete_chat(chat_id):
    st.session_state.chat_sessions.pop(chat_id, None)
    save_chat_history(st.session_state.chat_sessions)
    if st.session_state.renaming_chat_id == chat_id:
        st.session_state.renaming_chat_id = None
    if st.session_state.current_chat_id == chat_id:
        st.session_state.current_chat_id = None
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.session_state.editing_msg_idx = None

def clear_all_chats():
    st.session_state.chat_sessions = {}
    st.session_state.current_chat_id = None
    st.session_state.messages = []
    st.session_state.pending_prompt = None
    st.session_state.renaming_chat_id = None
    st.session_state.editing_msg_idx = None
    st.session_state.viva_question_count = 0
    if CHAT_HISTORY_FILE.exists():
        try:
            CHAT_HISTORY_FILE.unlink()
        except Exception:
            save_chat_history({})

def start_edit_message(idx):
    st.session_state.editing_msg_idx = idx

def cancel_edit_message():
    st.session_state.editing_msg_idx = None

def save_and_resend_message(idx):
    cid = st.session_state.current_chat_id
    input_key = f"edit_msg_input_{cid}_{idx}"
    edited_text = (st.session_state.get(input_key) or "").strip()
    st.session_state.editing_msg_idx = None
    if not edited_text:
        return
    truncated = st.session_state.messages[:idx]
    st.session_state.messages = truncated
    if cid and cid in st.session_state.chat_sessions:
        st.session_state.chat_sessions[cid]["messages"] = truncated
        save_chat_history(st.session_state.chat_sessions)
    if st.session_state.interview_viva_mode:
        prior_assistant_turns = sum(1 for m in truncated if m.get("role") == "assistant")
        st.session_state.viva_question_count = min(max(prior_assistant_turns, 1), 5)
    st.session_state.pending_prompt = edited_text

# Resolve current workflow step cleanly for header badge & prompts
current_step = st.session_state.workflow_step
if current_step not in WORKFLOW_STEPS:
    current_step = WORKFLOW_STEPS[6]
    st.session_state.workflow_step = current_step
step_num = WORKFLOW_STEPS.index(current_step) + 1
step_pct = round((step_num / len(WORKFLOW_STEPS)) * 100)

# 5. Top Header Bar (Centered Portal)
with st.container(key="portal_header_row"):
    hdr_left, hdr_right = st.columns([0.68, 0.32], gap="medium")
    with hdr_left:
        dataset_pill_html = ""
        if st.session_state.data_loaded and st.session_state.get("active_table_name"):
            tbl_count = len(st.session_state.loaded_tables)
            tbl_label = (
                f"{st.session_state.active_table_name}"
                if tbl_count == 1
                else f"{st.session_state.active_table_name} (+{tbl_count - 1})"
            )
            dataset_pill_html = f'<span class="portal-badge">📊 {tbl_label}</span>'

        logo_uri = get_logo_data_uri()
        logo_img_html = (
            f'<img src="{logo_uri}" alt="AnalyticsSathi logo" class="portal-logo" />'
            if logo_uri
            else ""
        )

        render_html(
            f"""
            <div>
                <div class="portal-eyebrow">AI DATA ANALYTICS COPILOT</div>
                <div class="portal-title-row">
                    {logo_img_html}
                    <h1 class="portal-title">AnalyticsSathi</h1>
                </div>
                <p class="portal-subtitle">Upload datasets, run live DuckDB SQL, generate Plotly visualizations, and guide your 12-step analytics workflow.</p>
                <div class="portal-badges-row">
                    <span class="portal-badge portal-badge-accent"><span class="portal-badge-dot"></span>Gemini 2.5 Flash</span>
                    <span class="portal-badge">DuckDB Engine</span>
                    <span class="portal-badge">Step {step_num}/{len(WORKFLOW_STEPS)}</span>
                    {dataset_pill_html}
                </div>
            </div>
            """
        )

    with hdr_right:
        with st.container(key="header_actions"):
            act_col1, act_col2 = st.columns(2, gap="small")
            with act_col1:
                st.button(
                    "＋ New Chat",
                    key="new_chat_btn",
                    type="primary",
                    on_click=start_new_chat,
                )
            with act_col2:
                with st.popover("⚙️ Settings"):
                    st.markdown("**Copilot Configuration**")
                    st.text_input(
                        "🔑 Custom Gemini API Key (Optional)",
                        type="password",
                        key="custom_api_key",
                        placeholder="AIza...",
                        help="Optional: enter your own Gemini API key to override the default key if quota is exceeded.",
                    )
                    if (st.session_state.get("custom_api_key") or "").strip():
                        st.caption("✓ Using your custom API key")
                    elif get_active_api_key():
                        st.caption("✓ Using environment / secrets API key")
                    else:
                        st.caption("⚠️ No API key configured yet")

                    st.radio(
                        "Coaching Mode",
                        ["⚡ Direct Mode", "🧠 Mentor Mode"],
                        key="coaching_mode",
                        horizontal=True,
                    )
                    st.radio(
                        "Audience View",
                        ["💻 Analyst View", "👔 CEO View"],
                        key="audience_view",
                        horizontal=True,
                    )
                    st.selectbox(
                        "Preferred Language",
                        ["Auto", "Hinglish", "English", "Hindi"],
                        key="preferred_language",
                    )

                    st.divider()
                    st.markdown("**Saved Chats**")
                    if st.session_state.chat_sessions:
                        for sess in reversed(list(st.session_state.chat_sessions.values())):
                            cid = sess["id"]
                            is_active_chat = cid == st.session_state.current_chat_id
                            if st.session_state.renaming_chat_id == cid:
                                st.text_input(
                                    "Rename chat",
                                    value=sess["title"],
                                    key=f"rename_input_{cid}",
                                    label_visibility="collapsed",
                                )
                                r_c1, r_c2 = st.columns(2, gap="small")
                                with r_c1:
                                    st.button(
                                        "✓ Save",
                                        key=f"rename_save_{cid}",
                                        use_container_width=True,
                                        on_click=save_chat_rename,
                                        args=(cid,),
                                    )
                                with r_c2:
                                    st.button(
                                        "✕ Cancel",
                                        key=f"rename_cancel_{cid}",
                                        use_container_width=True,
                                        on_click=cancel_chat_rename,
                                    )
                            else:
                                c_sel, c_ren, c_del = st.columns([0.68, 0.16, 0.16], gap="small")
                                with c_sel:
                                    st.button(
                                        sess["title"],
                                        key=f"chat_select_{cid}",
                                        type="primary" if is_active_chat else "secondary",
                                        use_container_width=True,
                                        on_click=select_chat,
                                        args=(cid,),
                                    )
                                with c_ren:
                                    st.button(
                                        "✎",
                                        key=f"chat_rename_{cid}",
                                        help="Rename chat",
                                        use_container_width=True,
                                        on_click=start_rename_chat,
                                        args=(cid,),
                                    )
                                with c_del:
                                    st.button(
                                        "✕",
                                        key=f"chat_delete_{cid}",
                                        help="Delete chat",
                                        use_container_width=True,
                                        on_click=delete_chat,
                                        args=(cid,),
                                    )
                        st.button(
                            "✕ Clear All Saved Chats",
                            key="clear_all_chats_btn",
                            use_container_width=True,
                            on_click=clear_all_chats,
                        )
                    else:
                        st.caption("No saved chats yet.")

# 6. Horizontal Navigation Tabs (with clean Royal Blue active underline)
with st.container(key="nav_tabs_bar"):
    nav_col1, nav_col2, nav_col3, nav_spacer = st.columns([1.15, 1.05, 0.95, 2.5], gap="small")
    with nav_col1:
        st.button(
            "Workspace & Chat",
            key="nav_tab_workspace",
            type="primary" if st.session_state.active_tab == "Workspace & Chat" else "secondary",
            on_click=set_active_tab,
            args=("Workspace & Chat",),
        )
    with nav_col2:
        st.button(
            "Data & Workflow",
            key="nav_tab_data",
            type="primary" if st.session_state.active_tab == "Data & Workflow" else "secondary",
            on_click=set_active_tab,
            args=("Data & Workflow",),
        )
    with nav_col3:
        st.button(
            "Portfolio Pack",
            key="nav_tab_portfolio",
            type="primary" if st.session_state.active_tab == "Portfolio Pack" else "secondary",
            on_click=set_active_tab,
            args=("Portfolio Pack",),
        )

# Prevent accidental clearing of loaded DuckDB tables when navigating away from Data & Workflow
if st.session_state.active_tab != "Data & Workflow":
    st.session_state.uploader_active_with_files = False

# Sync Interview Viva Mode deactivation
if not st.session_state.interview_viva_mode and st.session_state.viva_active_prev:
    st.session_state.viva_active_prev = False
    st.session_state.viva_question_count = 0

just_started_viva = st.session_state.interview_viva_mode and not st.session_state.viva_active_prev


def run_viva_first_question(render_in_chat=True):
    st.session_state.viva_active_prev = True
    st.session_state.viva_question_count = 1
    dataset_info = (
        st.session_state.data_context
        if st.session_state.data_loaded
        else "No dataset uploaded yet (ask practical Data Analyst SQL, EDA, and business case questions)."
    )
    analysis_context = build_analysis_summary(st.session_state.messages)
    viva_start_instruction = (
        "You are a strict, realistic Senior Data Analyst Hiring Manager conducting a live technical & business viva (5 questions total). "
        "Speak naturally in crisp Hinglish/English like a real interviewer in India/global tech teams. "
        "Do NOT write SQL code blocks for the candidate; test THEIR thinking.\n\n"
        f"Loaded Dataset Info:\n{dataset_info}\n\n"
        f"Candidate's Analysis So Far:\n{analysis_context}"
    )

    def _invoke():
        with st.spinner("🎤 Hiring Manager Question 1/5 taiyaar kar rahe hain..."):
            viva_resp = safe_generate_content(
                contents=(
                    "Start the 5-question Data Analyst Viva now. Briefly greet the candidate in 1 crisp line and ask "
                    "**Question 1/5**: one tough, practical question grounded in the loaded dataset or their SQL/EDA analysis so far."
                ),
                config=types.GenerateContentConfig(
                    system_instruction=viva_start_instruction
                ),
            )
            if viva_resp is not None and getattr(viva_resp, "text", None):
                first_q = viva_resp.text
                if render_in_chat:
                    st.markdown(first_q)
                ensure_chat_session("🎤 Interview Viva Session")
                st.session_state.messages.append({"role": "assistant", "content": first_q})
                st.session_state.chat_sessions[st.session_state.current_chat_id]["messages"] = st.session_state.messages
                save_chat_history(st.session_state.chat_sessions)
                st.rerun()
            else:
                st.session_state.viva_question_count = 0

    if render_in_chat:
        with st.chat_message("assistant", avatar=LOGO_FILE):
            _invoke()
    else:
        _invoke()


# ==============================================================================
# TAB 1: WORKSPACE & CHAT
# ==============================================================================
if st.session_state.active_tab == "Workspace & Chat":
    if st.session_state.interview_viva_mode:
        display_q = min(max(st.session_state.viva_question_count, 1), 5)
        viva_badge_label = (
            "Interview Mode Active &bull; Viva Complete (5/5)"
            if st.session_state.viva_question_count > 5
            else f"Interview Mode Active &bull; Question {display_q}/5"
        )
        render_html(
            f"""
            <div class="viva-banner">
                <div class="viva-pill">
                    <span class="viva-pill-dot"></span>
                    <span>{viva_badge_label}</span>
                </div>
            </div>
            """
        )

    hero_placeholder = st.empty()
    quick_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if not st.session_state.messages and not quick_prompt and not just_started_viva:
        with hero_placeholder.container():
            render_html(
                """
                <div class="workspace-welcome">
                    <div class="workspace-welcome-title">Ask anything about your data</div>
                    <p class="workspace-welcome-sub">
                        Run DuckDB SQL queries, uncover anomalies, generate Plotly charts, or get guided coaching at any step.
                    </p>
                </div>
                """
            )

            card_prompts = [
                (
                    "**🩺 Data Health & Missing Values**\n\nInspect nulls, schema types & duplicate rows",
                    "Mere dataset ka complete Data Health Check, column types, duplicates aur missing values summary batao.",
                    "card_health",
                ),
                (
                    "**📊 Top 5 Insights & Charts**\n\nRun live SQL aggregations & auto-visualizations",
                    "Mere dataset se top 5 key insights nikalo aur relevant metrics ke liye SQL query aur chart banao.",
                    "card_insights",
                ),
                (
                    "**🧹 Data Cleaning Plan**\n\nGet a step-by-step cleaning & prep checklist",
                    "Is dataset ke liye ek practical Data Cleaning plan batao — missing values, duplicates aur outliers kaise handle karein?",
                    "card_cleaning",
                ),
                (
                    "**🧭 Explain Current Workflow Step**\n\nGuidance & action items for your active stage",
                    f"Mujhe workflow ka current step ({current_step}) simple examples ke saath samjhao aur batao next kya karna chahiye.",
                    "card_workflow",
                ),
            ]

            with st.container(key="quick_cards_grid"):
                row1_col1, row1_col2 = st.columns(2, gap="medium")
                with row1_col1:
                    st.button(
                        card_prompts[0][0],
                        key=card_prompts[0][2],
                        use_container_width=True,
                        on_click=queue_quick_prompt,
                        args=(card_prompts[0][1],),
                    )
                with row1_col2:
                    st.button(
                        card_prompts[1][0],
                        key=card_prompts[1][2],
                        use_container_width=True,
                        on_click=queue_quick_prompt,
                        args=(card_prompts[1][1],),
                    )

                row2_col1, row2_col2 = st.columns(2, gap="medium")
                with row2_col1:
                    st.button(
                        card_prompts[2][0],
                        key=card_prompts[2][2],
                        use_container_width=True,
                        on_click=queue_quick_prompt,
                        args=(card_prompts[2][1],),
                    )
                with row2_col2:
                    st.button(
                        card_prompts[3][0],
                        key=card_prompts[3][2],
                        use_container_width=True,
                        on_click=queue_quick_prompt,
                        args=(card_prompts[3][1],),
                    )

    # Render private st.session_state.messages chat history
    is_ceo_view = st.session_state.audience_view == "👔 CEO View"
    for idx, msg in enumerate(st.session_state.messages):
        chat_avatar = LOGO_FILE if msg["role"] == "assistant" else None
        with st.chat_message(msg["role"], avatar=chat_avatar):
            if msg["role"] == "user":
                if st.session_state.editing_msg_idx == idx:
                    st.text_area(
                        "Edit message",
                        value=msg["content"],
                        key=f"edit_msg_input_{st.session_state.current_chat_id}_{idx}",
                        label_visibility="collapsed",
                        height=88,
                    )
                    edit_col1, edit_col2, _ = st.columns([0.28, 0.2, 0.52], gap="small")
                    with edit_col1:
                        st.button(
                            "✓ Save & Resend",
                            key=f"save_edit_msg_{idx}",
                            type="primary",
                            use_container_width=True,
                            on_click=save_and_resend_message,
                            args=(idx,),
                        )
                    with edit_col2:
                        st.button(
                            "✕ Cancel",
                            key=f"cancel_edit_msg_{idx}",
                            use_container_width=True,
                            on_click=cancel_edit_message,
                        )
                else:
                    msg_col, edit_btn_col = st.columns([0.92, 0.08], gap="small")
                    with msg_col:
                        st.markdown(msg["content"])
                    with edit_btn_col:
                        st.button(
                            "✎",
                            key=f"edit_msg_btn_{st.session_state.current_chat_id}_{idx}",
                            help="Edit & resend message",
                            on_click=start_edit_message,
                            args=(idx,),
                        )
            else:
                if msg.get("sql") and not is_ceo_view:
                    with st.expander("💻 DuckDB SQL Query"):
                        st.code(msg["sql"], language="sql")
                if msg.get("df") is not None:
                    st.dataframe(msg["df"], use_container_width=True)
                if msg.get("fig") is not None:
                    st.plotly_chart(
                        msg["fig"],
                        use_container_width=True,
                        key=f"history_chart_{st.session_state.current_chat_id}_{idx}",
                    )
                st.markdown(msg["content"])

    # Auto-start Question 1 when Interview Viva Mode is toggled ON
    if just_started_viva:
        run_viva_first_question(render_in_chat=True)

    # Voice + Text Input
    typed_prompt = st.chat_input("Ask anything about your data, run SQL, or create charts...")
    audio_value = st.audio_input(
        "Voice prompt",
        key=f"voice_input_{st.session_state.voice_widget_key}",
        label_visibility="collapsed",
    )
    voice_prompt = None

    if audio_value is not None:
        audio_bytes = audio_value.read()
        if audio_bytes != st.session_state.last_audio_bytes:
            st.session_state.last_audio_bytes = audio_bytes
            with st.spinner("🎙️ Aapki aawaz sun kar text bana raha hoon..."):
                audio_resp = safe_generate_content(
                    contents=[
                        types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                        "Is audio mein user ne jo bola hai, use exact usi language (Hindi, Hinglish ya English) mein text likh do. Sirf spoken text likhna, kuch extra mat jodna.",
                    ]
                )
                if audio_resp is not None and getattr(audio_resp, "text", None):
                    voice_prompt = audio_resp.text.strip()
                    st.session_state.voice_widget_key += 1

    prompt = quick_prompt or typed_prompt or voice_prompt
    if prompt:
        hero_placeholder.empty()
        ensure_chat_session(prompt)

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        should_rerun = True
        if st.session_state.interview_viva_mode:
            q_num = min(max(st.session_state.viva_question_count, 1), 5)
            dataset_info = st.session_state.data_context if st.session_state.data_loaded else "No dataset uploaded yet."
            viva_transcript = build_viva_transcript(st.session_state.messages[:-1])
            analysis_context = build_analysis_summary(st.session_state.messages[:-1])

            if q_num < 5:
                next_step_directive = (
                    f"Evaluate the candidate's answer to Question {q_num}/5 strictly.\n"
                    "Format your response cleanly with:\n"
                    "1. **Score:** `X/10`\n"
                    "2. **Feedback:** 2-3 sharp bullets covering **What was good** and **What was missing**.\n"
                    f"3. **Question {q_num + 1}/5:** Ask 1 tough, practical Data Analyst interview question (about data quality, SQL edge cases, metrics, or business impact on this dataset) in Hinglish/English."
                )
            else:
                next_step_directive = (
                    "Evaluate the candidate's answer to the final Question 5/5 strictly.\n"
                    "Format your response cleanly with:\n"
                    "1. **Score:** `X/10`\n"
                    "2. **Feedback:** 2-3 sharp bullets covering **What was good** and **What was missing**.\n"
                    "3. **Final Viva Summary:** Overall readiness verdict and top 2 areas to sharpen before a real interview. Do NOT ask a 6th question."
                )

            viva_instruction = (
                "You are a strict, realistic Senior Data Analyst Hiring Manager conducting a viva in Hinglish/English. "
                "Be fair, direct, and demanding like a real hiring manager—do not inflate scores for vague answers.\n\n"
                f"Loaded Dataset Info:\n{dataset_info}\n\n"
                f"Candidate's Prior SQL/Analysis:\n{analysis_context}\n\n"
                f"Recent Viva Conversation:\n{viva_transcript}"
            )

            with st.chat_message("assistant", avatar=LOGO_FILE):
                with st.spinner("🎤 Hiring Manager jawab evaluate kar rahe hain..."):
                    viva_eval_resp = safe_generate_content(
                        contents=f"Candidate's Answer to Question {q_num}/5:\n{prompt}\n\n{next_step_directive}",
                        config=types.GenerateContentConfig(
                            system_instruction=viva_instruction
                        ),
                    )
                    if viva_eval_resp is not None and getattr(viva_eval_resp, "text", None):
                        viva_reply = viva_eval_resp.text
                        st.markdown(viva_reply)
                        st.session_state.messages.append({"role": "assistant", "content": viva_reply})
                        st.session_state.viva_question_count = q_num + 1
                    else:
                        should_rerun = False
        else:
            pref_lang = st.session_state.preferred_language
            lang_rule = (
                "User jis language mein baat kare (Hindi, English ya Hinglish), usi mein simple aur clear jawab do."
                if pref_lang == "Auto"
                else f"Always reply strictly in **{pref_lang}**."
            )
            is_mentor_mode = st.session_state.coaching_mode == "🧠 Mentor Mode"
            is_ceo_view = st.session_state.audience_view == "👔 CEO View"
            recent_context = build_analysis_summary(st.session_state.messages[:-1])

            if is_mentor_mode:
                mode_rule = (
                    "COACHING MODE: SOCRATIC MENTOR MODE.\n"
                    "Act as a Socratic Data Analyst mentor:\n"
                    "- Do NOT immediately hand over the final SQL query or direct answer on the user's first question.\n"
                    "- Instead, break down the logic, give clear hints (relevant tables, join keys, columns, DuckDB functions like GROUP BY / JOIN / WHERE / CASE / WINDOW), and ask the user to try writing the logic or SQL query first.\n"
                    "- If the user has shared an SQL or logic attempt in this prompt (or explicitly asks to check/reveal the final answer after trying), gently review their attempt, point out any mistakes or edge cases, and THEN provide the corrected DuckDB SQL inside ```sql ... ```."
                )
            else:
                mode_rule = (
                    "COACHING MODE: DIRECT MODE.\n"
                    "Agar user koi calculation, top/bottom list, group by, filter, cross-table comparison, ya chart maange jiske liye DuckDB tables par query chalani pade, "
                    "toh khud tukka mat lagao—SIRF ek valid DuckDB SQL query likho ```sql ... ``` block ke andar.\n"
                    "MULTI-TABLE JOIN RULE: Multiple uploaded files are registered as separate DuckDB tables (listed below). "
                    "When a question involves fields from multiple tables, write clean DuckDB JOIN queries (e.g., INNER JOIN, LEFT JOIN) using the exact table names and qualified columns."
                )

            if is_ceo_view:
                view_rule = (
                    "AUDIENCE VIEW: CEO EXECUTIVE VIEW.\n"
                    "If SQL is not required, summarize your response in 2–3 crisp, boardroom-ready business lines focused purely on revenue, cost savings, risks, and concrete action. Avoid technical jargon."
                )
            else:
                view_rule = (
                    "AUDIENCE VIEW: ANALYST VIEW.\n"
                    "Include clear technical reasoning, SQL logic, and exact metrics."
                )

            base_instruction = (
                "Tum 'AnalyticsSathi' ho, ek friendly aur smart Senior Data Analyst mentor. "
                f"{lang_rule} "
                f"User abhi 12-step workflow ke is step par hai: **{current_step}**.\n\n"
                f"{mode_rule}\n\n"
                f"{view_rule}\n\n"
                "Column names ko hamesha double quotes (\"column_name\") mein likho agar unme space ya special character ho."
            )

            if st.session_state.data_loaded:
                full_instruction = (
                    f"{base_instruction}\n\nLoaded Dataset Info:\n{st.session_state.data_context}\n\n"
                    f"Recent Chat Context:\n{recent_context}"
                )
            else:
                full_instruction = f"{base_instruction}\n\nRecent Chat Context:\n{recent_context}"

            with st.chat_message("assistant", avatar=LOGO_FILE):
                with st.spinner("Soch raha hoon..."):
                    response = safe_generate_content(
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=full_instruction
                        ),
                    )
                    if response is None or not getattr(response, "text", None):
                        should_rerun = False
                        raw_reply = None
                    else:
                        raw_reply = response.text

                if raw_reply is not None:
                    sql_match = re.search(r"```sql\s*(.*?)\s*```", raw_reply, re.DOTALL | re.IGNORECASE)

                    if sql_match and st.session_state.data_loaded:
                        sql_query = sql_match.group(1).strip()
                        if not is_ceo_view:
                            with st.expander("💻 DuckDB SQL Query"):
                                st.code(sql_query, language="sql")

                        try:
                            result_df = st.session_state.con.execute(sql_query).df()
                            st.dataframe(result_df, use_container_width=True)

                            fig = create_auto_chart(result_df)
                            if fig is not None:
                                st.plotly_chart(fig, use_container_width=True)

                            with st.spinner("Insights nikal raha hoon..."):
                                insight_style = (
                                    "Summarize this result in 2–3 crisp executive business lines focused purely on revenue, cost savings, and concrete action. Avoid technical SQL jargon."
                                    if is_ceo_view
                                    else "Is result ke 2-3 clear aur practical analytical insights (exact metrics ke saath) samjhao."
                                )
                                insight_prompt = (
                                    f"User ne ye sawaal poocha tha: '{prompt}'\n"
                                    f"Ye SQL query chali: {sql_query}\n"
                                    f"Iska exact result ye aaya:\n{result_df.head(20).to_string(index=False)}\n\n"
                                    f"{lang_rule}\n{insight_style}"
                                )
                                insight_resp = safe_generate_content(
                                    contents=insight_prompt,
                                    config=types.GenerateContentConfig(
                                        system_instruction="Tum 'AnalyticsSathi' ho, ek friendly Senior Data Analyst mentor."
                                    ),
                                )
                                if insight_resp is not None and getattr(insight_resp, "text", None):
                                    final_reply = insight_resp.text
                                    st.markdown(final_reply)
                                else:
                                    should_rerun = False
                                    final_reply = "SQL result aur chart upar taiyaar hain, lekin AI insights generate karte waqt server busy tha."

                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": final_reply,
                                "sql": sql_query,
                                "df": result_df,
                                "fig": fig,
                            })

                        except Exception as e:
                            error_msg = f"⚠️ SQL query chalane mein ek chhoti dikkat aayi: `{e}`\n\nKripya sawaal thoda aur clear karke dobara poochho."
                            st.error(error_msg)
                            st.session_state.messages.append({"role": "assistant", "content": error_msg, "sql": sql_query})
                    else:
                        st.markdown(raw_reply)
                        st.session_state.messages.append({"role": "assistant", "content": raw_reply})

        st.session_state.chat_sessions[st.session_state.current_chat_id]["messages"] = st.session_state.messages
        save_chat_history(st.session_state.chat_sessions)
        if should_rerun:
            st.rerun()


# ==============================================================================
# TAB 2: DATA & WORKFLOW
# ==============================================================================
elif st.session_state.active_tab == "Data & Workflow":
    with st.container(key="data_workflow_grid"):
        left_col, right_col = st.columns(2, gap="large")

        # Left Card: File Uploader + Dataset Preview & Health Check
        with left_col:
            with st.container(border=True, key="portal_card_data"):
                render_html(
                    """
                    <div class="card-header-eyebrow">DUCKDB DATA ENGINE</div>
                    <div class="card-header-title">Dataset Upload & Preview</div>
                    <p class="card-header-sub">Upload CSV, XLSX, XLS, or Parquet files (up to 200MB) to load directly into DuckDB.</p>
                    """
                )

                uploaded_files = st.file_uploader(
                    "Upload CSV, XLSX, XLS, or Parquet (up to 200MB)",
                    type=["csv", "xlsx", "xls", "parquet"],
                    accept_multiple_files=True,
                    key="dataset_uploader",
                    label_visibility="collapsed",
                )

                if uploaded_files:
                    st.session_state.uploader_active_with_files = True
                    files_sig = [(f.name, f.size) for f in uploaded_files]
                    if st.session_state.get("last_files_sig") != files_sig:
                        with st.spinner("DuckDB mein files load aur schemas check ho rahe hain..."):
                            con = duckdb.connect(database=":memory:")
                            st.session_state.con = con
                            used_names = set()
                            loaded_tables = {}

                            for f in uploaded_files:
                                table_name = sanitize_table_name(f.name, used_names)
                                file_ext = os.path.splitext(f.name)[1].lower()
                                with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
                                    tmp.write(f.getbuffer())
                                    tmp_path = tmp.name

                                try:
                                    if file_ext == ".csv":
                                        con.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM read_csv_auto(\'{tmp_path}\')')
                                    elif file_ext == ".parquet":
                                        con.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM read_parquet(\'{tmp_path}\')')
                                    elif file_ext in [".xlsx", ".xls"]:
                                        df_excel = pd.read_excel(tmp_path)
                                        reg_name = f"tmp_df_{table_name}"
                                        con.register(reg_name, df_excel)
                                        con.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM "{reg_name}"')
                                finally:
                                    try:
                                        os.unlink(tmp_path)
                                    except Exception:
                                        pass

                                row_count = con.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
                                distinct_count = con.execute(f'SELECT COUNT(*) FROM (SELECT DISTINCT * FROM "{table_name}")').fetchone()[0]
                                duplicate_count = row_count - distinct_count

                                schema_df = con.execute(f'DESCRIBE "{table_name}"').df()
                                preview_df = con.execute(f'SELECT * FROM "{table_name}" LIMIT 5').df()

                                null_exprs = [
                                    f'SUM(CASE WHEN "{col}" IS NULL THEN 1 ELSE 0 END) AS "{col}"'
                                    for col in schema_df["column_name"]
                                ]
                                null_query = f'SELECT {", ".join(null_exprs)} FROM "{table_name}"'
                                null_counts = con.execute(null_query).fetchone()

                                health_df = pd.DataFrame({
                                    "Column Name": schema_df["column_name"],
                                    "Data Type": schema_df["column_type"],
                                    "Missing Values": null_counts,
                                    "Missing %": [
                                        round((c / row_count) * 100, 2) if row_count > 0 else 0.0
                                        for c in null_counts
                                    ],
                                })

                                total_cells = row_count * len(health_df)
                                overall_missing_pct = (sum(null_counts) / total_cells) * 100 if total_cells > 0 else 0.0
                                duplicate_pct = (duplicate_count / row_count) * 100 if row_count > 0 else 0.0
                                health_score = max(0, min(100, round(100.0 - overall_missing_pct - duplicate_pct)))

                                full_df = con.execute(f'SELECT * FROM "{table_name}"').df()
                                cleaned_df = full_df.dropna(axis=1, how="all").drop_duplicates()
                                empty_cols_dropped = len(full_df.columns) - len(cleaned_df.columns)

                                missing_summary = health_df[health_df["Missing Values"] > 0]
                                missing_text = (
                                    missing_summary.to_string(index=False)
                                    if not missing_summary.empty
                                    else "Koi bhi NULL missing value nahi mili."
                                )

                                table_context = (
                                    f"Table `{table_name}` (Source file: '{f.name}')\n"
                                    f"Total Rows: {row_count} | Columns: {len(health_df)} | Duplicate Rows: {duplicate_count}\n"
                                    f"Schema & Missing Report:\n{health_df.to_string(index=False)}\n"
                                    f"Missing Values Summary:\n{missing_text}\n"
                                    f"Top 5 Rows Sample:\n{preview_df.to_string(index=False)}"
                                )

                                loaded_tables[table_name] = {
                                    "table_name": table_name,
                                    "filename": f.name,
                                    "row_count": row_count,
                                    "duplicate_count": duplicate_count,
                                    "health_df": health_df,
                                    "preview_df": preview_df,
                                    "health_score": health_score,
                                    "overall_missing_pct": round(overall_missing_pct, 2),
                                    "duplicate_pct": round(duplicate_pct, 2),
                                    "empty_cols_dropped": empty_cols_dropped,
                                    "cleaned_csv_bytes": cleaned_df.to_csv(index=False).encode("utf-8"),
                                    "raw_df": full_df,
                                    "columns": schema_df["column_name"].tolist(),
                                    "context": table_context,
                                }

                            st.session_state.loaded_tables = loaded_tables
                            st.session_state.last_files_sig = files_sig
                            st.session_state.join_hints = detect_join_keys(loaded_tables)
                            table_names = list(loaded_tables.keys())
                            if st.session_state.get("active_table_name") not in table_names:
                                st.session_state.active_table_name = table_names[0]
                            sync_active_table_state(st.session_state.active_table_name)
                            st.session_state.portfolio_pack = None
                            st.session_state.sim_volume_pct = 0
                            st.session_state.sim_price_pct = 0
                        st.success(f"✅ {len(loaded_tables)} table(s) DuckDB mein load ho gaye!")
                elif st.session_state.get("uploader_active_with_files") and st.session_state.get("last_files_sig"):
                    clear_loaded_data()

                if st.session_state.loaded_tables:
                    table_names = list(st.session_state.loaded_tables.keys())
                    tbl_sel_col, clr_col = st.columns([0.72, 0.28], gap="small")
                    with tbl_sel_col:
                        selected_table = st.selectbox(
                            "Primary Active Table",
                            table_names,
                            index=table_names.index(st.session_state.active_table_name)
                            if st.session_state.active_table_name in table_names
                            else 0,
                            key="active_table_select",
                            help="Health Check, Auto-Clean CSV aur What-If Simulator ke liye active table chunein.",
                        )
                        if selected_table != st.session_state.active_table_name:
                            st.session_state.active_table_name = selected_table
                            sync_active_table_state(selected_table)
                    with clr_col:
                        st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
                        st.button(
                            "🗑️ Clear",
                            key="clear_data_btn",
                            use_container_width=True,
                            help="Unload all tables from DuckDB",
                            on_click=clear_loaded_data,
                        )

                    score = st.session_state.get("health_score", 100)
                    if score >= 85:
                        score_color = "#10b981"
                        badge_bg = "rgba(16, 185, 129, 0.14)"
                        badge_label = "Excellent"
                    elif score >= 60:
                        score_color = "#f59e0b"
                        badge_bg = "rgba(245, 158, 11, 0.14)"
                        badge_label = "Fair"
                    else:
                        score_color = "#ef4444"
                        badge_bg = "rgba(239, 68, 68, 0.14)"
                        badge_label = "Needs Cleaning"

                    m1, m2, m3 = st.columns(3, gap="small")
                    m1.metric("Rows", f"{st.session_state.row_count:,}")
                    m2.metric("Columns", len(st.session_state.health_df))
                    with m3:
                        render_html(
                            f"""
                            <div class="health-score-card">
                                <div class="health-score-label">Health Score</div>
                                <div class="health-score-row">
                                    <span class="health-score-num" style="color: {score_color};">{score}/100</span>
                                    <span class="health-score-badge" style="color: {score_color}; background: {badge_bg}; border: 1px solid {score_color}44;">{badge_label}</span>
                                </div>
                            </div>
                            """
                        )

                    prev_tab1, prev_tab2 = st.tabs(["📄 Top 5 Rows Preview", "🩺 Health Check"])
                    with prev_tab1:
                        st.dataframe(st.session_state.preview_df, use_container_width=True)
                    with prev_tab2:
                        st.dataframe(st.session_state.health_df, use_container_width=True)

                    clean_c1, clean_c2 = st.columns([0.48, 0.52], gap="small")
                    with clean_c1:
                        base_filename = os.path.splitext(st.session_state.get("last_file", "dataset"))[0]
                        st.download_button(
                            "🧹 Auto-Clean & Download CSV",
                            data=st.session_state.get("cleaned_csv_bytes", b""),
                            file_name=f"cleaned_{base_filename}.csv",
                            mime="text/csv",
                            key="auto_clean_download_btn",
                            use_container_width=True,
                        )
                    with clean_c2:
                        st.caption(
                            f"Drops {st.session_state.get('empty_cols_dropped', 0)} empty col(s) & "
                            f"{st.session_state.duplicate_count:,} duplicate(s) "
                            f"({st.session_state.get('overall_missing_pct', 0.0)}% missing)."
                        )

                    with st.expander(f"📋 Loaded Tables & Schema ({len(table_names)})", expanded=False):
                        for tname, tinfo in st.session_state.loaded_tables.items():
                            cols_preview = ", ".join(tinfo["columns"])
                            st.markdown(
                                f"**`{tname}`** · {tinfo['row_count']:,} rows  \n"
                                f"<span style='color:#94a3b8;font-size:0.76rem;'>{cols_preview}</span>",
                                unsafe_allow_html=True,
                            )

                    if st.session_state.join_hints:
                        hint_lines = "".join(
                            f"<div class='join-hint-item'><code>{col}</code> ({' ↔ '.join(tbls)})</div>"
                            for col, tbls in st.session_state.join_hints
                        )
                        render_html(
                            f"""
                            <div class="join-hint-box">
                                <div class="join-hint-title">🔗 Possible Join Keys</div>
                                {hint_lines}
                            </div>
                            """
                        )
                else:
                    st.info("No dataset loaded yet. Upload one or more CSV, Excel, or Parquet files above to inspect schema and run SQL queries.")

        # Right Card: 12-Step Workflow Selector + Progress Bar + Feature Toggles
        with right_col:
            with st.container(border=True, key="portal_card_workflow"):
                render_html(
                    """
                    <div class="card-header-eyebrow">ANALYST ROADMAP</div>
                    <div class="card-header-title">12-Step Workflow & Feature Toggles</div>
                    <p class="card-header-sub">Track your active project stage and enable specialized copilot tools.</p>
                    """
                )

                st.markdown('<span class="portal-section-label">Active Workflow Stage</span>', unsafe_allow_html=True)
                current_step = st.selectbox(
                    "Current workflow step",
                    WORKFLOW_STEPS,
                    key="workflow_step",
                    label_visibility="collapsed",
                )
                step_num = WORKFLOW_STEPS.index(current_step) + 1
                step_pct = round((step_num / len(WORKFLOW_STEPS)) * 100)

                render_html(
                    f"""
                    <div class="step-progress-wrap">
                        <div class="step-progress-header">
                            <span class="step-progress-label">Workflow Progress</span>
                            <span class="step-progress-count">Step {step_num}/{len(WORKFLOW_STEPS)} ({step_pct}%)</span>
                        </div>
                        <div class="step-progress-track">
                            <div class="step-progress-fill" style="width: {step_pct}%;"></div>
                        </div>
                    </div>
                    """
                )

                st.markdown('<span class="portal-section-label">Feature Toggles</span>', unsafe_allow_html=True)
                interview_viva_mode = st.toggle(
                    "🎤 Interview Viva Mode",
                    key="interview_viva_mode",
                    help="Strict Data Analyst Hiring Manager mode: 5 practical questions with scoring & feedback.",
                )
                what_if_mode = st.toggle(
                    "🔮 What-If Simulator",
                    key="what_if_simulator_mode",
                    disabled=not st.session_state.data_loaded,
                    help="100% local business scenario simulator (zero API calls).",
                )
                anomaly_radar_mode = st.toggle(
                    "🚨 Anomaly & Fraud Radar",
                    key="anomaly_radar_mode",
                    disabled=not st.session_state.data_loaded,
                    help="100% local outlier, negative value & duplicate detector (zero API calls).",
                )

                if not st.session_state.data_loaded:
                    st.caption("Upload a dataset on the left to unlock What-If Simulator and Anomaly & Fraud Radar.")

                if just_started_viva:
                    run_viva_first_question(render_in_chat=False)

                if st.session_state.interview_viva_mode:
                    st.info("🎤 Interview Viva Mode is active! Switch to **Workspace & Chat** to answer Question 1–5.")
                    st.button(
                        "Open Workspace & Chat →",
                        key="goto_viva_chat_btn",
                        type="primary",
                        use_container_width=True,
                        on_click=set_active_tab,
                        args=("Workspace & Chat",),
                    )

    # Interactive What-If Simulator Card (below 2-column grid when enabled)
    if st.session_state.data_loaded and st.session_state.what_if_simulator_mode:
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True, key="portal_card_sim"):
            render_html(
                """
                <div class="card-header-eyebrow">100% LOCAL · ZERO API CALLS</div>
                <div class="card-header-title">🔮 What-If Business Simulator</div>
                """
            )
            sim_df = st.session_state.get("raw_df")
            if sim_df is None:
                sim_df = st.session_state.con.execute("SELECT * FROM data").df()
                st.session_state.raw_df = sim_df

            num_cols = sim_df.select_dtypes(include="number").columns.tolist()
            if not num_cols:
                st.info("Is dataset mein koi numeric column nahi mila jisse simulation kiya ja sake.")
            else:
                preferred_keywords = ["revenue", "sales", "profit", "amount", "total", "price", "income", "value"]
                default_num_idx = 0
                for idx, col_name in enumerate(num_cols):
                    if any(k in col_name.lower() for k in preferred_keywords):
                        default_num_idx = idx
                        break

                cat_cols = [
                    c for c in sim_df.columns
                    if c not in num_cols and 1 <= sim_df[c].nunique(dropna=True) <= 50
                ]
                group_options = ["None (Overall Total)"] + cat_cols

                if st.session_state.get("sim_target_metric") not in num_cols:
                    st.session_state.sim_target_metric = num_cols[default_num_idx]
                if st.session_state.get("sim_group_by_col") not in group_options:
                    st.session_state.sim_group_by_col = group_options[0]

                ctrl_col1, ctrl_col2 = st.columns(2)
                with ctrl_col1:
                    target_metric = st.selectbox(
                        "Target Metric",
                        num_cols,
                        index=default_num_idx,
                        key="sim_target_metric",
                    )
                with ctrl_col2:
                    group_by_col = st.selectbox(
                        "Group By Category (Optional)",
                        group_options,
                        index=0,
                        key="sim_group_by_col",
                    )

                sld_col1, sld_col2, rst_col = st.columns([0.4, 0.4, 0.2])
                with sld_col1:
                    vol_pct = st.slider(
                        "📦 Volume / Demand Change (%)",
                        min_value=-50,
                        max_value=50,
                        step=1,
                        key="sim_volume_pct",
                    )
                with sld_col2:
                    price_pct = st.slider(
                        "💵 Price / Cost Adjustment (%)",
                        min_value=-50,
                        max_value=50,
                        step=1,
                        key="sim_price_pct",
                    )
                with rst_col:
                    st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
                    st.button(
                        "↺ Reset",
                        key="sim_reset_btn",
                        use_container_width=True,
                        on_click=reset_simulation,
                    )

                multiplier = (1.0 + vol_pct / 100.0) * (1.0 + price_pct / 100.0)
                current_total = float(pd.to_numeric(sim_df[target_metric], errors="coerce").fillna(0).sum())
                projected_total = current_total * multiplier
                net_impact = projected_total - current_total
                net_pct = (
                    ((projected_total - current_total) / abs(current_total) * 100.0)
                    if current_total != 0
                    else (multiplier - 1.0) * 100.0
                )

                if net_impact > 0:
                    delta_color = "#10b981"
                    delta_bg = "rgba(16, 185, 129, 0.14)"
                    impact_prefix = "+"
                elif net_impact < 0:
                    delta_color = "#ef4444"
                    delta_bg = "rgba(239, 68, 68, 0.14)"
                    impact_prefix = ""
                else:
                    delta_color = "#94a3b8"
                    delta_bg = "rgba(148, 163, 184, 0.12)"
                    impact_prefix = ""

                kpi1, kpi2, kpi3 = st.columns(3)
                with kpi1:
                    render_html(
                        f"""
                        <div class="sim-kpi-card">
                            <div class="sim-kpi-label">Current Total ({target_metric})</div>
                            <div class="sim-kpi-value">{format_sim_number(current_total)}</div>
                            <span class="sim-kpi-delta" style="color: #94a3b8; background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.08);">Baseline (0.0%)</span>
                        </div>
                        """
                    )
                with kpi2:
                    render_html(
                        f"""
                        <div class="sim-kpi-card">
                            <div class="sim-kpi-label">Projected Total</div>
                            <div class="sim-kpi-value">{format_sim_number(projected_total)}</div>
                            <span class="sim-kpi-delta" style="color: #93c5fd; background: rgba(59, 130, 246, 0.14); border: 1px solid rgba(59, 130, 246, 0.35);">Multiplier: {multiplier:.2f}x</span>
                        </div>
                        """
                    )
                with kpi3:
                    render_html(
                        f"""
                        <div class="sim-kpi-card">
                            <div class="sim-kpi-label">Net Impact</div>
                            <div class="sim-kpi-value" style="color: {delta_color};">{impact_prefix}{format_sim_number(net_impact)}</div>
                            <span class="sim-kpi-delta" style="color: {delta_color}; background: {delta_bg}; border: 1px solid {delta_color}44;">{impact_prefix}{net_pct:.1f}%</span>
                        </div>
                        """
                    )

                if group_by_col == "None (Overall Total)":
                    chart_df = pd.DataFrame({
                        "Scenario": ["Current (Before)", "Projected (After)"],
                        target_metric: [current_total, projected_total],
                    })
                    sim_fig = px.bar(
                        chart_df,
                        x="Scenario",
                        y=target_metric,
                        color="Scenario",
                        title=f"Before vs. After Simulation — {target_metric}",
                        template="plotly_dark",
                        color_discrete_map={
                            "Current (Before)": "#475569",
                            "Projected (After)": "#3b82f6",
                        },
                    )
                else:
                    grouped_df = (
                        sim_df.assign(**{target_metric: pd.to_numeric(sim_df[target_metric], errors="coerce").fillna(0)})
                        .groupby(group_by_col, dropna=False)[target_metric]
                        .sum()
                        .reset_index()
                        .sort_values(by=target_metric, ascending=False)
                        .head(12)
                    )
                    grouped_df[group_by_col] = grouped_df[group_by_col].fillna("Missing").astype(str)
                    grouped_df["Current (Before)"] = grouped_df[target_metric]
                    grouped_df["Projected (After)"] = grouped_df[target_metric] * multiplier
                    melted_df = grouped_df.melt(
                        id_vars=[group_by_col],
                        value_vars=["Current (Before)", "Projected (After)"],
                        var_name="Scenario",
                        value_name=target_metric,
                    )
                    sim_fig = px.bar(
                        melted_df,
                        x=group_by_col,
                        y=target_metric,
                        color="Scenario",
                        barmode="group",
                        title=f"Before vs. After Simulation — {target_metric} by {group_by_col}",
                        template="plotly_dark",
                        color_discrete_map={
                            "Current (Before)": "#475569",
                            "Projected (After)": "#3b82f6",
                        },
                    )

                sim_fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(19, 27, 46, 0.65)",
                    font=dict(color="#f8fafc", family="Inter, sans-serif"),
                    title_font=dict(size=15, color="#f8fafc"),
                    xaxis=dict(gridcolor="rgba(148, 163, 184, 0.1)"),
                    yaxis=dict(gridcolor="rgba(148, 163, 184, 0.1)"),
                    margin=dict(l=20, r=20, t=48, b=20),
                    legend_title_text="",
                )
                st.plotly_chart(sim_fig, use_container_width=True, key="what_if_sim_chart")

    # Interactive Anomaly & Fraud Radar Card (below 2-column grid when enabled)
    if st.session_state.data_loaded and st.session_state.anomaly_radar_mode:
        active_tbl = st.session_state.get("active_table_name") or "data"
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True, key="portal_card_radar"):
            render_html(
                f"""
                <div class="card-header-eyebrow">100% LOCAL · ZERO API CALLS</div>
                <div class="card-header-title">🚨 Anomaly & Fraud Radar — <code>{active_tbl}</code></div>
                """
            )
            radar_df = st.session_state.get("raw_df")
            if radar_df is None:
                radar_df = st.session_state.con.execute(f'SELECT * FROM "{active_tbl}"').df()
                st.session_state.raw_df = radar_df

            radar_num_cols = radar_df.select_dtypes(include="number").columns.tolist()
            if not radar_num_cols:
                st.info("Is active table mein koi numeric column nahi mila jisse anomaly scan kiya ja sake.")
            else:
                radar_keywords = ["amount", "claim_amount", "balance", "sales", "revenue", "price", "value", "total"]
                default_radar_idx = 0
                for idx, col_name in enumerate(radar_num_cols):
                    if any(k in col_name.lower() for k in radar_keywords):
                        default_radar_idx = idx
                        break

                if st.session_state.get("radar_target_col") not in radar_num_cols:
                    st.session_state.radar_target_col = radar_num_cols[default_radar_idx]

                r_col1, r_col2 = st.columns(2)
                with r_col1:
                    radar_col = st.selectbox(
                        "Select Numeric Column",
                        radar_num_cols,
                        index=radar_num_cols.index(st.session_state.radar_target_col),
                        key="radar_target_col",
                    )
                with r_col2:
                    sensitivity_method = st.radio(
                        "Sensitivity Method",
                        ["IQR - Standard", "Z-Score - Strict"],
                        key="radar_sensitivity",
                        horizontal=True,
                    )

                series = pd.to_numeric(radar_df[radar_col], errors="coerce")
                valid_series = series.dropna()

                if sensitivity_method == "IQR - Standard":
                    q1 = valid_series.quantile(0.25) if not valid_series.empty else 0.0
                    q3 = valid_series.quantile(0.75) if not valid_series.empty else 0.0
                    iqr = q3 - q1
                    if iqr > 0:
                        lower_bound = q1 - 1.5 * iqr
                        upper_bound = q3 + 1.5 * iqr
                        outlier_mask = (series < lower_bound) | (series > upper_bound)
                    else:
                        outlier_mask = pd.Series(False, index=radar_df.index)
                    outlier_label = "Outlier (IQR 1.5x)"
                else:
                    mean_val = valid_series.mean() if not valid_series.empty else 0.0
                    std_val = valid_series.std(ddof=0) if not valid_series.empty else 0.0
                    if std_val and std_val > 0:
                        z_scores = (series - mean_val) / std_val
                        outlier_mask = z_scores.abs() > 3.0
                    else:
                        outlier_mask = pd.Series(False, index=radar_df.index)
                    outlier_label = "Outlier (Z-Score > 3)"

                neg_mask = (series < 0).fillna(False)
                dup_mask = radar_df.duplicated(keep=False)
                outlier_mask = outlier_mask.fillna(False)
                flagged_mask = outlier_mask | neg_mask | dup_mask

                total_rows = len(radar_df)
                flagged_count = int(flagged_mask.sum())
                flagged_pct = (flagged_count / total_rows * 100.0) if total_rows > 0 else 0.0

                outlier_vals = valid_series.loc[outlier_mask & series.notna()]
                if not outlier_vals.empty:
                    median_val = float(valid_series.median())
                    max_idx = (outlier_vals - median_val).abs().idxmax()
                    max_outlier_display = format_sim_number(float(outlier_vals.loc[max_idx]))
                    max_outlier_sub = "Max Statistical Outlier"
                elif flagged_count > 0 and not valid_series.loc[flagged_mask & series.notna()].empty:
                    flagged_vals = valid_series.loc[flagged_mask & series.notna()]
                    max_outlier_display = format_sim_number(float(flagged_vals.iloc[flagged_vals.abs().values.argmax()]))
                    max_outlier_sub = "Max Flagged Value"
                else:
                    max_outlier_display = "None"
                    max_outlier_sub = "No Outliers Found"

                flag_color = "#ef4444" if flagged_count > 0 else "#10b981"
                flag_bg = "rgba(239, 68, 68, 0.14)" if flagged_count > 0 else "rgba(16, 185, 129, 0.14)"

                rkpi1, rkpi2, rkpi3 = st.columns(3)
                with rkpi1:
                    render_html(
                        f"""
                        <div class="sim-kpi-card">
                            <div class="sim-kpi-label">Total Rows Scanned</div>
                            <div class="sim-kpi-value">{total_rows:,}</div>
                            <span class="sim-kpi-delta" style="color: #93c5fd; background: rgba(59,130,246,0.14); border: 1px solid rgba(59,130,246,0.35);">Col: {radar_col}</span>
                        </div>
                        """
                    )
                with rkpi2:
                    render_html(
                        f"""
                        <div class="sim-kpi-card">
                            <div class="sim-kpi-label">Anomalies Flagged</div>
                            <div class="sim-kpi-value" style="color: {flag_color};">{flagged_count:,}</div>
                            <span class="sim-kpi-delta" style="color: {flag_color}; background: {flag_bg}; border: 1px solid {flag_color}44;">{flagged_pct:.2f}% flagged</span>
                        </div>
                        """
                    )
                with rkpi3:
                    render_html(
                        f"""
                        <div class="sim-kpi-card">
                            <div class="sim-kpi-label">Max Outlier Value</div>
                            <div class="sim-kpi-value">{max_outlier_display}</div>
                            <span class="sim-kpi-delta" style="color: #94a3b8; background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.08);">{max_outlier_sub}</span>
                        </div>
                        """
                    )

                plot_df = pd.DataFrame({
                    "Row Index": radar_df.index,
                    radar_col: series,
                    "Status": ["Flagged Anomaly" if flag else "Normal" for flag in flagged_mask],
                }).dropna(subset=[radar_col])

                if len(plot_df) > 5000:
                    anom_pts = plot_df[plot_df["Status"] == "Flagged Anomaly"]
                    norm_pts = plot_df[plot_df["Status"] == "Normal"].sample(
                        n=min(5000, int((plot_df["Status"] == "Normal").sum())), random_state=42
                    )
                    plot_df = pd.concat([norm_pts, anom_pts]).sort_index()

                if not plot_df.empty:
                    radar_fig = px.scatter(
                        plot_df,
                        x="Row Index",
                        y=radar_col,
                        color="Status",
                        marginal_y="box",
                        title=f"Anomaly & Fraud Radar — {radar_col} ({sensitivity_method})",
                        template="plotly_dark",
                        color_discrete_map={
                            "Normal": "rgba(59, 130, 246, 0.55)",
                            "Flagged Anomaly": "#ef4444",
                        },
                    )
                    radar_fig.update_traces(marker=dict(size=7), selector=dict(mode="markers"))
                    radar_fig.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(19, 27, 46, 0.65)",
                        font=dict(color="#f8fafc", family="Inter, sans-serif"),
                        title_font=dict(size=15, color="#f8fafc"),
                        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.1)"),
                        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.1)"),
                        margin=dict(l=20, r=20, t=48, b=20),
                        legend_title_text="",
                    )
                    st.plotly_chart(radar_fig, use_container_width=True, key="anomaly_radar_chart")

                if flagged_count > 0:
                    flagged_indices = radar_df.index[flagged_mask]
                    reasons = []
                    for r_idx in flagged_indices:
                        r_parts = []
                        if bool(outlier_mask.loc[r_idx]):
                            r_parts.append(outlier_label)
                        if bool(neg_mask.loc[r_idx]):
                            r_parts.append("Negative Value")
                        if bool(dup_mask.loc[r_idx]):
                            r_parts.append("Exact Duplicate")
                        reasons.append(" + ".join(r_parts))

                    flagged_df = radar_df.loc[flagged_indices].copy()
                    flagged_df.insert(0, "Flag Reason", reasons)

                    st.dataframe(flagged_df, use_container_width=True)
                    st.download_button(
                        "⬇️ Download Flagged Rows (CSV)",
                        data=flagged_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"flagged_rows_{active_tbl}_{radar_col}.csv",
                        mime="text/csv",
                        key="download_flagged_rows_btn",
                    )
                else:
                    st.success("✅ Is column mein koi statistical outlier, negative value, ya exact duplicate row nahi mili.")


# ==============================================================================
# TAB 3: PORTFOLIO PACK
# ==============================================================================
elif st.session_state.active_tab == "Portfolio Pack":
    with st.container(border=True, key="portal_card_portfolio"):
        render_html(
            """
            <div class="card-header-eyebrow">CAREER & SHOWCASE GENERATOR</div>
            <div class="card-header-title">Portfolio Pack</div>
            <p class="card-header-sub">
                Generate a complete GitHub README.md, 3 ATS-friendly resume bullets, and a 60-second LinkedIn/video walkthrough grounded in your dataset and SQL insights.
            </p>
            """
        )

        generate_portfolio_clicked = st.button(
            "🚀 Generate Portfolio Pack",
            key="generate_portfolio_btn",
            type="primary",
            use_container_width=True,
            disabled=not st.session_state.data_loaded,
            help="Generate GitHub README.md, 3 ATS resume bullets, and a 60-second LinkedIn/video script.",
        )

        if not st.session_state.data_loaded:
            st.info("Upload a dataset in the **Data & Workflow** tab first to generate your Portfolio Pack.")

        if generate_portfolio_clicked and st.session_state.data_loaded:
            with st.spinner("🚀 Portfolio Pack generate ho raha hai (GitHub README, ATS Bullets & Script)..."):
                analysis_summary = build_analysis_summary(st.session_state.messages)
                portfolio_prompt = (
                    "You are a Senior Data Analyst Career Coach & Technical Writer.\n"
                    "Using ONLY the real dataset facts and actual SQL/analysis context below, generate a complete, high-impact Portfolio Pack.\n\n"
                    f"DATASET FACTS:\n{st.session_state.data_context}\n\n"
                    f"ACTIVE WORKFLOW STEP: {current_step}\n\n"
                    f"CHAT & SQL ANALYSIS SUMMARY:\n{analysis_summary}\n\n"
                    "Return your response strictly wrapped in these exact delimiter tags (no extra text outside the tags):\n\n"
                    "===README_START===\n"
                    "(Write a complete, clean GitHub README.md with: Project Title, Business Problem, Dataset Overview with exact row/column/duplicate stats, Tech Stack [DuckDB, Python, Plotly, Streamlit, Gemini], Key SQL Analyses & Findings, Business Recommendations, and How to Run locally.)\n"
                    "===README_END===\n\n"
                    "===RESUME_START===\n"
                    "(Write exactly 3 ATS-friendly Resume Bullet Points in Markdown bullet format. Each bullet must start with a strong action verb, mention tools like SQL/DuckDB/Python/Plotly, and include exact numbers from the dataset or SQL insights above.)\n"
                    "===RESUME_END===\n\n"
                    "===SCRIPT_START===\n"
                    "(Write a crisp 60-second Portfolio Video / LinkedIn Explanation Script (~140-160 words) with clear [0:00-0:10 Hook], [0:10-0:30 Dataset & Approach], [0:30-0:50 Key Insights with exact numbers], [0:50-1:00 Business Impact & Closing] cues.)\n"
                    "===SCRIPT_END==="
                )
                portfolio_resp = safe_generate_content(
                    contents=portfolio_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction="You generate accurate, metrics-driven Data Analytics portfolio assets grounded strictly in provided dataset stats and SQL results."
                    ),
                )
                if portfolio_resp is not None and getattr(portfolio_resp, "text", None):
                    parsed_pack = parse_portfolio_pack(portfolio_resp.text)
                    st.session_state.portfolio_pack = {
                        "dataset": st.session_state.get("last_file", "dataset"),
                        **parsed_pack,
                    }

        if st.session_state.portfolio_pack is not None:
            pack = st.session_state.portfolio_pack
            full_summary_md = (
                f"# AnalyticsSathi Portfolio Pack — {pack['dataset']}\n\n"
                f"## GitHub README.md\n\n{pack['readme']}\n\n"
                f"---\n\n## ATS Resume Bullets\n\n{pack['resume']}\n\n"
                f"---\n\n## 60s Video / LinkedIn Script\n\n{pack['script']}\n"
            )

            st.divider()
            dl_c1, dl_c2 = st.columns(2, gap="small")
            with dl_c1:
                st.download_button(
                    "⬇️ Download Complete Portfolio Pack (.md)",
                    data=full_summary_md.encode("utf-8"),
                    file_name="portfolio_pack_summary.md",
                    mime="text/markdown",
                    key="download_full_portfolio_btn",
                    use_container_width=True,
                )
            with dl_c2:
                st.download_button(
                    "⬇️ Download README.md",
                    data=pack["readme"].encode("utf-8"),
                    file_name="README.md",
                    mime="text/markdown",
                    key="download_readme_btn",
                    use_container_width=True,
                )

            tab_readme, tab_resume, tab_script, tab_copy = st.tabs([
                "📘 GitHub README.md",
                "📄 ATS Resume Bullets",
                "🎬 60s Video / LinkedIn Script",
                "📋 Copy Full Summary",
            ])
            with tab_readme:
                st.markdown(pack["readme"])
            with tab_resume:
                st.markdown(pack["resume"])
            with tab_script:
                st.markdown(pack["script"])
            with tab_copy:
                st.caption("Use the copy icon in the top-right corner of the block below to copy the full Portfolio Pack:")
                st.code(full_summary_md, language="markdown")
