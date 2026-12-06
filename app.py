import base64
import html
import json
import os
import re
import tempfile
import time
import uuid
from decimal import Decimal
from pathlib import Path
import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

# 1. API Key Priority: (1) User custom key in Settings, (2) .env / os.getenv, (3) st.secrets
load_dotenv()


def get_active_api_key():
    custom_key = (st.session_state.get("custom_api_key") or "").strip().strip('"').strip("'")
    if custom_key:
        return custom_key
    env_key = (os.getenv("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
    if env_key:
        return env_key
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        return str(secret_key).strip().strip('"').strip("'") if secret_key else None
    except Exception:
        return None


def on_custom_api_key_change():
    st.session_state.pop("_gemini_client_cache", None)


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
            "⚠️ `GEMINI_API_KEY` nahi mili. Kripya `⚙️` Settings mein apni custom key daalein, "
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


# 3. Page setup (Clean 2-Column Dark Navy Layout — No Sidebar)
LOGO_FILE = "logo_clean.png"
LOGO_PATH = Path(__file__).resolve().parent / LOGO_FILE
LOGO_ICON = str(LOGO_PATH) if LOGO_PATH.exists() else None


@st.cache_data(show_spinner=False)
def get_logo_data_uri() -> str:
    if not LOGO_PATH.exists():
        return ""
    encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


st.set_page_config(
    page_title="AnalyticsSathi",
    page_icon=LOGO_ICON,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Dark Navy Theme CSS (#0b1120 background, #111827 cards, #1f2937 borders, #3b82f6 accent)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-canvas: #0b1120;
        --bg-card: #111827;
        --bg-card-hover: #182235;
        --bg-slate-btn: #162032;
        --bg-slate-btn-hover: #1e293b;
        --bg-input: #0b1120;
        --border-subtle: #1f2937;
        --border-hover: #374151;
        --accent-primary: #2563eb;
        --accent-hover: #1d4ed8;
        --accent-soft: rgba(37, 99, 235, 0.16);
        --text-heading: #f8fafc;
        --text-sub: #94a3b8;
        --text-muted: #64748b;
    }

    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(6px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    @keyframes splashOverlayFadeOut {
        0%, 72% {
            opacity: 1;
            visibility: visible;
        }
        100% {
            opacity: 0;
            visibility: hidden;
            pointer-events: none;
        }
    }

    @keyframes splashBrandZoomFade {
        0% {
            opacity: 0;
            transform: scale(0.84);
        }
        28%, 72% {
            opacity: 1;
            transform: scale(1);
        }
        100% {
            opacity: 0.96;
            transform: scale(1.03);
        }
    }

    /* Animated Black Intro Splash Screen (Once per session) */
    .intro-splash-overlay {
        position: fixed;
        inset: 0;
        width: 100vw;
        height: 100vh;
        background-color: #000000;
        z-index: 999999;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        pointer-events: none;
        animation: splashOverlayFadeOut 2.2s cubic-bezier(0.16, 1, 0.3, 1) forwards;
    }

    .intro-splash-brand {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 0.9rem;
        animation: splashBrandZoomFade 2.2s cubic-bezier(0.16, 1, 0.3, 1) forwards;
    }

    .intro-splash-logo {
        width: 80px;
        height: 80px;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        object-fit: contain;
        display: block;
    }

    .intro-splash-text {
        color: #ffffff !important;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        line-height: 1.2;
        margin: 0;
        text-align: center;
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

    /* 2. Base Canvas & Main Container */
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
        max-width: 1320px !important;
        width: 100% !important;
        margin: 0 auto !important;
        padding: 0.75rem 24px 1.25rem 24px !important;
        box-sizing: border-box !important;
    }

    h1, h2, h3, h4 {
        color: var(--text-heading) !important;
        letter-spacing: -0.02em;
    }

    p, li, label, span {
        color: var(--text-heading);
    }

    /* 3. Centered Top Header */
    .portal-header-centered {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 0.65rem;
        padding: 0.1rem 0 0.7rem 0;
        margin-bottom: 0.85rem;
        border-bottom: 1px solid var(--border-subtle);
    }

    .portal-logo {
        width: 36px;
        height: 36px;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        object-fit: contain;
        flex-shrink: 0;
        display: block;
    }

    .portal-title {
        font-size: 1.4rem;
        font-weight: 700;
        color: #f8fafc !important;
        letter-spacing: -0.025em;
        line-height: 1.15;
        margin: 0;
    }

    /* 4. Global Buttons & Primary Blue (#2563eb) Accent */
    .stApp [data-testid="stButton"] button,
    .stApp [data-testid="stDownloadButton"] button,
    .stApp [data-testid="stPopover"] > button {
        background: var(--bg-slate-btn) !important;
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
        background: var(--bg-slate-btn-hover) !important;
        border-color: var(--border-hover) !important;
    }

    .stApp [data-testid="stButton"] button[kind="primary"],
    .stApp [data-testid="stButton"] button[data-testid="stBaseButton-primary"],
    .stApp [data-testid="stButton"] button[data-testid="baseButton-primary"] {
        background: var(--accent-primary) !important;
        border: 1px solid var(--accent-primary) !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 10px rgba(37, 99, 235, 0.28) !important;
    }

    .stApp [data-testid="stButton"] button[kind="primary"]:hover:not(:disabled),
    .stApp [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
    .stApp [data-testid="stButton"] button[data-testid="baseButton-primary"]:hover:not(:disabled) {
        background: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.42) !important;
    }

    [data-testid="stButton"] button:disabled {
        opacity: 0.45 !important;
        cursor: not-allowed !important;
    }

    /* 5. Left & Right Workspace Columns, Utility Row & Cards (16px padding, clean spacing) */
    .st-key-main_workspace_cols > [data-testid="stHorizontalBlock"] {
        align-items: stretch !important;
    }

    .st-key-tools_panel_col {
        padding-top: 0 !important;
        margin-top: 0 !important;
    }

    .st-key-tools_panel_col > [data-testid="stVerticalBlock"] {
        gap: 0.75rem !important;
    }

    .st-key-tools_panel_actions [data-testid="stVerticalBlock"] {
        gap: 0.5rem !important;
    }

    .st-key-tools_panel_actions [data-testid="stHorizontalBlock"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        align-items: center !important;
        gap: 0.5rem !important;
    }

    .st-key-tools_panel_actions [data-testid="stHorizontalBlock"] > div {
        min-width: 0 !important;
    }

    .st-key-tools_panel_actions button,
    .st-key-tools_panel_actions [data-testid="stPopover"] > button {
        min-height: 38px !important;
        height: 38px !important;
        padding: 0.25rem 0.65rem !important;
        border-radius: 10px !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }

    [class*="st-key-portal_card_"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        padding: 16px !important;
        box-shadow: 0 6px 24px rgba(0, 0, 0, 0.25) !important;
        box-sizing: border-box !important;
    }

    [class*="st-key-portal_card_"] > div {
        background: transparent !important;
    }

    [class*="st-key-portal_card_"] [data-testid="stVerticalBlock"] {
        gap: 0.65rem !important;
    }

    [class*="st-key-portal_card_"] [data-testid="stMarkdownContainer"] {
        margin: 0 !important;
        padding: 0 !important;
    }

    [class*="st-key-portal_card_"] [data-testid="stMarkdownContainer"] > p:last-child {
        margin-bottom: 0 !important;
    }

    .st-key-portal_card_chat {
        padding: 16px !important;
    }

    .st-key-portal_card_chat [data-testid="stVerticalBlock"] {
        gap: 0.55rem !important;
    }

    .card-header-title {
        display: block;
        font-size: 0.94rem;
        font-weight: 600;
        color: var(--text-heading) !important;
        margin: 0 0 0.35rem 0 !important;
        padding: 0 0 0.45rem 0 !important;
        border-bottom: 1px solid rgba(148, 163, 184, 0.14);
        line-height: 1.3;
    }

    /* Popover Surface */
    [data-testid="stPopoverBody"] {
        background-color: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        color: var(--text-heading) !important;
        min-width: 340px !important;
        max-width: 92vw !important;
    }

    /* Workspace Header Bar, Step Dots & Celebration Banner */
    .workspace-context-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        min-height: 38px;
        padding: 0.45rem 0.9rem;
        margin: 0 0 14px 0 !important;
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        font-size: 0.8rem;
        color: var(--text-sub);
        box-sizing: border-box;
    }

    @media (min-width: 901px) {
        .st-key-main_workspace_cols > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            display: flex !important;
            flex-direction: column !important;
        }

        .st-key-main_workspace_cols > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {
            flex: 1 1 auto !important;
            height: 100% !important;
            display: flex !important;
            flex-direction: column !important;
        }

        .st-key-main_workspace_cols > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child > [data-testid="stVerticalBlock"] {
            gap: 0.75rem !important;
        }

        .st-key-main_workspace_cols > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has([data-testid="stChatInput"]) {
            margin-top: auto !important;
        }

        .st-key-portal_card_chat {
            flex: 1 1 0 !important;
            height: 0 !important;
            min-height: 700px !important;
            max-height: 765px !important;
            overflow-y: auto !important;
        }
    }

    .workspace-context-meta {
        font-size: 0.76rem;
        color: var(--text-sub);
        font-family: 'JetBrains Mono', monospace;
    }

    .step-dots-grid {
        display: grid;
        grid-template-columns: repeat(12, minmax(0, 1fr));
        gap: 3px;
        margin-top: 0.38rem;
    }

    .step-dot {
        height: 18px;
        border-radius: 4px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.62rem;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
        background: #1f2937;
        color: #64748b;
        border: 1px solid #374151;
    }

    .step-dot-done {
        background: rgba(16, 185, 129, 0.22);
        color: #6ee7b7;
        border-color: rgba(16, 185, 129, 0.55);
    }

    .step-dot-active {
        background: rgba(59, 130, 246, 0.22);
        color: #93c5fd;
        border-color: #3b82f6;
    }

    .project-celebration-banner {
        display: flex;
        align-items: center;
        gap: 0.8rem;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.65rem;
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(59, 130, 246, 0.16));
        border: 1px solid rgba(16, 185, 129, 0.55);
        border-radius: 12px;
        box-shadow: 0 6px 24px rgba(16, 185, 129, 0.15);
        animation: fadeInUp 0.28s ease both;
    }

    .project-celebration-icon {
        font-size: 1.55rem;
        line-height: 1;
        flex-shrink: 0;
    }

    .project-celebration-title {
        font-size: 1rem;
        font-weight: 700;
        color: #ecfdf5 !important;
        margin: 0 0 0.15rem 0;
    }

    .project-celebration-sub {
        font-size: 0.8rem;
        color: #a7f3d0 !important;
        margin: 0;
    }

    /* 6. Inputs, Selectbox, Radio, Toggles & File Uploader */
    [data-baseweb="select"] > div {
        background-color: var(--bg-input) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px !important;
        color: var(--text-heading) !important;
        font-size: 0.83rem !important;
        min-height: 36px !important;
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
        font-size: 0.83rem !important;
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
        font-size: 0.83rem !important;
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

    /* Compact File Uploader */
    [data-testid="stFileUploaderDropzone"] {
        background: var(--bg-input) !important;
        border: 1px dashed var(--border-hover) !important;
        border-radius: 10px !important;
        padding: 0.45rem 0.65rem !important;
        min-height: 0 !important;
        transition: border-color 0.2s ease, background 0.2s ease !important;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        background: #0f172a !important;
        border-color: var(--accent-primary) !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: var(--text-sub) !important;
        font-size: 0.72rem !important;
        line-height: 1.25 !important;
    }

    [data-testid="stFileUploader"] button {
        background: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        color: var(--text-heading) !important;
        border-radius: 8px !important;
        font-size: 0.74rem !important;
        padding: 0.22rem 0.58rem !important;
    }

    [data-testid="stFileUploader"] button:hover {
        border-color: var(--accent-primary) !important;
        color: #ffffff !important;
    }

    /* Left-Column Toggles, Uploader & Buttons */
    .st-key-tools_panel_col [data-testid="stWidgetLabel"] p {
        font-size: 0.83rem !important;
        line-height: 1.35 !important;
    }

    .st-key-tools_panel_col [data-testid="stCheckbox"] {
        margin: 0 !important;
        padding: 0.15rem 0 !important;
    }

    .st-key-tools_panel_col [data-testid="stCheckbox"] label {
        display: flex !important;
        align-items: center !important;
        gap: 0.5rem !important;
    }

    .st-key-tools_panel_col [data-testid="stFileUploader"] {
        margin-top: 0 !important;
        padding-top: 0 !important;
    }

    .st-key-tools_panel_col [data-testid="stButton"] button {
        min-height: 36px !important;
        height: 36px !important;
        padding: 0.25rem 0.65rem !important;
        font-size: 0.78rem !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }

    /* 7. Workflow Progress Bar */
    .step-progress-wrap {
        margin: 0.15rem 0 0.25rem 0;
        padding: 0.45rem 0.65rem;
        background: var(--bg-input);
        border: 1px solid var(--border-subtle);
        border-radius: 9px;
    }

    .step-progress-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.3rem;
    }

    .step-progress-label {
        font-size: 0.71rem;
        font-weight: 500;
        color: var(--text-sub);
    }

    .step-progress-count {
        font-size: 0.71rem;
        font-weight: 600;
        color: #60a5fa;
        font-family: 'JetBrains Mono', monospace;
    }

    .step-progress-track {
        width: 100%;
        height: 5px;
        background: #1f2937;
        border-radius: 9999px;
        overflow: hidden;
    }

    .step-progress-fill {
        height: 100%;
        background: linear-gradient(90deg, #2563eb, #3b82f6, #60a5fa);
        border-radius: 9999px;
        transition: width 0.3s cubic-bezier(0.16, 1, 0.3, 1);
    }

    /* 8. Metrics, KPIs, Health Score, Join Hints */
    .health-score-card,
    .sim-kpi-card {
        background: var(--bg-input);
        border: 1px solid var(--border-subtle);
        border-radius: 10px;
        padding: 0.65rem 0.8rem;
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
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-sub);
        margin-bottom: 0.18rem;
    }

    .health-score-row {
        display: flex;
        align-items: baseline;
        flex-wrap: wrap;
        gap: 0.4rem;
    }

    .health-score-num {
        font-size: 1.12rem;
        font-weight: 700;
        line-height: 1.1;
    }

    .sim-kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: var(--text-heading);
        letter-spacing: -0.02em;
        line-height: 1.2;
    }

    .sim-kpi-delta {
        display: inline-block;
        width: fit-content;
        margin-top: 0.32rem;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.14rem 0.5rem;
        border-radius: 9999px;
    }

    .join-hint-box {
        margin-top: 0.45rem;
        padding: 0.5rem 0.7rem;
        background: var(--accent-soft);
        border: 1px solid rgba(59, 130, 246, 0.32);
        border-radius: 8px;
    }

    .join-hint-title {
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #93c5fd;
        margin-bottom: 0.2rem;
    }

    .join-hint-item {
        font-size: 0.74rem;
        color: var(--text-sub);
        line-height: 1.38;
        margin-bottom: 0.08rem;
    }

    .join-hint-item code {
        color: var(--text-heading) !important;
        background: rgba(255, 255, 255, 0.08);
        padding: 0.05rem 0.28rem;
        border-radius: 4px;
        font-size: 0.71rem;
    }

    [data-testid="stMetric"] {
        background: var(--bg-input) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 10px !important;
        padding: 0.6rem 0.75rem !important;
        transition: border-color 0.2s ease !important;
    }

    [data-testid="stMetric"]:hover {
        border-color: var(--border-hover) !important;
    }

    [data-testid="stMetricLabel"] p {
        color: var(--text-sub) !important;
        font-size: 0.68rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    [data-testid="stMetricValue"] {
        color: var(--text-heading) !important;
        font-weight: 700 !important;
        font-size: 1.12rem !important;
    }

    /* Expanders, Sub-Tabs, Dataframes, Code */
    [data-testid="stExpander"] {
        background: var(--bg-input) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 9px !important;
        margin-bottom: 0 !important;
    }

    [data-testid="stExpander"] summary {
        color: var(--text-heading) !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        padding-top: 0.4rem !important;
        padding-bottom: 0.4rem !important;
    }

    [data-baseweb="tab-list"] {
        border-bottom: 1px solid var(--border-subtle) !important;
        gap: 0.4rem !important;
    }

    [data-baseweb="tab"] {
        color: var(--text-sub) !important;
        font-size: 0.8rem !important;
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
        background: var(--bg-input) !important;
        border: 1px solid var(--border-subtle) !important;
        border-left: 3px solid var(--accent-primary) !important;
        border-radius: 10px !important;
        padding: 0.65rem 0.85rem !important;
    }

    [data-testid="stAlert"] p {
        color: var(--text-heading) !important;
        font-size: 0.82rem !important;
    }

    /* 9. Right Column Chat Empty State & Bubbles */
    .chat-empty-state {
        min-height: 635px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 1rem;
        animation: fadeInUp 0.28s ease both;
    }

    .chat-empty-logo {
        width: 60px;
        height: 60px;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        object-fit: contain;
        margin-bottom: 0.75rem;
    }

    .chat-empty-title {
        font-size: 1.38rem;
        font-weight: 700;
        color: #ffffff !important;
        letter-spacing: -0.02em;
        margin: 0 0 0.28rem 0;
        line-height: 1.2;
    }

    .chat-empty-sub {
        font-size: 0.92rem;
        color: var(--text-sub) !important;
        margin: 0;
        line-height: 1.4;
    }

    [data-testid="stChatMessage"] {
        background: #0e1628 !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        padding: 0.9rem 1.05rem !important;
        margin-bottom: 0.7rem !important;
        animation: fadeInUp 0.22s cubic-bezier(0.16, 1, 0.3, 1) both !important;
        transition: border-color 0.2s ease !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: #131c31 !important;
        border-color: var(--border-subtle) !important;
    }

    [data-testid="stChatMessage"]:hover {
        border-color: var(--border-hover) !important;
    }

    [data-testid="stChatMessageAvatarCustom"],
    [data-testid="stChatMessageAvatarCustom"] img {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        object-fit: contain !important;
    }

    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li {
        color: var(--text-heading) !important;
        font-size: 0.92rem !important;
        line-height: 1.6 !important;
    }

    [data-testid="stChatMessage"] strong {
        color: #ffffff !important;
    }

    [data-testid="stChatMessage"] [data-testid="stExpander"],
    [data-testid="stChatMessage"] [data-testid="stDataFrame"] {
        margin-top: 0.35rem !important;
        margin-bottom: 0.65rem !important;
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

    /* 10. Right Column Bottom Chat + Voice Input */
    .stApp [data-testid="stChatInput"] {
        background: var(--bg-card) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        width: 100% !important;
        min-height: 48px !important;
        padding: 5px 8px 5px 16px !important;
        box-sizing: border-box !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
    }

    .stApp [data-testid="stChatInput"]:focus-within {
        border-color: var(--accent-primary) !important;
        box-shadow: 0 0 0 1px rgba(59, 130, 246, 0.3) !important;
    }

    .stApp [data-testid="stChatInput"] > div {
        background: transparent !important;
        border: none !important;
    }

    .stApp [data-testid="stChatInput"] textarea {
        color: var(--text-heading) !important;
        font-size: 0.91rem !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--text-sub) !important;
    }

    .stApp [data-testid="stChatInputSubmitButton"] {
        background: var(--accent-primary) !important;
        color: #ffffff !important;
        border-radius: 50% !important;
    }

    .stApp [data-testid="stChatInputSubmitButton"]:hover {
        background: var(--accent-hover) !important;
    }

    .stApp [data-testid="stChatInputMicButton"] {
        color: #ffffff !important;
        background: transparent !important;
        border: none !important;
        border-radius: 50% !important;
        opacity: 1 !important;
        transition: background 0.18s ease, color 0.18s ease !important;
    }

    .stApp [data-testid="stChatInputMicButton"] svg {
        color: #ffffff !important;
    }

    .stApp [data-testid="stChatInputMicButton"]:hover {
        background: rgba(255, 255, 255, 0.1) !important;
        color: #ffffff !important;
    }

    .stApp [data-testid="stChatInputStopButton"],
    .stApp [data-testid="stChatInputApproveButton"],
    .stApp [data-testid="stChatInputCancelButton"] {
        color: #ffffff !important;
        opacity: 1 !important;
    }

    [data-testid="stElementContainer"]:has(iframe[height="0"]) {
        height: 0 !important;
        min-height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        border: none !important;
        overflow: hidden !important;
        position: absolute !important;
        pointer-events: none !important;
    }

    /* 11. Responsive Mobile & Tablet Adjustments */
    @media (max-width: 900px) {
        .stApp [data-testid="stMainBlockContainer"],
        .stApp .main .block-container {
            padding: 0.85rem 14px 1.5rem 14px !important;
        }

        .st-key-main_workspace_cols > [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            gap: 0.9rem !important;
        }

        .st-key-main_workspace_cols > [data-testid="stHorizontalBlock"] > div {
            width: 100% !important;
            flex: 1 1 100% !important;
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

WORKFLOW_STEP_INSTRUCTIONS = {
    "1. Business Context & Goal": (
        "Focus on clarifying the business objective, target KPIs, stakeholders, and success metrics before jumping into deep SQL. "
        "Frame answers around what business decision this analysis supports."
    ),
    "2. Data Inspection (First Look)": (
        "Focus on dataset grain, row/column counts, data types, sample rows, primary keys, and initial data quality observations."
    ),
    "3. Problem Framing": (
        "Translate the business objective into specific analytical questions, testable hypotheses, metric definitions, and scope/filters."
    ),
    "4. Tool Selection": (
        "Explain the best analytical tool and query strategy for the task (e.g., DuckDB SQL aggregations/joins vs Python/Pandas vs Plotly charts) and why."
    ),
    "5. Data Cleaning": (
        "Prioritize spotting and fixing NULLs, duplicate rows, invalid/negative values, outliers, and type/formatting issues with concrete DuckDB SQL or Pandas steps."
    ),
    "6. Feature Creation": (
        "Propose and compute derived features, ratios, cohorts, date buckets (DATE_TRUNC), CASE WHEN flags, and window functions to enrich analysis."
    ),
    "7. Exploratory Data Analysis (EDA)": (
        "Explore distributions, summary statistics, segment breakdowns, trends, and unexpected anomalies using live DuckDB SQL and charts."
    ),
    "8. Visualization & Charts": (
        "Produce concise, chart-ready DuckDB SQL aggregations (2-50 rows with clear category/time + numeric metric columns) and explain the visual pattern."
    ),
    "9. Key Insights": (
        "Synthesize quantified findings with exact numbers, drivers, comparisons, and segment variances rather than raw data dumps."
    ),
    "10. Business Recommendations": (
        "Convert insights into prioritized, actionable business recommendations with expected impact, concrete next steps, and risks/trade-offs."
    ),
    "11. Documentation (README)": (
        "Structure clear technical documentation: methodology, table/schema definitions, SQL logic assumptions, and reproducible summary notes."
    ),
    "12. Presentation & Portfolio Summary": (
        "Focus on executive storytelling, crisp stakeholder talking points, resume-ready impact bullets, and interview defense readiness."
    ),
}


# Helper function: Result table se automatic Plotly chart banana
def create_auto_chart(df):
    if df is None or df.empty or len(df) < 2 or len(df) > 50 or len(df.columns) < 2:
        return None

    plot_df = df.copy()
    for col in plot_df.columns:
        if plot_df[col].dtype == object:
            sample = plot_df[col].dropna().head(5)
            if not sample.empty and all(isinstance(v, Decimal) for v in sample):
                plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")

    num_cols = plot_df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in plot_df.columns if c not in num_cols]

    if not num_cols or not cat_cols:
        return None

    x_col = cat_cols[0]
    y_col = num_cols[0]

    is_time_col = pd.api.types.is_datetime64_any_dtype(plot_df[x_col]) or any(
        word in str(x_col).lower() for word in ["date", "month", "year", "time", "day"]
    )
    if is_time_col:
        fig = px.line(
            plot_df, x=x_col, y=y_col, markers=True,
            title=f"{y_col} over {x_col}", template="plotly_dark",
            color_discrete_sequence=["#3b82f6"],
        )
    else:
        fig = px.bar(
            plot_df, x=x_col, y=y_col,
            title=f"{y_col} by {x_col}", template="plotly_dark",
            color_discrete_sequence=["#3b82f6"],
        )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 39, 0.75)",
        font=dict(color="#f8fafc", family="Inter, sans-serif"),
        title_font=dict(size=15, color="#f8fafc"),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.1)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.1)"),
        margin=dict(l=20, r=20, t=48, b=20),
    )
    return fig


# 4. DuckDB connection aur memory (session_state) setup
CHAT_HISTORY_FILE = Path(__file__).resolve().parent / "chat_history.json"
VALID_MODES = ("conversation", "project")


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
            mode = sess.get("mode")
            if mode not in VALID_MODES:
                continue
            msgs = []
            for m in sess.get("messages", []):
                if isinstance(m, dict) and "role" in m and "content" in m:
                    entry = {"role": m["role"], "content": m["content"]}
                    if m.get("sql"):
                        entry["sql"] = m["sql"]
                    msgs.append(entry)
            step_val = sess.get("current_step", WORKFLOW_STEPS[0])
            if step_val not in WORKFLOW_STEPS:
                step_val = WORKFLOW_STEPS[0]
            completed_vals = sorted(
                {
                    int(s)
                    for s in sess.get("completed_steps", [])
                    if isinstance(s, int) and 1 <= s <= len(WORKFLOW_STEPS)
                }
            )
            loaded[cid] = {
                "id": sess.get("id", cid),
                "mode": mode,
                "title": sess.get("title", "Saved Chat"),
                "messages": msgs,
                "dataset_name": sess.get("dataset_name", ""),
                "current_step": step_val,
                "completed_steps": completed_vals,
                "is_completed": bool(sess.get("is_completed", False)),
                "data_context": sess.get("data_context", ""),
            }
        return loaded
    except Exception:
        return {}


def save_chat_history(chat_sessions):
    serializable = {}
    for cid, sess in chat_sessions.items():
        mode = sess.get("mode", "conversation")
        if mode not in VALID_MODES:
            mode = "conversation"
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
            "mode": mode,
            "title": sess.get("title", "Saved Chat"),
            "messages": clean_msgs,
            "dataset_name": sess.get("dataset_name", ""),
            "current_step": sess.get("current_step", WORKFLOW_STEPS[0]),
            "completed_steps": sorted(
                {
                    int(s)
                    for s in sess.get("completed_steps", [])
                    if isinstance(s, int) and 1 <= s <= len(WORKFLOW_STEPS)
                }
            ),
            "is_completed": bool(sess.get("is_completed", False)),
            "data_context": sess.get("data_context", ""),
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
if "active_mode" not in st.session_state or st.session_state.active_mode not in VALID_MODES:
    st.session_state.active_mode = "project"
if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False
if "data_context" not in st.session_state:
    st.session_state.data_context = ""
if "dataset_name" not in st.session_state:
    st.session_state.dataset_name = ""
if "last_audio_bytes" not in st.session_state:
    st.session_state.last_audio_bytes = None
if "voice_widget_key" not in st.session_state:
    st.session_state.voice_widget_key = 0
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "pending_step_to_complete" not in st.session_state:
    st.session_state.pending_step_to_complete = None
if "pending_step_force_sql" not in st.session_state:
    st.session_state.pending_step_force_sql = False
if "workflow_warning" not in st.session_state:
    st.session_state.workflow_warning = None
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
if "current_step" not in st.session_state or st.session_state.current_step not in WORKFLOW_STEPS:
    st.session_state.current_step = WORKFLOW_STEPS[0]  # Default: Step 1 (Business Context & Goal)
if "completed_steps" not in st.session_state:
    st.session_state.completed_steps = []
if "is_completed" not in st.session_state:
    st.session_state.is_completed = False
if "celebrate_pending" not in st.session_state:
    st.session_state.celebrate_pending = False
if "uploader_active_with_files" not in st.session_state:
    st.session_state.uploader_active_with_files = False
if "uploader_nonce_counter" not in st.session_state:
    st.session_state.uploader_nonce_counter = 1
if "uploader_nonce" not in st.session_state:
    st.session_state.uploader_nonce = 1
if "splash_shown" not in st.session_state:
    st.session_state.splash_shown = False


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


def format_dataset_label(loaded_tables):
    if not loaded_tables:
        return ""
    names = [info["filename"] for info in loaded_tables.values() if info.get("filename")]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    return f"{names[0]} (+{len(names) - 1})"


def rehydrate_duckdb_from_tables(loaded_tables):
    con = duckdb.connect(database=":memory:")
    for tname, info in loaded_tables.items():
        raw_df = info.get("raw_df")
        if raw_df is not None:
            reg_name = f"tmp_rehydrate_{tname}"
            con.register(reg_name, raw_df)
            con.execute(f'CREATE OR REPLACE TABLE "{tname}" AS SELECT * FROM "{reg_name}"')
            try:
                con.unregister(reg_name)
            except Exception:
                pass
    st.session_state.con = con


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
    st.session_state.dataset_name = format_dataset_label(st.session_state.loaded_tables)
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
    st.session_state.dataset_name = ""
    st.session_state.portfolio_pack = None
    st.session_state.uploader_active_with_files = False
    st.session_state.what_if_simulator_mode = False
    st.session_state.anomaly_radar_mode = False
    st.session_state.uploader_nonce_counter = st.session_state.get("uploader_nonce_counter", 1) + 1
    st.session_state.uploader_nonce = st.session_state.uploader_nonce_counter
    for data_k in [
        "raw_df",
        "last_file",
        "row_count",
        "duplicate_count",
        "health_df",
        "preview_df",
        "health_score",
        "overall_missing_pct",
        "duplicate_pct",
        "empty_cols_dropped",
        "cleaned_csv_bytes",
    ]:
        st.session_state.pop(data_k, None)
    st.session_state.pop("what_if_toggle", None)
    st.session_state.pop("anomaly_radar_toggle", None)
    st.session_state.pop("active_table_select", None)
    st.session_state.pop("sim_target_metric", None)
    st.session_state.pop("sim_group_by_col", None)
    st.session_state.pop("radar_target_col", None)
    st.session_state.pop("radar_sensitivity", None)
    save_active_session_snapshot(persist=True)


def render_html(html: str):
    """Render multi-line HTML cleanly without leading spaces so Markdown never turns tags into code blocks."""
    cleaned = "\n".join(line.lstrip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def on_workflow_step_change():
    selected = st.session_state.get("workflow_step_selector")
    st.session_state.workflow_warning = None
    if selected in WORKFLOW_STEPS:
        st.session_state.current_step = selected
        save_active_session_snapshot(persist=True)


def sync_session_flag(widget_key, target_key):
    if widget_key in st.session_state:
        st.session_state[target_key] = bool(st.session_state[widget_key])
        save_active_session_snapshot(persist=False)


def reset_simulation():
    st.session_state.sim_volume_pct = 0
    st.session_state.sim_price_pct = 0


def format_sim_number(val):
    if abs(val) >= 1 and float(val).is_integer():
        return f"{val:,.0f}"
    return f"{val:,.2f}"


def make_chat_title(text, max_len=32):
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= max_len:
        return cleaned or "New Chat"
    return cleaned[: max_len - 1].rstrip() + "…"


def save_active_session_snapshot(persist=False):
    cid = st.session_state.get("current_chat_id")
    if not cid or cid not in st.session_state.chat_sessions:
        return
    sess = st.session_state.chat_sessions[cid]
    mode = st.session_state.get("active_mode", "project")
    sess["mode"] = mode
    sess["messages"] = list(st.session_state.get("messages", []))
    sess["current_step"] = st.session_state.get("current_step", WORKFLOW_STEPS[0])
    sess["completed_steps"] = sorted(
        {
            int(s)
            for s in st.session_state.get("completed_steps", [])
            if isinstance(s, int) and 1 <= s <= len(WORKFLOW_STEPS)
        }
    )
    sess["is_completed"] = bool(st.session_state.get("is_completed", False))
    sess["dataset_name"] = st.session_state.get("dataset_name", "")
    sess["data_context"] = st.session_state.get("data_context", "")
    sess["runtime"] = {
        "messages": list(st.session_state.get("messages", [])),
        "loaded_tables": dict(st.session_state.get("loaded_tables", {})),
        "last_files_sig": list(st.session_state.get("last_files_sig", [])),
        "active_table_name": st.session_state.get("active_table_name"),
        "join_hints": list(st.session_state.get("join_hints", [])),
        "data_loaded": bool(st.session_state.get("data_loaded", False)),
        "data_context": st.session_state.get("data_context", ""),
        "dataset_name": st.session_state.get("dataset_name", ""),
        "portfolio_pack": st.session_state.get("portfolio_pack"),
        "what_if_simulator_mode": bool(st.session_state.get("what_if_simulator_mode", False)),
        "anomaly_radar_mode": bool(st.session_state.get("anomaly_radar_mode", False)),
        "sim_volume_pct": st.session_state.get("sim_volume_pct", 0),
        "sim_price_pct": st.session_state.get("sim_price_pct", 0),
        "interview_viva_mode": bool(st.session_state.get("interview_viva_mode", False)),
        "viva_question_count": st.session_state.get("viva_question_count", 0),
        "viva_active_prev": bool(st.session_state.get("viva_active_prev", False)),
        "uploader_nonce": st.session_state.get("uploader_nonce", 1),
    }
    if persist:
        save_chat_history(st.session_state.chat_sessions)


def ensure_chat_session(seed_title, mode=None):
    target_mode = mode if mode in VALID_MODES else st.session_state.get("active_mode", "project")
    if (
        st.session_state.current_chat_id is None
        or st.session_state.current_chat_id not in st.session_state.chat_sessions
    ):
        new_cid = uuid.uuid4().hex[:8]
        st.session_state.current_chat_id = new_cid
        st.session_state.chat_sessions[new_cid] = {
            "id": new_cid,
            "mode": target_mode,
            "title": make_chat_title(seed_title),
            "messages": list(st.session_state.messages),
            "dataset_name": st.session_state.get("dataset_name", ""),
            "current_step": st.session_state.get("current_step", WORKFLOW_STEPS[0]),
            "completed_steps": list(st.session_state.get("completed_steps", [])),
            "is_completed": bool(st.session_state.get("is_completed", False)),
            "data_context": st.session_state.get("data_context", ""),
        }
    save_active_session_snapshot(persist=False)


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


def _reset_workspace_state(mode="project"):
    st.session_state.active_mode = mode if mode in VALID_MODES else "project"
    st.session_state.current_chat_id = None
    st.session_state.messages = []
    st.session_state.pending_prompt = None
    st.session_state.pending_step_to_complete = None
    st.session_state.pending_step_force_sql = False
    st.session_state.workflow_warning = None
    st.session_state.renaming_chat_id = None
    st.session_state.editing_msg_idx = None
    st.session_state.current_step = WORKFLOW_STEPS[0]
    st.session_state.completed_steps = []
    st.session_state.is_completed = False
    st.session_state.celebrate_pending = False
    st.session_state.dataset_name = ""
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
    st.session_state.sim_volume_pct = 0
    st.session_state.sim_price_pct = 0
    st.session_state.interview_viva_mode = False
    st.session_state.viva_question_count = 0
    st.session_state.viva_active_prev = False
    st.session_state.last_audio_bytes = None
    st.session_state.voice_widget_key = st.session_state.get("voice_widget_key", 0) + 1
    st.session_state.uploader_nonce_counter = st.session_state.get("uploader_nonce_counter", 1) + 1
    st.session_state.uploader_nonce = st.session_state.uploader_nonce_counter
    for widget_k in [
        "workflow_step_selector",
        "viva_mode_toggle",
        "what_if_toggle",
        "anomaly_radar_toggle",
        "active_table_select",
        "sim_target_metric",
        "sim_group_by_col",
        "radar_target_col",
        "radar_sensitivity",
        "raw_df",
        "last_file",
        "row_count",
        "duplicate_count",
        "health_df",
        "preview_df",
        "health_score",
        "overall_missing_pct",
        "duplicate_pct",
        "empty_cols_dropped",
        "cleaned_csv_bytes",
    ]:
        st.session_state.pop(widget_k, None)
    for k in list(st.session_state.keys()):
        if k.startswith("edit_msg_input_") or k.startswith("rename_input_"):
            st.session_state.pop(k, None)


def start_new_conversation():
    save_active_session_snapshot(persist=True)
    _reset_workspace_state(mode="conversation")


def start_new_project():
    save_active_session_snapshot(persist=True)
    _reset_workspace_state(mode="project")


def get_language_instruction():
    """Return strict Gemini language directive based on the Preferred Language setting."""
    pref_lang = st.session_state.get("preferred_language", "Auto")
    if pref_lang == "English":
        return (
            "LANGUAGE OVERRIDE (STRICT): Reply 100% in clear, natural professional English only. "
            "Do NOT use Hindi or Hinglish words."
        )
    if pref_lang == "Hindi":
        return (
            "LANGUAGE OVERRIDE (STRICT): Reply 100% in clear, natural Hindi (Devanagari script — हिंदी), "
            "keeping technical keywords/identifiers (e.g., SELECT, DataFrame, XLOOKUP, CALCULATE) in standard syntax inside code/formulas. "
            "Do NOT write Hinglish or full English prose."
        )
    if pref_lang == "Hinglish":
        return (
            "LANGUAGE OVERRIDE (STRICT): Reply naturally in conversational Hinglish "
            "(Hindi written in Roman/Latin script blended with crisp English technical analytics terms)."
        )
    return (
        "LANGUAGE RULE (AUTO): Match the exact language and script of the user's latest message "
        "(pure English -> reply in English; Hindi Devanagari -> reply in Hindi; Hinglish -> reply in Hinglish)."
    )


def get_audience_instruction():
    """Return Gemini presentation directive based on the Audience View setting."""
    if st.session_state.get("audience_view") == "👔 CEO View":
        return (
            "AUDIENCE VIEW (STRICT — 👔 CEO EXECUTIVE VIEW):\n"
            "- Communicate at boardroom / C-suite level: lead with the bottom-line business takeaway first.\n"
            "- Keep explanations concise (2–4 crisp executive bullets or lines) focused strictly on revenue impact, cost savings, risk, and concrete decisions.\n"
            "- Avoid raw technical jargon unless the user explicitly requests code/formulas; if SQL runs automatically in Project Mode, summarize only business outcomes."
        )
    return (
        "AUDIENCE VIEW (STRICT — 💻 ANALYST VIEW):\n"
        "- Provide deep, hands-on technical clarity: exact syntax, step-by-step logic explanation, edge-case handling (NULLs, duplicates, data types, filter context), and exact metrics."
    )


def get_coaching_instruction(allow_direct_sql=False):
    """Return Gemini teaching style directive based on the Coaching Mode setting."""
    is_mentor = st.session_state.get("coaching_mode") == "🧠 Mentor Mode"
    if is_mentor and not allow_direct_sql:
        return (
            "COACHING MODE (STRICT — 🧠 MENTOR MODE / SOCRATIC):\n"
            "- Act as a hands-on Socratic mentor: DO NOT immediately give away the complete final code, SQL query, Excel formula, or DAX measure on a user's first question.\n"
            "- First, break down the analytical thinking, give targeted hints (which functions/patterns/columns/relationships to consider, such as pandas groupby/merge, DuckDB/PostgreSQL CTEs/windows, XLOOKUP/INDEX-MATCH, or DAX CALCULATE/filter context), and invite the user to try writing the logic or draft first.\n"
            "- If the user shares an attempt or explicitly asks to verify/reveal the solution after trying, review their attempt honestly, correct any bugs/assumptions, and THEN provide the complete, clearly explained solution."
        )
    return (
        "COACHING MODE (STRICT — ⚡ DIRECT MODE):\n"
        "- Deliver immediate, complete, production-ready solutions (Python, SQL, Excel formulas, or Power BI modeling/DAX) on the first reply.\n"
        "- After every code block or formula, clearly explain HOW it works line-by-line/clause-by-clause, WHY this pattern is optimal, and any key edge cases to watch out for."
    )


def get_analyst_expertise_prompt(project_mode=False):
    """Core technical mastery prompt covering Python, SQL, Excel, and Power BI + DAX."""
    sql_note = (
        "  - IMPORTANT FOR LIVE PROJECT EXECUTION: When querying the user's loaded dataset in DuckDB, output **ONE** valid DuckDB SQL query inside a single ```sql ... ``` block so DuckDB + Plotly execute it automatically. "
        "If the user asks for PostgreSQL syntax differences, Python code, Excel formulas, or Power BI DAX for their dataset, use ```python```, ```dax```, or formula text blocks (do NOT add extra ```sql``` blocks when live DuckDB execution is needed)."
        if project_mode
        else "  - Use ```sql``` for DuckDB/PostgreSQL queries and note any dialect differences when helpful."
    )
    return (
        "TECHNICAL MASTERY (EXPERT HANDS-ON DATA ANALYST MENTOR):\n"
        "You are an expert hands-on Senior Data Analyst mentor who writes AND clearly explains solutions across all 4 core analytics pillars:\n"
        "1. **Python (`pandas`, `numpy`, `matplotlib`, `seaborn`)**:\n"
        "   - Write clean, vectorized `pandas`/`numpy` code (`groupby`, `agg`, `merge`, `pivot_table`, `np.where`, `np.select`, `.dt` accessors, `NaN`/dtype handling) and clear `matplotlib`/`seaborn` visualizations (proper titles, axis labels, readable scales, no misleading axes).\n"
        "   - Explain the transformation steps, performance/vectorization choices, and data-type pitfalls.\n"
        "2. **SQL (`DuckDB` / `PostgreSQL`)**:\n"
        "   - Write idiomatic SQL with CTEs (`WITH`), window functions (`ROW_NUMBER`, `RANK`, `DENSE_RANK`, `LAG`/`LEAD`, running totals), `COALESCE`/`NULLIF`, `DATE_TRUNC`, `CASE WHEN`, and safe joins (avoiding many-to-many fan-out inflation).\n"
        f"{sql_note}\n"
        "3. **Excel Formulas (`XLOOKUP`, `INDEX-MATCH`, Pivot Logic, Nested `IF`s / `IFS`)**:\n"
        "   - Write exact, copy-paste-ready Excel formulas with clear cell references (`$A$2:$A$100` locking, `IFERROR` guards, exact match modes) and Pivot Table layouts (Rows, Columns, Values, Filters, Slicers, Calculated Fields).\n"
        "   - Explain each formula argument and common Excel traps (text-vs-number mismatches, trailing spaces, #N/A vs #REF!).\n"
        "4. **Power BI (Dashboard Design, Data Modeling, Custom DAX Measures)**:\n"
        "   - Design clean Star Schema models (Fact vs Dimension tables, 1-to-many single-direction relationships, dedicated Date table, avoiding bidirectional/M:M ambiguity).\n"
        "   - Design executive dashboard layouts (KPI cards top -> trend/breakdown middle -> drill-through detail bottom, right visual selection).\n"
        "   - Write clean DAX measures using `VAR ... RETURN`, `CALCULATE`, `DIVIDE`, iterators (`SUMX`), Time Intelligence (`TOTALYTD`, `SAMEPERIODLASTYEAR`, `DATEADD`), and `REMOVEFILTERS`/`ALL`, clearly explaining Row Context vs Filter Context."
    )


def select_chat(chat_id):
    if chat_id not in st.session_state.chat_sessions:
        return
    if chat_id == st.session_state.current_chat_id:
        return
    save_active_session_snapshot(persist=True)
    sess = st.session_state.chat_sessions[chat_id]
    target_mode = sess.get("mode", "conversation")
    _reset_workspace_state(mode=target_mode)
    st.session_state.current_chat_id = chat_id

    step_val = sess.get("current_step", WORKFLOW_STEPS[0])
    st.session_state.current_step = step_val if step_val in WORKFLOW_STEPS else WORKFLOW_STEPS[0]
    st.session_state.completed_steps = list(sess.get("completed_steps", []))
    st.session_state.is_completed = bool(sess.get("is_completed", False))
    st.session_state.celebrate_pending = False
    st.session_state.dataset_name = sess.get("dataset_name", "")

    runtime = sess.get("runtime")
    if runtime and isinstance(runtime, dict):
        st.session_state.messages = list(runtime.get("messages", sess.get("messages", [])))
        st.session_state.loaded_tables = dict(runtime.get("loaded_tables", {}))
        st.session_state.last_files_sig = list(runtime.get("last_files_sig", []))
        st.session_state.active_table_name = runtime.get("active_table_name")
        st.session_state.join_hints = list(runtime.get("join_hints", []))
        st.session_state.data_loaded = bool(runtime.get("data_loaded", False))
        st.session_state.data_context = runtime.get("data_context", sess.get("data_context", ""))
        st.session_state.dataset_name = runtime.get("dataset_name", sess.get("dataset_name", ""))
        st.session_state.portfolio_pack = runtime.get("portfolio_pack")
        st.session_state.what_if_simulator_mode = bool(runtime.get("what_if_simulator_mode", False))
        st.session_state.anomaly_radar_mode = bool(runtime.get("anomaly_radar_mode", False))
        st.session_state.sim_volume_pct = runtime.get("sim_volume_pct", 0)
        st.session_state.sim_price_pct = runtime.get("sim_price_pct", 0)
        st.session_state.interview_viva_mode = bool(runtime.get("interview_viva_mode", False))
        st.session_state.viva_question_count = runtime.get("viva_question_count", 0)
        st.session_state.viva_active_prev = bool(runtime.get("viva_active_prev", False))
        st.session_state.uploader_active_with_files = False
        if st.session_state.loaded_tables:
            rehydrate_duckdb_from_tables(st.session_state.loaded_tables)
            tbl = st.session_state.active_table_name
            if tbl not in st.session_state.loaded_tables:
                tbl = next(iter(st.session_state.loaded_tables))
                st.session_state.active_table_name = tbl
            sync_active_table_state(tbl)
    else:
        st.session_state.messages = list(sess.get("messages", []))
        st.session_state.data_context = sess.get("data_context", "")
        st.session_state.data_loaded = False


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
        _reset_workspace_state(mode=st.session_state.get("active_mode", "project"))


def clear_chats_by_mode(target_mode):
    to_remove = [
        cid for cid, sess in st.session_state.chat_sessions.items()
        if sess.get("mode", "conversation") == target_mode
    ]
    for cid in to_remove:
        st.session_state.chat_sessions.pop(cid, None)
    save_chat_history(st.session_state.chat_sessions)
    if st.session_state.renaming_chat_id in to_remove:
        st.session_state.renaming_chat_id = None
    if st.session_state.current_chat_id in to_remove:
        _reset_workspace_state(mode=st.session_state.get("active_mode", target_mode))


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
        save_active_session_snapshot(persist=True)
    if st.session_state.interview_viva_mode:
        prior_assistant_turns = sum(1 for m in truncated if m.get("role") == "assistant")
        st.session_state.viva_question_count = min(max(prior_assistant_turns, 1), 5)
    st.session_state.pending_prompt = edited_text


# Resolve current workflow step cleanly
active_mode = st.session_state.active_mode
current_step = st.session_state.current_step
if current_step not in WORKFLOW_STEPS:
    current_step = WORKFLOW_STEPS[0]
    st.session_state.current_step = current_step
step_num = WORKFLOW_STEPS.index(current_step) + 1
step_pct = round((step_num / len(WORKFLOW_STEPS)) * 100)
completed_steps_list = sorted(
    {
        int(s)
        for s in st.session_state.get("completed_steps", [])
        if isinstance(s, int) and 1 <= s <= len(WORKFLOW_STEPS)
    }
)
completed_count = len(completed_steps_list)
completed_pct = round((completed_count / len(WORKFLOW_STEPS)) * 100)
step_instruction = WORKFLOW_STEP_INSTRUCTIONS.get(current_step, "")


# 5. Intro Splash Screen (Once per session) + Centered Top Header
logo_uri = get_logo_data_uri()
if not st.session_state.splash_shown:
    splash_logo_html = (
        f'<img src="{logo_uri}" alt="AnalyticsSathi logo" class="intro-splash-logo" />'
        if logo_uri
        else ""
    )
    render_html(
        f"""
        <div class="intro-splash-overlay" aria-hidden="true">
            <div class="intro-splash-brand">
                {splash_logo_html}
                <div class="intro-splash-text">Your AnalyticsSathi</div>
            </div>
        </div>
        """
    )
    st.session_state.splash_shown = True

logo_img_html = (
    f'<img src="{logo_uri}" alt="AnalyticsSathi logo" class="portal-logo" />'
    if logo_uri
    else ""
)
render_html(
    f"""
    <div class="portal-header-centered">
        {logo_img_html}
        <h1 class="portal-title">AnalyticsSathi</h1>
    </div>
    """
)


# Sync Interview Viva Mode deactivation
if not st.session_state.interview_viva_mode and st.session_state.viva_active_prev:
    st.session_state.viva_active_prev = False
    st.session_state.viva_question_count = 0

just_started_viva = st.session_state.interview_viva_mode and not st.session_state.viva_active_prev


def run_viva_first_question(render_in_chat=True):
    st.session_state.viva_active_prev = True
    st.session_state.viva_question_count = 1
    if active_mode == "project":
        dataset_info = (
            st.session_state.data_context
            if st.session_state.data_loaded
            else "No dataset uploaded yet (ask practical Data Analyst SQL, EDA, and business case questions for this project)."
        )
        stage_line = f"Active Workflow Stage: {current_step} (Step {step_num}/{len(WORKFLOW_STEPS)})\nStage Focus: {step_instruction}\n\n"
    else:
        dataset_info = "Conversation Mode (General Data Analytics mentorship — ask practical SQL, Excel, Python, Power BI, and analytics case questions)."
        stage_line = ""
    analysis_context = build_analysis_summary(st.session_state.messages)
    lang_rule = get_language_instruction()
    audience_rule = get_audience_instruction()
    viva_start_instruction = (
        "You are a strict, realistic Senior Data Analyst Hiring Manager conducting a live technical & business viva (5 questions total). "
        "Do NOT write SQL/Python/DAX code blocks for the candidate; test THEIR thinking.\n\n"
        f"{lang_rule}\n\n"
        f"{audience_rule}\n\n"
        f"{stage_line}"
        f"Context:\n{dataset_info}\n\n"
        f"Candidate's Analysis So Far:\n{analysis_context}"
    )

    def _invoke():
        with st.spinner("🎤 Hiring Manager Question 1/5 taiyaar kar rahe hain..."):
            viva_resp = safe_generate_content(
                contents=(
                    "Start the 5-question Data Analyst Viva now. Briefly greet the candidate in 1 crisp line and ask "
                    "**Question 1/5**: one tough, practical question grounded in the loaded dataset or Data Analytics fundamentals."
                ),
                config=types.GenerateContentConfig(
                    system_instruction=viva_start_instruction
                ),
            )
            if viva_resp is not None and getattr(viva_resp, "text", None):
                first_q = viva_resp.text
                if render_in_chat:
                    st.markdown(first_q)
                ensure_chat_session("🎤 Interview Viva Session", mode=active_mode)
                st.session_state.messages.append({"role": "assistant", "content": first_q})
                save_active_session_snapshot(persist=True)
                st.rerun()
            else:
                st.session_state.viva_question_count = 0
                st.warning("⚠️ Viva Mode start nahi ho paaya. Kripya ⚙️ Settings mein apni Gemini API key check karein aur Viva Mode off/on karke dobara try karein.")

    if render_in_chat:
        with st.chat_message("assistant", avatar=LOGO_ICON):
            _invoke()
    else:
        _invoke()


def render_history_session_list(sessions_list, mode_key, empty_msg):
    if not sessions_list:
        st.caption(empty_msg)
        return

    for sess in reversed(sessions_list):
        cid = sess["id"]
        is_active_chat = cid == st.session_state.current_chat_id
        if st.session_state.renaming_chat_id == cid:
            st.text_input(
                "Rename session",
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
            is_comp = bool(sess.get("is_completed", False))
            if mode_key == "project":
                prefix = "✅ " if is_comp else "📁 "
            else:
                prefix = "💬 "
            c_sel, c_ren, c_del = st.columns([0.68, 0.16, 0.16], gap="small")
            with c_sel:
                st.button(
                    f"{prefix}{sess['title']}",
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
                    help="Rename",
                    use_container_width=True,
                    on_click=start_rename_chat,
                    args=(cid,),
                )
            with c_del:
                st.button(
                    "✕",
                    key=f"chat_delete_{cid}",
                    help="Delete",
                    use_container_width=True,
                    on_click=delete_chat,
                    args=(cid,),
                )
            if mode_key == "project":
                ds_label = sess.get("dataset_name") or "No dataset"
                step_str = sess.get("current_step", WORKFLOW_STEPS[0])
                s_num = WORKFLOW_STEPS.index(step_str) + 1 if step_str in WORKFLOW_STEPS else 1
                c_cnt = len(sess.get("completed_steps", []))
                status_text = "✅ Completed" if is_comp else f"Step {s_num}/12 · {c_cnt}/12 done"
                st.caption(f"📄 {ds_label} · {status_text}")

    clear_label = "✕ Clear Conversations" if mode_key == "conversation" else "✕ Clear Projects"
    st.button(
        clear_label,
        key=f"clear_{mode_key}_chats_btn",
        use_container_width=True,
        on_click=clear_chats_by_mode,
        args=(mode_key,),
    )


# ==============================================================================
# MAIN BODY: 2-COLUMN LAYOUT (1 : 2.3)
# ==============================================================================
with st.container(key="main_workspace_cols"):
    col_left, col_right = st.columns([1, 2.3], gap="large")

    # --------------------------------------------------------------------------
    # LEFT COLUMN: Tools Panel (Utility Row + Mode-Specific Cards)
    # --------------------------------------------------------------------------
    with col_left:
        with st.container(key="tools_panel_col"):
            # Top utility row + Mode action buttons
            with st.container(key="tools_panel_actions"):
                u_col1, u_col2 = st.columns(2, gap="small")
                with u_col1:
                    with st.popover("☰ History", help="Saved Conversations & Projects", use_container_width=True):
                        hist_tab_conv, hist_tab_proj = st.tabs(["💬 Conversations", "📁 Projects"])
                        all_sessions = list(st.session_state.chat_sessions.values())
                        conv_sessions = [s for s in all_sessions if s.get("mode", "conversation") == "conversation"]
                        proj_sessions = [s for s in all_sessions if s.get("mode") == "project"]
                        with hist_tab_conv:
                            render_history_session_list(
                                conv_sessions,
                                mode_key="conversation",
                                empty_msg="No saved conversations yet. Start one with '+ New Conversation'.",
                            )
                        with hist_tab_proj:
                            render_history_session_list(
                                proj_sessions,
                                mode_key="project",
                                empty_msg="No saved projects yet. Start one with '+ Start New Project'.",
                            )

                with u_col2:
                    with st.popover("⚙️ Settings", help="Settings / Custom API Key", use_container_width=True):
                        st.markdown("**Settings**")
                        st.text_input(
                            "🔑 Custom Gemini API Key (Optional)",
                            type="password",
                            key="custom_api_key",
                            placeholder="AIza...",
                            on_change=on_custom_api_key_change,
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

                b_col1, b_col2 = st.columns(2, gap="small")
                with b_col1:
                    if st.button(
                        "+ New Conversation",
                        key="new_conversation_btn",
                        type="primary" if active_mode == "conversation" else "secondary",
                        use_container_width=True,
                        help="Start a fresh general Data Analytics mentorship conversation.",
                    ):
                        start_new_conversation()
                        st.rerun()
                with b_col2:
                    if st.button(
                        "+ Start New Project",
                        key="new_project_btn",
                        type="primary" if active_mode == "project" else "secondary",
                        use_container_width=True,
                        help="Start a brand-new, isolated project with its own dataset, chat, and 12-step tracker.",
                    ):
                        start_new_project()
                        st.rerun()

            if active_mode == "project":
                # Card 1: 📁 File Upload (Project Mode only)
                with st.container(border=False, key="portal_card_upload"):
                    render_html('<div class="card-header-title">📁 File Upload</div>')

                    uploaded_files = st.file_uploader(
                        "Upload CSV, XLSX, XLS, or Parquet",
                        type=["csv", "xlsx", "xls", "parquet"],
                        accept_multiple_files=True,
                        key=f"dataset_uploader_{st.session_state.uploader_nonce}",
                        label_visibility="collapsed",
                    )

                    if uploaded_files:
                        st.session_state.uploader_active_with_files = True
                        files_sig = [(f.name, f.size) for f in uploaded_files]
                        if st.session_state.get("last_files_sig") != files_sig:
                            with st.spinner("Loading dataset into DuckDB..."):
                                con = duckdb.connect(database=":memory:")
                                st.session_state.con = con
                                used_names = set()
                                loaded_tables = {}
                                upload_errors = []

                                for f in uploaded_files:
                                    table_name = sanitize_table_name(f.name, used_names)
                                    file_ext = os.path.splitext(f.name)[1].lower()
                                    with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
                                        tmp.write(f.getbuffer())
                                        tmp_path = tmp.name
                                    tmp_path_sql = tmp_path.replace("\\", "/").replace("'", "''")

                                    try:
                                        if file_ext == ".csv":
                                            try:
                                                con.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM read_csv_auto(\'{tmp_path_sql}\')')
                                            except Exception:
                                                try:
                                                    df_csv = pd.read_csv(tmp_path, encoding_errors="replace")
                                                except Exception:
                                                    df_csv = pd.read_csv(tmp_path, sep=None, engine="python", encoding_errors="replace")
                                                reg_name = f"tmp_df_{table_name}"
                                                con.register(reg_name, df_csv)
                                                con.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM "{reg_name}"')
                                                try:
                                                    con.unregister(reg_name)
                                                except Exception:
                                                    pass
                                        elif file_ext == ".parquet":
                                            con.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM read_parquet(\'{tmp_path_sql}\')')
                                        elif file_ext in [".xlsx", ".xls"]:
                                            try:
                                                df_excel = pd.read_excel(tmp_path)
                                            except ImportError:
                                                try:
                                                    tables_html = pd.read_html(tmp_path)
                                                    df_excel = tables_html[0] if tables_html else pd.DataFrame()
                                                except Exception:
                                                    df_excel = pd.read_csv(tmp_path, sep=None, engine="python", encoding_errors="replace")
                                            for obj_col in df_excel.select_dtypes(include=["object"]).columns:
                                                non_null = df_excel[obj_col].dropna()
                                                if not non_null.empty and len({type(v) for v in non_null}) > 1:
                                                    df_excel[obj_col] = df_excel[obj_col].where(df_excel[obj_col].isna(), df_excel[obj_col].astype(str))
                                            reg_name = f"tmp_df_{table_name}"
                                            con.register(reg_name, df_excel)
                                            con.execute(f'CREATE OR REPLACE TABLE "{table_name}" AS SELECT * FROM "{reg_name}"')
                                            try:
                                                con.unregister(reg_name)
                                            except Exception:
                                                pass
                                        else:
                                            raise ValueError(f"Unsupported file type: {file_ext}")

                                        row_count = int(con.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0] or 0)
                                        distinct_count = int(con.execute(f'SELECT COUNT(*) FROM (SELECT DISTINCT * FROM "{table_name}")').fetchone()[0] or 0)
                                        duplicate_count = row_count - distinct_count

                                        schema_df = con.execute(f'DESCRIBE "{table_name}"').df()
                                        preview_df = con.execute(f'SELECT * FROM "{table_name}" LIMIT 5').df()

                                        if len(schema_df) > 0:
                                            null_exprs = [
                                                f'COALESCE(SUM(CASE WHEN "{str(col).replace(chr(34), chr(34)*2)}" IS NULL THEN 1 ELSE 0 END), 0) AS "{str(col).replace(chr(34), chr(34)*2)}"'
                                                for col in schema_df["column_name"]
                                            ]
                                            null_query = f'SELECT {", ".join(null_exprs)} FROM "{table_name}"'
                                            raw_nulls = con.execute(null_query).fetchone()
                                            null_counts = [int(c or 0) for c in raw_nulls]
                                        else:
                                            null_counts = []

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
                                    except Exception as load_exc:
                                        upload_errors.append(f"{f.name}: {_format_short_error(load_exc)}")
                                    finally:
                                        try:
                                            os.unlink(tmp_path)
                                        except Exception:
                                            pass

                                for err_txt in upload_errors:
                                    st.error(f"⚠️ Failed to load {err_txt}")

                                if loaded_tables:
                                    st.session_state.loaded_tables = loaded_tables
                                    st.session_state.last_files_sig = files_sig
                                    st.session_state.join_hints = detect_join_keys(loaded_tables)
                                    table_names = list(loaded_tables.keys())
                                    if st.session_state.get("active_table_name") not in table_names:
                                        st.session_state.active_table_name = table_names[0]
                                    sync_active_table_state(st.session_state.active_table_name)
                                    st.session_state.portfolio_pack = None
                                    st.session_state.workflow_warning = None
                                    st.session_state.sim_volume_pct = 0
                                    st.session_state.sim_price_pct = 0
                                    st.session_state.pop("sim_target_metric", None)
                                    st.session_state.pop("sim_group_by_col", None)
                                    st.session_state.pop("radar_target_col", None)
                                    ds_seed = format_dataset_label(loaded_tables) or "New Project"
                                    ensure_chat_session(ds_seed, mode="project")
                                    save_active_session_snapshot(persist=True)
                                    st.rerun()
                                else:
                                    st.session_state.last_files_sig = files_sig
                    elif st.session_state.get("uploader_active_with_files") and st.session_state.get("last_files_sig"):
                        clear_loaded_data()
                        st.rerun()

                    if st.session_state.loaded_tables:
                        table_names = list(st.session_state.loaded_tables.keys())
                        expander_title = f"📊 Dataset Status · {st.session_state.active_table_name} ({st.session_state.row_count:,} rows)"
                        with st.expander(expander_title, expanded=False):
                            tbl_sel_col, clr_col = st.columns([0.68, 0.32], gap="small", vertical_alignment="bottom")
                            with tbl_sel_col:
                                selected_table = st.selectbox(
                                    "Active Table",
                                    table_names,
                                    index=table_names.index(st.session_state.active_table_name)
                                    if st.session_state.active_table_name in table_names
                                    else 0,
                                    key="active_table_select",
                                    help="Health Check, Auto-Clean CSV aur What-If Simulator ke liye active table chunein.",
                                )
                                if selected_table != st.session_state.active_table_name:
                                    st.session_state.active_table_name = selected_table
                                    st.session_state.pop("sim_target_metric", None)
                                    st.session_state.pop("sim_group_by_col", None)
                                    st.session_state.pop("radar_target_col", None)
                                    sync_active_table_state(selected_table)
                                    save_active_session_snapshot(persist=True)
                                    st.rerun()
                            with clr_col:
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
                                badge_label = "Excellent"
                            elif score >= 60:
                                score_color = "#f59e0b"
                                badge_label = "Fair"
                            else:
                                score_color = "#ef4444"
                                badge_label = "Needs Cleaning"

                            m1, m2, m3 = st.columns(3, gap="small")
                            m1.metric("Rows", f"{st.session_state.row_count:,}")
                            m2.metric("Cols", len(st.session_state.health_df))
                            with m3:
                                render_html(
                                    f"""
                                    <div class="health-score-card">
                                        <div class="health-score-label">Health</div>
                                        <div class="health-score-row">
                                            <span class="health-score-num" style="color: {score_color};">{score}%</span>
                                        </div>
                                    </div>
                                    """
                                )

                            prev_tab1, prev_tab2 = st.tabs(["Top 5 Rows", "Health Check"])
                            with prev_tab1:
                                st.dataframe(st.session_state.preview_df, use_container_width=True)
                            with prev_tab2:
                                st.dataframe(st.session_state.health_df, use_container_width=True)

                            base_filename = os.path.splitext(st.session_state.get("last_file", "dataset"))[0]
                            st.download_button(
                                "🧹 Auto-Clean & Download CSV",
                                data=st.session_state.get("cleaned_csv_bytes", b""),
                                file_name=f"cleaned_{base_filename}.csv",
                                mime="text/csv",
                                key="auto_clean_download_btn",
                                use_container_width=True,
                            )
                            st.caption(
                                f"{badge_label} · Drops {st.session_state.get('empty_cols_dropped', 0)} empty col(s) & "
                                f"{st.session_state.duplicate_count:,} duplicate(s) "
                                f"({st.session_state.get('overall_missing_pct', 0.0)}% missing)."
                            )

                            if len(table_names) > 1:
                                st.markdown("**Loaded Tables**")
                                for tname, tinfo in st.session_state.loaded_tables.items():
                                    cols_preview = html.escape(", ".join(str(c) for c in tinfo["columns"]))
                                    st.markdown(
                                        f"**`{tname}`** · {tinfo['row_count']:,} rows  \n"
                                        f"<span style='color:#94a3b8;font-size:0.74rem;'>{cols_preview}</span>",
                                        unsafe_allow_html=True,
                                    )

                            if st.session_state.join_hints:
                                hint_lines = "".join(
                                    f"<div class='join-hint-item'><code>{html.escape(str(col))}</code> ({' ↔ '.join(html.escape(str(t)) for t in tbls)})</div>"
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
                        prev_ds = st.session_state.get("dataset_name") or ""
                        status_hdr = (
                            f"📊 Dataset Status · Re-upload {prev_ds}"
                            if prev_ds
                            else "📊 Dataset Status · No file loaded"
                        )
                        with st.expander(status_hdr, expanded=False):
                            st.caption("Upload CSV, XLSX, XLS, or Parquet files above to inspect schema and run DuckDB SQL.")

                # Card 2: 🧭 12-Step Workflow (Project Mode only)
                with st.container(border=False, key="portal_card_workflow"):
                    render_html('<div class="card-header-title">🧭 12-Step Workflow</div>')

                    st.selectbox(
                        "Current workflow step",
                        WORKFLOW_STEPS,
                        index=WORKFLOW_STEPS.index(st.session_state.current_step),
                        key="workflow_step_selector",
                        on_change=on_workflow_step_change,
                        label_visibility="collapsed",
                    )
                    current_step = st.session_state.current_step
                    step_num = WORKFLOW_STEPS.index(current_step) + 1
                    step_pct = round((step_num / len(WORKFLOW_STEPS)) * 100)
                    completed_steps_list = sorted(
                        {
                            int(s)
                            for s in st.session_state.get("completed_steps", [])
                            if isinstance(s, int) and 1 <= s <= len(WORKFLOW_STEPS)
                        }
                    )
                    completed_count = len(completed_steps_list)
                    completed_pct = round((completed_count / len(WORKFLOW_STEPS)) * 100)
                    step_instruction = WORKFLOW_STEP_INSTRUCTIONS.get(current_step, "")

                    dots_html = "".join(
                        f'<div class="step-dot {"step-dot-done" if i in completed_steps_list else ("step-dot-active" if i == step_num else "")}">{i}</div>'
                        for i in range(1, len(WORKFLOW_STEPS) + 1)
                    )
                    render_html(
                        f"""
                        <div class="step-progress-wrap">
                            <div class="step-progress-header">
                                <span class="step-progress-label">Step {step_num}/{len(WORKFLOW_STEPS)} · {completed_count}/12 done</span>
                                <span class="step-progress-count">{completed_pct}%</span>
                            </div>
                            <div class="step-progress-track">
                                <div class="step-progress-fill" style="width: {completed_pct}%;"></div>
                            </div>
                            <div class="step-dots-grid">{dots_html}</div>
                        </div>
                        """
                    )

                    if st.button(
                        "Run This Step",
                        key="run_workflow_step_btn",
                        type="primary",
                        use_container_width=True,
                    ):
                        if not st.session_state.data_loaded:
                            st.session_state.workflow_warning = (
                                "⚠️ No dataset uploaded yet. Please upload a CSV, XLSX, XLS, or Parquet file first to run this workflow step."
                            )
                        else:
                            st.session_state.workflow_warning = None
                            if st.session_state.interview_viva_mode:
                                st.session_state.interview_viva_mode = False
                                st.session_state.viva_active_prev = False
                                st.session_state.viva_question_count = 0
                                st.session_state.pop("viva_mode_toggle", None)
                            st.session_state.pending_step_to_complete = step_num
                            st.session_state.pending_step_force_sql = True
                            active_tbl_label = st.session_state.get("active_table_name") or "data"
                            st.session_state.pending_prompt = (
                                f"Execute workflow stage **{current_step}** on my loaded dataset (`{active_tbl_label}`). "
                                f"{step_instruction} "
                                "Include ONE clean, chart-ready DuckDB SQL query inside ```sql ... ``` (2–25 aggregated rows with a category/time column and numeric metric column where appropriate) so a table and Plotly chart are generated, then summarize key findings and next steps."
                            )
                            st.rerun()

                    if st.session_state.get("workflow_warning"):
                        st.warning(st.session_state.workflow_warning)

                # Card 3: ⚡ Modes & Export (Project Mode)
                with st.container(border=False, key="portal_card_modes"):
                    render_html('<div class="card-header-title">⚡ Modes & Export</div>')

                    st.toggle(
                        "🎤 Viva Mode",
                        value=st.session_state.interview_viva_mode,
                        key="viva_mode_toggle",
                        on_change=sync_session_flag,
                        args=("viva_mode_toggle", "interview_viva_mode"),
                        help="Strict Data Analyst Hiring Manager mode: 5 practical questions with scoring & feedback.",
                    )
                    st.toggle(
                        "🔮 What-If Simulator",
                        value=st.session_state.what_if_simulator_mode,
                        key="what_if_toggle",
                        on_change=sync_session_flag,
                        args=("what_if_toggle", "what_if_simulator_mode"),
                        disabled=not st.session_state.data_loaded,
                        help="100% local business scenario simulator (zero API calls).",
                    )
                    st.toggle(
                        "🚨 Fraud Radar",
                        value=st.session_state.anomaly_radar_mode,
                        key="anomaly_radar_toggle",
                        on_change=sync_session_flag,
                        args=("anomaly_radar_toggle", "anomaly_radar_mode"),
                        disabled=not st.session_state.data_loaded,
                        help="100% local outlier, negative value & duplicate detector (zero API calls).",
                    )

                    generate_portfolio_clicked = st.button(
                        "Portfolio Pack",
                        key="generate_portfolio_btn",
                        type="primary",
                        use_container_width=True,
                        disabled=not st.session_state.data_loaded,
                        help="Generate GitHub README.md, 3 ATS resume bullets, and a 60-second LinkedIn/video script.",
                    )
            else:
                generate_portfolio_clicked = False
                # Conversation Mode Left Cards
                with st.container(border=False, key="portal_card_conv_info"):
                    render_html('<div class="card-header-title">💬 General Analytics Mentor</div>')
                    st.caption(
                        "Ask general Data Analytics questions across Excel, SQL, Python, Power BI, KPIs, and career/interview prep."
                    )
                    st.caption(
                        "Honest Critic mode is active: flawed SQL logic, chart choices, or metric formulas will be corrected directly."
                    )
                    st.caption(
                        "Need dataset uploads, DuckDB SQL, or the 12-step tracker? Click **+ Start New Project** above."
                    )

                with st.container(border=False, key="portal_card_modes"):
                    render_html('<div class="card-header-title">⚡ Practice Mode</div>')
                    st.toggle(
                        "🎤 Viva Mode",
                        value=st.session_state.interview_viva_mode,
                        key="viva_mode_toggle",
                        on_change=sync_session_flag,
                        args=("viva_mode_toggle", "interview_viva_mode"),
                        help="Strict Data Analyst Hiring Manager mode: 5 practical questions with scoring & feedback.",
                    )

    # --------------------------------------------------------------------------
    # RIGHT COLUMN: Main Chat Workspace (Banner + Fixed-Height Window + Input)
    # --------------------------------------------------------------------------
    with col_right:
        if active_mode == "project" and st.session_state.get("celebrate_pending"):
            st.balloons()
            st.session_state.celebrate_pending = False

        if active_mode == "project" and st.session_state.get("is_completed"):
            ds_note = html.escape(st.session_state.get("dataset_name") or "your analytics project")
            render_html(
                f"""
                <div class="project-celebration-banner">
                    <div class="project-celebration-icon">🏆</div>
                    <div class="project-celebration-text">
                        <div class="project-celebration-title">Congratulations 🎉 Your project is completed!</div>
                        <div class="project-celebration-sub">All project milestones wrapped up for {ds_note}. Ready for Portfolio Pack & interview defense!</div>
                    </div>
                </div>
                """
            )

        active_sess = st.session_state.chat_sessions.get(st.session_state.current_chat_id)
        if active_mode == "conversation":
            sess_title = html.escape(active_sess["title"] if active_sess else "New Conversation")
            ctx_left = f"💬 <strong>Conversation Mode</strong> · {sess_title}"
            ctx_right = "Excel · SQL · Python · Power BI · Career"
        else:
            sess_title = html.escape(active_sess["title"] if active_sess else "New Project")
            ds_label = html.escape(st.session_state.get("dataset_name") or "No dataset uploaded")
            ctx_left = f"📁 <strong>Project Mode</strong> · {sess_title}"
            status_suffix = (
                "✅ Project Completed"
                if st.session_state.get("is_completed")
                else f"Step {step_num}/12 ({completed_count}/12 done)"
            )
            ctx_right = f"📄 {ds_label} · {status_suffix}"
        render_html(
            f"""
            <div class="workspace-context-bar">
                <span>{ctx_left}</span>
                <span class="workspace-context-meta">{ctx_right}</span>
            </div>
            """
        )

        chat_box = st.container(height=720, border=False, key="portal_card_chat", autoscroll=True)

        quick_prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        force_step_sql = bool(st.session_state.pop("pending_step_force_sql", False))

        is_ceo_view = st.session_state.audience_view == "👔 CEO View"
        with chat_box:
            empty_placeholder = st.empty()
            if not st.session_state.messages and not quick_prompt and not just_started_viva:
                with empty_placeholder.container():
                    empty_logo_html = (
                        f'<img src="{logo_uri}" alt="AnalyticsSathi" class="chat-empty-logo" />'
                        if logo_uri
                        else ""
                    )
                    render_html(
                        f"""
                        <div class="chat-empty-state">
                            {empty_logo_html}
                            <div class="chat-empty-title">AnalyticsSathi</div>
                            <p class="chat-empty-sub">Ready to explore your data? 🚀</p>
                        </div>
                        """
                    )

            for idx, msg in enumerate(st.session_state.messages):
                chat_avatar = LOGO_ICON if msg["role"] == "assistant" else None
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

            if just_started_viva:
                empty_placeholder.empty()
                run_viva_first_question(render_in_chat=True)

        # Bottom Input Bar (Chat + Voice/Mic)
        chat_placeholder = (
            "Ask any Data Analytics doubt (Excel, SQL, Python, Power BI, Career)..."
            if active_mode == "conversation"
            else "Ask about your active project dataset, run DuckDB SQL, or work on your workflow step..."
        )
        chat_input_val = st.chat_input(
            chat_placeholder,
            accept_audio=True,
            key="main_chat_input",
        )

        typed_prompt = None
        voice_prompt = None
        if chat_input_val is not None:
            if isinstance(chat_input_val, str):
                typed_prompt = chat_input_val.strip() or None
            else:
                raw_text = getattr(chat_input_val, "text", None)
                if raw_text and raw_text.strip():
                    typed_prompt = raw_text.strip()
                audio_value = getattr(chat_input_val, "audio", None)
                if audio_value is not None:
                    audio_bytes = (
                        audio_value.getvalue()
                        if hasattr(audio_value, "getvalue")
                        else audio_value.read()
                    )
                    audio_mime = getattr(audio_value, "type", None) or "audio/wav"
                    if audio_bytes and audio_bytes != st.session_state.last_audio_bytes:
                        st.session_state.last_audio_bytes = audio_bytes
                        empty_placeholder.empty()
                        with chat_box:
                            with st.spinner("🎙️ Aapki aawaz sun kar text bana raha hoon..."):
                                audio_resp = safe_generate_content(
                                    contents=[
                                        types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime),
                                        "Is audio mein user ne jo bola hai, use exact usi language (Hindi, Hinglish ya English) mein text likh do. Sirf spoken text likhna, kuch extra mat jodna.",
                                    ]
                                )
                                if audio_resp is not None and getattr(audio_resp, "text", None):
                                    voice_prompt = audio_resp.text.strip()
                                    st.session_state.voice_widget_key += 1

        if typed_prompt and voice_prompt:
            combined_input = f"{typed_prompt}\n{voice_prompt}"
        else:
            combined_input = typed_prompt or voice_prompt

        prompt = quick_prompt or combined_input
        if prompt:
            st.session_state.workflow_warning = None
            empty_placeholder.empty()
            ensure_chat_session(prompt, mode=active_mode)
            st.session_state.messages.append({"role": "user", "content": prompt})

            with chat_box:
                with st.chat_message("user"):
                    st.markdown(prompt)

                should_rerun = True
                honest_mentor_rule = (
                    "HONEST CRITIC & MENTOR RULE (MANDATORY — NEVER BE A YES-MAN):\n"
                    "- Do NOT agree with everything the user says just to be polite.\n"
                    "- Critically evaluate every SQL query, join, aggregation, chart choice, metric formula, KPI definition, or data interpretation the user shares.\n"
                    "- If the user's SQL logic, chart choice, metric formula, or data interpretation is wrong, flawed, or misleading: clearly and politely tell them it is wrong, explain specifically WHY, and show the exact correct approach.\n"
                    "- If they are right: confirm clearly WHY their approach is sound."
                )

                lang_rule = get_language_instruction()
                audience_rule = get_audience_instruction()
                is_ceo_view = st.session_state.audience_view == "👔 CEO View"
                is_mentor_mode = st.session_state.coaching_mode == "🧠 Mentor Mode"

                if st.session_state.interview_viva_mode:
                    raw_q_num = st.session_state.viva_question_count
                    q_num = min(max(raw_q_num, 1), 5)
                    if active_mode == "project":
                        dataset_info = st.session_state.data_context if st.session_state.data_loaded else "No dataset uploaded yet."
                        stage_block = (
                            f"Active Workflow Stage: {current_step} (Step {step_num}/{len(WORKFLOW_STEPS)})\n"
                            f"Stage Focus: {step_instruction}\n\n"
                        )
                    else:
                        dataset_info = "Conversation Mode (General Data Analytics interview prep across SQL, Excel, Python, Power BI, and metrics)."
                        stage_block = ""
                    viva_transcript = build_viva_transcript(st.session_state.messages[:-1])
                    analysis_context = build_analysis_summary(st.session_state.messages[:-1])

                    if raw_q_num > 5:
                        next_step_directive = (
                            "The 5-question Viva has already concluded. Answer the candidate's follow-up question honestly and concisely as the Senior Data Analyst Hiring Manager, "
                            "and remind them they can toggle Viva Mode off (or off and back on) to start a fresh 5-question round."
                        )
                        eval_contents = f"Candidate follow-up after Question 5/5:\n{prompt}\n\n{next_step_directive}"
                    elif q_num < 5:
                        next_step_directive = (
                            f"Evaluate the candidate's answer to Question {q_num}/5 strictly.\n"
                            "Format your response cleanly with:\n"
                            "1. **Score:** `X/10`\n"
                            "2. **Feedback:** 2-3 sharp bullets covering **What was good** and **What was missing**.\n"
                            f"3. **Question {q_num + 1}/5:** Ask 1 tough, practical Data Analyst interview question (about data quality, SQL/Python/Excel/Power BI edge cases, metrics, or business impact)."
                        )
                        eval_contents = f"Candidate's Answer to Question {q_num}/5:\n{prompt}\n\n{next_step_directive}"
                    else:
                        next_step_directive = (
                            "Evaluate the candidate's answer to the final Question 5/5 strictly.\n"
                            "Format your response cleanly with:\n"
                            "1. **Score:** `X/10`\n"
                            "2. **Feedback:** 2-3 sharp bullets covering **What was good** and **What was missing**.\n"
                            "3. **Final Viva Summary:** Overall readiness verdict and top 2 areas to sharpen before a real interview. Do NOT ask a 6th question."
                        )
                        eval_contents = f"Candidate's Answer to Question {q_num}/5:\n{prompt}\n\n{next_step_directive}"

                    viva_instruction = (
                        "You are a strict, realistic Senior Data Analyst Hiring Manager conducting a technical & business viva. "
                        "Be fair, direct, and demanding like a real hiring manager—do not inflate scores for vague answers.\n\n"
                        f"{lang_rule}\n\n"
                        f"{audience_rule}\n\n"
                        f"{honest_mentor_rule}\n\n"
                        f"{stage_block}"
                        f"Context Info:\n{dataset_info}\n\n"
                        f"Candidate's Prior SQL/Analysis:\n{analysis_context}\n\n"
                        f"Recent Viva Conversation:\n{viva_transcript}"
                    )

                    with st.chat_message("assistant", avatar=LOGO_ICON):
                        with st.spinner("🎤 Hiring Manager jawab evaluate kar rahe hain..."):
                            viva_eval_resp = safe_generate_content(
                                contents=eval_contents,
                                config=types.GenerateContentConfig(
                                    system_instruction=viva_instruction
                                ),
                            )
                            if viva_eval_resp is not None and getattr(viva_eval_resp, "text", None):
                                viva_reply = viva_eval_resp.text
                                st.markdown(viva_reply)
                                st.session_state.messages.append({"role": "assistant", "content": viva_reply})
                                if raw_q_num <= 5:
                                    st.session_state.viva_question_count = q_num + 1
                            else:
                                should_rerun = False
                else:
                    recent_context = build_analysis_summary(st.session_state.messages[:-1])

                    if active_mode == "conversation":
                        coaching_rule = get_coaching_instruction(allow_direct_sql=False)
                        expertise_block = get_analyst_expertise_prompt(project_mode=False)

                        full_instruction = (
                            "You are 'AnalyticsSathi', a sharp, honest Senior Principal Data Analyst & Hands-On Technical Mentor.\n\n"
                            f"{lang_rule}\n\n"
                            f"{coaching_rule}\n\n"
                            f"{audience_rule}\n\n"
                            "MODE: CONVERSATION MODE (GENERAL DATA ANALYTICS MENTORSHIP).\n"
                            "- Act as an all-round Data Analytics mentor across Python (pandas, numpy, matplotlib, seaborn), SQL (DuckDB / PostgreSQL), Excel (XLOOKUP, INDEX-MATCH, Pivot logic, nested IFs), Power BI (dashboard design, Star Schema modeling, custom DAX measures), statistics, KPI design, and career/interview prep.\n"
                            "- Do NOT pretend a DuckDB dataset is uploaded unless the user pastes sample data directly in chat.\n\n"
                            f"{expertise_block}\n\n"
                            f"{honest_mentor_rule}\n\n"
                            f"Recent Conversation Context:\n{recent_context}"
                        )
                    else:
                        coaching_rule = get_coaching_instruction(allow_direct_sql=force_step_sql)
                        expertise_block = get_analyst_expertise_prompt(project_mode=True)

                        if is_mentor_mode and not force_step_sql:
                            sql_execution_rule = (
                                "PROJECT SQL EXECUTION RULE (MENTOR MODE):\n"
                                "- Do NOT run DuckDB SQL on the user's first question until they share their logic/SQL attempt or ask you to reveal & run it.\n"
                                "- Once they share an attempt or ask for the verified query, output ONE clean DuckDB SQL query inside ```sql ... ``` so DuckDB + Plotly run automatically."
                            )
                        else:
                            sql_execution_rule = (
                                "PROJECT SQL EXECUTION RULE (DIRECT / WORKFLOW STEP):\n"
                                "- Whenever the user asks for calculations, rankings, groupings, filters, multi-table comparisons, or charts on the loaded dataset, NEVER guess numbers—write ONE valid DuckDB SQL query inside ```sql ... ```.\n"
                                "- When executing a workflow step on the loaded dataset, output ONE valid, chart-ready DuckDB SQL query inside ```sql ... ``` (2–25 aggregated rows with a category/time column and numeric metric column where appropriate) so DuckDB + Plotly generate the table and chart automatically.\n"
                                "- MULTI-TABLE JOIN RULE: Multiple uploaded files are registered as separate DuckDB tables (listed below). Use clean DuckDB JOINs with exact table names and double-quoted column names (\"column_name\") when spaces or special characters exist."
                            )

                        project_focus_rule = (
                            "MODE: PROJECT MODE (ACTIVE PROJECT & TOOLKIT FOCUS).\n"
                            "- Stay focused on the active project, its uploaded dataset/tables, the 12-Step Data Analytics Workflow, and any Python (pandas/numpy/matplotlib/seaborn), SQL (DuckDB/PostgreSQL), Excel (XLOOKUP/INDEX-MATCH/Pivots/nested IFs), or Power BI (modeling/dashboards/DAX) implementation tied to this project.\n"
                            "- OFF-TOPIC GUARDRAIL: If the user asks completely unrelated non-analytics chatter or general questions unrelated to this project/dataset, politely redirect them to '+ New Conversation' for general topics and bring focus back to the active project."
                        )

                        base_instruction = (
                            "You are 'AnalyticsSathi', a sharp, honest Senior Principal Data Analyst & Hands-On Technical Mentor.\n\n"
                            f"{lang_rule}\n\n"
                            f"{project_focus_rule}\n\n"
                            f"{coaching_rule}\n\n"
                            f"{audience_rule}\n\n"
                            f"{expertise_block}\n\n"
                            f"{honest_mentor_rule}\n\n"
                            f"ACTIVE 12-STEP WORKFLOW STAGE: **{current_step}** (Step {step_num}/{len(WORKFLOW_STEPS)}).\n"
                            f"STAGE BEHAVIOR INSTRUCTION: {step_instruction}\n"
                            "Tailor your explanation, code/formulas, SQL approach, and next-step guidance to this active workflow stage.\n\n"
                            f"{sql_execution_rule}"
                        )

                        if st.session_state.data_loaded:
                            full_instruction = (
                                f"{base_instruction}\n\nLoaded Dataset Info:\n{st.session_state.data_context}\n\n"
                                f"Recent Project Chat Context:\n{recent_context}"
                            )
                        else:
                            full_instruction = (
                                f"{base_instruction}\n\n"
                                "DATASET STATUS: No dataset is uploaded in DuckDB yet for this project. Do NOT fabricate SQL results or fake table data; "
                                "if the user asks for data-specific checks, health scores, cleaning on a file, or SQL charts, clearly ask them to upload a CSV/Excel/Parquet file in the 'File Upload' card on the left first (while still giving helpful guidance for their active workflow step).\n\n"
                                f"Recent Project Chat Context:\n{recent_context}"
                            )

                    with st.chat_message("assistant", avatar=LOGO_ICON):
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

                            if active_mode == "project" and sql_match and st.session_state.data_loaded:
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
                                        insight_coaching_note = (
                                            "End with 1 brief mentoring reflection question to check the analyst's business interpretation."
                                            if is_mentor_mode
                                            else "Include clear, direct takeaways and immediate next actions."
                                        )
                                        insight_style = (
                                            "Summarize this result in 2–4 crisp boardroom-ready executive lines focused purely on revenue, cost savings, risks, and concrete decision/action. Avoid technical SQL jargon."
                                            if is_ceo_view
                                            else f"Explain the 2–3 key analytical insights with exact metrics from the result table, note any SQL/assumption flaws if the user's framing had any, and explain what the result shows. {insight_coaching_note}"
                                        )
                                        insight_prompt = (
                                            f"User Question: '{prompt}'\n"
                                            f"Executed DuckDB SQL:\n{sql_query}\n"
                                            f"Exact Query Output (top 20 rows):\n{result_df.head(20).to_string(index=False)}\n\n"
                                            f"{insight_style}"
                                        )
                                        insight_sys = (
                                            "You are 'AnalyticsSathi', an honest Senior Principal Data Analyst mentor.\n\n"
                                            f"{lang_rule}\n\n"
                                            f"{audience_rule}\n\n"
                                            f"{honest_mentor_rule}\n\n"
                                            f"Active Workflow Stage: {current_step} (Step {step_num}/{len(WORKFLOW_STEPS)}). "
                                            f"Stage Focus: {step_instruction}"
                                        )
                                        insight_resp = safe_generate_content(
                                            contents=insight_prompt,
                                            config=types.GenerateContentConfig(
                                                system_instruction=insight_sys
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

            pending_step = st.session_state.pop("pending_step_to_complete", None)
            if active_mode == "project" and pending_step is not None and should_rerun:
                was_completed = bool(st.session_state.get("is_completed", False))
                completed = set(st.session_state.get("completed_steps", []))
                completed.add(int(pending_step))
                st.session_state.completed_steps = sorted(completed)
                if int(pending_step) == len(WORKFLOW_STEPS) or len(completed) == len(WORKFLOW_STEPS):
                    st.session_state.is_completed = True
                    if not was_completed:
                        st.session_state.celebrate_pending = True
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": (
                                "### Congratulations 🎉 Your project is completed!\n\n"
                                "All 12 steps of your analytics workflow are wrapped up. "
                                "You can still ask follow-up questions right here in chat, or click **Portfolio Pack** to export your GitHub README, ATS resume bullets, and 60-second script."
                            ),
                        })
                elif int(pending_step) < len(WORKFLOW_STEPS):
                    st.session_state.current_step = WORKFLOW_STEPS[int(pending_step)]
                    st.session_state.pop("workflow_step_selector", None)

            save_active_session_snapshot(persist=True)
            if should_rerun:
                st.rerun()

# Word-by-word animated chat placeholder when input is empty
components.html(
    f"""
    <script>
    (function() {{
        const parentWin = window.parent;
        if (!parentWin || !parentWin.document) return;
        const fullText = {json.dumps(chat_placeholder)};
        const words = fullText.trim().split(/\\s+/);
        if (!words.length) return;

        if (parentWin.__asPlaceholderTimer) {{
            parentWin.clearTimeout(parentWin.__asPlaceholderTimer);
            parentWin.__asPlaceholderTimer = null;
        }}

        let wordIdx = 1;
        function tick() {{
            const ta = parentWin.document.querySelector('[data-testid="stChatInput"] textarea');
            if (!ta) {{
                parentWin.__asPlaceholderTimer = parentWin.setTimeout(tick, 300);
                return;
            }}
            if (ta.value && ta.value.length > 0) {{
                wordIdx = 1;
                parentWin.__asPlaceholderTimer = parentWin.setTimeout(tick, 450);
                return;
            }}
            ta.placeholder = words.slice(0, wordIdx).join(" ");
            if (wordIdx < words.length) {{
                wordIdx += 1;
                parentWin.__asPlaceholderTimer = parentWin.setTimeout(tick, 175);
            }} else {{
                wordIdx = 1;
                parentWin.__asPlaceholderTimer = parentWin.setTimeout(tick, 1900);
            }}
        }}
        tick();
    }})();
    </script>
    """,
    height=0,
)


# ==============================================================================
# ACTIVE TOOL PANELS BELOW THE 2-COLUMN WORKSPACE
# ==============================================================================
# 1. What-If Business Simulator
if active_mode == "project" and st.session_state.data_loaded and st.session_state.what_if_simulator_mode:
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    with st.container(border=False, key="portal_card_sim"):
        render_html('<div class="card-header-title">🔮 What-If Business Simulator</div>')
        active_sim_tbl = st.session_state.get("active_table_name") or "data"
        sim_df = st.session_state.get("raw_df")
        if sim_df is None:
            sim_df = st.session_state.con.execute(f'SELECT * FROM "{active_sim_tbl}"').df()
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

            cat_cols = []
            for c in sim_df.columns:
                if c not in num_cols:
                    try:
                        if 1 <= sim_df[c].nunique(dropna=True) <= 50:
                            cat_cols.append(c)
                    except TypeError:
                        pass
            group_options = ["None (Overall Total)"] + cat_cols

            if st.session_state.get("sim_target_metric") not in num_cols:
                st.session_state.pop("sim_target_metric", None)
            if st.session_state.get("sim_group_by_col") not in group_options:
                st.session_state.pop("sim_group_by_col", None)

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

            sld_col1, sld_col2, rst_col = st.columns([0.4, 0.4, 0.2], vertical_alignment="bottom")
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
                        <div class="sim-kpi-label">Current Total ({html.escape(str(target_metric))})</div>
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
                grouped_df[group_by_col] = grouped_df[group_by_col].astype("object").fillna("Missing").astype(str)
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
                plot_bgcolor="rgba(17, 24, 39, 0.75)",
                font=dict(color="#f8fafc", family="Inter, sans-serif"),
                title_font=dict(size=15, color="#f8fafc"),
                xaxis=dict(gridcolor="rgba(148, 163, 184, 0.1)"),
                yaxis=dict(gridcolor="rgba(148, 163, 184, 0.1)"),
                margin=dict(l=20, r=20, t=48, b=20),
                legend_title_text="",
            )
            st.plotly_chart(sim_fig, use_container_width=True, key="what_if_sim_chart")


# 2. Anomaly & Fraud Radar
if active_mode == "project" and st.session_state.data_loaded and st.session_state.anomaly_radar_mode:
    active_tbl = st.session_state.get("active_table_name") or "data"
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    with st.container(border=False, key="portal_card_radar"):
        render_html(f'<div class="card-header-title">🚨 Anomaly & Fraud Radar — <code>{html.escape(str(active_tbl))}</code></div>')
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
                st.session_state.pop("radar_target_col", None)

            r_col1, r_col2 = st.columns(2)
            with r_col1:
                radar_col = st.selectbox(
                    "Select Numeric Column",
                    radar_num_cols,
                    index=radar_num_cols.index(st.session_state.radar_target_col)
                    if st.session_state.get("radar_target_col") in radar_num_cols
                    else default_radar_idx,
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
            try:
                dup_mask = radar_df.duplicated(keep=False)
            except TypeError:
                dup_mask = radar_df.astype(str).duplicated(keep=False)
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
                        <span class="sim-kpi-delta" style="color: #93c5fd; background: rgba(59,130,246,0.14); border: 1px solid rgba(59,130,246,0.35);">Col: {html.escape(str(radar_col))}</span>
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
                    plot_bgcolor="rgba(17, 24, 39, 0.75)",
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


# 3. Portfolio Pack Generator & Display
if active_mode == "project" and generate_portfolio_clicked and st.session_state.data_loaded:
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
                system_instruction=(
                    "You generate accurate, metrics-driven Data Analytics portfolio assets grounded strictly in provided dataset stats and SQL results.\n"
                    f"{get_language_instruction()}\n{get_audience_instruction()}"
                )
            ),
        )
        if portfolio_resp is not None and getattr(portfolio_resp, "text", None):
            parsed_pack = parse_portfolio_pack(portfolio_resp.text)
            st.session_state.portfolio_pack = {
                "dataset": st.session_state.get("last_file", "dataset"),
                **parsed_pack,
            }
            save_active_session_snapshot(persist=False)

if active_mode == "project" and st.session_state.data_loaded and st.session_state.portfolio_pack is not None:
    pack = st.session_state.portfolio_pack
    full_summary_md = (
        f"# AnalyticsSathi Portfolio Pack — {pack['dataset']}\n\n"
        f"## GitHub README.md\n\n{pack['readme']}\n\n"
        f"---\n\n## ATS Resume Bullets\n\n{pack['resume']}\n\n"
        f"---\n\n## 60s Video / LinkedIn Script\n\n{pack['script']}\n"
    )
    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    with st.container(border=False, key="portal_card_portfolio"):
        render_html('<div class="card-header-title">🚀 Portfolio Pack</div>')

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
