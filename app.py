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

# 3. Page setup
st.set_page_config(
    page_title="AnalyticsSathi",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Ultra-Clean SaaS Obsidian Dark CSS (Linear / Vercel / ChatGPT Pro inspired)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --bg-canvas: #09090B;
        --bg-sidebar: #111114;
        --bg-surface: #18181B;
        --bg-surface-hover: #1F1F24;
        --bg-card-home: #141417;
        --border-hairline: #27272A;
        --border-hover: #3F3F46;
        --accent-primary: #6366F1;
        --accent-cyan: #38BDF8;
        --accent-soft: rgba(99, 102, 241, 0.15);
        --text-primary: #FAFAFA;
        --text-secondary: #A1A1AA;
        --text-muted: #71717A;
    }

    @keyframes titleGradient {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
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

    /* 1. Hide Streamlit Branding & Deploy Toolbar (keep header & sidebar toggle visible) */
    #MainMenu,
    footer,
    [data-testid="stToolbar"],
    [data-testid="stAppDeployButton"],
    .stDeployButton,
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"] {
        display: none !important;
        visibility: hidden !important;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
        border-bottom: none !important;
        height: 3.25rem !important;
        display: flex !important;
        visibility: visible !important;
    }

    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stExpandSidebarButton"] {
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
        position: fixed !important;
        top: 0.75rem !important;
        left: 0.75rem !important;
        z-index: 999999 !important;
        align-items: center !important;
        justify-content: center !important;
    }

    [data-testid="collapsedControl"] button,
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="stExpandSidebarButton"] button,
    button[data-testid="stExpandSidebarButton"],
    button[data-testid="collapsedControl"] {
        display: inline-flex !important;
        visibility: visible !important;
        align-items: center !important;
        justify-content: center !important;
        width: 36px !important;
        height: 36px !important;
        min-width: 36px !important;
        min-height: 36px !important;
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 10px !important;
        color: var(--text-primary) !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.45) !important;
        transition: all 0.2s ease !important;
    }

    [data-testid="collapsedControl"] button:hover,
    [data-testid="stSidebarCollapsedControl"] button:hover,
    [data-testid="stExpandSidebarButton"] button:hover,
    button[data-testid="stExpandSidebarButton"]:hover,
    button[data-testid="collapsedControl"]:hover {
        background: var(--bg-surface-hover) !important;
        border-color: var(--accent-primary) !important;
        box-shadow: 0 0 12px rgba(99, 102, 241, 0.35) !important;
    }

    header[data-testid="stHeader"] button,
    header[data-testid="stHeader"] svg,
    [data-testid="collapsedControl"] svg,
    [data-testid="stSidebarCollapsedControl"] svg,
    [data-testid="stExpandSidebarButton"] svg,
    [data-testid="stSidebarCollapseButton"] svg {
        color: #FAFAFA !important;
        fill: currentColor !important;
    }

    /* 2. Base Canvas & Typography */
    html, body, .stApp {
        background-color: var(--bg-canvas) !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        -webkit-font-smoothing: antialiased;
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background-color: var(--bg-canvas) !important;
    }

    .stApp [data-testid="stMainBlockContainer"] {
        max-width: 100% !important;
        padding: 2.25rem 28px 6.5rem 28px !important;
    }

    h1, h2, h3, h4, p, li, label, span {
        color: var(--text-primary);
    }

    /* 3. Linear / Vercel Obsidian Sidebar (#111114) */
    [data-testid="stSidebar"] {
        background-color: var(--bg-sidebar) !important;
        border-right: 1px solid var(--border-hairline) !important;
    }

    [data-testid="stSidebarContent"] {
        padding-top: 1.15rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.65rem !important;
    }

    .sidebar-brand {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 0.85rem;
        margin-bottom: 0.25rem;
        border-bottom: 1px solid var(--border-hairline);
    }

    .sidebar-brand-title {
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        font-size: 0.98rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }

    .sidebar-brand-text {
        background: linear-gradient(90deg, #FAFAFA 0%, #A5B4FC 32%, #6366F1 58%, #38BDF8 82%, #FAFAFA 100%);
        background-size: 220% auto;
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: titleGradient 5.5s ease infinite;
    }

    .sidebar-brand-tag {
        font-size: 0.68rem;
        font-weight: 600;
        color: #C7D2FE;
        background: var(--accent-soft);
        border: 1px solid rgba(99, 102, 241, 0.35);
        padding: 0.12rem 0.48rem;
        border-radius: 9999px;
    }

    .sidebar-section-label {
        display: block !important;
        margin-top: 16px !important;
        margin-bottom: 8px !important;
        line-height: 1.4 !important;
        font-size: 11px !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.08em !important;
        color: #94A3B8 !important;
    }

    .recent-chats-empty {
        font-size: 0.78rem;
        color: var(--text-muted);
        padding: 0.25rem 0.1rem;
    }

    /* Sidebar Buttons (Actions & High-Contrast + New Chat) */
    .stApp [data-testid="stSidebar"] [data-testid="stButton"] button {
        border-radius: 9px !important;
        font-size: 0.83rem !important;
        font-weight: 500 !important;
        min-height: 36px !important;
        border: 1px solid #334155 !important;
        background: #1E293B !important;
        color: #FFFFFF !important;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    }

    .stApp [data-testid="stSidebar"] [data-testid="stButton"] button p {
        color: inherit !important;
    }

    .stApp [data-testid="stSidebar"] [data-testid="stButton"] button:hover:not(:disabled) {
        background: #273449 !important;
        border-color: #475569 !important;
        box-shadow: 0 0 12px rgba(59, 130, 246, 0.18) !important;
    }

    .stApp [data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"],
    .stApp [data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"],
    .stApp [data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="baseButton-primary"] {
        background: #2563EB !important;
        border: 1px solid #3B82F6 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 10px rgba(37, 99, 235, 0.25) !important;
    }

    .stApp [data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]:hover:not(:disabled),
    .stApp [data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover:not(:disabled),
    .stApp [data-testid="stSidebar"] [data-testid="stButton"] button[data-testid="baseButton-primary"]:hover:not(:disabled) {
        background: #1D4ED8 !important;
        border-color: #60A5FA !important;
        box-shadow: 0 0 18px rgba(37, 99, 235, 0.48) !important;
    }

    /* Recent Chats: Strict Left-Aligned Truncated Title + Tight Right Icons */
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
        gap: 0.12rem !important;
        align-items: center !important;
        margin-bottom: 0.08rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) {
        min-width: 0 !important;
        overflow: hidden !important;
    }

    .stApp [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) button {
        width: 100% !important;
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.35rem 0.55rem !important;
        min-height: 32px !important;
        border-radius: 8px !important;
        font-size: 0.81rem !important;
        font-weight: 400 !important;
        box-shadow: none !important;
        overflow: hidden !important;
        transition: all 0.15s ease !important;
    }

    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) button > div,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) button [data-testid="stMarkdownContainer"] {
        width: 100% !important;
        min-width: 0 !important;
        overflow: hidden !important;
        text-align: left !important;
        display: block !important;
    }

    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) button p {
        width: 100% !important;
        font-size: 0.81rem !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        text-align: left !important;
        margin: 0 !important;
    }

    .stApp [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) button[kind="secondary"],
    .stApp [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) button[data-testid="stBaseButton-secondary"],
    .stApp [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) button[data-testid="baseButton-secondary"] {
        background: transparent !important;
        border: 1px solid transparent !important;
        color: var(--text-secondary) !important;
        box-shadow: none !important;
    }

    .stApp [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) button[kind="secondary"]:hover,
    .stApp [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) button[data-testid="stBaseButton-secondary"]:hover,
    .stApp [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) button[data-testid="baseButton-secondary"]:hover {
        background: rgba(255, 255, 255, 0.05) !important;
        border-color: transparent !important;
        color: var(--text-primary) !important;
        box-shadow: none !important;
    }

    .stApp [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) button[kind="primary"],
    .stApp [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) button[data-testid="stBaseButton-primary"],
    .stApp [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(3) button[data-testid="baseButton-primary"] {
        background: var(--accent-soft) !important;
        border: 1px solid rgba(99, 102, 241, 0.42) !important;
        color: #FFFFFF !important;
        font-weight: 500 !important;
        box-shadow: none !important;
    }

    /* Minimal Monochrome Rename (✎) & Delete (✕) Icons */
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:nth-child(2):nth-last-child(2),
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:nth-child(3):last-child {
        display: flex !important;
        justify-content: flex-end !important;
        align-items: center !important;
    }

    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:nth-child(2):nth-last-child(2) button,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:nth-child(3):last-child button {
        width: 26px !important;
        height: 26px !important;
        min-width: 26px !important;
        min-height: 26px !important;
        padding: 0 !important;
        margin: 0 !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        border-radius: 6px !important;
        color: var(--text-muted) !important;
        opacity: 0.72;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: all 0.15s ease !important;
    }

    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:nth-child(2):nth-last-child(2) button p,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:nth-child(3):last-child button p {
        font-size: 0.82rem !important;
        line-height: 1 !important;
        margin: 0 !important;
        color: inherit !important;
    }

    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:nth-child(2):nth-last-child(2) button:hover {
        background: rgba(255, 255, 255, 0.08) !important;
        color: var(--text-primary) !important;
        opacity: 1 !important;
    }

    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:nth-child(3):last-child button:hover {
        background: rgba(239, 68, 68, 0.14) !important;
        color: #F87171 !important;
        opacity: 1 !important;
    }

    /* 2-column Inline Rename Save/Cancel buttons */
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:first-child:nth-last-child(2) button,
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div:nth-child(2):last-child button {
        min-height: 30px !important;
        padding: 0.2rem 0.5rem !important;
        border-radius: 8px !important;
        font-size: 0.8rem !important;
    }

    /* Minimal Monochrome Edit (✎) button inside user chat bubbles */
    [data-testid="stChatMessage"] [data-testid="stHorizontalBlock"]:has(> div:nth-child(2):last-child) {
        align-items: flex-start !important;
        gap: 0.5rem !important;
    }

    [data-testid="stChatMessage"] [data-testid="stHorizontalBlock"]:has(> div:nth-child(2):last-child) > div:last-child {
        display: flex !important;
        justify-content: flex-end !important;
        align-items: center !important;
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
        color: var(--text-secondary) !important;
        opacity: 0.58 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: all 0.15s ease !important;
    }

    [data-testid="stChatMessage"] [data-testid="stHorizontalBlock"]:has(> div:nth-child(2):last-child) > div:last-child button p {
        font-size: 0.88rem !important;
        line-height: 1 !important;
        margin: 0 !important;
        color: inherit !important;
    }

    [data-testid="stChatMessage"] [data-testid="stHorizontalBlock"]:has(> div:nth-child(2):last-child) > div:last-child button:hover {
        opacity: 1 !important;
        background: rgba(255, 255, 255, 0.08) !important;
        color: #FFFFFF !important;
    }

    [data-testid="stChatMessage"] button[kind="primary"] {
        background: var(--accent-primary) !important;
        border-color: var(--accent-primary) !important;
        color: #FFFFFF !important;
        border-radius: 9px !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: var(--border-hairline) !important;
        margin: 0.65rem 0 !important;
    }

    /* Slim Workflow Progress Bar */
    .step-progress-wrap {
        margin-top: 0.25rem;
        padding: 0.55rem 0.72rem;
        background: var(--bg-surface);
        border: 1px solid var(--border-hairline);
        border-radius: 9px;
    }

    .step-progress-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.38rem;
    }

    .step-progress-label {
        font-size: 0.72rem;
        font-weight: 500;
        color: var(--text-secondary);
    }

    .step-progress-count {
        font-size: 0.72rem;
        font-weight: 600;
        color: var(--accent-cyan);
        font-family: 'JetBrains Mono', monospace;
    }

    .step-progress-track {
        width: 100%;
        height: 4px;
        background: #27272A;
        border-radius: 9999px;
        overflow: hidden;
    }

    .step-progress-fill {
        height: 100%;
        background: linear-gradient(90deg, var(--accent-primary), var(--accent-cyan));
        border-radius: 9999px;
        transition: width 0.3s cubic-bezier(0.16, 1, 0.3, 1);
    }

    /* Compact File Uploader (no bulky dashed border) */
    [data-testid="stFileUploaderDropzone"] {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 10px !important;
        padding: 0.62rem 0.75rem !important;
        transition: border-color 0.2s ease, background 0.2s ease !important;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        background: var(--bg-surface-hover) !important;
        border-color: var(--border-hover) !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: var(--text-secondary) !important;
        font-size: 0.75rem !important;
    }

    [data-testid="stFileUploader"] button {
        background: rgba(255, 255, 255, 0.05) !important;
        border: 1px solid var(--border-hairline) !important;
        color: var(--text-primary) !important;
        border-radius: 8px !important;
        font-size: 0.75rem !important;
        padding: 0.25rem 0.6rem !important;
    }

    [data-testid="stFileUploader"] button:hover {
        border-color: var(--accent-primary) !important;
        color: #FFFFFF !important;
    }

    /* Selectbox & Popover */
    [data-baseweb="select"] > div {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 9px !important;
        color: var(--text-primary) !important;
        font-size: 0.84rem !important;
        transition: border-color 0.2s ease;
    }

    [data-baseweb="select"] > div:hover,
    [data-baseweb="select"] > div:focus-within {
        border-color: var(--accent-primary) !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    ul[role="listbox"] {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 10px !important;
    }

    ul[role="listbox"] li {
        color: var(--text-primary) !important;
        font-size: 0.84rem !important;
    }

    ul[role="listbox"] li:hover {
        background-color: var(--accent-soft) !important;
    }

    /* Voice Input: 36x36 Circular Mic Anchored Inside Far-Right of Chat Input Bar */
    .stApp [data-testid="stAudioInput"] {
        position: fixed !important;
        bottom: 26px !important;
        right: 80px !important;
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
        background: rgba(255, 255, 255, 0.04) !important;
        border: 1px solid var(--border-hairline) !important;
        color: #A5B4FC !important;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
    }

    .stApp [data-testid="stAudioInput"] button:hover {
        background: var(--accent-soft) !important;
        border-color: var(--accent-primary) !important;
        color: #FFFFFF !important;
        box-shadow: 0 0 12px rgba(99, 102, 241, 0.35) !important;
    }

    .stApp [data-testid="stAudioInput"] button svg {
        width: 17px !important;
        height: 17px !important;
        color: currentColor !important;
        fill: currentColor !important;
    }

    /* Active / Recording State: Pulsing Coral Red (#EF4444) */
    .stApp [data-testid="stAudioInput"]:has(button[aria-label*="Stop" i]) button,
    .stApp [data-testid="stAudioInput"]:has(button[title*="Stop" i]) button,
    .stApp [data-testid="stAudioInput"]:has([data-testid="stAudioInputStopButton"]) button,
    .stApp [data-testid="stAudioInput"]:has(button[aria-pressed="true"]) button {
        background: rgba(239, 68, 68, 0.22) !important;
        border: 1px solid #EF4444 !important;
        color: #EF4444 !important;
        animation: micPulseRed 1.4s ease-in-out infinite !important;
    }

    /* Alerts */
    [data-testid="stAlert"] {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-hairline) !important;
        border-left: 2px solid var(--accent-primary) !important;
        border-radius: 10px !important;
        padding: 0.65rem 0.85rem !important;
    }

    [data-testid="stAlert"] p {
        color: var(--text-primary) !important;
        font-size: 0.82rem !important;
    }

    /* 4. Centered Empty-State Hero & Quick-Action 2x2 Cards */
    .hero-empty-wrap {
        display: flex;
        flex-direction: column;
        align-items: center;
        text-align: center;
        padding: 3.5rem 1rem 2rem 1rem;
        animation: fadeInUp 0.4s cubic-bezier(0.16, 1, 0.3, 1) both;
    }

    .hero-title {
        margin: 0 0 0.55rem 0;
        font-size: clamp(2.15rem, 4.2vw, 2.9rem);
        font-weight: 700;
        letter-spacing: -0.04em;
        line-height: 1.12;
        background: linear-gradient(90deg, #FAFAFA 0%, #A5B4FC 32%, #6366F1 58%, #38BDF8 82%, #FAFAFA 100%);
        background-size: 220% auto;
        -webkit-background-clip: text;
        background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: titleGradient 5.5s ease infinite;
    }

    .hero-subtitle {
        margin: 0;
        max-width: 540px;
        font-size: 0.95rem;
        color: var(--text-secondary);
        line-height: 1.55;
    }

    /* Quick-action 2x2 Grid Cards (#141417, 1px solid #27272A) */
    [data-testid="stVerticalBlock"]:has(.quick-cards-marker) [data-testid="stHorizontalBlock"] [data-testid="stButton"] button,
    div[data-testid="stElementContainer"]:has(.quick-cards-marker) ~ div[data-testid="stHorizontalBlock"] [data-testid="stButton"] button,
    div.element-container:has(.quick-cards-marker) ~ div[data-testid="stHorizontalBlock"] [data-testid="stButton"] button {
        width: 100% !important;
        min-height: 92px !important;
        padding: 1.05rem 1.25rem !important;
        background: var(--bg-card-home) !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 12px !important;
        color: var(--text-primary) !important;
        text-align: left !important;
        display: flex !important;
        justify-content: flex-start !important;
        align-items: flex-start !important;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1) !important;
        animation: fadeInUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
    }

    [data-testid="stVerticalBlock"]:has(.quick-cards-marker) [data-testid="stHorizontalBlock"] [data-testid="stButton"] button > div,
    [data-testid="stVerticalBlock"]:has(.quick-cards-marker) [data-testid="stHorizontalBlock"] [data-testid="stButton"] button [data-testid="stMarkdownContainer"],
    div[data-testid="stElementContainer"]:has(.quick-cards-marker) ~ div[data-testid="stHorizontalBlock"] [data-testid="stButton"] button [data-testid="stMarkdownContainer"] {
        width: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: flex-start !important;
        text-align: left !important;
        gap: 0.28rem !important;
    }

    [data-testid="stVerticalBlock"]:has(.quick-cards-marker) [data-testid="stHorizontalBlock"] [data-testid="stButton"] button p,
    div[data-testid="stElementContainer"]:has(.quick-cards-marker) ~ div[data-testid="stHorizontalBlock"] [data-testid="stButton"] button p,
    div.element-container:has(.quick-cards-marker) ~ div[data-testid="stHorizontalBlock"] [data-testid="stButton"] button p {
        width: 100% !important;
        margin: 0 !important;
        text-align: left !important;
        line-height: 1.42 !important;
    }

    [data-testid="stVerticalBlock"]:has(.quick-cards-marker) [data-testid="stHorizontalBlock"] [data-testid="stButton"] button p:first-child,
    div[data-testid="stElementContainer"]:has(.quick-cards-marker) ~ div[data-testid="stHorizontalBlock"] [data-testid="stButton"] button p:first-child {
        font-size: 0.91rem !important;
        font-weight: 600 !important;
        color: #FAFAFA !important;
    }

    [data-testid="stVerticalBlock"]:has(.quick-cards-marker) [data-testid="stHorizontalBlock"] [data-testid="stButton"] button p:last-child,
    div[data-testid="stElementContainer"]:has(.quick-cards-marker) ~ div[data-testid="stHorizontalBlock"] [data-testid="stButton"] button p:last-child {
        font-size: 0.79rem !important;
        font-weight: 400 !important;
        color: var(--text-secondary) !important;
    }

    [data-testid="stVerticalBlock"]:has(.quick-cards-marker) [data-testid="stHorizontalBlock"] [data-testid="stButton"] button:hover,
    div[data-testid="stElementContainer"]:has(.quick-cards-marker) ~ div[data-testid="stHorizontalBlock"] [data-testid="stButton"] button:hover,
    div.element-container:has(.quick-cards-marker) ~ div[data-testid="stHorizontalBlock"] [data-testid="stButton"] button:hover {
        background: var(--bg-surface) !important;
        border-color: var(--border-hover) !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45), 0 0 0 1px rgba(99, 102, 241, 0.28) !important;
        transform: translateY(-2px) !important;
    }

    /* Generic & Download Buttons */
    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-hairline) !important;
        color: var(--text-primary) !important;
        border-radius: 10px !important;
        transition: all 0.2s ease !important;
    }

    [data-testid="stButton"] button:hover:not(:disabled),
    [data-testid="stDownloadButton"] button:hover:not(:disabled) {
        background: var(--bg-surface-hover) !important;
        border-color: var(--border-hover) !important;
    }

    [data-testid="stButton"] button:disabled {
        opacity: 0.45 !important;
        cursor: not-allowed !important;
    }

    .stApp [data-testid="stSidebar"] [data-testid="stExpander"] {
        margin-bottom: 0 !important;
    }

    .stApp [data-testid="stSidebar"] [data-testid="stCheckbox"] {
        padding: 0.12rem 0 !important;
    }

    .stApp [data-testid="stSidebar"] [data-testid="stCheckbox"] label p {
        color: var(--text-primary) !important;
        font-size: 0.83rem !important;
        font-weight: 500 !important;
    }

    /* Segmented-style Radio Controls in Settings */
    [data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 0.35rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 8px !important;
        padding: 0.28rem 0.55rem !important;
        margin-right: 0 !important;
        transition: all 0.18s ease !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background: var(--accent-soft) !important;
        border-color: rgba(99, 102, 241, 0.55) !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label p {
        font-size: 0.77rem !important;
        color: var(--text-primary) !important;
    }

    [data-testid="stSidebar"] [data-testid="stTextInput"] input {
        background-color: var(--bg-canvas) !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 8px !important;
        color: var(--text-primary) !important;
        font-size: 0.81rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stTextInput"] input:focus {
        border-color: var(--accent-primary) !important;
        box-shadow: 0 0 0 1px rgba(99, 102, 241, 0.28) !important;
    }

    /* Data Health Score Card */
    .health-score-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-hairline);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .health-score-label {
        font-size: 0.73rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-secondary);
        margin-bottom: 0.25rem;
    }

    .health-score-row {
        display: flex;
        align-items: baseline;
        gap: 0.55rem;
    }

    .health-score-num {
        font-size: 1.5rem;
        font-weight: 700;
        line-height: 1.1;
    }

    .health-score-badge {
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.14rem 0.5rem;
        border-radius: 9999px;
    }

    /* Multi-Table Join Key Hint Box */
    .join-hint-box {
        margin-top: 0.35rem;
        padding: 0.55rem 0.7rem;
        background: var(--accent-soft);
        border: 1px solid rgba(99, 102, 241, 0.3);
        border-radius: 9px;
    }

    .join-hint-title {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #A5B4FC;
        margin-bottom: 0.28rem;
    }

    .join-hint-item {
        font-size: 0.75rem;
        color: var(--text-secondary);
        line-height: 1.45;
        margin-bottom: 0.12rem;
    }

    .join-hint-item code {
        color: #FAFAFA !important;
        background: rgba(255, 255, 255, 0.08);
        padding: 0.06rem 0.3rem;
        border-radius: 4px;
        font-size: 0.72rem;
    }

    /* What-If Business Simulator KPI Cards */
    .sim-kpi-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-hairline);
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        transition: border-color 0.2s ease;
    }

    .sim-kpi-card:hover {
        border-color: var(--border-hover);
    }

    .sim-kpi-label {
        font-size: 0.73rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-secondary);
        margin-bottom: 0.3rem;
    }

    .sim-kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }

    .sim-kpi-delta {
        display: inline-block;
        margin-top: 0.32rem;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.14rem 0.5rem;
        border-radius: 9999px;
    }

    /* Interview Viva Mode Indicator Pill */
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
        padding: 0.32rem 0.85rem;
        border-radius: 9999px;
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #FCD34D;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }

    .viva-pill-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #EF4444;
        box-shadow: 0 0 8px rgba(239, 68, 68, 0.85);
        animation: micPulseRed 1.5s ease-in-out infinite;
    }

    /* Metrics & Data Health Check */
    [data-testid="stMetric"] {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 12px !important;
        padding: 0.9rem 1.1rem !important;
        transition: border-color 0.2s ease !important;
    }

    [data-testid="stMetric"]:hover {
        border-color: var(--border-hover) !important;
    }

    [data-testid="stMetricLabel"] p {
        color: var(--text-secondary) !important;
        font-size: 0.75rem !important;
        font-weight: 500 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-weight: 600 !important;
        font-size: 1.5rem !important;
    }

    [data-testid="stExpander"] {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 10px !important;
        margin-bottom: 0.65rem !important;
    }

    [data-testid="stExpander"] summary {
        color: var(--text-primary) !important;
        font-size: 0.86rem !important;
        font-weight: 500 !important;
    }

    [data-baseweb="tab-list"] {
        border-bottom: 1px solid var(--border-hairline) !important;
    }

    [data-baseweb="tab"] {
        color: var(--text-secondary) !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
    }

    [aria-selected="true"][data-baseweb="tab"] {
        color: var(--accent-cyan) !important;
    }

    [data-baseweb="tab-highlight"] {
        background-color: var(--accent-primary) !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border-hairline) !important;
        border-radius: 10px !important;
        overflow: hidden;
    }

    [data-testid="stCode"],
    pre {
        background-color: #0D0D10 !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 10px !important;
        font-family: 'JetBrains Mono', monospace !important;
    }

    code {
        font-family: 'JetBrains Mono', monospace !important;
        color: #A5B4FC !important;
    }

    /* 5. Polished Chat Bubbles & Floating Input */
    [data-testid="stChatMessage"] {
        background: #121216 !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 14px !important;
        padding: 1.05rem 1.3rem !important;
        margin-bottom: 0.85rem !important;
        animation: fadeInUp 0.28s cubic-bezier(0.16, 1, 0.3, 1) both !important;
        transition: border-color 0.2s ease, background 0.2s ease !important;
    }

    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background: var(--bg-surface) !important;
        border-color: var(--border-hairline) !important;
    }

    [data-testid="stChatMessage"]:hover {
        border-color: var(--border-hover) !important;
    }

    [data-testid="stChatMessage"] [data-testid="stExpander"],
    [data-testid="stChatMessage"] [data-testid="stDataFrame"] {
        margin-top: 0.35rem !important;
        margin-bottom: 0.7rem !important;
    }

    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li {
        color: #E4E4E7 !important;
        font-size: 0.94rem !important;
        line-height: 1.65 !important;
    }

    [data-testid="stChatMessage"] strong {
        color: #FFFFFF !important;
    }

    /* Floating Rounded Chat Input Dock */
    .stApp [data-testid="stBottom"] {
        background: linear-gradient(to top, #09090B 75%, rgba(9, 9, 11, 0)) !important;
        padding: 0 !important;
        margin: 0 !important;
    }

    .stApp [data-testid="stBottom"] > div,
    .stApp [data-testid="stBottomBlockContainer"] {
        background: transparent !important;
        max-width: 100% !important;
        width: 100% !important;
        margin: 0 !important;
        padding: 0 28px 18px 28px !important;
        box-sizing: border-box !important;
    }

    .stApp [data-testid="stBottom"] > div > div {
        max-width: 100% !important;
        width: 100% !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    .stApp [data-testid="stChatInput"] {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 16px !important;
        width: 100% !important;
        min-height: 52px !important;
        padding: 7px 8px 7px 16px !important;
        box-sizing: border-box !important;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.55) !important;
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
        box-shadow: 0 0 0 1px rgba(99, 102, 241, 0.32), 0 12px 32px rgba(0, 0, 0, 0.65) !important;
    }

    .stApp [data-testid="stChatInput"] textarea {
        color: #FAFAFA !important;
        font-size: 0.93rem !important;
        min-height: 36px !important;
        line-height: 22px !important;
        padding-top: 7px !important;
        padding-bottom: 7px !important;
        padding-right: 54px !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--text-muted) !important;
    }

    .stApp [data-testid="stChatInputSubmitButton"] {
        width: 36px !important;
        height: 36px !important;
        min-width: 36px !important;
        min-height: 36px !important;
        max-width: 36px !important;
        max-height: 36px !important;
        background: var(--accent-primary) !important;
        color: #FFFFFF !important;
        border-radius: 50% !important;
        padding: 0 !important;
        margin: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        align-self: center !important;
        transition: opacity 0.2s ease, transform 0.15s ease !important;
    }

    .stApp [data-testid="stChatInputSubmitButton"]:hover {
        opacity: 0.92 !important;
        transform: scale(1.04);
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
        background: rgba(255, 255, 255, 0.14);
        border-radius: 9999px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(59, 130, 246, 0.55);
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
    "12. Presentation & Portfolio Summary"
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
            color_discrete_sequence=["#3B82F6"],
        )
    else:
        fig = px.bar(
            df, x=x_col, y=y_col,
            title=f"{y_col} by {x_col}", template="plotly_dark",
            color_discrete_sequence=["#3B82F6"],
        )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(20, 20, 24, 0.6)",
        font=dict(color="#E4E4E7", family="Inter, sans-serif"),
        title_font=dict(size=15, color="#FAFAFA"),
        xaxis=dict(gridcolor="rgba(255, 255, 255, 0.06)"),
        yaxis=dict(gridcolor="rgba(255, 255, 255, 0.06)"),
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
                "content": m.get("content", ""),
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
    if st.session_state.interview_viva_mode:
        st.session_state.viva_active_prev = False

def select_chat(chat_id):
    if chat_id in st.session_state.chat_sessions:
        st.session_state.current_chat_id = chat_id
        st.session_state.messages = st.session_state.chat_sessions[chat_id]["messages"]
        st.session_state.pending_prompt = None
        st.session_state.renaming_chat_id = None
        st.session_state.editing_msg_idx = None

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

# 5. Sidebar (Exact Top-to-Bottom SaaS Order):
# Brand -> Settings -> 12-Step Workflow -> Data Upload -> Feature Toggles & Actions -> + New Chat -> Recent Chats
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <span class="sidebar-brand-title"><span>📊</span><span class="sidebar-brand-text">AnalyticsSathi</span></span>
            <span class="sidebar-brand-tag">Pro AI</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("⚙️ Settings", expanded=False):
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
        st.text_input(
            "🔑 Custom Gemini API Key (Optional)",
            type="password",
            key="custom_api_key",
            placeholder="AIza...",
            help="Optional: enter your own Gemini API key to override the default key if quota is exceeded.",
        )
        st.button(
            "✕ Clear All Saved Chats",
            key="clear_all_chats_btn",
            use_container_width=True,
            on_click=clear_all_chats,
        )

    st.markdown('<div class="sidebar-section-label">12-Step Workflow</div>', unsafe_allow_html=True)
    current_step = st.selectbox(
        "Current workflow step",
        WORKFLOW_STEPS,
        index=6,  # Default: Step 7 (EDA)
        label_visibility="collapsed",
    )
    step_num = WORKFLOW_STEPS.index(current_step) + 1
    step_pct = round((step_num / len(WORKFLOW_STEPS)) * 100)
    st.markdown(
        f"""
        <div class="step-progress-wrap">
            <div class="step-progress-header">
                <span class="step-progress-label">Progress</span>
                <span class="step-progress-count">Step {step_num}/{len(WORKFLOW_STEPS)}</span>
            </div>
            <div class="step-progress-track">
                <div class="step-progress-fill" style="width: {step_pct}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section-label">Data Upload</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload CSV, Excel, or Parquet",
        type=["csv", "xlsx", "xls", "parquet"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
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
                        ]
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
    elif st.session_state.get("last_files_sig"):
        st.session_state.con = duckdb.connect(database=":memory:")
        st.session_state.loaded_tables = {}
        st.session_state.last_files_sig = []
        st.session_state.active_table_name = None
        st.session_state.join_hints = []
        st.session_state.data_loaded = False
        st.session_state.data_context = ""
        st.session_state.portfolio_pack = None

    if st.session_state.loaded_tables:
        table_names = list(st.session_state.loaded_tables.keys())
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

        with st.expander(f"📋 Loaded Tables & Schema ({len(table_names)})", expanded=False):
            for tname, tinfo in st.session_state.loaded_tables.items():
                cols_preview = ", ".join(tinfo["columns"])
                st.markdown(
                    f"**`{tname}`** · {tinfo['row_count']:,} rows  \n"
                    f"<span style='color:#A1A1AA;font-size:0.74rem;'>{cols_preview}</span>",
                    unsafe_allow_html=True,
                )

        if st.session_state.join_hints:
            hint_lines = "".join(
                f"<div class='join-hint-item'><code>{col}</code> ({' ↔ '.join(tbls)})</div>"
                for col, tbls in st.session_state.join_hints
            )
            st.markdown(
                f"""
                <div class="join-hint-box">
                    <div class="join-hint-title">🔗 Possible Join Keys</div>
                    {hint_lines}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="sidebar-section-label">Feature Toggles &amp; Actions</div>', unsafe_allow_html=True)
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

    generate_portfolio_clicked = st.button(
        "🚀 Generate Portfolio Pack",
        key="generate_portfolio_btn",
        use_container_width=True,
        disabled=not st.session_state.data_loaded,
        help="Generate GitHub README.md, 3 ATS resume bullets, and a 60-second LinkedIn/video script.",
    )

    st.divider()

    st.button(
        "＋ New Chat",
        key="new_chat_btn",
        type="primary",
        use_container_width=True,
        on_click=start_new_chat,
    )

    st.markdown('<div class="sidebar-section-label">Recent Chats</div>', unsafe_allow_html=True)
    if st.session_state.chat_sessions:
        for sess in reversed(list(st.session_state.chat_sessions.values())):
            cid = sess["id"]
            is_active = cid == st.session_state.current_chat_id
            if st.session_state.renaming_chat_id == cid:
                st.text_input(
                    "Rename chat",
                    value=sess["title"],
                    key=f"rename_input_{cid}",
                    label_visibility="collapsed",
                )
                col_save, col_cancel = st.columns(2, gap="small")
                with col_save:
                    st.button(
                        "✓",
                        key=f"rename_save_{cid}",
                        help="Save title",
                        use_container_width=True,
                        on_click=save_chat_rename,
                        args=(cid,),
                    )
                with col_cancel:
                    st.button(
                        "✕",
                        key=f"rename_cancel_{cid}",
                        help="Cancel rename",
                        use_container_width=True,
                        on_click=cancel_chat_rename,
                    )
            else:
                col_chat, col_rename, col_del = st.columns([0.74, 0.13, 0.13], gap="small")
                with col_chat:
                    st.button(
                        sess["title"],
                        key=f"chat_select_{cid}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                        on_click=select_chat,
                        args=(cid,),
                    )
                with col_rename:
                    st.button(
                        "✎",
                        key=f"chat_rename_{cid}",
                        help="Rename chat",
                        use_container_width=True,
                        on_click=start_rename_chat,
                        args=(cid,),
                    )
                with col_del:
                    st.button(
                        "✕",
                        key=f"chat_delete_{cid}",
                        help="Delete chat",
                        use_container_width=True,
                        on_click=delete_chat,
                        args=(cid,),
                    )
    else:
        st.markdown('<div class="recent-chats-empty">No recent chats yet</div>', unsafe_allow_html=True)

# 6. Interview Mode Status Pill + Data First Look + Portfolio Pack
if not interview_viva_mode and st.session_state.viva_active_prev:
    st.session_state.viva_active_prev = False
    st.session_state.viva_question_count = 0

if interview_viva_mode:
    display_q = min(max(st.session_state.viva_question_count, 1), 5)
    viva_badge_label = (
        f"Interview Mode Active &bull; Viva Complete (5/5)"
        if st.session_state.viva_question_count > 5
        else f"Interview Mode Active &bull; Question {display_q}/5"
    )
    st.markdown(
        f"""
        <div class="viva-banner">
            <div class="viva-pill">
                <span class="viva-pill-dot"></span>
                <span>{viva_badge_label}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if st.session_state.data_loaded:
    active_tbl = st.session_state.get("active_table_name") or "data"
    with st.expander(f"🔍 Data First Look & Health Check — `{active_tbl}`", expanded=False):
        score = st.session_state.get("health_score", 100)
        if score >= 85:
            score_color = "#10B981"
            badge_bg = "rgba(16, 185, 129, 0.14)"
            badge_label = "Excellent"
        elif score >= 60:
            score_color = "#F59E0B"
            badge_bg = "rgba(245, 158, 11, 0.14)"
            badge_label = "Fair"
        else:
            score_color = "#EF4444"
            badge_bg = "rgba(239, 68, 68, 0.14)"
            badge_label = "Needs Cleaning"

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Rows", f"{st.session_state.row_count:,}")
        col2.metric("Total Columns", len(st.session_state.health_df))
        col3.metric("Duplicate Rows", f"{st.session_state.duplicate_count:,}")
        with col4:
            st.markdown(
                f"""
                <div class="health-score-card">
                    <div class="health-score-label">Data Health Score</div>
                    <div class="health-score-row">
                        <span class="health-score-num" style="color: {score_color};">{score}/100</span>
                        <span class="health-score-badge" style="color: {score_color}; background: {badge_bg}; border: 1px solid {score_color}44;">{badge_label}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        tab1, tab2 = st.tabs(["📄 Top 5 Rows Preview", "🩺 Health Check (Types & Missing)"])
        with tab1:
            st.dataframe(st.session_state.preview_df, use_container_width=True)
        with tab2:
            st.dataframe(st.session_state.health_df, use_container_width=True)

        clean_col1, clean_col2 = st.columns([0.45, 0.55])
        with clean_col1:
            base_filename = os.path.splitext(st.session_state.get("last_file", "dataset"))[0]
            st.download_button(
                "🧹 Auto-Clean & Download CSV",
                data=st.session_state.get("cleaned_csv_bytes", b""),
                file_name=f"cleaned_{base_filename}.csv",
                mime="text/csv",
                key="auto_clean_download_btn",
                use_container_width=True,
            )
        with clean_col2:
            st.caption(
                f"Drops {st.session_state.get('empty_cols_dropped', 0)} empty column(s) & "
                f"{st.session_state.duplicate_count:,} duplicate row(s) "
                f"({st.session_state.get('overall_missing_pct', 0.0)}% missing cells)."
            )

if st.session_state.data_loaded and what_if_mode:
    with st.expander("🔮 What-If Business Simulator (100% Local · 0 API Calls)", expanded=True):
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
                    "↺ Reset Simulation",
                    key="sim_reset_btn",
                    use_container_width=True,
                    on_click=reset_simulation,
                )

            multiplier = (1.0 + vol_pct / 100.0) * (1.0 + price_pct / 100.0)
            current_total = float(pd.to_numeric(sim_df[target_metric], errors="coerce").fillna(0).sum())
            projected_total = current_total * multiplier
            net_impact = projected_total - current_total
            net_pct = ((projected_total - current_total) / abs(current_total) * 100.0) if current_total != 0 else (multiplier - 1.0) * 100.0

            if net_impact > 0:
                delta_color = "#10B981"
                delta_bg = "rgba(16, 185, 129, 0.14)"
                impact_prefix = "+"
            elif net_impact < 0:
                delta_color = "#EF4444"
                delta_bg = "rgba(239, 68, 68, 0.14)"
                impact_prefix = ""
            else:
                delta_color = "#A1A1AA"
                delta_bg = "rgba(161, 161, 170, 0.12)"
                impact_prefix = ""

            kpi1, kpi2, kpi3 = st.columns(3)
            with kpi1:
                st.markdown(
                    f"""
                    <div class="sim-kpi-card">
                        <div class="sim-kpi-label">Current Total ({target_metric})</div>
                        <div class="sim-kpi-value">{format_sim_number(current_total)}</div>
                        <span class="sim-kpi-delta" style="color: #A1A1AA; background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.08);">Baseline (0.0%)</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with kpi2:
                st.markdown(
                    f"""
                    <div class="sim-kpi-card">
                        <div class="sim-kpi-label">Projected Total</div>
                        <div class="sim-kpi-value">{format_sim_number(projected_total)}</div>
                        <span class="sim-kpi-delta" style="color: #93C5FD; background: rgba(59, 130, 246, 0.14); border: 1px solid rgba(59, 130, 246, 0.35);">Multiplier: {multiplier:.2f}x</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with kpi3:
                st.markdown(
                    f"""
                    <div class="sim-kpi-card">
                        <div class="sim-kpi-label">Net Impact</div>
                        <div class="sim-kpi-value" style="color: {delta_color};">{impact_prefix}{format_sim_number(net_impact)}</div>
                        <span class="sim-kpi-delta" style="color: {delta_color}; background: {delta_bg}; border: 1px solid {delta_color}44;">{impact_prefix}{net_pct:.1f}%</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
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
                        "Current (Before)": "#52525B",
                        "Projected (After)": "#3B82F6",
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
                        "Current (Before)": "#52525B",
                        "Projected (After)": "#3B82F6",
                    },
                )

            sim_fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(20, 20, 24, 0.6)",
                font=dict(color="#E4E4E7", family="Inter, sans-serif"),
                title_font=dict(size=15, color="#FAFAFA"),
                xaxis=dict(gridcolor="rgba(255, 255, 255, 0.06)"),
                yaxis=dict(gridcolor="rgba(255, 255, 255, 0.06)"),
                margin=dict(l=20, r=20, t=48, b=20),
                legend_title_text="",
            )
            st.plotly_chart(sim_fig, use_container_width=True, key="what_if_sim_chart")

if st.session_state.data_loaded and anomaly_radar_mode:
    active_tbl = st.session_state.get("active_table_name") or "data"
    with st.expander(f"🚨 Anomaly & Fraud Radar — `{active_tbl}` (100% Local · 0 API Calls)", expanded=True):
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

            flag_color = "#EF4444" if flagged_count > 0 else "#10B981"
            flag_bg = "rgba(239, 68, 68, 0.14)" if flagged_count > 0 else "rgba(16, 185, 129, 0.14)"

            rkpi1, rkpi2, rkpi3 = st.columns(3)
            with rkpi1:
                st.markdown(
                    f"""
                    <div class="sim-kpi-card">
                        <div class="sim-kpi-label">Total Rows Scanned</div>
                        <div class="sim-kpi-value">{total_rows:,}</div>
                        <span class="sim-kpi-delta" style="color: #93C5FD; background: rgba(59,130,246,0.14); border: 1px solid rgba(59,130,246,0.35);">Col: {radar_col}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with rkpi2:
                st.markdown(
                    f"""
                    <div class="sim-kpi-card">
                        <div class="sim-kpi-label">Anomalies Flagged</div>
                        <div class="sim-kpi-value" style="color: {flag_color};">{flagged_count:,}</div>
                        <span class="sim-kpi-delta" style="color: {flag_color}; background: {flag_bg}; border: 1px solid {flag_color}44;">{flagged_pct:.2f}% flagged</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with rkpi3:
                st.markdown(
                    f"""
                    <div class="sim-kpi-card">
                        <div class="sim-kpi-label">Max Outlier Value</div>
                        <div class="sim-kpi-value">{max_outlier_display}</div>
                        <span class="sim-kpi-delta" style="color: #A1A1AA; background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.08);">{max_outlier_sub}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            plot_df = pd.DataFrame({
                "Row Index": radar_df.index,
                radar_col: series,
                "Status": ["Flagged Anomaly" if flag else "Normal" for flag in flagged_mask],
            }).dropna(subset=[radar_col])

            if len(plot_df) > 5000:
                anom_pts = plot_df[plot_df["Status"] == "Flagged Anomaly"]
                norm_pts = plot_df[plot_df["Status"] == "Normal"].sample(n=min(5000, int((plot_df["Status"] == "Normal").sum())), random_state=42)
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
                        "Flagged Anomaly": "#EF4444",
                    },
                )
                radar_fig.update_traces(marker=dict(size=7), selector=dict(mode="markers"))
                radar_fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(20, 20, 24, 0.6)",
                    font=dict(color="#E4E4E7", family="Inter, sans-serif"),
                    title_font=dict(size=15, color="#FAFAFA"),
                    xaxis=dict(gridcolor="rgba(255, 255, 255, 0.06)"),
                    yaxis=dict(gridcolor="rgba(255, 255, 255, 0.06)"),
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
    with st.expander(f"🚀 Portfolio Pack — {pack['dataset']}", expanded=True):
        tab_readme, tab_resume, tab_script = st.tabs([
            "📘 GitHub README.md",
            "📄 ATS Resume Bullets",
            "🎬 60s Video / LinkedIn Script",
        ])
        with tab_readme:
            st.download_button(
                "⬇️ Download README.md",
                data=pack["readme"],
                file_name="README.md",
                mime="text/markdown",
                key="download_readme_btn",
            )
            st.markdown(pack["readme"])
        with tab_resume:
            st.markdown(pack["resume"])
        with tab_script:
            st.markdown(pack["script"])

# 7. Empty-State Hero + 2x2 Quick-Action Cards OR Chat History
hero_placeholder = st.empty()
quick_prompt = st.session_state.pending_prompt
st.session_state.pending_prompt = None
just_started_viva = interview_viva_mode and not st.session_state.viva_active_prev

if not st.session_state.messages and not quick_prompt and not just_started_viva:
    with hero_placeholder.container():
        st.markdown(
            """
            <div class="hero-empty-wrap">
                <h1 class="hero-title">AnalyticsSathi</h1>
                <p class="hero-subtitle">Your AI-Powered Data Analytics Copilot</p>
            </div>
            """,
            unsafe_allow_html=True,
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

        with st.container():
            st.markdown('<div class="quick-cards-marker"></div>', unsafe_allow_html=True)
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

# Purane chat messages dikhana
is_ceo_view = st.session_state.audience_view == "👔 CEO View"
for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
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
                msg_col, edit_btn_col = st.columns([0.94, 0.06], gap="small")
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
    st.session_state.viva_active_prev = True
    st.session_state.viva_question_count = 1
    dataset_info = st.session_state.data_context if st.session_state.data_loaded else "No dataset uploaded yet (ask practical Data Analyst SQL, EDA, and business case questions)."
    analysis_context = build_analysis_summary(st.session_state.messages)
    viva_start_instruction = (
        "You are a strict, realistic Senior Data Analyst Hiring Manager conducting a live technical & business viva (5 questions total). "
        "Speak naturally in crisp Hinglish/English like a real interviewer in India/global tech teams. "
        "Do NOT write SQL code blocks for the candidate; test THEIR thinking.\n\n"
        f"Loaded Dataset Info:\n{dataset_info}\n\n"
        f"Candidate's Analysis So Far:\n{analysis_context}"
    )
    with st.chat_message("assistant"):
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
                st.markdown(first_q)
                ensure_chat_session("🎤 Interview Viva Session")
                st.session_state.messages.append({"role": "assistant", "content": first_q})
                st.session_state.chat_sessions[st.session_state.current_chat_id]["messages"] = st.session_state.messages
                save_chat_history(st.session_state.chat_sessions)
                st.rerun()
            else:
                st.session_state.viva_question_count = 0

# 8. Text ya Voice se naya prompt lena (Mic bar chat input ke saath aligned)
typed_prompt = st.chat_input("Ask anything about your data, run SQL, or create charts...")
audio_value = st.audio_input(
    "Voice prompt",
    key=f"voice_input_{st.session_state.voice_widget_key}",
    label_visibility="collapsed",
)
voice_prompt = None

if audio_value is not None:
    audio_bytes = audio_value.read()
    # Sirf tabhi process karo jab nayi recording aayi ho
    if audio_bytes != st.session_state.last_audio_bytes:
        st.session_state.last_audio_bytes = audio_bytes
        with st.spinner("🎙️ Aapki aawaz sun kar text bana raha hoon..."):
            audio_resp = safe_generate_content(
                contents=[
                    types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                    "Is audio mein user ne jo bola hai, use exact usi language (Hindi, Hinglish ya English) mein text likh do. Sirf spoken text likhna, kuch extra mat jodna."
                ]
            )
            if audio_resp is not None and getattr(audio_resp, "text", None):
                voice_prompt = audio_resp.text.strip()
                st.session_state.voice_widget_key += 1

# Teeno mein se jo bhi input aaya ho use prompt bana lo
prompt = quick_prompt or typed_prompt or voice_prompt
if prompt:
    hero_placeholder.empty()

# 9. Prompt par Viva Mode ya Live SQL + Charts + Insights chalana
if prompt:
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

        with st.chat_message("assistant"):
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

        with st.chat_message("assistant"):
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
                            "fig": fig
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