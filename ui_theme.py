"""Minimal, modern healthcare styling helpers for MediTrack."""

from __future__ import annotations

import html
import streamlit as st

MINIMAL_CSS = """
<style>
    :root {
        --mt-bg: #F8FAFC;
        --mt-surface: #FFFFFF;
        --mt-border: #E2E8F0;
        --mt-blue: #1D4ED8;
        --mt-blue-soft: #EFF6FF;
        --mt-teal: #0D9488;
        --mt-teal-dark: #0F766E;
        --mt-teal-soft: #F0FDFA;
        --mt-text: #0F172A;
        --mt-muted: #475569;
        --mt-green-bg: #ECFDF5;
        --mt-green-fg: #065F46;
        --mt-amber-bg: #FFFBEB;
        --mt-amber-fg: #92400E;
        --mt-red-bg: #FEF2F2;
        --mt-red-fg: #991B1B;
    }

    .stApp {
        background-color: var(--mt-bg);
        color: var(--mt-text);
        font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Clean light sidebar */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid var(--mt-border);
        color: var(--mt-text);
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.35rem;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 10px;
        padding: 0.5rem 0.7rem;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background-color: var(--mt-blue-soft);
        border-color: #DBEAFE;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background-color: var(--mt-teal-soft);
        border-color: #99F6E4;
        color: var(--mt-teal-dark);
        font-weight: 600;
    }

    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
        color: var(--mt-teal-dark) !important;
        font-weight: 700 !important;
    }

    .block-container {
        padding-top: 2.8rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }

    .mt-sidebar-brand {
        padding: 0.2rem 0 0.8rem 0;
        margin-bottom: 0.75rem;
        border-bottom: 1px solid var(--mt-border);
    }

    .mt-sidebar-brand-title {
        font-size: 1.25rem;
        font-weight: 800;
        color: var(--mt-text);
        letter-spacing: -0.02em;
        margin: 0;
    }

    .mt-sidebar-brand-sub {
        font-size: 0.78rem;
        color: var(--mt-muted);
        margin: 0.15rem 0 0 0;
    }

    .mt-page-header {
        margin-bottom: 1.1rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid var(--mt-border);
    }

    .mt-page-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: var(--mt-text);
        letter-spacing: -0.02em;
        margin: 0;
    }

    .mt-page-sub {
        font-size: 0.96rem;
        color: var(--mt-muted);
        margin: 0.28rem 0 0 0;
    }

    .mt-card {
        background-color: var(--mt-surface);
        border: 1px solid var(--mt-border);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
    }

    .mt-card-accent {
        border-left: 4px solid var(--mt-teal);
    }

    .mt-agent-card {
        background-color: var(--mt-surface);
        border: 1px solid var(--mt-border);
        border-top: 3px solid var(--mt-blue);
        border-radius: 12px;
        padding: 1rem 1.1rem 0.9rem 1.1rem;
        margin-bottom: 0.65rem;
        min-height: 126px;
    }

    .mt-agent-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--mt-text);
        margin: 0 0 0.35rem 0;
    }

    .mt-agent-desc {
        font-size: 0.88rem;
        color: var(--mt-muted);
        line-height: 1.45;
        margin: 0;
    }

    .mt-metric-card {
        background-color: var(--mt-surface);
        border: 1px solid var(--mt-border);
        border-top: 3px solid var(--mt-teal);
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.75rem;
    }

    .mt-metric-label {
        font-size: 0.76rem;
        font-weight: 700;
        color: var(--mt-muted);
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    .mt-metric-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: var(--mt-text);
        margin: 0.2rem 0 0.1rem 0;
        line-height: 1.15;
    }

    .mt-metric-sub {
        font-size: 0.8rem;
        color: var(--mt-teal-dark);
        font-weight: 500;
    }

    .mt-section-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: var(--mt-text);
        margin: 0.75rem 0 0.45rem 0;
        letter-spacing: -0.01em;
    }

    .mt-badge {
        display: inline-block;
        padding: 0.16rem 0.58rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        line-height: 1.4;
    }

    .mt-badge-ok {
        background-color: var(--mt-green-bg);
        color: var(--mt-green-fg);
    }

    .mt-badge-warn {
        background-color: var(--mt-amber-bg);
        color: var(--mt-amber-fg);
    }

    .mt-badge-danger {
        background-color: var(--mt-red-bg);
        color: var(--mt-red-fg);
    }

    .mt-badge-info {
        background-color: var(--mt-blue-soft);
        color: var(--mt-blue);
    }

    .mt-badge-teal {
        background-color: var(--mt-teal-soft);
        color: var(--mt-teal-dark);
    }

    div[data-testid="stDataFrame"] {
        background-color: var(--mt-surface);
        border: 1px solid var(--mt-border);
        border-radius: 10px;
        padding: 0.2rem;
    }
</style>
"""


def inject_theme() -> None:
    """Inject the minimal MediTrack healthcare stylesheet."""
    st.markdown(MINIMAL_CSS, unsafe_allow_html=True)


def status_badge(status: str) -> str:
    """Return a readable HTML status pill."""
    normalized = (status or "").strip().lower()
    if normalized in {"active", "completed", "confirmed", "verified", "indexed", "low", "ok", "approved"}:
        variant = "mt-badge-ok"
    elif normalized in {"pending", "scheduled", "in_progress", "needs_review", "pending_review", "pending_approval", "medium", "warning"}:
        variant = "mt-badge-warn"
    elif normalized in {"overdue", "high", "error", "failed", "rejected"}:
        variant = "mt-badge-danger"
    elif normalized in {"ready", "configured", "synthetic"}:
        variant = "mt-badge-teal"
    else:
        variant = "mt-badge-info"
    label = html.escape(status.replace("_", " ").title())
    return f'<span class="mt-badge {variant}">{label}</span>'


def render_page_header(
    eyebrow: str,
    title: str,
    subtitle: str,
    *,
    provenance_pill: str | None = None,
) -> None:
    """Render a clean, minimal page title and subtitle without heavy banners."""
    _ = eyebrow
    _ = provenance_pill
    st.markdown(
        f"""
        <div class="mt-page-header">
            <h1 class="mt-page-title">{html.escape(title)}</h1>
            <p class="mt-page-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, source_tag: str | None = None) -> None:
    """Render a clean section heading."""
    sub = f" <span style='font-size:0.8rem;font-weight:500;color:#64748B;'>· {html.escape(source_tag)}</span>" if source_tag else ""
    st.markdown(
        f'<div class="mt-section-title">{html.escape(title)}{sub}</div>',
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtext: str = "") -> None:
    """Render a clean metric card backed by SQLite counts."""
    sub_html = f'<div class="mt-metric-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="mt-metric-card">
            <div class="mt-metric-label">{html.escape(label)}</div>
            <div class="mt-metric-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
