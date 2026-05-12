"""Shared styling helpers for the Streamlit demo pages.

We keep this lightweight on purpose — no external CSS frameworks, just a
small palette + a `<style>` block injected once per page so the look stays
consistent across Link-Level, Visualization, and PUSCH.
"""

from __future__ import annotations

import streamlit as st


# Wong colorblind-safe palette + neutral surface tones. Used by chart traces
# and accent strips; matching the matplotlib publication palette so plotly
# and matplotlib outputs look like siblings.
PALETTE = {
    "primary": "#0072B2",
    "accent": "#D55E00",
    "good": "#009E73",
    "warn": "#E69F00",
    "muted": "#6c7686",
    "bg_card": "rgba(255,255,255,0.02)",
    "border": "rgba(255,255,255,0.08)",
}


_GLOBAL_CSS = """
<style>
/* tighter top padding so the hero banner is the first thing visible */
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; }

/* hero banner used by section_hero() */
.demo-hero {
    background: linear-gradient(135deg,
        rgba(0,114,178,0.18) 0%,
        rgba(213,94,0,0.10) 100%);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 1.4rem;
}
.demo-hero h1 {
    margin: 0 0 .25rem 0;
    font-size: 1.65rem;
    letter-spacing: -0.01em;
    font-weight: 650;
}
.demo-hero p {
    margin: 0;
    color: rgba(255,255,255,0.72);
    font-size: 0.95rem;
}
.demo-hero .crumbs {
    display: inline-block;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: rgba(255,255,255,0.55);
    margin-bottom: .35rem;
}

/* pill badges (status / context tags) */
.pill {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    margin-right: 6px;
    border: 1px solid rgba(255,255,255,0.1);
    background: rgba(255,255,255,0.04);
    color: rgba(255,255,255,0.85);
}
.pill.good   { background: rgba(0,158,115,0.18); border-color: rgba(0,158,115,0.5); color:#7fe7c8; }
.pill.accent { background: rgba(213,94,0,0.18);  border-color: rgba(213,94,0,0.5);  color:#f5b07a; }
.pill.warn   { background: rgba(230,159,0,0.18); border-color: rgba(230,159,0,0.5); color:#f0cf7a; }
.pill.info   { background: rgba(0,114,178,0.18); border-color: rgba(0,114,178,0.5); color:#7fc1f5; }

/* metric card emphasis */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.025);
    padding: .65rem .9rem;
    border-radius: 10px;
    border: 1px solid rgba(255,255,255,0.06);
}
[data-testid="stMetricLabel"] p {
    color: rgba(255,255,255,0.6) !important;
    font-size: .78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
[data-testid="stMetricValue"] {
    font-variant-numeric: tabular-nums;
}

/* subtle dividers between vertically stacked sections */
hr { border-color: rgba(255,255,255,0.08) !important; }

/* sidebar group labels */
section[data-testid="stSidebar"] h3 {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: rgba(255,255,255,0.55);
    margin-top: 1.1rem;
    margin-bottom: .4rem;
    font-weight: 600;
}

/* tab pills slightly more prominent */
[data-baseweb="tab-list"] {
    gap: 4px;
}
[data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
}
</style>
"""


def apply_style() -> None:
    """Inject the global stylesheet. Safe to call once per page."""
    st.markdown(_GLOBAL_CSS, unsafe_allow_html=True)


def hero(crumb: str, title: str, subtitle: str) -> None:
    """Render the gradient page header.

    Args:
        crumb: uppercase context line, e.g. ``"세션 2 · DAY 1"``.
        title: main page title.
        subtitle: short tagline shown below the title.
    """
    st.markdown(
        f"""
        <div class="demo-hero">
            <div class="crumbs">{crumb}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def pill(text: str, kind: str = "info") -> str:
    """Return HTML for an inline pill badge. Caller wraps with `st.markdown(..., unsafe_allow_html=True)`."""
    return f'<span class="pill {kind}">{text}</span>'


def sidebar_group(label: str) -> None:
    """Render a small uppercase header inside the sidebar."""
    st.sidebar.markdown(f"### {label}")
