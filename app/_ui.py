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
/* The streamlit top toolbar (Deploy button, hamburger menu) sits on a
   floating bar. We make it transparent so it blends with the page, and
   reserve right-side room inside the hero so its controls do not
   collide with the toolbar buttons. */
[data-testid="stHeader"] {
    background: transparent;
    height: 0;
}
[data-testid="stToolbar"] {
    right: 0.6rem;
}

/* tighter top padding — the hero sits right under the floating toolbar */
.block-container { padding-top: 1.1rem; padding-bottom: 4rem; }

/* hero banner used by section_hero(). Colors inherit from streamlit's
   theme via `currentColor`/`var(--text-color)` so the same banner reads
   on both light and dark themes. */
.demo-hero {
    background: linear-gradient(135deg,
        rgba(0,114,178,0.16) 0%,
        rgba(213,94,0,0.10) 100%);
    border: 1px solid currentColor;
    border-color: color-mix(in srgb, currentColor 14%, transparent);
    border-radius: 14px;
    /* extra top padding + right padding to clear the floating toolbar's
       Deploy button and hamburger menu (~140px wide on the right) */
    padding: 1.4rem 11rem 1.25rem 1.4rem;
    margin-bottom: 1.4rem;
}
@media (max-width: 900px) {
    /* on narrow screens the toolbar wraps elsewhere — drop the reserved gutter */
    .demo-hero { padding-right: 1.4rem; }
}
.demo-hero h1 {
    margin: 0 0 .25rem 0;
    font-size: 1.65rem;
    letter-spacing: -0.01em;
    font-weight: 650;
    color: inherit;
}
.demo-hero p {
    margin: 0;
    color: inherit;
    opacity: 0.78;
    font-size: 0.95rem;
}
.demo-hero .crumbs {
    display: inline-block;
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: inherit;
    opacity: 0.65;
    margin-bottom: .35rem;
}

/* pill badges — translucent fills + colored text. The text colors are
   chosen to stay readable on both light and dark surfaces. */
.pill {
    display: inline-block;
    padding: 3px 11px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    margin-right: 6px;
    border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
    background: color-mix(in srgb, currentColor 5%, transparent);
    color: inherit;
}
.pill.good   { background: rgba(0,158,115,0.16); border-color: rgba(0,158,115,0.55); color:#017a59; }
.pill.accent { background: rgba(213,94,0,0.16);  border-color: rgba(213,94,0,0.55);  color:#a14400; }
.pill.warn   { background: rgba(230,159,0,0.18); border-color: rgba(230,159,0,0.55); color:#8a6000; }
.pill.info   { background: rgba(0,114,178,0.14); border-color: rgba(0,114,178,0.55); color:#005a8a; }

/* dark-theme overrides — brighter pill text so we don't lose contrast */
@media (prefers-color-scheme: dark) {
    .pill.good   { color:#7fe7c8; }
    .pill.accent { color:#f5b07a; }
    .pill.warn   { color:#f0cf7a; }
    .pill.info   { color:#7fc1f5; }
}

/* metric card emphasis */
[data-testid="stMetric"] {
    background: color-mix(in srgb, currentColor 3%, transparent);
    padding: .65rem .9rem;
    border-radius: 10px;
    border: 1px solid color-mix(in srgb, currentColor 10%, transparent);
}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p,
[data-testid="stMetricLabel"] div {
    color: inherit !important;
    opacity: 0.72;
    font-size: .78rem !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
[data-testid="stMetricValue"] {
    font-variant-numeric: tabular-nums;
    color: inherit;
}

/* subtle dividers between vertically stacked sections */
hr { border-color: color-mix(in srgb, currentColor 12%, transparent) !important; }

/* bordered control cards (st.container(border=True)) — match hero radius
   and use a soft inner background so the controls feel grouped */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 12px !important;
    border-color: color-mix(in srgb, currentColor 12%, transparent) !important;
    background: color-mix(in srgb, currentColor 2%, transparent);
    padding: 1rem 1.1rem 0.6rem !important;
    margin-bottom: 1.1rem;
}

/* sidebar group labels */
section[data-testid="stSidebar"] h3 {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: inherit;
    opacity: 0.68;
    margin-top: 1.1rem;
    margin-bottom: .4rem;
    font-weight: 600;
}

/* tabs — generous breathing room and a clearer active indicator */
[data-baseweb="tab-list"] {
    gap: 28px !important;
    border-bottom: 1px solid color-mix(in srgb, currentColor 12%, transparent);
    margin-bottom: .9rem;
}
[data-baseweb="tab"] {
    padding: 10px 4px !important;
    font-weight: 550;
    letter-spacing: 0.005em;
}
[data-baseweb="tab"][aria-selected="true"] {
    color: inherit;
}
[data-baseweb="tab-highlight"] {
    height: 3px !important;
    border-radius: 2px;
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
