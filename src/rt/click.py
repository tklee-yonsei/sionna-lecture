"""Pure click-event reducer for the Ray Tracing page.

The Ray Tracing page lets users click on the Coverage Map heatmap to set
either the Tx or the Rx position. Streamlit stores the plotly-chart
selection in session state across reruns, so we need a tiny reducer that
decides whether the *current* selection is new (vs. one we already
consumed) and what session-state updates it implies.

Kept Streamlit-free so it is testable without a Streamlit harness.
"""

from __future__ import annotations

from typing import Any, Optional

ClickSignature = tuple


def update_for_click(
    sel_state: Any,
    *,
    target: str,
    last_sig: Optional[ClickSignature] = None,
) -> dict[str, Any]:
    """Decide what session-state changes a fresh map click implies.

    Args:
        sel_state: Streamlit's selection-state object for the chart, or
            ``None`` if no widget event has fired yet. Expected to expose
            ``sel_state.selection.points`` — a list of point dicts.
        target: ``"Tx"`` or ``"Rx"`` — which endpoint to move.
        last_sig: signature of the most recently consumed click. Pass the
            value of ``_rt_last_click_sig`` from session state.

    Returns:
        A dict of ``{session_state_key: value}`` updates to apply, or an
        empty dict when nothing has changed (no selection / stale selection /
        wrong-trace click). The caller writes each entry into
        ``st.session_state`` *before* the relevant widgets are rendered so
        the sliders pick up the new values.
    """
    if sel_state is None:
        return {}

    selection = getattr(sel_state, "selection", None)
    points = getattr(selection, "points", None) or []
    if not points:
        return {}

    p = points[0]
    # Only act on heatmap clicks (curve 0) — ignore the Tx / Rx markers.
    if p.get("curve_number") != 0:
        return {}

    try:
        x = float(p["x"])
        y = float(p["y"])
    except (TypeError, KeyError, ValueError):
        return {}

    sig: ClickSignature = (
        p.get("curve_number"),
        p.get("point_number"),
        round(x, 4),
        round(y, 4),
    )
    if sig == last_sig:
        return {}

    if target not in ("Tx", "Rx"):
        return {}
    prefix = "rt_tx" if target == "Tx" else "rt_rx"
    return {
        f"{prefix}_x": x,
        f"{prefix}_y": y,
        "_rt_last_click_sig": sig,
    }
