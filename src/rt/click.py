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


def _parse_target(target: str) -> Optional[tuple[str, int]]:
    """``"Tx 0"`` / ``"Rx 12"`` → ``("tx", 0)`` / ``("rx", 12)``; else ``None``."""
    if not isinstance(target, str):
        return None
    parts = target.split()
    if len(parts) != 2 or parts[0] not in ("Tx", "Rx"):
        return None
    try:
        idx = int(parts[1])
    except ValueError:
        return None
    if idx < 0:
        return None
    return parts[0].lower(), idx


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
        target: which endpoint to move, formatted as ``"Tx <i>"`` or
            ``"Rx <j>"`` (e.g. ``"Tx 0"``, ``"Rx 2"``). Anything else
            results in a no-op.
        last_sig: signature of the most recently consumed click — pass
            ``st.session_state["_rt_last_click_sig"]``.

    Returns:
        A dict of ``{session_state_key: value}`` updates to apply, or an
        empty dict when nothing has changed (no selection / stale selection /
        wrong-trace click / unparseable target). The caller writes each
        entry into ``st.session_state`` *before* the slider widgets render.
    """
    parsed = _parse_target(target)
    if parsed is None:
        return {}
    kind, index = parsed

    if sel_state is None:
        return {}
    selection = getattr(sel_state, "selection", None)
    points = getattr(selection, "points", None) or []
    if not points:
        return {}

    p = points[0]
    # Only act on heatmap clicks (curve 0) — ignore Tx / Rx marker traces.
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

    return {
        f"rt_{kind}_{index}_x": x,
        f"rt_{kind}_{index}_y": y,
        "_rt_last_click_sig": sig,
    }
