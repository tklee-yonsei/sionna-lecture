"""Publication-grade matplotlib rcParams for the lecture demos.

Use as a context manager so a single notebook / page can render a few
"styled" figures alongside default ones for the side-by-side comparison
in session 3.

Example
-------
>>> from src.viz.style import publication_style
>>> with publication_style():
...     fig, ax = plt.subplots()
...     ax.plot(x, y)
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import matplotlib.pyplot as plt


# Wong palette — colorblind-safe, paper-friendly, ordered for line plots.
PALETTE: tuple[str, ...] = (
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # purple
    "#F0E442",  # yellow
    "#56B4E9",  # sky blue
    "#E69F00",  # orange
)


PUBLICATION_RC: dict[str, object] = {
    "figure.figsize": (6.4, 4.0),
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.prop_cycle": plt.cycler("color", list(PALETTE)),
    "lines.linewidth": 2.0,
    "lines.markersize": 6,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 11,
    "xtick.direction": "out",
    "ytick.direction": "out",
}


@contextmanager
def publication_style() -> Iterator[None]:
    """Apply :data:`PUBLICATION_RC` for the duration of the ``with`` block.

    Reverts to whatever the user's matplotlib rcParams were on exit.
    """
    with plt.rc_context(PUBLICATION_RC):
        yield
