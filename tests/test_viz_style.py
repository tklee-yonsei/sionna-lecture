"""Tests for ``src.viz.style``."""

from __future__ import annotations

import re

import matplotlib.pyplot as plt

from src.viz.style import PALETTE, PUBLICATION_RC, publication_style


HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


def test_palette_entries_are_hex_colours():
    assert len(PALETTE) >= 5, "palette should have enough colours for 3+ overlaid lines"
    for c in PALETTE:
        assert HEX.match(c), c
    assert len(set(PALETTE)) == len(PALETTE), "palette colours must be unique"


def test_publication_rc_overrides_apply_inside_context():
    plt.rcParams["lines.linewidth"] = 0.5  # set a marker we can detect
    with publication_style():
        assert plt.rcParams["lines.linewidth"] == PUBLICATION_RC["lines.linewidth"]
        assert plt.rcParams["axes.spines.top"] is False
    # Reverted on exit
    assert plt.rcParams["lines.linewidth"] == 0.5


def test_publication_rc_keeps_defaults_for_unrelated_settings():
    """Style must not stomp on settings it has no opinion about (sanity check
    that we are not nuking the whole rcParams)."""
    untouched = "image.cmap"
    before = plt.rcParams[untouched]
    with publication_style():
        during = plt.rcParams[untouched]
    assert before == during
