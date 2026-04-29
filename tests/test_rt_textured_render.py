"""Tests for ``src.rt.textured_render``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.rt.textured_render import (
    make_brick_texture,
    make_ground_texture,
    render_with_textures,
)


# ---------- procedural textures (no GPU) ----------------------------------

def test_brick_texture_writes_a_color_image(tmp_path: Path):
    out = tmp_path / "brick.png"
    make_brick_texture(out, size=128)
    assert out.exists()
    from PIL import Image
    arr = np.array(Image.open(out))
    assert arr.ndim == 3 and arr.shape[2] == 3
    assert arr.shape[:2] == (128, 128)
    # Brick has both reddish bricks and lighter mortar — variance > 0
    assert arr[:, :, 0].std() > 5.0


def test_ground_texture_writes_a_gray_image(tmp_path: Path):
    out = tmp_path / "ground.png"
    make_ground_texture(out, size=64)
    assert out.exists()
    from PIL import Image
    arr = np.array(Image.open(out))
    assert arr.shape == (64, 64, 3)
    # All channels roughly equal ⇒ approximately gray
    chan_diff = np.abs(arr[:, :, 0].mean() - arr[:, :, 1].mean())
    assert chan_diff < 15


# ---------- end-to-end render (CUDA) --------------------------------------

@pytest.mark.gpu
def test_render_with_textures_produces_a_png(has_cuda, tmp_path: Path):
    if not has_cuda:
        pytest.skip("Mitsuba RGB rendering needs a GPU variant")
    out = tmp_path / "canyon_brick.png"
    res = render_with_textures(
        "simple_street_canyon",
        out,
        resolution=(160, 120),  # tiny for fast test
        spp=8,
    )
    assert res.output_path == out
    assert out.exists()
    assert out.stat().st_size > 1000  # real PNG, not empty
    # Loaded image has expected shape
    from PIL import Image
    arr = np.array(Image.open(out))
    assert arr.shape == (120, 160, 3)
    # Brick walls should add red content vs. uniform gray ⇒ R-channel > B-channel on average
    assert arr[:, :, 0].mean() > arr[:, :, 2].mean()


@pytest.mark.gpu
def test_render_with_custom_textures_uses_those_files(has_cuda, tmp_path: Path):
    """A blue-tinted custom 'brick' texture should make the render more blue."""
    if not has_cuda:
        pytest.skip("Mitsuba RGB rendering needs a GPU variant")
    blue_tex = tmp_path / "blue.png"
    arr = np.full((64, 64, 3), [40, 60, 200], dtype=np.uint8)
    from PIL import Image
    Image.fromarray(arr).save(blue_tex)

    out = tmp_path / "canyon_blue.png"
    render_with_textures(
        "simple_street_canyon",
        out,
        texture_per_kind={"building": blue_tex},
        resolution=(160, 120),
        spp=8,
    )
    rendered = np.array(Image.open(out))
    # B channel should clearly dominate R for buildings → average B > R
    assert rendered[:, :, 2].mean() > rendered[:, :, 0].mean()
