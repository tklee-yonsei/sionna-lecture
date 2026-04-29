"""Generate a brick-textured render of ``simple_street_canyon`` for the gallery.

Run from inside the container::

    python scripts/render_textured_canyon.py

Output: ``assets/blender_renders/canyon_brick.png`` — picked up by the
Blender Gallery page on next refresh.
"""

from __future__ import annotations

from pathlib import Path

from src.rt.textured_render import render_with_textures


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_path = repo_root / "assets" / "blender_renders" / "canyon_brick.png"

    print(f"[textured-render] rendering simple_street_canyon → {out_path}")
    res = render_with_textures(
        "simple_street_canyon",
        out_path,
        # Keep scratch (textures, OBJs) outside the gallery dir so the
        # Streamlit page only sees the final PNG.
        work_dir=Path("/tmp/sionna_textured_work/canyon_brick"),
        camera_eye=(40.0, -90.0, 55.0),
        camera_target=(0.0, 0.0, 8.0),
        resolution=(900, 600),
        spp=128,
    )
    print(f"[textured-render] done — {out_path.stat().st_size:,} bytes")
    print(f"[textured-render] work dir kept at: {res.work_dir}")


if __name__ == "__main__":
    main()
