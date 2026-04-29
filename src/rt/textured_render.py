"""Render a Sionna scene with **textured BSDFs** via a parallel Mitsuba 3 scene.

Sionna's :class:`ITURadioMaterial` is the only BSDF on shapes inside a Sionna
scene — and it only carries a flat RGB ``color`` for visualisation, with no
texture-image slot. So 'paint these buildings with a brick texture' isn't a
direct knob on the Sionna scene.

This module sidesteps that: we extract the same meshes Sionna uses, write
them to OBJ, then build a *separate* Mitsuba scene with textured ``diffuse``
BSDFs and render. Sionna's RT scene is untouched — its CIR / coverage
results are not affected. The output is a textured PNG that fits naturally
into the Blender Gallery surface.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

from src.rt.geometry import SceneMesh, extract_scene_geometry


# Mesh cache shared across calls. Sionna's load_scene only works under its
# mono Mitsuba variant; once we switch to RGB for rendering, subsequent
# calls cannot re-extract. Caching lets a single Python process render
# multiple scenes / variants of the same scene without re-extracting.
_MESH_CACHE_DIR = Path("/tmp/_sionna_textured_mesh_cache")


@dataclass(frozen=True)
class TexturedRenderResult:
    """Outcome of one :func:`render_with_textures` call."""
    output_path: Path
    work_dir: Path
    spp: int
    resolution: tuple[int, int]


def make_brick_texture(out_path: Path, *, size: int = 512) -> Path:
    """Write a simple procedural red-brick texture to ``out_path``.

    Reasonable enough for a lecture demo so we don't have to ship any
    image assets. Bricks are 64 × 32 px with 4 px mortar; alternate rows
    offset by half a brick.
    """
    from PIL import Image

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.full((size, size, 3), [165, 75, 60], dtype=np.uint8)
    # Subtle per-pixel noise so bricks don't look perfectly flat
    rng = np.random.default_rng(0)
    arr = (arr.astype(int) + rng.integers(-12, 12, size=arr.shape)).clip(0, 255).astype(np.uint8)

    brick_h, brick_w, mortar = 32, 64, 4
    mortar_color = np.array([220, 215, 205], dtype=np.uint8)
    for row in range(0, size, brick_h):
        offset = (row // brick_h) % 2 * (brick_w // 2)
        # Horizontal mortar line
        arr[row:row + mortar, :] = mortar_color
        # Vertical mortar lines, offset on alternate rows
        for col in range(offset, size, brick_w):
            arr[row:row + brick_h, col:col + mortar] = mortar_color

    Image.fromarray(arr).save(out_path)
    return out_path


def make_ground_texture(out_path: Path, *, size: int = 512) -> Path:
    """Asphalt-ish gray texture for the floor."""
    from PIL import Image
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    base = np.full((size, size, 3), [85, 85, 90], dtype=np.uint8)
    base = (base.astype(int) + rng.integers(-10, 10, size=base.shape)).clip(0, 255).astype(np.uint8)
    Image.fromarray(base).save(out_path)
    return out_path


def _write_obj(path: Path, mesh: SceneMesh) -> None:
    lines = [f"# {mesh.name}"]
    for v in mesh.vertices:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for f in mesh.faces:
        lines.append(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}")
    path.write_text("\n".join(lines) + "\n")


def render_with_textures(
    scene_name: str,
    output_path: Path | str,
    *,
    work_dir: Optional[Path] = None,
    texture_per_kind: Optional[Mapping[str, Path]] = None,
    camera_eye: tuple[float, float, float] = (0.0, -100.0, 60.0),
    camera_target: tuple[float, float, float] = (0.0, 0.0, 5.0),
    camera_up: tuple[float, float, float] = (0.0, 0.0, 1.0),
    resolution: tuple[int, int] = (800, 600),
    fov_deg: float = 45.0,
    spp: int = 64,
    envmap: Optional[Path] = None,
    constant_radiance: float = 1.2,
) -> TexturedRenderResult:
    """Render ``scene_name`` to ``output_path`` with textured BSDFs.

    Args:
        scene_name: a scene listed in :data:`src.rt.scenes.AVAILABLE_SCENES`.
        output_path: where the final PNG goes.
        work_dir: scratch dir for OBJ files; created if missing. Default:
            sibling of ``output_path``.
        texture_per_kind: ``{"building": brick.png, "floor": ground.png}``.
            Missing kinds get auto-generated procedural textures.
        camera_eye, camera_target, camera_up: pinhole camera placement.
        resolution: rendered image size.
        fov_deg: vertical field of view in degrees.
        spp: samples per pixel; bigger = cleaner.
        envmap: optional path to an HDR environment map. If ``None``, a
            constant white sky is used.
        constant_radiance: brightness of the fallback constant sky.
    """
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if work_dir is None:
        work_dir = output_path.parent / f".{output_path.stem}_work"
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    # Default textures
    tex = dict(texture_per_kind or {})
    if "building" not in tex:
        tex["building"] = make_brick_texture(work_dir / "brick.png")
    if "floor" not in tex:
        tex["floor"] = make_ground_texture(work_dir / "ground.png")

    # Extract Sionna meshes FIRST — needs Sionna's mono Mitsuba variant.
    # Cache OBJ files in a process-wide stable dir (not per-call) so a
    # subsequent render after the variant switch can reuse them.
    meshes_cache_dir = _MESH_CACHE_DIR / scene_name
    obj_paths: dict[str, Path] = {}
    if meshes_cache_dir.exists() and any(meshes_cache_dir.glob("*.obj")):
        for obj_path in sorted(meshes_cache_dir.glob("*.obj")):
            obj_paths[obj_path.stem] = obj_path
        meshes = []  # kind info inferred from filename below
    else:
        meshes_cache_dir.mkdir(parents=True, exist_ok=True)
        meshes = extract_scene_geometry(scene_name)
        for m in meshes:
            safe = m.name.replace("/", "_").replace("\\", "_")
            obj_path = meshes_cache_dir / f"{safe}.obj"
            _write_obj(obj_path, m)
            obj_paths[m.name] = obj_path

    # ----- variant isolation -------------------------------------------
    # Mitsuba's variant is process-global. Sionna's RT scenes only load
    # under its mono variant, so we mustn't switch the parent process to
    # an RGB variant — anything that calls into Sionna afterwards breaks.
    # Spawn a fresh interpreter, render there, exit.
    import multiprocessing as mp
    from src.rt._textured_render_worker import render_worker

    # Build a name → kind map. If we have SceneMesh objects (fresh extract),
    # use their .kind property. If we're reading cached OBJs, fall back on
    # a name heuristic (anything containing 'floor'/'ground' is floor).
    if meshes:
        kind_by_name = {m.name: m.kind for m in meshes}
    else:
        kind_by_name = {
            name: ("floor" if any(k in name.lower() for k in ("floor", "ground"))
                   else "building")
            for name in obj_paths
        }

    obj_paths_str = {n: str(p) for n, p in obj_paths.items()}
    floor_tex = str(Path(tex["floor"]).resolve())
    building_tex = str(Path(tex["building"]).resolve())
    envmap_str = str(Path(envmap).resolve()) if envmap else None

    ctx = mp.get_context("spawn")
    proc = ctx.Process(
        target=render_worker,
        kwargs=dict(
            obj_paths=obj_paths_str,
            kind_by_name=dict(kind_by_name),
            floor_texture=floor_tex,
            building_texture=building_tex,
            camera_eye=tuple(camera_eye),
            camera_target=tuple(camera_target),
            camera_up=tuple(camera_up),
            resolution=tuple(int(x) for x in resolution),
            fov_deg=float(fov_deg),
            spp=int(spp),
            envmap=envmap_str,
            constant_radiance=float(constant_radiance),
            output_path=str(output_path),
        ),
    )
    proc.start()
    proc.join()
    if proc.exitcode != 0:
        raise RuntimeError(
            f"textured render subprocess failed with exit code {proc.exitcode}"
        )
    if not output_path.exists():
        raise RuntimeError("textured render finished but output PNG is missing")

    return TexturedRenderResult(
        output_path=output_path,
        work_dir=work_dir,
        spp=int(spp),
        resolution=tuple(int(x) for x in resolution),
    )
