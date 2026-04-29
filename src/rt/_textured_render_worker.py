"""Subprocess worker for the textured Mitsuba render.

Lives in its own module so :mod:`multiprocessing` (spawn) can import only
this file in the child process and *not* pull in Sionna. Sionna's import
side-effect is registering a custom Mitsuba mono variant, and we need a
clean RGB-variant slate for textured BSDFs.
"""

from __future__ import annotations

from typing import Mapping, Optional


def render_worker(
    *,
    obj_paths: Mapping[str, str],
    kind_by_name: Mapping[str, str],
    floor_texture: str,
    building_texture: str,
    camera_eye: tuple[float, float, float],
    camera_target: tuple[float, float, float],
    camera_up: tuple[float, float, float],
    resolution: tuple[int, int],
    fov_deg: float,
    spp: int,
    envmap: Optional[str],
    constant_radiance: float,
    output_path: str,
) -> None:
    """Render textured scene to ``output_path``. Runs in a fresh process."""
    import mitsuba as mi  # noqa: F401  (variant must be set before further mi use)

    # Pick the best RGB variant available.
    available = mi.variants()
    for v in ("cuda_ad_rgb", "llvm_ad_rgb", "scalar_rgb"):
        if v in available:
            mi.set_variant(v)
            break
    else:
        raise RuntimeError(f"no RGB Mitsuba variant available (have {available})")

    scene_dict: dict = {
        "type": "scene",
        "integrator": {"type": "path", "max_depth": 4},
        "sensor": {
            "type": "perspective",
            "fov": float(fov_deg),
            "to_world": mi.ScalarTransform4f().look_at(
                origin=list(camera_eye),
                target=list(camera_target),
                up=list(camera_up),
            ),
            "film": {
                "type": "hdrfilm",
                "width": int(resolution[0]),
                "height": int(resolution[1]),
                "pixel_format": "rgb",
            },
        },
    }
    if envmap:
        scene_dict["emitter"] = {"type": "envmap", "filename": envmap}
    else:
        scene_dict["emitter"] = {
            "type": "constant",
            "radiance": {"type": "rgb", "value": float(constant_radiance)},
        }

    for name, obj_path in obj_paths.items():
        kind = kind_by_name.get(name, "building")
        tex = floor_texture if kind == "floor" else building_texture
        scene_dict[name] = {
            "type": "obj",
            "filename": obj_path,
            "bsdf": {
                "type": "diffuse",
                "reflectance": {"type": "bitmap", "filename": tex},
            },
        }

    scene = mi.load_dict(scene_dict)
    img = mi.render(scene, spp=int(spp))

    import numpy as np
    from PIL import Image
    arr = np.asarray(img, dtype=np.float32)
    arr = np.clip(arr ** (1.0 / 2.2) * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(arr).save(output_path)
