"""Sanity tests: the runtime environment can serve every Sionna lecture demo.

These run inside the docker container (``make test``). They do not assert
against specific package versions — version pinning lives in pyproject.toml /
Dockerfile and gets bumped intentionally. The purpose here is to fail loudly
when something fundamental (CUDA visibility, sionna import) breaks during a
rebuild.
"""

from __future__ import annotations

import pytest


def test_torch_imports_with_cuda_build():
    import torch

    assert "+cu" in torch.__version__, (
        f"PyTorch must be a CUDA build for the lecture demos; got {torch.__version__!r}"
    )


def test_cuda_runtime_available(has_cuda: bool):
    assert has_cuda, "CUDA runtime not visible from the container"


def test_gpu_compute_capability_is_ampere_or_newer(has_cuda: bool):
    if not has_cuda:
        pytest.skip("no CUDA")
    import torch

    major, minor = torch.cuda.get_device_capability(0)
    assert major >= 8, (
        f"Sionna RT and Mitsuba 3 expect Ampere+ (sm_80); got sm_{major}{minor} "
        f"on {torch.cuda.get_device_name(0)}"
    )


def test_sionna_imports_at_v2():
    import sionna

    version = getattr(sionna, "__version__", "")
    assert version.startswith("2."), (
        f"Lecture targets Sionna 2.x; current install reports {version!r}"
    )


def test_sionna_rt_importable():
    """``sionna.rt`` is the ray tracer; either re-export path must succeed."""
    last_error: Exception | None = None
    for module_name in ("sionna.rt", "sionna_rt"):
        try:
            __import__(module_name)
            return
        except Exception as exc:
            last_error = exc
    pytest.fail(f"Neither sionna.rt nor sionna_rt importable; last error: {last_error}")
