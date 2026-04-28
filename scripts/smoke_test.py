"""Sanity check for the Sionna lecture container.

Verifies:
  - Python version
  - PyTorch + CUDA + GPU detected
  - sionna and sionna_rt importable
"""

import sys


def line(label: str, value) -> None:
    print(f"  {label:<22} {value}")


def main() -> int:
    print("== Python ==")
    line("version", sys.version.split()[0])

    print("== PyTorch ==")
    try:
        import torch

        line("torch", torch.__version__)
        line("cuda available", torch.cuda.is_available())
        if torch.cuda.is_available():
            line("device", torch.cuda.get_device_name(0))
            cap = torch.cuda.get_device_capability(0)
            line("capability", f"sm_{cap[0]}{cap[1]}")
    except Exception as e:
        line("ERROR", e)
        return 1

    print("== Sionna ==")
    try:
        import sionna

        line("sionna", getattr(sionna, "__version__", "unknown"))
    except Exception as e:
        line("sionna ERROR", e)
        return 1

    # sionna-rt may expose itself as either ``sionna.rt`` (re-exported) or top-level ``sionna_rt``.
    rt_loaded = False
    for name in ("sionna.rt", "sionna_rt"):
        try:
            mod = __import__(name, fromlist=["*"])
            line(name, getattr(mod, "__version__", "OK"))
            rt_loaded = True
            break
        except Exception:
            continue
    if not rt_loaded:
        line("sionna-rt", "NOT FOUND (tried sionna.rt and sionna_rt)")
        return 1

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
