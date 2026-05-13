"""Quick CLI sanity-check for the trained RadioUNet weights.

Loads ``assets/radiounet.pt``, picks a validation sample, runs inference, and
writes a 4-panel comparison PNG to ``assets/radiounet_test.png`` — no Streamlit
needed. Useful while training is mid-flight to confirm the model is producing
something reasonable before stopping it.

Usage:
    python scripts/infer_radiounet.py                     # random val sample
    python scripts/infer_radiounet.py --sample-idx 42     # specific sample
    python scripts/infer_radiounet.py --num-samples 3     # 3-up comparison grid
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.ml.radiomapseer import (
    enumerate_samples, find_dataset, load_antenna_position,
    load_building_map, load_coverage_map, train_val_split,
)
from src.ml.radiounet import RadioUNet, infer, load_weights


ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
WEIGHTS_PATH = ASSETS_DIR / "radiounet.pt"
OUTPUT_PATH = ASSETS_DIR / "radiounet_test.png"


def _render_one(ax_row, building, tx_yx, gt, pred, sample_label: str, ms: float):
    """Draw a single sample as a row of 4 subplots."""
    ax_in, ax_gt, ax_pred, ax_err = ax_row

    ax_in.imshow(building, cmap="gray_r", vmin=0, vmax=1)
    ax_in.scatter([tx_yx[1]], [tx_yx[0]], c="red", marker="D", s=30,
                  edgecolor="white", linewidths=0.8)
    ax_in.set_title(f"{sample_label}  ·  Input")
    ax_in.set_axis_off()

    ax_gt.imshow(gt, cmap="viridis", vmin=0, vmax=1)
    ax_gt.set_title("Ground truth (RT)")
    ax_gt.set_axis_off()

    ax_pred.imshow(pred, cmap="viridis", vmin=0, vmax=1)
    ax_pred.set_title(f"RadioUNet  ({ms:.1f} ms)")
    ax_pred.set_axis_off()

    err = pred - gt
    err_lim = max(float(np.abs(err).max()), 1e-3)
    ax_err.imshow(err, cmap="RdBu", vmin=-err_lim, vmax=err_lim)
    mae = float(np.abs(err).mean())
    ax_err.set_title(f"Error  (MAE = {mae:.4f})")
    ax_err.set_axis_off()


def main() -> None:
    p = argparse.ArgumentParser(description="Test the trained RadioUNet weights.")
    p.add_argument("--sample-idx", type=int, default=None,
                   help="Specific validation-sample index; random otherwise.")
    p.add_argument("--num-samples", type=int, default=3,
                   help="How many samples to render in the output grid.")
    p.add_argument("--seed", type=int, default=42,
                   help="Matches the seed used by the training script.")
    p.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    args = p.parse_args()

    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"Weights not found at {WEIGHTS_PATH}. "
            "Wait for the training script to print '★ saved' at least once."
        )

    device = "cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu"
    print(f"Device: {device}")

    paths = find_dataset()
    all_samples = enumerate_samples(paths)
    _, val_samples = train_val_split(all_samples, val_ratio=0.1, seed=args.seed)
    print(f"Validation pool: {len(val_samples):,} samples")

    rng = np.random.default_rng(args.seed)
    if args.sample_idx is not None:
        indices = [args.sample_idx]
    else:
        indices = rng.choice(len(val_samples), size=args.num_samples, replace=False)

    model = RadioUNet(base=32).to(device)
    load_weights(model, WEIGHTS_PATH, device=device)
    print(f"Loaded weights from {WEIGHTS_PATH}")

    # warm-up + actual timing (the first call hits CUDA kernel JIT)
    if len(indices) > 0:
        s0 = val_samples[int(indices[0])]
        warm = load_building_map(paths, s0.map_id)
        infer(model, warm, load_antenna_position(paths, s0), device=device)

    n = len(indices)
    fig, axes = plt.subplots(n, 4, figsize=(14, 3.2 * n), squeeze=False)

    for row, i in enumerate(indices):
        sample = val_samples[int(i)]
        building = load_building_map(paths, sample.map_id)
        tx_yx = load_antenna_position(paths, sample)
        gt = load_coverage_map(paths, sample)
        pred, ms = infer(model, building, tx_yx, device=device)

        mae = float(np.abs(pred - gt).mean())
        nmse_db = 10.0 * np.log10(
            max(float(((pred - gt) ** 2).mean()) /
                max(float((gt ** 2).mean()), 1e-12), 1e-12)
        )
        label = f"sample {i}  (map {sample.map_id}, tx {sample.tx_id})"
        print(
            f"  {label}: inference {ms:6.1f} ms, "
            f"MAE {mae:.4f}, NMSE {nmse_db:+.2f} dB"
        )
        _render_one(axes[row], building, tx_yx, gt, pred, label, ms)

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\n✓ Wrote comparison grid to {OUTPUT_PATH}")
    print(f"  ({OUTPUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
