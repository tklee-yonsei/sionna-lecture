"""Train RadioUNet on RadioMapSeer.

Usage (typical):
    python scripts/train_radiounet.py --epochs 30 --batch 16

Outputs:
    assets/radiounet.pt              (final weights)
    assets/radiounet_train_log.json  (per-epoch losses + timings)

Prerequisite — RadioMapSeer dataset present under ``assets/radiomapseer/``.
Run ``scripts/download_radiomapseer.py`` first.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.ml.radiomapseer import (
    RadioMapSeerDataset, enumerate_samples, find_dataset, train_val_split,
)
from src.ml.radiounet import RadioUNet, count_params


ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def train(args: argparse.Namespace) -> None:
    device = (
        "cuda" if (torch.cuda.is_available() and not args.cpu)
        else "cpu"
    )
    print(f"Device: {device}")
    if device == "cpu":
        print(
            "⚠ Training on CPU will be extremely slow (~hours). "
            "Strongly recommended to run on a CUDA-capable host."
        )

    # --- dataset --------------------------------------------------------
    paths = find_dataset()
    all_samples = enumerate_samples(paths)
    if args.max_samples:
        all_samples = all_samples[: args.max_samples]
    train_samples, val_samples = train_val_split(
        all_samples, val_ratio=args.val_ratio, seed=args.seed,
    )
    print(
        f"Samples: {len(all_samples):,}   "
        f"train {len(train_samples):,} / val {len(val_samples):,}"
    )

    train_ds = RadioMapSeerDataset(train_samples, paths, tx_blur_sigma=args.tx_blur)
    val_ds = RadioMapSeerDataset(val_samples, paths, tx_blur_sigma=args.tx_blur)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, pin_memory=(device == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=(device == "cuda"),
    )

    # --- model + optimiser ---------------------------------------------
    model = RadioUNet(base=args.base).to(device)
    print(f"Model parameters: {count_params(model):,}")
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.L1Loss()

    # --- training loop --------------------------------------------------
    log: list[dict] = []
    best_val = float("inf")
    out_weights = ASSETS_DIR / "radiounet.pt"
    out_log = ASSETS_DIR / "radiounet_train_log.json"
    out_weights.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        train_loss = 0.0
        n_train = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            pred = model(x)
            loss = loss_fn(pred, y)
            optim.zero_grad()
            loss.backward()
            optim.step()
            train_loss += loss.item() * x.size(0)
            n_train += x.size(0)
        train_loss /= max(n_train, 1)

        # validation
        model.eval()
        val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                pred = model(x)
                val_loss += loss_fn(pred, y).item() * x.size(0)
                n_val += x.size(0)
        val_loss /= max(n_val, 1)

        elapsed = time.time() - t0
        log.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "elapsed_s": elapsed,
        })
        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), out_weights)
            marker = "  ★ saved"
        print(
            f"epoch {epoch:>3}/{args.epochs}  "
            f"train L1 {train_loss:.4f}   val L1 {val_loss:.4f}   "
            f"{elapsed:.1f}s{marker}"
        )

        with open(out_log, "w") as f:
            json.dump(log, f, indent=2)

    print(f"\n✓ Best val L1 = {best_val:.4f}")
    print(f"✓ Weights → {out_weights}")
    print(f"✓ Log     → {out_log}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train RadioUNet on RadioMapSeer.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base", type=int, default=32,
                   help="Base channel count — controls model size.")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-samples", type=int, default=None,
                   help="Optional cap on total samples (for fast smoke runs).")
    p.add_argument("--tx-blur", type=float, default=0.0,
                   help="Gaussian sigma for Tx one-hot smoothing (paper uses ~4).")
    p.add_argument("--cpu", action="store_true",
                   help="Force CPU training (very slow — debug only).")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
