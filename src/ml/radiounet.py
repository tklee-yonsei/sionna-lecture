"""Small U-Net for radio-map estimation.

Architecture: standard encoder-decoder with 4 downsampling levels, skip
connections, double-conv blocks. ~1-2M parameters — trains in ~30 min on
an RTX 3090, runs inference in single-digit ms.

Input  (B, 2, 256, 256): channel 0 = building map (0/1), channel 1 = Tx one-hot
Output (B, 1, 256, 256): predicted coverage map normalised to [0, 1]
"""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- model -----------------------------------------------------------

class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # match shapes if odd-sized inputs ever come through
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                              align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class RadioUNet(nn.Module):
    """U-Net for (building+Tx) → coverage estimation."""

    def __init__(self, in_channels: int = 2, out_channels: int = 1, base: int = 32):
        super().__init__()
        self.inc = DoubleConv(in_channels, base)
        self.d1 = Down(base, base * 2)
        self.d2 = Down(base * 2, base * 4)
        self.d3 = Down(base * 4, base * 8)
        self.d4 = Down(base * 8, base * 16)
        self.u1 = Up(base * 16, base * 8, base * 8)
        self.u2 = Up(base * 8, base * 4, base * 4)
        self.u3 = Up(base * 4, base * 2, base * 2)
        self.u4 = Up(base * 2, base, base)
        self.outc = nn.Conv2d(base, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.d1(x1)
        x3 = self.d2(x2)
        x4 = self.d3(x3)
        x5 = self.d4(x4)
        y = self.u1(x5, x4)
        y = self.u2(y, x3)
        y = self.u3(y, x2)
        y = self.u4(y, x1)
        return torch.sigmoid(self.outc(y))


# ---------- helpers ---------------------------------------------------------

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_weights(model: RadioUNet, path: Path | str, device: str = "cpu") -> RadioUNet:
    """Load weights into the model, returning the same instance."""
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def infer(
    model: RadioUNet,
    building_map: np.ndarray,
    tx_yx: tuple[int, int],
    device: str = "cpu",
) -> tuple[np.ndarray, float]:
    """Run a single inference pass and return (coverage_pred, elapsed_ms).

    Args:
        model: trained :class:`RadioUNet` in eval mode.
        building_map: (H, W) float32 in [0, 1].
        tx_yx: (row, col) Tx pixel.
        device: ``cpu`` or ``cuda``.
    """
    H, W = building_map.shape
    tx = np.zeros((H, W), dtype=np.float32)
    y, x = tx_yx
    if 0 <= y < H and 0 <= x < W:
        tx[y, x] = 1.0

    inp = np.stack([building_map.astype(np.float32), tx], axis=0)[None]  # (1, 2, H, W)
    t = torch.from_numpy(inp).to(device)
    model.eval()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        pred = model(t)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return pred.squeeze().detach().cpu().numpy(), elapsed_ms
