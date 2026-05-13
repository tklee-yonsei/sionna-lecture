"""Channel models for the Day-1 link-level demo.

We expose a small string-keyed registry (:data:`AVAILABLE_CHANNELS`) so the
Streamlit selector and CLI/tests can refer to channels by name without
caring about the underlying Sionna class. Two channels for now:

- ``awgn``: classic AWGN baseline (closed-form BER for QPSK is the textbook
  Q-function curve).
- ``rayleigh-flat``: SISO flat block-fading with one Rayleigh tap per
  symbol. ZF equalization is performed before demapping; the un-equalized
  ``y`` is returned for plotting so the page can show fading visually.

Multipath/TDL channels are intentionally out of scope here — they need
OFDM context which we do not yet expose.
"""

from __future__ import annotations

import torch

from sionna.phy.channel import AWGN, FlatFadingChannel

AVAILABLE_CHANNELS: tuple[str, ...] = ("awgn", "rayleigh-flat")


def _ensure_channel(name: str) -> str:
    if name not in AVAILABLE_CHANNELS:
        raise ValueError(
            f"unsupported channel {name!r}; choose from {list(AVAILABLE_CHANNELS)}"
        )
    return name


def apply_channel(
    name: str,
    x: torch.Tensor,
    no: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply ``name`` channel and return everything the chain needs downstream.

    Args:
        name: one of :data:`AVAILABLE_CHANNELS`.
        x: transmitted symbols, shape ``(1, N)`` complex.
        no: noise variance per complex dim (scalar tensor).

    Returns:
        ``y_for_plot``: what the constellation scatter should show. For AWGN
            this equals the demapper input; for ``rayleigh-flat`` it is the
            *un-equalized* received signal so the fading smear is visible.
        ``y_for_demap``: signal handed to ``Demapper`` (equalized for
            fading channels). Same shape as ``x``.
        ``no_for_demap``: noise variance passed to ``Demapper``. Scalar for
            AWGN; per-symbol for fading channels (because ZF equalization
            scales the noise by ``1/|h|^2``).
    """
    _ensure_channel(name)

    if name == "awgn":
        y = AWGN()(x, no)
        return y, y, no

    elif name == "rayleigh-flat":
        # SISO flat block fading, one h per symbol, ZF equalized.
        n = x.shape[-1]
        x_b = x.reshape(n, 1)
        channel = FlatFadingChannel(num_tx_ant=1, num_rx_ant=1, return_channel=True)
        y_b, h = channel(x_b, no)

        h_flat = h.reshape(-1)
        y_flat = y_b.reshape(-1)
        y_eq_flat = y_flat / h_flat
        # Sionna may produce h on a different device than the scalar `no`
        # (CPU-created via ebnodb2no). Align so the division does not raise.
        no_eq = no.to(h_flat.device) / (h_flat.abs() ** 2)

        return y_flat.reshape(1, n), y_eq_flat.reshape(1, n), no_eq.reshape(1, n)

    # _ensure_channel(name) above means we never reach here, but mypy/readers
    # appreciate the explicit dead branch.
    raise AssertionError(f"unreachable: {name!r}")
