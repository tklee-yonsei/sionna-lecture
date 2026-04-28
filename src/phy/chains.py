"""Link-level simulation building blocks (Sionna 2.x, PyTorch backend).

Designed for the Day-1 lecture demo: a single, easy-to-read end-to-end function
that takes ``modulation`` and ``ebno_db``, runs ``Mapper -> AWGN -> Demapper``,
and returns the BER together with a sample of received symbols suitable for
plotting a constellation diagram.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from sionna.phy import config as sionna_config
from sionna.phy.mapping import BinarySource, Demapper, Mapper
from sionna.phy.utils import compute_ber, ebnodb2no, hard_decisions

from src.phy.channels import AVAILABLE_CHANNELS, apply_channel


SUPPORTED_MODULATIONS: dict[str, int] = {
    "QPSK": 2,
    "16QAM": 4,
    "64QAM": 6,
    "256QAM": 8,
}


@dataclass(frozen=True)
class LinkResult:
    """Outcome of a single link-level run at a fixed ``Eb/N0``."""

    modulation: str
    ebno_db: float
    channel: str
    num_bits: int
    ber: float
    rx_symbols: np.ndarray  # complex64, 1-D — sample slice for plotting (un-equalized)
    tx_symbols: np.ndarray  # complex64, 1-D — same length as rx_symbols


def _seed(seed: Optional[int]) -> None:
    """Seed every RNG that touches a Sionna chain.

    ``BinarySource`` uses Sionna's per-config generator (``sionna.phy.config.torch_rng``);
    AWGN noise comes from torch's global RNG. Both must be seeded for the demo
    to produce identical BER and constellations across runs.
    """
    if seed is None:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    sionna_config.seed = seed


def simulate_link(
    modulation: str,
    ebno_db: float,
    num_bits: int = 100_000,
    *,
    channel: str = "awgn",
    seed: Optional[int] = 0,
    sample_count: int = 2000,
) -> LinkResult:
    """Run Mapper → ``channel`` → (equalize) → Demapper.

    Args:
        modulation: one of :data:`SUPPORTED_MODULATIONS`.
        ebno_db: Eb/N0 in dB.
        num_bits: target bit count (rounded down to a whole number of symbols).
        channel: one of :data:`~src.phy.channels.AVAILABLE_CHANNELS`. AWGN
            is the textbook baseline; ``rayleigh-flat`` adds SISO flat
            block fading + ZF equalization.
        seed: seed for every RNG that touches the chain. ``None`` to skip.
        sample_count: number of rx symbols to keep on the result for plotting.
    """
    if modulation not in SUPPORTED_MODULATIONS:
        raise ValueError(
            f"unsupported modulation {modulation!r}; "
            f"choose from {list(SUPPORTED_MODULATIONS)}"
        )
    if channel not in AVAILABLE_CHANNELS:
        raise ValueError(
            f"unsupported channel {channel!r}; "
            f"choose from {list(AVAILABLE_CHANNELS)}"
        )

    _seed(seed)

    num_bits_per_symbol = SUPPORTED_MODULATIONS[modulation]
    num_symbols = max(1, num_bits // num_bits_per_symbol)
    bits_total = num_symbols * num_bits_per_symbol

    source = BinarySource()
    mapper = Mapper("qam", num_bits_per_symbol)
    demapper = Demapper("app", "qam", num_bits_per_symbol)

    bits = source([1, bits_total])
    x = mapper(bits)

    no = ebnodb2no(torch.tensor(float(ebno_db)), num_bits_per_symbol, coderate=1.0)
    y_plot, y_demap, no_demap = apply_channel(channel, x, no)

    llr = demapper(y_demap, no_demap)
    bits_hat = hard_decisions(llr)
    ber = float(compute_ber(bits, bits_hat))

    keep = min(int(sample_count), num_symbols)
    rx = y_plot.detach().cpu().numpy().reshape(-1)[:keep]
    tx = x.detach().cpu().numpy().reshape(-1)[:keep]

    return LinkResult(
        modulation=modulation,
        ebno_db=float(ebno_db),
        channel=channel,
        num_bits=bits_total,
        ber=ber,
        rx_symbols=rx,
        tx_symbols=tx,
    )


def simulate_awgn(
    modulation: str,
    ebno_db: float,
    num_bits: int = 100_000,
    *,
    seed: Optional[int] = 0,
    sample_count: int = 2000,
) -> LinkResult:
    """Backwards-compat shortcut: ``simulate_link(..., channel='awgn')``."""
    return simulate_link(
        modulation, ebno_db, num_bits,
        channel="awgn", seed=seed, sample_count=sample_count,
    )
