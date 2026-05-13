"""5G NR PUSCH end-to-end simulation for the Day-1 lecture demo.

A single call to :func:`simulate_pusch` runs one slot of the 3GPP NR uplink
shared channel through the requested channel model (AWGN or one of two CDL
profiles) and returns BER plus enough metadata for the Streamlit page to draw
a resource grid heatmap and a channel-response snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from sionna.phy import config as sionna_config
from sionna.phy.channel import AWGN, OFDMChannel
from sionna.phy.channel.tr38901 import CDL, AntennaArray
from sionna.phy.nr import PUSCHConfig, PUSCHReceiver, PUSCHTransmitter
from sionna.phy.utils import compute_ber, ebnodb2no


PUSCH_CHANNELS: tuple[str, ...] = ("awgn", "cdl-a", "cdl-c")

# 7 NR MCS picks that span low-rate QPSK → high-rate 64QAM. Indices come from
# 3GPP TS 38.214 Table 5.1.3.1-1 (mcs_table=1). The label is what the
# Streamlit selectbox shows.
MCS_PRESETS: dict[str, int] = {
    "QPSK · R≈0.12 (MCS 0, robust)": 0,
    "QPSK · R≈0.44 (MCS 6)": 6,
    "16QAM · R≈0.37 (MCS 11)": 11,
    "16QAM · R≈0.54 (MCS 14, default)": 14,
    "64QAM · R≈0.51 (MCS 19)": 19,
    "64QAM · R≈0.75 (MCS 24)": 24,
    "64QAM · R≈0.89 (MCS 27, aggressive)": 27,
}


@dataclass(frozen=True)
class PuschResult:
    """One PUSCH-slot batch through ``channel`` at ``ebno_db``."""

    channel: str
    ebno_db: float
    mcs_index: int
    num_bits_per_symbol: int
    coderate: float
    num_info_bits: int
    ber: float
    pilot_mask: np.ndarray            # (num_ofdm_symbols, fft_size) bool — pilot positions
    rx_grid_abs: np.ndarray            # (num_ofdm_symbols, fft_size) — |y| averaged over batch
    channel_freq_abs: Optional[np.ndarray]  # (num_ofdm_symbols, fft_size) or None for AWGN


def _seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    sionna_config.seed = seed


def _make_cdl(model: str, carrier_frequency: float = 3.5e9) -> CDL:
    ut_array = AntennaArray(
        num_rows=1, num_cols=1,
        polarization="single", polarization_type="V",
        antenna_pattern="omni", carrier_frequency=carrier_frequency,
    )
    bs_array = AntennaArray(
        num_rows=1, num_cols=1,
        polarization="single", polarization_type="V",
        antenna_pattern="38.901", carrier_frequency=carrier_frequency,
    )
    return CDL(
        model=model, delay_spread=100e-9, carrier_frequency=carrier_frequency,
        ut_array=ut_array, bs_array=bs_array, direction="uplink",
        min_speed=0.0, max_speed=0.0,
    )


def simulate_pusch(
    ebno_db: float,
    *,
    channel: str = "awgn",
    mcs_index: int = 14,
    batch_size: int = 4,
    seed: Optional[int] = 0,
) -> PuschResult:
    """Run one PUSCH slot (14 OFDM symbols) through ``channel``.

    Args:
        ebno_db: Eb/N0 in dB. Eb is the info-bit energy (PUSCH applies its own
            LDPC coding internally, so the rate is baked in via
            ``cfg.tb.target_coderate``).
        channel: ``"awgn"``, ``"cdl-a"`` (LOS-ish) or ``"cdl-c"`` (urban NLOS).
        mcs_index: 3GPP TS 38.214 Table 5.1.3.1-1 index (0-27).
        batch_size: number of slots per call (averaged for the grid heatmap).
        seed: RNG seed for reproducible bits + channel realisations.
    """
    if channel not in PUSCH_CHANNELS:
        raise ValueError(
            f"unsupported PUSCH channel {channel!r}; choose from {list(PUSCH_CHANNELS)}"
        )
    _seed(seed)

    cfg = PUSCHConfig()
    cfg.tb.mcs_index = int(mcs_index)
    tx = PUSCHTransmitter(cfg)
    rx = PUSCHReceiver(tx)

    if channel == "awgn":
        ch_layer = AWGN()
        channel_returns_h = False
    else:
        cdl_model = "A" if channel == "cdl-a" else "C"
        ch_layer = OFDMChannel(_make_cdl(cdl_model), tx.resource_grid, return_channel=True)
        channel_returns_h = True

    x, b = tx(batch_size)
    num_bits_per_symbol = int(cfg.tb.num_bits_per_symbol)
    coderate = float(cfg.tb.target_coderate)
    no = ebnodb2no(
        torch.tensor(float(ebno_db)),
        num_bits_per_symbol,
        coderate,
        tx.resource_grid,
    )

    if channel_returns_h:
        y, h_freq = ch_layer(x, no)
    else:
        y = ch_layer(x, no)
        h_freq = None

    b_hat = rx(y, no)
    ber = float(compute_ber(b, b_hat))

    # --- viz: pilot mask, rx grid magnitude, channel freq response ---
    pilot_mask_t = tx.resource_grid.pilot_pattern.mask  # (..., num_ofdm_sym, fft_size)
    pilot_mask = pilot_mask_t.detach().cpu().numpy().reshape(
        pilot_mask_t.shape[-2], pilot_mask_t.shape[-1]
    ).astype(bool)

    # y is shape (batch, num_rx, num_rx_ant, num_ofdm_sym, fft_size)
    rx_abs = torch.abs(y).mean(dim=tuple(range(y.dim() - 2))).detach().cpu().numpy()

    if h_freq is not None:
        # h_freq shape (batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_ofdm_sym, fft_size)
        # reduce non-(time, freq) dims by averaging |H|
        h_abs = torch.abs(h_freq).mean(
            dim=tuple(range(h_freq.dim() - 2))
        ).detach().cpu().numpy()
    else:
        h_abs = None

    return PuschResult(
        channel=channel,
        ebno_db=float(ebno_db),
        mcs_index=int(mcs_index),
        num_bits_per_symbol=num_bits_per_symbol,
        coderate=coderate,
        num_info_bits=int(b.numel()),
        ber=ber,
        pilot_mask=pilot_mask,
        rx_grid_abs=rx_abs,
        channel_freq_abs=h_abs,
    )


def pusch_ber_sweep(
    channel: str,
    mcs_index: int,
    ebno_db_min: float,
    ebno_db_max: float,
    num_points: int,
    *,
    batch_size: int = 4,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sweep ``ebno_db`` for one (channel, MCS) combo and return (xs, BER)."""
    xs = np.linspace(ebno_db_min, ebno_db_max, num_points)
    bers = np.empty_like(xs)
    for i, x in enumerate(xs):
        res = simulate_pusch(
            float(x), channel=channel, mcs_index=mcs_index,
            batch_size=batch_size, seed=seed,
        )
        bers[i] = res.ber
    return xs, bers
