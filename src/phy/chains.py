"""Link-level simulation building blocks (Sionna 2.x, PyTorch backend).

Designed for the Day-1 lecture demo: a single, easy-to-read end-to-end function
that takes ``modulation`` and ``ebno_db``, runs ``Mapper -> channel -> Demapper``
(optionally with a 5G LDPC encoder/decoder around it), and returns the BER
together with a sample of received symbols suitable for plotting a
constellation diagram.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from sionna.phy import config as sionna_config
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import BinarySource, Demapper, Mapper
from sionna.phy.utils import compute_ber, ebnodb2no, hard_decisions

from src.phy.channels import AVAILABLE_CHANNELS, apply_channel

SUPPORTED_MODULATIONS: dict[str, int] = {
    "QPSK": 2,
    "16QAM": 4,
    "64QAM": 6,
    "256QAM": 8,
}

AVAILABLE_CODING: tuple[str, ...] = ("none", "ldpc")


@dataclass(frozen=True)
class LinkResult:
    """Outcome of a single link-level run at a fixed ``Eb/N0``."""

    modulation: str
    ebno_db: float
    channel: str
    coding: str
    coderate: float
    num_bits: int  # info bits (post-decoder, the thing BER is computed on)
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
    coding: str = "none",
    info_bits_per_codeword: int = 1024,
    coderate: float = 0.5,
    ldpc_iterations: int = 20,
    seed: Optional[int] = 0,
    sample_count: int = 2000,
) -> LinkResult:
    """Run Mapper → ``channel`` → (equalize) → Demapper, optionally with LDPC.

    Args:
        modulation: one of :data:`SUPPORTED_MODULATIONS`.
        ebno_db: Eb/N0 in dB. Eb is the *information* bit energy, so the same
            slider value can be compared across coded/uncoded runs.
        num_bits: target info-bit count (rounded up to a whole number of
            codewords when ``coding == 'ldpc'``).
        channel: one of :data:`~src.phy.channels.AVAILABLE_CHANNELS`. AWGN
            is the textbook baseline; ``rayleigh-flat`` adds SISO flat
            block fading + ZF equalization.
        coding: ``"none"`` for uncoded, ``"ldpc"`` for 5G NR LDPC at
            ``coderate = info_bits_per_codeword / n``.
        info_bits_per_codeword: ``k`` for the LDPC encoder.
        coderate: ``R = k/n``. Defaults to ``1/2`` (n=2k). Ignored when
            ``coding == 'none'``.
        ldpc_iterations: belief-propagation iterations for the decoder.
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
    if coding not in AVAILABLE_CODING:
        raise ValueError(
            f"unsupported coding {coding!r}; choose from {list(AVAILABLE_CODING)}"
        )

    _seed(seed)

    num_bits_per_symbol = SUPPORTED_MODULATIONS[modulation]
    source = BinarySource()
    mapper = Mapper("qam", num_bits_per_symbol)
    demapper = Demapper("app", "qam", num_bits_per_symbol)

    if coding == "none":
        return _run_uncoded(
            modulation, ebno_db, num_bits, channel,
            num_bits_per_symbol, source, mapper, demapper, sample_count,
        )

    return _run_ldpc(
        modulation, ebno_db, num_bits, channel,
        num_bits_per_symbol, source, mapper, demapper,
        k=info_bits_per_codeword, coderate=coderate,
        num_iter=ldpc_iterations, sample_count=sample_count,
    )


def _run_uncoded(
    modulation, ebno_db, num_bits, channel,
    num_bits_per_symbol, source, mapper, demapper, sample_count,
) -> LinkResult:
    num_symbols = max(1, num_bits // num_bits_per_symbol)
    bits_total = num_symbols * num_bits_per_symbol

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
        coding="none",
        coderate=1.0,
        num_bits=bits_total,
        ber=ber,
        rx_symbols=rx,
        tx_symbols=tx,
    )


def _run_ldpc(
    modulation, ebno_db, num_bits, channel,
    num_bits_per_symbol, source, mapper, demapper,
    *, k, coderate, num_iter, sample_count,
) -> LinkResult:
    # n must produce an integer ≥ k, and large enough that the chain has
    # something meaningful to transmit. We let 5G LDPC handle the lifting
    # internally as long as k/n falls in its supported range.
    n = int(round(k / coderate))
    if n <= k:
        raise ValueError(f"coderate {coderate} too high — need n > k (got n={n}, k={k})")

    encoder = LDPC5GEncoder(k=k, n=n)
    decoder = LDPC5GDecoder(encoder, num_iter=num_iter, return_infobits=True)

    num_codewords = max(1, num_bits // k)
    info_bits_total = num_codewords * k

    # info bits + encode
    u = source([num_codewords, k])
    c = encoder(u)  # (num_codewords, n)

    # mapper wants (batch, m * num_symbols), so flatten and pad to a multiple of m
    c_flat = c.reshape(1, -1)
    total = c_flat.shape[-1]
    pad = (-total) % num_bits_per_symbol
    if pad:
        c_flat = torch.cat(
            [c_flat, torch.zeros(1, pad, dtype=c_flat.dtype, device=c_flat.device)],
            dim=-1,
        )
    x = mapper(c_flat)

    no = ebnodb2no(torch.tensor(float(ebno_db)), num_bits_per_symbol, coderate=coderate)
    y_plot, y_demap, no_demap = apply_channel(channel, x, no)

    llr = demapper(y_demap, no_demap)
    # strip pad LLRs, then reshape back to (num_codewords, n) for the decoder
    llr = llr[..., :total].reshape(num_codewords, n)
    u_hat = decoder(llr)
    ber = float(compute_ber(u, u_hat))

    num_symbols = x.shape[-1]
    keep = min(int(sample_count), num_symbols)
    rx = y_plot.detach().cpu().numpy().reshape(-1)[:keep]
    tx = x.detach().cpu().numpy().reshape(-1)[:keep]

    return LinkResult(
        modulation=modulation,
        ebno_db=float(ebno_db),
        channel=channel,
        coding="ldpc",
        coderate=float(coderate),
        num_bits=info_bits_total,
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
        modulation,
        ebno_db,
        num_bits,
        channel="awgn",
        seed=seed,
        sample_count=sample_count,
    )
