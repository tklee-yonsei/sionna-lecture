"""RadioMapSeer dataset loader.

RadioMapSeer (Levie et al. 2020, CC BY 4.0) — 700 dense urban maps from
OpenStreetMap × ~80 transmitter positions = ~56,000 input/output pairs.

Expected layout under ``ASSETS_DIR / 'radiomapseer'``::

    radiomapseer/
        png/
            buildings_complete/       0.png, 1.png, ..., 699.png  (256×256)
            antennas/                 0.csv, 1.csv, ...             # Tx pixel positions
        gain/
            DPM/                      0_0.png, 0_1.png, ...        # coverage maps
            (or IRT2/ / carsDPM/ ...)
        runs.csv                       (or similar split file)

We treat (building_map, Tx-as-one-hot, coverage_map) as a 3-tensor sample.
The exact subdirectory names vary across RadioMapSeer releases — the
loader probes a few standard locations and surfaces a clear error if
nothing matches.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


ASSETS_DIR = Path(__file__).resolve().parent.parent.parent / "assets"
DATASET_ROOT = ASSETS_DIR / "radiomapseer"

# Probe order for building maps and coverage maps.
_BUILDINGS_CANDIDATES = [
    "png/buildings_complete",
    "png/buildings_missing4",
    "png/buildings_missing2",
]
_GAIN_CANDIDATES = [
    "gain/DPM",
    "gain/IRT2",
    "gain/carsDPM",
    "gain/IRT4",
]
_ANTENNA_CANDIDATES = [
    "antenna",
    "png/antennas",
]


# ---------- file-system probing --------------------------------------------

@dataclass(frozen=True)
class DatasetPaths:
    root: Path
    buildings_dir: Path
    gain_dir: Path
    antenna_dir: Path


def find_dataset(root: Optional[Path] = None) -> DatasetPaths:
    """Locate the RadioMapSeer files under ``root``.

    Raises a ``FileNotFoundError`` with actionable instructions if the
    dataset hasn't been downloaded yet.
    """
    root = Path(root) if root is not None else DATASET_ROOT
    if not root.exists():
        raise FileNotFoundError(
            f"RadioMapSeer not found at {root}. "
            f"Run: python scripts/download_radiomapseer.py"
        )

    def _first_existing(candidates: Sequence[str], label: str) -> Path:
        for rel in candidates:
            p = root / rel
            if p.exists() and any(p.iterdir()):
                return p
        raise FileNotFoundError(
            f"Could not find {label} directory under {root}. "
            f"Tried: {candidates}. The dataset layout may differ from what "
            f"this loader expects — please check the README in {root}."
        )

    return DatasetPaths(
        root=root,
        buildings_dir=_first_existing(_BUILDINGS_CANDIDATES, "buildings"),
        gain_dir=_first_existing(_GAIN_CANDIDATES, "gain"),
        antenna_dir=_first_existing(_ANTENNA_CANDIDATES, "antenna"),
    )


# ---------- sample enumeration ---------------------------------------------

_SAMPLE_NAME_RE = re.compile(r"(?P<map>\d+)_(?P<tx>\d+)\.png$")


@dataclass(frozen=True)
class SampleId:
    map_id: int
    tx_id: int

    @property
    def gain_filename(self) -> str:
        return f"{self.map_id}_{self.tx_id}.png"

    @property
    def building_filename(self) -> str:
        return f"{self.map_id}.png"

    @property
    def antenna_filename(self) -> str:
        return f"{self.map_id}.json"


def enumerate_samples(paths: DatasetPaths) -> list[SampleId]:
    """All (map_id, tx_id) sample identifiers present in the gain directory."""
    samples: list[SampleId] = []
    for p in sorted(paths.gain_dir.iterdir()):
        m = _SAMPLE_NAME_RE.search(p.name)
        if not m:
            continue
        samples.append(SampleId(map_id=int(m["map"]), tx_id=int(m["tx"])))
    return samples


# ---------- per-sample loading ---------------------------------------------

def load_building_map(paths: DatasetPaths, map_id: int) -> np.ndarray:
    """Return a (256, 256) float32 building map, normalised to [0, 1]."""
    p = paths.buildings_dir / f"{map_id}.png"
    with Image.open(p) as img:
        arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    return arr


def load_coverage_map(paths: DatasetPaths, sample: SampleId) -> np.ndarray:
    """Return a (256, 256) float32 coverage map normalised to [0, 1]."""
    p = paths.gain_dir / sample.gain_filename
    with Image.open(p) as img:
        arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    return arr


def load_antenna_position(paths: DatasetPaths, sample: SampleId) -> tuple[int, int]:
    """Return the (y, x) pixel position of the Tx for this sample.

    RadioMapSeer's ``antenna/<map_id>.json`` is a list of 80 ``[x, y]`` pairs,
    one per Tx index on that map.
    """
    p = paths.antenna_dir / sample.antenna_filename
    with open(p) as f:
        positions = json.load(f)
    x, y = positions[sample.tx_id]
    return int(round(y)), int(round(x))


def tx_to_onehot(yx: tuple[int, int], size: int = 256) -> np.ndarray:
    """Return a (size, size) float32 image with 1.0 at the Tx pixel."""
    arr = np.zeros((size, size), dtype=np.float32)
    y, x = yx
    if 0 <= y < size and 0 <= x < size:
        arr[y, x] = 1.0
    return arr


# ---------- PyTorch Dataset -------------------------------------------------

class RadioMapSeerDataset(Dataset):
    """One sample = (input_2ch [building + Tx], coverage_1ch).

    Args:
        samples: subset of :class:`SampleId` to expose.
        paths: probed file-system paths.
        tx_blur_sigma: optional Gaussian smoothing of the Tx one-hot
            (paper uses 4-pixel radius). 0 disables.
    """

    def __init__(
        self,
        samples: Sequence[SampleId],
        paths: DatasetPaths,
        *,
        image_size: int = 256,
        tx_blur_sigma: float = 0.0,
    ):
        self.samples = list(samples)
        self.paths = paths
        self.image_size = image_size
        self.tx_blur_sigma = tx_blur_sigma

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.samples[idx]
        b = load_building_map(self.paths, s.map_id)
        yx = load_antenna_position(self.paths, s)
        tx = tx_to_onehot(yx, size=self.image_size)
        if self.tx_blur_sigma > 0:
            from scipy.ndimage import gaussian_filter
            tx = gaussian_filter(tx, sigma=self.tx_blur_sigma)
            tx /= max(tx.max(), 1e-8)
        cov = load_coverage_map(self.paths, s)

        x = np.stack([b, tx], axis=0).astype(np.float32)  # (2, H, W)
        y = cov[None].astype(np.float32)                  # (1, H, W)
        return torch.from_numpy(x), torch.from_numpy(y)


def train_val_split(
    samples: Sequence[SampleId],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[SampleId], list[SampleId]]:
    """Deterministic shuffle + split. Identical across runs of the same seed."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(samples))
    n_val = max(1, int(len(samples) * val_ratio))
    val_idx = set(perm[:n_val].tolist())
    train = [s for i, s in enumerate(samples) if i not in val_idx]
    val = [samples[i] for i in sorted(val_idx)]
    return train, val


def iter_unique_maps(samples: Sequence[SampleId]) -> Iterator[int]:
    """Map IDs that appear in ``samples``, in first-occurrence order."""
    seen: set[int] = set()
    for s in samples:
        if s.map_id not in seen:
            seen.add(s.map_id)
            yield s.map_id
