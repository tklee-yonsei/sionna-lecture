"""Download the RadioMapSeer dataset (Levie et al. 2020, CC BY 4.0).

Usage:
    python scripts/download_radiomapseer.py
    python scripts/download_radiomapseer.py --target assets/radiomapseer

The dataset is a ~3 GB Google Drive archive. We use ``gdown`` to bypass
Drive's manual confirmation step for large files. If ``gdown`` is missing,
the script tells you how to install and provides the manual URL.

After download, the script extracts the archive into ``target/`` and
verifies the expected sub-directories are present.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path


GDRIVE_FILE_ID = "1PTaPpLOKraVCRZU_Tzev4D5ZO32tpqMO"
GDRIVE_URL = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"

DEFAULT_TARGET = Path(__file__).resolve().parent.parent / "assets" / "radiomapseer"


def _have_gdown() -> bool:
    try:
        import gdown  # noqa: F401
        return True
    except ImportError:
        return False


def _try_install_gdown() -> bool:
    print("⏳ Installing gdown into the current environment ...")
    cp = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "--upgrade",
         "gdown>=5.2"],
        check=False,
    )
    return cp.returncode == 0 and _have_gdown()


def download(target: Path) -> Path:
    """Download the archive to ``target / 'radiomapseer.zip'`` and return its path."""
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "radiomapseer.zip"
    if archive.exists():
        print(f"✓ Archive already present at {archive} — skipping download.")
        return archive

    if not _have_gdown() and not _try_install_gdown():
        print(
            "✗ Could not install gdown automatically. Either:\n"
            f"  1. Install it: pip install gdown>=5.0\n"
            f"  2. Or download the file manually from:\n"
            f"     {GDRIVE_URL}\n"
            f"     and place it as {archive}",
            file=sys.stderr,
        )
        sys.exit(1)

    import gdown
    print(f"⏬ Downloading RadioMapSeer (~3 GB) to {archive} ...")
    # gdown ≥ 4.4 accepts `fuzzy=`, older versions don't. The URL already
    # carries the file ID, so we pass it positionally and rely on the
    # `id=` keyword if the positional call fails.
    try:
        gdown.download(GDRIVE_URL, str(archive), quiet=False)
    except TypeError:
        gdown.download(id=GDRIVE_FILE_ID, output=str(archive), quiet=False)
    if not archive.exists():
        print("✗ Download failed — gdown produced no output file.", file=sys.stderr)
        sys.exit(1)
    return archive


def _detect_archive_format(archive: Path) -> str:
    """Sniff first bytes to identify the archive format.

    Returns one of: 'zip', 'tar', 'gz', 'bz2', 'xz', '7z', 'rar', 'unknown'.
    """
    with open(archive, "rb") as f:
        head = f.read(264)
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
        return "zip"
    if head[:2] == b"\x1f\x8b":
        return "gz"
    if head[:3] == b"BZh":
        return "bz2"
    if head[:6] == b"\xfd7zXZ\x00":
        return "xz"
    if head[:6] == b"7z\xbc\xaf\x27\x1c":
        return "7z"
    if head[:7] in (b"Rar!\x1a\x07\x00", b"Rar!\x1a\x07\x01"):
        return "rar"
    # plain tar — magic lives at offset 257
    if len(head) >= 264 and head[257:262] in (b"ustar", b"ustar"):
        return "tar"
    return "unknown"


def _extract_rar(archive: Path, target: Path) -> None:
    """Extract a RAR archive using whatever tool is available.

    Preference order:
        1. `unrar` binary (most common, fastest)
        2. `bsdtar` (libarchive — handles RAR4, partial RAR5)
        3. Install `unrar` via apt and retry
    """
    # Try `unrar` first
    for tool in ("unrar", "bsdtar"):
        path = shutil.which(tool)
        if path:
            print(f"   using {tool} at {path}")
            if tool == "unrar":
                cmd = [path, "x", "-o+", str(archive), str(target) + "/"]
            else:  # bsdtar
                cmd = [path, "-xf", str(archive), "-C", str(target)]
            cp = subprocess.run(cmd, check=False)
            if cp.returncode == 0:
                return
            print(f"   ⚠ {tool} exited with code {cp.returncode}, trying next ...")

    # Last resort — try to install unrar via apt
    if os.geteuid() == 0:
        print("   ⏳ Installing unrar via apt-get ...")
        subprocess.run(["apt-get", "update", "-qq"], check=False)
        # Both 'unrar' and 'unrar-free' work; the latter is in Debian's universe.
        ok = subprocess.run(
            ["apt-get", "install", "-y", "-qq", "unrar"], check=False,
        ).returncode == 0
        if not ok:
            subprocess.run(
                ["apt-get", "install", "-y", "-qq", "unrar-free"], check=False,
            )
        if shutil.which("unrar"):
            subprocess.run(
                ["unrar", "x", "-o+", str(archive), str(target) + "/"],
                check=True,
            )
            return

    raise RuntimeError(
        "Could not find or install a RAR extractor. Inside the container, run:\n"
        "    apt-get update && apt-get install -y unrar\n"
        "and then re-run this script."
    )


def extract(archive: Path, target: Path) -> None:
    """Extract the archive in-place, auto-detecting the format."""
    fmt = _detect_archive_format(archive)
    print(f"📦 Detected format: {fmt!r} — extracting {archive.name} → {target} ...")

    if fmt == "zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
    elif fmt in ("tar", "gz", "bz2", "xz"):
        # tarfile's auto-mode handles plain tar + the three common compressions
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(target)
    elif fmt == "7z":
        try:
            import py7zr  # type: ignore
        except ImportError:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--quiet", "py7zr"],
                check=True,
            )
            import py7zr  # type: ignore
        with py7zr.SevenZipFile(archive, mode="r") as z:
            z.extractall(target)
    elif fmt == "rar":
        _extract_rar(archive, target)
    else:
        head_hex = archive.open("rb").read(16).hex()
        raise RuntimeError(
            f"Could not identify archive format of {archive} (first 16 bytes: {head_hex}). "
            f"Try: `file {archive}` to identify it manually, then extend "
            f"`_detect_archive_format()` in this script."
        )

    # If everything ended up under a single subdirectory (typical), flatten so
    # target/png/, target/gain/, ... exist directly.
    children = [p for p in target.iterdir() if p.name != archive.name]
    if len(children) == 1 and children[0].is_dir():
        inner = children[0]
        for item in inner.iterdir():
            shutil.move(str(item), str(target / item.name))
        inner.rmdir()


def verify(target: Path) -> None:
    """Sanity-check that the expected sub-directories are present."""
    expected = ["png", "gain"]
    missing = [d for d in expected if not (target / d).exists()]
    if missing:
        print(
            f"⚠ Extraction succeeded but expected directories are missing: {missing}. "
            f"Contents at {target}: {[p.name for p in target.iterdir()]}",
            file=sys.stderr,
        )
        sys.exit(2)

    # Print a quick summary
    sizes_mb = {}
    for sub in target.iterdir():
        if sub.is_dir():
            total = sum(p.stat().st_size for p in sub.rglob("*") if p.is_file())
            sizes_mb[sub.name] = total / (1024 ** 2)
    print("\n✓ Dataset ready at", target)
    for name, mb in sorted(sizes_mb.items()):
        print(f"  {name:<25}  {mb:8.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the RadioMapSeer dataset (3 GB) into assets/."
    )
    parser.add_argument(
        "--target", type=Path, default=DEFAULT_TARGET,
        help=f"Where to put the extracted dataset (default: {DEFAULT_TARGET})",
    )
    parser.add_argument(
        "--keep-archive", action="store_true",
        help="Don't delete radiomapseer.zip after extraction.",
    )
    args = parser.parse_args()

    target: Path = args.target
    archive = download(target)
    extract(archive, target)
    if not args.keep_archive:
        try:
            archive.unlink()
        except OSError:
            pass
    verify(target)


if __name__ == "__main__":
    main()
