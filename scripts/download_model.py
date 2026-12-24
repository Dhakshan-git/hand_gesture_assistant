"""Download the official MediaPipe Hand Landmarker task model.

Model source: Google MediaPipe Models
URL: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_DEST = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
MIN_VALID_SIZE_BYTES = 1_000_000  # ~7.5 MB expected for float16 model


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_model(dest: Path = DEFAULT_DEST, url: str = MODEL_URL, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size >= MIN_VALID_SIZE_BYTES:
        print(f"Model already exists: {dest} ({dest.stat().st_size:,} bytes)")
        print(f"SHA-256: {sha256_file(dest)}")
        return dest

    print(f"Downloading MediaPipe Hand Landmarker model from:\n  {url}")
    print(f"Destination:\n  {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")

    def _report(blocks: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            done = min(blocks * block_size, total_size)
            pct = 100.0 * done / total_size
            print(f"\r  Progress: {pct:5.1f}% ({done:,} / {total_size:,} bytes)", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, reporthook=_report)
    print()

    size = tmp.stat().st_size
    if size < MIN_VALID_SIZE_BYTES:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file too small ({size} bytes); expected >= {MIN_VALID_SIZE_BYTES}.")

    tmp.replace(dest)
    print(f"Download complete: {dest} ({size:,} bytes)")
    print(f"SHA-256: {sha256_file(dest)}")
    print("License: Apache License 2.0 (Google MediaPipe Hand Landmarker float16)")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official MediaPipe hand_landmarker.task model.")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination file path.")
    parser.add_argument("--url", type=str, default=MODEL_URL, help="Model download URL.")
    parser.add_argument("--force", action="store_true", help="Re-download even if model exists.")
    args = parser.parse_args()
    try:
        download_model(args.dest, args.url, args.force)
        return 0
    except Exception as exc:
        print(f"ERROR: Failed to download model: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
