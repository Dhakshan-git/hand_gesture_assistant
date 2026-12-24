"""Download the official MediaPipe Hand Landmarker task model.

Model source: Google MediaPipe Models
URL: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.parse
import urllib.request
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
DEFAULT_DEST = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"
MIN_VALID_SIZE_BYTES = 1_000_000  # ~7.5 MB expected for float16 model
DOWNLOAD_TIMEOUT_S = 30.0
CHUNK_SIZE = 65_536


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"Only HTTPS download URLs are permitted (got: {url!r}).")


def download_model(
    dest: Path = DEFAULT_DEST,
    url: str = MODEL_URL,
    force: bool = False,
    expected_sha256: str | None = None,
    timeout_s: float = DOWNLOAD_TIMEOUT_S,
) -> Path:
    _validate_url(url)
    expected = expected_sha256.strip().lower() if expected_sha256 else None

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size >= MIN_VALID_SIZE_BYTES:
        digest = sha256_file(dest)
        if expected and digest != expected:
            raise RuntimeError(f"Existing model SHA-256 mismatch: expected {expected}, got {digest}.")
        print(f"Model already exists: {dest} ({dest.stat().st_size:,} bytes)")
        print(f"SHA-256: {digest}")
        return dest

    print(f"Downloading MediaPipe Hand Landmarker model from:\n  {url}")
    print(f"Destination:\n  {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")

    req = urllib.request.Request(url, headers={"User-Agent": "AETHER-ModelDownloader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total > 0:
                    pct = min(100.0, 100.0 * done / total)
                    print(f"\r  Progress: {pct:5.1f}% ({done:,} / {total:,} bytes)", end="", flush=True)
        print()

        size = tmp.stat().st_size
        if size < MIN_VALID_SIZE_BYTES:
            raise RuntimeError(
                f"Downloaded file too small ({size} bytes); expected >= {MIN_VALID_SIZE_BYTES}."
            )

        digest = sha256_file(tmp)
        if expected and digest != expected:
            raise RuntimeError(f"SHA-256 mismatch: expected {expected}, got {digest}.")

        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    print(f"Download complete: {dest} ({size:,} bytes)")
    print(f"SHA-256: {digest}")
    if not expected:
        print("Tip: pass --sha256 <digest> to enforce strict integrity verification.")
    print("License: Apache License 2.0 (Google MediaPipe Hand Landmarker float16)")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official MediaPipe hand_landmarker.task model.")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination file path.")
    parser.add_argument("--url", type=str, default=MODEL_URL, help="HTTPS model download URL.")
    parser.add_argument("--force", action="store_true", help="Re-download even if model exists.")
    parser.add_argument("--sha256", type=str, default=None, help="Optional expected SHA-256 hex digest.")
    parser.add_argument("--timeout", type=float, default=DOWNLOAD_TIMEOUT_S, help="Network timeout in seconds.")
    args = parser.parse_args()
    try:
        download_model(args.dest, args.url, args.force, args.sha256, args.timeout)
        return 0
    except Exception as exc:
        print(f"ERROR: Failed to download model: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
