"""Download open-source SIL OFL UI fonts (Inter & JetBrains Mono) into assets/fonts/.

Licenses:
  - Inter: SIL Open Font License 1.1 (https://github.com/rsms/inter)
  - JetBrains Mono: SIL Open Font License 1.1 (https://github.com/JetBrains/JetBrainsMono)
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

FONTS_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
TIMEOUT_S = 25.0

FONT_URLS: dict[str, str] = {
    "Inter-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",
    "JetBrainsMono-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf",
}


def download_fonts(dest_dir: Path = FONTS_DIR, force: bool = False) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    for filename, url in FONT_URLS.items():
        target = dest_dir / filename
        if target.exists() and not force and target.stat().st_size > 20_000:
            print(f"Font already exists: {target.name} ({target.stat().st_size:,} bytes)")
            ok_count += 1
            continue
        tmp = target.with_suffix(".ttf.part")
        req = urllib.request.Request(url, headers={"User-Agent": "AETHER-FontDownloader/1.0"})
        try:
            print(f"Downloading {filename}...")
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp, tmp.open("wb") as out:
                out.write(resp.read())
            if tmp.stat().st_size < 20_000:
                raise RuntimeError(f"Downloaded font too small ({tmp.stat().st_size} bytes)")
            tmp.replace(target)
            print(f"  Saved {target} ({target.stat().st_size:,} bytes)")
            ok_count += 1
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            print(f"WARNING: Could not download {filename}: {exc}", file=sys.stderr)
    return ok_count


def main() -> int:
    count = download_fonts()
    if count == 0:
        print("No fonts downloaded; AETHER will fall back to system fonts.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
