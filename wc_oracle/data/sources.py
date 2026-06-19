from __future__ import annotations
from pathlib import Path
from typing import Callable

RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"

def _requests_downloader(url: str) -> bytes:
    import requests
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    return resp.content

def fetch_international_results(cache_dir, *, force: bool = False,
                               downloader: Callable[[str], bytes] | None = None) -> Path:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "results.csv"
    if dest.exists() and not force:
        return dest
    dl = downloader or _requests_downloader
    dest.write_bytes(dl(RESULTS_URL))
    return dest
