from __future__ import annotations
from pathlib import Path


def load_squad_values(cache_dir: str = "data/raw") -> dict[str, float]:
    """Load squad market values (€ million) keyed by team name.

    This is a best-effort stub that returns an empty dict.  When real
    Transfermarkt data is available, populate cache_dir/squad_values.json
    and this function will load it automatically.
    """
    path = Path(cache_dir) / "squad_values.json"
    if path.exists():
        import json
        try:
            return {k: float(v) for k, v in json.loads(path.read_text()).items()}
        except Exception:
            return {}
    return {}
