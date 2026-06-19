# World Cup Oracle — Core Engine Implementation Plan (Phases 0–1)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a runnable Python prediction engine that ingests free historical + WC2026 international match data, computes World Football Elo ratings and a time-weighted Dixon-Coles goals model, produces calibrated Win/Draw/Loss probabilities for any fixture, and backtests itself on the already-played WC2026 matches reporting RPS/Brier/accuracy vs. baselines.

**Architecture:** A small Python package `wc_oracle` with focused modules: data loading (free CC0 sources), an Elo rating engine, a Dixon-Coles wrapper over `penaltyblog`, a blender that fuses them into W/D/L probabilities, scoring metrics (RPS/Brier/log-loss), and a walk-forward backtest harness. A thin CLI ties it together and prints a prediction + backtest report. No cloud, no keys, no network at predict time (data cached to disk).

**Tech Stack:** Python 3.12, `pandas`, `penaltyblog`, `scikit-learn`, `numpy`, `requests`, `pytest`. (XGBoost / player-coordination features / Supabase / dashboard / LLM / betting are LATER plans.)

## Global Constraints

- Python **3.12**; manage deps via `requirements.txt` (pinned majors).
- **No data leakage, ever:** every prediction for a match uses only data with `date < match.date`. Backtests are strictly walk-forward (chronological); never shuffle.
- **Headline metric = RPS** (Ranked Probability Score) for ordered W/D/L; also report Brier, log-loss, accuracy.
- Probabilities for a match always sum to 1.0 (assert within 1e-6).
- Outcome encoding is the string `"H"` (home win), `"D"` (draw), `"A"` (away win) everywhere.
- Published/committed training data restricted to **CC0** sources (martj42 `results.csv`, openfootball). Raw downloads live under `data/raw/` (git-ignored); never commit large data.
- TDD: write the failing test first, watch it fail, implement minimally, watch it pass, commit. Run `pytest -q` green before each commit.
- All match dates handled as timezone-naive `datetime.date` — the martj42 dataset is date-only.

---

## File Structure

```
wc_oracle/
  __init__.py
  types.py            # Outcome literal + Prediction dataclass
  data/
    __init__.py
    sources.py        # download + cache raw CSV from CC0 sources
    loader.py         # parse into a clean pandas DataFrame of historical matches
    worldcup.py       # identify WC2026 matches + host-advantage flag
  ratings/
    __init__.py
    elo.py            # World Football Elo engine (chronological)
  models/
    __init__.py
    dixon_coles.py    # penaltyblog Dixon-Coles wrapper (time-weighted)
    blend.py          # fuse Elo prior + Dixon-Coles into final W/D/L probs
  eval/
    __init__.py
    metrics.py        # rps, brier, log_loss_outcome, accuracy, summarize
    backtest.py       # walk-forward backtest harness
  cli.py              # `python -m wc_oracle.cli ...` entrypoints
tests/
  conftest.py         # shared fixture (tiny synthetic match history)
  test_smoke.py  test_types.py  test_sources.py  test_loader.py
  test_worldcup.py  test_elo.py  test_dixon_coles.py  test_blend.py
  test_metrics.py  test_backtest.py  test_cli.py
requirements.txt  pyproject.toml  README.md  data/.gitkeep
```

---

### Task 1: Project scaffold + dependencies

**Files:**
- Create: `requirements.txt`, `pyproject.toml`, `wc_oracle/__init__.py`, `tests/conftest.py`, `data/.gitkeep`
- Test: `tests/test_smoke.py`

**Interfaces:**
- Consumes: nothing.
- Produces: importable package `wc_oracle` (exposes `__version__`); pytest runnable; shared fixture `synth_history` (a `pandas.DataFrame` with columns `date, home_team, away_team, home_score, away_score, tournament, neutral`).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_smoke.py
import wc_oracle

def test_package_imports_and_has_version():
    assert isinstance(wc_oracle.__version__, str)
    assert wc_oracle.__version__
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_smoke.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'wc_oracle'`.

- [ ] **Step 3: Create the package + config**

`requirements.txt`:
```
pandas>=2.2
numpy>=1.26
penaltyblog>=1.4
scikit-learn>=1.4
requests>=2.31
pytest>=8.0
```

`pyproject.toml`:
```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "wc_oracle"
version = "0.1.0"
requires-python = ">=3.12"

[tool.setuptools.packages.find]
include = ["wc_oracle*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
```

`wc_oracle/__init__.py`:
```python
__version__ = "0.1.0"
```

`tests/conftest.py`:
```python
import pandas as pd
import pytest

@pytest.fixture
def synth_history() -> pd.DataFrame:
    """Tiny deterministic match history for unit tests (dates ascending)."""
    rows = [
        ("2025-01-01", "A", "B", 2, 0, "Friendly", False),
        ("2025-01-08", "B", "C", 1, 1, "Friendly", False),
        ("2025-01-15", "C", "A", 0, 3, "Friendly", False),
        ("2025-02-01", "A", "C", 1, 0, "FIFA World Cup qualification", False),
        ("2025-02-08", "B", "A", 0, 2, "FIFA World Cup qualification", False),
        ("2025-02-15", "C", "B", 2, 2, "FIFA World Cup qualification", False),
    ]
    df = pd.DataFrame(rows, columns=[
        "date", "home_team", "away_team", "home_score", "away_score",
        "tournament", "neutral",
    ])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df
```

Create empty `data/.gitkeep`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pip install -r requirements.txt && python -m pytest tests/test_smoke.py -q`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
git add requirements.txt pyproject.toml wc_oracle/__init__.py tests/conftest.py tests/test_smoke.py data/.gitkeep
git commit -m "feat: scaffold wc_oracle package + test harness"
```

---

### Task 2: Core types

**Files:**
- Create: `wc_oracle/types.py`
- Test: `tests/test_types.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `Outcome = Literal["H", "D", "A"]`
  - `def outcome_from_goals(home_goals: int, away_goals: int) -> Outcome`
  - `@dataclass(frozen=True) class Prediction` with fields `p_home, p_draw, p_away: float`, methods `.as_tuple() -> tuple[float,float,float]`, `.argmax() -> Outcome`, and `__post_init__` asserting the three sum to ~1.0 (else `ValueError`).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_types.py
import pytest
from wc_oracle.types import outcome_from_goals, Prediction

def test_outcome_from_goals():
    assert outcome_from_goals(2, 0) == "H"
    assert outcome_from_goals(1, 1) == "D"
    assert outcome_from_goals(0, 3) == "A"

def test_prediction_argmax_and_sum_validation():
    p = Prediction(0.5, 0.3, 0.2)
    assert p.argmax() == "H"
    assert p.as_tuple() == (0.5, 0.3, 0.2)

def test_prediction_rejects_non_normalized():
    with pytest.raises(ValueError):
        Prediction(0.5, 0.5, 0.5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_types.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'wc_oracle.types'`.

- [ ] **Step 3: Implement**

```python
# wc_oracle/types.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal

Outcome = Literal["H", "D", "A"]

def outcome_from_goals(home_goals: int, away_goals: int) -> Outcome:
    if home_goals > away_goals:
        return "H"
    if home_goals < away_goals:
        return "A"
    return "D"

@dataclass(frozen=True)
class Prediction:
    p_home: float
    p_draw: float
    p_away: float

    def __post_init__(self) -> None:
        total = self.p_home + self.p_draw + self.p_away
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"probabilities must sum to 1.0, got {total}")

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.p_home, self.p_draw, self.p_away)

    def argmax(self) -> Outcome:
        order: tuple[Outcome, ...] = ("H", "D", "A")
        t = self.as_tuple()
        return order[max(range(3), key=lambda i: t[i])]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_types.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add wc_oracle/types.py tests/test_types.py
git commit -m "feat: core Outcome/Prediction types"
```

---

### Task 3: Data sources (download + cache)

**Files:**
- Create: `wc_oracle/data/__init__.py`, `wc_oracle/data/sources.py`
- Test: `tests/test_sources.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `def fetch_international_results(cache_dir, *, force=False, downloader=None) -> Path` — downloads martj42 `results.csv` (CC0) from `https://raw.githubusercontent.com/martj42/international_results/master/results.csv` to `cache_dir/results.csv`; if cached and not `force`, skips; `downloader: Callable[[str], bytes]` injectable for tests.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_sources.py
from wc_oracle.data.sources import fetch_international_results

def test_uses_cache_and_injected_downloader(tmp_path):
    calls = []
    def fake_dl(url: str) -> bytes:
        calls.append(url)
        return b"date,home_team,away_team,home_score,away_score,tournament,neutral\n"
    p = fetch_international_results(tmp_path, downloader=fake_dl)
    assert p.exists()
    assert len(calls) == 1
    p2 = fetch_international_results(tmp_path, downloader=fake_dl)
    assert p2 == p and len(calls) == 1   # cache hit, no second download
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_sources.py -q`
Expected: FAIL — module/function not found.

- [ ] **Step 3: Implement**

```python
# wc_oracle/data/__init__.py   (empty)
```
```python
# wc_oracle/data/sources.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_sources.py -q`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
git add wc_oracle/data/__init__.py wc_oracle/data/sources.py tests/test_sources.py
git commit -m "feat: cached downloader for martj42 international results"
```

---

### Task 4: Loader (clean DataFrame)

**Files:**
- Create: `wc_oracle/data/loader.py`
- Test: `tests/test_loader.py`

**Interfaces:**
- Consumes: a CSV path (martj42 schema: `date,home_team,away_team,home_score,away_score,tournament,city,country,neutral`).
- Produces: `def load_matches(csv_path) -> pd.DataFrame` returning columns `date (datetime.date), home_team, away_team, home_score (int), away_score (int), tournament (str), neutral (bool), outcome ("H"/"D"/"A")`, sorted ascending by `date`, with unplayed/NaN-score rows dropped and team names stripped.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_loader.py
from wc_oracle.data.loader import load_matches

def test_load_matches_parses_and_sorts(tmp_path):
    csv = tmp_path / "r.csv"
    csv.write_text(
        "date,home_team,away_team,home_score,away_score,tournament,city,country,neutral\n"
        "2025-02-01,Brazil ,Argentina,1,2,Friendly,Rio,Brazil,False\n"
        "2025-01-01,Spain,Italy,0,0,Friendly,Madrid,Spain,False\n"
        "2025-03-01,France,Germany,,,Friendly,Paris,France,False\n"
    )
    df = load_matches(csv)
    assert list(df["date"]) == sorted(df["date"])
    assert len(df) == 2
    assert df.iloc[0]["home_team"] == "Spain"
    assert df.iloc[1]["home_team"] == "Brazil"
    assert df.iloc[1]["outcome"] == "A"
    assert df["home_score"].dtype.kind == "i"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_loader.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement**

```python
# wc_oracle/data/loader.py
from __future__ import annotations
from pathlib import Path
import pandas as pd
from wc_oracle.types import outcome_from_goals

def load_matches(csv_path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["home_score", "away_score"]).copy()
    df["home_team"] = df["home_team"].astype(str).str.strip()
    df["away_team"] = df["away_team"].astype(str).str.strip()
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    if "neutral" in df.columns:
        df["neutral"] = df["neutral"].astype(str).str.lower().isin(["true", "1"])
    else:
        df["neutral"] = False
    df["tournament"] = df.get("tournament", "Unknown").astype(str)
    df["outcome"] = [outcome_from_goals(h, a) for h, a in zip(df["home_score"], df["away_score"])]
    keep = ["date", "home_team", "away_team", "home_score", "away_score",
            "tournament", "neutral", "outcome"]
    return df[keep].sort_values("date").reset_index(drop=True)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_loader.py -q`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
git add wc_oracle/data/loader.py tests/test_loader.py
git commit -m "feat: clean match loader with outcome derivation"
```

---

### Task 5: WC2026 match identification

**Files:**
- Create: `wc_oracle/data/worldcup.py`
- Test: `tests/test_worldcup.py`

**Interfaces:**
- Consumes: loaded matches DataFrame (Task 4).
- Produces:
  - `def wc2026_matches(df) -> pd.DataFrame` — rows where `tournament == "FIFA World Cup"` and `date >= 2026-06-01`.
  - `def host_advantage_flag(home_team: str, neutral: bool) -> bool` — `True` only when `home_team in {"United States","Canada","Mexico"}` and not neutral.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_worldcup.py
from wc_oracle.data.loader import load_matches
from wc_oracle.data.worldcup import wc2026_matches, host_advantage_flag

def test_filters_wc2026_and_host_flag(tmp_path):
    csv = tmp_path / "r.csv"
    csv.write_text(
        "date,home_team,away_team,home_score,away_score,tournament,city,country,neutral\n"
        "2022-11-20,Qatar,Ecuador,0,2,FIFA World Cup,Doha,Qatar,False\n"
        "2026-06-12,Mexico,Poland,2,1,FIFA World Cup,Mexico City,Mexico,False\n"
        "2026-06-13,Spain,Japan,1,1,FIFA World Cup,Dallas,United States,True\n"
    )
    wc = wc2026_matches(load_matches(csv))
    assert len(wc) == 2
    assert set(wc["home_team"]) == {"Mexico", "Spain"}
    assert host_advantage_flag("Mexico", False) is True
    assert host_advantage_flag("Spain", True) is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_worldcup.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement**

```python
# wc_oracle/data/worldcup.py
from __future__ import annotations
from datetime import date
import pandas as pd

HOSTS = {"United States", "Canada", "Mexico"}
WC2026_START = date(2026, 6, 1)

def wc2026_matches(df: pd.DataFrame) -> pd.DataFrame:
    mask = (df["tournament"] == "FIFA World Cup") & (df["date"] >= WC2026_START)
    return df[mask].sort_values("date").reset_index(drop=True)

def host_advantage_flag(home_team: str, neutral: bool) -> bool:
    return (home_team in HOSTS) and (not neutral)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_worldcup.py -q`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
git add wc_oracle/data/worldcup.py tests/test_worldcup.py
git commit -m "feat: WC2026 match filter + host-advantage flag"
```

---

### Task 6: World Football Elo engine

**Files:**
- Create: `wc_oracle/ratings/__init__.py`, `wc_oracle/ratings/elo.py`
- Test: `tests/test_elo.py`

**Interfaces:**
- Consumes: matches DataFrame (Task 4) + `host_advantage_flag` (Task 5).
- Produces:
  - `def expected_score(rating_home, rating_away, home_adv=100.0) -> float` — `1/(10^(-dr/400)+1)` with `dr=(rating_home+home_adv)-rating_away`.
  - `def k_factor(tournament: str) -> float` — 60 WC, 50 continental finals, 40 qualifiers/nations-league, 30 other, 20 friendly.
  - `def goal_multiplier(home_goals, away_goals) -> float` — 1.0 (≤1), 1.5 (2), 1.75 (3), `(11+N)/8` for N≥4.
  - `class EloEngine(base=1500.0, home_adv=100.0)` with `.rating(team)`, `.expected(home, away, host_home)`, `.update(home, away, hg, ag, tournament, host_home)`.
  - `def fit_elo(df) -> EloEngine` — chronological pass applying the host flag.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_elo.py
from wc_oracle.ratings.elo import expected_score, k_factor, goal_multiplier, fit_elo

def test_expected_score_symmetry_and_home_adv():
    assert abs(expected_score(1500, 1500, home_adv=0.0) - 0.5) < 1e-9
    assert expected_score(1500, 1500, home_adv=100.0) > 0.5

def test_k_factor_and_goal_multiplier():
    assert k_factor("FIFA World Cup") == 60
    assert k_factor("Friendly") == 20
    assert goal_multiplier(1, 0) == 1.0
    assert goal_multiplier(3, 1) == 1.5
    assert goal_multiplier(5, 0) == (11 + 5) / 8

def test_engine_updates(synth_history):
    eng = fit_elo(synth_history)
    assert eng.rating("A") > eng.rating("B")
    assert eng.rating("A") > eng.rating("C")
    assert 0.5 < eng.expected("A", "B", host_home=False) < 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_elo.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement**

```python
# wc_oracle/ratings/__init__.py   (empty)
```
```python
# wc_oracle/ratings/elo.py
from __future__ import annotations
import pandas as pd
from wc_oracle.data.worldcup import host_advantage_flag

def expected_score(rating_home: float, rating_away: float, home_adv: float = 100.0) -> float:
    dr = (rating_home + home_adv) - rating_away
    return 1.0 / (10 ** (-dr / 400.0) + 1.0)

def k_factor(tournament: str) -> float:
    t = (tournament or "").lower()
    if "world cup" in t and "qualif" not in t:
        return 60.0
    if any(x in t for x in ["copa am", "euro", "african cup", "confederations", "asian cup", "gold cup"]) and "qualif" not in t:
        return 50.0
    if "qualif" in t or "nations league" in t:
        return 40.0
    if "friendly" in t:
        return 20.0
    return 30.0

def goal_multiplier(home_goals: int, away_goals: int) -> float:
    n = abs(home_goals - away_goals)
    if n <= 1:
        return 1.0
    if n == 2:
        return 1.5
    if n == 3:
        return 1.75
    return (11 + n) / 8.0

class EloEngine:
    def __init__(self, base: float = 1500.0, home_adv: float = 100.0):
        self.base = base
        self.home_adv = home_adv
        self._r: dict[str, float] = {}

    def rating(self, team: str) -> float:
        return self._r.get(team, self.base)

    def expected(self, home: str, away: str, host_home: bool) -> float:
        adv = self.home_adv if host_home else 0.0
        return expected_score(self.rating(home), self.rating(away), home_adv=adv)

    def update(self, home, away, hg, ag, tournament, host_home: bool) -> None:
        we = self.expected(home, away, host_home)
        w = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        k = k_factor(tournament) * goal_multiplier(hg, ag)
        delta = k * (w - we)
        self._r[home] = self.rating(home) + delta
        self._r[away] = self.rating(away) - delta

def fit_elo(df: pd.DataFrame) -> EloEngine:
    eng = EloEngine()
    for row in df.itertuples(index=False):
        host_home = host_advantage_flag(row.home_team, bool(getattr(row, "neutral", False)))
        eng.update(row.home_team, row.away_team, int(row.home_score),
                   int(row.away_score), str(row.tournament), host_home)
    return eng
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_elo.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add wc_oracle/ratings/__init__.py wc_oracle/ratings/elo.py tests/test_elo.py
git commit -m "feat: World Football Elo rating engine"
```

---

### Task 7: Dixon-Coles wrapper (penaltyblog) — characterize then wrap

**Files:**
- Create: `wc_oracle/models/__init__.py`, `wc_oracle/models/dixon_coles.py`
- Test: `tests/test_dixon_coles.py`

**Interfaces:**
- Consumes: matches DataFrame (Task 4); `Prediction` (Task 2).
- Produces:
  - `def time_weights(dates, as_of, xi=0.0019) -> np.ndarray` — `exp(-xi*days_before)`, future→0.
  - `class DixonColesModel` with `.fit(df, as_of, xi=0.0019)` (fits penaltyblog on `date < as_of`, time-weighted) and `.predict(home, away) -> Prediction` (normalized W/D/L). Unknown teams raise `KeyError`.

> **IMPORTANT — verify the library API first.** `penaltyblog`'s class/method names shift across versions. Step 1a pins the actual installed API; adjust imports to match. Expected (v1.x): `from penaltyblog.models import DixonColesGoalModel`; constructor `(goals_home, goals_away, teams_home, teams_away, weights=...)`; `.fit()`; `.predict(home, away)` returns a grid exposing `.home_win`, `.draw`, `.away_win`. If names differ, fix the wrapper but keep its public interface identical.

- [ ] **Step 1a: Characterization test (run, read output, adapt)**

```python
# tests/test_dixon_coles.py
def test_inspect_penaltyblog_api():
    from penaltyblog import models
    names = [n for n in dir(models) if "Model" in n or "Goal" in n]
    print("penaltyblog model classes:", names)
    assert names
```

Run: `python -m pytest tests/test_dixon_coles.py::test_inspect_penaltyblog_api -s -q` — read the class list; confirm `DixonColesGoalModel` (or current equivalent) and adjust Step 3 imports if needed.

- [ ] **Step 1b: Write the failing behavior tests**

```python
def test_time_weights_decay():
    from datetime import date
    import numpy as np
    from wc_oracle.models.dixon_coles import time_weights
    w = time_weights([date(2025,1,1), date(2026,1,1)], as_of=date(2026,6,1), xi=0.0019)
    assert w[1] > w[0] > 0
    assert np.all(w >= 0)

def test_dixon_coles_predicts_normalized(synth_history):
    from datetime import date
    from wc_oracle.models.dixon_coles import DixonColesModel
    m = DixonColesModel().fit(synth_history, as_of=date(2025, 3, 1))
    pred = m.predict("A", "B")
    assert abs(sum(pred.as_tuple()) - 1.0) < 1e-6
    assert pred.p_home > pred.p_away
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_dixon_coles.py -q`
Expected: FAIL — `wc_oracle.models.dixon_coles` not found.

- [ ] **Step 3: Implement**

```python
# wc_oracle/models/__init__.py   (empty)
```
```python
# wc_oracle/models/dixon_coles.py
from __future__ import annotations
from datetime import date
from typing import Sequence
import numpy as np
import pandas as pd
from wc_oracle.types import Prediction

def time_weights(dates: Sequence[date], as_of: date, xi: float = 0.0019) -> np.ndarray:
    out = np.empty(len(dates), dtype=float)
    for i, d in enumerate(dates):
        days_before = (as_of - d).days
        out[i] = np.exp(-xi * days_before) if days_before >= 0 else 0.0
    return out

class DixonColesModel:
    def __init__(self) -> None:
        self._model = None

    def fit(self, df: pd.DataFrame, as_of: date, xi: float = 0.0019) -> "DixonColesModel":
        train = df[df["date"] < as_of].copy()
        if train.empty:
            raise ValueError("no training rows before as_of")
        weights = time_weights(list(train["date"]), as_of=as_of, xi=xi)
        from penaltyblog.models import DixonColesGoalModel   # verify via Step 1a
        self._model = DixonColesGoalModel(
            train["home_score"].to_numpy(),
            train["away_score"].to_numpy(),
            train["home_team"].to_numpy(),
            train["away_team"].to_numpy(),
            weights=weights,
        )
        self._model.fit()
        return self

    def predict(self, home: str, away: str) -> Prediction:
        if self._model is None:
            raise RuntimeError("model not fitted")
        grid = self._model.predict(home, away)
        h, d, a = float(grid.home_win), float(grid.draw), float(grid.away_win)
        s = h + d + a
        return Prediction(h / s, d / s, a / s)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_dixon_coles.py -q`
Expected: PASS (behavior tests). If the penaltyblog import/attribute failed, fix per Step 1a output and re-run.

- [ ] **Step 5: Commit**

```bash
git add wc_oracle/models/__init__.py wc_oracle/models/dixon_coles.py tests/test_dixon_coles.py
git commit -m "feat: time-weighted Dixon-Coles wrapper over penaltyblog"
```

---

### Task 8: Blend Elo + Dixon-Coles → final probabilities

**Files:**
- Create: `wc_oracle/models/blend.py`
- Test: `tests/test_blend.py`

**Interfaces:**
- Consumes: `EloEngine` (Task 6), `DixonColesModel` (Task 7), `Prediction` (Task 2).
- Produces:
  - `def elo_to_prediction(expected_home: float, draw_share: float = 0.27) -> Prediction` — carve a fixed draw share, split rest by expected score.
  - `def blend(elo_pred, dc_pred, w_dc=0.6) -> Prediction` — weighted average, renormalized.
  - `class HybridPredictor(elo, dc, w_dc=0.6)` with `.predict(home, away, host_home) -> Prediction` — Dixon-Coles when both teams known, else Elo-only fallback.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_blend.py
from datetime import date
from wc_oracle.types import Prediction
from wc_oracle.models.blend import elo_to_prediction, blend, HybridPredictor
from wc_oracle.ratings.elo import fit_elo
from wc_oracle.models.dixon_coles import DixonColesModel

def test_elo_to_prediction_normalizes_and_favours_higher():
    p = elo_to_prediction(0.7)
    assert abs(sum(p.as_tuple()) - 1.0) < 1e-6
    assert p.p_home > p.p_away

def test_blend_is_weighted_average():
    a = Prediction(0.6, 0.2, 0.2)
    b = Prediction(0.2, 0.2, 0.6)
    out = blend(a, b, w_dc=0.5)
    assert abs(out.p_home - 0.4) < 1e-6
    assert abs(sum(out.as_tuple()) - 1.0) < 1e-6

def test_hybrid_predictor_fallback_for_unknown(synth_history):
    elo = fit_elo(synth_history)
    dc = DixonColesModel().fit(synth_history, as_of=date(2025, 3, 1))
    hp = HybridPredictor(elo, dc)
    pred = hp.predict("A", "ZZZ_unknown", host_home=False)
    assert abs(sum(pred.as_tuple()) - 1.0) < 1e-6
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_blend.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement**

```python
# wc_oracle/models/blend.py
from __future__ import annotations
from wc_oracle.types import Prediction
from wc_oracle.ratings.elo import EloEngine
from wc_oracle.models.dixon_coles import DixonColesModel

def elo_to_prediction(expected_home: float, draw_share: float = 0.27) -> Prediction:
    rest = 1.0 - draw_share
    return Prediction(rest * expected_home, draw_share, rest * (1.0 - expected_home))

def blend(elo_pred: Prediction, dc_pred: Prediction, w_dc: float = 0.6) -> Prediction:
    we = 1.0 - w_dc
    h = we * elo_pred.p_home + w_dc * dc_pred.p_home
    d = we * elo_pred.p_draw + w_dc * dc_pred.p_draw
    a = we * elo_pred.p_away + w_dc * dc_pred.p_away
    s = h + d + a
    return Prediction(h / s, d / s, a / s)

class HybridPredictor:
    def __init__(self, elo: EloEngine, dc: DixonColesModel, w_dc: float = 0.6):
        self.elo = elo
        self.dc = dc
        self.w_dc = w_dc

    def predict(self, home: str, away: str, host_home: bool) -> Prediction:
        elo_pred = elo_to_prediction(self.elo.expected(home, away, host_home))
        try:
            dc_pred = self.dc.predict(home, away)
        except (KeyError, RuntimeError):
            return elo_pred
        return blend(elo_pred, dc_pred, w_dc=self.w_dc)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_blend.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add wc_oracle/models/blend.py tests/test_blend.py
git commit -m "feat: hybrid Elo+Dixon-Coles blender with fallback"
```

---

### Task 9: Scoring metrics

**Files:**
- Create: `wc_oracle/eval/__init__.py`, `wc_oracle/eval/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `Prediction`, `Outcome` (Task 2).
- Produces (probability tuples ordered H,D,A): `rps(pred, actual)`, `brier(pred, actual)`, `log_loss_outcome(pred, actual, eps=1e-15)`, `summarize(preds, actuals) -> {"rps","brier","log_loss","accuracy","n"}`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_metrics.py
from wc_oracle.types import Prediction
from wc_oracle.eval.metrics import rps, brier, log_loss_outcome, summarize

def test_rps_ordinal_property():
    assert abs(rps(Prediction(0,0,1), "A") - 0.0) < 1e-9
    assert abs(rps(Prediction(0,1,0), "A") - 0.5) < 1e-9
    assert abs(rps(Prediction(1,0,0), "A") - 1.0) < 1e-9

def test_brier_and_logloss_perfect():
    p = Prediction(1.0, 0.0, 0.0)
    assert abs(brier(p, "H")) < 1e-9
    assert log_loss_outcome(p, "H") < 1e-9

def test_summarize_means():
    s = summarize([Prediction(0.6,0.3,0.1), Prediction(0.2,0.2,0.6)], ["H","A"])
    assert s["n"] == 2 and s["accuracy"] == 1.0
    assert 0.0 <= s["rps"] <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_metrics.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement**

```python
# wc_oracle/eval/__init__.py   (empty)
```
```python
# wc_oracle/eval/metrics.py
from __future__ import annotations
import math
from wc_oracle.types import Prediction, Outcome

_IDX = {"H": 0, "D": 1, "A": 2}

def _onehot(actual: Outcome):
    v = [0.0, 0.0, 0.0]
    v[_IDX[actual]] = 1.0
    return v

def rps(pred: Prediction, actual: Outcome) -> float:
    p = pred.as_tuple()
    e = _onehot(actual)
    cum_p = cum_e = total = 0.0
    for i in range(2):
        cum_p += p[i]; cum_e += e[i]
        total += (cum_p - cum_e) ** 2
    return total / 2.0

def brier(pred: Prediction, actual: Outcome) -> float:
    p = pred.as_tuple(); e = _onehot(actual)
    return sum((p[i] - e[i]) ** 2 for i in range(3))

def log_loss_outcome(pred: Prediction, actual: Outcome, eps: float = 1e-15) -> float:
    p = pred.as_tuple()[_IDX[actual]]
    return -math.log(min(max(p, eps), 1.0))

def summarize(preds, actuals) -> dict:
    n = len(preds)
    if n == 0:
        return {"rps": 0.0, "brier": 0.0, "log_loss": 0.0, "accuracy": 0.0, "n": 0}
    correct = sum(1 for p, a in zip(preds, actuals) if p.argmax() == a)
    return {
        "rps": sum(rps(p, a) for p, a in zip(preds, actuals)) / n,
        "brier": sum(brier(p, a) for p, a in zip(preds, actuals)) / n,
        "log_loss": sum(log_loss_outcome(p, a) for p, a in zip(preds, actuals)) / n,
        "accuracy": correct / n,
        "n": n,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_metrics.py -q`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add wc_oracle/eval/__init__.py wc_oracle/eval/metrics.py tests/test_metrics.py
git commit -m "feat: RPS/Brier/log-loss/accuracy scoring"
```

---

### Task 10: Walk-forward backtest harness

**Files:**
- Create: `wc_oracle/eval/backtest.py`
- Test: `tests/test_backtest.py`

**Interfaces:**
- Consumes: matches DataFrame (Task 4), Tasks 6–9, `host_advantage_flag` (Task 5).
- Produces:
  - `def walk_forward(history, test_set, *, w_dc=0.6, xi=0.0019) -> dict` — for each distinct test date, fit Elo + Dixon-Coles on `history` rows strictly before that date (no leakage), predict each match, score; returns `{"summary": summarize(...), "rows": [...]}`.
  - `def baseline_uniform(test_set) -> dict` — predict base rates 0.46/0.27/0.27 for comparison.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_backtest.py
from wc_oracle.eval.backtest import walk_forward, baseline_uniform

def test_walk_forward_no_leakage_and_scores(synth_history):
    test = synth_history.iloc[4:].reset_index(drop=True)
    res = walk_forward(synth_history, test)
    assert res["summary"]["n"] == len(test)
    assert 0.0 <= res["summary"]["rps"] <= 1.0
    assert len(res["rows"]) == len(test)
    for r in res["rows"]:
        assert abs(r["p_home"] + r["p_draw"] + r["p_away"] - 1.0) < 1e-6

def test_baseline_uniform_runs(synth_history):
    assert baseline_uniform(synth_history.iloc[4:])["summary"]["n"] == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_backtest.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement**

```python
# wc_oracle/eval/backtest.py
from __future__ import annotations
import pandas as pd
from wc_oracle.types import Prediction, Outcome
from wc_oracle.ratings.elo import fit_elo
from wc_oracle.models.dixon_coles import DixonColesModel
from wc_oracle.models.blend import HybridPredictor
from wc_oracle.data.worldcup import host_advantage_flag
from wc_oracle.eval.metrics import summarize, rps

def walk_forward(history: pd.DataFrame, test_set: pd.DataFrame, *, w_dc: float = 0.6, xi: float = 0.0019) -> dict:
    preds: list[Prediction] = []
    actuals: list[Outcome] = []
    rows: list[dict] = []
    for d in sorted(test_set["date"].unique()):
        train = history[history["date"] < d]
        if train.empty:
            continue
        elo = fit_elo(train)
        try:
            dc = DixonColesModel().fit(history, as_of=d, xi=xi)
        except Exception:
            dc = DixonColesModel()
        hp = HybridPredictor(elo, dc, w_dc=w_dc)
        for row in test_set[test_set["date"] == d].itertuples(index=False):
            host_home = host_advantage_flag(row.home_team, bool(getattr(row, "neutral", False)))
            pred = hp.predict(row.home_team, row.away_team, host_home=host_home)
            actual: Outcome = row.outcome
            preds.append(pred); actuals.append(actual)
            rows.append({
                "date": d, "home": row.home_team, "away": row.away_team,
                "p_home": pred.p_home, "p_draw": pred.p_draw, "p_away": pred.p_away,
                "predicted": pred.argmax(), "actual": actual, "rps": rps(pred, actual),
            })
    return {"summary": summarize(preds, actuals), "rows": rows}

def baseline_uniform(test_set: pd.DataFrame) -> dict:
    base = Prediction(0.46, 0.27, 0.27)
    actuals = list(test_set["outcome"])
    return {"summary": summarize([base] * len(actuals), actuals), "rows": []}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_backtest.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add wc_oracle/eval/backtest.py tests/test_backtest.py
git commit -m "feat: walk-forward backtest harness + uniform baseline"
```

---

### Task 11: CLI + README runbook (the push-button entrypoint)

**Files:**
- Create: `wc_oracle/cli.py`, `README.md`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `cmd_predict_from_df(df, home, away) -> Prediction`, `cmd_backtest_from_df(df, test_set) -> dict`, `cmd_backtest(cache_dir)`, `cmd_predict(home, away, cache_dir)`, `main(argv)`; `python -m wc_oracle.cli backtest` and `predict HOME AWAY` work.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_cli.py
from wc_oracle.cli import cmd_predict_from_df, cmd_backtest_from_df

def test_cmd_predict_from_df(synth_history):
    pred = cmd_predict_from_df(synth_history, "A", "B")
    assert abs(sum(pred.as_tuple()) - 1.0) < 1e-6

def test_cmd_backtest_from_df(synth_history):
    res = cmd_backtest_from_df(synth_history, synth_history.iloc[4:])
    assert res["summary"]["n"] == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_cli.py -q`
Expected: FAIL — module not found.

- [ ] **Step 3: Implement**

```python
# wc_oracle/cli.py
from __future__ import annotations
import sys
import pandas as pd
from wc_oracle.data.sources import fetch_international_results
from wc_oracle.data.loader import load_matches
from wc_oracle.data.worldcup import wc2026_matches, host_advantage_flag
from wc_oracle.ratings.elo import fit_elo
from wc_oracle.models.dixon_coles import DixonColesModel
from wc_oracle.models.blend import HybridPredictor
from wc_oracle.eval.backtest import walk_forward, baseline_uniform
from wc_oracle.types import Prediction

def _load_all(cache_dir: str) -> pd.DataFrame:
    return load_matches(fetch_international_results(cache_dir))

def cmd_predict_from_df(df: pd.DataFrame, home: str, away: str) -> Prediction:
    elo = fit_elo(df)
    as_of = max(df["date"])
    try:
        dc = DixonColesModel().fit(df, as_of=as_of)
    except Exception:
        dc = DixonColesModel()
    return HybridPredictor(elo, dc).predict(home, away, host_home=host_advantage_flag(home, False))

def cmd_backtest_from_df(df: pd.DataFrame, test_set: pd.DataFrame) -> dict:
    return walk_forward(df, test_set)

def cmd_backtest(cache_dir: str = "data/raw") -> dict:
    df = _load_all(cache_dir)
    test = wc2026_matches(df)
    res = walk_forward(df, test)
    s, b = res["summary"], baseline_uniform(test)["summary"]
    print(f"WC2026 backtest on {s['n']} played matches")
    print(f"  Engine   RPS={s['rps']:.4f}  Brier={s['brier']:.4f}  Acc={s['accuracy']:.3f}")
    print(f"  Baseline RPS={b['rps']:.4f}  Brier={b['brier']:.4f}  Acc={b['accuracy']:.3f}")
    return res

def cmd_predict(home: str, away: str, cache_dir: str = "data/raw") -> Prediction:
    pred = cmd_predict_from_df(_load_all(cache_dir), home, away)
    print(f"{home} vs {away}: H={pred.p_home:.1%}  D={pred.p_draw:.1%}  A={pred.p_away:.1%}")
    return pred

def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        print("usage: python -m wc_oracle.cli [backtest | predict HOME AWAY]"); return 1
    if argv[0] == "backtest":
        cmd_backtest(); return 0
    if argv[0] == "predict" and len(argv) >= 3:
        cmd_predict(argv[1], argv[2]); return 0
    print("unknown command"); return 1

if __name__ == "__main__":
    raise SystemExit(main())
```

`README.md`:
```markdown
# World Cup Oracle — Core Engine

## One-time setup
1. Install Python 3.12.
2. In this folder: `pip install -r requirements.txt`

## Use it
- Backtest on World Cup 2026 matches played so far: `python -m wc_oracle.cli backtest`
- Predict a single match: `python -m wc_oracle.cli predict "Spain" "France"`

First run downloads free match data (~a few MB) into `data/raw/`.
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_cli.py -q`
Expected: PASS (2 passed).

- [ ] **Step 5: Whole-suite + real backtest (integration smoke)**

Run: `python -m pytest -q` → all green.
Run: `python -m wc_oracle.cli backtest` → prints engine vs baseline RPS on real WC2026 played matches. If the martj42 dataset hasn't yet tagged 2026 rows as `FIFA World Cup`, the test set may be small/empty — record the actual count and, if needed, temporarily backtest recent FIFA WC qualification matches as a stand-in.

- [ ] **Step 6: Commit**

```bash
git add wc_oracle/cli.py README.md tests/test_cli.py
git commit -m "feat: CLI backtest/predict entrypoints + README runbook"
```

---

## Self-Review (completed)

- **Spec coverage (this slice):** Elo (T6), Dixon-Coles core (T7), blend→W/D/L (T8), RPS-first evaluation (T9), walk-forward no-leakage backtest on WC2026 played matches (T10), free-first CC0 data (T3–5), push-button CLI (T11). Deferred to later plans: ML refiner (XGBoost), player/coordination features, market-odds de-vig blend, probability calibration, LLM analyst, betting/CLV, Supabase, Next.js dashboard, GitHub Actions cron.
- **Placeholders:** none — every step has real test + implementation code and exact commands.
- **Type consistency:** `Prediction`/`Outcome` identical across T2,7,8,9,10,11; `host_advantage_flag(home, neutral)` consistent (T5,6,10,11); `EloEngine.expected(home, away, host_home)` consistent; `DixonColesModel.fit(df, as_of, xi)`/`.predict(home, away)` consistent; `walk_forward(history, test_set, *, w_dc, xi)` consistent.
- **Known risk:** `penaltyblog` API names (T7) — mitigated by the Step-1a characterization test that pins the real installed interface before wrapping.

## Next plans (separate files, after this slice is green)
1. player-coordination-features (market value, availability, chemistry proxies) + XGBoost refiner + calibration.
2. supabase-storage — schema + supabase-py writers + prediction→result learning loop.
3. nextjs-dashboard — Vercel + Tremor reading Supabase.
4. llm-analyst — bounded adjuster (interactive → API).
5. betting-clv — de-vig, EV gate, quarter-Kelly, CLV tracking.
6. automation-cron — GitHub Actions daily pipeline.
