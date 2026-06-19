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
