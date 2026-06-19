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
