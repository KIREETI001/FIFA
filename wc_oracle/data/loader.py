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
