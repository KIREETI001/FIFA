"""Print SQL to set kickoff_utc on upcoming wco_matches (from the ESPN feed).

Lightweight: just fetches the fixture schedule (no model fit). Run and pipe the
output into the database.
"""
from __future__ import annotations
from datetime import date

from wc_oracle.data.sources import fetch_international_results
from wc_oracle.data.loader import load_matches
from wc_oracle.data.fixtures import fetch_upcoming
from run_pipeline import match_id


def main() -> None:
    df = load_matches(fetch_international_results("data/raw"))
    known = set(df["home_team"]) | set(df["away_team"])
    for f in fetch_upcoming(known, days_ahead=10):
        d = date.fromisoformat(f["date"])
        mid = match_id(d, f["home"], f["away"])
        kickoff = (f.get("kickoff") or "").replace("'", "''")
        if kickoff:
            print(f"update public.wco_matches set kickoff_utc='{kickoff}' "
                  f"where match_id='{mid}';")


if __name__ == "__main__":
    main()
