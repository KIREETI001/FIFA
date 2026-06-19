"""Generate idempotent SQL to load predictions_export.json into Supabase wco_* tables.

Reads data/predictions_export.json and writes data/load.sql. The SQL upserts
matches, predictions, and prediction_results (the latter joined to predictions
by match_id+model_version+run_date to resolve the generated id).
"""
from __future__ import annotations
import json
from pathlib import Path

MODEL_VERSION = "frozen_blend_v1"
RUN_DATE = "2026-06-11"


def q(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    return "'" + str(v).replace("'", "''") + "'"


def main() -> None:
    data = json.loads(Path("data/predictions_export.json").read_text(encoding="utf-8"))
    lines: list[str] = []

    mvals = ",\n".join(
        f"({q(m['match_id'])},{q(m['stage'])},{q(m['match_date'])},{q(m['home_team'])},"
        f"{q(m['away_team'])},{q(m['status'])},{q(m['home_goals'])},{q(m['away_goals'])},{q(m['neutral'])})"
        for m in data["matches"]
    )
    lines.append(
        "insert into public.wco_matches "
        "(match_id,stage,match_date,home_team,away_team,status,home_goals,away_goals,neutral) values\n"
        + mvals +
        "\non conflict (match_id) do update set status=excluded.status,"
        "home_goals=excluded.home_goals,away_goals=excluded.away_goals,updated_at=now();"
    )

    pvals = ",\n".join(
        f"({q(p['match_id'])},{q(p['model_version'])},{q(p['run_date'])},"
        f"{q(p['p_home'])},{q(p['p_draw'])},{q(p['p_away'])},{q(p['predicted_outcome'])})"
        for p in data["predictions"]
    )
    lines.append(
        "insert into public.wco_predictions "
        "(match_id,model_version,run_date,p_home,p_draw,p_away,predicted_outcome) values\n"
        + pvals +
        "\non conflict (match_id,model_version,run_date) do update set "
        "p_home=excluded.p_home,p_draw=excluded.p_draw,p_away=excluded.p_away,"
        "predicted_outcome=excluded.predicted_outcome;"
    )

    rvals = ",\n".join(
        f"({q(r['match_id'])},{q(r['actual_outcome'])},{q(r['correct'])},"
        f"{q(r['rps'])},{q(r['brier'])},{q(r['log_loss'])})"
        for r in data["results"]
    )
    lines.append(
        "insert into public.wco_prediction_results "
        "(prediction_id,match_id,actual_outcome,correct,rps,brier,log_loss)\n"
        "select p.id, v.match_id, v.actual_outcome, (v.correct)::boolean, "
        "(v.rps)::numeric,(v.brier)::numeric,(v.log_loss)::numeric\n"
        "from (values\n" + rvals +
        "\n) as v(match_id,actual_outcome,correct,rps,brier,log_loss)\n"
        f"join public.wco_predictions p on p.match_id=v.match_id "
        f"and p.model_version='{MODEL_VERSION}' and p.run_date='{RUN_DATE}'\n"
        "on conflict (prediction_id) do update set actual_outcome=excluded.actual_outcome,"
        "correct=excluded.correct,rps=excluded.rps,brier=excluded.brier,log_loss=excluded.log_loss;"
    )

    Path("data/load.sql").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote data/load.sql ({len(data['matches'])} matches, "
          f"{len(data['predictions'])} predictions, {len(data['results'])} results)")


if __name__ == "__main__":
    main()
