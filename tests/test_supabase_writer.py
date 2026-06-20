"""Unit tests for the Supabase writer using a fake client (no network)."""
from __future__ import annotations

from wc_oracle.store.supabase_writer import write_all


class _FakeResp:
    def __init__(self, data):
        self.data = data


class _FakeQuery:
    def __init__(self, table, log):
        self.table = table
        self.log = log

    def upsert(self, rows, on_conflict=None):
        self.log.append(("upsert", self.table, on_conflict, len(rows)))
        return self

    def select(self, _cols):
        return self

    def eq(self, _col, _val):
        return self

    def execute(self):
        if self.table == "wco_predictions":
            return _FakeResp([
                {"id": 1, "match_id": "m1"},
                {"id": 2, "match_id": "m2"},
            ])
        return _FakeResp([])


class _FakeClient:
    def __init__(self):
        self.log = []

    def table(self, name):
        return _FakeQuery(name, self.log)


def _payload():
    return {
        "matches": [{"match_id": "m1"}, {"match_id": "m2"}],
        "predictions": [
            {"match_id": "m1", "model_version": "v1", "run_date": "2026-06-11"},
            {"match_id": "m2", "model_version": "v1", "run_date": "2026-06-11"},
        ],
        "results": [
            {"match_id": "m1", "actual_outcome": "H", "correct": True, "rps": 0.1, "brier": 0.2, "log_loss": 0.3},
            {"match_id": "m2", "actual_outcome": "A", "correct": False, "rps": 0.4, "brier": 0.5, "log_loss": 0.6},
        ],
    }


def test_write_all_upserts_each_table_with_correct_conflict_keys():
    client = _FakeClient()
    summary = write_all(client, _payload())
    upserts = [c for c in client.log if c[0] == "upsert"]
    tables = {c[1]: c[2] for c in upserts}
    assert tables["wco_matches"] == "match_id"
    assert tables["wco_predictions"] == "match_id,model_version,run_date"
    assert tables["wco_prediction_results"] == "prediction_id"
    assert summary == {"matches": 2, "predictions": 2, "results": 2}


def test_write_all_skips_results_without_matching_prediction_id():
    client = _FakeClient()
    data = _payload()
    data["results"].append(
        {"match_id": "UNKNOWN", "actual_outcome": "D", "correct": False, "rps": 0.3, "brier": 0.3, "log_loss": 0.3}
    )
    summary = write_all(client, data)
    assert summary["results"] == 2  # the UNKNOWN row is dropped
