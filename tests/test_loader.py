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
