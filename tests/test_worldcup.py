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
