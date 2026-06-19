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
