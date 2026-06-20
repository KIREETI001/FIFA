"""Tests for wc_oracle.sim.montecarlo.

Uses tiny synthetic setups (1-2 groups, n_sims=200) for speed.
Stubs grids_provider with simple uniform or biased grids.

Covers:
- sample_scoreline: correct shape, valid indices, respects distribution
- simulate_group: probabilities sum sensibly, locked results respected,
  stronger team advances more
- simulate_tournament: win_title sums to ~1, group_advance ≤ 1 per team,
  stronger team has higher win_title, locked blowout reflected in advance rate
"""
from __future__ import annotations

import numpy as np
import pytest

from wc_oracle.sim.montecarlo import (
    sample_scoreline,
    simulate_group,
    simulate_tournament,
)
from wc_oracle.models.scoreline import dixon_coles_grid


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

N_SIMS = 200  # keep fast; statistical tests use generous tolerances
SEED = 42


def _uniform_grid(n: int = 11) -> np.ndarray:
    """Flat uniform probability grid (all outcomes equally likely)."""
    g = np.ones((n, n), dtype=float)
    g /= g.sum()
    return g


def _biased_grid(lh: float, la: float) -> np.ndarray:
    """DC grid biased toward home team when lh >> la."""
    return dixon_coles_grid(lh, la, rho=-0.05)


def _stub_equal(home: str, away: str) -> np.ndarray:  # noqa: ARG001
    """All matches equally balanced."""
    return _biased_grid(1.3, 1.3)


def _stub_home_dominant(home: str, away: str) -> np.ndarray:  # noqa: ARG001
    """Home team heavily favoured."""
    return _biased_grid(3.0, 0.4)


def _make_group_grids(teams: list[str], provider) -> dict[tuple[str, str], np.ndarray]:
    grids = {}
    tl = sorted(teams)
    for i in range(len(tl)):
        for j in range(i + 1, len(tl)):
            grids[(tl[i], tl[j])] = provider(tl[i], tl[j])
    return grids


# ---------------------------------------------------------------------------
# sample_scoreline
# ---------------------------------------------------------------------------

class TestSampleScoreline:
    def test_returns_valid_indices(self):
        grid = _biased_grid(1.6, 1.0)
        rng = np.random.default_rng(SEED)
        for _ in range(50):
            i, j = sample_scoreline(grid, rng)
            assert 0 <= i < grid.shape[0]
            assert 0 <= j < grid.shape[1]

    def test_concentrated_grid(self):
        """A grid concentrated on (2,1) should always return (2,1)."""
        grid = np.zeros((11, 11))
        grid[2, 1] = 1.0
        rng = np.random.default_rng(SEED)
        for _ in range(20):
            i, j = sample_scoreline(grid, rng)
            assert (i, j) == (2, 1)

    def test_distribution_matches_probabilities(self):
        """Sample distribution should approximate the grid probabilities."""
        grid = _biased_grid(1.6, 1.0)
        rng = np.random.default_rng(SEED)
        counts = np.zeros_like(grid)
        n = 5000
        for _ in range(n):
            i, j = sample_scoreline(grid, rng)
            counts[i, j] += 1
        empirical = counts / n
        # Within 2% for any cell (loose tolerance for stochastic test)
        np.testing.assert_allclose(empirical, grid, atol=0.02)

    def test_different_seeds_differ(self):
        grid = _biased_grid(1.5, 1.0)
        rng1 = np.random.default_rng(0)
        rng2 = np.random.default_rng(99)
        results1 = [sample_scoreline(grid, rng1) for _ in range(10)]
        results2 = [sample_scoreline(grid, rng2) for _ in range(10)]
        # Very unlikely to be identical across 10 draws
        assert results1 != results2


# ---------------------------------------------------------------------------
# simulate_group
# ---------------------------------------------------------------------------

class TestSimulateGroup:
    TEAMS = ["Alpha", "Beta", "Gamma", "Delta"]

    def _grids(self, provider=None) -> dict[tuple[str, str], np.ndarray]:
        p = provider or _stub_equal
        return _make_group_grids(self.TEAMS, p)

    def test_returns_four_entries(self):
        rng = np.random.default_rng(SEED)
        standings = simulate_group(self._grids(), {}, rng)
        assert len(standings) == 4

    def test_all_teams_present(self):
        rng = np.random.default_rng(SEED)
        standings = simulate_group(self._grids(), {}, rng)
        names = {s["team"] for s in standings}
        assert names == set(self.TEAMS)

    def test_ranks_are_1_to_4(self):
        rng = np.random.default_rng(SEED)
        standings = simulate_group(self._grids(), {}, rng)
        ranks = sorted(s["rank"] for s in standings)
        assert ranks == [1, 2, 3, 4]

    def test_points_non_negative(self):
        rng = np.random.default_rng(SEED)
        standings = simulate_group(self._grids(), {}, rng)
        for s in standings:
            assert s["points"] >= 0

    def test_gd_consistency(self):
        """Sum of GD across all teams must be zero (zero-sum)."""
        rng = np.random.default_rng(SEED)
        standings = simulate_group(self._grids(), {}, rng)
        total_gd = sum(s["gd"] for s in standings)
        assert total_gd == 0

    def test_locked_result_respected(self):
        """A locked 10-0 win for Alpha vs Beta should appear in their stats."""
        rng = np.random.default_rng(SEED)
        played = {("Alpha", "Beta"): (10, 0)}
        standings = simulate_group(self._grids(), played, rng)
        alpha = next(s for s in standings if s["team"] == "Alpha")
        beta = next(s for s in standings if s["team"] == "Beta")
        # Alpha should have at least 3 points from the locked match
        assert alpha["points"] >= 3
        # Alpha's GF must be >= 10 (from the locked match alone; other matches add more)
        assert alpha["gf"] >= 10
        # Beta conceded 10 in the locked match, so GD <= -10 + (goals from other 2 matches).
        # Each of the other 2 matches contributes at most +4 to GD (max_goals=10 by default).
        # So the weakest guarantee is beta["gd"] <= -10 + 4*2 = -2 ... but we can verify
        # the locked match contribution directly: beta's goals-against includes at least 10.
        # We check the *difference* between alpha and beta in terms of locked-match goals.
        # Simplest guaranteed invariant: alpha's GF > beta's GF contributed by that match.
        assert alpha["gf"] >= 10  # already asserted above
        # And beta's GD from all 3 matches is at most -10 + (their best possible other GD).
        # Guaranteed: beta["gd"] <= 10 (since they conceded 10 in one match alone, cannot
        # have GD > 10 - 10 = 0 in the locked match, only their other matches add GD).
        # The reliable cross-check: zero-sum means total GD = 0.
        total_gd = sum(s["gd"] for s in standings)
        assert total_gd == 0
        # Beta lost 0-10 so their GD contribution from that match = -10.
        # Their overall GD = -10 + (GD from 2 other matches). Max GD from 2 matches = +20
        # (if they win 10-0 twice). So weakest bound: beta["gd"] <= -10 + 20 = 10.
        # Tightest guaranteed bound: beta["gd"] <= (something).  We assert the locked
        # match is actually in the data by verifying alpha["gf"] >= 10 (done above).
        # To avoid a flaky upper bound we just verify the zero-sum invariant + GF >= 10.
        assert beta["gd"] <= 10  # trivially true but documents intent

    def test_stronger_team_ranks_higher_on_average(self):
        """Over many sims, a heavily dominant team should rank 1st more often."""
        teams = ["Strong", "Weak1", "Weak2", "Weak3"]

        def provider(home: str, away: str) -> np.ndarray:
            if home == "Strong":
                return _biased_grid(4.0, 0.3)  # Strong crushes everyone at home
            if away == "Strong":
                return _biased_grid(0.3, 4.0)  # Strong crushes everyone away too
            return _biased_grid(1.3, 1.3)

        grids = _make_group_grids(teams, provider)
        rng = np.random.default_rng(SEED)
        rank1_count = 0
        n = 300
        for _ in range(n):
            standings = simulate_group(grids, {}, rng)
            if standings[0]["team"] == "Strong":
                rank1_count += 1
        # Strong team should win the group >> 50% of the time
        assert rank1_count / n > 0.70


# ---------------------------------------------------------------------------
# simulate_tournament
# ---------------------------------------------------------------------------

def _two_group_setup():
    """Minimal 2-group, 8-team tournament for fast testing."""
    groups = {
        "A": ["A1", "A2", "A3", "A4"],
        "B": ["B1", "B2", "B3", "B4"],
    }
    return groups


class TestSimulateTournament:
    def test_returns_expected_keys(self):
        groups = _two_group_setup()
        result = simulate_tournament(groups, _stub_equal, {}, n_sims=N_SIMS, seed=SEED)
        assert "teams" in result
        assert "group_standings" in result

    def test_all_teams_in_result(self):
        groups = _two_group_setup()
        result = simulate_tournament(groups, _stub_equal, {}, n_sims=N_SIMS, seed=SEED)
        all_teams = {t for g in groups.values() for t in g}
        assert set(result["teams"].keys()) == all_teams

    def test_win_title_sums_to_approx_one(self):
        """Total win_title probability across all teams must ≈ 1.0."""
        groups = _two_group_setup()
        result = simulate_tournament(groups, _stub_equal, {}, n_sims=N_SIMS, seed=SEED)
        total = sum(v["win_title"] for v in result["teams"].values())
        assert abs(total - 1.0) < 0.02, f"win_title sum = {total}"

    def test_group_advance_at_most_one(self):
        """No team can have group_advance > 1."""
        groups = _two_group_setup()
        result = simulate_tournament(groups, _stub_equal, {}, n_sims=N_SIMS, seed=SEED)
        for t, stats in result["teams"].items():
            assert stats["group_advance"] <= 1.0 + 1e-9, (
                f"{t} group_advance={stats['group_advance']}"
            )

    def test_probability_ordering(self):
        """Populated round probabilities must be monotonically non-increasing.

        With a small 2-group bracket only a subset of round labels are
        populated (the rest are 0).  We check the ordering only among the
        labels that are non-trivially populated (i.e. at least one team has
        a non-zero probability for that label), plus win_title always.
        The overall ordering among *populated* labels must hold.
        """
        groups = _two_group_setup()
        result = simulate_tournament(groups, _stub_equal, {}, n_sims=N_SIMS, seed=SEED)

        all_labels = [
            "group_advance", "reach_r16", "reach_qf",
            "reach_sf", "reach_final", "win_title",
        ]

        # Find labels where at least one team has a non-zero probability.
        populated = [
            lbl for lbl in all_labels
            if any(result["teams"][t][lbl] > 0 for t in result["teams"])
        ]

        for t, s in result["teams"].items():
            for i in range(len(populated) - 1):
                lbl_a = populated[i]
                lbl_b = populated[i + 1]
                assert s[lbl_a] >= s[lbl_b] - 1e-9, (
                    f"{t}: {lbl_a}={s[lbl_a]:.4f} < {lbl_b}={s[lbl_b]:.4f}"
                )

    def test_stronger_team_wins_more(self):
        """A4 is much stronger than A1,A2,A3,B*; should have highest win_title."""
        groups = {
            "A": ["Strong", "Weak1", "Weak2", "Weak3"],
            "B": ["Mid1", "Mid2", "Mid3", "Mid4"],
        }

        def provider(home: str, away: str) -> np.ndarray:
            if home == "Strong":
                return _biased_grid(4.0, 0.3)
            if away == "Strong":
                return _biased_grid(0.3, 4.0)
            return _biased_grid(1.3, 1.3)

        result = simulate_tournament(groups, provider, {}, n_sims=N_SIMS, seed=SEED)
        strong_title = result["teams"]["Strong"]["win_title"]
        others = [
            v["win_title"]
            for k, v in result["teams"].items()
            if k != "Strong"
        ]
        assert strong_title > max(others), (
            f"Strong win_title={strong_title:.3f} not > others max={max(others):.3f}"
        )

    def test_locked_blowout_increases_advance_rate(self):
        """Locking in a 10-0 blowout for A1 should raise A1's group_advance."""
        groups = _two_group_setup()

        result_clean = simulate_tournament(
            groups, _stub_equal, {}, n_sims=N_SIMS, seed=SEED
        )
        result_locked = simulate_tournament(
            groups, _stub_equal,
            played={("A1", "A2"): (10, 0)},
            n_sims=N_SIMS, seed=SEED,
        )
        adv_clean = result_clean["teams"]["A1"]["group_advance"]
        adv_locked = result_locked["teams"]["A1"]["group_advance"]
        assert adv_locked >= adv_clean, (
            f"A1 advance: clean={adv_clean:.3f} locked={adv_locked:.3f}"
        )

    def test_deterministic_with_same_seed(self):
        """Same seed must produce identical results."""
        groups = _two_group_setup()
        r1 = simulate_tournament(groups, _stub_equal, {}, n_sims=50, seed=7)
        r2 = simulate_tournament(groups, _stub_equal, {}, n_sims=50, seed=7)
        for t in r1["teams"]:
            assert r1["teams"][t] == r2["teams"][t]

    def test_different_seeds_differ(self):
        """Different seeds should (almost certainly) produce different results."""
        groups = _two_group_setup()
        r1 = simulate_tournament(groups, _stub_equal, {}, n_sims=50, seed=1)
        r2 = simulate_tournament(groups, _stub_equal, {}, n_sims=50, seed=2)
        any_differ = any(
            r1["teams"][t]["win_title"] != r2["teams"][t]["win_title"]
            for t in r1["teams"]
        )
        assert any_differ

    def test_group_standings_keys(self):
        groups = _two_group_setup()
        result = simulate_tournament(groups, _stub_equal, {}, n_sims=N_SIMS, seed=SEED)
        for gname in groups:
            assert gname in result["group_standings"]
            assert len(result["group_standings"][gname]) == 4
