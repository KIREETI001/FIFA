"""Tests for wc_oracle.models.scoreline.

Covers:
- dixon_coles_grid: sums to 1, non-negative, tau correction applied
- wdl_from_grid: matches brute-force triangle sums
- symmetric lambda gives approximately equal home/away win probabilities
- top_scorelines: sorted descending, correct (i,j) indices, correct count
- edge cases: rho=0 degenerates to independent Poisson
"""
from __future__ import annotations

import numpy as np
import pytest

from wc_oracle.models.scoreline import (
    dixon_coles_grid,
    top_scorelines,
    wdl_from_grid,
)


# ---------------------------------------------------------------------------
# dixon_coles_grid
# ---------------------------------------------------------------------------

class TestDixonColesGrid:
    def test_sums_to_one(self):
        grid = dixon_coles_grid(1.6, 1.0)
        assert abs(grid.sum() - 1.0) < 1e-12

    def test_non_negative(self):
        grid = dixon_coles_grid(1.6, 1.0)
        assert np.all(grid >= 0.0)

    def test_shape(self):
        grid = dixon_coles_grid(1.5, 1.2, max_goals=8)
        assert grid.shape == (9, 9)

    def test_default_max_goals_shape(self):
        grid = dixon_coles_grid(1.5, 1.2)
        assert grid.shape == (11, 11)

    def test_sums_to_one_various_params(self):
        for lh, la, rho in [(0.5, 0.5, -0.1), (3.0, 2.0, 0.0), (1.2, 1.8, 0.05)]:
            grid = dixon_coles_grid(lh, la, rho)
            assert abs(grid.sum() - 1.0) < 1e-12, (
                f"grid doesn't sum to 1 for lh={lh}, la={la}, rho={rho}: {grid.sum()}"
            )

    def test_rho_zero_approx_independent_poisson(self):
        """With rho=0 the DC correction is identity → pure independent Poisson."""
        grid_dc = dixon_coles_grid(1.6, 1.0, rho=0.0)
        # Build independent Poisson manually
        import math
        size = 11
        goals = np.arange(size)
        lh, la = 1.6, 1.0
        log_fact = np.array([math.lgamma(k + 1) for k in goals])
        ph = np.exp(goals * math.log(lh) - lh - log_fact)
        pa = np.exp(goals * math.log(la) - la - log_fact)
        grid_poisson = np.outer(ph, pa)
        grid_poisson /= grid_poisson.sum()
        np.testing.assert_allclose(grid_dc, grid_poisson, atol=1e-12)

    def test_tau_correction_modifies_low_scores(self):
        """DC correction should change (0,0) relative to pure Poisson when rho≠0."""
        rho = -0.05
        lh, la = 1.6, 1.0
        grid_dc = dixon_coles_grid(lh, la, rho=rho)
        grid_zero = dixon_coles_grid(lh, la, rho=0.0)
        # With rho < 0: tau(0,0) = 1 - lh*la*rho > 1 → (0,0) is boosted
        assert grid_dc[0, 0] > grid_zero[0, 0]

    def test_invalid_lambda_raises(self):
        with pytest.raises(ValueError):
            dixon_coles_grid(-1.0, 1.0)
        with pytest.raises(ValueError):
            dixon_coles_grid(1.0, 0.0)

    def test_home_dominant_lambda_has_more_home_wins(self):
        """Higher home lambda → home is more likely to win."""
        grid_strong = dixon_coles_grid(3.0, 0.5)
        grid_weak = dixon_coles_grid(0.5, 3.0)
        hw_strong, _, aw_strong = wdl_from_grid(grid_strong)
        hw_weak, _, aw_weak = wdl_from_grid(grid_weak)
        assert hw_strong > aw_strong
        assert aw_weak > hw_weak


# ---------------------------------------------------------------------------
# wdl_from_grid
# ---------------------------------------------------------------------------

class TestWdlFromGrid:
    def test_sums_to_one(self):
        grid = dixon_coles_grid(1.6, 1.0)
        hw, d, aw = wdl_from_grid(grid)
        assert abs(hw + d + aw - 1.0) < 1e-12

    def test_non_negative(self):
        grid = dixon_coles_grid(1.6, 1.0)
        hw, d, aw = wdl_from_grid(grid)
        assert hw >= 0 and d >= 0 and aw >= 0

    def test_matches_brute_force(self):
        """wdl_from_grid must match manually summed triangles."""
        grid = dixon_coles_grid(1.5, 1.2, rho=-0.03)
        n = grid.shape[0]
        brute_hw = sum(
            grid[i, j] for i in range(n) for j in range(n) if i > j
        )
        brute_draw = sum(grid[i, i] for i in range(n))
        brute_aw = sum(
            grid[i, j] for i in range(n) for j in range(n) if i < j
        )
        hw, d, aw = wdl_from_grid(grid)
        assert abs(hw - brute_hw) < 1e-12
        assert abs(d - brute_draw) < 1e-12
        assert abs(aw - brute_aw) < 1e-12

    def test_symmetric_lambda_gives_approx_equal_hw_aw(self):
        """Equal lambdas should give approximately equal home and away win probabilities."""
        grid = dixon_coles_grid(1.5, 1.5, rho=0.0)
        hw, d, aw = wdl_from_grid(grid)
        assert abs(hw - aw) < 1e-10

    def test_symmetric_lambda_near_equal_with_rho(self):
        """With rho ≠ 0 and equal lambdas, home/away should still be within 1%."""
        grid = dixon_coles_grid(1.5, 1.5, rho=-0.05)
        hw, d, aw = wdl_from_grid(grid)
        assert abs(hw - aw) < 0.01


# ---------------------------------------------------------------------------
# top_scorelines
# ---------------------------------------------------------------------------

class TestTopScorelines:
    def test_returns_n_items(self):
        grid = dixon_coles_grid(1.6, 1.0)
        results = top_scorelines(grid, n=6)
        assert len(results) == 6

    def test_sorted_descending(self):
        grid = dixon_coles_grid(1.6, 1.0)
        results = top_scorelines(grid, n=6)
        probs = [p for _, _, p in results]
        assert probs == sorted(probs, reverse=True)

    def test_correct_indices(self):
        """Each returned (i, j, p) should match grid[i, j]."""
        grid = dixon_coles_grid(1.6, 1.0)
        results = top_scorelines(grid, n=6)
        for i, j, p in results:
            assert abs(grid[i, j] - p) < 1e-12

    def test_top_1_is_max(self):
        grid = dixon_coles_grid(1.6, 1.0)
        results = top_scorelines(grid, n=1)
        assert len(results) == 1
        i, j, p = results[0]
        assert abs(p - grid.max()) < 1e-12

    def test_n_larger_than_grid_clamped(self):
        """n > grid.size should not raise; just return all cells."""
        grid = dixon_coles_grid(1.0, 1.0, max_goals=2)  # 3x3 = 9 cells
        results = top_scorelines(grid, n=100)
        assert len(results) == 9

    def test_unique_indices(self):
        grid = dixon_coles_grid(1.6, 1.0)
        results = top_scorelines(grid, n=10)
        indices = [(i, j) for i, j, _ in results]
        assert len(set(indices)) == len(indices)

    def test_probs_positive(self):
        grid = dixon_coles_grid(1.6, 1.0)
        results = top_scorelines(grid, n=6)
        for _, _, p in results:
            assert p > 0.0
