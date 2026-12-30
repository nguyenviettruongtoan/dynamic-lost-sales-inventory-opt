"""Mathematical ground-truth tests: Exact Bellman DP vs CRN rollout, CBS dominance, censored MLE."""

import numpy as np
import pytest

from lostsales import backend
from lostsales.censored import censored_poisson_mle, generate_censored_sales_history, kaplan_meier_mean_and_pmf
from lostsales.policies import make_demand_pmf, optimize_base_stock, optimize_cbs, sample_demand


def test_exact_dp_matches_crn_simulation_ground_truth():
    for L in (1, 2, 3):
        pmf = make_demand_pmf(mean=4.0, overdisp=1.0, max_d=16)
        max_i, max_q = 20, 12
        dp = backend.solve_exact_dp(L, max_i, max_q, pmf, h_cost=1.0, p_cost=9.0, max_iters=350, tol=1e-6)
        dem = sample_demand(30000, mean=4.0, overdisp=1.0, seed=10 + L)
        sim = backend.eval_policy_crn(
            dem, L, h_cost=1.0, p_cost=9.0, mode=backend.MODE_DP,
            max_i=max_i, max_q=max_q, dp_policy=dp["policy"], burn_in=500,
        )
        assert abs(sim["avg_cost"] - dp["avg_cost"]) / dp["avg_cost"] < 0.02


def test_cbs_beats_base_stock_at_positive_lead_time():
    dem = sample_demand(25000, mean=4.0, overdisp=1.0, seed=21)
    _, m_bs = optimize_base_stock(dem, lead_time=3, h=1.0, p=9.0, mean_d=4.0)
    _, _, m_cbs = optimize_cbs(dem, lead_time=3, h=1.0, p=9.0, mean_d=4.0)
    assert m_cbs["avg_cost"] < m_bs["avg_cost"]


def test_censored_mle_and_km_beat_naive_uncensored_mean():
    sales, cen, _ = generate_censored_sales_history(3000, mean_d=5.0, overdisp=1.0, stock_cap_mean=4.5, seed=7)
    assert float(np.mean(cen)) > 0.20
    naive_mean = float(np.mean(sales))
    km_mean, _ = kaplan_meier_mean_and_pmf(sales, cen, max_d=30)
    mle_mean = censored_poisson_mle(sales, cen)
    assert abs(mle_mean - 5.0) < abs(naive_mean - 5.0) * 0.35
    assert abs(km_mean - 5.0) < abs(naive_mean - 5.0) * 0.50
