"""Exact C++17 vs pure-Python parity tests for Lost-Sales DP and CRN simulator."""

import numpy as np
import pytest

from lostsales import backend
from lostsales.policies import make_demand_pmf, sample_demand


@pytest.mark.skipif(not backend.CPP_AVAILABLE, reason="C++17 core not built")
def test_exact_dp_parity():
    pmf = make_demand_pmf(mean=3.5, overdisp=1.0, max_d=14)
    for L in (1, 2):
        rc = backend.solve_exact_dp(L, 14, 10, pmf, h_cost=1.0, p_cost=9.0, max_iters=150, tol=1e-6, force_ref=False)
        rp = backend.solve_exact_dp(L, 14, 10, pmf, h_cost=1.0, p_cost=9.0, max_iters=150, tol=1e-6, force_ref=True)
        assert rc["avg_cost"] == pytest.approx(rp["avg_cost"], rel=1e-10, abs=1e-10)
        assert np.array_equal(rc["policy"], rp["policy"])


@pytest.mark.skipif(not backend.CPP_AVAILABLE, reason="C++17 core not built")
@pytest.mark.parametrize("mode", [0, 1, 2, 3, 4])
def test_eval_policy_crn_parity(mode):
    dem = sample_demand(3000, mean=4.0, overdisp=1.5, seed=33)
    w = np.array([1.0, 0.8, 0.6], dtype=np.float64)
    rc = backend.eval_policy_crn(dem, 3, 1.0, 9.0, mode=mode, param_s=15.0, param_r=5.0, affine_w=w, exp_premium=2.0, fixed_dual_cost=0.3, force_ref=False)
    rp = backend.eval_policy_crn(dem, 3, 1.0, 9.0, mode=mode, param_s=15.0, param_r=5.0, affine_w=w, exp_premium=2.0, fixed_dual_cost=0.3, force_ref=True)
    assert rc["avg_cost"] == pytest.approx(rp["avg_cost"], rel=1e-12, abs=1e-12)
    assert rc["fill_rate"] == pytest.approx(rp["fill_rate"], rel=1e-12, abs=1e-12)
