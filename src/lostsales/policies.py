"""Demand distributions & CRN policy parameter optimizers (BS, CBS, COP, Affine, Dual-Sourcing TBS)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import nbinom, poisson

from . import backend


def make_demand_pmf(mean: float, overdisp: float = 1.0, max_d: int = 35) -> np.ndarray:
    """Discrete Poisson (overdisp<=1) or Negative Binomial (Var/Mean=overdisp) PMF."""
    k = np.arange(max_d + 1)
    if overdisp <= 1.0 + 1e-9:
        pmf = poisson.pmf(k, mu=mean)
    else:
        p = 1.0 / overdisp
        r = mean * p / (1.0 - p)
        pmf = nbinom.pmf(k, n=r, p=p)
    pmf[-1] += max(0.0, 1.0 - float(np.sum(pmf)))
    return np.ascontiguousarray(pmf, dtype=np.float64)


def sample_demand(n_periods: int, mean: float, overdisp: float = 1.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if overdisp <= 1.0 + 1e-9:
        return rng.poisson(mean, size=n_periods).astype(np.int32)
    p = 1.0 / overdisp
    r = mean * p / (1.0 - p)
    lam = rng.gamma(shape=r, scale=(1.0 - p) / p, size=n_periods)
    return rng.poisson(lam).astype(np.int32)


def optimize_base_stock(dem: np.ndarray, lead_time: int, h: float, p: float, mean_d: float) -> tuple[float, dict]:
    s_lo = max(1, int(mean_d * (lead_time * 0.6)))
    s_hi = int(mean_d * (lead_time + 3.5)) + 10
    best_s, best_m = float(s_lo), None
    for s in range(s_lo, s_hi + 1):
        m = backend.eval_policy_crn(dem, lead_time, h, p, mode=backend.MODE_BS, param_s=float(s))
        if best_m is None or m["avg_cost"] < best_m["avg_cost"]:
            best_s, best_m = float(s), m
    return best_s, best_m


def optimize_cop(dem: np.ndarray, lead_time: int, h: float, p: float, mean_d: float) -> tuple[float, dict]:
    r_lo = max(1, int(mean_d * 0.7))
    r_hi = int(mean_d * 2.2) + 4
    best_r, best_m = float(r_lo), None
    for r in range(r_lo, r_hi + 1):
        m = backend.eval_policy_crn(dem, lead_time, h, p, mode=backend.MODE_COP, param_s=float(r * lead_time), param_r=float(r))
        if best_m is None or m["avg_cost"] < best_m["avg_cost"]:
            best_r, best_m = float(r), m
    return best_r, best_m


def optimize_cbs(dem: np.ndarray, lead_time: int, h: float, p: float, mean_d: float) -> tuple[float, float, dict]:
    """Optimize 2-parameter Capped Base-Stock (S, r) (Xin 2021) via exact discrete grid search."""
    s_lo = max(2, int(mean_d * (lead_time * 0.8)))
    s_hi = int(mean_d * (lead_time + 3.5)) + 12
    r_lo = max(1, int(mean_d * 0.9))
    r_hi = int(mean_d * 2.4) + 6
    best_sr, best_m = (float(s_lo), float(r_hi)), None
    for r in range(r_lo, r_hi + 1):
        for s in range(s_lo, s_hi + 1):
            m = backend.eval_policy_crn(dem, lead_time, h, p, mode=backend.MODE_CBS, param_s=float(s), param_r=float(r))
            if best_m is None or m["avg_cost"] < best_m["avg_cost"]:
                best_sr, best_m = (float(s), float(r)), m
    return best_sr[0], best_sr[1], best_m


def optimize_affine(dem: np.ndarray, lead_time: int, h: float, p: float, mean_d: float) -> tuple[float, np.ndarray, dict]:
    """Optimize Decaying-Pipeline Linear Affine policy: order = max(0, round(c0 - sum_k w_k x_k))."""
    s_bs, _ = optimize_base_stock(dem, lead_time, h, p, mean_d)
    best_val = float("inf")
    best_par = (s_bs, np.ones(lead_time, dtype=np.float64))
    best_m = None
    # Exponentially decaying pipeline weights w_k = gamma^k (Zipkin 2008 / Huh-Janakiraman)
    for gamma in np.linspace(0.45, 1.0, 12):
        w = np.array([gamma**k for k in range(lead_time)], dtype=np.float64)
        c_center = mean_d * float(np.sum(w)) + mean_d * 1.2
        for c0 in np.linspace(max(1.0, c_center - 2.5 * mean_d), c_center + 3.0 * mean_d, 25):
            m = backend.eval_policy_crn(dem, lead_time, h, p, mode=backend.MODE_AFFINE, param_s=float(c0), affine_w=w)
            if m["avg_cost"] < best_val:
                best_val = m["avg_cost"]
                best_par = (float(c0), w)
                best_m = m
    return best_par[0], best_par[1], best_m


def optimize_tbs_dual_sourcing(
    dem: np.ndarray, lead_time: int, h: float, p: float, mean_d: float,
    exp_premium: float = 2.0, fixed_dual_cost: float = 0.0,
) -> tuple[float, float, dict]:
    """Optimize Tailored Base-Surge (TBS) dual-sourcing (slow regular r, fast expedited base-stock S)."""
    r_lo = 0
    r_hi = int(mean_d * 1.6) + 3
    s_lo = 0
    s_hi = int(mean_d * 2.8) + 6
    best_sr, best_m = (float(s_lo), float(r_lo)), None
    for r in range(r_lo, r_hi + 1):
        for s in range(s_lo, s_hi + 1):
            m = backend.eval_policy_crn(
                dem, lead_time, h, p, mode=backend.MODE_TBS,
                param_s=float(s), param_r=float(r),
                exp_premium=exp_premium, fixed_dual_cost=fixed_dual_cost,
            )
            if best_m is None or m["avg_cost"] < best_m["avg_cost"]:
                best_sr, best_m = (float(s), float(r)), m
    return best_sr[0], best_sr[1], best_m
