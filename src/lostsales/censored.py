"""Censored-demand estimation (Kaplan-Meier, Censored Poisson/NegBin MLE) & PyTorch Neural Policy."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import poisson


def generate_censored_sales_history(
    n_obs: int, mean_d: float, overdisp: float, stock_cap_mean: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate historical sales Y_t = min(D_t, I_t) with stockout censoring indicator delta_t = (D_t >= I_t)."""
    rng = np.random.default_rng(seed)
    if overdisp <= 1.0 + 1e-9:
        true_d = rng.poisson(mean_d, size=n_obs)
    else:
        p = 1.0 / overdisp
        r = mean_d * p / (1.0 - p)
        true_d = rng.poisson(rng.gamma(r, (1.0 - p) / p, size=n_obs))
    # Historical stock availability fluctuates around a tight shelf level (creating ~25-35% stockout censoring!)
    avail = np.maximum(1, rng.poisson(stock_cap_mean, size=n_obs))
    censored = true_d >= avail
    sales = np.minimum(true_d, avail)
    return sales.astype(np.int32), censored.astype(bool), true_d.astype(np.int32)


def kaplan_meier_mean_and_pmf(sales: np.ndarray, censored: np.ndarray, max_d: int = 35) -> tuple[float, np.ndarray]:
    """Nonparametric discrete Kaplan-Meier survival estimator (Huh et al. 2011) for stockout-censored demand.
    Since stockout censoring occurs when D >= I (Y = min(D, I)), an observation is at risk for observing
    an uncensored demand equal to d iff I > d and D >= d, i.e., (Y > d) or (Y == d and uncensored).
    """
    y = np.asarray(sales, dtype=np.int32)
    c = np.asarray(censored, dtype=bool)
    sf = np.ones(max_d + 2, dtype=np.float64)
    surv = 1.0
    last_active = 0
    for d in range(max_d + 1):
        at_risk = int(np.sum((y > d) | ((y == d) & (~c))))
        events = int(np.sum((y == d) & (~c)))
        if at_risk > 0:
            last_active = d
            if events > 0:
                surv *= (1.0 - events / at_risk)
        sf[d + 1] = surv
    pmf = np.maximum(0.0, sf[:-1] - sf[1:])
    # Efron tail completion: place any remaining survival mass at the largest observed support point
    tail = max(0.0, 1.0 - float(np.sum(pmf)))
    tail_idx = min(max_d, max(last_active, int(np.max(y)) if y.size > 0 else 0))
    pmf[tail_idx] += tail
    pmf /= max(1e-12, float(np.sum(pmf)))
    est_mean = float(np.dot(np.arange(max_d + 1), pmf))
    return est_mean, pmf


def censored_poisson_mle(sales: np.ndarray, censored: np.ndarray) -> float:
    """Exact right-censored Poisson MLE maximizing sum_unc log P(D=y) + sum_cen log P(D>=y)."""
    y_u = sales[~censored]
    y_c = sales[censored]

    def nll(lam: float) -> float:
        ll = 0.0
        if y_u.size > 0:
            ll += float(np.sum(poisson.logpmf(y_u, mu=lam)))
        if y_c.size > 0:
            # P(D >= y_c) = 1 - CDF(y_c - 1)
            probs = np.clip(1.0 - poisson.cdf(y_c - 1, mu=lam), 1e-12, 1.0)
            ll += float(np.sum(np.log(probs)))
        return -ll

    res = minimize_scalar(nll, bounds=(0.5, 40.0), method="bounded")
    return float(res.x)


def train_torch_neural_pipeline_policy(
    lead_time: int,
    h_cost: float,
    p_cost: float,
    dem_train: np.ndarray,
    epochs: int = 120,
    lr: float = 2e-2,
    seed: int = 0,
) -> dict:
    """Differentiable PyTorch neural ordering policy mapping (on_hand, pipeline_1..L-1) -> order a_t,
    trained end-to-end by smooth backpropagation through T-step lost-sales inventory dynamics!
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    mean_d = float(np.mean(dem_train))
    scale = max(1.0, mean_d * 2.0)

    model = nn.Sequential(
        nn.Linear(lead_time, 24),
        nn.Tanh(),
        nn.Linear(24, 16),
        nn.Tanh(),
        nn.Linear(16, 1),
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # Slice training demand into episodes of length 80 for truncated BPTT
    ep_len = 64
    n_eps = min(64, max(8, dem_train.size // ep_len))
    eps = torch.tensor(dem_train[: n_eps * ep_len].reshape(n_eps, ep_len), dtype=torch.float32)

    for _ in range(epochs):
        opt.zero_grad()
        oh = torch.full((n_eps,), mean_d * 1.5, dtype=torch.float32)
        pipe = [torch.full((n_eps,), mean_d, dtype=torch.float32) for _ in range(max(0, lead_time - 1))]
        tot_cost = torch.zeros(n_eps, dtype=torch.float32)
        for t in range(ep_len):
            state = torch.stack([oh / scale] + [q / scale for q in pipe], dim=-1)
            order = (mean_d * 3.0) * torch.sigmoid(model(state).squeeze(-1))
            d = eps[:, t]
            left = torch.relu(oh - d)
            lost = torch.relu(d - oh)
            if t >= 16:
                tot_cost = tot_cost + float(h_cost) * left + float(p_cost) * lost
            if lead_time == 1:
                oh = left + order
            else:
                oh = left + pipe[0]
                pipe = pipe[1:] + [order]
        loss = (tot_cost / (ep_len - 16)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

    model.eval()

    def eval_on_stream(dem_test: np.ndarray, burn_in: int = 200) -> float:
        oh_v = float(mean_d * 1.5)
        pipe_v = [float(mean_d)] * max(0, lead_time - 1)
        tot = 0.0
        with torch.no_grad():
            for t, d in enumerate(dem_test):
                st = torch.tensor([[oh_v / scale] + [q / scale for q in pipe_v]], dtype=torch.float32)
                ord_v = float(round((mean_d * 3.0) * float(torch.sigmoid(model(st)).item())))
                sales = min(oh_v, float(d))
                left = oh_v - sales
                lost = float(d) - sales
                if t >= burn_in:
                    tot += h_cost * left + p_cost * lost
                if lead_time == 1:
                    oh_v = left + ord_v
                else:
                    oh_v = left + pipe_v[0]
                    pipe_v = pipe_v[1:] + [ord_v]
        return tot / (dem_test.size - burn_in)

    return {"eval_on_stream": eval_on_stream}
