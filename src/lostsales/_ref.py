"""Pure-Python reference mirror for exact parity testing & C++17 speedup benchmarks."""

from __future__ import annotations

import numpy as np


def _sidx(L: int, max_q: int, i: int, q1: int, q2: int) -> int:
    nq = max_q + 1
    if L == 1:
        return i
    if L == 2:
        return i * nq + q1
    return (i * nq + q1) * nq + q2


def solve_exact_dp(
    lead_time: int, max_i: int, max_q: int, dem_pmf: np.ndarray,
    h_cost: float, p_cost: float, max_iters: int, tol: float,
) -> dict:
    ni, nq = max_i + 1, max_q + 1
    d_len = dem_pmf.size
    ds = np.arange(d_len, dtype=np.float64)
    imm = np.array([
        float(np.sum(dem_pmf * np.where(i >= ds, h_cost * (i - ds), p_cost * (ds - i))))
        for i in range(ni)
    ])
    p_zero = np.array([float(np.sum(dem_pmf[i:])) for i in range(ni)])
    n_states = ni if lead_time == 1 else (ni * nq if lead_time == 2 else ni * nq * nq)
    v = np.zeros(n_states, dtype=np.float64)
    v_new = np.zeros(n_states, dtype=np.float64)
    pol = np.zeros(n_states, dtype=np.int32)
    avg_c = 0.0
    it_used = 0
    for it in range(max_iters):
        it_used = it + 1
        if lead_time == 1:
            for i in range(ni):
                best, ba = float("inf"), 0
                for a in range(nq):
                    ev = p_zero[i] * v[min(max_i, a)]
                    for d in range(min(i, d_len)):
                        ev += dem_pmf[d] * v[min(max_i, (i - d) + a)]
                    if imm[i] + ev < best:
                        best, ba = imm[i] + ev, a
                v_new[i], pol[i] = best, ba
        elif lead_time == 2:
            for i in range(ni):
                for q1 in range(nq):
                    i0 = min(max_i, q1)
                    best, ba = float("inf"), 0
                    for a in range(nq):
                        ev = p_zero[i] * v[i0 * nq + a]
                        for d in range(min(i, d_len)):
                            ev += dem_pmf[d] * v[min(max_i, (i - d) + q1) * nq + a]
                        if imm[i] + ev < best:
                            best, ba = imm[i] + ev, a
                    idx = i * nq + q1
                    v_new[idx], pol[idx] = best, ba
        else:
            for i in range(ni):
                for q1 in range(nq):
                    i0 = min(max_i, q1)
                    for q2 in range(nq):
                        best, ba = float("inf"), 0
                        for a in range(nq):
                            ev = p_zero[i] * v[(i0 * nq + q2) * nq + a]
                            for d in range(min(i, d_len)):
                                ev += dem_pmf[d] * v[(min(max_i, (i - d) + q1) * nq + q2) * nq + a]
                            if imm[i] + ev < best:
                                best, ba = imm[i] + ev, a
                        idx = (i * nq + q1) * nq + q2
                        v_new[idx], pol[idx] = best, ba
        diff = v_new - v
        dmin, dmax = float(np.min(diff)), float(np.max(diff))
        avg_c = 0.5 * (dmin + dmax)
        v = v_new - v_new[0]
        if (dmax - dmin) < tol:
            break
    return {"avg_cost": avg_c, "iters": it_used, "policy": pol, "n_states": n_states}


def eval_policy_crn(
    dem: np.ndarray, lead_time: int, h_cost: float, p_cost: float, mode: int,
    param_s: float, param_r: float, affine_w: np.ndarray | None,
    exp_premium: float, fixed_dual_cost: float, burn_in: int,
    max_i: int, max_q: int, dp_policy: np.ndarray | None,
) -> dict:
    n_p = dem.size
    pipe = [0] * max(0, lead_time - 1)
    on_hand = int(max(0.0, round(param_s / lead_time)))
    if mode == 5:
        on_hand = min(max_i, max(0, max_i // 2))
    th = tl = te = td = ts = 0.0
    so = 0
    for t in range(n_p):
        ip = on_hand + sum(pipe)
        oslow = ofast = 0
        if mode == 0:
            oslow = max(0, int(round(param_s)) - ip)
        elif mode == 1:
            oslow = min(int(round(param_r)), max(0, int(round(param_s)) - ip))
        elif mode == 2:
            oslow = max(0, int(round(param_r)))
        elif mode == 3:
            w0 = float(affine_w[0]) if affine_w is not None else 1.0
            wt = w0 * on_hand + sum((float(affine_w[k + 1]) if affine_w is not None else 1.0) * pipe[k] for k in range(len(pipe)))
            oslow = max(0, int(round(param_s - wt)))
        elif mode == 4:
            oslow = max(0, int(round(param_r)))
            ofast = max(0, int(round(param_s)) - on_hand)
        elif mode == 5 and dp_policy is not None:
            ic = min(max_i, max(0, on_hand))
            q1 = min(max_q, max(0, pipe[0])) if lead_time >= 2 else 0
            q2 = min(max_q, max(0, pipe[1])) if lead_time >= 3 else 0
            oslow = int(dp_policy[_sidx(lead_time, max_q, ic, q1, q2)])
        d = int(dem[t])
        sales = min(on_hand, d)
        lost = d - sales
        left = on_hand - sales
        if t >= burn_in:
            th += h_cost * left
            tl += p_cost * lost
            if mode == 4:
                te += exp_premium * ofast + fixed_dual_cost
            td += d
            ts += sales
            if lost > 0:
                so += 1
        if lead_time == 1:
            on_hand = left + oslow + ofast
        else:
            arr = pipe[0]
            pipe[:-1] = pipe[1:]
            pipe[-1] = oslow
            on_hand = left + arr + ofast
    ev = n_p - burn_in
    return {
        "avg_cost": (th + tl + te) / ev, "hold_cost": th / ev,
        "lost_cost": tl / ev, "exp_cost": te / ev,
        "fill_rate": ts / td if td > 0 else 1.0, "stockout_prob": so / ev,
    }
