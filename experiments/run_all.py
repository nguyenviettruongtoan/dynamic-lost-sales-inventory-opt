"""Full & --quick reproducible benchmark suite for dynamic-lost-sales-inventory-opt."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from lostsales import CPP_AVAILABLE, active_backend, backend
from lostsales.censored import (
    censored_poisson_mle,
    generate_censored_sales_history,
    kaplan_meier_mean_and_pmf,
    train_torch_neural_pipeline_policy,
)
from lostsales.policies import (
    make_demand_pmf,
    optimize_affine,
    optimize_base_stock,
    optimize_cbs,
    optimize_cop,
    optimize_tbs_dual_sourcing,
    sample_demand,
)
from lostsales.stats import mean_ci95


def run_exp1_exact_dp_benchmark(out_dir: Path, n_seeds: int, n_periods: int) -> dict:
    print("[Exp 1] Exact Bellman DP ground-truth benchmark (Zipkin 2008) for L = 1, 2, 3...")
    mean_d, h, p = 4.0, 1.0, 9.0
    pmf = make_demand_pmf(mean=mean_d, overdisp=1.0, max_d=18)
    max_i, max_q = 22, 12

    rows = []
    for L in [1, 2, 3]:
        t0 = time.perf_counter()
        dp = backend.solve_exact_dp(L, max_i, max_q, pmf, h_cost=h, p_cost=p, max_iters=350, tol=1e-6)
        dp_ms = (time.perf_counter() - t0) * 1000.0
        j_star = dp["avg_cost"]

        # Calibrate heuristic policies on independent training stream (zero leakage!)
        cal_dem = sample_demand(max(25000, n_periods), mean=mean_d, overdisp=1.0, seed=100 + L)
        s_bs, _ = optimize_base_stock(cal_dem, L, h, p, mean_d)
        r_cop, _ = optimize_cop(cal_dem, L, h, p, mean_d)
        s_cbs, r_cbs, _ = optimize_cbs(cal_dem, L, h, p, mean_d)
        c0_af, w_af, _ = optimize_affine(cal_dem, L, h, p, mean_d)

        specs = [
            ("Exact DP-OPT", backend.MODE_DP, 0.0, 0.0, None),
            ("Capped Base-Stock (CBS)", backend.MODE_CBS, s_cbs, r_cbs, None),
            ("Decaying-Pipeline Affine", backend.MODE_AFFINE, c0_af, 0.0, w_af),
            ("Base-Stock (BS)", backend.MODE_BS, s_bs, 0.0, None),
            ("Constant-Order (COP)", backend.MODE_COP, r_cop * L, r_cop, None),
        ]
        for pname, mode, ps, pr, aw in specs:
            costs, fills, gaps = [], [], []
            for s in range(n_seeds):
                dem = sample_demand(n_periods, mean=mean_d, overdisp=1.0, seed=1000 + 50 * L + s)
                m = backend.eval_policy_crn(
                    dem, L, h, p, mode=mode, param_s=ps, param_r=pr, affine_w=aw,
                    burn_in=400, max_i=max_i, max_q=max_q, dp_policy=dp["policy"] if mode == backend.MODE_DP else None,
                )
                costs.append(m["avg_cost"])
                fills.append(m["fill_rate"])
                gaps.append(100.0 * (m["avg_cost"] - j_star) / j_star)
            rows.append({
                "lead_time": L, "policy": pname, "exact_dp_cost": j_star, "dp_states": dp["n_states"], "dp_ms": dp_ms,
                "avg_cost_mean": mean_ci95(costs)[0], "avg_cost_ci95": mean_ci95(costs)[1],
                "opt_gap_pct_mean": mean_ci95(gaps)[0], "opt_gap_pct_ci95": mean_ci95(gaps)[1],
                "fill_rate_mean": mean_ci95(fills)[0],
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "exact_dp_benchmark.csv", index=False)
    cbs_l3 = df[(df["lead_time"] == 3) & (df["policy"] == "Capped Base-Stock (CBS)")].iloc[0]
    bs_l3 = df[(df["lead_time"] == 3) & (df["policy"] == "Base-Stock (BS)")].iloc[0]
    return {"cbs_l3_gap_pct": float(cbs_l3["opt_gap_pct_mean"]), "bs_l3_gap_pct": float(bs_l3["opt_gap_pct_mean"])}


def run_exp2_leadtime_sweep(out_dir: Path, n_seeds: int, n_periods: int) -> dict:
    print("[Exp 2] Long lead-time crossover (L = 1..8): Base-Stock degradation vs COP & CBS...")
    mean_d, h, p = 4.0, 1.0, 9.0
    rows = []
    for L in [1, 2, 3, 4, 6, 8]:
        cal_dem = sample_demand(max(25000, n_periods), mean=mean_d, overdisp=1.0, seed=200 + L)
        s_bs, _ = optimize_base_stock(cal_dem, L, h, p, mean_d)
        r_cop, _ = optimize_cop(cal_dem, L, h, p, mean_d)
        s_cbs, r_cbs, _ = optimize_cbs(cal_dem, L, h, p, mean_d)
        c0_af, w_af, _ = optimize_affine(cal_dem, L, h, p, mean_d)
        for pname, mode, ps, pr, aw in [
            ("Base-Stock (BS)", backend.MODE_BS, s_bs, 0.0, None),
            ("Constant-Order (COP)", backend.MODE_COP, r_cop * L, r_cop, None),
            ("Capped Base-Stock (CBS)", backend.MODE_CBS, s_cbs, r_cbs, None),
            ("Decaying-Pipeline Affine", backend.MODE_AFFINE, c0_af, 0.0, w_af),
        ]:
            costs = []
            for s in range(n_seeds):
                dem = sample_demand(n_periods, mean=mean_d, overdisp=1.0, seed=2000 + 50 * L + s)
                m = backend.eval_policy_crn(dem, L, h, p, mode=mode, param_s=ps, param_r=pr, affine_w=aw, burn_in=400)
                costs.append(m["avg_cost"])
            rows.append({
                "lead_time": L, "policy": pname,
                "avg_cost_mean": mean_ci95(costs)[0], "avg_cost_ci95": mean_ci95(costs)[1],
            })
    pd.DataFrame(rows).to_csv(out_dir / "leadtime_sweep.csv", index=False)
    return {"lead_times": [1, 2, 3, 4, 6, 8]}


def run_exp3_censored_death_spiral(out_dir: Path, n_seeds: int, n_periods: int) -> dict:
    print("[Exp 3] Censored-demand stockout death spiral: Naive vs Kaplan-Meier vs Censored MLE vs DRO...")
    true_mean, L, h, p = 5.0, 3, 1.0, 9.0
    # Oracle CBS on true demand
    cal_true = sample_demand(25000, mean=true_mean, overdisp=1.0, seed=300)
    s_or, r_or, _ = optimize_cbs(cal_true, L, h, p, true_mean)
    test_dem = sample_demand(n_periods, mean=true_mean, overdisp=1.0, seed=301)
    or_cost = backend.eval_policy_crn(test_dem, L, h, p, mode=backend.MODE_CBS, param_s=s_or, param_r=r_or, burn_in=400)["avg_cost"]

    rows = []
    for cap_m, cen_lbl in [(3.5, "Heavy Censoring (~55%)"), (4.5, "Moderate Censoring (~38%)"), (6.0, "Mild Censoring (~18%)")]:
        for method in ["Naive Uncensored Plug-in", "Kaplan-Meier Nonparametric", "Right-Censored Poisson MLE", "Bootstrap Robust-DRO CBS", "Oracle True Demand"]:
            ests, costs, regs, fills = [], [], [], []
            for s in range(n_seeds):
                sales, cen, _ = generate_censored_sales_history(300, true_mean, 1.0, cap_m, seed=3100 + s)
                if method == "Naive Uncensored Plug-in":
                    est_m = max(0.5, float(np.mean(sales)))
                    sim_d = sample_demand(10000, mean=est_m, overdisp=1.0, seed=3200 + s)
                    s_h, r_h, _ = optimize_cbs(sim_d, L, h, p, est_m)
                elif method == "Kaplan-Meier Nonparametric":
                    est_m, km_pmf = kaplan_meier_mean_and_pmf(sales, cen, max_d=25)
                    rng = np.random.default_rng(3300 + s)
                    sim_d = rng.choice(km_pmf.size, size=10000, p=km_pmf).astype(np.int32)
                    s_h, r_h, _ = optimize_cbs(sim_d, L, h, p, max(1.0, est_m))
                elif method == "Right-Censored Poisson MLE":
                    est_m = censored_poisson_mle(sales, cen)
                    sim_d = sample_demand(10000, mean=est_m, overdisp=1.0, seed=3400 + s)
                    s_h, r_h, _ = optimize_cbs(sim_d, L, h, p, est_m)
                elif method == "Bootstrap Robust-DRO CBS":
                    # 90% upper confidence bound on censored MLE (protects against asymmetric lost-sales penalty p=9 >> h=1!)
                    rng = np.random.default_rng(3500 + s)
                    boots = []
                    for _ in range(15):
                        idx = rng.integers(0, sales.size, size=sales.size)
                        boots.append(censored_poisson_mle(sales[idx], cen[idx]))
                    est_m = float(np.quantile(boots, 0.90))
                    sim_d = sample_demand(10000, mean=est_m, overdisp=1.0, seed=3550 + s)
                    s_h, r_h, _ = optimize_cbs(sim_d, L, h, p, est_m)
                else:
                    est_m, s_h, r_h = true_mean, s_or, r_or

                m = backend.eval_policy_crn(test_dem, L, h, p, mode=backend.MODE_CBS, param_s=s_h, param_r=r_h, burn_in=400)
                ests.append(est_m)
                costs.append(m["avg_cost"])
                regs.append(100.0 * (m["avg_cost"] - or_cost) / or_cost)
                fills.append(m["fill_rate"])
            rows.append({
                "censoring_regime": cen_lbl, "stock_cap_mean": cap_m, "method": method, "true_mean": true_mean,
                "est_mean": mean_ci95(ests)[0], "est_bias": mean_ci95(ests)[0] - true_mean,
                "avg_cost_mean": mean_ci95(costs)[0], "avg_cost_ci95": mean_ci95(costs)[1],
                "regret_pct_mean": mean_ci95(regs)[0], "regret_pct_ci95": mean_ci95(regs)[1],
                "fill_rate_mean": mean_ci95(fills)[0],
            })
    pd.DataFrame(rows).to_csv(out_dir / "censored_death_spiral.csv", index=False)
    return {"oracle_cost": float(or_cost)}


def run_exp4_dual_sourcing_tbs(out_dir: Path, n_seeds: int, n_periods: int) -> dict:
    print("[Exp 4] Dual-Sourcing Tailored Base-Surge (TBS) vs Single-Sourcing CBS across volatility & premium...")
    mean_d, L, h, p, fixed_dual = 4.0, 5, 1.0, 9.0, 0.45
    rows = []
    for od, od_lbl in [(1.0, "Poisson (Var/Mean=1.0)"), (3.0, "High-Vol NegBin (Var/Mean=3.0)")]:
        cal_d = sample_demand(20000, mean=mean_d, overdisp=od, seed=400 + int(od * 10))
        s_cbs, r_cbs, _ = optimize_cbs(cal_d, L, h, p, mean_d)
        for exp_prem in [1.0, 2.5, 4.5, 6.5]:
            s_tbs, r_tbs, _ = optimize_tbs_dual_sourcing(cal_d, L, h, p, mean_d, exp_premium=exp_prem, fixed_dual_cost=fixed_dual)
            c_cbs, c_tbs = [], []
            for s in range(n_seeds):
                dem = sample_demand(n_periods, mean=mean_d, overdisp=od, seed=4100 + s)
                c_cbs.append(backend.eval_policy_crn(dem, L, h, p, mode=backend.MODE_CBS, param_s=s_cbs, param_r=r_cbs, burn_in=400)["avg_cost"])
                c_tbs.append(backend.eval_policy_crn(dem, L, h, p, mode=backend.MODE_TBS, param_s=s_tbs, param_r=r_tbs, exp_premium=exp_prem, fixed_dual_cost=fixed_dual, burn_in=400)["avg_cost"])
            mu_c, hw_c, _ = mean_ci95(c_cbs)
            mu_t, hw_t, _ = mean_ci95(c_tbs)
            rows.append({
                "demand_regime": od_lbl, "overdisp": od, "exp_premium": exp_prem, "fixed_dual_cost": fixed_dual,
                "cbs_cost_mean": mu_c, "cbs_cost_ci95": hw_c,
                "tbs_cost_mean": mu_t, "tbs_cost_ci95": hw_t,
                "tbs_saving_pct": 100.0 * (mu_c - mu_t) / mu_c,
            })
    pd.DataFrame(rows).to_csv(out_dir / "dual_sourcing_tbs.csv", index=False)
    return {"regimes": 2}


def run_exp5_neural_and_cpp_benchmark(out_dir: Path, n_seeds: int) -> dict:
    print("[Exp 5] PyTorch Differentiable Pipeline Policy vs Exact DP & C++17 Throughput Benchmark...")
    mean_d, h, p = 4.0, 1.0, 9.0
    pmf = make_demand_pmf(mean=mean_d, overdisp=1.0, max_d=18)
    rows_nn = []
    for L in [1, 2, 3]:
        dp = backend.solve_exact_dp(L, 22, 12, pmf, h_cost=h, p_cost=p, max_iters=350, tol=1e-6)
        d_te = sample_demand(10000, mean=mean_d, overdisp=1.0, seed=500 + L)
        s_bs, _ = optimize_base_stock(d_te, L, h, p, mean_d)
        s_cbs, r_cbs, _ = optimize_cbs(d_te, L, h, p, mean_d)
        c_bs = backend.eval_policy_crn(d_te, L, h, p, mode=backend.MODE_BS, param_s=s_bs, burn_in=400)["avg_cost"]
        c_cbs = backend.eval_policy_crn(d_te, L, h, p, mode=backend.MODE_CBS, param_s=s_cbs, param_r=r_cbs, burn_in=400)["avg_cost"]
        nn_cs = []
        for s in range(min(n_seeds, 5)):
            d_tr = sample_demand(6000, mean=mean_d, overdisp=1.0, seed=5100 + 20 * L + s)
            nn = train_torch_neural_pipeline_policy(L, h, p, d_tr, epochs=110, lr=2e-2, seed=s)
            nn_cs.append(nn["eval_on_stream"](d_te, burn_in=400))
        mu_n, hw_n, _ = mean_ci95(nn_cs)
        rows_nn.append({
            "lead_time": L, "exact_dp": dp["avg_cost"], "cbs_cost": c_cbs, "bs_cost": c_bs,
            "neural_cost_mean": mu_n, "neural_cost_ci95": hw_n,
            "neural_gap_pct": 100.0 * (mu_n - dp["avg_cost"]) / dp["avg_cost"],
        })
    pd.DataFrame(rows_nn).to_csv(out_dir / "neural_vs_exact_dp.csv", index=False)

    # C++17 vs pure-Python benchmark
    rows_bm = []
    for L, mi, mq in [(2, 16, 10), (3, 14, 9)]:
        t0 = time.perf_counter()
        backend.solve_exact_dp(L, mi, mq, pmf, h_cost=h, p_cost=p, max_iters=60, tol=1e-6, force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.solve_exact_dp(L, mi, mq, pmf, h_cost=h, p_cost=p, max_iters=60, tol=1e-6, force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        n_st = (mi + 1) * ((mq + 1) ** (L - 1))
        rows_bm.append({"kernel": f"Exact Bellman DP (L={L})", "size": n_st, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    for n_t in [50000, 200000]:
        dem = sample_demand(n_t, mean=mean_d, overdisp=1.0, seed=77)
        t0 = time.perf_counter()
        backend.eval_policy_crn(dem, 4, h, p, mode=backend.MODE_CBS, param_s=20.0, param_r=5.0, force_ref=True)
        t_py = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        backend.eval_policy_crn(dem, 4, h, p, mode=backend.MODE_CBS, param_s=20.0, param_r=5.0, force_ref=False)
        t_cpp = (time.perf_counter() - t0) * 1000.0
        rows_bm.append({"kernel": "CRN Policy Rollout (L=4)", "size": n_t, "python_ms": t_py, "cpp_ms": t_cpp, "speedup": t_py / max(t_cpp, 1e-6)})

    pd.DataFrame(rows_bm).to_csv(out_dir / "cpp_benchmark.csv", index=False)
    return {"max_speedup": float(max(r["speedup"] for r in rows_bm)), "backend": active_backend()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()
    out_dir = Path(args.out) if args.out else (Path("reports/quick") if args.quick else Path("reports"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    n_seeds, n_periods = (3, 4000) if args.quick else (14, 15000)
    print(f"=== dynamic-lost-sales-inventory-opt | mode={'quick' if args.quick else 'full'} | backend={active_backend()} (CPP={CPP_AVAILABLE}) ===")
    s1 = run_exp1_exact_dp_benchmark(out_dir, n_seeds=n_seeds, n_periods=n_periods)
    s2 = run_exp2_leadtime_sweep(out_dir, n_seeds=n_seeds, n_periods=n_periods)
    s3 = run_exp3_censored_death_spiral(out_dir, n_seeds=min(n_seeds, 12), n_periods=n_periods)
    s4 = run_exp4_dual_sourcing_tbs(out_dir, n_seeds=min(n_seeds, 12), n_periods=n_periods)
    s5 = run_exp5_neural_and_cpp_benchmark(out_dir, n_seeds=n_seeds)

    elapsed = time.perf_counter() - t0
    meta = {
        "mode": "quick" if args.quick else "full",
        "backend": active_backend(),
        "cpp_available": CPP_AVAILABLE,
        "elapsed_seconds": round(elapsed, 2),
        "n_seeds": n_seeds,
        "n_periods": n_periods,
        "exp1": s1, "exp2": s2, "exp3": s3, "exp4": s4, "exp5": s5,
    }
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"=== Done in {elapsed:.1f}s -> {out_dir} ===")


if __name__ == "__main__":
    main()
