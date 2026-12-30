#pragma once

#include <cstdint>

#if defined(_WIN32)
  #define LS_API extern "C" __declspec(dllexport)
#else
  #define LS_API extern "C" __attribute__((visibility("default")))
#endif

// Exact multi-dimensional Relative Value Iteration (Average-Cost Bellman DP)
// for positive-lead-time lost-sales inventory with lead time L in {1, 2, 3}.
// State: x = (I, q_1, ..., q_{L-1}) where I in [0..max_i], each q_k in [0..max_q].
// Outputs optimal long-run average cost *out_avg_cost, iterations used, and optimal policy table.
LS_API int32_t ls_solve_exact_dp(
    int32_t lead_time,
    int32_t max_i,
    int32_t max_q,
    const double* dem_pmf,
    int32_t d_len,
    double h_cost,
    double p_cost,
    int32_t max_iters,
    double tol,
    double* out_avg_cost,
    int32_t* out_iters,
    int32_t* out_policy
);

// Fast Common-Random-Numbers (CRN) lost-sales inventory policy evaluator over pre-sampled
// integer demand stream dem[0..n_periods-1] (after burn_in warmup periods).
// mode:
//   0 = Base-Stock (BS): order = max(0, S - IP)
//   1 = Capped Base-Stock (CBS, Xin 2021): order = min(cap_r, max(0, S - IP))
//   2 = Constant-Order Policy (COP, Goldberg et al. 2016): order = cap_r
//   3 = Linear Pipeline Affine: order = max(0, round(S - sum_k w_k * state_k))
//   4 = Dual-Sourcing Tailored Base-Surge (TBS): slow order = cap_r (lead_time),
//       fast expedited order up to S (lead_time_fast = 1) at extra unit cost exp_premium + fixed_dual_cost
//   5 = Exact DP Policy Table Rollout (requires dp_policy, max_i, max_q)
LS_API int32_t ls_eval_policy_crn(
    const int32_t* dem,
    int32_t n_periods,
    int32_t burn_in,
    int32_t lead_time,
    double h_cost,
    double p_cost,
    int32_t mode,
    double param_s,
    double param_r,
    const double* affine_w,
    double exp_premium,
    double fixed_dual_cost,
    int32_t max_i,
    int32_t max_q,
    const int32_t* dp_policy,
    double* out_avg_cost,
    double* out_hold_cost,
    double* out_lost_cost,
    double* out_exp_cost,
    double* out_fill_rate,
    double* out_stockout_prob
);
