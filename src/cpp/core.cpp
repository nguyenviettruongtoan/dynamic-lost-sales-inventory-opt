#include "core.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

inline int64_t state_index(int32_t L, int32_t max_i, int32_t max_q, int32_t i, int32_t q1, int32_t q2) {
    const int64_t nq = static_cast<int64_t>(max_q + 1);
    if (L == 1) return i;
    if (L == 2) return static_cast<int64_t>(i) * nq + q1;
    return (static_cast<int64_t>(i) * nq + q1) * nq + q2;
}

} // namespace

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
) {
    if (lead_time < 1 || lead_time > 3 || max_i < 2 || max_q < 1 || !dem_pmf || d_len <= 0) return -1;

    const int32_t ni = max_i + 1;
    const int32_t nq = max_q + 1;
    const int64_t n_states = (lead_time == 1) ? ni : ((lead_time == 2) ? static_cast<int64_t>(ni) * nq : static_cast<int64_t>(ni) * nq * nq);

    // Precompute immediate expected single-period holding + lost-sales cost E[c(I, D)]
    // and transition probabilities P(I_post = j | I_avail) where I_post = max(0, I_avail - D).
    // Ordering sequence in each period (Zipkin 2008 standard timing):
    //   1) Observe state: on-hand after incoming delivery I (already includes arriving pipeline q_0)
    //      and outstanding pipeline (q_1, ..., q_{L-1}).
    //   2) Place new order a in [0..max_q] arriving in L periods (so for L=1, enters next I directly).
    //   3) Demand D realizes: leftover = max(0, I - D), lost = max(0, D - I).
    //   4) Cost = h * leftover + p * lost.
    //   5) Next state:
    //        L=1: I' = min(max_i, leftover + a)
    //        L=2: I' = min(max_i, leftover + q_1), q_1' = a
    //        L=3: I' = min(max_i, leftover + q_1), q_1' = q_2, q_2' = a
    std::vector<double> imm_cost(static_cast<std::size_t>(ni), 0.0);
    for (int32_t i = 0; i < ni; ++i) {
        double c = 0.0;
        for (int32_t d = 0; d < d_len; ++d) {
            const double prob = dem_pmf[d];
            if (prob <= 0.0) continue;
            if (i >= d) c += prob * h_cost * static_cast<double>(i - d);
            else c += prob * p_cost * static_cast<double>(d - i);
        }
        imm_cost[i] = c;
    }

    // Precompute compressed leftover distribution for each I:
    // P(leftover = 0) = sum_{d >= I} pmf[d], P(leftover = k > 0) = pmf[I - k] for k = 1..I.
    std::vector<double> p_zero(static_cast<std::size_t>(ni), 0.0);
    for (int32_t i = 0; i < ni; ++i) {
        double pz = 0.0;
        for (int32_t d = i; d < d_len; ++d) pz += dem_pmf[d];
        p_zero[i] = pz;
    }

    std::vector<double> v(static_cast<std::size_t>(n_states), 0.0);
    std::vector<double> v_new(static_cast<std::size_t>(n_states), 0.0);
    std::vector<int32_t> pol(static_cast<std::size_t>(n_states), 0);

    // Preallocate expected continuation table E[V(min(max_i, leftover + q_next), ...)] to avoid redundant inner loops!
    // Notice for L=2: continuation depends only on (I, q_1, a) -> actually for fixed (I, q_1),
    // I_next = min(max_i, max(0, I - D) + q_1) does NOT depend on a! Only q_1' = a depends on a!
    // WAIT: for L=2,3 we can compute E_D[V(I_next(I, q_1, D), q_2, a)] directly!
    double avg_cost = 0.0;
    int32_t it_used = 0;

    for (int32_t it = 0; it < max_iters; ++it) {
        it_used = it + 1;
        if (lead_time == 1) {
            for (int32_t i = 0; i < ni; ++i) {
                double best_val = std::numeric_limits<double>::infinity();
                int32_t best_a = 0;
                for (int32_t a = 0; a <= max_q; ++a) {
                    double ev = p_zero[i] * v[std::min(max_i, a)];
                    const int32_t k_max = std::min(i, d_len - 1);
                    for (int32_t d = 0; d < i && d < d_len; ++d) {
                        ev += dem_pmf[d] * v[std::min(max_i, (i - d) + a)];
                    }
                    (void)k_max;
                    const double tot = imm_cost[i] + ev;
                    if (tot < best_val) {
                        best_val = tot;
                        best_a = a;
                    }
                }
                v_new[i] = best_val;
                pol[i] = best_a;
            }
        } else if (lead_time == 2) {
            // Precompute W(I_next_dist) is shared across actions? Actually a only picks column a in v[i_next * nq + a]!
            for (int32_t i = 0; i < ni; ++i) {
                for (int32_t q1 = 0; q1 < nq; ++q1) {
                    double best_val = std::numeric_limits<double>::infinity();
                    int32_t best_a = 0;
                    const int32_t i0 = std::min(max_i, q1);
                    const double pz = p_zero[i];
                    for (int32_t a = 0; a <= max_q; ++a) {
                        double ev = pz * v[static_cast<int64_t>(i0) * nq + a];
                        for (int32_t d = 0; d < i && d < d_len; ++d) {
                            const int32_t inx = std::min(max_i, (i - d) + q1);
                            ev += dem_pmf[d] * v[static_cast<int64_t>(inx) * nq + a];
                        }
                        const double tot = imm_cost[i] + ev;
                        if (tot < best_val) {
                            best_val = tot;
                            best_a = a;
                        }
                    }
                    const int64_t idx = state_index(2, max_i, max_q, i, q1, 0);
                    v_new[idx] = best_val;
                    pol[idx] = best_a;
                }
            }
        } else {
            // L == 3: state (i, q1, q2) -> next (min(max_i, leftover + q1), q2, a)
            for (int32_t i = 0; i < ni; ++i) {
                const double pz = p_zero[i];
                for (int32_t q1 = 0; q1 < nq; ++q1) {
                    const int32_t i0 = std::min(max_i, q1);
                    for (int32_t q2 = 0; q2 < nq; ++q2) {
                        double best_val = std::numeric_limits<double>::infinity();
                        int32_t best_a = 0;
                        for (int32_t a = 0; a <= max_q; ++a) {
                            double ev = pz * v[(static_cast<int64_t>(i0) * nq + q2) * nq + a];
                            for (int32_t d = 0; d < i && d < d_len; ++d) {
                                const int32_t inx = std::min(max_i, (i - d) + q1);
                                ev += dem_pmf[d] * v[(static_cast<int64_t>(inx) * nq + q2) * nq + a];
                            }
                            const double tot = imm_cost[i] + ev;
                            if (tot < best_val) {
                                best_val = tot;
                                best_a = a;
                            }
                        }
                        const int64_t idx = state_index(3, max_i, max_q, i, q1, q2);
                        v_new[idx] = best_val;
                        pol[idx] = best_a;
                    }
                }
            }
        }

        // Span seminorm convergence check (exact relative value iteration bound!)
        double min_diff = std::numeric_limits<double>::infinity();
        double max_diff = -std::numeric_limits<double>::infinity();
        for (int64_t s = 0; s < n_states; ++s) {
            const double df = v_new[s] - v[s];
            if (df < min_diff) min_diff = df;
            if (df > max_diff) max_diff = df;
        }
        avg_cost = 0.5 * (min_diff + max_diff);
        const double ref = v_new[0];
        for (int64_t s = 0; s < n_states; ++s) {
            v[s] = v_new[s] - ref;
        }
        if ((max_diff - min_diff) < tol) {
            break;
        }
    }

    *out_avg_cost = avg_cost;
    *out_iters = it_used;
    if (out_policy) {
        std::copy(pol.begin(), pol.end(), out_policy);
    }
    return 0;
}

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
) {
    if (!dem || n_periods <= burn_in || lead_time < 1) return -1;

    // Pipeline buffer pipe[0..lead_time-2]: pipe[0] arrives next period (start of t+1).
    // For lead_time == 1, pipe is empty and order placed at t arrives at start of t+1.
    std::vector<int32_t> pipe(static_cast<std::size_t>(std::max(0, lead_time - 1)), 0);
    int32_t on_hand = static_cast<int32_t>(std::max(0.0, std::round(param_s / static_cast<double>(lead_time))));
    if (mode == 5) on_hand = std::min(max_i, std::max(0, max_i / 2));

    double tot_hold = 0.0;
    double tot_lost = 0.0;
    double tot_exp = 0.0;
    double tot_dem = 0.0;
    double tot_sales = 0.0;
    int32_t stockouts = 0;
    const int32_t eval_t = n_periods - burn_in;

    for (int32_t t = 0; t < n_periods; ++t) {
        // Compute current inventory position IP = on_hand + sum(pipe)
        int32_t pipe_sum = 0;
        for (int32_t q : pipe) pipe_sum += q;
        const int32_t ip = on_hand + pipe_sum;

        int32_t order_slow = 0;
        int32_t order_fast = 0;

        if (mode == 0) {
            // Base-Stock (BS)
            order_slow = std::max(0, static_cast<int32_t>(std::round(param_s)) - ip);
        } else if (mode == 1) {
            // Capped Base-Stock (CBS, Xin 2021)
            const int32_t raw = std::max(0, static_cast<int32_t>(std::round(param_s)) - ip);
            order_slow = std::min(static_cast<int32_t>(std::round(param_r)), raw);
        } else if (mode == 2) {
            // Constant-Order Policy (COP)
            order_slow = std::max(0, static_cast<int32_t>(std::round(param_r)));
        } else if (mode == 3) {
            // Linear Decaying-Pipeline Affine Policy
            double weighted = affine_w ? (affine_w[0] * static_cast<double>(on_hand)) : static_cast<double>(on_hand);
            for (int32_t k = 0; k < static_cast<int32_t>(pipe.size()); ++k) {
                const double wk = affine_w ? affine_w[k + 1] : 1.0;
                weighted += wk * static_cast<double>(pipe[k]);
            }
            order_slow = std::max(0, static_cast<int32_t>(std::round(param_s - weighted)));
        } else if (mode == 4) {
            // Dual-Sourcing Tailored Base-Surge (TBS): constant slow order + fast order arriving next period (L_f=1)
            order_slow = std::max(0, static_cast<int32_t>(std::round(param_r)));
            order_fast = std::max(0, static_cast<int32_t>(std::round(param_s)) - on_hand);
        } else if (mode == 5 && dp_policy) {
            const int32_t ic = std::clamp(on_hand, 0, max_i);
            const int32_t q1 = (lead_time >= 2) ? std::clamp(pipe[0], 0, max_q) : 0;
            const int32_t q2 = (lead_time >= 3) ? std::clamp(pipe[1], 0, max_q) : 0;
            order_slow = dp_policy[state_index(lead_time, max_i, max_q, ic, q1, q2)];
        }

        // Demand realization & lost-sales accounting
        const int32_t d = dem[t];
        const int32_t sales = std::min(on_hand, d);
        const int32_t lost = d - sales;
        const int32_t leftover = on_hand - sales;

        if (t >= burn_in) {
            tot_hold += h_cost * static_cast<double>(leftover);
            tot_lost += p_cost * static_cast<double>(lost);
            if (mode == 4) {
                tot_exp += exp_premium * static_cast<double>(order_fast) + fixed_dual_cost;
            }
            tot_dem += static_cast<double>(d);
            tot_sales += static_cast<double>(sales);
            if (lost > 0) ++stockouts;
        }

        // Advance pipeline to t+1
        if (lead_time == 1) {
            on_hand = leftover + order_slow + order_fast;
        } else {
            const int32_t arriving = pipe[0];
            for (int32_t k = 0; k < lead_time - 2; ++k) {
                pipe[k] = pipe[k + 1];
            }
            pipe[lead_time - 2] = order_slow;
            on_hand = leftover + arriving + order_fast;
        }
    }

    const double inv = 1.0 / static_cast<double>(eval_t);
    *out_hold_cost = tot_hold * inv;
    *out_lost_cost = tot_lost * inv;
    *out_exp_cost = tot_exp * inv;
    *out_avg_cost = (tot_hold + tot_lost + tot_exp) * inv;
    *out_fill_rate = (tot_dem > 0.0) ? (tot_sales / tot_dem) : 1.0;
    *out_stockout_prob = static_cast<double>(stockouts) * inv;
    return 0;
}
