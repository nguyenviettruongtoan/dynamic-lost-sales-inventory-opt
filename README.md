# dynamic-lost-sales-inventory-opt

[![CI](https://github.com/nguyenviettruongtoan/dynamic-lost-sales-inventory-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenviettruongtoan/dynamic-lost-sales-inventory-opt/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/Core-C%2B%2B17-00599C?logo=cplusplus)
![PyTorch](https://img.shields.io/badge/Neural_Policy-PyTorch-EE4C2C?logo=pytorch)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**Exact Multi-Dimensional Bellman Dynamic Programming, Capped Base-Stock (CBS), Censored-Demand Learning, Dual-Sourcing Tailored Base-Surge (TBS), and Differentiable PyTorch Control for Positive Lead-Time Lost-Sales Inventory Systems** — powered by a zero-dependency native **C++17** engine achieving **495.2×** speedup over pure Python.

---

## Key Verified Results (14 Seeds × 15,000 Periods = 210,000 Periods / Policy)

| Experiment | Headline Verified Metric |
|---|---|
| **1. Exact Multi-Dimensional Bellman DP ($L=1,2,3$)** | Solves $L=3$ (`3,887` states) in `87.8 ms` ($g^*=5.851$); **Capped Base-Stock (CBS)** stays within **+1.41% ± 0.55%** of exact DP (cutting Base-Stock's **+4.74%** gap by **70.2%**) |
| **2. Long Lead-Time Crossover ($L=1 \dots 8$)** | At $L=8$, CBS achieves **`6.725 ± 0.044`** vs Base-Stock **`7.423 ± 0.057`** (**-9.40% cost reduction**); COP stays flat at `~9.87–9.98` |
| **3. Censored-Demand Stockout Death Spiral ($N=300$)** | Under ~55% stockout censoring, Naive plug-in suffers **+152.62% ± 21.07% cost regret** (`64.6%` fill); **Right-Censored MLE** cuts regret to **+1.10% ± 1.26%** (`95.3%` fill) & **Kaplan–Meier** to **+2.75% ± 1.84%** |
| **4. Dual-Sourcing TBS Cost Inversion (Negative Result)** | With fixed dual overhead $F=0.45$ at $L_s=5, L_f=1$, TBS **loses to single-source CBS by -2.19% to -58.92%** (Poisson) and **-2.44% to -17.29%** (NegBin $\text{Var}/\text{Mean}=3$) across all $\Delta c \in [1.0, 6.5]$ |
| **5. PyTorch Differentiable Pipeline Policy** | Truncated-BPTT MLP matches Exact DP at $L=2$ (**+0.18%**) and $L=3$ (**-0.69%** within test noise, beating BS by **-3.28%**) |
| **6. Native C++17 Computational Speedup** | **495.2×** on Exact Bellman DP $L=3$ (`5.20 ms` vs `2,574.4 ms`), **372.2×** on $L=2$, **105.5×** on 50k-period CRN rollouts |

---

## Visual Gallery

| Exact Multi-Dimensional Bellman DP Benchmark | Positive Lead-Time Crossover ($L=1 \dots 8$) |
|---|---|
| ![Exact DP Benchmark](reports/figures/fig1_exact_dp_benchmark.png) | ![Lead-Time Crossover](reports/figures/fig2_leadtime_crossover.png) |

| Censored-Demand Stockout Death Spiral | Dual-Sourcing TBS Cost Inversion |
|---|---|
| ![Censored Death Spiral](reports/figures/fig3_censored_death_spiral.png) | ![Dual-Sourcing TBS](reports/figures/fig4_dual_sourcing.png) |

| PyTorch Neural Ordering vs. Exact DP | Native C++17 Systems Performance |
|---|---|
| ![Neural vs DP](reports/figures/fig5_neural_vs_dp.png) | ![C++17 Scaling](reports/figures/fig6_cpp_scaling.png) |

---

## Repository Structure

```text
dynamic-lost-sales-inventory-opt/
├── src/
│   ├── cpp/                        # Native C++17 core (exact L=1,2,3 Bellman DP & CRN policy simulator)
│   │   ├── core.h
│   │   └── core.cpp
│   └── lostsales/                  # Python API, ctypes bindings, reference mirror, estimators & PyTorch
│       ├── build_cpp.py            # Cross-platform g++ (Linux/macOS) & MSVC (Windows) builder
│       ├── backend.py              # Native C++17 loader with transparent fallback
│       ├── _ref.py                 # Exact pure-Python mirror for parity & speedup benchmarks
│       ├── policies.py             # BS, COP, CBS, Affine & TBS grid optimizers
│       ├── censored.py             # Discrete Kaplan-Meier, Right-Censored MLE & PyTorch neural policy
│       └── stats.py                # Student-t 95% confidence intervals
├── experiments/
│   ├── run_all.py                  # 5-experiment multi-seed suite (--quick / full)
│   ├── render_artifacts.py         # 6 publication-grade PNG figures + Plotly dashboard (12.5 KB)
│   └── make_report_docx.py         # Automated Vietnamese executive Word report generator
├── tests/                          # Exact DP ground truth, CBS dominance, censored MLE/KM, parity & PyTorch
├── reports/                        # Verified CSV/JSON outputs & reports/figures/*.png
├── dashboard/index.html            # Interactive Plotly CDN dashboard (12.5 KB)
├── PAPER.md                        # Full technical paper with Bellman proofs, tables & limitations
├── Dockerfile                      # Reproducible containerized build & test image
└── .github/workflows/ci.yml        # Automated C++17 build, pytest & quick-experiment CI
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -e ".[dev]"

# 2. Build native C++17 shared library (.so on Linux/macOS, .dll on Windows)
python src/lostsales/build_cpp.py

# 3. Run full test suite (Exact DP, CBS dominance, Censored MLE/KM, C++/Python parity, PyTorch)
PYTHONPATH=src pytest -v

# 4. Run full 5-experiment suite & render 6 figures + interactive Plotly dashboard
PYTHONPATH=src python -m experiments.run_all
PYTHONPATH=src python -m experiments.render_artifacts
```

Open [`dashboard/index.html`](dashboard/index.html) in any browser to inspect interactive lead-time crossovers, censored-demand regret curves, dual-sourcing frontiers, and C++17 benchmarks, or read [`PAPER.md`](PAPER.md).

---

## Author & License

- **Author:** Nguyễn Viết Trường Toàn — Data Science Engineer @ HUIT ([`@nguyenviettruongtoan`](https://github.com/nguyenviettruongtoan))
- **License:** MIT License (see [`LICENSE`](LICENSE))
