"""Render 6 publication-quality PNG figures and Plotly CDN dashboard (< 300 KB)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAL = {
    "navy": "#0F172A", "blue": "#2563EB", "teal": "#0D9488",
    "amber": "#D97706", "red": "#DC2626", "purple": "#7C3AED", "gray": "#64748B",
}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "#F8FAFC", "axes.edgecolor": "#CBD5E1",
    "axes.grid": True, "grid.color": "#E2E8F0", "grid.linewidth": 0.7, "font.size": 9.5,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": True,
    "legend.facecolor": "white", "legend.edgecolor": "#CBD5E1", "legend.fontsize": 8,
    "savefig.dpi": 220, "savefig.bbox": "tight",
})


def make_fig1(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "exact_dp_benchmark.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    pols = ["Exact DP-OPT", "Capped Base-Stock (CBS)", "Decaying-Pipeline Affine", "Base-Stock (BS)", "Constant-Order (COP)"]
    cols = [PAL["navy"], PAL["teal"], PAL["blue"], PAL["red"], PAL["amber"]]
    ls_arr = [1, 2, 3]
    x = np.arange(len(ls_arr))
    w = 0.16
    for i, (pol, col) in enumerate(zip(pols, cols)):
        s = df[df["policy"] == pol].sort_values("lead_time")
        axes[0].bar(x + (i - 2) * w, s["avg_cost_mean"], width=w, color=col, label=pol)
        if pol != "Exact DP-OPT":
            axes[1].errorbar(s["lead_time"], s["opt_gap_pct_mean"], yerr=s["opt_gap_pct_ci95"], color=col, marker="o", lw=2.0, capsize=3, label=pol)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"L={L}" for L in ls_arr])
    axes[0].set_ylabel("Long-Run Average Cost per Period")
    axes[0].set_title("A. Average Cost vs Exact Bellman DP Ground Truth")
    axes[0].legend(loc="upper left", fontsize=7.3)
    axes[1].set_xticks(ls_arr)
    axes[1].set_xlabel("Positive Lead Time L")
    axes[1].set_ylabel("Optimality Gap vs Exact Bellman DP (%)")
    axes[1].set_title("B. True Optimality Gap (CBS < 1.5% vs BS Divergence)")
    axes[1].legend(loc="best", fontsize=7.5)
    fig.suptitle("Exact Multi-Dimensional Lost-Sales Bellman DP Benchmark (Zipkin 2008)", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig1_exact_dp_benchmark.png")
    plt.close(fig)


def make_fig2(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "leadtime_sweep.csv")
    fig, ax = plt.subplots(figsize=(9.5, 4.7))
    for pol, col, mk, ls in [
        ("Base-Stock (BS)", PAL["red"], "s", "-"),
        ("Constant-Order (COP)", PAL["amber"], "D", "--"),
        ("Decaying-Pipeline Affine", PAL["blue"], "^", "-."),
        ("Capped Base-Stock (CBS)", PAL["teal"], "o", "-"),
    ]:
        s = df[df["policy"] == pol].sort_values("lead_time")
        ax.errorbar(s["lead_time"], s["avg_cost_mean"], yerr=s["avg_cost_ci95"], color=col, marker=mk, ls=ls, lw=2.1, capsize=3, label=pol)
    ax.set_xlabel("Supplier Lead Time L (periods)")
    ax.set_ylabel("Long-Run Average Cost ±95% CI")
    ax.set_title("Asymptotic Crossover: Base-Stock Collapse vs Constant-Order & Capped Base-Stock (L = 1..8)")
    ax.legend(loc="upper left")
    fig.savefig(out / "fig2_leadtime_crossover.png")
    plt.close(fig)


def make_fig3(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "censored_death_spiral.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    regs = ["Mild Censoring (~18%)", "Moderate Censoring (~38%)", "Heavy Censoring (~55%)"]
    methods = ["Naive Uncensored Plug-in", "Kaplan-Meier Nonparametric", "Right-Censored Poisson MLE", "Bootstrap Robust-DRO CBS"]
    cols = [PAL["red"], PAL["amber"], PAL["blue"], PAL["teal"]]
    x = np.arange(len(regs))
    w = 0.20
    for i, (m, col) in enumerate(zip(methods, cols)):
        s = df[df["method"] == m].set_index("censoring_regime").loc[regs]
        axes[0].bar(x + (i - 1.5) * w, s["est_bias"], width=w, color=col, label=m)
        axes[1].bar(x + (i - 1.5) * w, s["regret_pct_mean"], yerr=s["regret_pct_ci95"], width=w, color=col, capsize=2, label=m)
    axes[0].axhline(0.0, color=PAL["navy"], ls=":", lw=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s.replace(" (", "\n(") for s in regs], fontsize=8.3)
    axes[0].set_ylabel("Demand Mean Estimation Bias (units)")
    axes[0].set_title("A. Censored-Demand Bias (Naive Downward Bias)")
    axes[0].legend(loc="lower left", fontsize=7.2)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s.replace(" (", "\n(") for s in regs], fontsize=8.3)
    axes[1].set_ylabel("Downstream Cost Regret vs Oracle (%)")
    axes[1].set_title("B. Stockout Death Spiral vs Censored MLE & Tail-DRO")
    axes[1].legend(loc="upper left", fontsize=7.2)
    fig.suptitle("Censored-Demand Learning Under Lost-Sales Stockouts (N=300 obs, L=3)", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig3_censored_death_spiral.png")
    plt.close(fig)


def make_fig4(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "dual_sourcing_tbs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))
    for i, reg in enumerate(["Poisson (Var/Mean=1.0)", "High-Vol NegBin (Var/Mean=3.0)"]):
        s = df[df["demand_regime"] == reg].sort_values("exp_premium")
        axes[i].errorbar(s["exp_premium"], s["cbs_cost_mean"], yerr=s["cbs_cost_ci95"], color=PAL["blue"], marker="o", ls="--", lw=2.0, capsize=3, label="Single-Sourcing CBS (L=5)")
        axes[i].errorbar(s["exp_premium"], s["tbs_cost_mean"], yerr=s["tbs_cost_ci95"], color=PAL["teal"], marker="^", lw=2.1, capsize=3, label="Dual-Sourcing TBS (L_s=5, L_f=1)")
        axes[i].set_xlabel("Expedite Unit Premium Δc")
        axes[i].set_ylabel("Long-Run Average Cost")
        axes[i].set_title(f"{'A' if i == 0 else 'B'}. {reg}")
        axes[i].legend(loc="upper left")
    fig.suptitle("Dual-Sourcing Tailored Base-Surge (TBS) Cost-Inversion Frontier (fixed overhead=0.45)", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig4_dual_sourcing.png")
    plt.close(fig)


def make_fig5(r: Path, out: Path) -> None:
    df = pd.read_csv(r / "neural_vs_exact_dp.csv").sort_values("lead_time")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(len(df))
    w = 0.21
    axes[0].bar(x - 1.5 * w, df["exact_dp"], width=w, color=PAL["navy"], label="Exact C++17 DP")
    axes[0].bar(x - 0.5 * w, df["cbs_cost"], width=w, color=PAL["teal"], label="Capped Base-Stock")
    axes[0].bar(x + 0.5 * w, df["neural_cost_mean"], yerr=df["neural_cost_ci95"], width=w, color=PAL["purple"], capsize=2, label="PyTorch Neural Policy")
    axes[0].bar(x + 1.5 * w, df["bs_cost"], width=w, color=PAL["red"], label="Base-Stock (BS)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"L={int(L)}" for L in df["lead_time"]])
    axes[0].set_ylabel("Out-of-Sample Average Cost")
    axes[0].set_title("A. Differentiable Neural Pipeline Policy vs Baselines")
    axes[0].legend(loc="upper left", fontsize=7.5)

    axes[1].plot(df["lead_time"], df["neural_gap_pct"], color=PAL["purple"], marker="D", lw=2.1, label="PyTorch Neural Gap vs DP (%)")
    axes[1].plot(df["lead_time"], 100.0 * (df["cbs_cost"] - df["exact_dp"]) / df["exact_dp"], color=PAL["teal"], marker="o", lw=2.1, label="CBS Gap vs DP (%)")
    axes[1].plot(df["lead_time"], 100.0 * (df["bs_cost"] - df["exact_dp"]) / df["exact_dp"], color=PAL["red"], marker="s", lw=2.1, label="BS Gap vs DP (%)")
    axes[1].set_xticks([1, 2, 3])
    axes[1].set_xlabel("Lead Time L")
    axes[1].set_ylabel("Optimality Gap vs Exact Bellman DP (%)")
    axes[1].set_title("B. Suboptimality Gap Comparison")
    axes[1].legend(loc="upper left", fontsize=7.6)
    fig.suptitle("End-to-End PyTorch Neural Ordering Policy vs Exact DP & Capped Base-Stock", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig5_neural_vs_dp.png")
    plt.close(fig)


def make_fig6(r: Path, out: Path) -> None:
    bm = pd.read_csv(r / "cpp_benchmark.csv")
    peak = bm.sort_values("size").groupby("kernel", as_index=False).last()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    y = np.arange(len(peak))
    bars = axes[0].barh(y, peak["speedup"], color=PAL["teal"], height=0.56)
    for b, sp in zip(bars, peak["speedup"]):
        axes[0].text(sp * 1.05, b.get_y() + b.get_height() / 2.0, f"{sp:.1f}×", va="center", fontweight="bold", fontsize=9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{r.kernel}\n(N={int(r.size):,})" for r in peak.itertuples()], fontsize=8.4)
    axes[0].set_xscale("log")
    axes[0].set_xlim(1.0, max(peak["speedup"]) * 2.8)
    axes[0].set_xlabel("Speedup: Native C++17 vs Pure Python (×, log)")
    axes[0].set_title("A. Native C++17 Core Speedup")

    axes[1].barh(y - 0.16, peak["python_ms"], height=0.32, color=PAL["red"], alpha=0.8, label="Pure Python (ms)")
    axes[1].barh(y + 0.16, peak["cpp_ms"], height=0.32, color=PAL["teal"], label="Native C++17 (ms)")
    axes[1].set_xscale("log")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(peak))
    axes[1].set_xlabel("Wall-Clock Runtime (ms, log)")
    axes[1].set_title("B. Wall-Clock Runtime Comparison")
    axes[1].legend(loc="lower right")
    fig.subplots_adjust(wspace=0.18)
    fig.suptitle("Native C++17 Bellman DP & CRN Simulator Systems Performance", fontsize=12, fontweight="bold", y=1.02)
    fig.savefig(out / "fig6_cpp_scaling.png")
    plt.close(fig)


def make_dashboard(r: Path, dash_path: Path) -> None:
    dash_path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads((r / "summary.json").read_text(encoding="utf-8"))
    d1 = pd.read_csv(r / "exact_dp_benchmark.csv")
    d2 = pd.read_csv(r / "leadtime_sweep.csv")
    d3 = pd.read_csv(r / "censored_death_spiral.csv")
    d4 = pd.read_csv(r / "dual_sourcing_tbs.csv")
    d5 = pd.read_csv(r / "neural_vs_exact_dp.csv")
    bm = pd.read_csv(r / "cpp_benchmark.csv").sort_values("size").groupby("kernel", as_index=False).last()

    payload = {
        "d1": d1[["lead_time", "policy", "avg_cost_mean", "opt_gap_pct_mean"]].round(3).to_dict(orient="records"),
        "d2": d2[["lead_time", "policy", "avg_cost_mean"]].round(3).to_dict(orient="records"),
        "d3": d3[["censoring_regime", "method", "regret_pct_mean", "est_bias"]].round(3).to_dict(orient="records"),
        "d4": d4[["demand_regime", "exp_premium", "cbs_cost_mean", "tbs_cost_mean"]].round(3).to_dict(orient="records"),
        "d5": d5[["lead_time", "exact_dp", "cbs_cost", "neural_cost_mean", "bs_cost"]].round(3).to_dict(orient="records"),
        "bm": bm[["kernel", "speedup"]].round(2).to_dict(orient="records"),
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>dynamic-lost-sales-inventory-opt — Interactive Analytics Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#94a3b8; --accent:#14b8a6; --blue:#38bdf8; }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); padding:20px; }}
  .wrap {{ max-width:1360px; margin:0 auto; }}
  header {{ display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:12px; margin-bottom:18px; border-bottom:1px solid var(--border); padding-bottom:14px; }}
  h1 {{ font-size:1.45rem; color:#f8fafc; }}
  .sub {{ color:var(--muted); font-size:0.86rem; margin-top:4px; }}
  .badge {{ background:#0f2942; color:var(--blue); border:1px solid #1e3a5f; padding:4px 10px; border-radius:999px; font-size:0.78rem; font-weight:600; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
  .kpi .lbl {{ font-size:0.74rem; color:var(--muted); text-transform:uppercase; }}
  .kpi .val {{ font-size:1.3rem; font-weight:700; color:#f8fafc; margin-top:3px; }}
  .kpi .hint {{ font-size:0.74rem; color:var(--accent); margin-top:2px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(480px,1fr)); gap:14px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .plot {{ width:100%; height:335px; }}
  footer {{ margin-top:18px; color:var(--muted); font-size:0.78rem; text-align:center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>dynamic-lost-sales-inventory-opt</h1>
      <div class="sub">Exact C++17 Lost-Sales Bellman DP, Capped Base-Stock (Xin 2021), Dual-Sourcing TBS &amp; Censored Learning | Nguyen Viet Truong Toan (HUIT)</div>
    </div>
    <span class="badge">Backend: {meta['backend'].upper()} &bull; {meta['n_seeds']} seeds &times; {meta['n_periods']:,} periods</span>
  </header>
  <section class="kpis">
    <div class="kpi"><div class="lbl">CBS Gap vs Exact DP (L=3)</div><div class="val">{meta['exp1']['cbs_l3_gap_pct']:+.2f}%</div><div class="hint">near-optimal 2-param policy</div></div>
    <div class="kpi"><div class="lbl">Base-Stock Gap (L=3)</div><div class="val">{meta['exp1']['bs_l3_gap_pct']:+.2f}%</div><div class="hint">suboptimal under lost sales</div></div>
    <div class="kpi"><div class="lbl">Peak C++17 Speedup</div><div class="val">{meta['exp5']['max_speedup']:.1f}&times;</div><div class="hint">vs Pure-Python mirror</div></div>
    <div class="kpi"><div class="lbl">Runtime (Full)</div><div class="val">{meta['elapsed_seconds']:.1f}s</div><div class="hint">C++17 + PyTorch</div></div>
  </section>
  <section class="grid">
    <div class="card"><div id="p1" class="plot"></div></div>
    <div class="card"><div id="p2" class="plot"></div></div>
    <div class="card"><div id="p3" class="plot"></div></div>
    <div class="card"><div id="p4" class="plot"></div></div>
    <div class="card"><div id="p5" class="plot"></div></div>
    <div class="card"><div id="p6" class="plot"></div></div>
  </section>
  <footer>All metrics computed from live C++17/PyTorch experiment CSVs &bull; Plotly CDN (&lt; 300 KB).</footer>
</div>
<script>
const D = {json.dumps(payload, separators=(',', ':'))};
const L = (t, x, y) => ({{ title:{{text:t,font:{{color:'#f1f5f9',size:13}}}}, paper_bgcolor:'#111827', plot_bgcolor:'#0f172a', font:{{color:'#cbd5e1',size:11}}, margin:{{l:58,r:20,t:42,b:46}}, xaxis:{{title:x,gridcolor:'#1e293b'}}, yaxis:{{title:y,gridcolor:'#1e293b'}}, legend:{{bgcolor:'rgba(17,24,39,0.75)',font:{{size:10}}}} }});
const C = {{ responsive:true, displayModeBar:false }};

const p1Pols = ['Capped Base-Stock (CBS)','Decaying-Pipeline Affine','Base-Stock (BS)','Constant-Order (COP)'];
Plotly.newPlot('p1', p1Pols.map(p=>{{ const s=D.d1.filter(r=>r.policy===p); return {{type:'scatter',mode:'lines+markers',name:p,x:s.map(r=>r.lead_time),y:s.map(r=>r.opt_gap_pct_mean)}}; }}), L('True Optimality Gap vs Exact Bellman DP (%)','Lead Time L','Gap (%)'), C);

const p2Pols = ['Base-Stock (BS)','Constant-Order (COP)','Decaying-Pipeline Affine','Capped Base-Stock (CBS)'];
Plotly.newPlot('p2', p2Pols.map(p=>{{ const s=D.d2.filter(r=>r.policy===p); return {{type:'scatter',mode:'lines+markers',name:p,x:s.map(r=>r.lead_time),y:s.map(r=>r.avg_cost_mean)}}; }}), L('Long Lead-Time Crossover (L = 1..8)','Lead Time L','Avg Cost'), C);

const d3m = ['Naive Uncensored Plug-in','Kaplan-Meier Nonparametric','Right-Censored Poisson MLE','Bootstrap Robust-DRO CBS'];
Plotly.newPlot('p3', d3m.map(m=>{{ const s=D.d3.filter(r=>r.method===m); return {{type:'bar',name:m,x:s.map(r=>r.censoring_regime),y:s.map(r=>r.regret_pct_mean)}}; }}), Object.assign(L('Censored-Demand Cost Regret vs Oracle (%)','Censoring Regime','Regret (%)'),{{barmode:'group'}}), C);

const h4 = D.d4.filter(r=>r.demand_regime.includes('NegBin'));
Plotly.newPlot('p4', [
  {{type:'scatter',mode:'lines+markers',name:'Single CBS',x:h4.map(r=>r.exp_premium),y:h4.map(r=>r.cbs_cost_mean),line:{{color:'#38bdf8',width:2}}}},
  {{type:'scatter',mode:'lines+markers',name:'Dual TBS',x:h4.map(r=>r.exp_premium),y:h4.map(r=>r.tbs_cost_mean),line:{{color:'#14b8a6',width:2}}}}
], L('Dual-Sourcing TBS vs Single CBS (High-Vol NegBin)','Expedite Premium Δc','Avg Cost'), C);

Plotly.newPlot('p5', [
  {{type:'bar',name:'Exact DP',x:D.d5.map(r=>'L='+r.lead_time),y:D.d5.map(r=>r.exact_dp),marker:{{color:'#38bdf8'}}}},
  {{type:'bar',name:'CBS',x:D.d5.map(r=>'L='+r.lead_time),y:D.d5.map(r=>r.cbs_cost),marker:{{color:'#14b8a6'}}}},
  {{type:'bar',name:'PyTorch Neural',x:D.d5.map(r=>'L='+r.lead_time),y:D.d5.map(r=>r.neural_cost_mean),marker:{{color:'#a78bfa'}}}},
  {{type:'bar',name:'Base-Stock',x:D.d5.map(r=>'L='+r.lead_time),y:D.d5.map(r=>r.bs_cost),marker:{{color:'#f87171'}}}}
], Object.assign(L('PyTorch Neural Policy vs Exact DP','Lead Time','Avg Cost'),{{barmode:'group'}}), C);

Plotly.newPlot('p6', [{{type:'bar',orientation:'h',y:D.bm.map(r=>r.kernel),x:D.bm.map(r=>r.speedup),text:D.bm.map(r=>r.speedup.toFixed(1)+'×'),textposition:'outside',marker:{{color:'#14b8a6'}}}}], Object.assign(L('Native C++17 vs Python Speedup','Speedup (log)',''),{{xaxis:{{type:'log',gridcolor:'#1e293b',title:'Speedup (×)'}},margin:{{l:165,r:45,t:42,b:44}}}}), C);
</script>
</body>
</html>
"""
    dash_path.write_text(html, encoding="utf-8")
    print(f"Dashboard written: {dash_path} ({dash_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", type=str, default="reports")
    parser.add_argument("--dashboard", type=str, default="dashboard/index.html")
    args = parser.parse_args()
    rep = Path(args.reports)
    fdir = rep / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    make_fig1(rep, fdir)
    make_fig2(rep, fdir)
    make_fig3(rep, fdir)
    make_fig4(rep, fdir)
    make_fig5(rep, fdir)
    make_fig6(rep, fdir)
    if args.reports == "reports":
        make_dashboard(rep, Path(args.dashboard))
    print(f"Rendered 6 PNG figures to {fdir}")


if __name__ == "__main__":
    main()
