"""Tests for PyTorch differentiable pipeline policy and artifact integrity."""

import json
from pathlib import Path

import pandas as pd
import pytest

from lostsales.censored import train_torch_neural_pipeline_policy
from lostsales.policies import optimize_base_stock, sample_demand

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def test_torch_neural_pipeline_policy_competitive_with_base_stock():
    pytest.importorskip("torch")
    d_tr = sample_demand(4000, mean=4.0, overdisp=1.0, seed=5)
    d_te = sample_demand(4000, mean=4.0, overdisp=1.0, seed=6)
    _, m_bs = optimize_base_stock(d_te, lead_time=2, h=1.0, p=9.0, mean_d=4.0)
    nn = train_torch_neural_pipeline_policy(2, 1.0, 9.0, d_tr, epochs=80, seed=1)
    c_nn = nn["eval_on_stream"](d_te)
    assert c_nn < m_bs["avg_cost"] * 1.15


@pytest.mark.skipif(not (REPORTS / "summary.json").exists(), reason="Full artifacts not generated yet")
def test_reports_figures_and_dashboard():
    meta = json.loads((REPORTS / "summary.json").read_text(encoding="utf-8"))
    assert meta["mode"] == "full"
    for name in [
        "exact_dp_benchmark.csv",
        "leadtime_sweep.csv",
        "censored_death_spiral.csv",
        "dual_sourcing_tbs.csv",
        "neural_vs_exact_dp.csv",
        "cpp_benchmark.csv",
    ]:
        p = REPORTS / name
        assert p.exists(), f"Missing {p}"
        assert len(pd.read_csv(p)) > 0
    figs = sorted((REPORTS / "figures").glob("*.png"))
    assert len(figs) >= 6
    dash = ROOT / "dashboard" / "index.html"
    assert dash.exists() and dash.stat().st_size < 300_000 and "cdn.plot.ly" in dash.read_text(encoding="utf-8")
