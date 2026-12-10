import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.data_loader import load_market_dataset
from engine.backtest import StrategyConfig, run_backtest
from engine.presets import PRESETS


def test_all_data_sources_load_cleanly():
    for src in ["ALL_WEATHER_13Y", "H20955_21Y", "H00922_22Y", "515100_only", "512890_only"]:
        df = load_market_dataset(div_source=src)
        assert len(df) > 1000
        assert df["date"].is_unique
        assert df["date"].is_monotonic_increasing
        assert df[["tr_div", "tr_300", "dd60_300"]].isna().sum().sum() == 0


def test_presets_run_and_preserve_weights():
    df = load_market_dataset(div_source="ALL_WEATHER_13Y")
    results = {}
    for name, cfg in PRESETS.items():
        res = run_backtest(df, cfg)
        results[name] = res
        w_sum = (
            res.daily["w_div"]
            + res.daily["w_300"]
            + res.daily["w_gold"]
            + res.daily["w_bond"]
            + res.daily["w_ndq"]
            + res.daily["w_cash"]
        )
        assert np.allclose(w_sum.values, 1.0, atol=1e-6), f"Weights failed sum=1 for {name}"
        assert res.metrics["end_nav"] > 0

    aw_global = results["全球全天候 · 40%红利 + 15%300 + 15%纳指 + 15%黄金 + 15%国债"]
    pure_300 = results["纯沪深300 (100%买入持有)"]
    # Blending low-correlation stabilizers must reduce max drawdown and improve Sharpe vs pure CSI 300
    assert abs(aw_global.metrics["max_dd"]) < abs(pure_300.metrics["max_dd"])
    assert aw_global.metrics["sharpe"] > pure_300.metrics["sharpe"]


def test_cash_floor_respected_on_buys():
    df = load_market_dataset(div_source="H20955_21Y")
    cfg = StrategyConfig(div_target=0.60, csi300_mode="dynamic", csi300_max=0.35, cash_floor=0.20)
    res = run_backtest(df, cfg)
    # Initial cash must be at least cash_floor (0.20)
    assert res.daily["w_cash"].iloc[0] >= 0.199
    # Average cash must remain well above zero and respect floor on rebalances
    assert res.daily["w_cash"].min() >= 0.14


def test_monthly_dca_and_analytics_modules():
    from engine.analytics import compute_correlation_matrix, compute_crisis_replay, run_robustness_grid
    from engine.report_export import build_standalone_html_report
    import plotly.graph_objects as go

    df = load_market_dataset(div_source="ALL_WEATHER_13Y")
    cfg_dca = StrategyConfig(
        div_target=0.55,
        csi300_mode="fixed",
        csi300_base=0.0,
        gold_target=0.15,
        bond_target=0.15,
        ndq_target=0.15,
        cash_floor=0.0,
        monthly_contribution=10_000.0,
        cashflow_only_rebal=True,
    )
    res_dca = run_backtest(df, cfg_dca)
    assert res_dca.metrics["total_contributed"] > cfg_dca.init_capital
    assert res_dca.metrics["end_nav"] > res_dca.metrics["total_contributed"]
    # Cashflow-only rebalance must never emit a sell order
    if len(res_dca.trades) > 0:
        assert (res_dca.trades["side"] == "买入").all()

    corr = compute_correlation_matrix(df)
    assert corr.shape == (5, 5)

    res_300 = run_backtest(df, PRESETS["纯沪深300 (100%买入持有)"])
    res_div = run_backtest(df, PRESETS["纯红利低波100 (100%买入持有)"])
    crisis = compute_crisis_replay(res_dca, res_300, res_div)
    assert len(crisis) >= 3

    sh_mat, dd_mat = run_robustness_grid(df.tail(500), cfg_dca, div_steps=[0.4, 0.5], stab_steps=[0.1, 0.2])
    assert sh_mat.shape == (2, 2) and dd_mat.shape == (2, 2)

    html_out = build_standalone_html_report(res_dca, go.Figure(), crisis, "ALL_WEATHER_13Y")
    assert "<!DOCTYPE html>" in html_out and "历史极端股灾回放" in html_out


def test_fundamental_watchlists_and_valuation_classifier():
    from engine.fundamental import (
        CORE_15_WATCHLIST,
        CSI300_PLAN_A_WATCHLIST,
        classify_valuation_percentile,
    )

    assert len(CORE_15_WATCHLIST) == 15
    assert len(CSI300_PLAN_A_WATCHLIST) == 10
    div_codes = {row["代码"] for row in CORE_15_WATCHLIST}
    csi_codes = {row["代码"] for row in CSI300_PLAN_A_WATCHLIST}
    # Plan A CSI 300 pool must have zero stock overlap with the dividend core pool
    assert div_codes.isdisjoint(csi_codes)
    # All 6 active core Plan A stocks must be pure Main Board (no 300/301/688)
    core_plan_a = [row for row in CSI300_PLAN_A_WATCHLIST if "核心#" in row["档位"]]
    assert len(core_plan_a) == 6
    assert all(not row["代码"].startswith(("300", "301", "688")) for row in core_plan_a)

    assert classify_valuation_percentile(10.0)[0] == "🟢 偏低"
    assert classify_valuation_percentile(50.0)[0] == "🟡 合理"
    assert classify_valuation_percentile(80.0)[0] == "🔴 偏高"


