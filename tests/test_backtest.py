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
