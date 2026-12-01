import copy
import numpy as np
import pandas as pd

from engine.backtest import BacktestResult, StrategyConfig, run_backtest

CRISIS_EPISODES = [
    ("2008 全球金融危机", "2007-10-16", "2008-11-04"),
    ("2015 A股杠杆股灾", "2015-06-12", "2016-01-28"),
    ("2018 贸易战熊市", "2018-01-24", "2019-01-03"),
    ("2020 疫情冲击", "2020-01-14", "2020-03-23"),
    ("2022–2024 A股深熊", "2021-12-13", "2024-02-02"),
    ("2024.9–2026 反弹震荡", "2024-09-23", "2026-11-30"),
]


def compute_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily-return Pearson correlation matrix across available assets."""
    col_map = {
        "tr_div": "红利低波100",
        "tr_300": "沪深300",
        "tr_ndq": "纳指100(513100)",
        "tr_gold": "黄金(518880)",
        "tr_bond": "国债(511010)",
    }
    available = {k: v for k, v in col_map.items() if k in df.columns and df[k].notna().sum() > 30}
    rets = df[list(available.keys())].pct_change().dropna(how="all")
    rets = rets.rename(columns=available)
    return rets.corr()


def compute_crisis_replay(
    res_cur: BacktestResult,
    res_300: BacktestResult,
    res_div: BacktestResult,
) -> pd.DataFrame:
    """Compare strategy return and max drawdown across major historical stress windows."""
    d_cur = res_cur.daily.set_index("date")["unit_nav"]
    d_300 = res_300.daily.set_index("date")["unit_nav"]
    d_div = res_div.daily.set_index("date")["unit_nav"]

    rows = []
    for name, s_str, e_str in CRISIS_EPISODES:
        sub_c = d_cur.loc[s_str:e_str]
        if len(sub_c) < 10:
            continue
        sub_3 = d_300.loc[s_str:e_str]
        sub_d = d_div.loc[s_str:e_str]

        ret_c = sub_c.iloc[-1] / sub_c.iloc[0] - 1.0
        dd_c = (sub_c / sub_c.cummax() - 1.0).min()
        ret_3 = sub_3.iloc[-1] / sub_3.iloc[0] - 1.0
        dd_3 = (sub_3 / sub_3.cummax() - 1.0).min()
        ret_d = sub_d.iloc[-1] / sub_d.iloc[0] - 1.0
        dd_d = (sub_d / sub_d.cummax() - 1.0).min()

        rows.append({
            "历史极端区间": name,
            "起止日期": f"{sub_c.index[0].strftime('%Y-%m-%d')} ~ {sub_c.index[-1].strftime('%Y-%m-%d')}",
            "当前策略收益": f"{ret_c*100:+.1f}%",
            "当前策略最大回撤": f"{dd_c*100:.1f}%",
            "纯红利低波收益 / 回撤": f"{ret_d*100:+.1f}% / {dd_d*100:.1f}%",
            "纯沪深300收益 / 回撤": f"{ret_3*100:+.1f}% / {dd_3*100:.1f}%",
        })
    return pd.DataFrame(rows)


def run_robustness_grid(
    df: pd.DataFrame,
    base_cfg: StrategyConfig,
    div_steps: list[float] | None = None,
    stab_steps: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2D parameter robustness scan: Dividend Weight x Stabilizer Weight (Gold+Bond split 40/60).

    Returns (sharpe_matrix, maxdd_matrix) with rows=div_weight% and cols=stabilizer_weight%.
    """
    if div_steps is None:
        div_steps = [0.30, 0.40, 0.50, 0.55, 0.60, 0.70]
    if stab_steps is None:
        stab_steps = [0.00, 0.10, 0.20, 0.30, 0.40]

    sharpe_mat = pd.DataFrame(index=[f"红利 {int(w*100)}%" for w in div_steps],
                              columns=[f"金债 {int(s*100)}%" for s in stab_steps], dtype=float)
    dd_mat = sharpe_mat.copy()

    # Keep CSI 300 & Nasdaq at base proportions scaled to fit within 1 - div - stab
    for w_div in div_steps:
        r_lbl = f"红利 {int(w_div*100)}%"
        for w_stab in stab_steps:
            c_lbl = f"金债 {int(w_stab*100)}%"
            rem = max(0.0, 1.0 - w_div - w_stab)
            cfg = copy.deepcopy(base_cfg)
            cfg.div_target = w_div
            cfg.gold_target = w_stab * 0.40
            cfg.bond_target = w_stab * 0.60
            cfg.ndq_target = min(base_cfg.ndq_target, rem)
            left_after_ndq = max(0.0, rem - cfg.ndq_target)
            cfg.csi300_mode = "fixed"
            cfg.csi300_base = min(base_cfg.csi300_base, left_after_ndq)
            cfg.cash_floor = 0.0
            res = run_backtest(df, cfg)
            sharpe_mat.loc[r_lbl, c_lbl] = res.metrics["sharpe"]
            dd_mat.loc[r_lbl, c_lbl] = res.metrics["max_dd"] * 100.0

    return sharpe_mat, dd_mat
