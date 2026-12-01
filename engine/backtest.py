from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd


@dataclass
class StrategyConfig:
    name: str = "50%红利 + 15~30%沪深300动态 + 现金垫"
    init_capital: float = 1_000_000.0
    div_target: float = 0.50
    csi300_mode: str = "dynamic"  # "fixed" | "dynamic" | "buy_hold"
    csi300_base: float = 0.20
    csi300_min: float = 0.15
    csi300_mid_cheap: float = 0.25
    csi300_max: float = 0.30
    pe_deep_thresh: float = 0.20
    pe_cheap_thresh: float = 0.35
    pe_rich_thresh: float = 0.70
    dd60_cheap_thresh: float = -0.12
    dd60_deep_thresh: float = -0.18
    cash_floor: float = 0.15
    cash_annual_yield: float = 0.018
    rebal_freq: str = "quarterly"  # "monthly" | "quarterly" | "band_only"
    rebal_band: float = 0.05
    min_trade_amt: float = 5000.0
    fee_rate_etf: float = 0.00025
    fee_rate_div_sell: float = 0.00025  # Set to 0.00075 to include A-share 0.05% stamp duty
    use_10y_pe: bool = False
    gold_target: float = 0.0   # 华安黄金ETF 518880
    bond_target: float = 0.0   # 5年期国债ETF 511010
    ndq_target: float = 0.0    # 纳指100ETF 513100
    monthly_contribution: float = 0.0  # 每月定投/工资新增现金 (元)
    cashflow_only_rebal: bool = False  # 仅用新增现金补低配，不主动卖股

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BacktestResult:
    config: StrategyConfig
    daily: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict
    yearly_returns: pd.Series
    monthly_matrix: pd.DataFrame


def compute_target_300(cfg: StrategyConfig, pe_pct: float, dd60: float) -> tuple[float, str]:
    """Compute dynamic CSI 300 target weight and human-readable regime label."""
    if cfg.csi300_mode != "dynamic":
        return cfg.csi300_base, "固定目标"

    if pd.isna(pe_pct):
        return cfg.csi300_base, "中性基准"

    if pe_pct < cfg.pe_deep_thresh or (pe_pct < cfg.pe_deep_thresh + 0.10 and dd60 <= cfg.dd60_deep_thresh):
        return cfg.csi300_max, f"深度低估(PE分位{pe_pct*100:.0f}%/回撤{dd60*100:.1f}%)"
    if pe_pct < cfg.pe_cheap_thresh or (pe_pct < cfg.pe_cheap_thresh + 0.13 and dd60 <= cfg.dd60_cheap_thresh):
        return cfg.csi300_mid_cheap, f"偏低估(PE分位{pe_pct*100:.0f}%/回撤{dd60*100:.1f}%)"
    if pe_pct <= cfg.pe_rich_thresh:
        return cfg.csi300_base, f"中性区间(PE分位{pe_pct*100:.0f}%)"
    return cfg.csi300_min, f"偏高估降仓(PE分位{pe_pct*100:.0f}%)"


def run_backtest(df: pd.DataFrame, cfg: StrategyConfig) -> BacktestResult:
    """Run daily portfolio simulation with realistic fees, cash floor, and trade log."""
    data = df.reset_index(drop=True)
    n = len(data)
    if n < 2:
        raise ValueError("Dataset must contain at least 2 trading days.")

    pe_col = "pe_pct_10y" if cfg.use_10y_pe else "pe_pct_5y"
    cash_daily_ret = (1.0 + cfg.cash_annual_yield) ** (1.0 / 243.0) - 1.0

    # Initial allocation
    init_pe = data.loc[0, pe_col]
    init_dd60 = data.loc[0, "dd60_300"]
    t_div = max(0.0, min(1.0, cfg.div_target))
    t_300, init_regime = compute_target_300(cfg, init_pe, init_dd60)

    has_gold = "tr_gold" in data.columns and pd.notna(data.loc[0, "tr_gold"])
    has_bond = "tr_bond" in data.columns and pd.notna(data.loc[0, "tr_bond"])
    has_ndq = "tr_ndq" in data.columns and pd.notna(data.loc[0, "tr_ndq"])

    t_gold = max(0.0, cfg.gold_target) if has_gold else 0.0
    t_bond = max(0.0, cfg.bond_target) if has_bond else 0.0
    t_ndq = max(0.0, cfg.ndq_target) if has_ndq else 0.0

    # Enforce cash floor and <= 100% total allocation
    if cfg.csi300_mode != "buy_hold":
        max_inv = max(0.0, 1.0 - cfg.cash_floor)
        total_req = t_div + t_300 + t_gold + t_bond + t_ndq
        if total_req > max_inv and total_req > 0:
            scale = max_inv / total_req
            t_div *= scale
            t_300 *= scale
            t_gold *= scale
            t_bond *= scale
            t_ndq *= scale
    else:
        t_300 = max(0.0, min(1.0 - t_div, cfg.csi300_base))
        t_gold = t_bond = t_ndq = 0.0

    vd = cfg.init_capital * t_div * (1.0 - cfg.fee_rate_etf) if t_div > 0 else 0.0
    v3 = cfg.init_capital * t_300 * (1.0 - cfg.fee_rate_etf) if t_300 > 0 else 0.0
    vg = cfg.init_capital * t_gold * (1.0 - cfg.fee_rate_etf) if t_gold > 0 else 0.0
    vb = cfg.init_capital * t_bond * (1.0 - cfg.fee_rate_etf) if t_bond > 0 else 0.0
    vn = cfg.init_capital * t_ndq * (1.0 - cfg.fee_rate_etf) if t_ndq > 0 else 0.0
    vc = cfg.init_capital * max(0.0, 1.0 - t_div - t_300 - t_gold - t_bond - t_ndq)
    total_fees = cfg.init_capital * (t_div + t_300 + t_gold + t_bond + t_ndq) * cfg.fee_rate_etf

    init_nav = vd + v3 + vg + vb + vn + vc
    trade_records = []
    for asset_lbl, wt, reason_txt in [
        ("红利核心", t_div, "初始建仓"),
        ("沪深300(510300)", t_300, f"初始建仓({init_regime})"),
        ("黄金ETF(518880)", t_gold, "初始建仓(全天候)"),
        ("国债ETF(511010)", t_bond, "初始建仓(全天候)"),
        ("纳指ETF(513100)", t_ndq, "初始建仓(全天候)"),
    ]:
        if wt > 0:
            trade_records.append({
                "date": data.loc[0, "date"], "asset": asset_lbl, "side": "买入",
                "amount": cfg.init_capital * wt, "fee": cfg.init_capital * wt * cfg.fee_rate_etf,
                "reason": reason_txt, "nav_after": init_nav, "w300_after": v3 / init_nav,
            })

    init_trade_cnt = len(trade_records)
    units = cfg.init_capital
    total_contributed = cfg.init_capital
    navs = np.zeros(n)
    unit_navs = np.zeros(n)
    w_divs = np.zeros(n)
    w_300s = np.zeros(n)
    w_golds = np.zeros(n)
    w_bonds = np.zeros(n)
    w_ndqs = np.zeros(n)
    w_cashs = np.zeros(n)
    tgt_300s = np.zeros(n)

    turnover_sum = 0.0
    last_ym = (data.loc[0, "date"].year, data.loc[0, "date"].month)

    for i in range(n):
        if i > 0:
            vd *= data.loc[i, "tr_div"] / data.loc[i - 1, "tr_div"]
            v3 *= data.loc[i, "tr_300"] / data.loc[i - 1, "tr_300"]
            if vg > 0 and "tr_gold" in data.columns and pd.notna(data.loc[i, "tr_gold"]) and pd.notna(data.loc[i - 1, "tr_gold"]):
                vg *= data.loc[i, "tr_gold"] / data.loc[i - 1, "tr_gold"]
            if vb > 0 and "tr_bond" in data.columns and pd.notna(data.loc[i, "tr_bond"]) and pd.notna(data.loc[i - 1, "tr_bond"]):
                vb *= data.loc[i, "tr_bond"] / data.loc[i - 1, "tr_bond"]
            if vn > 0 and "tr_ndq" in data.columns and pd.notna(data.loc[i, "tr_ndq"]) and pd.notna(data.loc[i - 1, "tr_ndq"]):
                vn *= data.loc[i, "tr_ndq"] / data.loc[i - 1, "tr_ndq"]
            vc *= (1.0 + cash_daily_ret)

        nav = vd + v3 + vg + vb + vn + vc
        dt = data.loc[i, "date"]
        cur_ym = (dt.year, dt.month)
        is_month_start = (i > 0 and cur_ym != last_ym)
        is_quarter_start = is_month_start and (dt.month in (1, 4, 7, 10))
        last_ym = cur_ym

        # Monthly DCA / salary inflow (unit-trust accounting preserves pure TWR)
        if is_month_start and cfg.monthly_contribution > 0:
            unit_price = nav / units if units > 0 else 1.0
            vc += cfg.monthly_contribution
            units += cfg.monthly_contribution / unit_price
            total_contributed += cfg.monthly_contribution
            nav = vd + v3 + vg + vb + vn + vc

        pe_p = data.loc[i, pe_col]
        dd60 = data.loc[i, "dd60_300"]
        tgt_300, regime_label = compute_target_300(cfg, pe_p, dd60)

        if i > 0 and cfg.csi300_mode != "buy_hold":
            w_d = vd / nav
            w_3 = v3 / nav

            # Rebalance stabilizers (Gold / Bond / Nasdaq) on schedule or band breach
            can_g = cfg.gold_target > 0 and "tr_gold" in data.columns and pd.notna(data.loc[i, "tr_gold"])
            can_b = cfg.bond_target > 0 and "tr_bond" in data.columns and pd.notna(data.loc[i, "tr_bond"])
            can_n = cfg.ndq_target > 0 and "tr_ndq" in data.columns and pd.notna(data.loc[i, "tr_ndq"])

            stab_period = (
                (cfg.rebal_freq == "monthly" and is_month_start)
                or (cfg.rebal_freq == "quarterly" and is_quarter_start)
                or (cfg.monthly_contribution > 0 and is_month_start)
            )
            for can_s, s_tgt, s_val, s_lbl in [
                (can_g, cfg.gold_target, vg, "黄金ETF(518880)"),
                (can_b, cfg.bond_target, vb, "国债ETF(511010)"),
                (can_n, cfg.ndq_target, vn, "纳指ETF(513100)"),
            ]:
                if can_s and (stab_period or abs(s_val / nav - s_tgt) >= cfg.rebal_band):
                    diff_s = nav * s_tgt - s_val
                    if cfg.cashflow_only_rebal and diff_s < 0:
                        continue
                    if diff_s > 0:
                        avail_c = max(0.0, vc - nav * cfg.cash_floor)
                        diff_s = min(diff_s, avail_c)
                    if abs(diff_s) >= cfg.min_trade_amt:
                        fee = abs(diff_s) * cfg.fee_rate_etf
                        if s_lbl.startswith("黄金"):
                            vg += diff_s - fee
                        elif s_lbl.startswith("国债"):
                            vb += diff_s - fee
                        else:
                            vn += diff_s - fee
                        vc -= diff_s
                        total_fees += fee
                        turnover_sum += abs(diff_s) / nav
                        nav = vd + v3 + vg + vb + vn + vc
                        trade_records.append({
                            "date": dt, "asset": s_lbl,
                            "side": "买入" if diff_s > 0 else "卖出",
                            "amount": abs(diff_s), "fee": fee,
                            "reason": "新增资金补低配" if cfg.cashflow_only_rebal else "全天候定期/阈值再平衡",
                            "nav_after": nav, "w300_after": v3 / nav,
                        })

            check_div = (
                (cfg.rebal_freq == "monthly" and is_month_start)
                or (cfg.rebal_freq == "quarterly" and is_quarter_start)
                or (cfg.monthly_contribution > 0 and is_month_start)
                or (abs(w_d - cfg.div_target) >= cfg.rebal_band)
            )

            if cfg.csi300_mode == "dynamic":
                hard_breach_300 = (w_3 >= cfg.csi300_max) or (w_3 <= cfg.csi300_min and tgt_300 > cfg.csi300_min)
                check_300 = is_month_start or hard_breach_300
            else:
                check_300 = (
                    (cfg.rebal_freq == "monthly" and is_month_start)
                    or (cfg.rebal_freq == "quarterly" and is_quarter_start)
                    or (cfg.monthly_contribution > 0 and is_month_start)
                    or (abs(w_3 - tgt_300) >= cfg.rebal_band)
                )

            if check_div and cfg.div_target > 0:
                if abs(vd / nav - cfg.div_target) >= 0.02 or is_quarter_start or (cfg.rebal_freq == "monthly" and is_month_start) or (cfg.monthly_contribution > 0 and is_month_start):
                    diff_div = nav * cfg.div_target - vd
                    if not (cfg.cashflow_only_rebal and diff_div < 0):
                        if diff_div > 0:
                            avail_cash = max(0.0, vc - nav * cfg.cash_floor)
                            diff_div = min(diff_div, avail_cash)
                        if abs(diff_div) >= cfg.min_trade_amt:
                            rate = cfg.fee_rate_etf if diff_div > 0 else cfg.fee_rate_div_sell
                            fee = abs(diff_div) * rate
                            vd += diff_div - fee
                            vc -= diff_div
                            total_fees += fee
                            turnover_sum += abs(diff_div) / nav
                            nav = vd + v3 + vg + vb + vn + vc
                            trade_records.append({
                                "date": dt, "asset": "红利核心",
                                "side": "买入" if diff_div > 0 else "卖出",
                                "amount": abs(diff_div), "fee": fee,
                                "reason": "新增资金补低配" if cfg.cashflow_only_rebal else ("偏离阈值再平衡" if abs(w_d - cfg.div_target) >= cfg.rebal_band else "定期再平衡"),
                                "nav_after": nav, "w300_after": v3 / nav,
                            })

            if check_300 and (tgt_300 > 0 or v3 > 0):
                w_3 = v3 / nav
                min_gap = 0.025 if cfg.csi300_mode == "dynamic" else 0.01
                if abs(w_3 - tgt_300) >= min_gap or w_3 >= cfg.csi300_max or w_3 <= cfg.csi300_min or (cfg.monthly_contribution > 0 and is_month_start):
                    max_300_allowed = max(0.0, nav * (1.0 - cfg.cash_floor) - vd - vg - vb - vn)
                    desired_300 = min(nav * tgt_300, max_300_allowed)
                    diff_300 = desired_300 - v3
                    if not (cfg.cashflow_only_rebal and diff_300 < 0):
                        if diff_300 > 0:
                            avail_cash = max(0.0, vc - nav * cfg.cash_floor)
                            diff_300 = min(diff_300, avail_cash)
                        if abs(diff_300) >= cfg.min_trade_amt:
                            fee = abs(diff_300) * cfg.fee_rate_etf
                            v3 += diff_300 - fee
                            vc -= diff_300
                            total_fees += fee
                            turnover_sum += abs(diff_300) / nav
                            nav = vd + v3 + vg + vb + vn + vc
                            trade_records.append({
                                "date": dt, "asset": "沪深300(510300)",
                                "side": "买入" if diff_300 > 0 else "卖出",
                                "amount": abs(diff_300), "fee": fee,
                                "reason": "新增资金补低配" if cfg.cashflow_only_rebal else (regime_label if cfg.csi300_mode == "dynamic" else "定期/阈值再平衡"),
                                "nav_after": nav, "w300_after": v3 / nav,
                            })

        nav = vd + v3 + vg + vb + vn + vc
        navs[i] = nav
        unit_navs[i] = nav / units if units > 0 else 1.0
        w_divs[i] = vd / nav
        w_300s[i] = v3 / nav
        w_golds[i] = vg / nav
        w_bonds[i] = vb / nav
        w_ndqs[i] = vn / nav
        w_cashs[i] = vc / nav
        tgt_300s[i] = tgt_300

    daily = pd.DataFrame({
        "date": data["date"],
        "nav": navs,
        "unit_nav": unit_navs,
        "w_div": w_divs,
        "w_300": w_300s,
        "w_gold": w_golds,
        "w_bond": w_bonds,
        "w_ndq": w_ndqs,
        "w_cash": w_cashs,
        "tgt_300": tgt_300s,
        "pe_ttm": data["pe_ttm"],
        "pe_pct": data[pe_col],
        "dd60_300": data["dd60_300"],
    })
    daily["cummax"] = daily["unit_nav"].cummax()
    daily["drawdown"] = daily["unit_nav"] / daily["cummax"] - 1.0

    # Pure Time-Weighted Return metrics (unaffected by monthly DCA inflows)
    s = daily.set_index("date")["unit_nav"]
    years = max((daily["date"].iloc[-1] - daily["date"].iloc[0]).days / 365.25, 1e-6)
    total_return = s.iloc[-1] / s.iloc[0] - 1.0
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0
    max_dd_idx = daily["drawdown"].idxmin()
    max_dd = float(daily.loc[max_dd_idx, "drawdown"])
    max_dd_date = daily.loc[max_dd_idx, "date"].strftime("%Y-%m-%d")
    peak_slice = daily.loc[:max_dd_idx]
    max_dd_peak_date = peak_slice.loc[peak_slice["unit_nav"].idxmax(), "date"].strftime("%Y-%m-%d")

    rets = s.pct_change().dropna()
    vol = float(rets.std() * np.sqrt(243)) if len(rets) > 1 else 0.0
    sharpe = (cagr - cfg.cash_annual_yield) / vol if vol > 0 else 0.0
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    yr = s.resample("YE").last().pct_change()
    yr.iloc[0] = s.resample("YE").last().iloc[0] / s.iloc[0] - 1.0
    yr.index = yr.index.year

    # Monthly returns pivot table
    m_end = s.resample("ME").last()
    m_ret = m_end.pct_change()
    m_ret.iloc[0] = m_end.iloc[0] / s.iloc[0] - 1.0
    m_df = pd.DataFrame({"year": m_ret.index.year, "month": m_ret.index.month, "ret": m_ret.values})
    monthly_matrix = m_df.pivot(index="year", columns="month", values="ret")

    trades_df = pd.DataFrame(trade_records)
    metrics = {
        "total_return": float(total_return),
        "cagr": float(cagr),
        "max_dd": max_dd,
        "max_dd_date": max_dd_date,
        "max_dd_peak_date": max_dd_peak_date,
        "volatility": vol,
        "sharpe": float(sharpe),
        "calmar": float(calmar),
        "win_years": int((yr > 0).sum()),
        "total_years": int(len(yr)),
        "total_fees": float(total_fees),
        "trade_count": max(0, len(trades_df) - init_trade_cnt),
        "annual_turnover": float(turnover_sum / years),
        "avg_w_div": float(np.mean(w_divs)),
        "avg_w_300": float(np.mean(w_300s)),
        "avg_w_cash": float(np.mean(w_cashs)),
        "total_contributed": float(total_contributed),
        "net_profit": float(navs[-1] - total_contributed),
        "end_nav": float(navs[-1]),
    }

    return BacktestResult(
        config=cfg,
        daily=daily,
        trades=trades_df,
        metrics=metrics,
        yearly_returns=yr,
        monthly_matrix=monthly_matrix,
    )
