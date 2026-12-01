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

    # Enforce cash floor on initial deployment (unless pure 100% benchmark)
    if cfg.csi300_mode != "buy_hold":
        max_eq = max(0.0, 1.0 - cfg.cash_floor)
        if t_div + t_300 > max_eq:
            t_300 = max(0.0, max_eq - t_div)
    else:
        t_300 = max(0.0, min(1.0 - t_div, cfg.csi300_base))

    vd = cfg.init_capital * t_div * (1.0 - cfg.fee_rate_etf) if t_div > 0 else 0.0
    v3 = cfg.init_capital * t_300 * (1.0 - cfg.fee_rate_etf) if t_300 > 0 else 0.0
    vc = cfg.init_capital * (1.0 - t_div - t_300)
    total_fees = cfg.init_capital * (t_div + t_300) * cfg.fee_rate_etf

    trade_records = []
    if t_div > 0:
        trade_records.append({
            "date": data.loc[0, "date"], "asset": "红利核心", "side": "买入",
            "amount": cfg.init_capital * t_div, "fee": cfg.init_capital * t_div * cfg.fee_rate_etf,
            "reason": "初始建仓", "nav_after": vd + v3 + vc, "w300_after": v3 / (vd + v3 + vc)
        })
    if t_300 > 0:
        trade_records.append({
            "date": data.loc[0, "date"], "asset": "沪深300(510300)", "side": "买入",
            "amount": cfg.init_capital * t_300, "fee": cfg.init_capital * t_300 * cfg.fee_rate_etf,
            "reason": f"初始建仓({init_regime})", "nav_after": vd + v3 + vc, "w300_after": v3 / (vd + v3 + vc)
        })

    navs = np.zeros(n)
    w_divs = np.zeros(n)
    w_300s = np.zeros(n)
    w_cashs = np.zeros(n)
    tgt_300s = np.zeros(n)

    turnover_sum = 0.0
    last_ym = (data.loc[0, "date"].year, data.loc[0, "date"].month)

    for i in range(n):
        if i > 0:
            vd *= data.loc[i, "tr_div"] / data.loc[i - 1, "tr_div"]
            v3 *= data.loc[i, "tr_300"] / data.loc[i - 1, "tr_300"]
            vc *= (1.0 + cash_daily_ret)

        nav = vd + v3 + vc
        dt = data.loc[i, "date"]
        cur_ym = (dt.year, dt.month)
        is_month_start = (i > 0 and cur_ym != last_ym)
        is_quarter_start = is_month_start and (dt.month in (1, 4, 7, 10))
        last_ym = cur_ym

        pe_p = data.loc[i, pe_col]
        dd60 = data.loc[i, "dd60_300"]
        tgt_300, regime_label = compute_target_300(cfg, pe_p, dd60)

        if i > 0 and cfg.csi300_mode != "buy_hold":
            w_d = vd / nav
            w_3 = v3 / nav

            # Decide if we check Dividend Core rebalance
            check_div = (
                (cfg.rebal_freq == "monthly" and is_month_start)
                or (cfg.rebal_freq == "quarterly" and is_quarter_start)
                or (abs(w_d - t_div) >= cfg.rebal_band)
            )

            # Decide if we check CSI 300 rebalance
            if cfg.csi300_mode == "dynamic":
                hard_breach_300 = (w_3 >= cfg.csi300_max) or (w_3 <= cfg.csi300_min and tgt_300 > cfg.csi300_min)
                check_300 = is_month_start or hard_breach_300
            else:
                check_300 = (
                    (cfg.rebal_freq == "monthly" and is_month_start)
                    or (cfg.rebal_freq == "quarterly" and is_quarter_start)
                    or (abs(w_3 - tgt_300) >= cfg.rebal_band)
                )

            if check_div and t_div > 0:
                if abs(w_d - t_div) >= 0.02 or is_quarter_start or (cfg.rebal_freq == "monthly" and is_month_start):
                    diff_div = nav * t_div - vd
                    # Respect cash floor when buying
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
                        nav = vd + v3 + vc
                        trade_records.append({
                            "date": dt, "asset": "红利核心",
                            "side": "买入" if diff_div > 0 else "卖出",
                            "amount": abs(diff_div), "fee": fee,
                            "reason": "偏离阈值再平衡" if abs(w_d - t_div) >= cfg.rebal_band else "定期再平衡",
                            "nav_after": nav, "w300_after": v3 / nav,
                        })

            if check_300 and (tgt_300 > 0 or v3 > 0):
                w_3 = v3 / nav
                min_gap = 0.025 if cfg.csi300_mode == "dynamic" else 0.01
                if abs(w_3 - tgt_300) >= min_gap or w_3 >= cfg.csi300_max or w_3 <= cfg.csi300_min:
                    max_300_allowed = max(0.0, nav * (1.0 - cfg.cash_floor) - vd)
                    desired_300 = min(nav * tgt_300, max_300_allowed)
                    diff_300 = desired_300 - v3
                    if abs(diff_300) >= cfg.min_trade_amt:
                        fee = abs(diff_300) * cfg.fee_rate_etf
                        v3 += diff_300 - fee
                        vc -= diff_300
                        total_fees += fee
                        turnover_sum += abs(diff_300) / nav
                        nav = vd + v3 + vc
                        trade_records.append({
                            "date": dt, "asset": "沪深300(510300)",
                            "side": "买入" if diff_300 > 0 else "卖出",
                            "amount": abs(diff_300), "fee": fee,
                            "reason": regime_label if cfg.csi300_mode == "dynamic" else "定期/阈值再平衡",
                            "nav_after": nav, "w300_after": v3 / nav,
                        })

        nav = vd + v3 + vc
        navs[i] = nav
        w_divs[i] = vd / nav
        w_300s[i] = v3 / nav
        w_cashs[i] = vc / nav
        tgt_300s[i] = tgt_300

    daily = pd.DataFrame({
        "date": data["date"],
        "nav": navs,
        "w_div": w_divs,
        "w_300": w_300s,
        "w_cash": w_cashs,
        "tgt_300": tgt_300s,
        "pe_ttm": data["pe_ttm"],
        "pe_pct": data[pe_col],
        "dd60_300": data["dd60_300"],
    })
    daily["cummax"] = daily["nav"].cummax()
    daily["drawdown"] = daily["nav"] / daily["cummax"] - 1.0

    # Metrics
    s = daily.set_index("date")["nav"]
    years = max((daily["date"].iloc[-1] - daily["date"].iloc[0]).days / 365.25, 1e-6)
    total_return = s.iloc[-1] / s.iloc[0] - 1.0
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0
    max_dd_idx = daily["drawdown"].idxmin()
    max_dd = float(daily.loc[max_dd_idx, "drawdown"])
    max_dd_date = daily.loc[max_dd_idx, "date"].strftime("%Y-%m-%d")
    peak_slice = daily.loc[:max_dd_idx]
    max_dd_peak_date = peak_slice.loc[peak_slice["nav"].idxmax(), "date"].strftime("%Y-%m-%d")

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
        "trade_count": max(0, len(trades_df) - (2 if t_div > 0 and t_300 > 0 else 1)),
        "annual_turnover": float(turnover_sum / years),
        "avg_w_div": float(np.mean(w_divs)),
        "avg_w_300": float(np.mean(w_300s)),
        "avg_w_cash": float(np.mean(w_cashs)),
        "end_nav": float(s.iloc[-1]),
    }

    return BacktestResult(
        config=cfg,
        daily=daily,
        trades=trades_df,
        metrics=metrics,
        yearly_returns=yr,
        monthly_matrix=monthly_matrix,
    )
