"""Verify external trading strategies against local & live A-share data.

Covers:
1. Zhihu dip-buy (+15% take-profit) strategy backtest on 2019-2026 CSI 300 TR.
2. Live SZSE market average PE thermometer + 13.3Y CSI 300 / 5Y Treasury seesaw backtest.
3. 5-year adjusted return comparison: large-cap low-PE traps vs large-cap quality low-PE.
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.data_loader import load_market_dataset


def verify_dip_buy_strategy() -> None:
    print("=== 1. Dip-buy (+15% take-profit) on 2019-2026 CSI 300 TR ===")
    df = load_market_dataset(div_source="H20955_21Y")
    df = df[df["date"] >= "2019-01-01"].reset_index(drop=True)
    yrs = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25
    for dd_th in [-0.08, -0.10, -0.12, -0.15]:
        in_pos, entry, cash, shares, trades, max_nav, max_dd, held = False, 0.0, 1.0, 0.0, 0, 1.0, 0.0, 0
        for _, r in df.iterrows():
            p = r["tr_300"]
            if not in_pos and r["dd60_300"] <= dd_th:
                in_pos, entry, shares, cash, trades = True, p, cash / p, 0.0, trades + 1
            elif in_pos:
                held += 1
                if p / entry - 1 >= 0.15:
                    cash, shares, in_pos = shares * p, 0.0, False
            nav = cash + shares * p
            max_nav = max(max_nav, nav)
            max_dd = min(max_dd, nav / max_nav - 1)
        end_nav = cash + shares * df["tr_300"].iloc[-1]
        cagr = end_nav ** (1 / yrs) - 1
        print(
            f"  dd60<={dd_th*100:.0f}% / +15% TP: Tot={(end_nav-1)*100:+.1f}%, "
            f"CAGR={cagr*100:+.2f}%, MaxDD={max_dd*100:.1f}%, Trades={trades}, InMarket={held/len(df)*100:.0f}%"
        )


def verify_szse_pe_and_bond_seesaw() -> None:
    print("\n=== 2. SZSE Market Average PE + 13.3Y CSI 300 / Bond Seesaw ===")
    try:
        sz = ak.stock_market_pe_lg(symbol="深证")
        print("Latest SZSE average PE:")
        print(sz.tail(5).to_string(index=False))
    except Exception as exc:
        print(f"SZSE PE fetch skipped ({exc})")

    df = load_market_dataset(div_source="ALL_WEATHER_13Y")
    pe_col = [c for c in df.columns if "pe_pct" in c][0]
    yrs = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25
    for lo, hi in [(0.30, 0.70), (0.35, 0.75), (0.25, 0.80)]:
        in_stock, nav, max_nav, max_dd, switches = True, 1.0, 1.0, 0.0, 0
        for i in range(1, len(df)):
            pe_p = df[pe_col].iloc[i - 1]
            if not in_stock and pe_p <= lo:
                in_stock, switches = True, switches + 1
            elif in_stock and pe_p >= hi:
                in_stock, switches = False, switches + 1
            r = (
                df["tr_300"].iloc[i] / df["tr_300"].iloc[i - 1] - 1
                if in_stock
                else df["tr_bond"].iloc[i] / df["tr_bond"].iloc[i - 1] - 1
            )
            nav *= 1 + r
            max_nav = max(max_nav, nav)
            max_dd = min(max_dd, nav / max_nav - 1)
        cagr = nav ** (1 / yrs) - 1
        print(
            f"  Seesaw (Buy<={lo*100:.0f}% / Sell>={hi*100:.0f}%): "
            f"EndNAV={nav:.3f}, CAGR={cagr*100:+.2f}%, MaxDD={max_dd*100:.1f}%, Switches={switches}"
        )


def verify_low_pe_traps() -> None:
    print("\n=== 3. 5Y Real Adjusted Returns: Low-PE Traps vs Quality Low-PE ===")
    stocks = [
        ("sz000002", "万科A", "大盘低PE陷阱(地产)"),
        ("sh600383", "金地集团", "中盘低PE陷阱(地产)"),
        ("sh601919", "中远海控", "周期顶点低PE(航运)"),
        ("sh601668", "中国建筑", "大盘低PE建筑央企"),
        ("sh600016", "民生银行", "大盘低PE问题银行"),
        ("sh600019", "宝钢股份", "大盘低PE钢铁"),
        ("sh600036", "招商银行", "大盘高质量低PE(银行)"),
        ("sh601398", "工商银行", "大盘高质量低PE(大行)"),
        ("sz002001", "新和成", "大盘高质量低PE(精细化工)"),
        ("sh600660", "福耀玻璃", "大盘高质量低PE(汽玻)"),
        ("sh600900", "长江电力", "大盘高质量低PE(水电)"),
    ]
    rows = []
    for sym, name, grp in stocks:
        try:
            df = ak.stock_zh_a_hist_tx(symbol=sym, start_date="20211215", end_date="20261215", adjust="qfq")
            c = pd.to_numeric(df["close"], errors="coerce").dropna()
            r5 = (c.iloc[-1] / c.iloc[0] - 1) * 100
            dd = (c / c.cummax() - 1).min() * 100
            rows.append({"股票": name, "类型": grp, "近5年复权涨跌%": round(r5, 1), "近5年最大回撤%": round(dd, 1)})
        except Exception as exc:
            print(f"  {name} skipped: {exc}")
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))


def verify_dividend_drawdown_buy() -> None:
    print("\n=== 4. 15Y Drawdown Buying Win Rates: Dividend Low-Vol 100 vs CSI 300 ===")
    df = load_market_dataset(div_source="H20955_21Y")
    df = df[df["date"] >= "2011-01-01"].reset_index(drop=True)
    for name, col in [("红利低波100全收益", "tr_div"), ("沪深300全收益", "tr_300")]:
        s = df[col]
        hi250 = s.rolling(250, min_periods=60).max()
        dd250 = s / hi250 - 1
        fwd1y = s.shift(-250) / s - 1
        fwd3y = s.shift(-750) / s - 1
        print(f"  [{name}] 最新距250日高点: {dd250.iloc[-1]*100:.1f}%")
        for th in [-0.08, -0.10, -0.12, -0.15, -0.20]:
            idxs, last_i = [], -999
            for i in range(len(df)):
                if dd250.iloc[i] <= th and i - last_i >= 60:
                    idxs.append(i)
                    last_i = i
            f1, f3 = fwd1y.iloc[idxs].dropna(), fwd3y.iloc[idxs].dropna()
            if len(f1) > 0:
                w1, med1, min1 = (f1 > 0).mean() * 100, f1.median() * 100, f1.min() * 100
                w3 = (f3 > 0).mean() * 100 if len(f3) > 0 else float("nan")
                med3 = f3.median() * 100 if len(f3) > 0 else float("nan")
                min3 = f3.min() * 100 if len(f3) > 0 else float("nan")
                print(
                    f"    dd250<={th*100:3.0f}% (n={len(idxs):2d}): "
                    f"1Y win={w1:5.1f}% med={med1:+5.1f}% min={min1:+6.1f}% | "
                    f"3Y win={w3:5.1f}% med={med3:+5.1f}% min={min3:+6.1f}%"
                )


def verify_csi300_pe_timing() -> None:
    print("\n=== 5. 16Y CSI 300 Buying Timing: Drawdown vs PE-TTM vs Dual-Filter ===")
    df = load_market_dataset(div_source="H20955_21Y")
    df = df[df["date"] >= "2010-01-01"].reset_index(drop=True)
    s, pe, pe_p = df["tr_300"], df["pe_ttm"], df["pe_pct_5y"]
    dd250 = s / s.rolling(250, min_periods=60).max() - 1
    fwd1y, fwd3y = s.shift(-250) / s - 1, s.shift(-750) / s - 1
    conds = [
        ("dd250 <= -15% (only)", dd250 <= -0.15),
        ("PE-TTM <= 11.5", pe <= 11.5),
        ("PE-TTM <= 11.0", pe <= 11.0),
        ("PE-TTM <= 10.5", pe <= 10.5),
        ("dd250 <= -15% & PE <= 11.5", (dd250 <= -0.15) & (pe <= 11.5)),
        ("dd250 <= -20% & PE <= 11.0", (dd250 <= -0.20) & (pe <= 11.0)),
        ("PE-TTM >= 13.0 (high warning)", pe >= 13.0),
        ("5Y PE pct >= 70% (high warning)", pe_p >= 0.70),
    ]
    for label, cond in conds:
        idxs, last_i = [], -999
        for i in range(len(df)):
            if bool(cond.iloc[i]) and i - last_i >= 60:
                idxs.append(i)
                last_i = i
        f1, f3 = fwd1y.iloc[idxs].dropna(), fwd3y.iloc[idxs].dropna()
        if len(f1) > 0:
            w1, med1, min1 = (f1 > 0).mean() * 100, f1.median() * 100, f1.min() * 100
            w3 = (f3 > 0).mean() * 100 if len(f3) > 0 else float("nan")
            med3 = f3.median() * 100 if len(f3) > 0 else float("nan")
            min3 = f3.min() * 100 if len(f3) > 0 else float("nan")
            print(
                f"  {label:32s} (n={len(idxs):2d}): "
                f"1Y win={w1:5.1f}% med={med1:+5.1f}% min={min1:+6.1f}% | "
                f"3Y win={w3:5.1f}% med={med3:+5.1f}% min={min3:+6.1f}%"
            )


def verify_dividend_40d_spread() -> None:
    print("\n=== 6. 21Y Dividend 40-Day Spread Overheat Exit (IS + OOS) ===")
    df = load_market_dataset(div_source="H00922_22Y")
    df["spread40"] = df["tr_div"].pct_change(40) - df["tr_300"].pct_change(40)
    for label, start, end in [
        ("2014-2026 (IS)", "2014-01-01", "2026-12-31"),
        ("2006-2013 (OOS)", "2006-01-01", "2013-12-31"),
        ("2006-2026 (21Y)", "2006-01-01", "2026-12-31"),
    ]:
        sub = df[(df["date"] >= start) & (df["date"] <= end)].dropna(subset=["spread40"]).reset_index(drop=True)
        yrs = (sub["date"].iloc[-1] - sub["date"].iloc[0]).days / 365.25
        bh = sub["tr_div"] / sub["tr_div"].iloc[0]
        bh_cagr = (bh.iloc[-1] ** (1 / yrs) - 1) * 100
        bh_dd = (bh / bh.cummax() - 1).min() * 100
        print(f"  [{label}] Buy&Hold H00922: CAGR={bh_cagr:+.2f}%, MaxDD={bh_dd:.1f}%")
        for buy_th, sell_th in [(0.0, 0.08), (-0.01, 0.08), (0.0, 0.10)]:
            in_pos, nav, max_n, max_dd, trades, cash_days = True, 1.0, 1.0, 0.0, 0, 0
            for i in range(1, len(sub)):
                sp = sub["spread40"].iloc[i - 1]
                if in_pos and sp >= sell_th:
                    in_pos, nav, trades = False, nav * (1 - 0.0005), trades + 1
                elif not in_pos and sp <= buy_th:
                    in_pos, nav, trades = True, nav * (1 - 0.0005), trades + 1
                if in_pos:
                    nav *= sub["tr_div"].iloc[i] / sub["tr_div"].iloc[i - 1]
                else:
                    nav *= 1 + 0.018 / 252
                    cash_days += 1
                max_n = max(max_n, nav)
                max_dd = min(max_dd, nav / max_n - 1)
            cagr = (nav ** (1 / yrs) - 1) * 100
            print(
                f"    ({buy_th*100:+.0f}%, {sell_th*100:+.0f}%): CAGR={cagr:+.2f}% "
                f"(excess {cagr-bh_cagr:+.2f}%), MaxDD={max_dd*100:.1f}%, trades={trades}, cash={cash_days/len(sub)*100:.0f}%"
            )


if __name__ == "__main__":
    verify_dip_buy_strategy()
    verify_szse_pe_and_bond_seesaw()
    verify_low_pe_traps()
    verify_dividend_drawdown_buy()
    verify_csi300_pe_timing()
    verify_dividend_40d_spread()
