import sys
import numpy as np
import pandas as pd
import yfinance as yf

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.data_loader import load_market_dataset

top10 = [
    ("600900.SS", "长江电力"),
    ("300750.SZ", "宁德时代"),
    ("601899.SS", "紫金矿业"),
    ("600938.SS", "中国海油"),
    ("600276.SS", "恒瑞医药"),
    ("300760.SZ", "迈瑞医疗"),
    ("600660.SS", "福耀玻璃"),
    ("600309.SS", "万华化学"),
    ("002415.SZ", "海康威视"),
    ("002352.SZ", "顺丰控股"),
]

syms = [s for s, _ in top10]
raw = yf.download(syms, start="2018-05-01", end="2026-12-02", auto_adjust=True, progress=False)["Close"]
raw.index = pd.to_datetime(raw.index).tz_localize(None)
raw = raw.sort_index()

# Build equal-weighted quarterly-rebalanced Top-10 index (handles IPO dates cleanly, e.g. 600938 listed 2022-04, 300760 listed 2018-10, 300750 listed 2018-06)
dates = raw.index
rets = raw.pct_change()
nav = [1.0]
for i in range(1, len(dates)):
    valid = rets.iloc[i].dropna()
    r = valid.mean() if len(valid) > 0 else 0.0
    nav.append(nav[-1] * (1.0 + r))
s_top10 = pd.Series(nav, index=dates, name="tr_top10")

# Align with our 8.5Y dataset (2018-05-26 -> 2026-11-30) + Gold/Bond
df = load_market_dataset(div_source="ALL_WEATHER_13Y")
df = df[df["date"] >= "2018-05-26"].copy()
df = df.merge(s_top10.rename("tr_top10"), left_on="date", right_index=True, how="inner").reset_index(drop=True)

CASH_DAILY = (1.018 ** (1.0 / 243.0)) - 1.0
FEE = 0.0005  # higher fee allowance for stocks

def sim_blend(data, weights):
    d = data.reset_index(drop=True)
    cols = list(weights.keys())
    vals = {c: 1e6 * w * (1 - FEE) for c, w in weights.items()}
    vc = 1e6 * max(0.0, 1.0 - sum(weights.values()))
    navs = []
    last_m = None
    for i in range(len(d)):
        if i > 0:
            for c in cols:
                vals[c] *= d.loc[i, c] / d.loc[i-1, c]
            vc *= (1 + CASH_DAILY)
        nav_cur = sum(vals.values()) + vc
        dt = d.loc[i, "date"]
        cur_m = (dt.year, dt.month)
        is_q = (last_m is not None and cur_m != last_m and dt.month in (1, 4, 7, 10))
        last_m = cur_m
        if i > 0 and is_q:
            for c, w in weights.items():
                diff = nav_cur * w - vals[c]
                if abs(diff) >= 5000:
                    vals[c] += diff - abs(diff) * FEE
                    vc -= diff
        navs.append(sum(vals.values()) + vc)
    s = pd.Series(navs, index=d["date"])
    yrs = (d["date"].iloc[-1] - d["date"].iloc[0]).days / 365.25
    tot = s.iloc[-1]/s.iloc[0] - 1
    cagr = (s.iloc[-1]/s.iloc[0])**(1/yrs) - 1
    dd = (s/s.cummax() - 1).min()
    vol = s.pct_change().dropna().std() * np.sqrt(243)
    sh = (cagr - 0.018)/vol
    yr = s.resample("YE").last().pct_change()
    yr.iloc[0] = s.resample("YE").last().iloc[0]/s.iloc[0] - 1
    return tot, cagr, dd, vol, sh, {k.year: v for k, v in yr.items()}

print(f"=== 8.5Y COMPARISON ({df['date'].iloc[0].strftime('%Y-%m-%d')} -> {df['date'].iloc[-1].strftime('%Y-%m-%d')}, {len(df)} days) ===")
for lbl, w in [
    ("100% 沪深300全收益 (基准)", {"tr_300": 1.0}),
    ("100% 红利低波100全收益", {"tr_div": 1.0}),
    ("100% 沪深300精选10强 (含后视镜偏差参考)", {"tr_top10": 1.0}),
    ("50%红利 + 20%沪深300ETF + 30%现金", {"tr_div": 0.50, "tr_300": 0.20}),
    ("50%红利 + 20%沪深精选10强 + 30%现金", {"tr_div": 0.50, "tr_top10": 0.20}),
    ("45%红利 + 20%沪深精选10强 + 15%黄金 + 20%国债", {"tr_div": 0.45, "tr_top10": 0.20, "tr_gold": 0.15, "tr_bond": 0.20}),
]:
    tot, cagr, dd, vol, sh, yr = sim_blend(df, w)
    print(f"{lbl:44s} | Tot:{tot*100:+6.1f}% CAGR:{cagr*100:+5.2f}% MaxDD:{dd*100:6.2f}% Vol:{vol*100:5.2f}% Sharpe:{sh:.2f}")
    print("  分年:", " | ".join(f"{y}:{v*100:+.1f}%" for y, v in yr.items()))
