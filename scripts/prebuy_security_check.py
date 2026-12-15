import warnings
warnings.filterwarnings("ignore")
import yfinance as yf
import pandas as pd
import numpy as np

CANDS = [
    ("002352", "002352.SZ", "顺丰控股", "方案A-高端物流"),
    ("002001", "002001.SZ", "新和成", "方案A-精细化工"),
    ("600660", "600660.SS", "福耀玻璃", "方案A-汽玻出海"),
    ("601899", "601899.SS", "紫金矿业", "方案A-铜金资源"),
    ("600461", "600461.SS", "洪城环境", "红利核心-水务"),
    ("600757", "600757.SS", "长江传媒", "红利核心-传媒"),
    ("600036", "600036.SS", "招商银行", "红利核心-银行"),
]

def calc_rsi(series, period=6):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

rows = []
for code, sym, name, tag in CANDS:
    h = yf.Ticker(sym).history(period="2y", auto_adjust=True)
    c = h["Close"].dropna()
    last = float(c.iloc[-1])
    ret_10d = (last / float(c.iloc[-11]) - 1) * 100
    ret_20d = (last / float(c.iloc[-21]) - 1) * 100
    ret_30d = (last / float(c.iloc[-31]) - 1) * 100  # ~6 weeks
    ma20 = float(c.rolling(20).mean().iloc[-1])
    ma60 = float(c.rolling(60).mean().iloc[-1])
    ma250 = float(c.rolling(250).mean().iloc[-1])
    std20 = float(c.rolling(20).std().iloc[-1])
    boll_up = ma20 + 2 * std20
    boll_lo = ma20 - 2 * std20
    boll_pos = (last - boll_lo) / (boll_up - boll_lo) * 100 if boll_up > boll_lo else 50.0
    bias20 = (last / ma20 - 1) * 100
    rsi6 = float(calc_rsi(c, 6).iloc[-1])
    rsi14 = float(calc_rsi(c, 14).iloc[-1])
    rows.append({
        "code": code, "name": name, "tag": tag,
        "price": round(last, 2), "lot": round(last * 100, 0),
        "ret_10d": round(ret_10d, 1), "ret_20d": round(ret_20d, 1), "ret_6w": round(ret_30d, 1),
        "rsi6": round(rsi6, 1), "rsi14": round(rsi14, 1),
        "bias20": round(bias20, 1), "boll_pos": round(boll_pos, 0),
        "vs_ma60": round((last/ma60 - 1)*100, 1), "vs_ma250": round((last/ma250 - 1)*100, 1),
    })

df = pd.DataFrame(rows)
print(df.to_string(index=False))
