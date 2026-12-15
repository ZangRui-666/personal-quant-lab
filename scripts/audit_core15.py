import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.fundamental import CORE_15_WATCHLIST, fetch_stock_financial_summary

for item in CORE_15_WATCHLIST:
    code = item["代码"]
    name = item["名称"]
    ind = item["行业"]
    try:
        recent, checks = fetch_stock_financial_summary(code)
        period = str(recent.iloc[0, 0])
        summary = " | ".join(f"{c['维度'].split('.')[0]}:{c['状态']}({c['最新数值']})" for c in checks)
        print(f"{code} {name:6s} [{ind:5s}] ({period}) => {summary}", flush=True)
    except Exception as e:
        print(f"{code} {name:6s} [ERR]: {e}", flush=True)
    time.sleep(0.25)
