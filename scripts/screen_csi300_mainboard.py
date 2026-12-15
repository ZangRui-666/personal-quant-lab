import warnings
warnings.filterwarnings("ignore")
import akshare as ak
import yfinance as yf
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor

NEW_20 = [
    ("600031", "sh600031", "600031.SS", "三一重工", "工程机械出海"),
    ("000338", "sz000338", "000338.SZ", "潍柴动力", "动力装备/数据中心发电"),
    ("601766", "sh601766", "601766.SS", "中国中车", "轨交装备"),
    ("002028", "sz002028", "002028.SZ", "思源电气", "电力设备出海"),
    ("002050", "sz002050", "002050.SZ", "三花智控", "热管理/机器人部件"),
    ("601100", "sh601100", "601100.SS", "恒立液压", "核心液压件"),
    ("002179", "sz002179", "002179.SZ", "中航光电", "高端连接器"),
    ("600066", "sh600066", "600066.SS", "宇通客车", "客车出海"),
    ("002027", "sz002027", "002027.SZ", "分众传媒", "梯媒垄断"),
    ("603288", "sh603288", "603288.SS", "海天味业", "调味品龙头"),
    ("002311", "sz002311", "002311.SZ", "海大集团", "饲料龙头"),
    ("002001", "sz002001", "002001.SZ", "新和成", "精细化工/营养品"),
    ("605117", "sh605117", "605117.SS", "德业股份", "逆变器出海"),
    ("000063", "sz000063", "000063.SZ", "中兴通讯", "通信设备"),
    ("600522", "sh600522", "600522.SS", "中天科技", "海风/电网光缆"),
    ("002353", "sz002353", "002353.SZ", "杰瑞股份", "油气装备出海"),
    ("600886", "sh600886", "600886.SS", "国投电力", "水火电公用"),
    ("000425", "sz000425", "000425.SZ", "徐工机械", "工程机械"),
    ("000792", "sz000792", "000792.SZ", "盐湖股份", "钾肥/盐湖提锂"),
    ("000568", "sz000568", "000568.SZ", "泸州老窖", "高端白酒"),
]

EXISTING_17 = [
    # 13 Dividend Core stocks
    ("600036", "600036.SS", "招商银行", "红利核心-银行", True),
    ("601838", "601838.SS", "成都银行", "红利核心-银行", True),
    ("601398", "601398.SS", "工商银行", "红利核心-银行", True),
    ("600941", "600941.SS", "中国移动", "红利核心-通信", True),
    ("601728", "601728.SS", "中国电信", "红利核心-通信", True),
    ("600377", "600377.SS", "宁沪高速", "红利核心-交通", True),
    ("600018", "600018.SS", "上港集团", "红利核心-交通", True),
    ("600461", "600461.SS", "洪城环境", "红利核心-水务(未建仓)", False),
    ("000333", "000333.SZ", "美的集团", "红利核心-家电(控上限)", True),
    ("600887", "600887.SS", "伊利股份", "红利核心-消费", True),
    ("600600", "600600.SS", "青岛啤酒", "红利核心-消费", True),
    ("000538", "000538.SZ", "云南白药", "红利核心-医药", True),
    ("600757", "600757.SS", "长江传媒", "红利核心-传媒", True),
    # 4 Clean Main-Board Plan A stocks
    ("002352", "002352.SZ", "顺丰控股", "方案A-高端物流", False),
    ("600660", "600660.SS", "福耀玻璃", "方案A-汽玻出海", False),
    ("601899", "601899.SS", "紫金矿业", "方案A-铜金资源", False),
    ("002415", "002415.SZ", "海康威视", "方案A-安防AIoT", False),
]

def to_f(val):
    if val is None or pd.isna(val):
        return 0.0
    s = str(val).replace(",", "").replace("%", "").strip()
    if s in ("", "--", "False", "None", "nan"):
        return 0.0
    mult = 1.0
    if s.endswith("亿"):
        mult = 1e8; s = s[:-1]
    elif s.endswith("万"):
        mult = 1e4; s = s[:-1]
    try:
        return float(s) * mult
    except Exception:
        return 0.0

def get_val(row, candidates):
    for c in candidates:
        if c in row.index and pd.notna(row[c]):
            return to_f(row[c])
    return 0.0

def get_baidu_val(code, indicator):
    try:
        df = ak.stock_zh_valuation_baidu(symbol=code, indicator=indicator, period="近五年")
        if df is not None and not df.empty:
            vals = pd.to_numeric(df["value"], errors="coerce").dropna()
            if len(vals) > 10:
                curr = float(vals.iloc[-1])
                med = float(vals.median())
                pct = float((vals <= curr).mean() * 100.0)
                return curr, med, pct
    except Exception:
        pass
    return np.nan, np.nan, np.nan

def get_yf_stats(yf_sym):
    try:
        t = yf.Ticker(yf_sym)
        hist = t.history(period="5y", auto_adjust=True)
        price = dd_52w = dd_5y = ret_1y = div_y = np.nan
        if hist is not None and not hist.empty:
            c = hist["Close"].dropna()
            price = float(c.iloc[-1])
            dd_5y = (price / float(c.max()) - 1.0) * 100.0
            c1y = c.iloc[-252:] if len(c) >= 252 else c
            dd_52w = (price / float(c1y.max()) - 1.0) * 100.0
            if len(c) >= 252:
                ret_1y = (price / float(c.iloc[-252]) - 1.0) * 100.0
        info = t.info or {}
        if info.get("dividendYield") is not None:
            dy = float(info["dividendYield"])
            div_y = dy if dy > 0.25 else dy * 100.0
        return price, dd_52w, dd_5y, ret_1y, div_y
    except Exception:
        return np.nan, np.nan, np.nan, np.nan, np.nan

def audit_new_candidate(item):
    code, sina_sym, yf_sym, name, sector = item
    pe, pe_med, pe_pct = get_baidu_val(code, "市盈率(TTM)")
    pb, pb_med, pb_pct = get_baidu_val(code, "市净率")
    price, dd_52w, dd_5y, ret_1y, div_y = get_yf_stats(yf_sym)

    # Quick THS abstract
    kf_ratio = kf_yoy = rev_yoy = roe = gm = dr = c2e = np.nan
    try:
        ths = ak.stock_financial_abstract_ths(symbol=code, indicator="按报告期")
        dcol = ths.columns[0]
        ths = ths.sort_values(dcol, ascending=False)
        r0 = ths.iloc[0]
        def gc(kws):
            for c in ths.columns:
                if all(k in str(c) for k in kws): return c
            return None
        c_np, c_kf = gc(["净利润"]), gc(["扣非净利润"])
        c_kfy, c_revy = gc(["扣非净利润同比增长率"]), gc(["营业总收入同比增长率"])
        c_roe, c_gm, c_dr = gc(["净资产收益率"]), gc(["销售毛利率"]), gc(["资产负债率"])
        c_ocf, c_eps = gc(["每股经营现金流"]), gc(["基本每股收益"])
        v_np, v_kf = to_f(r0[c_np]), to_f(r0[c_kf])
        kf_ratio = (v_kf / v_np * 100.0) if v_np > 0 else np.nan
        kf_yoy = to_f(r0[c_kfy]) if c_kfy else np.nan
        rev_yoy = to_f(r0[c_revy]) if c_revy else np.nan
        roe = to_f(r0[c_roe]) if c_roe else np.nan
        gm = to_f(r0[c_gm]) if c_gm else np.nan
        dr = to_f(r0[c_dr]) if c_dr else np.nan
        v_ocf, v_eps = to_f(r0[c_ocf]), to_f(r0[c_eps])
        c2e = (v_ocf / v_eps) if v_eps > 0 else np.nan
    except Exception:
        pass

    # 3-statement forensic check via Sina
    fcf_3y_pct = c2e_3y = cash_cover = gw_pct = dev_bn = non_core_pct = np.nan
    try:
        inc = ak.stock_financial_report_sina(stock=sina_sym, symbol="利润表")
        bs = ak.stock_financial_report_sina(stock=sina_sym, symbol="资产负债表")
        cf = ak.stock_financial_report_sina(stock=sina_sym, symbol="现金流量表")
        inc["报告日"] = inc["报告日"].astype(str)
        bs["报告日"] = bs["报告日"].astype(str)
        cf["报告日"] = cf["报告日"].astype(str)

        br0 = bs[bs["报告日"] == "20260930"]
        ir0 = inc[inc["报告日"] == "20260930"]
        if not br0.empty and not ir0.empty:
            br, ir = br0.iloc[0], ir0.iloc[0]
            cash = get_val(br, ["货币资金"])
            sdebt = get_val(br, ["短期借款"]) + get_val(br, ["一年内到期的非流动负债"])
            cash_cover = (cash / sdebt) if sdebt > 1e6 else 99.0
            gw = get_val(br, ["商誉"])
            eq = get_val(br, ["归属于母公司股东权益合计", "所有者权益(或股东权益)合计"])
            gw_pct = (gw / eq * 100.0) if eq > 0 else 0.0
            dev_bn = get_val(br, ["开发支出"]) / 1e8
            op = get_val(ir, ["营业利润"])
            non_core = get_val(ir, ["投资收益"]) + get_val(ir, ["公允价值变动收益"]) + get_val(ir, ["其他收益"])
            non_core_pct = (non_core / op * 100.0) if op > 0 else 0.0

        ocf_3y = capex_3y = np_3y = 0.0
        for yp in ["20231231", "20241231", "20251231"]:
            cy = cf[cf["报告日"] == yp]
            iy = inc[inc["报告日"] == yp]
            if not cy.empty and not iy.empty:
                ocf_3y += get_val(cy.iloc[0], ["经营活动产生的现金流量净额"])
                capex_3y += get_val(cy.iloc[0], ["购建固定资产、无形资产和其他长期资产所支付的现金"])
                np_3y += get_val(iy.iloc[0], ["归属于母公司所有者的净利润", "净利润"])
        if np_3y > 0:
            fcf_3y_pct = (ocf_3y - capex_3y) / np_3y * 100.0
            c2e_3y = ocf_3y / np_3y
    except Exception:
        pass

    return {
        "code": code, "name": name, "sector": sector,
        "price": round(price, 2) if pd.notna(price) else np.nan,
        "lot_cost": round(price * 100, 0) if pd.notna(price) else np.nan,
        "pe": round(pe, 1) if pd.notna(pe) else np.nan,
        "pe_5y_pct": round(pe_pct, 1) if pd.notna(pe_pct) else np.nan,
        "pb": round(pb, 2) if pd.notna(pb) else np.nan,
        "pb_5y_pct": round(pb_pct, 1) if pd.notna(pb_pct) else np.nan,
        "div_y": round(div_y, 2) if pd.notna(div_y) else np.nan,
        "dd_5y": round(dd_5y, 1) if pd.notna(dd_5y) else np.nan,
        "rev_yoy": round(rev_yoy, 1) if pd.notna(rev_yoy) else np.nan,
        "kf_yoy": round(kf_yoy, 1) if pd.notna(kf_yoy) else np.nan,
        "kf_ratio": round(kf_ratio, 1) if pd.notna(kf_ratio) else np.nan,
        "roe": round(roe, 1) if pd.notna(roe) else np.nan,
        "c2e_q3": round(c2e, 2) if pd.notna(c2e) else np.nan,
        "fcf_3y_pct": round(fcf_3y_pct, 1) if pd.notna(fcf_3y_pct) else np.nan,
        "cash_sdebt": round(cash_cover, 2) if pd.notna(cash_cover) else np.nan,
        "gw_pct": round(gw_pct, 1) if pd.notna(gw_pct) else np.nan,
        "dev_bn": round(dev_bn, 2) if pd.notna(dev_bn) else np.nan,
        "non_core_pct": round(non_core_pct, 1) if pd.notna(non_core_pct) else np.nan,
    }

def check_existing_timing(item):
    code, yf_sym, name, group, held = item
    pe, pe_med, pe_pct = get_baidu_val(code, "市盈率(TTM)")
    pb, pb_med, pb_pct = get_baidu_val(code, "市净率")
    price, dd_52w, dd_5y, ret_1y, div_y = get_yf_stats(yf_sym)
    return {
        "code": code, "name": name, "group": group, "held": held,
        "price": round(price, 2) if pd.notna(price) else np.nan,
        "lot_cost": round(price * 100, 0) if pd.notna(price) else np.nan,
        "pe": round(pe, 1) if pd.notna(pe) else np.nan,
        "pe_5y_med": round(pe_med, 1) if pd.notna(pe_med) else np.nan,
        "pe_5y_pct": round(pe_pct, 1) if pd.notna(pe_pct) else np.nan,
        "pb": round(pb, 2) if pd.notna(pb) else np.nan,
        "pb_5y_med": round(pb_med, 2) if pd.notna(pb_med) else np.nan,
        "pb_5y_pct": round(pb_pct, 1) if pd.notna(pb_pct) else np.nan,
        "div_y": round(div_y, 2) if pd.notna(div_y) else np.nan,
        "ret_1y": round(ret_1y, 1) if pd.notna(ret_1y) else np.nan,
        "dd_52w": round(dd_52w, 1) if pd.notna(dd_52w) else np.nan,
        "dd_5y": round(dd_5y, 1) if pd.notna(dd_5y) else np.nan,
    }

with ThreadPoolExecutor(max_workers=4) as ex:
    new_rows = list(ex.map(audit_new_candidate, NEW_20))
    timing_rows = list(ex.map(check_existing_timing, EXISTING_17))

df_new = pd.DataFrame(new_rows)
df_timing = pd.DataFrame(timing_rows)

from pathlib import Path
out_dir = Path(__file__).resolve().parents[1] / "docs" / "research"
out_dir.mkdir(parents=True, exist_ok=True)
df_new.to_csv(out_dir / "csi300_mainboard_new20_latest.csv", index=False)
df_timing.to_csv(out_dir / "portfolio17_timing_latest.csv", index=False)

print("=== PART A: NEW 20 MAIN-BOARD CANDIDATES ===")
print(df_new.to_string(index=False))
print("\n=== PART B: EXISTING 13 DIVIDEND + 4 PLAN A TIMING ===")
print(df_timing.to_string(index=False))
