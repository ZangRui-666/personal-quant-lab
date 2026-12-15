import warnings
warnings.filterwarnings("ignore")
import akshare as ak
import pandas as pd
import numpy as np

STOCKS = [
    ("600309", "sh600309", "万华化学", "主板"),
    ("002352", "sz002352", "顺丰控股", "主板"),
    ("002415", "sz002415", "海康威视", "主板"),
    ("600660", "sh600660", "福耀玻璃", "主板"),
    ("601899", "sh601899", "紫金矿业", "主板"),
    ("300750", "sz300750", "宁德时代", "创业板"),
    ("300760", "sz300760", "迈瑞医疗", "创业板"),
    ("002594", "sz002594", "比亚迪", "主板备选"),
]

def to_f(val):
    if val is None or pd.isna(val):
        return 0.0
    try:
        return float(str(val).replace(",", "").strip())
    except Exception:
        return 0.0

def get_val(row, candidates):
    for c in candidates:
        if c in row.index and pd.notna(row[c]):
            return to_f(row[c])
    return 0.0

def bn(x):
    return round(x / 1e8, 2)

summary = []
for code, sina_sym, name, board in STOCKS:
    print(f"\n================ {code} {name} ({board}) ================")
    try:
        inc = ak.stock_financial_report_sina(stock=sina_sym, symbol="利润表")
        bs = ak.stock_financial_report_sina(stock=sina_sym, symbol="资产负债表")
        cf = ak.stock_financial_report_sina(stock=sina_sym, symbol="现金流量表")
        ths = ak.stock_financial_abstract_ths(symbol=code, indicator="按报告期")
    except Exception as e:
        print("Fetch failed:", e)
        continue

    inc["报告日"] = inc["报告日"].astype(str)
    bs["报告日"] = bs["报告日"].astype(str)
    cf["报告日"] = cf["报告日"].astype(str)

    # Pick 20260930, 20251231, 20241231, 20231231
    periods = ["20260930", "20251231", "20241231", "20231231"]
    for p in periods:
        ir = inc[inc["报告日"] == p]
        br = bs[bs["报告日"] == p]
        cr = cf[cf["报告日"] == p]
        if ir.empty or br.empty or cr.empty:
            continue
        ir, br, cr = ir.iloc[0], br.iloc[0], cr.iloc[0]

        rev = get_val(ir, ["营业收入", "营业总收入"])
        op = get_val(ir, ["营业利润"])
        np_p = get_val(ir, ["归属于母公司所有者的净利润", "净利润"])
        rd_exp = get_val(ir, ["研发费用"])
        fin_exp = get_val(ir, ["财务费用"])
        inv_inc = get_val(ir, ["投资收益"])
        fv_chg = get_val(ir, ["公允价值变动收益"])
        oth_inc = get_val(ir, ["其他收益"])

        cash = get_val(br, ["货币资金"])
        ar = get_val(br, ["应收账款"])
        inv = get_val(br, ["存货"])
        fa = get_val(br, ["固定资产", "固定资产合计"])
        cip = get_val(br, ["在建工程", "在建工程合计"])
        intang = get_val(br, ["无形资产"])
        dev_exp = get_val(br, ["开发支出"])
        gw = get_val(br, ["商誉"])
        st_debt = get_val(br, ["短期借款"])
        curr_ltd = get_val(br, ["一年内到期的非流动负债"])
        lt_debt = get_val(br, ["长期借款"])
        bonds = get_val(br, ["应付债券"])
        eq = get_val(br, ["归属于母公司股东权益合计", "所有者权益(或股东权益)合计"])
        tot_a = get_val(br, ["资产总计", "负债和所有者权益(或股东权益)总计"])
        tot_l = get_val(br, ["负债合计"])

        ocf = get_val(cr, ["经营活动产生的现金流量净额"])
        capex = get_val(cr, ["购建固定资产、无形资产和其他长期资产所支付的现金"])
        fcf = ocf - capex
        div_paid = get_val(cr, ["分配股利、利润或偿付利息所支付的现金"])

        interest_debt = st_debt + curr_ltd + lt_debt + bonds
        short_debt = st_debt + curr_ltd
        gw_pct = (gw / eq * 100) if eq > 0 else 0
        cip_fa = (cip / fa * 100) if fa > 0 else 0
        ar_rev = (ar / rev * 100) if rev > 0 else 0
        non_core_op = ((inv_inc + fv_chg + oth_inc) / op * 100) if op > 0 else 0
        c2e = (ocf / np_p) if np_p > 0 else 0
        dr = (tot_l / tot_a * 100) if tot_a > 0 else 0
        id_pct = (interest_debt / tot_a * 100) if tot_a > 0 else 0

        print(
            f"  {p} | Rev:{bn(rev)}亿 NP:{bn(np_p)}亿 OCF:{bn(ocf)}亿 Capex:{bn(capex)}亿 FCF:{bn(fcf)}亿 (C2E:{c2e:.2f}x) | "
            f"Cash:{bn(cash)}亿 ShortDebt:{bn(short_debt)}亿 IntDebt:{bn(interest_debt)}亿({id_pct:.1f}%) DR:{dr:.1f}% FinExp:{bn(fin_exp)}亿 | "
            f"GW:{bn(gw)}亿({gw_pct:.1f}%Eq) CIP:{bn(cip)}亿({cip_fa:.0f}%FA) Dev:{bn(dev_exp)}亿 Intang:{bn(intang)}亿 | "
            f"AR:{bn(ar)}亿({ar_rev:.1f}%Rev) Inv+FV+Oth:{bn(inv_inc+fv_chg+oth_inc)}亿({non_core_op:.1f}%OP)"
        )
        if p == "20260930":
            # Also compute 3-year sum (2023+2024+2025) FCF and OCF/NP
            ocf_3y = capex_3y = np_3y = 0.0
            for yp in ["20231231", "20241231", "20251231"]:
                cy = cf[cf["报告日"] == yp]
                iy = inc[inc["报告日"] == yp]
                if not cy.empty and not iy.empty:
                    ocf_3y += get_val(cy.iloc[0], ["经营活动产生的现金流量净额"])
                    capex_3y += get_val(cy.iloc[0], ["购建固定资产、无形资产和其他长期资产所支付的现金"])
                    np_3y += get_val(iy.iloc[0], ["归属于母公司所有者的净利润", "净利润"])
            fcf_3y = ocf_3y - capex_3y
            print(f"  >>> 2023-2025 3Y累计: NP={bn(np_3y)}亿 | OCF={bn(ocf_3y)}亿 (净现比={ocf_3y/np_3y:.2f}x) | Capex={bn(capex_3y)}亿 | 3Y FCF={bn(fcf_3y)}亿 (FCF/NP={fcf_3y/np_3y*100:.1f}%)")
            summary.append({
                "code": code, "name": name, "board": board,
                "cash_bn": bn(cash), "short_debt_bn": bn(short_debt), "int_debt_bn": bn(interest_debt),
                "dr_pct": round(dr, 1), "gw_bn": bn(gw), "gw_eq_pct": round(gw_pct, 1),
                "cip_bn": bn(cip), "cip_fa_pct": round(cip_fa, 1), "dev_bn": bn(dev_exp),
                "ar_rev_pct": round(ar_rev, 1), "non_core_op_pct": round(non_core_op, 1),
                "ocf_3y_bn": bn(ocf_3y), "fcf_3y_bn": bn(fcf_3y),
                "fcf_np_3y_pct": round(fcf_3y / np_3y * 100, 1) if np_3y > 0 else 0,
                "c2e_3y": round(ocf_3y / np_3y, 2) if np_3y > 0 else 0,
            })

from pathlib import Path
out_dir = Path(__file__).resolve().parents[1] / "docs" / "research"
out_dir.mkdir(parents=True, exist_ok=True)
pd.DataFrame(summary).to_csv(out_dir / "plan_a_forensic_summary.csv", index=False)
