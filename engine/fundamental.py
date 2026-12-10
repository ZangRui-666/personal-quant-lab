import pandas as pd

# Built-in baseline fundamental snapshot for the 15 vetted dividend core stocks (as of 2026 Q3)
CORE_15_WATCHLIST = [
    {"代码": "600036", "名称": "招商银行", "行业": "银行", "状态": "🟢 保留", "关键指标": "不良0.94% / 拨备389.39%", "风险关注点": "跟踪零售信用与净息差；26中报按35%计划待派"},
    {"代码": "601838", "名称": "成都银行", "行业": "银行", "状态": "🟢 保留", "关键指标": "不良0.68% / 拨备448.06%", "风险关注点": "跟踪四川区域信用集中度"},
    {"代码": "601398", "名称": "工商银行", "行业": "银行", "状态": "🟢 保留", "关键指标": "不良1.29% / 拨备211.64%", "风险关注点": "对公信用成本与核心一级资本"},
    {"代码": "600941", "名称": "中国移动", "行业": "通信", "状态": "🟢 保留", "关键指标": "Q3净利-7.9% / OCF+15.1%", "风险关注点": "资本开支与政企应收回款"},
    {"代码": "601728", "名称": "中国电信", "行业": "通信", "状态": "🟡 控权重", "关键指标": "Q3净利-14.8% / OCF+11.9%", "风险关注点": "与移动同业重叠，控制小仓位"},
    {"代码": "600377", "名称": "宁沪高速", "行业": "交通", "状态": "🟢 保留", "关键指标": "Q3净利+0.4% / OCF+3.3%", "风险关注点": "26中报0.25待派；关注路产收费期限"},
    {"代码": "600018", "名称": "上港集团", "行业": "交通", "状态": "🟢 保留", "关键指标": "Q3净利+16.1%", "风险关注点": "集装箱吞吐量与投资收益占比"},
    {"代码": "600461", "名称": "洪城环境", "行业": "公用环保", "状态": "🟡 观察应收", "关键指标": "Q3净利-4.7% / OCF-3.8%", "风险关注点": "地方财政水务应收回款"},
    {"代码": "600008", "名称": "首创环保", "行业": "公用环保", "状态": "🔴 建议剔除", "关键指标": "Q3 ROE 3.94% / 净利-14.8%", "风险关注点": "盈利效率低于5%红线且与洪城重叠，剔出核心13只"},
    {"代码": "000333", "名称": "美的集团", "行业": "家电", "状态": "🟡 控上限", "关键指标": "Q3 扣非占比69.5% / OCF-29.6%", "风险关注点": "扣非占比低于80%且净利与OCF背离，补仓前须复核现金转化"},
    {"代码": "600887", "名称": "伊利股份", "行业": "消费", "状态": "🟡 观察利润", "关键指标": "Q3净利-15.6% / OCF+64.3%", "风险关注点": "原奶周期与扣非利润修复"},
    {"代码": "600600", "名称": "青岛啤酒", "行业": "消费", "状态": "🟢 保留", "关键指标": "Q3净利-4.2% / OCF+11.4%", "风险关注点": "销量与吨价趋势"},
    {"代码": "000538", "名称": "云南白药", "行业": "医药健康", "状态": "🟢 保留", "关键指标": "Q3净利+1.0% / OCF+9.4%", "风险关注点": "高分红率下的股利现金覆盖"},
    {"代码": "600757", "名称": "长江传媒", "行业": "传媒", "状态": "🟢 保留", "关键指标": "Q3净利-6.8% / OCF+76.3%", "风险关注点": "教材教辅季节性与人口结构"},
    {"代码": "600741", "名称": "华域汽车", "行业": "汽车零部件", "状态": "🟡 暂缓新增", "关键指标": "Q3净利-7.8% / OCF-6.5%", "风险关注点": "整车周期压力，未建仓者暂缓新增，保留核心13只"},
]

# Built-in Plan A complementary CSI 300 watchlist (v3.2 final pure Main-Board 6 + 4 watchlist, audited 2026-12-10)
CSI300_PLAN_A_WATCHLIST = [
    {"档位": "🟢 核心#1", "代码": "002352", "名称": "顺丰控股", "板块": "主板", "赛道": "高端物流", "估值分位(5Y)": "PE 6.7% / PB 5.4%", "三表排雷核心": "3Y FCF +186% / 商誉9% / 股息2.9%", "操作纪律": "Capex见顶现金奶牛，分3笔建仓"},
    {"档位": "🟢 核心#2", "代码": "002001", "名称": "新和成", "板块": "主板", "赛道": "精细化工/营养品", "估值分位(5Y)": "PE 13.6% / PB 12.6%", "三表排雷核心": "3Y FCF +85% / 现金短债2.7x / 0商誉 / 股息4.0%", "操作纪律": "替代万华；财务零瑕疵，盯维生素环比波动分批"},
    {"档位": "🟢 核心#3", "代码": "605117", "名称": "德业股份", "板块": "主板", "赛道": "光储逆变器出海", "估值分位(5Y)": "PE 15.3% / PB 39.4%", "三表排雷核心": "3Y FCF +88% / 现金短债4.6x / 0商誉 / 股息4.7%", "操作纪律": "替代宁德；海外>70%，严控单股<=2.5%分3笔"},
    {"档位": "🟢 核心#4", "代码": "600660", "名称": "福耀玻璃", "板块": "主板", "赛道": "汽车玻璃出海", "估值分位(5Y)": "PE 12.9% / PB 50.7%", "三表排雷核心": "3Y FCF +54% / 非主业3.2% / 0研发资本化 / 股息4.1%", "操作纪律": "全场财务最干净优等生，稳健分批打底"},
    {"档位": "🟡 核心#5", "代码": "601899", "名称": "紫金矿业", "板块": "主板", "赛道": "铜金资源", "估值分位(5Y)": "PE 1.0% / PB 21.6%", "三表排雷核心": "3Y FCF +71% / 已填平短债 / 0.3%商誉 / 股息3.2%", "操作纪律": "强周期严控单股<=3%，按PB分批，不迷信低PE"},
    {"档位": "🟡 核心#6", "代码": "002415", "名称": "海康威视", "板块": "主板", "赛道": "安防AIoT", "估值分位(5Y)": "PE 12.0% / PB 44.5%", "三表排雷核心": "3Y FCF +107% / 近零负债 / 26Q3净现比0.56x(🟡)", "操作纪律": "先建1/3观察仓，盯2026年报回款回到>=0.8x再加"},
    {"档位": "⏳ 降级观察", "代码": "600309", "名称": "万华化学", "板块": "主板", "赛道": "化工新材料", "估值分位(5Y)": "PE 6.7% / PB 8.1%", "三表排雷核心": "🔴 3Y FCF -46.5% / 短债缺口261亿", "操作纪律": "高杠杆重资产，由新和成替代，降级观察"},
    {"档位": "⏳ 降级观察", "代码": "600276", "名称": "恒瑞医药", "板块": "主板", "赛道": "创新药", "估值分位(5Y)": "PE 1.8% / PB 3.2%", "三表排雷核心": "⚠️ 扣非近40%靠BD / 研发资本化24.1% / 股息0.4%", "操作纪律": "盈利结构复核降级，暂不纳入稳健优先池"},
    {"档位": "⏳ 高估观察", "代码": "600900", "名称": "长江电力", "板块": "主板", "赛道": "水电公用", "估值分位(5Y)": "PE 78.9% / PB 84.6%", "三表排雷核心": "扣非100% / 净现比1.53x / 距5年高点-3%", "操作纪律": "🔴 当前拥挤偏贵，等PE分位<50%再入场"},
    {"档位": "⏳ 高估观察", "代码": "600938", "名称": "中国海油", "板块": "主板", "赛道": "海上油气", "估值分位(5Y)": "PE 71.4% / PB 59.8%", "三表排雷核心": "扣非99.8% / 净现比1.67x / 3年涨73%", "操作纪律": "🟠 3年涨幅大，等PB分位<45%再分批切入"},
]


def classify_valuation_percentile(pct: float) -> tuple[str, str]:
    """Classify a 5-year valuation percentile into low / fair / expensive."""
    if pct < 30.0:
        return "🟢 偏低", "处于近5年低位区间（仍须配合基本面防价值陷阱，分3笔建仓）"
    if pct <= 70.0:
        return "🟡 合理", "处于近5年中位区间，适合慢步分批配置"
    return "🔴 偏高", "处于近5年高位拥挤区，建议放观察池等回调，避免追高"


def fetch_stock_valuation_percentiles(symbol: str) -> list[dict]:
    """Fetch 5-year PE-TTM and PB percentiles via AKShare (Baidu) for good-price check."""
    import akshare as ak

    code = "".join(ch for ch in str(symbol) if ch.isdigit()).zfill(6)
    val_checks = []
    for label, indicator in [("6. 估值位置 (PE-TTM 5年分位)", "市盈率(TTM)"), ("7. 周期锚定 (PB 5年分位)", "市净率")]:
        try:
            df = ak.stock_zh_valuation_baidu(symbol=code, indicator=indicator, period="近五年")
            if df is not None and not df.empty:
                vals = pd.to_numeric(df["value"], errors="coerce").dropna()
                if len(vals) > 10:
                    curr = float(vals.iloc[-1])
                    med = float(vals.median())
                    pct = float((vals <= curr).mean() * 100.0)
                    st_flag, note = classify_valuation_percentile(pct)
                    val_checks.append({
                        "维度": label,
                        "最新数值": f"{curr:.2f}（5年中位 {med:.2f} · {pct:.1f}%分位）",
                        "状态": st_flag,
                        "解读": note,
                    })
        except Exception:
            continue
    return val_checks


def _parse_num(val) -> float | None:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip().replace(",", "").replace("%", "")
    if s in ("", "--", "False", "None", "nan"):
        return None
    mult = 1.0
    if s.endswith("亿"):
        mult = 1e8
        s = s[:-1]
    elif s.endswith("万"):
        mult = 1e4
        s = s[:-1]
    try:
        return float(s) * mult
    except ValueError:
        return None


def fetch_stock_financial_summary(symbol: str) -> tuple[pd.DataFrame, list[dict]]:
    """Fetch recent financial abstract via AKShare (THS) and run 7-dimension red-flag checks."""
    import akshare as ak

    code = "".join(ch for ch in str(symbol) if ch.isdigit()).zfill(6)
    df = ak.stock_financial_abstract_ths(symbol=code, indicator="按报告期")
    if df is None or len(df) == 0:
        raise ValueError(f"未查到 {code} 的财报数据")

    # Sort descending by report period
    date_col = df.columns[0]
    df = df.sort_values(date_col, ascending=False).reset_index(drop=True)
    recent = df.head(8).copy()

    latest = recent.iloc[0]
    checks = []

    def get_col(keywords: list[str]):
        for col in recent.columns:
            if all(k in str(col) for k in keywords):
                return col
        return None

    c_np = get_col(["净利润"])
    c_kf = get_col(["扣非净利润"])
    c_roe = get_col(["净资产收益率"])
    c_gm = get_col(["销售毛利率"])
    c_dr = get_col(["资产负债率"])
    c_ocf_ps = get_col(["每股经营现金流"])
    c_eps = get_col(["基本每股收益"])

    # 1. Earnings quality: 扣非净利润 / 归母净利润 (anti-paper-profit check!)
    if c_np and c_kf:
        v_np = _parse_num(latest[c_np])
        v_kf = _parse_num(latest[c_kf])
        if v_np is not None and v_kf is not None and v_np > 0:
            ratio = v_kf / v_np
            if ratio < 0.60:
                st_flag = "🔴 预警"
                msg = f"扣非净利仅占归母净利 {ratio*100:.1f}%，存在大额非经常性损益/公允价值重估（防昭衍新药类假低PE）"
            elif ratio < 0.80:
                st_flag = "🟡 观察"
                msg = f"扣非净利占归母净利 {ratio*100:.1f}%，需核对投资收益/补贴等非经常项"
            else:
                st_flag = "🟢 健康"
                msg = f"扣非净利占归母净利 {ratio*100:.1f}%，主业盈利含金量高"
            checks.append({"维度": "1. 盈利含金量(扣非占比)", "最新数值": f"{ratio*100:.1f}%", "状态": st_flag, "解读": msg})
        elif v_kf is not None and v_kf <= 0:
            checks.append({"维度": "1. 盈利含金量(扣非占比)", "最新数值": str(latest[c_kf]), "状态": "🔴 预警", "解读": "扣非净利润为负，主业亏损"})

    # 2. Cashflow quality: 每股经营现金流 / 基本每股收益 (approx 净现比)
    if c_ocf_ps and c_eps:
        v_ocf = _parse_num(latest[c_ocf_ps])
        v_eps = _parse_num(latest[c_eps])
        if v_ocf is not None and v_eps is not None and v_eps > 0:
            c2e = v_ocf / v_eps
            st_flag = "🟢 健康" if c2e >= 0.8 else ("🟡 观察" if c2e >= 0.4 else "🔴 预警")
            checks.append({
                "维度": "2. 现金流质量(净现比)",
                "最新数值": f"{c2e:.2f}x",
                "状态": st_flag,
                "解读": f"每股经营现金流 {v_ocf:.2f} / EPS {v_eps:.2f}（非银行股 ≥0.8x 较稳健；银行股忽略此项）",
            })

    # 3. ROE
    if c_roe:
        v_roe = _parse_num(latest[c_roe])
        if v_roe is not None:
            st_flag = "🟢 健康" if v_roe >= 8.0 else ("🟡 观察" if v_roe >= 4.0 else "🔴 偏弱")
            checks.append({"维度": "3. 盈利能力 (ROE)", "最新数值": str(latest[c_roe]), "状态": st_flag, "解读": "观察近3年是否稳定在行业前列"})

    # 4. Gross Margin
    if c_gm:
        checks.append({"维度": "4. 销售毛利率", "最新数值": str(latest[c_gm]), "状态": "ℹ️ 参考", "解读": "对比历史同期，警惕毛利率连续大幅下滑"})

    # 5. Debt Ratio
    if c_dr:
        v_dr = _parse_num(latest[c_dr])
        if v_dr is not None:
            st_flag = "🟢 稳健" if v_dr <= 60.0 else ("🟡 偏高(非金融需核查)" if v_dr <= 75.0 else "ℹ️ 高杠杆/金融行业")
            checks.append({"维度": "5. 资产负债率", "最新数值": str(latest[c_dr]), "状态": st_flag, "解读": "银行/公用事业天然高负债，需按行业标准看"})

    return recent, checks
