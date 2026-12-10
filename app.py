import copy
import math
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from engine.analytics import (
    compute_correlation_matrix,
    compute_crisis_replay,
    run_robustness_grid,
)
from engine.backtest import StrategyConfig, compute_target_300, run_backtest
from engine.data_loader import load_market_dataset, refresh_market_data
from engine.fundamental import (
    CORE_15_WATCHLIST,
    CSI300_PLAN_A_WATCHLIST,
    fetch_stock_financial_summary,
    fetch_stock_valuation_percentiles,
)
from engine.presets import PRESETS
from engine.report_export import build_standalone_html_report

st.set_page_config(
    page_title="个人量化策略平台 · 红利低波 & 全天候多资产",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme-aware card styling (works cleanly in both Dark Mode and Light Mode)
st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 12px 14px;
    }
    div[data-testid="stMetric"] label[data-testid="stMetricLabel"] {
        opacity: 0.85;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_data(div_source: str) -> pd.DataFrame:
    return load_market_dataset(div_source=div_source)


if "pinned_configs" not in st.session_state:
    st.session_state["pinned_configs"] = {}

# ==============================================================================
# SIDEBAR: DATA & STRATEGY PARAMETER STUDIO
# ==============================================================================
st.sidebar.title("🎛️ 策略参数工作台")

source_map = {
    "13.3年全天候多资产 · 红利+300+黄金+国债+纳指 (2013–2026)": "ALL_WEATHER_13Y",
    "21年全周期 · 红利低波100全收益 (H20955+H00300, 2006–2026)": "H20955_21Y",
    "22年全周期 · 中证红利全收益 (H00922+H00300, 2005–2026)": "H00922_22Y",
    "7.9年实盘ETF · 红利低波50 (512890+510300, 2019–2026)": "512890_only",
    "6.4年实盘ETF · 红利低波100 (515100+510300, 2020–2026)": "515100_only",
}
source_label = st.sidebar.selectbox("回测数据源（全收益含分红）", list(source_map.keys()), index=0)
df_all = get_data(source_map[source_label])

min_d = df_all["date"].min().date()
max_d = df_all["date"].max().date()
date_range = st.sidebar.date_input("回测时间区间", value=(min_d, max_d), min_value=min_d, max_value=max_d)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_dt, end_dt = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:
    start_dt, end_dt = pd.Timestamp(min_d), pd.Timestamp(max_d)

df_slice = df_all[(df_all["date"] >= start_dt) & (df_all["date"] <= end_dt)].reset_index(drop=True)
if len(df_slice) < 5:
    st.error("所选时间区间过短，请至少选择 5 个交易日。")
    st.stop()

st.sidebar.divider()

preset_name = st.sidebar.selectbox("快速载入预设策略", list(PRESETS.keys()), index=0)
base_cfg = PRESETS[preset_name]

st.sidebar.subheader("1. 核心仓位配比")
custom_name = st.sidebar.text_input("当前策略命名", value=f"自定义 · {preset_name.split('·')[-1].strip()}")
init_capital = st.sidebar.number_input("初始本金 (元)", min_value=100_000, max_value=50_000_000, value=1_000_000, step=100_000)
div_target = st.sidebar.slider("红利核心目标权重 (%)", 0, 100, int(round(base_cfg.div_target * 100)), 5) / 100.0

mode_options = {"固定权重再平衡": "fixed", "估值+回撤双引擎动态": "dynamic", "买入持有(不调仓)": "buy_hold"}
csi_mode_label = st.sidebar.radio(
    "沪深300 (510300) 策略模式",
    list(mode_options.keys()),
    index=list(mode_options.values()).index(base_cfg.csi300_mode),
)
csi300_mode = mode_options[csi_mode_label]

if csi300_mode == "dynamic":
    st.sidebar.subheader("2. 沪深300 动态走廊与触发阈值")
    c1, c2 = st.sidebar.columns(2)
    csi300_min = c1.slider("高估下限 (%)", 0, 40, int(round(base_cfg.csi300_min * 100)), 5) / 100.0
    csi300_base = c2.slider("中性中枢 (%)", 0, 50, int(round(base_cfg.csi300_base * 100)), 5) / 100.0
    csi300_mid_cheap = c1.slider("偏低估加仓 (%)", 0, 60, int(round(base_cfg.csi300_mid_cheap * 100)), 5) / 100.0
    csi300_max = c2.slider("深度低估上限 (%)", 0, 70, int(round(base_cfg.csi300_max * 100)), 5) / 100.0

    csi300_base = max(csi300_base, csi300_min)
    csi300_mid_cheap = max(csi300_mid_cheap, csi300_base)
    csi300_max = max(csi300_max, csi300_mid_cheap)

    pe_deep = st.sidebar.slider("深度低估 PE分位阈值 (<%)", 5, 35, int(round(base_cfg.pe_deep_thresh * 100)), 5) / 100.0
    pe_cheap = st.sidebar.slider("偏低估 PE分位阈值 (<%)", 15, 55, int(round(base_cfg.pe_cheap_thresh * 100)), 5) / 100.0
    pe_rich = st.sidebar.slider("偏高估 PE分位阈值 (>%)", 55, 95, int(round(base_cfg.pe_rich_thresh * 100)), 5) / 100.0
    dd60_cheap = -st.sidebar.slider("60日回撤加仓触发 - 偏低估 (%)", 5, 25, int(round(abs(base_cfg.dd60_cheap_thresh) * 100)), 1) / 100.0
    dd60_deep = -st.sidebar.slider("60日回撤加仓触发 - 深跌 (%)", 10, 35, int(round(abs(base_cfg.dd60_deep_thresh) * 100)), 1) / 100.0
    use_10y_pe = st.sidebar.checkbox("改用近10年PE分位（默认近5年）", value=False)
else:
    csi300_base = st.sidebar.slider("沪深300目标权重 (%)", 0, 100, int(round(base_cfg.csi300_base * 100)), 5) / 100.0
    csi300_min = csi300_base
    csi300_mid_cheap = csi300_base
    csi300_max = csi300_base
    pe_deep, pe_cheap, pe_rich = 0.20, 0.35, 0.70
    dd60_cheap, dd60_deep = -0.12, -0.18
    use_10y_pe = False

st.sidebar.subheader("2.5 全天候低相关性稳定器 (2013年起)")
s_c1, s_c2 = st.sidebar.columns(2)
gold_target = s_c1.slider("黄金ETF 518880 (%)", 0, 40, int(round(base_cfg.gold_target * 100)), 5) / 100.0
bond_target = s_c2.slider("国债ETF 511010 (%)", 0, 50, int(round(base_cfg.bond_target * 100)), 5) / 100.0
ndq_target = st.sidebar.slider("纳指100ETF 513100 (%)", 0, 40, int(round(base_cfg.ndq_target * 100)), 5) / 100.0

st.sidebar.subheader("3. 定投现金流、风控与成本")
monthly_contrib = st.sidebar.number_input("每月工资/定投新增现金 (元)", min_value=0, max_value=200_000, value=0, step=5_000)
cashflow_only = st.sidebar.checkbox("仅用新增资金补低配（只买不卖，降税费）", value=False)
cash_floor = st.sidebar.slider("现金安全垫硬底线 (%)", 0, 50, int(round(base_cfg.cash_floor * 100)), 5) / 100.0
cash_yield = st.sidebar.slider("现金/货币ETF年化收益 (%)", 0.0, 4.0, 1.8, 0.1) / 100.0
rebal_map = {"季度再平衡": "quarterly", "月度再平衡": "monthly", "仅阈值触发": "band_only"}
rebal_freq = rebal_map[st.sidebar.selectbox("再平衡周期", list(rebal_map.keys()), index=0)]
rebal_band = st.sidebar.slider("权重偏离触发阈值 (±%)", 2, 15, 5, 1) / 100.0
include_stamp = st.sidebar.checkbox("红利核心卖出计入 0.05% 印花税（模拟个股）", value=False)
dd_limit = st.sidebar.slider("你的最大回撤容忍红线 (%)", 5, 40, 20, 1)

cfg = StrategyConfig(
    name=custom_name,
    init_capital=float(init_capital),
    div_target=div_target,
    csi300_mode=csi300_mode,
    csi300_base=csi300_base,
    csi300_min=csi300_min,
    csi300_mid_cheap=csi300_mid_cheap,
    csi300_max=csi300_max,
    pe_deep_thresh=pe_deep,
    pe_cheap_thresh=pe_cheap,
    pe_rich_thresh=pe_rich,
    dd60_cheap_thresh=dd60_cheap,
    dd60_deep_thresh=dd60_deep,
    cash_floor=cash_floor,
    cash_annual_yield=cash_yield,
    rebal_freq=rebal_freq,
    rebal_band=rebal_band,
    fee_rate_etf=0.00025,
    fee_rate_div_sell=0.00075 if include_stamp else 0.00025,
    use_10y_pe=use_10y_pe,
    gold_target=gold_target,
    bond_target=bond_target,
    ndq_target=ndq_target,
    monthly_contribution=float(monthly_contrib),
    cashflow_only_rebal=cashflow_only,
)

col_pin1, col_pin2 = st.sidebar.columns(2)
if col_pin1.button("📌 加入对比池", use_container_width=True):
    st.session_state["pinned_configs"][cfg.name] = copy.deepcopy(cfg)
    st.sidebar.success(f"已加入: {cfg.name}")
if col_pin2.button("🗑️ 清空对比池", use_container_width=True):
    st.session_state["pinned_configs"] = {}

st.sidebar.divider()
if st.sidebar.button("🔄 联网更新最新行情 (AKShare)", use_container_width=True):
    with st.sidebar.status("正在拉取最新行情与估值..."):
        try:
            logs = refresh_market_data()
            st.cache_data.clear()
            for lg in logs:
                st.write(lg)
            st.success("更新完成，页面将自动刷新")
            st.rerun()
        except Exception as exc:
            st.error(f"拉取失败（请确认网络通畅）: {exc}")

# ==============================================================================
# RUN BACKTESTS (CURRENT STRATEGY + CORE BENCHMARKS)
# ==============================================================================
res_cur = run_backtest(df_slice, cfg)

def run_bench(preset_key: str):
    c = copy.deepcopy(PRESETS[preset_key])
    c.init_capital = cfg.init_capital
    c.cash_annual_yield = cfg.cash_annual_yield
    c.monthly_contribution = cfg.monthly_contribution
    return run_backtest(df_slice, c)

res_300 = run_bench("纯沪深300 (100%买入持有)")
res_div = run_bench("纯红利低波100 (100%买入持有)")
res_orig = run_bench("原HTML方案 · 85%红利 + 15%现金")
res_stat = run_bench("静态基准 · 50%红利 + 20%沪深300 + 30%现金")
crisis_df = compute_crisis_replay(res_cur, res_300, res_div)

# ==============================================================================
# MAIN HEADER & TABS
# ==============================================================================
st.title("📈 个人量化策略研发与回测平台")
st.caption(
    f"当前区间：`{df_slice['date'].iloc[0].strftime('%Y-%m-%d')}` 至 `{df_slice['date'].iloc[-1].strftime('%Y-%m-%d')}` "
    f"（共 {len(df_slice)} 个交易日） · 数据口径：{source_label} · 无未来函数滚动PE分位"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 净值与回撤分析",
    "🗓️ 年度/月度与流水",
    "🔬 对比沙盒、相关性与鲁棒性",
    "🧭 实盘信号与整手调仓",
    "🔍 个股财报排雷与体检",
])

# ------------------------------------------------------------------------------
# TAB 1: EQUITY CURVE, DRAWDOWN, DYNAMIC ALLOCATION & HTML REPORT EXPORT
# ------------------------------------------------------------------------------
with tab1:
    m = res_cur.metrics
    m_stat = res_stat.metrics
    dd_pass = abs(m["max_dd"]) * 100 <= dd_limit

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "累计收益 (时间加权)",
        f"{m['total_return']*100:+.2f}%",
        f"期末 ¥{m['end_nav']:,.0f} (净赚 ¥{m['net_profit']:+,.0f})",
    )
    k2.metric("年化收益 (CAGR)", f"{m['cagr']*100:+.2f}%", f"相对50/20静态 {(m['cagr']-m_stat['cagr'])*100:+.2f}%")
    k3.metric(
        "最大回撤",
        f"{m['max_dd']*100:.2f}%",
        f"{'✅ 优于' if dd_pass else '⚠️ 超出'} -{dd_limit}% 红线 ({m['max_dd_date']})",
        delta_color="normal" if dd_pass else "inverse",
    )
    k4.metric("年化波动 / 夏普", f"{m['volatility']*100:.2f}%", f"Sharpe {m['sharpe']:.2f}")
    k5.metric("收益回撤比 (Calmar)", f"{m['calmar']:.2f}", f"正收益年份 {m['win_years']}/{m['total_years']}")
    k6.metric("调仓次数 / 费用", f"{m['trade_count']} 次", f"总费 ¥{m['total_fees']:,.0f} · 年换手 {m['annual_turnover']*100:.1f}%")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.68, 0.32],
        subplot_titles=("累计单位净值曲线（起始 = 1.00，不受月定投入金干扰）", "动态水下回撤曲线 (%)"),
    )

    series_plot = [
        (cfg.name, res_cur.daily, "#125C49", 3.0, "solid"),
        ("50/20/30 静态基准", res_stat.daily, "#4F81BD", 1.8, "solid"),
        ("85%红利+15%现金 (原方案)", res_orig.daily, "#6AA84F", 1.6, "dashdot"),
        ("100% 红利低波100全收益", res_div.daily, "#A67C52", 1.4, "dot"),
        ("100% 沪深300全收益", res_300.daily, "#B85450", 1.5, "dash"),
    ]
    series_plot.sort(key=lambda item: float(item[1]["unit_nav"].iloc[-1]), reverse=True)

    for label, d_df, color, width, dash in series_plot:
        fig.add_trace(
            go.Scatter(
                x=d_df["date"],
                y=d_df["unit_nav"],
                name=label,
                line=dict(color=color, width=width, dash=dash),
                hovertemplate="<b>%{y:.4f}</b><extra>" + label + "</extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=d_df["date"],
                y=d_df["drawdown"] * 100,
                name=label,
                showlegend=False,
                line=dict(color=color, width=max(1.2, width * 0.75), dash=dash),
                hovertemplate="<b>%{y:.2f}%</b><extra>" + label + "</extra>",
            ),
            row=2,
            col=1,
        )

    fig.add_hline(
        y=-dd_limit,
        line_dash="dash",
        line_color="#CC0000",
        line_width=1.5,
        annotation_text=f"-{dd_limit}% 回撤红线",
        annotation_position="bottom left",
        row=2,
        col=1,
    )
    fig.update_layout(
        height=620,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, traceorder="normal"),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    fig.update_xaxes(hoverformat="%Y-%m-%d")
    fig.update_yaxes(title_text="单位净值", row=1, col=1)
    fig.update_yaxes(title_text="回撤 (%)", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)

    # 1-Click Portable HTML Export
    html_report = build_standalone_html_report(res_cur, fig, crisis_df, source_label)
    st.download_button(
        "📥 导出当前策略独立 HTML 回测报告（可存 Google Drive / 手机查看）",
        data=html_report.encode("utf-8"),
        file_name=f"quant_report_{df_slice['date'].iloc[-1].strftime('%Y%m%d')}.html",
        mime="text/html",
    )

    st.subheader("📊 动态仓位演变与无未来函数 PE 历史分位追踪")
    fig_alloc = make_subplots(specs=[[{"secondary_y": True}]])
    d_cur = res_cur.daily
    fig_alloc.add_trace(
        go.Scatter(
            x=d_cur["date"], y=d_cur["w_div"] * 100, name="红利核心 (%)",
            stackgroup="one", fillcolor="rgba(18, 92, 73, 0.65)", line=dict(width=0.5, color="#125C49"),
        ),
        secondary_y=False,
    )
    if d_cur["w_300"].max() > 0.001:
        fig_alloc.add_trace(
            go.Scatter(
                x=d_cur["date"], y=d_cur["w_300"] * 100, name="沪深300 (%)",
                stackgroup="one", fillcolor="rgba(79, 129, 189, 0.72)", line=dict(width=0.5, color="#3B6EA5"),
            ),
            secondary_y=False,
        )
    if d_cur["w_ndq"].max() > 0.001:
        fig_alloc.add_trace(
            go.Scatter(
                x=d_cur["date"], y=d_cur["w_ndq"] * 100, name="纳指100 (%)",
                stackgroup="one", fillcolor="rgba(142, 108, 179, 0.72)", line=dict(width=0.5, color="#7A52A0"),
            ),
            secondary_y=False,
        )
    if d_cur["w_gold"].max() > 0.001:
        fig_alloc.add_trace(
            go.Scatter(
                x=d_cur["date"], y=d_cur["w_gold"] * 100, name="黄金518880 (%)",
                stackgroup="one", fillcolor="rgba(217, 167, 74, 0.75)", line=dict(width=0.5, color="#C9942A"),
            ),
            secondary_y=False,
        )
    if d_cur["w_bond"].max() > 0.001:
        fig_alloc.add_trace(
            go.Scatter(
                x=d_cur["date"], y=d_cur["w_bond"] * 100, name="国债511010 (%)",
                stackgroup="one", fillcolor="rgba(120, 175, 165, 0.72)", line=dict(width=0.5, color="#5A9A90"),
            ),
            secondary_y=False,
        )
    fig_alloc.add_trace(
        go.Scatter(
            x=d_cur["date"], y=d_cur["w_cash"] * 100, name="现金及货基垫 (%)",
            stackgroup="one", fillcolor="rgba(218, 224, 219, 0.75)", line=dict(width=0.5, color="#9AA89F"),
        ),
        secondary_y=False,
    )
    fig_alloc.add_trace(
        go.Scatter(
            x=d_cur["date"], y=d_cur["pe_pct"] * 100, name="沪深300 无未来函数PE分位 (右轴%)",
            line=dict(color="#E05A47", width=1.8, dash="dot"),
        ),
        secondary_y=True,
    )
    fig_alloc.update_layout(
        height=370,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=35, b=20),
    )
    fig_alloc.update_xaxes(hoverformat="%Y-%m-%d")
    fig_alloc.update_yaxes(title_text="资产占比 (%)", range=[0, 100], secondary_y=False)
    fig_alloc.update_yaxes(title_text="PE 历史分位 (%)", range=[0, 100], secondary_y=True)
    st.plotly_chart(fig_alloc, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: YEARLY / MONTHLY HEATMAP & TRADE LOG
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("年度收益率逐年对比")
    yr_df = pd.DataFrame({
        cfg.name: res_cur.yearly_returns * 100,
        "100% 沪深300": res_300.yearly_returns * 100,
        "100% 红利低波100": res_div.yearly_returns * 100,
        "原方案 85/15": res_orig.yearly_returns * 100,
    })
    fig_yr = go.Figure()
    bar_colors = ["#125C49", "#B85450", "#A67C52", "#6AA84F"]
    for col_name, col_hex in zip(yr_df.columns, bar_colors):
        fig_yr.add_trace(
            go.Bar(
                x=yr_df.index.astype(str),
                y=yr_df[col_name],
                name=col_name,
                marker_color=col_hex,
                text=[f"{v:+.1f}%" for v in yr_df[col_name]],
                textposition="outside",
            )
        )
    fig_yr.update_layout(
        barmode="group",
        height=390,
        yaxis_title="年度收益率 (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_yr, use_container_width=True)

    st.subheader("月度收益率热力图（当前策略）")
    mm = res_cur.monthly_matrix.copy() * 100
    mm.columns = [f"{m_i}月" for m_i in mm.columns]
    fig_hm = go.Figure(
        data=go.Heatmap(
            z=mm.values,
            x=mm.columns,
            y=mm.index.astype(str),
            colorscale=[[0.0, "#B85450"], [0.5, "#F9F8F1"], [1.0, "#125C49"]],
            zmid=0,
            text=[[f"{v:+.1f}%" if pd.notna(v) else "" for v in row] for row in mm.values],
            texttemplate="%{text}",
            hovertemplate="年份: %{y}<br>月份: %{x}<br>收益: %{z:+.2f}%<extra></extra>",
        )
    )
    fig_hm.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_hm, use_container_width=True)

    st.subheader(f"完整调仓交易流水（共 {len(res_cur.trades)} 笔记录）")
    if len(res_cur.trades) > 0:
        t_disp = res_cur.trades.copy()
        t_disp["date"] = pd.to_datetime(t_disp["date"]).dt.strftime("%Y-%m-%d")
        t_disp["amount"] = t_disp["amount"].map(lambda x: f"¥{x:,.0f}")
        t_disp["fee"] = t_disp["fee"].map(lambda x: f"¥{x:,.2f}")
        t_disp["nav_after"] = t_disp["nav_after"].map(lambda x: f"¥{x:,.0f}")
        t_disp["w300_after"] = t_disp["w300_after"].map(lambda x: f"{x*100:.1f}%")
        t_disp.columns = ["日期", "标的", "方向", "交易金额", "手续费", "触发原因", "调仓后总资产", "调仓后300占比"]
        st.dataframe(t_disp, use_container_width=True, height=340)
        csv_bytes = res_cur.trades.to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ 导出交易流水 CSV", data=csv_bytes, file_name="backtest_trades.csv", mime="text/csv")

# ------------------------------------------------------------------------------
# TAB 3: MULTI-STRATEGY LAB, CORRELATION MATRIX, CRISIS REPLAY & ROBUSTNESS
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("1. 多方案风险收益对比矩阵（按年化收益降序排列）")
    all_cfgs: dict[str, StrategyConfig] = {}
    for pname, pcfg in PRESETS.items():
        c_copy = copy.deepcopy(pcfg)
        c_copy.init_capital = cfg.init_capital
        c_copy.cash_annual_yield = cfg.cash_annual_yield
        c_copy.monthly_contribution = cfg.monthly_contribution
        all_cfgs[pname] = c_copy
    all_cfgs[f"★ 当前滑块 · {cfg.name}"] = cfg
    for pin_name, pin_cfg in st.session_state["pinned_configs"].items():
        all_cfgs[f"📌 {pin_name}"] = pin_cfg

    comp_rows = []
    for label, c_obj in all_cfgs.items():
        r_obj = run_backtest(df_slice, c_obj)
        mt = r_obj.metrics
        comp_rows.append({
            "策略名称": label,
            "累计收益": mt["total_return"] * 100,
            "年化收益(%)": mt["cagr"] * 100,
            "最大回撤(%)": mt["max_dd"] * 100,
            "年化波动(%)": mt["volatility"] * 100,
            "夏普比率": mt["sharpe"],
            "卡玛比率": mt["calmar"],
            "调仓次数": mt["trade_count"],
            f"≤{dd_limit}%回撤": "✅" if abs(mt["max_dd"]) * 100 <= dd_limit else "❌",
        })
    comp_df = pd.DataFrame(comp_rows).sort_values("年化收益(%)", ascending=False).reset_index(drop=True)

    fig_sc = go.Figure()
    for _, row in comp_df.iterrows():
        is_star = row["策略名称"].startswith("★") or row["策略名称"].startswith("📌")
        fig_sc.add_trace(
            go.Scatter(
                x=[abs(row["最大回撤(%)"])],
                y=[row["年化收益(%)"]],
                mode="markers+text",
                name=row["策略名称"],
                text=[row["策略名称"].split("·")[0][:12]],
                textposition="top center",
                marker=dict(size=18 if is_star else 13, symbol="star" if row["策略名称"].startswith("★") else "circle"),
                hovertemplate=(
                    f"<b>{row['策略名称']}</b><br>年化: {row['年化收益(%)']:.2f}%<br>"
                    f"最大回撤: {row['最大回撤(%)']:.2f}%<br>夏普: {row['夏普比率']:.2f}<extra></extra>"
                ),
            )
        )
    fig_sc.add_vline(x=dd_limit, line_dash="dash", line_color="#CC0000", annotation_text=f"{dd_limit}% 回撤红线")
    fig_sc.update_layout(
        title="风险–收益散点图（越靠左上角越稳健高效）",
        xaxis_title="最大回撤绝对值 (%)",
        yaxis_title="年化收益率 (%)",
        height=390,
        showlegend=False,
    )
    st.plotly_chart(fig_sc, use_container_width=True)

    fmt_df = comp_df.copy()
    for col in ["累计收益", "年化收益(%)", "最大回撤(%)", "年化波动(%)"]:
        fmt_df[col] = fmt_df[col].map(lambda x: f"{x:+.2f}%" if "收益" in col or "回撤" in col else f"{x:.2f}%")
    fmt_df["夏普比率"] = fmt_df["夏普比率"].map(lambda x: f"{x:.2f}")
    fmt_df["卡玛比率"] = fmt_df["卡玛比率"].map(lambda x: f"{x:.2f}")
    st.dataframe(fmt_df, use_container_width=True, hide_index=True)

    st.divider()
    col_corr, col_crisis = st.columns([1.0, 1.35])
    with col_corr:
        st.subheader("2. 多资产相关性热力图")
        corr = compute_correlation_matrix(df_slice)
        fig_corr = go.Figure(
            data=go.Heatmap(
                z=corr.values,
                x=corr.columns,
                y=corr.index,
                zmin=-1,
                zmax=1,
                colorscale=[[0.0, "#3B6EA5"], [0.5, "#F9F8F1"], [1.0, "#B85450"]],
                text=[[f"{v:.2f}" for v in row] for row in corr.values],
                texttemplate="%{text}",
            )
        )
        fig_corr.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_corr, use_container_width=True)
        st.caption("相关系数越接近 0 或为负数（如国债、黄金对 A 股），分散降回撤的效果越强。")

    with col_crisis:
        st.subheader("3. 历史极端股灾回放压力测试")
        if len(crisis_df) > 0:
            st.dataframe(crisis_df, use_container_width=True, hide_index=True, height=280)
        else:
            st.info("当前所选时间区间未覆盖典型历史股灾窗口，可拉长左侧回测区间查看。")

    st.divider()
    st.subheader("4. 参数鲁棒性扫描（防过拟合：红利权重 × 金债稳定器权重）")
    if st.button("🚀 运行 2D 参数鲁棒性扫描 (30 组网格)", key="run_rob"):
        with st.spinner("正在扫描红利(30%~70%) × 金债(0%~40%) 30 组参数..."):
            sh_mat, dd_mat = run_robustness_grid(df_slice, cfg)
        r_c1, r_c2 = st.columns(2)
        with r_c1:
            fig_r1 = go.Figure(
                data=go.Heatmap(
                    z=sh_mat.values, x=sh_mat.columns, y=sh_mat.index,
                    colorscale="YlGn",
                    text=[[f"{v:.2f}" for v in row] for row in sh_mat.values],
                    texttemplate="%{text}",
                )
            )
            fig_r1.update_layout(title="夏普比率高原图（越高越优）", height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_r1, use_container_width=True)
        with r_c2:
            fig_r2 = go.Figure(
                data=go.Heatmap(
                    z=dd_mat.values, x=dd_mat.columns, y=dd_mat.index,
                    colorscale="RdYlGn",
                    text=[[f"{v:.1f}%" for v in row] for row in dd_mat.values],
                    texttemplate="%{text}",
                )
            )
            fig_r2.update_layout(title="最大回撤热力图（越绿越稳健）", height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_r2, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 4: LIVE SIGNAL & 6-BUCKET WHOLE-LOT REBALANCE CALCULATOR
# ------------------------------------------------------------------------------
with tab4:
    latest = df_all.iloc[-1]
    pe_col_name = "pe_pct_10y" if cfg.use_10y_pe else "pe_pct_5y"
    live_pe = float(latest["pe_ttm"])
    live_pe_pct = float(latest[pe_col_name]) if pd.notna(latest[pe_col_name]) else 0.50
    live_dd60 = float(latest["dd60_300"])
    live_tgt_300, live_regime = compute_target_300(cfg, live_pe_pct, live_dd60)

    live_tgt_div = cfg.div_target
    live_tgt_ndq = cfg.ndq_target
    live_tgt_gold = cfg.gold_target
    live_tgt_bond = cfg.bond_target

    max_inv = max(0.0, 1.0 - cfg.cash_floor)
    tot_req = live_tgt_div + live_tgt_300 + live_tgt_ndq + live_tgt_gold + live_tgt_bond
    if tot_req > max_inv and tot_req > 0:
        sc = max_inv / tot_req
        live_tgt_div *= sc
        live_tgt_300 *= sc
        live_tgt_ndq *= sc
        live_tgt_gold *= sc
        live_tgt_bond *= sc
    live_tgt_cash = max(0.0, 1.0 - live_tgt_div - live_tgt_300 - live_tgt_ndq - live_tgt_gold - live_tgt_bond)

    st.subheader(f"🧭 最新市场状态信号（数据截至 {latest['date'].strftime('%Y-%m-%d')}）")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("沪深300 PE-TTM", f"{live_pe:.2f}", f"{'10年' if cfg.use_10y_pe else '5年'}分位 {live_pe_pct*100:.1f}%")
    s2.metric("沪深300 距60日高点回撤", f"{live_dd60*100:.2f}%", live_regime)
    s3.metric(
        "当前策略股票总仓位",
        f"{(live_tgt_div + live_tgt_300 + live_tgt_ndq)*100:.0f}%",
        f"金债+现金 {(live_tgt_gold + live_tgt_bond + live_tgt_cash)*100:.0f}%",
    )
    est_stress = -(live_tgt_div * 25.0 + live_tgt_300 * 35.0 + live_tgt_ndq * 30.0 - live_tgt_bond * 3.0)
    s4.metric("压力测试预估回撤", f"{est_stress:.1f}%", "按权益大跌25%-35%估算")

    st.divider()
    st.subheader("⚖️ 实盘全资产整手调仓计算器（默认填入你 11-30 持仓）")
    c_r1 = st.columns(3)
    cur_div_mv = c_r1[0].number_input("当前红利核心持仓 (¥)", min_value=0.0, value=680687.0, step=10000.0)
    cur_300_mv = c_r1[1].number_input("当前沪深300 510300 (¥)", min_value=0.0, value=0.0, step=10000.0)
    cur_ndq_mv = c_r1[2].number_input("当前纳指100 513100 (¥)", min_value=0.0, value=0.0, step=10000.0)

    c_r2 = st.columns(3)
    cur_gold_mv = c_r2[0].number_input("当前黄金ETF 518880 (¥)", min_value=0.0, value=0.0, step=10000.0)
    cur_bond_mv = c_r2[1].number_input("当前国债ETF 511010 (¥)", min_value=0.0, value=0.0, step=10000.0)
    cur_cash_mv = c_r2[2].number_input("当前现金 + 货币ETF (¥)", min_value=0.0, value=314436.38, step=10000.0)

    tot_nav = cur_div_mv + cur_300_mv + cur_ndq_mv + cur_gold_mv + cur_bond_mv + cur_cash_mv
    px_300 = float(latest["close_300"]) if "close_300" in latest and pd.notna(latest["close_300"]) else 4.18
    px_ndq = float(latest["tr_ndq"]) if "tr_ndq" in latest and pd.notna(latest["tr_ndq"]) else 1.80
    px_gold = float(latest["tr_gold"]) if "tr_gold" in latest and pd.notna(latest["tr_gold"]) else 6.00
    px_bond = float(latest["tr_bond"]) if "tr_bond" in latest and pd.notna(latest["tr_bond"]) else 115.0

    if tot_nav > 0:
        items_reb = [
            ("红利核心 (15只个股)", cur_div_mv, live_tgt_div, None),
            ("沪深300 ETF (510300)", cur_300_mv, live_tgt_300, px_300),
            ("纳指100 ETF (513100)", cur_ndq_mv, live_tgt_ndq, px_ndq),
            ("黄金 ETF (518880)", cur_gold_mv, live_tgt_gold, px_gold),
            ("5年期国债 ETF (511010)", cur_bond_mv, live_tgt_bond, px_bond),
            ("现金及货币ETF (511880)", cur_cash_mv, live_tgt_cash, None),
        ]
        reb_rows = []
        for lbl, cmv, tw, px in items_reb:
            tmv = tot_nav * tw
            diff = tmv - cmv
            if px and abs(diff) >= 500:
                lots = int(round(diff / (px * 100.0)))
                lot_str = f"{lots:+d} 手 (约 {lots*100:+d} 份 @ ¥{px:.2f})"
            elif lbl.startswith("红利"):
                lot_str = "按个股偏离明细表整手调整"
            else:
                lot_str = "—"
            fee_est = max(5.0, abs(diff) * 0.00025) if (abs(diff) >= 500 and not lbl.startswith("现金")) else 0.0
            reb_rows.append({
                "资产大类": lbl,
                "当前市值": f"¥{cmv:,.0f}",
                "当前占比": f"{cmv/tot_nav*100:.1f}%",
                "目标占比": f"{tw*100:.1f}%",
                "目标金额": f"¥{tmv:,.0f}",
                "调仓差额": f"{diff:+,.0f} 元",
                "建议整手下单": lot_str,
                "预估佣金": f"¥{fee_est:.1f}" if fee_est > 0 else "¥0",
            })
        st.dataframe(pd.DataFrame(reb_rows), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 5: FUNDAMENTAL RED-FLAG SCREENER (LIVE AKSHARE + 15-STOCK WATCHLIST)
# ------------------------------------------------------------------------------
with tab5:
    st.subheader("🔍 个股联网财报排雷 + 5年估值分位体检（好公司 + 好价格双关模型）")
    st.caption("完整选股策略、7维排雷、估值纪律与长期避坑6大铁律已永久记录在仓库 `docs/基本面排雷与财报分析手册.md`（v3）。")

    f_c1, f_c2 = st.columns([2, 1])
    query_code = f_c1.text_input("输入任意 A 股 6 位代码进行联网体检（如 603127 昭衍新药、600309 万华化学、600900 长江电力）", value="603127")
    if f_c2.button("🌐 联网拉取财报 + 5年估值体检", use_container_width=True):
        with st.spinner(f"正在拉取 {query_code} 财务摘要与近5年 PE/PB 历史分位..."):
            try:
                recent_df, check_list = fetch_stock_financial_summary(query_code)
                val_checks = fetch_stock_valuation_percentiles(query_code)
                all_checks = check_list + val_checks
                st.success(f"已完成 {query_code} 双关体检（最新财报期：{recent_df.iloc[0, 0]}）")
                if all_checks:
                    st.dataframe(pd.DataFrame(all_checks), use_container_width=True, hide_index=True)
                with st.expander("查看近 8 期原始财务摘要表", expanded=False):
                    st.dataframe(recent_df, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"拉取失败（请确认网络通畅或代码正确）: {exc}")

    st.divider()
    st.subheader("🚀 沪深300 互补精选台账（方案 A · 纯主板 6 强 + 4 只降级/高估观察池）")
    st.caption("全部无需创业板权限，过「好公司 + 3年正FCF + 零商誉/研发资本化雷 + 好价格」四关；单股上限 ≤ 总资产 3%，分 3 笔建仓。")
    st.dataframe(pd.DataFrame(CSI300_PLAN_A_WATCHLIST), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("📋 红利核心股体检台账（15 → 13 核心 · 截至 2026 Q3）")
    st.dataframe(pd.DataFrame(CORE_15_WATCHLIST), use_container_width=True, hide_index=True)

    with st.expander("📖 查看 v3.2 双轨选股、估值纪律与长期避坑 8 大铁律摘要"):
        st.markdown(
            """
            - **好公司红线（7维财报排雷）：** `扣非净利占比 ≥ 80%`（`< 60%` 严禁用表观 PE）；非银行股 `净现比 ≥ 0.8x` 且 `3年累计自由现金流为正`；银行股 `不良率 < 1.60%` 且 `拨备 ≥ 180%`。
            - **好价格纪律（4把估值尺子）：** 查近 5 年 **PE-TTM 分位** 与 **PB 分位**（防周期股低 PE 陷阱）；`PE 与 PB 同 > 70% 分位` 一律放观察池不追高；绿灯深跌股用 **3 笔建仓法** + **单股仓位 ≤ 3%** 防接飞刀。
            - **长期避坑 8 大铁律：** ① 累计分红+回购 > 累计股权融资且大股东质押率 ≤ 30%；② 只买行业 CR1/CR2 绝对龙头防夕阳价值陷阱；③ 避开存贷双高、商誉/净资产 > 25%（迈瑞/潍柴）、在建工程万年不转固；④ 看 3–5 年累计自由现金流与现金/短债覆盖防重资产烧钱（比亚迪/万华）；⑤ 单一大客户/海外政策依赖严控小仓位；⑥ 左侧只买底仓，右侧看季报毛利/扣非企稳再加仓；⑦ 创新药/科技股剔除一次性 BD 授权首付款与 >20% 研发资本化后重算真实 PE（恒瑞医药）；⑧ **防估值中枢永久下移陷阱**：不迷信 5 年 PE 分位，下单前必查单季扣非趋势、前瞻盈利增速匹配度、H股折价与近 6 周是否短线超买（青岛啤酒案例）。
            """
        )
