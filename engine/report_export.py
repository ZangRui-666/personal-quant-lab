from datetime import datetime
import html
import pandas as pd
import plotly.graph_objects as go

from engine.backtest import BacktestResult


def build_standalone_html_report(
    res: BacktestResult,
    fig_equity: go.Figure,
    crisis_df: pd.DataFrame,
    source_label: str,
) -> str:
    """Generate a portable, self-contained HTML backtest snapshot."""
    m = res.metrics
    cfg = res.config
    chart_html = fig_equity.to_html(full_html=False, include_plotlyjs="cdn")

    yr_rows = "".join(
        f"<tr><td>{y}</td><td style='color:{'#125C49' if v >= 0 else '#B85450'};font-weight:600'>{v*100:+.2f}%</td></tr>"
        for y, v in res.yearly_returns.items()
    )
    crisis_html = crisis_df.to_html(index=False, border=0, classes="tbl") if len(crisis_df) > 0 else "<p>无重叠极端区间</p>"

    title = html.escape(cfg.name)
    src = html.escape(source_label)
    gen_ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · 量化回测报告</title>
<style>
  body {{ margin:0; background:#f6f4ed; color:#172d2a; font:15px/1.6 "PingFang SC","Microsoft YaHei",system-ui,sans-serif; }}
  main {{ max-width:1160px; margin:auto; padding:32px 22px 64px; }}
  header {{ border-top:6px solid #125c49; border-bottom:1px solid #dddcd2; padding:22px 0 16px; margin-bottom:24px; }}
  h1 {{ margin:0 0 6px; font-size:28px; color:#125c49; }}
  .meta {{ color:#4f635e; font-size:13px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:12px; margin:20px 0; }}
  .card {{ background:#fffdf8; border:1px solid #dddcd2; border-radius:10px; padding:14px 16px; }}
  .card small {{ color:#4f635e; display:block; font-size:12px; }}
  .card strong {{ font-size:22px; color:#125c49; }}
  .box {{ background:#fffdf8; border:1px solid #dddcd2; border-radius:10px; padding:18px; margin:20px 0; overflow-x:auto; }}
  table.tbl {{ border-collapse:collapse; width:100%; font-size:13.5px; }}
  table.tbl th, table.tbl td {{ padding:8px 10px; border-bottom:1px solid #e9e7dc; text-align:left; }}
  table.tbl th {{ background:#e4ede5; }}
</style>
</head>
<body>
<main>
  <header>
    <h1>{title}</h1>
    <div class="meta">生成时间：{gen_ts} · 数据源：{src} · 区间：{res.daily['date'].iloc[0].strftime('%Y-%m-%d')} 至 {res.daily['date'].iloc[-1].strftime('%Y-%m-%d')}</div>
  </header>

  <div class="grid">
    <div class="card"><small>时间加权累计收益</small><strong>{m['total_return']*100:+.2f}%</strong></div>
    <div class="card"><small>年化收益 (CAGR)</small><strong>{m['cagr']*100:+.2f}%</strong></div>
    <div class="card"><small>最大回撤 ({m['max_dd_date']})</small><strong style="color:#9a3f2e">{m['max_dd']*100:.2f}%</strong></div>
    <div class="card"><small>夏普 / 卡玛比率</small><strong>{m['sharpe']:.2f} / {m['calmar']:.2f}</strong></div>
    <div class="card"><small>累计投入 / 期末资产</small><strong>¥{m['end_nav']:,.0f}</strong><small>本金 ¥{m['total_contributed']:,.0f}</small></div>
    <div class="card"><small>正收益年份 / 调仓</small><strong>{m['win_years']}/{m['total_years']} 年</strong><small>{m['trade_count']} 次 · 费 ¥{m['total_fees']:,.0f}</small></div>
  </div>

  <div class="box">
    <h3>策略参数快照</h3>
    <p>红利核心 <b>{cfg.div_target*100:.0f}%</b> · 沪深300模式 <b>{cfg.csi300_mode}</b> (基准 {cfg.csi300_base*100:.0f}%) ·
       纳指100 <b>{cfg.ndq_target*100:.0f}%</b> · 黄金518880 <b>{cfg.gold_target*100:.0f}%</b> · 国债511010 <b>{cfg.bond_target*100:.0f}%</b> ·
       现金底线 <b>{cfg.cash_floor*100:.0f}%</b> · 月定投 <b>¥{cfg.monthly_contribution:,.0f}</b></p>
  </div>

  <div class="box">
    <h3>净值与回撤交互式曲线</h3>
    {chart_html}
  </div>

  <div class="box">
    <h3>历史极端股灾回放</h3>
    {crisis_html}
  </div>

  <div class="box">
    <h3>逐年收益率</h3>
    <table class="tbl"><thead><tr><th>年份</th><th>策略收益率</th></tr></thead><tbody>{yr_rows}</tbody></table>
  </div>
</main>
</body>
</html>"""
