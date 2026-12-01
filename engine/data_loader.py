import os
import pandas as pd

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def load_etf_total_return(data_dir: str, price_file: str, div_file: str) -> pd.DataFrame:
    """Reconstruct daily ETF total return series (dividends reinvested at ex-div close)."""
    df = pd.read_csv(os.path.join(data_dir, price_file))
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    div_path = os.path.join(data_dir, div_file)
    if os.path.exists(div_path) and os.path.getsize(div_path) > 5:
        div = pd.read_csv(div_path)
        div["date"] = pd.to_datetime(div["日期"])
        div = div.sort_values("date")
        div["dps"] = div["累计分红"].diff().fillna(div["累计分红"])
        df = df.merge(div[["date", "dps"]], on="date", how="left")
        df["dps"] = df["dps"].fillna(0.0)
    else:
        df["dps"] = 0.0

    tr = [1.0]
    for i in range(1, len(df)):
        ret = (df.loc[i, "close"] + df.loc[i, "dps"]) / df.loc[i - 1, "close"] - 1.0
        tr.append(tr[-1] * (1.0 + ret))
    df["tr"] = tr
    return df[["date", "close", "dps", "tr"]]


def load_market_dataset(data_dir: str = DEFAULT_DATA_DIR, div_source: str = "H20955_21Y") -> pd.DataFrame:
    """Load daily total return dataset with backward-only rolling 5Y/10Y CSI 300 PE percentile.

    div_source:
      - 'H20955_21Y':  2005-12-30 to latest (21Y official CSI Div Low Vol 100 TR + CSI 300 TR)
      - 'H00922_22Y':  2005-01-04 to latest (22Y official CSI Dividend TR + CSI 300 TR)
      - '515100_only': 2020-07-03 to latest (Live 515100 ETF + 510300 ETF)
      - '512890_only': 2019-01-18 to latest (Live 512890 ETF + 510300 ETF)
    """
    e300 = load_etf_total_return(data_dir, "sina_etf_sh510300.csv", "sina_etf_div_sh510300.csv")
    e515 = load_etf_total_return(data_dir, "sina_etf_sh515100.csv", "sina_etf_div_sh515100.csv")
    e512 = load_etf_total_return(data_dir, "sina_etf_sh512890.csv", "sina_etf_div_sh512890.csv")

    if div_source == "515100_only":
        full = e515[["date", "tr", "close"]].merge(
            e300[["date", "tr", "close"]], on="date", suffixes=("_div", "_300")
        )
    elif div_source == "512890_only":
        full = e512[["date", "tr", "close"]].merge(
            e300[["date", "tr", "close"]], on="date", suffixes=("_div", "_300")
        )
    elif div_source == "H00922_22Y":
        hdiv = pd.read_csv(os.path.join(data_dir, "csindex_H00922.csv"))[["日期", "收盘"]].rename(
            columns={"日期": "date", "收盘": "tr_div"}
        )
        h300 = pd.read_csv(os.path.join(data_dir, "csindex_H00300.csv"))[["日期", "收盘"]].rename(
            columns={"日期": "date", "收盘": "tr_300"}
        )
        hdiv["date"] = pd.to_datetime(hdiv["date"])
        h300["date"] = pd.to_datetime(h300["date"])
        hdiv = hdiv[hdiv["date"] >= "2005-01-04"]
        h300 = h300[h300["date"] >= "2005-01-04"]
        full = hdiv.merge(h300, on="date").sort_values("date").reset_index(drop=True)
    else:
        # Default: H20955_21Y (official CSIndex Total Return 2005-12-30 -> latest, no stitching needed)
        h955 = pd.read_csv(os.path.join(data_dir, "csindex_H20955.csv"))[["日期", "收盘"]].rename(
            columns={"日期": "date", "收盘": "tr_div"}
        )
        h300 = pd.read_csv(os.path.join(data_dir, "csindex_H00300.csv"))[["日期", "收盘"]].rename(
            columns={"日期": "date", "收盘": "tr_300"}
        )
        h955["date"] = pd.to_datetime(h955["date"])
        h300["date"] = pd.to_datetime(h300["date"])
        h955 = h955[h955["date"] >= "2005-12-30"]
        h300 = h300[h300["date"] >= "2005-12-30"]
        full = h955.merge(h300, on="date").sort_values("date").reset_index(drop=True)

    full = full.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    # Strictly backward-looking rolling 5-year / 10-year PE-TTM percentile (zero lookahead)
    pe = pd.read_csv(os.path.join(data_dir, "pe_lg_000300.csv"))
    pe["date"] = pd.to_datetime(pe["日期"])
    pe = pe.sort_values("date").reset_index(drop=True)
    pe["pe_ttm"] = pe["滚动市盈率"]
    pe["pe_pct_5y"] = pe["pe_ttm"].rolling(60, min_periods=12).apply(
        lambda x: (x[:-1] <= x[-1]).mean(), raw=True
    )
    pe["pe_pct_10y"] = pe["pe_ttm"].rolling(120, min_periods=12).apply(
        lambda x: (x[:-1] <= x[-1]).mean(), raw=True
    )

    full = pd.merge_asof(
        full,
        pe[["date", "pe_ttm", "pe_pct_5y", "pe_pct_10y"]],
        on="date",
        direction="backward",
    )
    full["dd60_300"] = full["tr_300"] / full["tr_300"].rolling(60, min_periods=1).max() - 1.0
    full["dd120_300"] = full["tr_300"] / full["tr_300"].rolling(120, min_periods=1).max() - 1.0

    # Merge optional cross-asset stabilizers (Gold 518880, Treasury 511010, Nasdaq 513100, available 2013+)
    for sym, col in [("sh518880", "tr_gold"), ("sh511010", "tr_bond"), ("sh513100", "tr_ndq")]:
        p_path = os.path.join(data_dir, f"sina_etf_{sym}.csv")
        if os.path.exists(p_path):
            edf = pd.read_csv(p_path)[["date", "close"]].rename(columns={"close": col})
            edf["date"] = pd.to_datetime(edf["date"])
            edf = edf.sort_values("date").drop_duplicates("date")
            full = full.merge(edf, on="date", how="left")
            full[col] = full[col].ffill()
        else:
            full[col] = float("nan")

    if div_source == "ALL_WEATHER_13Y":
        full = full.dropna(subset=["tr_gold", "tr_bond", "tr_ndq"]).reset_index(drop=True)

    return full


def refresh_market_data(data_dir: str = DEFAULT_DATA_DIR) -> list[str]:
    """Fetch latest CSIndex 20+Y TR series, ETF prices, dividends, and CSI 300 PE via akshare."""
    import akshare as ak
    from datetime import date

    end_str = date.today().strftime("%Y%m%d")
    logs = []
    for sym in ["H00300", "H20955", "H00922"]:
        df = ak.stock_zh_index_hist_csindex(symbol=sym, start_date="20050101", end_date=end_str)
        df.to_csv(os.path.join(data_dir, f"csindex_{sym}.csv"), index=False)
        logs.append(f"csindex_{sym}: {len(df)} rows (latest {df.iloc[-1, 0]})")

    for sym in ["sh510300", "sh515100", "sh512890", "sh518880", "sh511010", "sh513100"]:
        df = ak.fund_etf_hist_sina(symbol=sym)
        df.to_csv(os.path.join(data_dir, f"sina_etf_{sym}.csv"), index=False)
        logs.append(f"{sym}: {len(df)} rows (latest {df.iloc[-1, 0]})")
        if sym in ("sh510300", "sh515100", "sh512890"):
            div = ak.fund_etf_dividend_sina(symbol=sym)
            if len(div) > 0:
                div.to_csv(os.path.join(data_dir, f"sina_etf_div_{sym}.csv"), index=False)

    pe = ak.stock_index_pe_lg(symbol="沪深300")
    pe.to_csv(os.path.join(data_dir, "pe_lg_000300.csv"), index=False)
    logs.append(f"pe_lg_000300: {len(pe)} rows (latest {pe.iloc[-1, 0]})")
    return logs
