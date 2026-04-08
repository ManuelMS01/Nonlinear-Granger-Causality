#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "working" / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
WORKING_DIR = ROOT / "thesis_results_planning" / "working"
EXPORTS_ROOT = ROOT / "thesis_results_planning" / "exports"
PERSISTENT_THRESHOLD = 0.50

sys.path.insert(0, str(WORKING_DIR))
import planner_phase2_utils as phase2


METHOD_ORDER = ["gct", "ngc", "rnn"]
METHOD_LABELS = {slug: phase2.METHOD_SPECS[slug]["display_name"] for slug in METHOD_ORDER}
METHOD_SHORT = {slug: phase2.METHOD_SPECS[slug]["short_name"] for slug in METHOD_ORDER}
PRIMARY_SERIES_KEYS = {slug: phase2.METHOD_SPECS[slug]["series_col"] for slug in METHOD_ORDER}
METHOD_COLORS = {
    "gct": "#255F85",
    "ngc": "#D66A2C",
    "rnn": "#3B8F6E",
}
BENCHMARK_ORDER = [
    "Primary Network",
    "Markowitz Overlay",
    "Buy and Hold (EW Rebalanced)",
    "Buy and Hold (EW Static)",
    "Lagged Correlation",
    "Random Pairs",
    "Reverse Edge",
]
STAGE_ORDER = {
    "Raw": 1,
    "Raw_PCMCI": 2,
    "Raw_PCMCI_ETE": 3,
    "Raw_PCMCI_ETE_DTWKNN": 4,
    "Final_EqualWeight": 5,
    "Final_Markowitz": 6,
}
EDGE_BUCKET_ORDER = [
    "Persistent",
    "Transient",
    "HighStrength",
    "LowStrength",
    "CrossCluster",
    "WithinCluster",
    "HubLed",
    "NonHubLed",
]
CLUSTER_ORDER = ["low", "medium", "high", "unassigned"]
CLUSTER_COLORS = {
    "low": "#4C78A8",
    "medium": "#F2B701",
    "high": "#E45756",
    "unassigned": "#9D9D9D",
}
CONSENSUS_EDGE_COLORS = {
    "GCT+MLP": "#B5672A",
    "GCT+RNN": "#2F7D74",
    "MLP+RNN": "#6E8B2C",
    "GCT+MLP+RNN": "#1E1E1E",
}
SECTOR_ORDER = [
    "Energy",
    "Financials",
    "Health Care",
    "Consumer Staples",
    "Consumer Retail",
    "Industrials",
    "Information Technology",
    "Communication Services",
    "Other",
    "Unknown",
]
SECTOR_COLORS = {
    "Energy": "#4C78A8",
    "Financials": "#9C755F",
    "Health Care": "#59A14F",
    "Consumer Staples": "#F2CF5B",
    "Consumer Retail": "#F28E2B",
    "Industrials": "#7F7F7F",
    "Information Technology": "#4E79A7",
    "Communication Services": "#E15759",
    "Other": "#B6992D",
    "Unknown": "#B0B0B0",
}
PLOT_BACKGROUND = "#FFFFFF"
GRID_COLOR = "#D8DEE5"
TEXT_MUTED = "#4B5563"
REGIME_SPECS = [
    ("Post-Reopening / Pre-Tightening", pd.Timestamp("2021-09-13"), pd.Timestamp("2022-03-16")),
    ("2022 Tightening Shock", pd.Timestamp("2022-03-17"), pd.Timestamp("2022-12-30")),
    ("2023 AI / Disinflation", pd.Timestamp("2023-01-03"), pd.Timestamp("2023-12-29")),
    ("2024 Broadening", pd.Timestamp("2024-01-02"), pd.Timestamp("2024-12-31")),
]

plt.rcParams.update(
    {
        "figure.facecolor": PLOT_BACKGROUND,
        "axes.facecolor": PLOT_BACKGROUND,
        "axes.edgecolor": "#B7C0CA",
        "axes.labelcolor": "#1F2933",
        "axes.titlecolor": "#111827",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "grid.color": GRID_COLOR,
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9,
    }
)


def slugify(text: str) -> str:
    chars = [ch.lower() if ch.isalnum() else "_" for ch in str(text)]
    slug = "".join(chars)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_") or "item"


def utc_stamp() -> str:
    return pd.Timestamp.utcnow().strftime("%Y%m%d_%H%M%SZ")


def ensure_dirs(base: Path) -> dict[str, Path]:
    tables_dir = base / "tables"
    figures_dir = base / "figures"
    notes_dir = base / "notes"
    for path in [base, tables_dir, figures_dir, notes_dir]:
        path.mkdir(parents=True, exist_ok=True)
    return {"base": base, "tables": tables_dir, "figures": figures_dir, "notes": notes_dir}


def save_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor=PLOT_BACKGROUND)
    plt.close(fig)


def method_sort_key(slug: str) -> int:
    return METHOD_ORDER.index(slug) if slug in METHOD_ORDER else len(METHOD_ORDER)


def ordered_method_frame(df: pd.DataFrame, column: str = "method_slug") -> pd.DataFrame:
    if len(df) == 0 or column not in df.columns:
        return df
    out = df.copy()
    out["_method_order"] = out[column].map(method_sort_key)
    out = out.sort_values(["_method_order"] + [c for c in out.columns if c != "_method_order"]).drop(columns="_method_order")
    return out


def style_axis(ax: plt.Axes, title: str, ylabel: str | None = None, xlabel: str | None = None, percent: bool = False) -> None:
    ax.set_title(title, fontsize=12, weight="bold")
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))


def finalize_figure(
    fig: plt.Figure,
    output_path: Path,
    *,
    footnote: str | None = None,
    top: float = 0.90,
    bottom: float = 0.12,
    left: float = 0.06,
    right: float = 0.98,
    wspace: float = 0.24,
    hspace: float = 0.24,
) -> None:
    fig.subplots_adjust(top=top, bottom=bottom, left=left, right=right, wspace=wspace, hspace=hspace)
    if footnote:
        fig.text(0.5, 0.015, footnote, ha="center", va="bottom", fontsize=9, color=TEXT_MUTED)
    save_figure(fig, output_path)


def build_cluster_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markeredgecolor="#2F2F2F", markersize=8.5, label=cluster.title())
        for cluster, color in CLUSTER_COLORS.items()
        if cluster != "unassigned"
    ]


def add_figure_legend(
    fig: plt.Figure,
    handles: list[Line2D],
    *,
    loc: str = "upper center",
    bbox_to_anchor: tuple[float, float] = (0.5, 0.93),
    ncol: int | None = None,
) -> None:
    if not handles:
        return
    fig.legend(
        handles=handles,
        loc=loc,
        bbox_to_anchor=bbox_to_anchor,
        ncol=ncol or len(handles),
        frameon=False,
        handlelength=1.6,
        columnspacing=1.2,
    )


def asset_network_footnote() -> str:
    return "Arrows indicate leader -> follower. Edge width scales with edge strength = -log10(p)."


def comparable_strength_footnote() -> str:
    return "Percentile and z-score are standardized within method; hybrid blends within-method significance and method-native effect size."


def load_ticker_map() -> dict[int, str]:
    candidates = [
        ROOT / "StockDataSetFull_cleaned.csv",
        ROOT / "StockDataSetFull.csv",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path, usecols=lambda col: col in {"PERMNO", "TICKER", "date"}, low_memory=False)
        except Exception:
            continue
        if "PERMNO" not in df.columns:
            continue
        df["PERMNO"] = pd.to_numeric(df["PERMNO"], errors="coerce")
        df = df.dropna(subset=["PERMNO"]).copy()
        df["PERMNO"] = df["PERMNO"].astype(int)
        if "TICKER" not in df.columns:
            df["TICKER"] = df["PERMNO"].astype(str)
        df["TICKER"] = df["TICKER"].astype(str).str.strip().replace({"": np.nan})
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.sort_values(["PERMNO", "date"])
        latest = df.dropna(subset=["TICKER"]).drop_duplicates(subset=["PERMNO"], keep="last")
        if len(latest):
            return dict(zip(latest["PERMNO"], latest["TICKER"].str.upper()))
    return {}


def clean_optional_label(value, fallback: str | None = None) -> str | None:
    if pd.isna(value):
        return fallback
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null"}:
        return fallback
    return text


def classify_broad_sector_from_sic(sic_code) -> str:
    if pd.isna(sic_code):
        return "Unknown"
    sic = int(sic_code)
    if 1000 <= sic <= 1499 or 2900 <= sic <= 2999:
        return "Energy"
    if 2000 <= sic <= 2099 or 2840 <= sic <= 2849:
        return "Consumer Staples"
    if 2830 <= sic <= 2839 or 3840 <= sic <= 3859:
        return "Health Care"
    if 3500 <= sic <= 3569:
        return "Industrials"
    if 3570 <= sic <= 3579 or 3660 <= sic <= 3692 or 7370 <= sic <= 7379:
        return "Information Technology"
    if 4800 <= sic <= 4899:
        return "Communication Services"
    if 5200 <= sic <= 5999:
        return "Consumer Retail"
    if 6000 <= sic <= 6999:
        return "Financials"
    return "Other"


def load_sector_table() -> pd.DataFrame:
    candidates = [
        ROOT / "StockDataSetFull_cleaned.csv",
        ROOT / "StockDataSetFull.csv",
    ]
    for path in candidates:
        if not path.exists():
            continue
        columns_needed = {"PERMNO", "TICKER", "date", "sector", "SICCD", "HSICCD"}
        try:
            df = pd.read_csv(path, usecols=lambda col: col in columns_needed, low_memory=False)
        except Exception:
            continue
        if "PERMNO" not in df.columns:
            continue

        df["PERMNO"] = pd.to_numeric(df["PERMNO"], errors="coerce")
        df = df.dropna(subset=["PERMNO"]).copy()
        df["PERMNO"] = df["PERMNO"].astype(int)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.sort_values(["PERMNO", "date"])

        latest = df.drop_duplicates(subset=["PERMNO"], keep="last").copy()
        latest["ticker"] = latest.get("TICKER", latest["PERMNO"]).map(lambda value: clean_optional_label(value, fallback="")).fillna("")
        latest["ticker"] = latest["ticker"].replace({"": np.nan})
        latest["sic_code"] = pd.to_numeric(latest.get("SICCD"), errors="coerce")
        if "HSICCD" in latest.columns:
            latest["sic_code"] = latest["sic_code"].fillna(pd.to_numeric(latest["HSICCD"], errors="coerce"))
        if "sector" in latest.columns:
            latest["raw_sector"] = latest["sector"].map(lambda value: clean_optional_label(value))
        else:
            latest["raw_sector"] = np.nan
        latest["derived_sector"] = latest["sic_code"].map(classify_broad_sector_from_sic)
        latest["broad_sector"] = latest["raw_sector"].fillna(latest["derived_sector"]).fillna("Unknown")
        latest["sector_source"] = np.where(
            latest["raw_sector"].notna(),
            "dataset_sector",
            np.where(latest["derived_sector"].ne("Unknown"), "sic_derived_broad_sector", "unknown"),
        )
        latest["broad_sector"] = latest["broad_sector"].fillna("Unknown")
        latest["ticker"] = latest["ticker"].fillna(latest["PERMNO"].astype(str))
        out = latest.loc[:, ["PERMNO", "ticker", "sic_code", "broad_sector", "sector_source"]].copy()
        out = out.rename(columns={"PERMNO": "permno", "broad_sector": "sector"})
        return out.sort_values(["sector", "ticker", "permno"]).reset_index(drop=True)

    return pd.DataFrame(columns=["permno", "ticker", "sic_code", "sector", "sector_source"])


def sector_sort_key(value: str) -> int:
    return SECTOR_ORDER.index(value) if value in SECTOR_ORDER else len(SECTOR_ORDER)


def ordered_sector_frame(df: pd.DataFrame, column: str = "sector") -> pd.DataFrame:
    if len(df) == 0 or column not in df.columns:
        return df
    out = df.copy()
    out["_sector_order"] = out[column].map(sector_sort_key)
    out = out.sort_values(["_sector_order"] + [c for c in out.columns if c != "_sector_order"]).drop(columns="_sector_order")
    return out


def permno_label(permno, ticker_map: dict[int, str]) -> str:
    if pd.isna(permno):
        return ""
    permno_int = int(permno)
    ticker = ticker_map.get(permno_int)
    return f"{ticker} ({permno_int})" if ticker else str(permno_int)


def common_benchmark_series(catalog: pd.DataFrame, column_name: str) -> pd.Series | None:
    for _, row in catalog.iterrows():
        df = phase2.load_run_table(row, "series_map_test.csv", folder="series")
        if len(df) and column_name in df.columns:
            out = df.loc[:, ["date", column_name]].copy()
            out["date"] = pd.to_datetime(out["date"])
            out[column_name] = pd.to_numeric(out[column_name], errors="coerce")
            out = out.dropna()
            return out.set_index("date")[column_name].sort_index()
    return None


def compute_drawdown_series(returns) -> pd.Series:
    returns = pd.Series(returns, dtype=float).dropna()
    if len(returns) == 0:
        return pd.Series(dtype=float)
    cumulative = (1.0 + returns).cumprod()
    return (cumulative / cumulative.cummax()) - 1.0


def run_trade_settings(run_row: pd.Series) -> tuple[dict, int, float]:
    manifest = json.loads(Path(str(run_row["manifest_path"])).read_text())
    metadata = manifest.get("metadata", {})
    execution_delay = int(metadata.get("execution_delay", 0))
    cost_rate = (
        float(metadata.get("half_spread_bps", 0.0))
        + float(metadata.get("commission_bps", 0.0))
        + float(metadata.get("slippage_bps", 0.0))
    ) / 10000.0
    return manifest, execution_delay, cost_rate


def prepare_cross_method_edge_overlap(catalog: pd.DataFrame, include_lag: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    edge_sets: dict[str, set[tuple[int, int] | tuple[int, int, int]]] = {}
    for _, row in catalog.iterrows():
        df = phase2.load_run_table(row, "final_edge_metadata.csv")
        if len(df) == 0:
            continue
        working = df.copy()
        working["X_permno"] = pd.to_numeric(working["X_permno"], errors="coerce")
        working["Y_permno"] = pd.to_numeric(working["Y_permno"], errors="coerce")
        working["best_lag"] = pd.to_numeric(working.get("best_lag"), errors="coerce")
        working = working.dropna(subset=["X_permno", "Y_permno"])
        if include_lag:
            working = working.dropna(subset=["best_lag"])
            edge_sets[row["method_slug"]] = {
                (int(x), int(y), int(lag)) for x, y, lag in working[["X_permno", "Y_permno", "best_lag"]].itertuples(index=False, name=None)
            }
        else:
            edge_sets[row["method_slug"]] = {
                (int(x), int(y)) for x, y in working[["X_permno", "Y_permno"]].itertuples(index=False, name=None)
            }

    rows = []
    methods = [slug for slug in METHOD_ORDER if slug in edge_sets]
    for left in methods:
        for right in methods:
            lhs = edge_sets[left]
            rhs = edge_sets[right]
            intersection = len(lhs & rhs)
            union = len(lhs | rhs)
            rows.append(
                {
                    "left_method_slug": left,
                    "left_method": METHOD_SHORT[left],
                    "right_method_slug": right,
                    "right_method": METHOD_SHORT[right],
                    "include_lag": include_lag,
                    "left_edge_count": len(lhs),
                    "right_edge_count": len(rhs),
                    "intersection_count": intersection,
                    "union_count": union,
                    "jaccard_overlap": float(intersection / union) if union else np.nan,
                    "left_overlap_share": float(intersection / len(lhs)) if len(lhs) else np.nan,
                    "right_overlap_share": float(intersection / len(rhs)) if len(rhs) else np.nan,
                }
            )

    long_df = pd.DataFrame(rows)
    heatmap_df = long_df.pivot(index="left_method", columns="right_method", values="jaccard_overlap").reindex(
        index=[METHOD_SHORT[slug] for slug in methods],
        columns=[METHOD_SHORT[slug] for slug in methods],
    )
    return long_df, heatmap_df


def prepare_strongest_edges(catalog: pd.DataFrame, ticker_map: dict[int, str], top_n: int = 10) -> pd.DataFrame:
    rows = []
    for _, row in catalog.iterrows():
        df = phase2.load_run_table(row, "final_edge_metadata.csv")
        if len(df) == 0:
            continue
        working = df.copy()
        working["strength"] = pd.to_numeric(working["strength"], errors="coerce")
        working["appearance_ratio"] = pd.to_numeric(working["appearance_ratio"], errors="coerce")
        working = working.sort_values(["strength", "appearance_ratio"], ascending=[False, False]).head(top_n).copy()
        working["rank_within_method"] = range(1, len(working) + 1)
        working["method_slug"] = row["method_slug"]
        working["method"] = row["method_display"]
        working["source_label"] = working["X_permno"].map(lambda value: permno_label(value, ticker_map))
        working["target_label"] = working["Y_permno"].map(lambda value: permno_label(value, ticker_map))
        rows.append(
            working.loc[
                :,
                [
                    "method_slug",
                    "method",
                    "rank_within_method",
                    "edge_label",
                    "source_label",
                    "target_label",
                    "strength",
                    "appearance_ratio",
                    "persistence_bucket",
                    "hub_bucket",
                    "cluster_pair",
                ],
            ]
        )
    return ordered_method_frame(pd.concat(rows, ignore_index=True) if rows else pd.DataFrame())


def prepare_strongest_source_nodes(catalog: pd.DataFrame, ticker_map: dict[int, str], top_n: int = 10) -> pd.DataFrame:
    rows = []
    for _, row in catalog.iterrows():
        df = phase2.load_run_table(row, "final_edge_metadata.csv")
        if len(df) == 0:
            continue
        working = df.copy()
        working["strength"] = pd.to_numeric(working["strength"], errors="coerce")
        working["appearance_ratio"] = pd.to_numeric(working["appearance_ratio"], errors="coerce")
        grouped = (
            working.groupby("X_permno", dropna=False)
            .agg(
                total_strength=("strength", "sum"),
                mean_strength=("strength", "mean"),
                mean_appearance_ratio=("appearance_ratio", "mean"),
                edge_count=("edge_label", "count"),
                persistent_edge_count=("bucket_persistent", lambda s: int(pd.Series(s).fillna(False).astype(bool).sum())),
            )
            .reset_index()
            .sort_values(["total_strength", "edge_count"], ascending=[False, False])
            .head(top_n)
            .copy()
        )
        grouped["method_slug"] = row["method_slug"]
        grouped["method"] = row["method_display"]
        grouped["rank_within_method"] = range(1, len(grouped) + 1)
        grouped["node_label"] = grouped["X_permno"].map(lambda value: permno_label(value, ticker_map))
        rows.append(grouped)
    return ordered_method_frame(pd.concat(rows, ignore_index=True) if rows else pd.DataFrame())


def prepare_snapshot_extremes(catalog: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in catalog.iterrows():
        df = phase2.load_run_table(row, "dynamic_snapshot_performance.csv")
        if len(df) == 0:
            continue
        working = df.copy()
        working["snapshot_date"] = pd.to_datetime(working["snapshot_date"])
        picks = {
            "Earliest": working.sort_values("snapshot_date").head(1),
            "Latest": working.sort_values("snapshot_date").tail(1),
            "Densest": working.sort_values(["n_edges", "snapshot_date"], ascending=[False, True]).head(1),
            "Sparsest": working.sort_values(["n_edges", "snapshot_date"], ascending=[True, True]).head(1),
            "BestForward": working.sort_values(["forward_ann_return", "snapshot_date"], ascending=[False, True]).head(1),
            "WorstForward": working.sort_values(["forward_ann_return", "snapshot_date"], ascending=[True, True]).head(1),
            "LowestOverlap": working.dropna(subset=["jaccard_to_previous"]).sort_values(["jaccard_to_previous", "snapshot_date"]).head(1),
        }
        for label, pick in picks.items():
            if len(pick) == 0:
                continue
            record = pick.iloc[0].to_dict()
            record["selection_label"] = label
            record["method_slug"] = row["method_slug"]
            record["method"] = row["method_display"]
            rows.append(record)
    return ordered_method_frame(pd.DataFrame(rows))


def prepare_persistent_portfolio_proxy(catalog: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in catalog.iterrows():
        edge_bucket = phase2.load_run_table(row, "edge_bucket_metrics.csv")
        full_metrics = phase2.load_run_table(row, "metrics_table.csv")
        if len(edge_bucket) == 0 or len(full_metrics) == 0:
            continue
        persistent = edge_bucket.loc[edge_bucket["stage"].astype(str) == "Persistent"]
        primary = full_metrics.loc[full_metrics["row_label"] == phase2.METHOD_SPECS[row["method_slug"]]["primary_after_row"]]
        if len(persistent) == 0 or len(primary) == 0:
            continue
        p_row = persistent.iloc[0]
        f_row = primary.iloc[0]
        rows.append(
            {
                "method_slug": row["method_slug"],
                "method": row["method_display"],
                "persistent_edge_count": p_row.get("edge_count"),
                "persistent_ann_return": p_row.get("after_ann_return"),
                "persistent_sharpe": p_row.get("after_sharpe"),
                "persistent_max_drawdown": p_row.get("after_max_drawdown"),
                "persistent_avg_turnover": p_row.get("after_avg_turnover"),
                "persistent_contribution_share_of_parent_pnl": p_row.get("contribution_share_of_parent_pnl"),
                "full_ann_return": f_row.get("ann_return"),
                "full_sharpe": f_row.get("sharpe"),
                "full_max_drawdown": f_row.get("max_drawdown"),
                "ann_return_delta": p_row.get("after_ann_return") - f_row.get("ann_return"),
                "sharpe_delta": p_row.get("after_sharpe") - f_row.get("sharpe"),
            }
        )
    return ordered_method_frame(pd.DataFrame(rows))


def compute_extended_metrics_local(ret, turnover=None, active_edges=None, freq: int = 252) -> dict:
    returns = pd.Series(ret, dtype=float).dropna()
    out = {
        "n_obs": int(len(returns)),
        "total_return": np.nan,
        "ann_return": np.nan,
        "ann_vol": np.nan,
        "sharpe": np.nan,
        "max_drawdown": np.nan,
        "mean_daily_return": np.nan,
        "hit_rate": np.nan,
        "avg_turnover": np.nan,
        "avg_active_edges": np.nan,
    }
    if len(returns) == 0:
        return out

    cum = (1.0 + returns).cumprod()
    total_return = float(cum.iloc[-1] - 1.0)
    ann_return = float((1.0 + total_return) ** (freq / len(returns)) - 1.0) if (1.0 + total_return) > 0 else np.nan
    ann_vol = float(returns.std(ddof=1) * np.sqrt(freq))
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
    peak = cum.cummax()
    drawdown = (cum / peak) - 1.0

    out.update(
        {
            "total_return": total_return,
            "ann_return": ann_return,
            "ann_vol": ann_vol,
            "sharpe": sharpe,
            "max_drawdown": float(drawdown.min()),
            "mean_daily_return": float(returns.mean()),
            "hit_rate": float((returns > 0).mean()),
        }
    )
    if turnover is not None:
        turnover_aligned = pd.Series(turnover, dtype=float).reindex(returns.index)
        out["avg_turnover"] = float(turnover_aligned.mean()) if turnover_aligned.notna().any() else np.nan
    if active_edges is not None:
        active_aligned = pd.Series(active_edges, dtype=float).reindex(returns.index)
        out["avg_active_edges"] = float(active_aligned.mean()) if active_aligned.notna().any() else np.nan
    return out


def load_award_results_pickle(run_dir: str | Path) -> dict | None:
    run_path = Path(str(run_dir))
    candidates = sorted(run_path.glob("*_award_results.pkl"))
    if len(candidates) == 0:
        return None
    return load_pickled_frame(candidates[0])


def rebuild_bundle_from_saved_pair_details(pair_details: dict, execution_delay: int, cost_rate: float, portfolio_label: str) -> dict:
    if not pair_details:
        return {
            "portfolio_after_cost": pd.Series(dtype=float, name=f"{portfolio_label}_AfterCost"),
            "portfolio_before_cost": pd.Series(dtype=float, name=f"{portfolio_label}_BeforeCost"),
            "portfolio_turnover": pd.Series(dtype=float, name="portfolio_turnover"),
            "portfolio_active_edges": pd.Series(dtype=float, name="portfolio_active_edges"),
            "pair_details": {},
            "edge_table": pd.DataFrame(columns=["X_permno", "Y_permno", "edge_label"]),
        }

    rebuilt_details = {}
    after_cols = {}
    before_cols = {}
    turnover_cols = {}
    active_cols = {}
    edge_rows = []

    for edge_key, detail in pair_details.items():
        detail_df = pd.DataFrame(detail).copy().sort_index()
        if len(detail_df) == 0 or "position" not in detail_df.columns or "ret_Y" not in detail_df.columns:
            continue
        edge = tuple(map(int, edge_key)) if isinstance(edge_key, tuple) else (int(edge_key), int(edge_key))
        label = f"{edge[0]}->{edge[1]}"
        detail_df["position"] = pd.to_numeric(detail_df["position"], errors="coerce")
        detail_df["ret_Y"] = pd.to_numeric(detail_df["ret_Y"], errors="coerce")
        detail_df["position_held"] = (
            detail_df["position"].copy()
            if execution_delay == 0
            else detail_df["position"].shift(int(execution_delay))
        )
        prev_held = detail_df["position_held"].shift(1).fillna(0.0)
        curr_held = detail_df["position_held"].fillna(0.0)
        detail_df["turnover_units"] = (curr_held - prev_held).abs()
        detail_df["trading_cost"] = float(cost_rate) * detail_df["turnover_units"]
        detail_df["ret_strategy_gross"] = detail_df["position_held"] * detail_df["ret_Y"]
        detail_df["ret_strategy"] = detail_df["ret_strategy_gross"] - detail_df["trading_cost"]
        detail_df = detail_df.dropna(subset=["ret_strategy"]).copy()
        if len(detail_df) == 0:
            continue

        rebuilt_details[edge] = detail_df
        after_cols[label] = pd.Series(detail_df["ret_strategy"], dtype=float).sort_index()
        before_cols[label] = pd.Series(detail_df["ret_strategy_gross"], dtype=float).sort_index()
        turnover_cols[label] = pd.Series(detail_df["turnover_units"], dtype=float).sort_index()
        active_cols[label] = (pd.Series(detail_df["position_held"], dtype=float).abs() > 0).astype(float).sort_index()
        edge_rows.append({"X_permno": edge[0], "Y_permno": edge[1], "edge_label": label})

    if not after_cols:
        return {
            "portfolio_after_cost": pd.Series(dtype=float, name=f"{portfolio_label}_AfterCost"),
            "portfolio_before_cost": pd.Series(dtype=float, name=f"{portfolio_label}_BeforeCost"),
            "portfolio_turnover": pd.Series(dtype=float, name="portfolio_turnover"),
            "portfolio_active_edges": pd.Series(dtype=float, name="portfolio_active_edges"),
            "pair_details": {},
            "edge_table": pd.DataFrame(columns=["X_permno", "Y_permno", "edge_label"]),
        }

    after_mat = pd.concat(after_cols, axis=1).sort_index()
    before_mat = pd.concat(before_cols, axis=1).sort_index()
    turnover_mat = pd.concat(turnover_cols, axis=1).sort_index()
    active_mat = pd.concat(active_cols, axis=1).sort_index()
    eval_index = after_mat.index.intersection(before_mat.index).intersection(turnover_mat.index).intersection(active_mat.index)

    portfolio_after = after_mat.loc[eval_index].mean(axis=1, skipna=True)
    portfolio_after.name = f"{portfolio_label}_AfterCost"
    portfolio_before = before_mat.loc[eval_index].mean(axis=1, skipna=True)
    portfolio_before.name = f"{portfolio_label}_BeforeCost"
    turnover = turnover_mat.loc[eval_index].mean(axis=1, skipna=True)
    turnover.name = "portfolio_turnover"
    active_edges = active_mat.loc[eval_index].sum(axis=1, skipna=True)
    active_edges.name = "portfolio_active_edges"
    return {
        "portfolio_after_cost": portfolio_after,
        "portfolio_before_cost": portfolio_before,
        "portfolio_turnover": turnover,
        "portfolio_active_edges": active_edges,
        "pair_details": rebuilt_details,
        "edge_table": pd.DataFrame(edge_rows),
    }


def prepare_true_persistent_portfolios(catalog: pd.DataFrame, persistent_threshold: float = 0.50) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    series_rows = []
    validation_rows = []

    for _, run_row in catalog.iterrows():
        results = load_award_results_pickle(run_row["resolved_run_dir"])
        if not isinstance(results, dict) or "delay1_bundle_test" not in results:
            continue

        manifest = json.loads(Path(str(run_row["manifest_path"])).read_text())
        metadata = manifest.get("metadata", {})
        execution_delay = int(metadata.get("execution_delay", 0))
        cost_rate = (
            float(metadata.get("half_spread_bps", 0.0))
            + float(metadata.get("commission_bps", 0.0))
            + float(metadata.get("slippage_bps", 0.0))
        ) / 10000.0

        delay_bundle = results.get("delay1_bundle_test", {})
        delay_details = delay_bundle.get("pair_details", {})
        final_edge_metadata = pd.DataFrame(results.get("final_edge_metadata", pd.DataFrame())).copy()
        if len(final_edge_metadata) == 0:
            continue
        final_edge_metadata["appearance_ratio"] = pd.to_numeric(final_edge_metadata.get("appearance_ratio"), errors="coerce")
        persistent_edges = final_edge_metadata.loc[final_edge_metadata["appearance_ratio"] >= float(persistent_threshold)].copy()
        persistent_keys = {
            (int(row.X_permno), int(row.Y_permno))
            for row in persistent_edges.loc[:, ["X_permno", "Y_permno"]].itertuples(index=False)
        }

        full_bundle = rebuild_bundle_from_saved_pair_details(
            delay_details,
            execution_delay=execution_delay,
            cost_rate=cost_rate,
            portfolio_label=f"{METHOD_SHORT[run_row['method_slug']]}_Full_Rebuilt",
        )
        persistent_detail_subset = {
            tuple(map(int, edge_key)): detail
            for edge_key, detail in delay_details.items()
            if tuple(map(int, edge_key)) in persistent_keys
        }
        persistent_bundle = rebuild_bundle_from_saved_pair_details(
            persistent_detail_subset,
            execution_delay=execution_delay,
            cost_rate=cost_rate,
            portfolio_label=f"{METHOD_SHORT[run_row['method_slug']]}_Persistent",
        )

        official_series_key = PRIMARY_SERIES_KEYS[run_row["method_slug"]]
        official_after = pd.Series(results["series_map_test"][official_series_key], dtype=float).sort_index()
        official_turnover = pd.Series(results["turnover_map_test"][official_series_key], dtype=float).sort_index()
        official_active = pd.Series(results["active_map_test"][official_series_key], dtype=float).sort_index()
        full_common = official_after.index.intersection(full_bundle["portfolio_after_cost"].index)
        full_diff = (official_after.loc[full_common] - full_bundle["portfolio_after_cost"].loc[full_common]).abs()

        full_metrics = compute_extended_metrics_local(official_after, turnover=official_turnover, active_edges=official_active)
        persistent_metrics = compute_extended_metrics_local(
            persistent_bundle["portfolio_after_cost"],
            turnover=persistent_bundle["portfolio_turnover"],
            active_edges=persistent_bundle["portfolio_active_edges"],
        )
        proxy_table = pd.DataFrame(results.get("edge_bucket_metrics", pd.DataFrame()))
        proxy_row = proxy_table.loc[proxy_table.get("stage", pd.Series(dtype=object)).astype(str) == "Persistent"].head(1)

        summary_row = {
            "method_slug": run_row["method_slug"],
            "method": run_row["method_display"],
            "persistent_threshold": float(persistent_threshold),
            "persistent_edge_count": int(len(persistent_edges)),
            "persistent_edge_share": float(len(persistent_edges) / len(final_edge_metadata)) if len(final_edge_metadata) else np.nan,
            "available_persistent_detail_count": int(len(persistent_detail_subset)),
            "full_rebuild_validation_max_abs_diff": float(full_diff.max()) if len(full_diff) else np.nan,
            "full_rebuild_validation_mean_abs_diff": float(full_diff.mean()) if len(full_diff) else np.nan,
        }
        for prefix, metrics in [("full", full_metrics), ("persistent_true", persistent_metrics)]:
            for metric_key, value in metrics.items():
                summary_row[f"{prefix}_{metric_key}"] = value
        summary_row["persistent_true_ann_return_delta_vs_full"] = summary_row["persistent_true_ann_return"] - summary_row["full_ann_return"]
        summary_row["persistent_true_sharpe_delta_vs_full"] = summary_row["persistent_true_sharpe"] - summary_row["full_sharpe"]
        summary_row["persistent_true_total_return_delta_vs_full"] = summary_row["persistent_true_total_return"] - summary_row["full_total_return"]
        if len(proxy_row):
            proxy = proxy_row.iloc[0]
            summary_row["persistent_proxy_ann_return"] = proxy.get("after_ann_return")
            summary_row["persistent_proxy_sharpe"] = proxy.get("after_sharpe")
            summary_row["persistent_proxy_total_return"] = proxy.get("after_total_return")
            summary_row["persistent_true_vs_proxy_ann_return_diff"] = summary_row["persistent_true_ann_return"] - proxy.get("after_ann_return")
            summary_row["persistent_true_vs_proxy_sharpe_diff"] = summary_row["persistent_true_sharpe"] - proxy.get("after_sharpe")
        summary_rows.append(summary_row)

        validation_rows.append(
            {
                "method_slug": run_row["method_slug"],
                "method": run_row["method_display"],
                "official_series_key": official_series_key,
                "n_common_dates": int(len(full_common)),
                "full_rebuild_max_abs_diff": float(full_diff.max()) if len(full_diff) else np.nan,
                "full_rebuild_mean_abs_diff": float(full_diff.mean()) if len(full_diff) else np.nan,
                "persistent_detail_edges": int(len(persistent_detail_subset)),
            }
        )

        for label, series in [("full", official_after), ("persistent_true", persistent_bundle["portfolio_after_cost"])]:
            for date_value, daily_return in pd.Series(series, dtype=float).sort_index().items():
                series_rows.append(
                    {
                        "method_slug": run_row["method_slug"],
                        "method": run_row["method_display"],
                        "series_type": label,
                        "date": pd.Timestamp(date_value),
                        "daily_return": float(daily_return),
                    }
                )

    return (
        ordered_method_frame(pd.DataFrame(summary_rows)),
        ordered_method_frame(pd.DataFrame(validation_rows)),
        ordered_method_frame(pd.DataFrame(series_rows)),
    )


def prepare_leave_one_asset_summary(catalog: pd.DataFrame, ticker_map: dict[int, str]) -> pd.DataFrame:
    rows = []
    for _, row in catalog.iterrows():
        df = phase2.load_run_table(row, "leave_one_asset_table.csv")
        if len(df) == 0:
            continue
        working = df.copy()
        working["ann_return"] = pd.to_numeric(working["ann_return"], errors="coerce")
        working = working.dropna(subset=["ann_return"])
        if len(working) == 0:
            continue
        worst = working.sort_values("ann_return").head(1).iloc[0]
        best = working.sort_values("ann_return").tail(1).iloc[0]
        rows.append(
            {
                "method_slug": row["method_slug"],
                "method": row["method_display"],
                "n_leave_one_tests": len(working),
                "min_ann_return": float(working["ann_return"].min()),
                "median_ann_return": float(working["ann_return"].median()),
                "max_ann_return": float(working["ann_return"].max()),
                "worst_removed_asset": permno_label(worst["removed_asset"], ticker_map),
                "best_removed_asset": permno_label(best["removed_asset"], ticker_map),
            }
        )
    return ordered_method_frame(pd.DataFrame(rows))


def choose_mode(values) -> str:
    series = pd.Series(values).dropna().astype(str)
    if len(series) == 0:
        return "unassigned"
    modes = series.mode()
    return str(modes.iloc[0]) if len(modes) else "unassigned"


def prepare_network_node_table(final_edges: pd.DataFrame, ticker_map: dict[int, str]) -> pd.DataFrame:
    if len(final_edges) == 0:
        return pd.DataFrame()

    source_view = final_edges.loc[:, ["method_slug", "X_permno", "source_cluster", "strength"]].copy()
    source_view = source_view.rename(columns={"X_permno": "permno", "source_cluster": "cluster"})
    target_view = final_edges.loc[:, ["method_slug", "Y_permno", "target_cluster", "strength"]].copy()
    target_view = target_view.rename(columns={"Y_permno": "permno", "target_cluster": "cluster"})
    combined = pd.concat([source_view, target_view], ignore_index=True)
    combined["permno"] = pd.to_numeric(combined["permno"], errors="coerce")
    combined["strength"] = pd.to_numeric(combined["strength"], errors="coerce")
    combined = combined.dropna(subset=["permno"]).copy()
    combined["permno"] = combined["permno"].astype(int)

    grouped = (
        combined.groupby("permno", dropna=False)
        .agg(
            cluster=("cluster", choose_mode),
            method_count=("method_slug", "nunique"),
            total_strength_all=("strength", "sum"),
            mean_strength_all=("strength", "mean"),
            appearances=("method_slug", "size"),
        )
        .reset_index()
    )
    grouped["ticker"] = grouped["permno"].map(lambda permno: ticker_map.get(int(permno), str(int(permno))))
    grouped["node_label"] = grouped["ticker"].astype(str)
    grouped["cluster"] = grouped["cluster"].fillna("unassigned")

    order_map = {cluster: idx for idx, cluster in enumerate(CLUSTER_ORDER)}
    grouped["_cluster_order"] = grouped["cluster"].map(order_map).fillna(len(order_map))
    grouped = grouped.sort_values(
        ["_cluster_order", "total_strength_all", "ticker"],
        ascending=[True, False, True],
    ).drop(columns="_cluster_order")
    return grouped.reset_index(drop=True)


def build_common_network_positions(node_table: pd.DataFrame) -> dict[int, tuple[float, float]]:
    positions: dict[int, tuple[float, float]] = {}
    x_map = {"low": 0.0, "medium": 1.5, "high": 3.0, "unassigned": 4.5}
    for cluster in CLUSTER_ORDER:
        subset = node_table.loc[node_table["cluster"] == cluster].copy()
        if len(subset) == 0:
            continue
        subset = subset.sort_values(["total_strength_all", "ticker"], ascending=[False, True]).reset_index(drop=True)
        y_values = np.linspace(1.0, -1.0, len(subset)) if len(subset) > 1 else np.array([0.0])
        for y_value, row in zip(y_values, subset.itertuples(index=False)):
            positions[int(row.permno)] = (x_map.get(cluster, x_map["unassigned"]), float(y_value))
    return positions


def scale_values(values, min_value: float, max_value: float, fallback: float | None = None) -> list[float]:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return []
    finite = np.isfinite(array)
    if not finite.any():
        fill = fallback if fallback is not None else 0.5 * (min_value + max_value)
        return [float(fill)] * len(array)
    array = array.copy()
    array[~finite] = np.nanmin(array[finite])
    low = float(np.nanmin(array))
    high = float(np.nanmax(array))
    if math.isclose(low, high):
        fill = fallback if fallback is not None else 0.5 * (min_value + max_value)
        return [float(fill)] * len(array)
    scaled = min_value + (array - low) * (max_value - min_value) / (high - low)
    return [float(value) for value in scaled]


def normalize_asset_ids(value) -> tuple[int, ...]:
    if value is None:
        return tuple()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return tuple()
        try:
            value = json.loads(text)
        except Exception:
            value = [item.strip() for item in text.strip("[]").split(",") if item.strip()]
    if isinstance(value, (pd.Series, np.ndarray, list, tuple, set)):
        normalized = []
        for item in value:
            if pd.isna(item):
                continue
            normalized.append(int(item))
        return tuple(sorted(normalized))
    if pd.isna(value):
        return tuple()
    return (int(value),)


def collect_search_roots(preferences: dict) -> list[Path]:
    roots = [ROOT]
    for raw in preferences.get("extra_search_roots", []):
        path = Path(raw).expanduser()
        if path.exists() and path not in roots:
            roots.append(path)
    return roots


def path_is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def dynamic_cache_candidate_dirs(method_slug: str, search_roots: list[Path]) -> list[Path]:
    dirs: list[Path] = []
    for workspace_root in search_roots:
        candidates = [
            workspace_root / "paper_outputs" / "cache" / method_slug / "dynamic_window_edges",
        ]
        if method_slug == "gct":
            candidates.append(workspace_root / "paper_outputs" / "cache_full55_granger" / method_slug / "dynamic_window_edges")
        for candidate in candidates:
            if candidate.exists() and candidate not in dirs:
                dirs.append(candidate)
    return dirs


def build_dynamic_window_cache_index(row: pd.Series, search_roots: list[Path]) -> pd.DataFrame:
    target_assets = normalize_asset_ids(row.get("asset_ids"))
    target_start = str(row.get("train_start"))
    target_end = str(row.get("test_end"))
    run_dir = Path(str(row.get("resolved_run_dir")))
    owning_root = next((root for root in search_roots if path_is_within(run_dir, root)), None)

    matches = []
    for cache_dir in dynamic_cache_candidate_dirs(str(row["method_slug"]), search_roots):
        for meta_path in cache_dir.glob("*.json"):
            try:
                payload = json.loads(meta_path.read_text())
            except Exception:
                continue
            metadata = payload.get("metadata") or {}
            if normalize_asset_ids(metadata.get("asset_ids")) != target_assets:
                continue
            if str(metadata.get("dataset_start")) != target_start or str(metadata.get("dataset_end")) != target_end:
                continue
            pkl_path = meta_path.with_suffix(".pkl")
            if not pkl_path.exists():
                data_path = Path(str(payload.get("data_path", "")))
                if data_path.exists():
                    pkl_path = data_path
                else:
                    continue
            matches.append(
                {
                    "method_slug": row["method_slug"],
                    "cache_dir": str(cache_dir),
                    "meta_path": str(meta_path),
                    "pkl_path": str(pkl_path),
                    "window_id": pd.to_numeric(metadata.get("window_id"), errors="coerce"),
                    "snapshot_date": pd.to_datetime(metadata.get("snapshot_date"), errors="coerce"),
                    "created_at_utc": pd.to_datetime(payload.get("created_at_utc"), errors="coerce", utc=True),
                    "same_workspace": int(owning_root is not None and path_is_within(cache_dir, owning_root)),
                }
            )
    if len(matches) == 0:
        return pd.DataFrame(columns=["method_slug", "cache_dir", "meta_path", "pkl_path", "window_id", "snapshot_date", "created_at_utc", "same_workspace"])

    out = pd.DataFrame(matches)
    out = out.dropna(subset=["window_id", "snapshot_date", "pkl_path"]).copy()
    if len(out) == 0:
        return out
    out["window_id"] = out["window_id"].astype(int)
    out = out.sort_values(["window_id", "same_workspace", "created_at_utc"], ascending=[True, False, False]).drop_duplicates(
        subset=["window_id"],
        keep="first",
    )
    return out.sort_values("window_id").reset_index(drop=True)


def load_pickled_frame(path: str | Path):
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    return pickle.loads(Path(path).read_bytes())


def load_dynamic_window_edges(cache_index: pd.DataFrame, window_id: int) -> pd.DataFrame:
    if len(cache_index) == 0:
        return pd.DataFrame()
    match = cache_index.loc[cache_index["window_id"] == int(window_id)]
    if len(match) == 0:
        return pd.DataFrame()
    obj = load_pickled_frame(match.iloc[0]["pkl_path"])
    if isinstance(obj, pd.DataFrame):
        return obj.copy()
    return pd.DataFrame(obj)


def prepare_dynamic_snapshot_milestones(snapshot_perf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ordered_labels = [("Early", 0), ("Midpoint", 1), ("Late", 2)]
    for method_slug in METHOD_ORDER:
        subset = snapshot_perf.loc[snapshot_perf["method_slug"] == method_slug].sort_values("window_id").reset_index(drop=True)
        if len(subset) == 0:
            continue
        picks = [
            subset.iloc[0],
            subset.iloc[len(subset) // 2],
            subset.iloc[-1],
        ]
        for (selection_label, _), pick in zip(ordered_labels, picks):
            record = pick.to_dict()
            record["selection_label"] = selection_label
            record["selection_family"] = "milestone"
            rows.append(record)
    return ordered_method_frame(pd.DataFrame(rows))


def prepare_dynamic_snapshot_extremes(snapshot_extremes: pd.DataFrame) -> pd.DataFrame:
    if len(snapshot_extremes) == 0:
        return snapshot_extremes
    keep_labels = ["Densest", "LowestOverlap", "BestForward"]
    label_order = {label: idx for idx, label in enumerate(keep_labels)}
    out = snapshot_extremes.loc[snapshot_extremes["selection_label"].isin(keep_labels)].copy()
    out["selection_family"] = "extreme"
    out["_selection_order"] = out["selection_label"].map(label_order)
    out = ordered_method_frame(out).sort_values(["_selection_order", "method_slug"]).drop(columns="_selection_order")
    return out.reset_index(drop=True)


def select_dynamic_snapshot_edges(edge_df: pd.DataFrame, top_n: int = 24) -> pd.DataFrame:
    if len(edge_df) == 0:
        return pd.DataFrame(columns=["X_permno", "Y_permno", "strength"])
    working = standardize_edge_frame(edge_df)
    working = working.dropna(subset=["X_permno", "Y_permno", "strength"]).copy()
    return working.sort_values(["strength", "lag"], ascending=[False, True]).head(top_n).reset_index(drop=True)


def prepare_cluster_flow_summary(final_edges: pd.DataFrame) -> pd.DataFrame:
    if len(final_edges) == 0:
        return pd.DataFrame()
    working = final_edges.copy()
    working["strength"] = pd.to_numeric(working["strength"], errors="coerce")
    working["appearance_ratio"] = pd.to_numeric(working["appearance_ratio"], errors="coerce")
    grouped = (
        working.groupby(["method_slug", "method_display", "source_cluster", "target_cluster"], dropna=False)
        .agg(
            edge_count=("edge_label", "count"),
            total_strength=("strength", "sum"),
            mean_strength=("strength", "mean"),
            mean_appearance_ratio=("appearance_ratio", "mean"),
        )
        .reset_index()
    )
    return ordered_method_frame(grouped)


def standardize_edge_frame(edge_df: pd.DataFrame) -> pd.DataFrame:
    if len(edge_df) == 0:
        return pd.DataFrame(columns=["X_permno", "Y_permno", "strength", "lag"])
    working = edge_df.copy()
    rename_map = {
        "source_permno": "X_permno",
        "target_permno": "Y_permno",
    }
    working = working.rename(columns=rename_map)
    for col in ["X_permno", "Y_permno", "strength", "lag", "appearance_ratio", "best_lag"]:
        if col in working.columns:
            working[col] = pd.to_numeric(working[col], errors="coerce")
    return working


def prepare_sector_edge_frame(final_edges: pd.DataFrame, sector_table: pd.DataFrame, ticker_map: dict[int, str]) -> pd.DataFrame:
    if len(final_edges) == 0:
        return pd.DataFrame()
    working = standardize_edge_frame(final_edges)
    working = working.dropna(subset=["X_permno", "Y_permno"]).copy()
    working["X_permno"] = working["X_permno"].astype(int)
    working["Y_permno"] = working["Y_permno"].astype(int)

    sector_map = sector_table.set_index("permno")["sector"].to_dict() if len(sector_table) else {}
    working["source_sector"] = working["X_permno"].map(lambda value: sector_map.get(int(value), "Unknown"))
    working["target_sector"] = working["Y_permno"].map(lambda value: sector_map.get(int(value), "Unknown"))
    working["cross_sector"] = working["source_sector"] != working["target_sector"]
    working["sector_pair"] = working["source_sector"].astype(str) + "->" + working["target_sector"].astype(str)
    working["source_ticker"] = working["X_permno"].map(lambda value: ticker_map.get(int(value), str(int(value))))
    working["target_ticker"] = working["Y_permno"].map(lambda value: ticker_map.get(int(value), str(int(value))))
    working["source_label"] = working["X_permno"].map(lambda value: permno_label(value, ticker_map))
    working["target_label"] = working["Y_permno"].map(lambda value: permno_label(value, ticker_map))
    return working


def prepare_sector_universe_table(
    final_edges: pd.DataFrame,
    sector_table: pd.DataFrame,
    ticker_map: dict[int, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(final_edges) == 0 or len(sector_table) == 0:
        empty_assets = pd.DataFrame(columns=["permno", "ticker", "sic_code", "sector", "sector_source", "asset_label"])
        empty_counts = pd.DataFrame(columns=["sector", "n_assets", "tickers", "permnos", "sector_source"])
        return empty_assets, empty_counts
    universe_ids = sorted(
        set(pd.to_numeric(final_edges.get("X_permno"), errors="coerce").dropna().astype(int).tolist())
        | set(pd.to_numeric(final_edges.get("Y_permno"), errors="coerce").dropna().astype(int).tolist())
    )
    assets = sector_table.loc[sector_table["permno"].isin(universe_ids)].copy()
    assets["ticker_original"] = assets["ticker"]
    assets["ticker"] = assets["permno"].map(lambda value: ticker_map.get(int(value), ""))
    assets["ticker"] = assets["ticker"].replace({"": np.nan}).fillna(assets["ticker_original"]).fillna(assets["permno"].astype(str))
    assets["asset_label"] = assets["ticker"].astype(str) + " (" + assets["permno"].astype(str) + ")"

    grouped = (
        assets.groupby("sector", dropna=False)
        .agg(
            n_assets=("permno", "nunique"),
            tickers=("ticker", lambda s: ", ".join(sorted(pd.Series(s).dropna().astype(str).unique()))),
            permnos=("permno", lambda s: ", ".join(str(int(v)) for v in sorted(pd.Series(s).dropna().astype(int).unique()))),
            sector_source=("sector_source", choose_mode),
        )
        .reset_index()
    )
    grouped = ordered_sector_frame(grouped)
    assets = assets.drop(columns="ticker_original").sort_values(["sector", "ticker", "permno"]).reset_index(drop=True)
    return assets, grouped


def prepare_cross_sector_edge_summary(sector_edges: pd.DataFrame, persistent_threshold: float = 0.50) -> pd.DataFrame:
    rows = []
    for method_slug in METHOD_ORDER:
        subset = sector_edges.loc[sector_edges["method_slug"] == method_slug].copy()
        if len(subset) == 0:
            continue
        subset["strength"] = pd.to_numeric(subset["strength"], errors="coerce")
        subset["appearance_ratio"] = pd.to_numeric(subset.get("appearance_ratio"), errors="coerce")
        cross = subset.loc[subset["cross_sector"]].copy()
        within = subset.loc[~subset["cross_sector"]].copy()
        persistent = subset.loc[subset["appearance_ratio"] >= persistent_threshold].copy()
        persistent_cross = persistent.loc[persistent["cross_sector"]].copy()

        sector_pair_strength = (
            subset.groupby("sector_pair", dropna=False)["strength"].sum().sort_values(ascending=False)
        )
        dominant_sector_pair = sector_pair_strength.index[0] if len(sector_pair_strength) else ""
        dominant_sector_pair_strength = float(sector_pair_strength.iloc[0]) if len(sector_pair_strength) else np.nan

        total_strength = float(subset["strength"].sum()) if len(subset) else np.nan
        cross_strength = float(cross["strength"].sum()) if len(cross) else 0.0
        within_strength = float(within["strength"].sum()) if len(within) else 0.0

        rows.append(
            {
                "method_slug": method_slug,
                "method": METHOD_LABELS[method_slug],
                "edge_count": int(len(subset)),
                "cross_sector_edge_count": int(len(cross)),
                "within_sector_edge_count": int(len(within)),
                "cross_sector_edge_share": float(len(cross) / len(subset)) if len(subset) else np.nan,
                "within_sector_edge_share": float(len(within) / len(subset)) if len(subset) else np.nan,
                "total_strength": total_strength,
                "cross_sector_strength": cross_strength,
                "within_sector_strength": within_strength,
                "cross_sector_strength_share": float(cross_strength / total_strength) if total_strength else np.nan,
                "within_sector_strength_share": float(within_strength / total_strength) if total_strength else np.nan,
                "mean_cross_sector_strength": float(cross["strength"].mean()) if len(cross) else np.nan,
                "mean_within_sector_strength": float(within["strength"].mean()) if len(within) else np.nan,
                "persistent_edge_count": int(len(persistent)),
                "persistent_cross_sector_edge_count": int(len(persistent_cross)),
                "persistent_cross_sector_share": float(len(persistent_cross) / len(persistent)) if len(persistent) else np.nan,
                "dominant_sector_pair": dominant_sector_pair,
                "dominant_sector_pair_strength": dominant_sector_pair_strength,
            }
        )
    return ordered_method_frame(pd.DataFrame(rows))


def prepare_sector_flow_summary(sector_edges: pd.DataFrame, persistent_only: bool = False, persistent_threshold: float = 0.50) -> pd.DataFrame:
    if len(sector_edges) == 0:
        return pd.DataFrame()
    working = sector_edges.copy()
    if persistent_only:
        working = working.loc[pd.to_numeric(working.get("appearance_ratio"), errors="coerce") >= persistent_threshold].copy()
    if len(working) == 0:
        return pd.DataFrame()
    grouped = (
        working.groupby(["method_slug", "method_display", "source_sector", "target_sector"], dropna=False)
        .agg(
            edge_count=("edge_label", "count"),
            total_strength=("strength", "sum"),
            mean_strength=("strength", "mean"),
            mean_appearance_ratio=("appearance_ratio", "mean"),
        )
        .reset_index()
    )
    grouped["cross_sector"] = grouped["source_sector"] != grouped["target_sector"]
    grouped["sector_pair"] = grouped["source_sector"].astype(str) + "->" + grouped["target_sector"].astype(str)
    grouped = grouped.rename(columns={"method_display": "method"})
    grouped = ordered_method_frame(grouped)
    grouped["_source_order"] = grouped["source_sector"].map(sector_sort_key)
    grouped["_target_order"] = grouped["target_sector"].map(sector_sort_key)
    grouped = grouped.sort_values(
        ["method_slug", "_source_order", "_target_order", "total_strength"],
        ascending=[True, True, True, False],
    ).drop(columns=["_source_order", "_target_order"])
    return grouped.reset_index(drop=True)


def prepare_strongest_cross_sector_edges(sector_edges: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    rows = []
    for method_slug in METHOD_ORDER:
        subset = sector_edges.loc[(sector_edges["method_slug"] == method_slug) & (sector_edges["cross_sector"])].copy()
        if len(subset) == 0:
            continue
        subset["strength"] = pd.to_numeric(subset["strength"], errors="coerce")
        subset["appearance_ratio"] = pd.to_numeric(subset.get("appearance_ratio"), errors="coerce")
        subset = subset.sort_values(["strength", "appearance_ratio"], ascending=[False, False]).head(top_n).copy()
        subset["rank_within_method"] = range(1, len(subset) + 1)
        rows.append(
            subset.loc[
                :,
                [
                    "method_slug",
                    "method_display",
                    "rank_within_method",
                    "source_label",
                    "target_label",
                    "source_ticker",
                    "target_ticker",
                    "source_sector",
                    "target_sector",
                    "sector_pair",
                    "strength",
                    "appearance_ratio",
                    "best_lag",
                ],
            ].rename(columns={"method_display": "method"})
        )
    return ordered_method_frame(pd.concat(rows, ignore_index=True) if rows else pd.DataFrame())


def prepare_dynamic_cross_sector_summary(
    catalog: pd.DataFrame,
    dynamic_cache_indices: dict[str, pd.DataFrame],
    sector_table: pd.DataFrame,
) -> pd.DataFrame:
    sector_map = sector_table.set_index("permno")["sector"].to_dict() if len(sector_table) else {}
    rows = []
    for _, row in catalog.iterrows():
        method_slug = str(row["method_slug"])
        cache_index = dynamic_cache_indices.get(method_slug, pd.DataFrame())
        if len(cache_index) == 0:
            continue
        for cache_row in cache_index.itertuples(index=False):
            edge_df = standardize_edge_frame(load_dynamic_window_edges(cache_index, int(cache_row.window_id)))
            edge_df = edge_df.dropna(subset=["X_permno", "Y_permno", "strength"]).copy()
            if len(edge_df) == 0:
                continue
            edge_df["X_permno"] = edge_df["X_permno"].astype(int)
            edge_df["Y_permno"] = edge_df["Y_permno"].astype(int)
            edge_df["source_sector"] = edge_df["X_permno"].map(lambda value: sector_map.get(int(value), "Unknown"))
            edge_df["target_sector"] = edge_df["Y_permno"].map(lambda value: sector_map.get(int(value), "Unknown"))
            edge_df["cross_sector"] = edge_df["source_sector"] != edge_df["target_sector"]
            pair_strength = (
                edge_df.assign(sector_pair=edge_df["source_sector"].astype(str) + "->" + edge_df["target_sector"].astype(str))
                .groupby("sector_pair", dropna=False)["strength"]
                .sum()
                .sort_values(ascending=False)
            )
            total_strength = float(edge_df["strength"].sum()) if len(edge_df) else np.nan
            cross_strength = float(edge_df.loc[edge_df["cross_sector"], "strength"].sum()) if len(edge_df) else np.nan
            rows.append(
                {
                    "method_slug": method_slug,
                    "method": METHOD_LABELS[method_slug],
                    "window_id": int(cache_row.window_id),
                    "snapshot_date": pd.to_datetime(cache_row.snapshot_date),
                    "edge_count": int(len(edge_df)),
                    "cross_sector_edge_count": int(edge_df["cross_sector"].sum()),
                    "cross_sector_edge_share": float(edge_df["cross_sector"].mean()),
                    "cross_sector_strength_share": float(cross_strength / total_strength) if total_strength else np.nan,
                    "dominant_sector_pair": pair_strength.index[0] if len(pair_strength) else "",
                    "dominant_sector_pair_strength": float(pair_strength.iloc[0]) if len(pair_strength) else np.nan,
                }
            )
    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out
    return ordered_method_frame(out.sort_values(["method_slug", "window_id"]).reset_index(drop=True))


def method_effect_proxy_slug(method_slug: str) -> tuple[str, str]:
    if method_slug == "gct":
        return "gct_F", "F-statistic"
    if method_slug == "ngc":
        return "ngc_rel_gain", "Relative Gain"
    if method_slug == "rnn":
        return "rnn_rel_gain", "Relative Gain"
    return "", "Unknown"


def rank_percentile(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    out = pd.Series(np.nan, index=series.index, dtype=float)
    if len(valid) == 0:
        return out
    out.loc[valid.index] = valid.rank(method="average", pct=True)
    return out


def zscore_series(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    out = pd.Series(np.nan, index=series.index, dtype=float)
    if len(valid) == 0:
        return out
    std = float(valid.std(ddof=0))
    if not np.isfinite(std) or math.isclose(std, 0.0):
        out.loc[valid.index] = 0.0
        return out
    out.loc[valid.index] = (valid - float(valid.mean())) / std
    return out


def prepare_comparable_edge_strengths(final_edges: pd.DataFrame, ticker_map: dict[int, str]) -> pd.DataFrame:
    if len(final_edges) == 0:
        return pd.DataFrame()
    out = final_edges.copy()
    out["strength_raw"] = pd.to_numeric(out["strength"], errors="coerce")
    out["appearance_ratio"] = pd.to_numeric(out.get("appearance_ratio"), errors="coerce")
    out["source_label"] = out["X_permno"].map(lambda value: permno_label(value, ticker_map))
    out["target_label"] = out["Y_permno"].map(lambda value: permno_label(value, ticker_map))
    out["effect_proxy"] = np.nan
    out["effect_proxy_name"] = ""

    for method_slug in METHOD_ORDER:
        mask = out["method_slug"] == method_slug
        proxy_col, proxy_name = method_effect_proxy_slug(method_slug)
        if proxy_col and proxy_col in out.columns:
            out.loc[mask, "effect_proxy"] = pd.to_numeric(out.loc[mask, proxy_col], errors="coerce")
        out.loc[mask, "effect_proxy_name"] = proxy_name

    for method_slug in METHOD_ORDER:
        mask = out["method_slug"] == method_slug
        if not mask.any():
            continue
        subset = out.loc[mask]
        out.loc[mask, "strength_percentile"] = rank_percentile(subset["strength_raw"])
        out.loc[mask, "strength_zscore"] = zscore_series(subset["strength_raw"])
        out.loc[mask, "effect_percentile"] = rank_percentile(subset["effect_proxy"])
        out.loc[mask, "effect_zscore"] = zscore_series(subset["effect_proxy"])

    out["hybrid_comparable_score"] = np.where(
        out["effect_percentile"].notna(),
        0.5 * pd.to_numeric(out["strength_percentile"], errors="coerce") + 0.5 * pd.to_numeric(out["effect_percentile"], errors="coerce"),
        pd.to_numeric(out["strength_percentile"], errors="coerce"),
    )
    out["hybrid_comparable_z"] = np.where(
        out["effect_zscore"].notna(),
        0.5 * pd.to_numeric(out["strength_zscore"], errors="coerce") + 0.5 * pd.to_numeric(out["effect_zscore"], errors="coerce"),
        pd.to_numeric(out["strength_zscore"], errors="coerce"),
    )

    for method_slug in METHOD_ORDER:
        mask = out["method_slug"] == method_slug
        if not mask.any():
            continue
        subset = out.loc[mask]
        out.loc[mask, "hybrid_percentile_within_method"] = rank_percentile(subset["hybrid_comparable_score"])

    return ordered_method_frame(out)


def prepare_comparable_strength_summary(comparable_edges: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method_slug in METHOD_ORDER:
        subset = comparable_edges.loc[comparable_edges["method_slug"] == method_slug].copy()
        if len(subset) == 0:
            continue
        top_edge = subset.sort_values(["hybrid_comparable_score", "strength_percentile"], ascending=[False, False]).iloc[0]
        rows.append(
            {
                "method_slug": method_slug,
                "method": METHOD_LABELS[method_slug],
                "n_edges": int(len(subset)),
                "raw_strength_min": float(pd.to_numeric(subset["strength_raw"], errors="coerce").min()),
                "raw_strength_median": float(pd.to_numeric(subset["strength_raw"], errors="coerce").median()),
                "raw_strength_max": float(pd.to_numeric(subset["strength_raw"], errors="coerce").max()),
                "effect_proxy_name": str(top_edge["effect_proxy_name"]),
                "effect_proxy_median": float(pd.to_numeric(subset["effect_proxy"], errors="coerce").median()),
                "strength_percentile_median": float(pd.to_numeric(subset["strength_percentile"], errors="coerce").median()),
                "strength_zscore_max": float(pd.to_numeric(subset["strength_zscore"], errors="coerce").max()),
                "hybrid_score_median": float(pd.to_numeric(subset["hybrid_comparable_score"], errors="coerce").median()),
                "hybrid_score_max": float(pd.to_numeric(subset["hybrid_comparable_score"], errors="coerce").max()),
                "top_edge_by_hybrid": str(top_edge["edge_label"]),
                "top_edge_source": str(top_edge["source_label"]),
                "top_edge_target": str(top_edge["target_label"]),
                "top_edge_raw_strength": float(top_edge["strength_raw"]),
                "top_edge_strength_percentile": float(top_edge["strength_percentile"]),
                "top_edge_hybrid_score": float(top_edge["hybrid_comparable_score"]),
            }
        )
    return ordered_method_frame(pd.DataFrame(rows))


def prepare_top_comparable_edges(comparable_edges: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    rows = []
    for method_slug in METHOD_ORDER:
        subset = comparable_edges.loc[comparable_edges["method_slug"] == method_slug].copy()
        if len(subset) == 0:
            continue
        subset = subset.sort_values(
            ["hybrid_comparable_score", "strength_percentile", "strength_raw", "appearance_ratio"],
            ascending=[False, False, False, False],
        ).head(top_n).copy()
        subset["rank_within_method"] = range(1, len(subset) + 1)
        rows.append(
            subset.loc[
                :,
                [
                    "method_slug",
                    "method_display",
                    "rank_within_method",
                    "edge_label",
                    "source_label",
                    "target_label",
                    "strength_raw",
                    "strength_percentile",
                    "strength_zscore",
                    "effect_proxy_name",
                    "effect_proxy",
                    "effect_percentile",
                    "hybrid_comparable_score",
                    "hybrid_percentile_within_method",
                    "appearance_ratio",
                    "best_lag",
                ],
            ].rename(columns={"method_display": "method"})
        )
    return ordered_method_frame(pd.concat(rows, ignore_index=True) if rows else pd.DataFrame())


def prepare_underwater_drawdown_series(
    primary_series: pd.DataFrame,
    buyhold_rebalanced: pd.Series | None = None,
) -> pd.DataFrame:
    rows = []
    for method_slug in METHOD_ORDER:
        subset = primary_series.loc[primary_series["method_slug"] == method_slug].copy()
        if len(subset) == 0:
            continue
        subset["date"] = pd.to_datetime(subset["date"])
        returns = subset.sort_values("date").set_index("date")["daily_return"].astype(float)
        drawdown = compute_drawdown_series(returns)
        for date, value in drawdown.items():
            rows.append(
                {
                    "series_slug": method_slug,
                    "series_label": METHOD_SHORT[method_slug],
                    "series_group": "method",
                    "date": pd.to_datetime(date),
                    "drawdown": float(value),
                }
            )
    if buyhold_rebalanced is not None and len(buyhold_rebalanced):
        buyhold = pd.Series(buyhold_rebalanced, dtype=float).sort_index()
        drawdown = compute_drawdown_series(buyhold)
        for date, value in drawdown.items():
            rows.append(
                {
                    "series_slug": "buyhold_rebalanced",
                    "series_label": "BuyHold EW",
                    "series_group": "benchmark",
                    "date": pd.to_datetime(date),
                    "drawdown": float(value),
                }
            )
    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out
    return out.sort_values(["series_group", "series_slug", "date"]).reset_index(drop=True)


def prepare_monthly_return_table(primary_series: pd.DataFrame) -> pd.DataFrame:
    if len(primary_series) == 0:
        return pd.DataFrame()
    working = primary_series.copy()
    working["date"] = pd.to_datetime(working["date"])
    working["month_period"] = working["date"].dt.to_period("M")
    grouped = (
        working.groupby(["method_slug", "method_display", "month_period"], dropna=False)["daily_return"]
        .apply(lambda s: float((1.0 + pd.Series(s, dtype=float)).prod() - 1.0))
        .reset_index(name="monthly_return")
    )
    grouped["month_end"] = grouped["month_period"].dt.to_timestamp(how="end")
    grouped["year"] = grouped["month_period"].dt.year.astype(int)
    grouped["month_number"] = grouped["month_period"].dt.month.astype(int)
    grouped["month_label"] = grouped["month_end"].dt.strftime("%b")
    return ordered_method_frame(grouped.sort_values(["method_slug", "year", "month_number"]).reset_index(drop=True))


def prepare_lag_distribution_summary(final_edges: pd.DataFrame) -> pd.DataFrame:
    if len(final_edges) == 0:
        return pd.DataFrame()
    working = final_edges.copy()
    working["best_lag"] = pd.to_numeric(working.get("best_lag"), errors="coerce")
    working["strength"] = pd.to_numeric(working.get("strength"), errors="coerce")
    working["appearance_ratio"] = pd.to_numeric(working.get("appearance_ratio"), errors="coerce")
    working = working.dropna(subset=["best_lag"]).copy()
    if len(working) == 0:
        return working
    working["best_lag"] = working["best_lag"].astype(int)
    grouped = (
        working.groupby(["method_slug", "method_display", "best_lag"], dropna=False)
        .agg(
            edge_count=("edge_label", "count"),
            total_strength=("strength", "sum"),
            mean_strength=("strength", "mean"),
            mean_appearance_ratio=("appearance_ratio", "mean"),
        )
        .reset_index()
        .rename(columns={"method_display": "method"})
    )
    grouped["edge_share"] = grouped.groupby("method_slug")["edge_count"].transform(lambda s: s / s.sum() if s.sum() else np.nan)
    grouped["strength_share"] = grouped.groupby("method_slug")["total_strength"].transform(lambda s: s / s.sum() if s.sum() else np.nan)
    return ordered_method_frame(grouped.sort_values(["method_slug", "best_lag"]).reset_index(drop=True))


def prepare_rolling_leader_concentration(
    dynamic_cache_indices: dict[str, pd.DataFrame],
    ticker_map: dict[int, str],
) -> pd.DataFrame:
    rows = []
    for method_slug in METHOD_ORDER:
        cache_index = dynamic_cache_indices.get(method_slug, pd.DataFrame())
        if len(cache_index) == 0:
            continue
        for cache_row in cache_index.itertuples(index=False):
            edge_df = standardize_edge_frame(load_dynamic_window_edges(cache_index, int(cache_row.window_id)))
            edge_df = edge_df.dropna(subset=["X_permno", "strength"]).copy()
            if len(edge_df) == 0:
                continue
            edge_df["X_permno"] = edge_df["X_permno"].astype(int)
            source_strength = edge_df.groupby("X_permno", dropna=False)["strength"].sum().sort_values(ascending=False)
            total_strength = float(source_strength.sum())
            strength_share = source_strength / total_strength if total_strength else source_strength * np.nan
            rows.append(
                {
                    "method_slug": method_slug,
                    "method": METHOD_LABELS[method_slug],
                    "window_id": int(cache_row.window_id),
                    "snapshot_date": pd.to_datetime(cache_row.snapshot_date),
                    "n_active_sources": int(len(source_strength)),
                    "top_source_permno": int(source_strength.index[0]),
                    "top_source_ticker": ticker_map.get(int(source_strength.index[0]), str(int(source_strength.index[0]))),
                    "top1_outgoing_strength_share": float(strength_share.iloc[0]) if len(strength_share) else np.nan,
                    "top3_outgoing_strength_share": float(strength_share.head(3).sum()) if len(strength_share) else np.nan,
                    "top5_outgoing_strength_share": float(strength_share.head(5).sum()) if len(strength_share) else np.nan,
                    "leader_strength_hhi": float((strength_share.pow(2)).sum()) if len(strength_share) else np.nan,
                }
            )
    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out
    return ordered_method_frame(out.sort_values(["method_slug", "window_id"]).reset_index(drop=True))


def prepare_sector_pair_pnl_attribution(
    catalog: pd.DataFrame,
    sector_table: pd.DataFrame,
    ticker_map: dict[int, str],
) -> pd.DataFrame:
    sector_map = sector_table.set_index("permno")["sector"].to_dict() if len(sector_table) else {}
    rows = []
    for _, run_row in catalog.iterrows():
        results = load_award_results_pickle(run_row["resolved_run_dir"])
        if not isinstance(results, dict):
            continue
        attribution = pd.DataFrame(results.get("attribution_table", pd.DataFrame())).copy()
        if len(attribution) == 0:
            continue
        attribution["X_permno"] = pd.to_numeric(attribution["X_permno"], errors="coerce")
        attribution["Y_permno"] = pd.to_numeric(attribution["Y_permno"], errors="coerce")
        for value_col in [
            "cumulative_pnl",
            "gross_pnl",
            "cost_drag",
            "ann_return",
            "sharpe",
            "long_contribution",
            "short_contribution",
        ]:
            attribution[value_col] = pd.to_numeric(attribution.get(value_col), errors="coerce")
        attribution = attribution.dropna(subset=["X_permno", "Y_permno"]).copy()
        if len(attribution) == 0:
            continue
        attribution["X_permno"] = attribution["X_permno"].astype(int)
        attribution["Y_permno"] = attribution["Y_permno"].astype(int)
        attribution["source_sector"] = attribution["X_permno"].map(lambda value: sector_map.get(int(value), "Unknown"))
        attribution["target_sector"] = attribution["Y_permno"].map(lambda value: sector_map.get(int(value), "Unknown"))
        attribution["sector_pair"] = attribution["source_sector"].astype(str) + "->" + attribution["target_sector"].astype(str)
        attribution["edge_label_pretty"] = (
            attribution["X_permno"].map(lambda value: permno_label(value, ticker_map))
            + " -> "
            + attribution["Y_permno"].map(lambda value: permno_label(value, ticker_map))
        )
        grouped = (
            attribution.groupby(["source_sector", "target_sector", "sector_pair"], dropna=False)
            .agg(
                edge_count=("edge_label", "count"),
                cumulative_pnl=("cumulative_pnl", "sum"),
                gross_pnl=("gross_pnl", "sum"),
                cost_drag=("cost_drag", "sum"),
                long_contribution=("long_contribution", "sum"),
                short_contribution=("short_contribution", "sum"),
                mean_ann_return=("ann_return", "mean"),
                mean_sharpe=("sharpe", "mean"),
            )
            .reset_index()
        )
        abs_total = float(grouped["cumulative_pnl"].abs().sum()) if len(grouped) else np.nan
        grouped["abs_pnl_share"] = grouped["cumulative_pnl"].abs() / abs_total if abs_total else np.nan
        grouped["method_slug"] = run_row["method_slug"]
        grouped["method"] = run_row["method_display"]
        rows.append(grouped)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(out) == 0:
        return out
    return ordered_method_frame(out.sort_values(["method_slug", "source_sector", "target_sector"]).reset_index(drop=True))


def prepare_consensus_unique_portfolios(
    catalog: pd.DataFrame,
    final_edges: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(final_edges) == 0:
        return pd.DataFrame(), pd.DataFrame()

    edge_support = (
        final_edges.assign(
            X_permno=pd.to_numeric(final_edges["X_permno"], errors="coerce"),
            Y_permno=pd.to_numeric(final_edges["Y_permno"], errors="coerce"),
        )
        .dropna(subset=["X_permno", "Y_permno"])
        .groupby(["X_permno", "Y_permno"], dropna=False)["method_slug"]
        .nunique()
        .rename("method_support")
        .reset_index()
    )

    summary_rows = []
    series_rows = []
    bucket_specs = [
        ("full", "Full Portfolio"),
        ("shared_2plus", "Shared Edges (>=2 Methods)"),
        ("unique_1only", "Unique Edges (Method-Only)"),
        ("shared_all3", "Shared Across All 3"),
    ]

    for _, run_row in catalog.iterrows():
        results = load_award_results_pickle(run_row["resolved_run_dir"])
        if not isinstance(results, dict) or "delay1_bundle_test" not in results:
            continue
        _, execution_delay, cost_rate = run_trade_settings(run_row)
        delay_bundle = results.get("delay1_bundle_test", {})
        delay_details = delay_bundle.get("pair_details", {})
        if not isinstance(delay_details, dict) or not delay_details:
            continue

        method_edges = (
            final_edges.loc[final_edges["method_slug"] == run_row["method_slug"], ["X_permno", "Y_permno", "edge_label"]]
            .copy()
        )
        method_edges["X_permno"] = pd.to_numeric(method_edges["X_permno"], errors="coerce")
        method_edges["Y_permno"] = pd.to_numeric(method_edges["Y_permno"], errors="coerce")
        method_edges = method_edges.dropna(subset=["X_permno", "Y_permno"]).copy()
        method_edges["X_permno"] = method_edges["X_permno"].astype(int)
        method_edges["Y_permno"] = method_edges["Y_permno"].astype(int)
        method_edges = method_edges.merge(edge_support, on=["X_permno", "Y_permno"], how="left")

        detail_keys = {tuple(map(int, edge_key)) for edge_key in delay_details}
        bucket_keys = {
            "full": detail_keys,
            "shared_2plus": {
                (int(x), int(y))
                for x, y, support in method_edges.loc[method_edges["method_support"] >= 2, ["X_permno", "Y_permno", "method_support"]].itertuples(index=False, name=None)
            },
            "unique_1only": {
                (int(x), int(y))
                for x, y, support in method_edges.loc[method_edges["method_support"] == 1, ["X_permno", "Y_permno", "method_support"]].itertuples(index=False, name=None)
            },
            "shared_all3": {
                (int(x), int(y))
                for x, y, support in method_edges.loc[method_edges["method_support"] == len(METHOD_ORDER), ["X_permno", "Y_permno", "method_support"]].itertuples(index=False, name=None)
            },
        }

        official_key = PRIMARY_SERIES_KEYS[run_row["method_slug"]]
        official_after = pd.Series(results["series_map_test"][official_key], dtype=float).sort_index()

        for bucket_slug, bucket_label in bucket_specs:
            subset_details = {
                tuple(map(int, edge_key)): detail
                for edge_key, detail in delay_details.items()
                if tuple(map(int, edge_key)) in bucket_keys[bucket_slug]
            }
            bundle = rebuild_bundle_from_saved_pair_details(
                subset_details,
                execution_delay=execution_delay,
                cost_rate=cost_rate,
                portfolio_label=f"{METHOD_SHORT[run_row['method_slug']]}_{slugify(bucket_label)}",
            )
            metrics = compute_extended_metrics_local(
                bundle["portfolio_after_cost"],
                turnover=bundle["portfolio_turnover"],
                active_edges=bundle["portfolio_active_edges"],
            )
            summary_row = {
                "method_slug": run_row["method_slug"],
                "method": run_row["method_display"],
                "bucket_slug": bucket_slug,
                "bucket_label": bucket_label,
                "edge_count_requested": int(len(bucket_keys[bucket_slug])),
                "edge_count_available": int(len(subset_details)),
            }
            summary_row.update(metrics)
            if bucket_slug == "full":
                common_index = official_after.index.intersection(bundle["portfolio_after_cost"].index)
                diff = (
                    official_after.loc[common_index] - bundle["portfolio_after_cost"].loc[common_index]
                ).abs() if len(common_index) else pd.Series(dtype=float)
                summary_row["rebuild_validation_max_abs_diff"] = float(diff.max()) if len(diff) else np.nan
                summary_row["rebuild_validation_mean_abs_diff"] = float(diff.mean()) if len(diff) else np.nan
            else:
                summary_row["rebuild_validation_max_abs_diff"] = np.nan
                summary_row["rebuild_validation_mean_abs_diff"] = np.nan
            summary_rows.append(summary_row)
            for date, daily_return in bundle["portfolio_after_cost"].items():
                series_rows.append(
                    {
                        "method_slug": run_row["method_slug"],
                        "method": run_row["method_display"],
                        "bucket_slug": bucket_slug,
                        "bucket_label": bucket_label,
                        "date": pd.to_datetime(date),
                        "daily_return": float(daily_return),
                    }
                )

    summary = ordered_method_frame(pd.DataFrame(summary_rows))
    series = ordered_method_frame(pd.DataFrame(series_rows))
    return summary, series


def prepare_bootstrap_primary_intervals(bootstrap_summary: pd.DataFrame) -> pd.DataFrame:
    if len(bootstrap_summary) == 0:
        return pd.DataFrame()
    rows = []
    for method_slug in METHOD_ORDER:
        primary_label = phase2.METHOD_SPECS[method_slug]["primary_after_row"]
        subset = bootstrap_summary.loc[
            (bootstrap_summary["method_slug"] == method_slug) & (bootstrap_summary["label"].astype(str) == primary_label)
        ].copy()
        if len(subset) == 0:
            continue
        subset = subset.rename(columns={"method_display": "method"})
        rows.append(subset)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(out) == 0:
        return out
    out["metric_order"] = out["metric"].map({"ann_return": 0, "sharpe": 1, "max_drawdown": 2}).fillna(99)
    out = ordered_method_frame(out).sort_values(["metric_order", "method_slug"]).drop(columns="metric_order")
    return out.reset_index(drop=True)


def prepare_turnover_forward_scatter(snapshot_perf: pd.DataFrame) -> pd.DataFrame:
    if len(snapshot_perf) == 0:
        return pd.DataFrame()
    out = snapshot_perf.loc[
        :,
        [
            "method_slug",
            "method_display",
            "window_id",
            "snapshot_date",
            "forward_total_return",
            "forward_ann_return",
            "forward_sharpe",
            "forward_avg_turnover",
            "forward_avg_active_edges",
            "n_edges",
        ],
    ].copy()
    out["snapshot_date"] = pd.to_datetime(out["snapshot_date"])
    for col in ["forward_total_return", "forward_ann_return", "forward_sharpe", "forward_avg_turnover", "forward_avg_active_edges", "n_edges"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return ordered_method_frame(out.rename(columns={"method_display": "method"}))


def prepare_top_node_rank_changes(
    dynamic_cache_indices: dict[str, pd.DataFrame],
    ticker_map: dict[int, str],
    top_k: int = 5,
) -> pd.DataFrame:
    rows = []
    for method_slug in METHOD_ORDER:
        cache_index = dynamic_cache_indices.get(method_slug, pd.DataFrame())
        if len(cache_index) == 0:
            continue
        for cache_row in cache_index.itertuples(index=False):
            edge_df = standardize_edge_frame(load_dynamic_window_edges(cache_index, int(cache_row.window_id)))
            edge_df = edge_df.dropna(subset=["X_permno", "strength"]).copy()
            if len(edge_df) == 0:
                continue
            edge_df["X_permno"] = edge_df["X_permno"].astype(int)
            grouped = (
                edge_df.groupby("X_permno", dropna=False)
                .agg(outgoing_strength=("strength", "sum"), out_degree=("Y_permno", "count"))
                .reset_index()
                .rename(columns={"X_permno": "permno"})
            )
            grouped = grouped.sort_values(["outgoing_strength", "out_degree", "permno"], ascending=[False, False, True]).reset_index(drop=True)
            grouped["rank"] = np.arange(1, len(grouped) + 1)
            grouped = grouped.loc[grouped["rank"] <= int(top_k)].copy()
            grouped["ticker"] = grouped["permno"].map(lambda value: ticker_map.get(int(value), str(int(value))))
            grouped["window_id"] = int(cache_row.window_id)
            grouped["snapshot_date"] = pd.to_datetime(cache_row.snapshot_date)
            grouped["method_slug"] = method_slug
            grouped["method"] = METHOD_LABELS[method_slug]
            rows.append(grouped)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(out) == 0:
        return out
    return ordered_method_frame(out.sort_values(["method_slug", "window_id", "rank"]).reset_index(drop=True))


def prepare_regime_split_performance(
    primary_series: pd.DataFrame,
    buyhold_rebalanced: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    series_rows = []

    method_series = {}
    for method_slug in METHOD_ORDER:
        subset = primary_series.loc[primary_series["method_slug"] == method_slug].copy()
        if len(subset) == 0:
            continue
        subset["date"] = pd.to_datetime(subset["date"])
        method_series[method_slug] = subset.sort_values("date").set_index("date")["daily_return"].astype(float)

    benchmark_series = pd.Series(buyhold_rebalanced, dtype=float).sort_index() if buyhold_rebalanced is not None and len(buyhold_rebalanced) else None

    for regime_order, (regime_label, start_date, end_date) in enumerate(REGIME_SPECS, start=1):
        for method_slug, returns in method_series.items():
            subset = returns.loc[(returns.index >= start_date) & (returns.index <= end_date)].copy()
            if len(subset) == 0:
                continue
            metrics = compute_extended_metrics_local(subset)
            metric_rows.append(
                {
                    "regime_order": regime_order,
                    "regime_label": regime_label,
                    "regime_start": start_date.date().isoformat(),
                    "regime_end": end_date.date().isoformat(),
                    "series_slug": method_slug,
                    "series_label": METHOD_SHORT[method_slug],
                    "series_group": "method",
                    **metrics,
                }
            )
            cumulative = (1.0 + subset).cumprod()
            for date, value in cumulative.items():
                series_rows.append(
                    {
                        "regime_order": regime_order,
                        "regime_label": regime_label,
                        "regime_start": start_date.date().isoformat(),
                        "regime_end": end_date.date().isoformat(),
                        "series_slug": method_slug,
                        "series_label": METHOD_SHORT[method_slug],
                        "series_group": "method",
                        "date": pd.to_datetime(date),
                        "cumulative_growth": float(value),
                    }
                )
        if benchmark_series is not None:
            subset = benchmark_series.loc[(benchmark_series.index >= start_date) & (benchmark_series.index <= end_date)].copy()
            if len(subset):
                metrics = compute_extended_metrics_local(subset)
                metric_rows.append(
                    {
                        "regime_order": regime_order,
                        "regime_label": regime_label,
                        "regime_start": start_date.date().isoformat(),
                        "regime_end": end_date.date().isoformat(),
                        "series_slug": "buyhold_rebalanced",
                        "series_label": "BuyHold EW",
                        "series_group": "benchmark",
                        **metrics,
                    }
                )
                cumulative = (1.0 + subset).cumprod()
                for date, value in cumulative.items():
                    series_rows.append(
                        {
                            "regime_order": regime_order,
                            "regime_label": regime_label,
                            "regime_start": start_date.date().isoformat(),
                            "regime_end": end_date.date().isoformat(),
                            "series_slug": "buyhold_rebalanced",
                            "series_label": "BuyHold EW",
                            "series_group": "benchmark",
                            "date": pd.to_datetime(date),
                            "cumulative_growth": float(value),
                        }
                    )

    metrics_df = pd.DataFrame(metric_rows)
    if len(metrics_df):
        metrics_df = metrics_df.sort_values(["regime_order", "series_group", "series_slug"]).reset_index(drop=True)
    series_df = pd.DataFrame(series_rows)
    if len(series_df):
        series_df = series_df.sort_values(["regime_order", "series_group", "series_slug", "date"]).reset_index(drop=True)
    return metrics_df, series_df


def prepare_edge_consensus_table(final_edges: pd.DataFrame, ticker_map: dict[int, str], min_support: int = 2) -> pd.DataFrame:
    if len(final_edges) == 0:
        return pd.DataFrame()
    working = final_edges.copy()
    working["strength"] = pd.to_numeric(working["strength"], errors="coerce")
    grouped = (
        working.groupby(["X_permno", "Y_permno"], dropna=False)
        .agg(
            method_count=("method_slug", "nunique"),
            methods=("method_slug", lambda s: "+".join(sorted(METHOD_SHORT[str(item)] for item in pd.Series(s).dropna().unique()))),
            mean_strength=("strength", "mean"),
            max_strength=("strength", "max"),
        )
        .reset_index()
    )
    grouped = grouped.loc[grouped["method_count"] >= int(min_support)].copy()
    grouped["edge_label"] = grouped.apply(lambda row: f"{int(row['X_permno'])}->{int(row['Y_permno'])}", axis=1)
    grouped["source_label"] = grouped["X_permno"].map(lambda value: permno_label(value, ticker_map))
    grouped["target_label"] = grouped["Y_permno"].map(lambda value: permno_label(value, ticker_map))
    return grouped.sort_values(["method_count", "mean_strength"], ascending=[False, False]).reset_index(drop=True)


def select_network_edges(final_edges: pd.DataFrame, method_slug: str, mode: str, top_n: int = 30) -> tuple[pd.DataFrame, str]:
    subset = final_edges.loc[final_edges["method_slug"] == method_slug].copy()
    subset["strength"] = pd.to_numeric(subset["strength"], errors="coerce")
    subset["appearance_ratio"] = pd.to_numeric(subset["appearance_ratio"], errors="coerce")
    subset = subset.dropna(subset=["X_permno", "Y_permno", "strength"]).copy()
    subtitle = ""
    if mode == "final_top":
        subset = subset.sort_values(["strength", "appearance_ratio"], ascending=[False, False]).head(top_n)
        subtitle = f"Top {min(top_n, len(subset))} final edges"
    elif mode == "persistent_top":
        subset = subset.loc[subset["appearance_ratio"] >= PERSISTENT_THRESHOLD].copy()
        subset = subset.sort_values(["strength", "appearance_ratio"], ascending=[False, False]).head(top_n)
        subtitle = f"Top {min(top_n, len(subset))} persistent edges"
    elif mode == "persistent_all":
        subset = subset.loc[subset["appearance_ratio"] >= PERSISTENT_THRESHOLD].copy()
        subset = subset.sort_values(["strength", "appearance_ratio"], ascending=[False, False])
        subtitle = f"All persistent edges ({len(subset)})"
    elif mode == "ego_top":
        source_scores = subset.groupby("X_permno", dropna=False)["strength"].sum().sort_values(ascending=False)
        if len(source_scores):
            top_source = int(source_scores.index[0])
            subset = subset.loc[subset["X_permno"] == top_source].sort_values("strength", ascending=False).head(top_n).copy()
            subtitle = f"Top transmitter ego network: {top_source}"
        else:
            subset = subset.head(0).copy()
            subtitle = "No edges available"
    else:
        raise ValueError(f"Unsupported network mode: {mode}")
    return subset.reset_index(drop=True), subtitle


def add_cluster_legend(ax: plt.Axes, extra_handles: list[Line2D] | None = None) -> None:
    handles = build_cluster_handles()
    if extra_handles:
        handles.extend(extra_handles)
    ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=8)


def draw_static_network_panel(
    ax: plt.Axes,
    node_table: pd.DataFrame,
    positions: dict[int, tuple[float, float]],
    edge_subset: pd.DataFrame,
    title: str,
    edge_color: str | None = None,
    edge_colors: list[str] | None = None,
    annotate_all_nodes: bool = True,
    legend_handles: list[Line2D] | None = None,
) -> None:
    ax.set_axis_off()
    active_nodes = set(pd.to_numeric(edge_subset.get("X_permno"), errors="coerce").dropna().astype(int).tolist()) | set(
        pd.to_numeric(edge_subset.get("Y_permno"), errors="coerce").dropna().astype(int).tolist()
    )

    node_strength = {}
    if len(edge_subset):
        out_strength = edge_subset.groupby("X_permno")["strength"].sum().to_dict()
        in_strength = edge_subset.groupby("Y_permno")["strength"].sum().to_dict()
        node_strength = {
            int(node): float(out_strength.get(node, 0.0) + in_strength.get(node, 0.0))
            for node in active_nodes
        }

    inactive_nodes = [int(node) for node in node_table["permno"] if int(node) not in active_nodes]
    active_nodes_sorted = [int(node) for node in node_table["permno"] if int(node) in active_nodes]

    if inactive_nodes:
        nx.draw_networkx_nodes(
            nx.DiGraph(),
            positions,
            nodelist=inactive_nodes,
            node_color=[CLUSTER_COLORS.get(node_table.loc[node_table["permno"] == node, "cluster"].iloc[0], CLUSTER_COLORS["unassigned"]) for node in inactive_nodes],
            node_size=220,
            alpha=0.18,
            edgecolors="#B0B0B0",
            linewidths=0.8,
            ax=ax,
        )

    if active_nodes_sorted:
        sizes = scale_values([node_strength.get(node, 0.0) for node in active_nodes_sorted], 420, 980, fallback=620)
        nx.draw_networkx_nodes(
            nx.DiGraph(),
            positions,
            nodelist=active_nodes_sorted,
            node_color=[CLUSTER_COLORS.get(node_table.loc[node_table["permno"] == node, "cluster"].iloc[0], CLUSTER_COLORS["unassigned"]) for node in active_nodes_sorted],
            node_size=sizes,
            alpha=0.96,
            edgecolors="#2F2F2F",
            linewidths=1.0,
            ax=ax,
        )

    if len(edge_subset):
        graph = nx.DiGraph()
        for row in edge_subset.itertuples(index=False):
            graph.add_edge(int(row.X_permno), int(row.Y_permno), strength=float(row.strength))
        widths = scale_values(edge_subset["strength"], 1.2, 5.6, fallback=2.8)
        colors = edge_colors if edge_colors is not None else [edge_color or "#5B6574"] * len(edge_subset)
        nx.draw_networkx_edges(
            graph,
            positions,
            edgelist=list(graph.edges()),
            width=widths,
            edge_color=colors,
            alpha=0.70,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=14,
            connectionstyle="arc3,rad=0.10",
            min_source_margin=12,
            min_target_margin=14,
            ax=ax,
        )

    if annotate_all_nodes:
        label_lookup = node_table.set_index("permno")["node_label"].to_dict()
        for node, (x_coord, y_coord) in positions.items():
            is_active = int(node) in active_nodes
            ax.text(
                x_coord,
                y_coord,
                str(label_lookup.get(int(node), node)),
                ha="center",
                va="center",
                fontsize=8,
                color="#111111" if is_active else "#9A9A9A",
                zorder=5,
            )

    ax.set_title(title, fontsize=11, weight="bold")
    if legend_handles is not None:
        add_cluster_legend(ax, extra_handles=legend_handles)


def plot_method_network_panels(
    final_edges: pd.DataFrame,
    node_table: pd.DataFrame,
    positions: dict[int, tuple[float, float]],
    output_path: Path,
    mode: str,
    title: str,
    top_n: int = 30,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    label_lookup = node_table.set_index("permno")["node_label"].to_dict() if len(node_table) else {}
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset, subtitle = select_network_edges(final_edges, method_slug, mode=mode, top_n=top_n)
        if subtitle.startswith("Top transmitter ego network:"):
            source_value = subtitle.split(": ", 1)[1]
            if source_value.isdigit():
                source_permno = int(source_value)
                source_label = label_lookup.get(source_permno, str(source_permno))
                subtitle = f"Top transmitter: {source_label} ({source_permno})"
            else:
                subtitle = subtitle.replace("Top transmitter ego network:", "Top transmitter:")
        panel_title = f"{METHOD_SHORT[method_slug]}\n{subtitle}"
        draw_static_network_panel(
            ax,
            node_table,
            positions,
            subset,
            panel_title,
            edge_color=METHOD_COLORS[method_slug],
            legend_handles=None,
        )
    fig.suptitle(title, fontsize=14, weight="bold")
    add_figure_legend(fig, build_cluster_handles(), bbox_to_anchor=(0.09, 0.93), loc="upper left")
    finalize_figure(fig, output_path, footnote=asset_network_footnote(), top=0.86, bottom=0.10, left=0.02, right=0.99, wspace=0.10)


def plot_consensus_network(
    edge_consensus: pd.DataFrame,
    node_table: pd.DataFrame,
    positions: dict[int, tuple[float, float]],
    output_path: Path,
) -> None:
    subset = edge_consensus.copy()
    if len(subset) == 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No shared edges across methods.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return
    subset = subset.sort_values(["method_count", "mean_strength"], ascending=[False, False]).head(36).copy()
    subset = subset.rename(columns={"mean_strength": "strength", "methods": "method_set"})
    edge_colors = [CONSENSUS_EDGE_COLORS.get(value, "#444444") for value in subset["method_set"]]
    legend_handles = [
        Line2D([0], [0], color=color, linewidth=2.8, label=label)
        for label, color in CONSENSUS_EDGE_COLORS.items()
        if label in set(subset["method_set"])
    ]
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    draw_static_network_panel(
        ax,
        node_table,
        positions,
        subset.loc[:, ["X_permno", "Y_permno", "strength"]].assign(strength=subset["strength"].to_numpy()),
        "Shared edges present in at least two methods",
        edge_colors=edge_colors,
        annotate_all_nodes=True,
        legend_handles=None,
    )
    fig.suptitle("Cross-Method Consensus Network", fontsize=14, weight="bold")
    add_figure_legend(fig, build_cluster_handles() + legend_handles, bbox_to_anchor=(0.5, 0.93), loc="upper center", ncol=4)
    finalize_figure(fig, output_path, footnote=asset_network_footnote(), top=0.82, bottom=0.11, left=0.03, right=0.98)


def plot_cluster_flow_networks(cluster_flow: pd.DataFrame, output_path: Path) -> None:
    cluster_positions = {
        "low": (0.0, 0.9),
        "medium": (1.4, 0.9),
        "high": (0.7, -0.55),
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, method_slug in zip(axes, METHOD_ORDER):
        ax.set_axis_off()
        subset = cluster_flow.loc[cluster_flow["method_slug"] == method_slug].copy()
        cross_only = subset.loc[subset["source_cluster"] != subset["target_cluster"]].copy()
        if len(cross_only):
            graph = nx.DiGraph()
            for row in cross_only.itertuples(index=False):
                graph.add_edge(str(row.source_cluster), str(row.target_cluster), total_strength=float(row.total_strength))
            widths = scale_values(cross_only["total_strength"], 1.5, 6.5, fallback=3.0)
            nx.draw_networkx_edges(
                graph,
                cluster_positions,
                edgelist=list(graph.edges()),
                width=widths,
                edge_color=METHOD_COLORS[method_slug],
                alpha=0.75,
                arrows=True,
                arrowstyle="-|>",
                arrowsize=16,
                connectionstyle="arc3,rad=0.18",
                min_source_margin=15,
                min_target_margin=15,
                ax=ax,
            )
            for row in cross_only.itertuples(index=False):
                start = np.array(cluster_positions[str(row.source_cluster)])
                end = np.array(cluster_positions[str(row.target_cluster)])
                midpoint = 0.55 * start + 0.45 * end
                ax.text(midpoint[0], midpoint[1] + 0.08, f"{int(row.edge_count)}", fontsize=8, color="#333333", ha="center")

        for cluster, (x_coord, y_coord) in cluster_positions.items():
            within = subset.loc[(subset["source_cluster"] == cluster) & (subset["target_cluster"] == cluster)]
            within_count = int(within["edge_count"].iloc[0]) if len(within) else 0
            ax.scatter(
                [x_coord],
                [y_coord],
                s=1800,
                c=CLUSTER_COLORS[cluster],
                edgecolors="#2F2F2F",
                linewidths=1.1,
                alpha=0.95,
            )
            ax.text(x_coord, y_coord, f"{cluster.title()}\nwithin: {within_count}", ha="center", va="center", fontsize=9, weight="bold")
        ax.set_title(METHOD_SHORT[method_slug], fontsize=11, weight="bold")

    fig.suptitle("Cluster-to-Cluster Flow Supergraph", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.86, bottom=0.07, left=0.03, right=0.98, wspace=0.08)


def plot_cross_sector_share(summary_df: pd.DataFrame, output_path: Path) -> None:
    if len(summary_df) == 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No sector summary available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    metrics = [
        ("cross_sector_edge_share", "Cross-Sector Edge Share", "Share of final edges"),
        ("cross_sector_strength_share", "Cross-Sector Strength Share", "Share of total strength"),
        ("persistent_cross_sector_share", "Persistent Cross-Sector Share", "Share of persistent edges"),
    ]
    ordered = ordered_method_frame(summary_df)
    x_labels = [METHOD_SHORT[str(slug)] for slug in ordered["method_slug"]]
    colors = [METHOD_COLORS[str(slug)] for slug in ordered["method_slug"]]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for ax, (metric, title, ylabel) in zip(axes, metrics):
        values = pd.to_numeric(ordered[metric], errors="coerce").fillna(0.0)
        ax.bar(x_labels, values, color=colors, alpha=0.92)
        ax.set_ylim(0, 1)
        style_axis(ax, title, ylabel=ylabel, percent=True)
        for idx, value in enumerate(values):
            ax.text(idx, min(float(value) + 0.03, 0.98), f"{value:.0%}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Cross-Sector Composition by Method", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.84, bottom=0.10, left=0.06, right=0.98)


def plot_sector_flow_heatmaps(
    sector_flow: pd.DataFrame,
    output_path: Path,
    value_col: str,
    title: str,
    annotate_as_int: bool = False,
) -> None:
    if len(sector_flow) == 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No sector flow summary available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    active_sectors = [
        sector
        for sector in SECTOR_ORDER
        if sector in set(sector_flow["source_sector"]).union(set(sector_flow["target_sector"]))
    ]
    if len(active_sectors) == 0:
        active_sectors = sorted(set(sector_flow["source_sector"]).union(set(sector_flow["target_sector"])))

    vmax = float(pd.to_numeric(sector_flow[value_col], errors="coerce").fillna(0.0).max()) if len(sector_flow) else 1.0
    vmax = vmax if vmax > 0 else 1.0

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    image = None
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset = sector_flow.loc[sector_flow["method_slug"] == method_slug].copy()
        matrix = (
            subset.pivot(index="source_sector", columns="target_sector", values=value_col)
            .reindex(index=active_sectors, columns=active_sectors)
            .fillna(0.0)
        )
        image = ax.imshow(matrix.to_numpy(), cmap="YlGnBu", vmin=0.0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(active_sectors)))
        ax.set_xticklabels(active_sectors, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(active_sectors)))
        ax.set_yticklabels(active_sectors, fontsize=8)
        ax.set_title(METHOD_SHORT[method_slug], fontsize=11, weight="bold")
        for row_idx in range(len(active_sectors)):
            for col_idx in range(len(active_sectors)):
                value = float(matrix.iloc[row_idx, col_idx])
                if math.isclose(value, 0.0):
                    continue
                label = f"{int(round(value))}" if annotate_as_int else f"{value:.1f}"
                ax.text(col_idx, row_idx, label, ha="center", va="center", fontsize=7, color="#0F1720")
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.84, pad=0.01)
    fig.suptitle(title, fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.84, bottom=0.20, left=0.08, right=0.95, wspace=0.28)


def plot_sector_flow_supergraphs(sector_flow: pd.DataFrame, sector_counts: pd.DataFrame, output_path: Path, top_n: int = 12) -> None:
    if len(sector_flow) == 0 or len(sector_counts) == 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No sector supergraph available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    sectors = [sector for sector in SECTOR_ORDER if sector in set(sector_counts["sector"])]
    if len(sectors) == 0:
        sectors = sorted(set(sector_counts["sector"]))
    angles = np.linspace(np.pi / 2.0, np.pi / 2.0 + 2 * np.pi, len(sectors), endpoint=False)
    positions = {sector: (float(np.cos(angle)), float(np.sin(angle))) for sector, angle in zip(sectors, angles)}
    node_sizes = sector_counts.set_index("sector")["n_assets"].to_dict()

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8))
    for ax, method_slug in zip(axes, METHOD_ORDER):
        ax.set_axis_off()
        subset = sector_flow.loc[sector_flow["method_slug"] == method_slug].copy()
        cross_only = subset.loc[subset["source_sector"] != subset["target_sector"]].sort_values("total_strength", ascending=False).head(top_n)
        within_lookup = (
            subset.loc[subset["source_sector"] == subset["target_sector"], ["source_sector", "edge_count"]]
            .drop_duplicates(subset=["source_sector"])
            .set_index("source_sector")["edge_count"]
            .to_dict()
        )
        graph = nx.DiGraph()
        for sector in sectors:
            graph.add_node(sector)
        for row in cross_only.itertuples(index=False):
            graph.add_edge(str(row.source_sector), str(row.target_sector), total_strength=float(row.total_strength))

        sizes = scale_values([node_sizes.get(sector, 1) for sector in sectors], 950, 1750, fallback=1150)
        nx.draw_networkx_nodes(
            graph,
            positions,
            nodelist=sectors,
            node_color=[SECTOR_COLORS.get(sector, SECTOR_COLORS["Other"]) for sector in sectors],
            node_size=sizes,
            edgecolors="#2F2F2F",
            linewidths=1.0,
            alpha=0.96,
            ax=ax,
        )
        if len(cross_only):
            widths = scale_values(cross_only["total_strength"], 1.6, 6.4, fallback=3.0)
            nx.draw_networkx_edges(
                graph,
                positions,
                edgelist=list(graph.edges()),
                width=widths,
                edge_color=METHOD_COLORS[method_slug],
                alpha=0.72,
                arrows=True,
                arrowstyle="-|>",
                arrowsize=16,
                connectionstyle="arc3,rad=0.15",
                min_source_margin=18,
                min_target_margin=18,
                ax=ax,
            )
        for sector, (x_coord, y_coord) in positions.items():
            within_count = int(within_lookup.get(sector, 0))
            ax.text(
                x_coord,
                y_coord,
                f"{sector}\n(n={int(node_sizes.get(sector, 0))}, intra={within_count})",
                ha="center",
                va="center",
                fontsize=7.4,
                weight="bold",
                color="#101010",
            )
        ax.set_title(METHOD_SHORT[method_slug], fontsize=11, weight="bold")
    fig.suptitle("Sector-to-Sector Flow Supergraph", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.86, bottom=0.07, left=0.03, right=0.98, wspace=0.08)


def plot_strongest_cross_sector_edges(strongest_cross_sector: pd.DataFrame, output_path: Path, top_n: int = 8) -> None:
    if len(strongest_cross_sector) == 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No cross-sector edge table available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.4))
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset = strongest_cross_sector.loc[strongest_cross_sector["method_slug"] == method_slug].head(top_n).copy()
        if len(subset) == 0:
            ax.text(0.5, 0.5, "No cross-sector edges", ha="center", va="center", fontsize=11)
            ax.set_axis_off()
            continue
        labels = subset.apply(lambda row: f"{row['source_ticker']}->{row['target_ticker']}\n{row['sector_pair']}", axis=1)
        strengths = pd.to_numeric(subset["strength"], errors="coerce").fillna(0.0).to_numpy()
        y_positions = np.arange(len(subset))
        ax.barh(y_positions, strengths[::-1], color=METHOD_COLORS[method_slug], alpha=0.92)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels.iloc[::-1], fontsize=7)
        style_axis(ax, METHOD_SHORT[method_slug], xlabel="Strength = -log10(p)")
    fig.suptitle("Strongest Cross-Sector Relationships", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.86, bottom=0.10, left=0.06, right=0.98, wspace=0.60)


def plot_dynamic_cross_sector_share(dynamic_sector_summary: pd.DataFrame, output_path: Path) -> None:
    if len(dynamic_sector_summary) == 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No dynamic sector summary available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.8), sharex=True)
    metric_specs = [
        ("cross_sector_edge_share", "Rolling Cross-Sector Edge Share"),
        ("cross_sector_strength_share", "Rolling Cross-Sector Strength Share"),
    ]
    for ax, (metric, title) in zip(axes, metric_specs):
        for method_slug in METHOD_ORDER:
            subset = dynamic_sector_summary.loc[dynamic_sector_summary["method_slug"] == method_slug].copy()
            if len(subset) == 0:
                continue
            subset = subset.sort_values("snapshot_date")
            ax.plot(
                pd.to_datetime(subset["snapshot_date"]),
                pd.to_numeric(subset[metric], errors="coerce"),
                label=METHOD_SHORT[method_slug],
                color=METHOD_COLORS[method_slug],
                linewidth=2.0,
            )
        style_axis(ax, title, ylabel="Share", percent=True)
        ax.set_ylim(0, 1)
        ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].legend(frameon=False, ncol=3, loc="lower right")
    fig.suptitle("Dynamic Cross-Sector Exposure", fontsize=14, weight="bold")
    fig.autofmt_xdate()
    finalize_figure(fig, output_path, top=0.86, bottom=0.12, left=0.07, right=0.98)


def plot_comparable_strength_scatter(comparable_edges: pd.DataFrame, output_path: Path) -> None:
    if len(comparable_edges) == 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No comparable edge-strength table available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    panels = [
        ("strength_percentile", "Within-Method Percentile"),
        ("hybrid_comparable_score", "Hybrid Comparable Score"),
    ]
    for ax, (metric, ylabel) in zip(axes, panels):
        for method_slug in METHOD_ORDER:
            subset = comparable_edges.loc[comparable_edges["method_slug"] == method_slug].copy()
            if len(subset) == 0:
                continue
            ax.scatter(
                pd.to_numeric(subset["strength_raw"], errors="coerce"),
                pd.to_numeric(subset[metric], errors="coerce"),
                s=28,
                alpha=0.72,
                color=METHOD_COLORS[method_slug],
                label=METHOD_SHORT[method_slug],
            )
        style_axis(ax, ylabel, xlabel="Raw Strength = -log10(p)", ylabel=ylabel)
    axes[0].legend(frameon=False, ncol=3, loc="lower right")
    fig.suptitle("Raw vs Standardized Edge Strength", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, footnote=comparable_strength_footnote(), top=0.86, bottom=0.14, left=0.08, right=0.98)


def plot_top_comparable_edges(top_edges: pd.DataFrame, output_path: Path, top_n: int = 8) -> None:
    if len(top_edges) == 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No top comparable edge table available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.6))
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset = top_edges.loc[top_edges["method_slug"] == method_slug].head(top_n).copy()
        if len(subset) == 0:
            ax.text(0.5, 0.5, "No edges", ha="center", va="center", fontsize=11)
            ax.set_axis_off()
            continue
        labels = subset.apply(
            lambda row: f"{row['source_label']} -> {row['target_label']}",
            axis=1,
        )
        scores = pd.to_numeric(subset["hybrid_comparable_score"], errors="coerce").fillna(0.0).to_numpy()
        y_positions = np.arange(len(subset))
        ax.barh(y_positions, scores[::-1], color=METHOD_COLORS[method_slug], alpha=0.92)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels.iloc[::-1], fontsize=7)
        style_axis(ax, METHOD_SHORT[method_slug], xlabel="Hybrid Comparable Score")
        ax.set_xlim(0, max(1.02, float(np.nanmax(scores)) * 1.05))
    fig.suptitle("Top Edges by Comparable Strength", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, footnote=comparable_strength_footnote(), top=0.86, bottom=0.14, left=0.04, right=0.98)


def plot_dynamic_snapshot_gallery(
    selection_df: pd.DataFrame,
    cache_indices: dict[str, pd.DataFrame],
    node_table: pd.DataFrame,
    positions: dict[int, tuple[float, float]],
    output_path: Path,
    title: str,
    top_n: int = 24,
) -> None:
    if len(selection_df) == 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No dynamic snapshot selections were available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    labels = selection_df["selection_label"].drop_duplicates().tolist()
    fig, axes = plt.subplots(len(labels), len(METHOD_ORDER), figsize=(18, 5.2 * len(labels)))
    axes = np.atleast_2d(axes)

    for row_idx, selection_label in enumerate(labels):
        for col_idx, method_slug in enumerate(METHOD_ORDER):
            ax = axes[row_idx, col_idx]
            pick = selection_df.loc[
                (selection_df["selection_label"] == selection_label) & (selection_df["method_slug"] == method_slug)
            ].head(1)
            if len(pick) == 0:
                ax.text(0.5, 0.5, "No snapshot selected", ha="center", va="center", fontsize=11)
                ax.set_axis_off()
                continue

            record = pick.iloc[0]
            edge_df = load_dynamic_window_edges(cache_indices.get(method_slug, pd.DataFrame()), int(record["window_id"]))
            plot_edges = select_dynamic_snapshot_edges(edge_df, top_n=top_n)
            snapshot_date = pd.Timestamp(record["snapshot_date"]).date()
            panel_title = f"{METHOD_SHORT[method_slug]}\n{selection_label}: {snapshot_date}"
            draw_static_network_panel(
                ax,
                node_table,
                positions,
                plot_edges,
                panel_title,
                edge_color=METHOD_COLORS[method_slug],
                annotate_all_nodes=True,
                legend_handles=None,
            )

            total_edges = int(record["n_edges"]) if pd.notna(record.get("n_edges")) else len(edge_df)
            overlap_value = record.get("jaccard_to_previous")
            overlap_text = "NA" if pd.isna(overlap_value) else f"{float(overlap_value):.2f}"
            forward_value = record.get("forward_ann_return")
            forward_text = "NA" if pd.isna(forward_value) else f"{float(forward_value):+.1%}"
            metrics_text = f"top {min(len(plot_edges), top_n)}/{total_edges} edges | overlap {overlap_text} | fwd {forward_text}"
            ax.text(
                0.02,
                0.02,
                metrics_text,
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=7.5,
                color="#333333",
                bbox={"facecolor": "white", "alpha": 0.76, "edgecolor": "none", "boxstyle": "round,pad=0.25"},
            )

    fig.suptitle(title, fontsize=14, weight="bold")
    add_figure_legend(fig, build_cluster_handles(), bbox_to_anchor=(0.02, 0.955), loc="upper left")
    finalize_figure(fig, output_path, footnote=asset_network_footnote(), top=0.92, bottom=0.06, left=0.03, right=0.99, wspace=0.12, hspace=0.20)

def plot_primary_cumulative_returns(series_df: pd.DataFrame, output_path: Path, buyhold_rebalanced: pd.Series | None = None) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    for method_slug in METHOD_ORDER:
        subset = series_df.loc[series_df["method_slug"] == method_slug].copy()
        if len(subset) == 0:
            continue
        subset = subset.sort_values("date")
        ax.plot(
            subset["date"],
            (1.0 + subset["daily_return"]).cumprod(),
            linewidth=2.2,
            label=METHOD_SHORT[method_slug],
            color=METHOD_COLORS[method_slug],
        )
    if buyhold_rebalanced is not None and len(buyhold_rebalanced):
        ax.plot(
            buyhold_rebalanced.index,
            (1.0 + buyhold_rebalanced).cumprod(),
            linewidth=1.8,
            linestyle="--",
            color="#555555",
            label="Buy and Hold (EW Rebalanced)",
        )
    style_axis(ax, "Primary Out-of-Sample Cumulative Returns", ylabel="Cumulative Growth of $1")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.autofmt_xdate()
    finalize_figure(fig, output_path, top=0.88, bottom=0.12, left=0.07, right=0.98)


def plot_primary_metric_panels(horse_race: pd.DataFrame, output_path: Path) -> None:
    metrics = [("ann_return", "Annualized Return", True), ("sharpe", "Sharpe", False), ("max_drawdown", "Max Drawdown", True)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    ordered = horse_race.sort_values("method_slug").copy()
    x = np.arange(len(ordered))
    for ax, (metric, title, percent) in zip(axes, metrics):
        ax.bar(x, ordered[metric], color=[METHOD_COLORS[slug] for slug in ordered["method_slug"]])
        ax.set_xticks(x, [METHOD_SHORT[slug] for slug in ordered["method_slug"]])
        style_axis(ax, title, percent=percent)
    fig.suptitle("Primary Horse Race Across Methods", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.84, bottom=0.11, left=0.07, right=0.98)


def plot_within_run_benchmark_metric(within_df: pd.DataFrame, metric: str, output_path: Path, title: str, percent: bool) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset = within_df.loc[within_df["method"].eq(METHOD_LABELS[method_slug])].copy()
        subset["strategy_group"] = pd.Categorical(subset["strategy_group"], categories=BENCHMARK_ORDER, ordered=True)
        subset = subset.sort_values("strategy_group")
        ax.barh(
            subset["strategy_group"],
            subset[metric],
            color=[METHOD_COLORS[method_slug] if item in {"Primary Network", "Markowitz Overlay"} else "#A9B1BA" for item in subset["strategy_group"]],
        )
        style_axis(ax, METHOD_SHORT[method_slug], xlabel=title, percent=percent)
    fig.suptitle(f"{title} Within Each Method", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.86, bottom=0.12, left=0.11, right=0.98, wspace=0.22)


def plot_stage_funnel(ablation_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    working = ablation_df.copy()
    working["stage"] = pd.Categorical(working["stage"], categories=sorted(STAGE_ORDER, key=STAGE_ORDER.get), ordered=True)
    for method_slug in METHOD_ORDER:
        subset = working.loc[working["method_slug"] == method_slug].sort_values("stage")
        if len(subset) == 0:
            continue
        axes[0].plot(subset["stage"].astype(str), subset["edge_count"], marker="o", linewidth=2.2, color=METHOD_COLORS[method_slug], label=METHOD_SHORT[method_slug])
        axes[1].plot(subset["stage"].astype(str), subset["after_ann_return"], marker="o", linewidth=2.2, color=METHOD_COLORS[method_slug], label=METHOD_SHORT[method_slug])
    style_axis(axes[0], "Stage Funnel Edge Counts", ylabel="Edges")
    style_axis(axes[1], "Stage Funnel After-Cost Annualized Return", ylabel="Annualized Return", percent=True)
    for ax in axes:
        ax.tick_params(axis="x", rotation=25)
    axes[0].legend(frameon=False, ncol=3, loc="upper right")
    finalize_figure(fig, output_path, top=0.86, bottom=0.18, left=0.07, right=0.98)


def plot_dynamic_metrics(snapshot_metrics: pd.DataFrame, output_path: Path) -> None:
    working = snapshot_metrics.copy()
    working["snapshot_date"] = pd.to_datetime(working["snapshot_date"])
    panels = [
        ("n_edges", "Edges"),
        ("jaccard_to_previous", "Snapshot Overlap"),
        ("backbone_share", "Backbone Share"),
        ("leader_hhi", "Leader HHI"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    axes = axes.flatten()
    for ax, (metric, title) in zip(axes, panels):
        for method_slug in METHOD_ORDER:
            subset = working.loc[working["method_slug"] == method_slug].sort_values("snapshot_date")
            if len(subset) == 0 or metric not in subset.columns:
                continue
            ax.plot(subset["snapshot_date"], subset[metric], linewidth=1.8, color=METHOD_COLORS[method_slug], label=METHOD_SHORT[method_slug])
        style_axis(ax, title)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].legend(frameon=False, ncol=3, loc="upper left")
    fig.suptitle("Dynamic Network Stability by Method", fontsize=14, weight="bold")
    fig.autofmt_xdate()
    finalize_figure(fig, output_path, top=0.90, bottom=0.10, left=0.08, right=0.98)


def plot_forward_ann_return(snapshot_perf: pd.DataFrame, output_path: Path) -> None:
    working = snapshot_perf.copy()
    working["snapshot_date"] = pd.to_datetime(working["snapshot_date"])
    fig, ax = plt.subplots(figsize=(12, 5))
    for method_slug in METHOD_ORDER:
        subset = working.loc[working["method_slug"] == method_slug].sort_values("snapshot_date")
        if len(subset) == 0:
            continue
        ax.plot(subset["snapshot_date"], subset["forward_ann_return"], linewidth=1.8, color=METHOD_COLORS[method_slug], label=METHOD_SHORT[method_slug])
    style_axis(ax, "Forward Annualized Return by Snapshot", ylabel="Forward Annualized Return", percent=True)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.autofmt_xdate()
    finalize_figure(fig, output_path, top=0.88, bottom=0.12, left=0.08, right=0.98)


def plot_persistent_scatter(final_edges: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset = final_edges.loc[final_edges["method_slug"] == method_slug].copy()
        subset["appearance_ratio"] = pd.to_numeric(subset["appearance_ratio"], errors="coerce")
        subset["strength"] = pd.to_numeric(subset["strength"], errors="coerce")
        subset = subset.dropna(subset=["appearance_ratio", "strength"])
        if len(subset):
            colors = np.where(subset["appearance_ratio"] >= PERSISTENT_THRESHOLD, METHOD_COLORS[method_slug], "#B8BEC6")
            ax.scatter(subset["appearance_ratio"], subset["strength"], s=28, alpha=0.75, c=colors)
        ax.axvline(PERSISTENT_THRESHOLD, color="#666666", linestyle="--", linewidth=1.2)
        style_axis(ax, METHOD_SHORT[method_slug], xlabel="Appearance Ratio", ylabel="Strength = -log10(p)" if ax is axes[0] else None)
    fig.suptitle("Edge Strength vs Persistence", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.86, bottom=0.12, left=0.08, right=0.98)


def plot_persistent_share(persistent_summary: pd.DataFrame, output_path: Path) -> None:
    ordered = persistent_summary.sort_values("method_slug")
    x = np.arange(len(ordered))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(x, ordered["persistent_share"], color=[METHOD_COLORS[slug] for slug in ordered["method_slug"]])
    axes[0].set_xticks(x, [METHOD_SHORT[slug] for slug in ordered["method_slug"]])
    style_axis(axes[0], "Persistent Share of Final Edge Set", percent=True)
    axes[1].bar(x, ordered["n_persistent_edges"], color=[METHOD_COLORS[slug] for slug in ordered["method_slug"]])
    axes[1].set_xticks(x, [METHOD_SHORT[slug] for slug in ordered["method_slug"]])
    style_axis(axes[1], "Persistent Edge Counts", ylabel="Edges")
    finalize_figure(fig, output_path, top=0.84, bottom=0.11, left=0.08, right=0.98)


def plot_top_transmitters(top_freq: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset = top_freq.loc[top_freq["method_slug"] == method_slug].head(5)
        ax.barh(subset["top_transmitter"], subset["top_transmitter_share"], color=METHOD_COLORS[method_slug])
        style_axis(ax, METHOD_SHORT[method_slug], xlabel="Share of Snapshots", percent=True)
    fig.suptitle("Most Frequent Top Transmitters", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.86, bottom=0.12, left=0.09, right=0.98)


def plot_heatmap(df: pd.DataFrame, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 5))
    matrix = df.to_numpy(dtype=float)
    im = ax.imshow(matrix, cmap="Blues", vmin=0.0, vmax=max(0.05, np.nanmax(matrix)))
    ax.set_xticks(np.arange(len(df.columns)), df.columns)
    ax.set_yticks(np.arange(len(df.index)), df.index)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            text = "nan" if np.isnan(value) else f"{value:.2f}"
            ax.text(j, i, text, ha="center", va="center", color="#111111", fontsize=9)
    style_axis(ax, title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    finalize_figure(fig, output_path, top=0.90, bottom=0.10, left=0.08, right=0.96)


def plot_strongest_nodes(strongest_nodes: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset = strongest_nodes.loc[strongest_nodes["method_slug"] == method_slug].head(5).sort_values("total_strength")
        ax.barh(subset["node_label"], subset["total_strength"], color=METHOD_COLORS[method_slug])
        style_axis(ax, METHOD_SHORT[method_slug], xlabel="Total Outgoing Strength (sum of -log10(p))")
    fig.suptitle("Strongest Source Nodes", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.86, bottom=0.12, left=0.09, right=0.98)


def plot_persistent_proxy(proxy_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ordered = proxy_df.sort_values("method_slug")
    x = np.arange(len(ordered))
    width = 0.38
    for ax, full_col, persistent_col, title, percent in [
        (axes[0], "full_ann_return", "persistent_ann_return", "Full vs Persistent Ann. Return", True),
        (axes[1], "full_sharpe", "persistent_sharpe", "Full vs Persistent Sharpe", False),
    ]:
        ax.bar(x - width / 2, ordered[full_col], width=width, color="#A9B1BA", label="Full")
        ax.bar(x + width / 2, ordered[persistent_col], width=width, color=[METHOD_COLORS[slug] for slug in ordered["method_slug"]], label="Persistent")
        ax.set_xticks(x, [METHOD_SHORT[slug] for slug in ordered["method_slug"]])
        style_axis(ax, title, percent=percent)
    axes[0].legend(frameon=False, loc="upper left")
    finalize_figure(fig, output_path, top=0.84, bottom=0.11, left=0.08, right=0.98)


def plot_true_persistent_cumulative(series_long: pd.DataFrame, output_path: Path, buyhold_rebalanced: pd.Series | None = None) -> None:
    if len(series_long) == 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No persistent-edge series were available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    for method_slug in METHOD_ORDER:
        subset = series_long.loc[
            (series_long["method_slug"] == method_slug) & (series_long["series_type"] == "persistent_true")
        ].sort_values("date")
        if len(subset) == 0:
            continue
        ax.plot(
            subset["date"],
            (1.0 + subset["daily_return"]).cumprod(),
            linewidth=2.2,
            color=METHOD_COLORS[method_slug],
            label=f"{METHOD_SHORT[method_slug]} Persistent",
        )
    if buyhold_rebalanced is not None and len(buyhold_rebalanced):
        ax.plot(
            buyhold_rebalanced.index,
            (1.0 + buyhold_rebalanced).cumprod(),
            linewidth=1.8,
            linestyle="--",
            color="#555555",
            label="Buy and Hold (EW Rebalanced)",
        )
    style_axis(ax, "Persistent-Edge Portfolio Cumulative Returns", ylabel="Cumulative Growth of $1")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.autofmt_xdate()
    finalize_figure(fig, output_path, top=0.88, bottom=0.12, left=0.07, right=0.98)


def plot_true_persistent_vs_full(series_long: pd.DataFrame, output_path: Path) -> None:
    if len(series_long) == 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No persistent-edge series were available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset = series_long.loc[series_long["method_slug"] == method_slug].copy()
        if len(subset) == 0:
            ax.set_axis_off()
            continue
        for series_type, label, color, linestyle in [
            ("full", "Full", "#A9B1BA", "-"),
            ("persistent_true", "Persistent", METHOD_COLORS[method_slug], "-"),
        ]:
            part = subset.loc[subset["series_type"] == series_type].sort_values("date")
            if len(part) == 0:
                continue
            ax.plot(
                part["date"],
                (1.0 + part["daily_return"]).cumprod(),
                linewidth=2.0,
                linestyle=linestyle,
                color=color,
                label=label,
            )
        style_axis(ax, METHOD_SHORT[method_slug], ylabel="Cumulative Growth of $1" if ax is axes[0] else None)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Full vs Persistent-Only Portfolios", fontsize=14, weight="bold")
    fig.autofmt_xdate()
    finalize_figure(fig, output_path, top=0.86, bottom=0.12, left=0.07, right=0.98)


def plot_true_persistent_metric_panels(summary_df: pd.DataFrame, output_path: Path) -> None:
    if len(summary_df) == 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No persistent-edge portfolio summary was available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return
    metrics = [
        ("persistent_true_ann_return", "Annualized Return", True),
        ("persistent_true_sharpe", "Sharpe", False),
        ("persistent_true_max_drawdown", "Max Drawdown", True),
    ]
    ordered = summary_df.sort_values("method_slug")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    x = np.arange(len(ordered))
    for ax, (metric, title, percent) in zip(axes, metrics):
        ax.bar(x, ordered[metric], color=[METHOD_COLORS[slug] for slug in ordered["method_slug"]])
        ax.set_xticks(x, [METHOD_SHORT[slug] for slug in ordered["method_slug"]])
        style_axis(ax, title, percent=percent)
    fig.suptitle("Persistent-Edge Portfolio Horse Race", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.84, bottom=0.11, left=0.07, right=0.98)


def plot_cost_sweep(cost_sweep: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    for method_slug in METHOD_ORDER:
        subset = cost_sweep.loc[cost_sweep["method_slug"] == method_slug].sort_values("one_way_half_spread_bps")
        if len(subset) == 0:
            continue
        ax.plot(
            subset["one_way_half_spread_bps"],
            subset["ann_return"],
            marker="o",
            linewidth=2.0,
            color=METHOD_COLORS[method_slug],
            label=METHOD_SHORT[method_slug],
        )
    style_axis(ax, "Cost-Sweep Comparison", xlabel="One-Way Half Spread (bps)", ylabel="Annualized Return", percent=True)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    finalize_figure(fig, output_path, top=0.88, bottom=0.12, left=0.09, right=0.98)


def plot_leave_one_asset_box(leave_one_df: pd.DataFrame, output_path: Path) -> None:
    data = []
    labels = []
    colors = []
    for method_slug in METHOD_ORDER:
        subset = leave_one_df.loc[leave_one_df["method_slug"] == method_slug]
        if len(subset) == 0:
            continue
        data.append(pd.to_numeric(subset["ann_return"], errors="coerce").dropna().to_numpy())
        labels.append(METHOD_SHORT[method_slug])
        colors.append(METHOD_COLORS[method_slug])
    fig, ax = plt.subplots(figsize=(8, 5))
    box = ax.boxplot(data, patch_artist=True, tick_labels=labels)
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    style_axis(ax, "Leave-One-Asset-Out Sensitivity", ylabel="Annualized Return", percent=True)
    finalize_figure(fig, output_path, top=0.88, bottom=0.12, left=0.09, right=0.98)


def plot_underwater_drawdowns(drawdown_df: pd.DataFrame, output_path: Path) -> None:
    if len(drawdown_df) == 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No drawdown series were available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    fig, ax = plt.subplots(figsize=(12, 5.8))
    for series_slug in METHOD_ORDER:
        subset = drawdown_df.loc[drawdown_df["series_slug"] == series_slug].sort_values("date")
        if len(subset) == 0:
            continue
        ax.plot(
            subset["date"],
            subset["drawdown"],
            linewidth=2.1,
            color=METHOD_COLORS[series_slug],
            label=METHOD_SHORT[series_slug],
        )
    benchmark = drawdown_df.loc[drawdown_df["series_slug"] == "buyhold_rebalanced"].sort_values("date")
    if len(benchmark):
        ax.plot(
            benchmark["date"],
            benchmark["drawdown"],
            linewidth=1.7,
            linestyle="--",
            color="#5B6770",
            label="BuyHold EW",
        )
    ax.axhline(0.0, color="#9AA5B1", linewidth=1.0, linestyle=":")
    style_axis(ax, "Underwater Drawdown Comparison", ylabel="Drawdown", percent=True)
    ax.legend(frameon=False, ncol=4, loc="lower left")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.autofmt_xdate()
    finalize_figure(fig, output_path, top=0.88, bottom=0.12, left=0.07, right=0.98)


def plot_monthly_return_heatmaps(monthly_returns: pd.DataFrame, output_path: Path) -> None:
    if len(monthly_returns) == 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No monthly return table was available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    years = sorted(monthly_returns["year"].dropna().astype(int).unique().tolist())
    month_numbers = list(range(1, 13))
    vmax = float(pd.to_numeric(monthly_returns["monthly_return"], errors="coerce").abs().max())
    vmax = vmax if np.isfinite(vmax) and vmax > 0 else 0.01
    norm = matplotlib.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8))
    image = None
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset = monthly_returns.loc[monthly_returns["method_slug"] == method_slug].copy()
        matrix = (
            subset.pivot(index="year", columns="month_number", values="monthly_return")
            .reindex(index=years, columns=month_numbers)
        )
        image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", norm=norm, aspect="auto")
        ax.set_xticks(range(len(month_numbers)))
        ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], fontsize=8)
        ax.set_yticks(range(len(years)))
        ax.set_yticklabels(years, fontsize=9)
        ax.set_title(METHOD_SHORT[method_slug], fontsize=11, weight="bold")
        for row_idx, year in enumerate(years):
            for col_idx, month in enumerate(month_numbers):
                value = matrix.loc[year, month]
                if pd.isna(value):
                    continue
                text_color = "#FFFFFF" if abs(float(value)) >= 0.55 * vmax else "#0F1720"
                ax.text(col_idx, row_idx, f"{float(value) * 100:.1f}", ha="center", va="center", fontsize=6.8, color=text_color)
        ax.tick_params(axis="both", length=0)
    cax = fig.add_axes([0.905, 0.18, 0.012, 0.60])
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("Monthly return")
    cbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.suptitle("Monthly Return Heatmaps by Method", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.84, bottom=0.15, left=0.05, right=0.89, wspace=0.12)


def plot_lag_distribution(lag_summary: pd.DataFrame, output_path: Path) -> None:
    if len(lag_summary) == 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No lag distribution summary was available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    lags = sorted(lag_summary["best_lag"].dropna().astype(int).unique().tolist())
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2))
    for ax, value_col, title in zip(
        axes,
        ["edge_share", "strength_share"],
        ["Selected Lag Share by Edge Count", "Selected Lag Share by Strength"],
    ):
        matrix = (
            lag_summary.pivot(index="method_slug", columns="best_lag", values=value_col)
            .reindex(index=METHOD_ORDER, columns=lags)
            .fillna(0.0)
        )
        image = ax.imshow(matrix.to_numpy(), cmap="YlGnBu", vmin=0.0, vmax=max(float(matrix.to_numpy().max()), 0.01), aspect="auto")
        ax.set_xticks(range(len(lags)))
        ax.set_xticklabels(lags, fontsize=8)
        ax.set_yticks(range(len(METHOD_ORDER)))
        ax.set_yticklabels([METHOD_SHORT[slug] for slug in METHOD_ORDER], fontsize=9)
        ax.set_xlabel("Selected Lag")
        ax.set_title(title, fontsize=11, weight="bold")
        for row_idx, method_slug in enumerate(METHOD_ORDER):
            for col_idx, lag in enumerate(lags):
                value = float(matrix.loc[method_slug, lag])
                if math.isclose(value, 0.0):
                    continue
                text_color = "#FFFFFF" if value >= 0.45 * float(matrix.to_numpy().max()) else "#0F1720"
                ax.text(col_idx, row_idx, f"{value * 100:.1f}", ha="center", va="center", fontsize=7, color=text_color)
        cbar = fig.colorbar(image, ax=ax, shrink=0.86, pad=0.01)
        cbar.ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.suptitle("Lag Assignment Diagnostics", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.86, bottom=0.14, left=0.07, right=0.98, wspace=0.18)


def plot_rolling_concentration(concentration_df: pd.DataFrame, output_path: Path) -> None:
    if len(concentration_df) == 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No rolling concentration summary was available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8), sharex=True)
    specs = [
        ("top1_outgoing_strength_share", "Top-1 Leader Share"),
        ("top3_outgoing_strength_share", "Top-3 Leader Share"),
        ("leader_strength_hhi", "Leader Strength HHI"),
    ]
    for ax, (metric, title) in zip(axes, specs):
        for method_slug in METHOD_ORDER:
            subset = concentration_df.loc[concentration_df["method_slug"] == method_slug].sort_values("snapshot_date")
            if len(subset) == 0:
                continue
            ax.plot(
                pd.to_datetime(subset["snapshot_date"]),
                pd.to_numeric(subset[metric], errors="coerce"),
                linewidth=1.9,
                color=METHOD_COLORS[method_slug],
                label=METHOD_SHORT[method_slug],
            )
        style_axis(ax, title, percent=metric != "leader_strength_hhi")
        ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].legend(frameon=False, ncol=3, loc="lower right")
    fig.suptitle("Rolling Leader Concentration", fontsize=14, weight="bold")
    fig.autofmt_xdate()
    finalize_figure(fig, output_path, top=0.86, bottom=0.12, left=0.07, right=0.98)


def plot_sector_pair_pnl_heatmap(sector_pair_pnl: pd.DataFrame, output_path: Path) -> None:
    if len(sector_pair_pnl) == 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No sector-pair PnL attribution was available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    active_sectors = [
        sector
        for sector in SECTOR_ORDER
        if sector in set(sector_pair_pnl["source_sector"]).union(set(sector_pair_pnl["target_sector"]))
    ]
    if not active_sectors:
        active_sectors = sorted(set(sector_pair_pnl["source_sector"]).union(set(sector_pair_pnl["target_sector"])))

    vmax = float(pd.to_numeric(sector_pair_pnl["cumulative_pnl"], errors="coerce").abs().max())
    vmax = vmax if np.isfinite(vmax) and vmax > 0 else 0.01
    norm = matplotlib.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    image = None
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset = sector_pair_pnl.loc[sector_pair_pnl["method_slug"] == method_slug].copy()
        matrix = (
            subset.pivot(index="source_sector", columns="target_sector", values="cumulative_pnl")
            .reindex(index=active_sectors, columns=active_sectors)
            .fillna(0.0)
        )
        image = ax.imshow(matrix.to_numpy(), cmap="RdBu_r", norm=norm, aspect="auto")
        ax.set_xticks(range(len(active_sectors)))
        ax.set_xticklabels(active_sectors, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(active_sectors)))
        ax.set_yticklabels(active_sectors, fontsize=8)
        ax.set_title(METHOD_SHORT[method_slug], fontsize=11, weight="bold")
        for row_idx in range(len(active_sectors)):
            for col_idx in range(len(active_sectors)):
                value = float(matrix.iloc[row_idx, col_idx])
                if math.isclose(value, 0.0, abs_tol=1e-12):
                    continue
                text_color = "#FFFFFF" if abs(value) >= 0.55 * vmax else "#0F1720"
                ax.text(col_idx, row_idx, f"{value:.2f}", ha="center", va="center", fontsize=6.9, color=text_color)
    cax = fig.add_axes([0.905, 0.19, 0.012, 0.58])
    cbar = fig.colorbar(image, cax=cax)
    cbar.set_label("Net cumulative edge PnL")
    fig.suptitle("Sector-Pair Net PnL Attribution", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.84, bottom=0.20, left=0.08, right=0.89, wspace=0.28)


def plot_consensus_unique_cumulative(consensus_series: pd.DataFrame, output_path: Path) -> None:
    if len(consensus_series) == 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No consensus-vs-unique portfolio series were available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    bucket_styles = {
        "full": {"label": "Full", "color": "#111827", "linestyle": "-", "linewidth": 2.2},
        "shared_2plus": {"label": "Shared (>=2)", "color": "#2563EB", "linestyle": "-", "linewidth": 1.9},
        "unique_1only": {"label": "Unique Only", "color": "#9CA3AF", "linestyle": "--", "linewidth": 1.9},
        "shared_all3": {"label": "Shared All 3", "color": "#0F766E", "linestyle": ":", "linewidth": 1.9},
    }
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), sharey=True)
    legend_handles = []
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset = consensus_series.loc[consensus_series["method_slug"] == method_slug].copy()
        if len(subset) == 0:
            ax.set_axis_off()
            continue
        for bucket_slug, style in bucket_styles.items():
            bucket = subset.loc[subset["bucket_slug"] == bucket_slug].sort_values("date")
            if len(bucket) == 0:
                continue
            ax.plot(
                bucket["date"],
                (1.0 + bucket["daily_return"]).cumprod(),
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                label=style["label"],
            )
        style_axis(ax, METHOD_SHORT[method_slug], ylabel="Cumulative Growth of $1" if method_slug == METHOD_ORDER[0] else None)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if not legend_handles:
            for bucket_slug, style in bucket_styles.items():
                legend_handles.append(Line2D([0], [0], color=style["color"], linestyle=style["linestyle"], linewidth=style["linewidth"], label=style["label"]))
    add_figure_legend(fig, legend_handles, bbox_to_anchor=(0.5, 0.94), ncol=4)
    fig.suptitle("Consensus vs Unique Edge Portfolios", fontsize=14, weight="bold")
    fig.autofmt_xdate()
    finalize_figure(fig, output_path, top=0.84, bottom=0.12, left=0.07, right=0.98, wspace=0.12)


def plot_bootstrap_intervals(bootstrap_intervals: pd.DataFrame, output_path: Path) -> None:
    if len(bootstrap_intervals) == 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No bootstrap interval summary was available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    metric_specs = [
        ("ann_return", "Annualized Return", True),
        ("sharpe", "Sharpe", False),
        ("max_drawdown", "Max Drawdown", True),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))
    y_positions = np.arange(len(METHOD_ORDER))
    for ax, (metric, title, percent) in zip(axes, metric_specs):
        subset = bootstrap_intervals.loc[bootstrap_intervals["metric"] == metric].copy()
        subset["_method_order"] = subset["method_slug"].map(method_sort_key)
        subset = subset.sort_values("_method_order")
        for row_idx, row in enumerate(subset.itertuples(index=False)):
            point = float(row.point_estimate)
            lower = float(row.ci_lower)
            upper = float(row.ci_upper)
            ax.errorbar(
                point,
                row_idx,
                xerr=np.array([[point - lower], [upper - point]]),
                fmt="o",
                color=METHOD_COLORS[row.method_slug],
                ecolor=METHOD_COLORS[row.method_slug],
                elinewidth=2.0,
                capsize=4,
                markersize=6,
            )
        ax.axvline(0.0, color="#9AA5B1", linewidth=1.0, linestyle=":")
        ax.set_yticks(y_positions, [METHOD_SHORT[slug] for slug in METHOD_ORDER])
        ax.set_title(title, fontsize=11, weight="bold")
        ax.grid(True, axis="x", alpha=0.25, linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if percent:
            ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    fig.suptitle("Bootstrap Confidence Intervals for Primary Methods", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.86, bottom=0.14, left=0.10, right=0.98, wspace=0.20)


def plot_turnover_vs_forward_return(turnover_scatter: pd.DataFrame, output_path: Path) -> None:
    if len(turnover_scatter) == 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No turnover-vs-forward-return data were available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.9), sharey=True)
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset = turnover_scatter.loc[turnover_scatter["method_slug"] == method_slug].dropna(subset=["forward_avg_turnover", "forward_total_return"]).copy()
        if len(subset) == 0:
            ax.set_axis_off()
            continue
        x = pd.to_numeric(subset["forward_avg_turnover"], errors="coerce")
        y = pd.to_numeric(subset["forward_total_return"], errors="coerce")
        ax.scatter(x, y, color=METHOD_COLORS[method_slug], alpha=0.65, s=24, edgecolor="white", linewidth=0.3)
        if len(subset) >= 2 and x.nunique() > 1:
            coeffs = np.polyfit(x, y, deg=1)
            x_line = np.linspace(float(x.min()), float(x.max()), 100)
            y_line = coeffs[0] * x_line + coeffs[1]
            ax.plot(x_line, y_line, linestyle="--", linewidth=1.6, color="#111827")
            corr = float(np.corrcoef(x, y)[0, 1])
            ax.text(0.04, 0.06, f"corr = {corr:.2f}", transform=ax.transAxes, fontsize=9, color=TEXT_MUTED)
        style_axis(ax, METHOD_SHORT[method_slug], xlabel="Average forward turnover", ylabel="Forward total return" if method_slug == METHOD_ORDER[0] else None, percent=False)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    fig.suptitle("Turnover vs Next-Window Return", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.86, bottom=0.14, left=0.08, right=0.98, wspace=0.12)


def plot_top_node_rank_changes(rank_changes: pd.DataFrame, output_path: Path, top_k: int = 5) -> None:
    if len(rank_changes) == 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No top-node rank changes were available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), sharey=True)
    for ax, method_slug in zip(axes, METHOD_ORDER):
        subset = rank_changes.loc[rank_changes["method_slug"] == method_slug].copy()
        if len(subset) == 0:
            ax.set_axis_off()
            continue
        summary = (
            subset.groupby(["permno", "ticker"], dropna=False)
            .agg(top_k_appearances=("rank", "count"), mean_rank=("rank", "mean"))
            .reset_index()
            .sort_values(["top_k_appearances", "mean_rank", "ticker"], ascending=[False, True, True])
            .head(top_k)
        )
        selected_tickers = summary["ticker"].tolist()
        plot_df = (
            subset.loc[subset["ticker"].isin(selected_tickers), ["snapshot_date", "ticker", "rank"]]
            .assign(snapshot_date=lambda df: pd.to_datetime(df["snapshot_date"]))
            .pivot(index="snapshot_date", columns="ticker", values="rank")
            .sort_index()
        )
        palette = plt.get_cmap("tab10")
        handles = []
        for idx, ticker in enumerate(selected_tickers):
            if ticker not in plot_df.columns:
                continue
            ax.plot(
                plot_df.index,
                plot_df[ticker],
                color=palette(idx % 10),
                linewidth=2.0,
                marker="o",
                markersize=3,
                label=ticker,
            )
            handles.append(Line2D([0], [0], color=palette(idx % 10), linewidth=2.0, label=ticker))
        ax.set_ylim(top_k + 0.25, 0.75)
        ax.set_yticks(range(1, top_k + 1))
        ax.set_title(METHOD_SHORT[method_slug], fontsize=11, weight="bold")
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.xaxis.set_major_locator(mdates.YearLocator(base=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if handles:
            ax.legend(handles=handles, frameon=False, loc="upper right", fontsize=8)
    axes[0].set_ylabel("Outgoing-strength rank")
    fig.suptitle("Top Leader Rank Changes Over Time", fontsize=14, weight="bold")
    fig.autofmt_xdate()
    finalize_figure(fig, output_path, top=0.86, bottom=0.12, left=0.07, right=0.98, wspace=0.14)


def plot_regime_split_cumulative(regime_series: pd.DataFrame, output_path: Path) -> None:
    if len(regime_series) == 0:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No regime-split series were available.", ha="center", va="center", fontsize=12)
        ax.set_axis_off()
        save_figure(fig, output_path)
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    legend_handles = []
    for ax, (regime_order, regime_label, regime_start, regime_end) in zip(
        axes,
        regime_series.loc[:, ["regime_order", "regime_label", "regime_start", "regime_end"]].drop_duplicates().sort_values("regime_order").itertuples(index=False, name=None),
    ):
        subset = regime_series.loc[regime_series["regime_order"] == regime_order].copy()
        for method_slug in METHOD_ORDER:
            method_subset = subset.loc[subset["series_slug"] == method_slug].sort_values("date")
            if len(method_subset) == 0:
                continue
            ax.plot(
                method_subset["date"],
                method_subset["cumulative_growth"],
                linewidth=2.0,
                color=METHOD_COLORS[method_slug],
                label=METHOD_SHORT[method_slug],
            )
        benchmark = subset.loc[subset["series_slug"] == "buyhold_rebalanced"].sort_values("date")
        if len(benchmark):
            ax.plot(
                benchmark["date"],
                benchmark["cumulative_growth"],
                linewidth=1.7,
                linestyle="--",
                color="#5B6770",
                label="BuyHold EW",
            )
        style_axis(ax, regime_label, ylabel="Cumulative Growth of $1")
        ax.text(0.02, 0.03, f"{regime_start} to {regime_end}", transform=ax.transAxes, fontsize=8.5, color=TEXT_MUTED)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        if not legend_handles:
            legend_handles = [
                Line2D([0], [0], color=METHOD_COLORS[slug], linewidth=2.0, label=METHOD_SHORT[slug])
                for slug in METHOD_ORDER
            ] + [Line2D([0], [0], color="#5B6770", linewidth=1.7, linestyle="--", label="BuyHold EW")]
    add_figure_legend(fig, legend_handles, bbox_to_anchor=(0.5, 0.94), ncol=4)
    fig.suptitle("Regime-Split Performance Panels", fontsize=14, weight="bold")
    finalize_figure(fig, output_path, top=0.88, bottom=0.10, left=0.07, right=0.98, wspace=0.12, hspace=0.22)


def write_readme(bundle_dirs: dict[str, Path], metadata: dict, files: dict[str, list[str]]) -> None:
    readme = bundle_dirs["notes"] / "README.md"
    lines = [
        "# Comparative Thesis Exhibits",
        "",
        "This bundle was generated from the matched 20-asset `gct` / `ngc` / `rnn` run family.",
        "",
        "## Metadata",
        "",
        f"- Generated at UTC: `{metadata['generated_at_utc']}`",
        f"- Comparable run family: `{metadata['fully_comparable']}`",
        f"- Persistent threshold: `{metadata['persistent_threshold']:.2f}`",
        "",
        "## Caveats",
        "",
        "- The recovered GCT run was rebuilt from preserved stage caches to avoid rerunning the long Granger job.",
        "- The recovered GCT export uses deterministic recovery-time cluster labels to bypass the notebook's OpenMP crash in the original GMM clustering step.",
        "- The recovered GCT award-analysis pass uses 400 bootstrap resamples and disables threshold/lag sweeps for speed. Core discovery, PCMCI, ETE, DTW, dynamic windows, trading, and export came from the preserved 20-asset cache family.",
        "- Dynamic snapshot network galleries are built from the matched `dynamic_window_edges` cache families for all three methods.",
        "- Neural dynamic edge pickles are loaded with a NumPy compatibility shim because they were serialized under an older module path layout.",
        "- The true persistent-edge portfolios in this bundle are reconstructed from the saved `delay1_bundle_test` pair details and validated against the official full-portfolio series.",
        "- Persistence-threshold frontier analysis was intentionally deferred; it is better framed as future work than rushed evidence at this stage.",
        "- `edge_bucket_metrics.csv` is still included as the in-run bucket proxy, but it is no longer the only persistent-portfolio evidence in the bundle.",
        "- Static network exhibits in this bundle are built from the exported final edge metadata, so they support strongest-edge, persistent-backbone, strongest-node, shared-edge, and cluster-flow views.",
        "",
        "## Files",
        "",
        f"- Tables: `{len(files['tables'])}`",
        f"- Figures: `{len(files['figures'])}`",
    ]
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    prefs_path = WORKING_DIR / "comparison_preferences.json"
    preferences = phase2.load_comparison_preferences(prefs_path)
    search_roots = collect_search_roots(preferences)
    catalog = phase2.build_run_catalog(ROOT, preferences=preferences)
    comparability = phase2.build_comparability_report(catalog, require_profile_match=preferences.get("require_profile_match", False))
    fully_comparable = phase2.run_family_is_comparable(catalog, require_profile_match=preferences.get("require_profile_match", False))

    bundle_root = EXPORTS_ROOT / f"comparative_exhibits_{utc_stamp()}"
    bundle_dirs = ensure_dirs(bundle_root)
    ticker_map = load_ticker_map()
    sector_table = load_sector_table()

    exhibit_plan = pd.read_csv(WORKING_DIR / "exhibit_plan_template.csv")
    coverage = phase2.build_exhibit_coverage(exhibit_plan, catalog)
    horse_race = phase2.prepare_primary_horse_race(catalog)
    within_run = phase2.prepare_within_run_benchmarks(catalog)
    ablation = phase2.prepare_ablation_comparison(catalog)
    dynamic_summary = phase2.prepare_dynamic_summary(catalog)
    persistent_summary = phase2.prepare_persistent_edge_summary(catalog, persistent_threshold=PERSISTENT_THRESHOLD)
    top_transmitter_freq = phase2.prepare_top_transmitter_frequency(catalog)
    primary_series = phase2.prepare_primary_series(catalog)
    persistent_feasibility = phase2.prepare_persistent_portfolio_feasibility(catalog)

    final_edges = phase2.collect_table(catalog, "final_edge_metadata.csv")
    snapshot_metrics = phase2.collect_table(catalog, "dynamic_snapshot_metrics.csv")
    snapshot_perf = phase2.collect_table(catalog, "dynamic_snapshot_performance.csv")
    conditional_perf = phase2.collect_table(catalog, "conditional_performance.csv")
    edge_bucket_metrics = phase2.collect_table(catalog, "edge_bucket_metrics.csv")
    leave_one_asset = phase2.collect_table(catalog, "leave_one_asset_table.csv")
    cost_sweep = phase2.collect_table(catalog, "cost_sweep_table.csv")

    strongest_edges = prepare_strongest_edges(catalog, ticker_map)
    strongest_nodes = prepare_strongest_source_nodes(catalog, ticker_map)
    snapshot_extremes = prepare_snapshot_extremes(catalog)
    persistent_proxy = prepare_persistent_portfolio_proxy(catalog)
    persistent_true, persistent_validation, persistent_true_series = prepare_true_persistent_portfolios(
        catalog,
        persistent_threshold=PERSISTENT_THRESHOLD,
    )
    leave_one_summary = prepare_leave_one_asset_summary(catalog, ticker_map)
    overlap_no_lag, overlap_no_lag_heatmap = prepare_cross_method_edge_overlap(catalog, include_lag=False)
    overlap_with_lag, overlap_with_lag_heatmap = prepare_cross_method_edge_overlap(catalog, include_lag=True)
    comparable_edges = prepare_comparable_edge_strengths(final_edges, ticker_map)
    comparable_strength_summary = prepare_comparable_strength_summary(comparable_edges)
    top_comparable_edges = prepare_top_comparable_edges(comparable_edges, top_n=12)
    sector_edges = prepare_sector_edge_frame(final_edges, sector_table, ticker_map)
    sector_assets, sector_universe_counts = prepare_sector_universe_table(final_edges, sector_table, ticker_map)
    cross_sector_summary = prepare_cross_sector_edge_summary(sector_edges, persistent_threshold=PERSISTENT_THRESHOLD)
    sector_flow = prepare_sector_flow_summary(sector_edges, persistent_only=False, persistent_threshold=PERSISTENT_THRESHOLD)
    persistent_sector_flow = prepare_sector_flow_summary(sector_edges, persistent_only=True, persistent_threshold=PERSISTENT_THRESHOLD)
    strongest_cross_sector = prepare_strongest_cross_sector_edges(sector_edges, top_n=12)
    network_nodes = prepare_network_node_table(final_edges, ticker_map)
    edge_consensus = prepare_edge_consensus_table(final_edges, ticker_map, min_support=2)
    cluster_flow = prepare_cluster_flow_summary(final_edges)
    buyhold_rebalanced = common_benchmark_series(catalog, "BuyHold_EqualWeight_Universe_Rebalanced")
    dynamic_cache_indices = {
        row["method_slug"]: build_dynamic_window_cache_index(row, search_roots)
        for _, row in catalog.iterrows()
    }
    dynamic_cache_inventory = ordered_method_frame(
        pd.concat(dynamic_cache_indices.values(), ignore_index=True) if len(dynamic_cache_indices) else pd.DataFrame()
    )
    dynamic_snapshot_milestones = prepare_dynamic_snapshot_milestones(snapshot_perf)
    dynamic_snapshot_extremes = prepare_dynamic_snapshot_extremes(snapshot_extremes)
    dynamic_cross_sector = prepare_dynamic_cross_sector_summary(catalog, dynamic_cache_indices, sector_table)
    underwater_drawdowns = prepare_underwater_drawdown_series(primary_series, buyhold_rebalanced=buyhold_rebalanced)
    monthly_returns = prepare_monthly_return_table(primary_series)
    lag_distribution = prepare_lag_distribution_summary(final_edges)
    rolling_leader_concentration = prepare_rolling_leader_concentration(dynamic_cache_indices, ticker_map)
    sector_pair_pnl = prepare_sector_pair_pnl_attribution(catalog, sector_table, ticker_map)
    consensus_unique_summary, consensus_unique_series = prepare_consensus_unique_portfolios(catalog, final_edges)
    bootstrap_primary_intervals = prepare_bootstrap_primary_intervals(phase2.collect_table(catalog, "bootstrap_summary.csv"))
    turnover_forward_scatter = prepare_turnover_forward_scatter(snapshot_perf)
    top_node_rank_changes = prepare_top_node_rank_changes(dynamic_cache_indices, ticker_map, top_k=5)
    regime_split_metrics, regime_split_series = prepare_regime_split_performance(primary_series, buyhold_rebalanced=buyhold_rebalanced)

    table_paths = {
        "run_catalog.csv": catalog,
        "comparability_report.csv": comparability,
        "exhibit_coverage.csv": coverage,
        "primary_horse_race.csv": horse_race,
        "within_run_benchmarks.csv": within_run,
        "ablation_comparison.csv": ablation,
        "dynamic_summary.csv": dynamic_summary,
        "persistent_edge_summary.csv": persistent_summary,
        "persistent_portfolio_proxy.csv": persistent_proxy,
        "persistent_portfolio_true.csv": persistent_true,
        "persistent_portfolio_reconstruction_validation.csv": persistent_validation,
        "persistent_portfolio_true_series_long.csv": persistent_true_series,
        "persistent_portfolio_feasibility.csv": persistent_feasibility,
        "top_transmitter_frequency.csv": top_transmitter_freq,
        "strongest_edges.csv": strongest_edges,
        "strongest_source_nodes.csv": strongest_nodes,
        "comparable_edge_strengths.csv": comparable_edges,
        "comparable_strength_summary.csv": comparable_strength_summary,
        "top_comparable_edges.csv": top_comparable_edges,
        "cross_method_edge_overlap_ignore_lag.csv": overlap_no_lag,
        "cross_method_edge_overlap_with_lag.csv": overlap_with_lag,
        "snapshot_extremes.csv": snapshot_extremes,
        "dynamic_snapshot_milestones.csv": dynamic_snapshot_milestones,
        "dynamic_snapshot_gallery_extremes.csv": dynamic_snapshot_extremes,
        "dynamic_window_cache_inventory.csv": dynamic_cache_inventory,
        "underwater_drawdown_series_long.csv": underwater_drawdowns,
        "monthly_return_table.csv": monthly_returns,
        "lag_distribution_summary.csv": lag_distribution,
        "rolling_leader_concentration.csv": rolling_leader_concentration,
        "sector_asset_map.csv": sector_assets,
        "sector_universe_counts.csv": sector_universe_counts,
        "cross_sector_edge_summary.csv": cross_sector_summary,
        "sector_flow_summary.csv": sector_flow,
        "persistent_sector_flow_summary.csv": persistent_sector_flow,
        "strongest_cross_sector_edges.csv": strongest_cross_sector,
        "dynamic_cross_sector_summary.csv": dynamic_cross_sector,
        "sector_pair_pnl_attribution.csv": sector_pair_pnl,
        "conditional_performance_comparison.csv": conditional_perf,
        "edge_bucket_metrics_comparison.csv": edge_bucket_metrics,
        "network_node_attributes.csv": network_nodes,
        "network_edge_consensus.csv": edge_consensus,
        "cluster_flow_summary.csv": cluster_flow,
        "consensus_unique_portfolio_summary.csv": consensus_unique_summary,
        "consensus_unique_portfolio_series_long.csv": consensus_unique_series,
        "bootstrap_primary_intervals.csv": bootstrap_primary_intervals,
        "turnover_forward_scatter.csv": turnover_forward_scatter,
        "top_node_rank_changes.csv": top_node_rank_changes,
        "regime_split_performance.csv": regime_split_metrics,
        "regime_split_series_long.csv": regime_split_series,
        "leave_one_asset_sensitivity.csv": leave_one_asset,
        "leave_one_asset_summary.csv": leave_one_summary,
        "cost_sweep_comparison.csv": cost_sweep,
        "primary_series_long.csv": primary_series,
    }
    for file_name, df in table_paths.items():
        save_csv(df, bundle_dirs["tables"] / file_name)

    plot_primary_cumulative_returns(primary_series, bundle_dirs["figures"] / "primary_methods_cumulative_returns.png", buyhold_rebalanced=buyhold_rebalanced)
    plot_underwater_drawdowns(underwater_drawdowns, bundle_dirs["figures"] / "underwater_drawdowns.png")
    plot_monthly_return_heatmaps(monthly_returns, bundle_dirs["figures"] / "monthly_return_heatmaps.png")
    plot_primary_metric_panels(horse_race, bundle_dirs["figures"] / "primary_methods_horse_race.png")
    plot_within_run_benchmark_metric(within_run, "ann_return", bundle_dirs["figures"] / "within_run_benchmark_ann_return.png", "Annualized Return", True)
    plot_within_run_benchmark_metric(within_run, "sharpe", bundle_dirs["figures"] / "within_run_benchmark_sharpe.png", "Sharpe", False)
    plot_stage_funnel(ablation, bundle_dirs["figures"] / "stage_funnel_comparison.png")
    plot_dynamic_metrics(snapshot_metrics, bundle_dirs["figures"] / "dynamic_stability_panels.png")
    plot_forward_ann_return(snapshot_perf, bundle_dirs["figures"] / "dynamic_forward_ann_return.png")
    plot_persistent_scatter(final_edges, bundle_dirs["figures"] / "persistent_strength_vs_appearance.png")
    plot_persistent_share(persistent_summary, bundle_dirs["figures"] / "persistent_share_by_method.png")
    plot_top_transmitters(top_transmitter_freq, bundle_dirs["figures"] / "top_transmitter_frequency.png")
    plot_heatmap(overlap_no_lag_heatmap, bundle_dirs["figures"] / "edge_overlap_heatmap_ignore_lag.png", "Cross-Method Edge Overlap (Ignore Lag)")
    plot_heatmap(overlap_with_lag_heatmap, bundle_dirs["figures"] / "edge_overlap_heatmap_with_lag.png", "Cross-Method Edge Overlap (With Lag)")
    plot_comparable_strength_scatter(
        comparable_edges,
        bundle_dirs["figures"] / "comparable_strength_scatter.png",
    )
    plot_top_comparable_edges(
        top_comparable_edges,
        bundle_dirs["figures"] / "top_comparable_edges.png",
        top_n=8,
    )
    plot_lag_distribution(lag_distribution, bundle_dirs["figures"] / "lag_distribution_by_method.png")
    plot_rolling_concentration(rolling_leader_concentration, bundle_dirs["figures"] / "rolling_leader_concentration.png")
    plot_cross_sector_share(cross_sector_summary, bundle_dirs["figures"] / "cross_sector_share_by_method.png")
    plot_sector_flow_heatmaps(
        sector_flow,
        bundle_dirs["figures"] / "sector_flow_heatmap_total_strength.png",
        value_col="total_strength",
        title="Sector-to-Sector Flow Heatmap (Total Strength)",
        annotate_as_int=False,
    )
    plot_sector_flow_heatmaps(
        sector_flow,
        bundle_dirs["figures"] / "sector_flow_heatmap_edge_count.png",
        value_col="edge_count",
        title="Sector-to-Sector Flow Heatmap (Edge Count)",
        annotate_as_int=True,
    )
    plot_sector_flow_supergraphs(
        sector_flow,
        sector_universe_counts,
        bundle_dirs["figures"] / "network_sector_flow.png",
        top_n=12,
    )
    plot_strongest_cross_sector_edges(
        strongest_cross_sector,
        bundle_dirs["figures"] / "strongest_cross_sector_edges.png",
        top_n=8,
    )
    plot_dynamic_cross_sector_share(
        dynamic_cross_sector,
        bundle_dirs["figures"] / "dynamic_cross_sector_share.png",
    )
    plot_sector_pair_pnl_heatmap(sector_pair_pnl, bundle_dirs["figures"] / "sector_pair_pnl_heatmap.png")
    plot_strongest_nodes(strongest_nodes, bundle_dirs["figures"] / "strongest_source_nodes.png")
    plot_persistent_proxy(persistent_proxy, bundle_dirs["figures"] / "persistent_edge_proxy_vs_full.png")
    plot_true_persistent_metric_panels(persistent_true, bundle_dirs["figures"] / "persistent_edge_true_horse_race.png")
    plot_true_persistent_cumulative(
        persistent_true_series,
        bundle_dirs["figures"] / "persistent_edge_true_cumulative_returns.png",
        buyhold_rebalanced=buyhold_rebalanced,
    )
    plot_true_persistent_vs_full(
        persistent_true_series,
        bundle_dirs["figures"] / "persistent_edge_true_vs_full.png",
    )
    plot_consensus_unique_cumulative(
        consensus_unique_series,
        bundle_dirs["figures"] / "consensus_unique_edge_cumulative.png",
    )
    plot_cost_sweep(cost_sweep, bundle_dirs["figures"] / "cost_sweep_comparison.png")
    plot_leave_one_asset_box(leave_one_asset, bundle_dirs["figures"] / "leave_one_asset_sensitivity.png")
    plot_bootstrap_intervals(
        bootstrap_primary_intervals,
        bundle_dirs["figures"] / "bootstrap_uncertainty_intervals.png",
    )
    plot_turnover_vs_forward_return(
        turnover_forward_scatter,
        bundle_dirs["figures"] / "turnover_vs_forward_return.png",
    )
    plot_top_node_rank_changes(
        top_node_rank_changes,
        bundle_dirs["figures"] / "top_node_rank_change.png",
        top_k=5,
    )
    plot_regime_split_cumulative(
        regime_split_series,
        bundle_dirs["figures"] / "regime_split_panels.png",
    )
    network_positions = build_common_network_positions(network_nodes)
    plot_method_network_panels(
        final_edges,
        network_nodes,
        network_positions,
        bundle_dirs["figures"] / "network_final_top_edges.png",
        mode="final_top",
        title="Top-Strength Final Networks by Method",
        top_n=30,
    )
    plot_method_network_panels(
        final_edges,
        network_nodes,
        network_positions,
        bundle_dirs["figures"] / "network_persistent_backbones.png",
        mode="persistent_all",
        title="Persistent Backbone Networks by Method",
        top_n=24,
    )
    plot_method_network_panels(
        final_edges,
        network_nodes,
        network_positions,
        bundle_dirs["figures"] / "network_top_transmitter_ego.png",
        mode="ego_top",
        title="Strongest-Relationship Leader Networks by Method",
        top_n=18,
    )
    plot_consensus_network(
        edge_consensus,
        network_nodes,
        network_positions,
        bundle_dirs["figures"] / "network_shared_edge_consensus.png",
    )
    plot_cluster_flow_networks(cluster_flow, bundle_dirs["figures"] / "network_cluster_flow.png")
    plot_dynamic_snapshot_gallery(
        dynamic_snapshot_milestones,
        dynamic_cache_indices,
        network_nodes,
        network_positions,
        bundle_dirs["figures"] / "network_dynamic_snapshot_milestones.png",
        title="Dynamic Snapshot Network Milestones",
        top_n=24,
    )
    plot_dynamic_snapshot_gallery(
        dynamic_snapshot_extremes,
        dynamic_cache_indices,
        network_nodes,
        network_positions,
        bundle_dirs["figures"] / "network_dynamic_snapshot_extremes.png",
        title="Dynamic Snapshot Network Extremes",
        top_n=24,
    )

    bundle_summary = {
        "generated_at_utc": pd.Timestamp.utcnow().isoformat(),
        "root": str(bundle_root),
        "fully_comparable": bool(fully_comparable),
        "persistent_threshold": PERSISTENT_THRESHOLD,
        "sector_mapping_source": "dataset sector column when present; otherwise broad SIC-derived sector family",
        "run_roots": {
            row["method_slug"]: str(row["resolved_run_dir"])
            for _, row in catalog.iterrows()
        },
        "gct_recovery_summary_path": str(ROOT / "thesis_results_planning" / "recovery" / "gct_recovery_summary.json"),
    }
    (bundle_dirs["notes"] / "bundle_summary.json").write_text(json.dumps(bundle_summary, indent=2, sort_keys=True), encoding="utf-8")
    latest_path = EXPORTS_ROOT / "latest_bundle.json"
    latest_path.write_text(json.dumps({"bundle_root": str(bundle_root)}, indent=2, sort_keys=True), encoding="utf-8")

    figure_files = sorted(path.name for path in bundle_dirs["figures"].glob("*.png"))
    table_files = sorted(path.name for path in bundle_dirs["tables"].glob("*.csv"))
    write_readme(bundle_dirs, bundle_summary, {"tables": table_files, "figures": figure_files})

    print("Exhibit bundle created:", bundle_root)
    print("Comparable family:", fully_comparable)
    print("Tables:", len(table_files))
    print("Figures:", len(figure_files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
