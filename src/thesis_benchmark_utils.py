from __future__ import annotations

import inspect
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal
from scipy.stats import t as t_dist


def _normalize_asset_index(asset_ids) -> pd.Index:
    return pd.Index(pd.Series(asset_ids).dropna().astype(int).unique(), name="PERMNO")


def build_asset_cluster_map(vol_feats: pd.DataFrame,
                            permno_col: str = "PERMNO",
                            cluster_col: str = "vol_cluster") -> pd.Series:
    if permno_col not in vol_feats.columns or cluster_col not in vol_feats.columns:
        return pd.Series(dtype=object, name=cluster_col)

    out = vol_feats.loc[:, [permno_col, cluster_col]].dropna().copy()
    if out.empty:
        return pd.Series(dtype=object, name=cluster_col)

    out[permno_col] = out[permno_col].astype(int)
    out = out.drop_duplicates(subset=[permno_col]).set_index(permno_col)[cluster_col]
    out.name = cluster_col
    return out


def build_equal_weight_buy_hold(df: pd.DataFrame,
                                asset_ids,
                                ret_col: str = "ret_combined",
                                series_name: str = "BuyHold_EqualWeight") -> pd.Series:
    asset_index = _normalize_asset_index(asset_ids)
    if len(asset_index) == 0:
        return pd.Series(dtype=float, name=series_name)

    asset_panel = (
        df.loc[df["PERMNO"].isin(asset_index), ["date", "PERMNO", ret_col]]
          .drop_duplicates(subset=["date", "PERMNO"])
          .pivot(index="date", columns="PERMNO", values=ret_col)
          .reindex(columns=asset_index)
          .sort_index()
    )
    out = asset_panel.mean(axis=1).dropna()
    out.name = series_name
    return out


def build_static_equal_weight_buy_hold(df: pd.DataFrame,
                                       asset_ids,
                                       ret_col: str = "ret_combined",
                                       series_name: str = "BuyHold_EqualWeight_Static") -> pd.Series:
    asset_index = _normalize_asset_index(asset_ids)
    if len(asset_index) == 0:
        return pd.Series(dtype=float, name=series_name)

    asset_panel = (
        df.loc[df["PERMNO"].isin(asset_index), ["date", "PERMNO", ret_col]]
          .drop_duplicates(subset=["date", "PERMNO"])
          .pivot(index="date", columns="PERMNO", values=ret_col)
          .reindex(columns=asset_index)
          .sort_index()
    )
    asset_panel = asset_panel.dropna(how="any")
    if asset_panel.empty:
        return pd.Series(dtype=float, name=series_name)

    asset_wealth = (1.0 + asset_panel).cumprod()
    portfolio_wealth = asset_wealth.mean(axis=1)
    out = portfolio_wealth.pct_change()
    if len(out):
        out.iloc[0] = float(portfolio_wealth.iloc[0] - 1.0)
    out = out.dropna()
    out.name = series_name
    return out


def build_market_proxy_series(df: pd.DataFrame,
                              ret_col: str = "ret_combined",
                              asset_ids=None,
                              series_name: str = "CAPM_Market_Proxy_AllAssets") -> pd.Series:
    if asset_ids is None:
        asset_ids = df["PERMNO"].dropna().astype(int).unique()
    return build_equal_weight_buy_hold(
        df,
        asset_ids,
        ret_col=ret_col,
        series_name=series_name,
    )


def build_cluster_matched_buy_hold(df: pd.DataFrame,
                                   asset_cluster_map: pd.Series,
                                   target_asset_ids,
                                   ret_col: str = "ret_combined",
                                   series_name: str = "BuyHold_VolClusterMatched") -> pd.Series:
    if asset_cluster_map is None or len(asset_cluster_map) == 0:
        return pd.Series(dtype=float, name=series_name)

    cluster_map = pd.Series(asset_cluster_map).dropna().copy()
    if cluster_map.empty:
        return pd.Series(dtype=float, name=series_name)

    cluster_map.index = cluster_map.index.astype(int)
    target_index = _normalize_asset_index(target_asset_ids)
    matched_clusters = cluster_map.reindex(target_index).dropna()
    if matched_clusters.empty:
        return pd.Series(dtype=float, name=series_name)

    cluster_weights = matched_clusters.value_counts(normalize=True, sort=False)
    cluster_series = {}
    for cluster_name, weight in cluster_weights.items():
        cluster_assets = cluster_map.index[cluster_map == cluster_name]
        cluster_ret = build_equal_weight_buy_hold(
            df,
            cluster_assets,
            ret_col=ret_col,
            series_name=str(cluster_name),
        )
        if len(cluster_ret):
            cluster_series[cluster_name] = cluster_ret

    if not cluster_series:
        return pd.Series(dtype=float, name=series_name)

    cluster_frame = pd.concat(cluster_series, axis=1).dropna(how="any")
    if cluster_frame.empty:
        return pd.Series(dtype=float, name=series_name)

    available_weights = cluster_weights.reindex(cluster_frame.columns).dropna().astype(float)
    available_weights = available_weights / available_weights.sum()
    out = cluster_frame.mul(available_weights, axis=1).sum(axis=1)
    out.name = series_name
    return out


def compute_correlation_test(series_x, series_y) -> dict:
    aligned = pd.concat(
        [
            pd.Series(series_x, dtype=float, name="x"),
            pd.Series(series_y, dtype=float, name="y"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    n_obs = int(len(aligned))
    out = {
        "corr_n_obs": n_obs,
        "corr": np.nan,
        "corr_t": np.nan,
        "corr_p": np.nan,
    }
    if n_obs < 3:
        return out

    corr = float(aligned["x"].corr(aligned["y"]))
    out["corr"] = corr
    if not np.isfinite(corr):
        return out

    if abs(corr) >= 1.0:
        out["corr_t"] = np.sign(corr) * np.inf
        out["corr_p"] = 0.0
        return out

    denom = max(1e-12, 1.0 - corr ** 2)
    t_stat = corr * np.sqrt((n_obs - 2) / denom)
    out["corr_t"] = float(t_stat)
    out["corr_p"] = float(2.0 * t_dist.sf(abs(t_stat), df=n_obs - 2))
    return out


def compute_capm_diagnostics(strategy_ret,
                             market_ret,
                             rf_ret=None,
                             freq: int = 252,
                             label: str | None = None) -> dict:
    strategy = pd.Series(strategy_ret, dtype=float, name="strategy")
    market = pd.Series(market_ret, dtype=float, name="market")

    if rf_ret is None:
        rf = pd.Series(0.0, index=strategy.index.union(market.index), name="rf")
    else:
        rf = pd.Series(rf_ret, dtype=float, name="rf")

    aligned = pd.concat([strategy, market, rf], axis=1, join="inner").dropna()
    out = {
        "label": label,
        "n_obs": int(len(aligned)),
        "alpha_daily": np.nan,
        "alpha_ann": np.nan,
        "alpha_t": np.nan,
        "alpha_p": np.nan,
        "beta": np.nan,
        "beta_t": np.nan,
        "beta_p": np.nan,
        "r_squared": np.nan,
    }
    out.update(compute_correlation_test(aligned["strategy"], aligned["market"]))

    if len(aligned) < 3:
        return out

    y = (aligned["strategy"] - aligned["rf"]).to_numpy(dtype=float)
    x = (aligned["market"] - aligned["rf"]).to_numpy(dtype=float)

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return out

    x_var = float(np.var(x, ddof=1))
    y_var = float(np.var(y, ddof=1))
    if x_var <= 0 or y_var <= 0:
        return out

    X = np.column_stack([np.ones(len(x)), x])
    beta_hat, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta_hat

    n_obs = len(y)
    dof = n_obs - X.shape[1]
    if dof <= 0:
        return out

    sse = float(resid @ resid)
    y_centered = y - y.mean()
    sst = float(y_centered @ y_centered)
    sigma2 = sse / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))

    alpha_daily = float(beta_hat[0])
    beta = float(beta_hat[1])
    alpha_t = float(alpha_daily / se[0]) if se[0] > 0 else np.nan
    beta_t = float(beta / se[1]) if se[1] > 0 else np.nan

    out.update(
        {
            "alpha_daily": alpha_daily,
            "alpha_ann": float(alpha_daily * freq),
            "alpha_t": alpha_t,
            "alpha_p": float(2.0 * t_dist.sf(abs(alpha_t), df=dof)) if np.isfinite(alpha_t) else np.nan,
            "beta": beta,
            "beta_t": beta_t,
            "beta_p": float(2.0 * t_dist.sf(abs(beta_t), df=dof)) if np.isfinite(beta_t) else np.nan,
            "r_squared": float(1.0 - sse / sst) if sst > 0 else np.nan,
        }
    )
    return out


def summarize_capm_table(series_map: dict,
                         market_ret,
                         rf_ret=None,
                         freq: int = 252) -> pd.DataFrame:
    rows = []
    for label, series in series_map.items():
        rows.append(
            compute_capm_diagnostics(
                strategy_ret=series,
                market_ret=market_ret,
                rf_ret=rf_ret,
                freq=freq,
                label=label,
            )
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "label",
                "n_obs",
                "corr_n_obs",
                "corr",
                "corr_t",
                "corr_p",
                "alpha_daily",
                "alpha_ann",
                "alpha_t",
                "alpha_p",
                "beta",
                "beta_t",
                "beta_p",
                "r_squared",
            ]
        )

    return pd.DataFrame(rows)


def _pair_return_dict_to_matrix(pair_returns) -> pd.DataFrame:
    if isinstance(pair_returns, pd.DataFrame):
        return pair_returns.sort_index().copy()

    if not isinstance(pair_returns, dict) or len(pair_returns) == 0:
        return pd.DataFrame()

    columns = {}
    for key, series in pair_returns.items():
        if isinstance(series, pd.DataFrame):
            raise TypeError("pair return values must be pandas Series, not DataFrames.")
        if isinstance(key, tuple) and len(key) == 2:
            label = f"{int(key[0])}->{int(key[1])}"
        else:
            label = str(key)
        series = pd.Series(series, dtype=float).sort_index().copy()
        series.name = label
        columns[label] = series

    return pd.concat(columns, axis=1).sort_index()


def estimate_markowitz_weights(train_returns: pd.DataFrame,
                               long_only: bool = True,
                               shrinkage: float = 0.25,
                               ridge: float = 1e-6,
                               weight_cap: float | None = None) -> pd.Series:
    if train_returns.empty:
        raise ValueError("train_returns is empty; cannot estimate Markowitz weights.")

    mu = train_returns.mean(skipna=True)
    cov = train_returns.cov(min_periods=max(3, int(np.floor(len(train_returns) / 4))))

    valid_mask = mu.notna() & cov.notna().all(axis=0) & cov.notna().all(axis=1)
    valid_cols = mu.index[valid_mask].tolist()
    if len(valid_cols) == 0:
        raise ValueError("No valid assets remain after filtering the Markowitz train matrix.")

    mu = mu.loc[valid_cols].to_numpy(dtype=float)
    cov = cov.loc[valid_cols, valid_cols].to_numpy(dtype=float)

    diag = np.diag(np.diag(cov))
    shrinkage = float(min(max(shrinkage, 0.0), 1.0))
    cov_shrunk = (1.0 - shrinkage) * cov + shrinkage * diag
    cov_shrunk = cov_shrunk + float(ridge) * np.eye(len(valid_cols))

    raw = np.linalg.solve(cov_shrunk, mu)
    weights = pd.Series(raw, index=valid_cols, dtype=float)

    if long_only:
        weights = weights.clip(lower=0.0)

    if weight_cap is not None:
        weights = weights.clip(upper=float(weight_cap))

    total = float(weights.sum())
    if not np.isfinite(total) or abs(total) <= 1e-12:
        weights = pd.Series(1.0 / len(valid_cols), index=valid_cols, dtype=float)
    else:
        weights = weights / total

    return weights


def build_markowitz_portfolios(pair_returns_after_cost,
                               pair_returns_before_cost,
                               train_start=None,
                               train_end=None,
                               long_only: bool = True,
                               shrinkage: float = 0.25,
                               ridge: float = 1e-6,
                               min_train_obs: int = 60,
                               weight_cap: float | None = None) -> dict:
    mat_after = _pair_return_dict_to_matrix(pair_returns_after_cost)
    mat_before = _pair_return_dict_to_matrix(pair_returns_before_cost)
    if mat_after.empty or mat_before.empty:
        raise ValueError("Need non-empty pair return maps to build Markowitz portfolios.")

    common_cols = [col for col in mat_after.columns if col in mat_before.columns]
    if len(common_cols) == 0:
        raise ValueError("Before/after-cost pair return matrices have no common strategy columns.")

    mat_after = mat_after.loc[:, common_cols].copy()
    mat_before = mat_before.loc[:, common_cols].copy()

    train_after = mat_after.copy()
    if train_start is not None:
        train_after = train_after.loc[train_after.index >= pd.Timestamp(train_start)]
    if train_end is not None:
        train_after = train_after.loc[train_after.index <= pd.Timestamp(train_end)]

    sufficient_obs = train_after.notna().sum(axis=0) >= int(min_train_obs)
    sufficient_var = train_after.std(axis=0, ddof=1).fillna(0.0) > 0
    keep_cols = train_after.columns[sufficient_obs & sufficient_var].tolist()
    if len(keep_cols) == 0:
        raise ValueError("No strategies have enough train observations for Markowitz weighting.")

    train_after = train_after.loc[:, keep_cols]
    weights = estimate_markowitz_weights(
        train_after,
        long_only=long_only,
        shrinkage=shrinkage,
        ridge=ridge,
        weight_cap=weight_cap,
    )

    active_cols = weights.index.tolist()
    eval_after = mat_after.loc[:, active_cols].dropna(how="any")
    eval_before = mat_before.loc[:, active_cols].dropna(how="any")
    eval_index = eval_after.index.intersection(eval_before.index)
    if len(eval_index) == 0:
        raise ValueError("No overlapping evaluation dates for the Markowitz portfolio series.")

    eval_after = eval_after.loc[eval_index]
    eval_before = eval_before.loc[eval_index]
    aligned_weights = weights.reindex(active_cols).fillna(0.0)

    portfolio_after = eval_after.mul(aligned_weights, axis=1).sum(axis=1)
    portfolio_before = eval_before.mul(aligned_weights, axis=1).sum(axis=1)
    portfolio_after.name = "Markowitz_Portfolio_AfterCost"
    portfolio_before.name = "Markowitz_Portfolio_BeforeCost"

    return {
        "portfolio_after_cost": portfolio_after,
        "portfolio_before_cost": portfolio_before,
        "weights": aligned_weights.sort_values(ascending=False),
        "train_columns": active_cols,
        "train_obs_per_column": train_after.notna().sum(axis=0).reindex(active_cols),
    }


def generate_random_edge_trials(reference_edges_df: pd.DataFrame,
                                asset_ids,
                                lag_col: str = "best_lag",
                                n_trials: int = 25,
                                seed: int = 42,
                                exclude_reference_edges: bool = True) -> dict[int, pd.DataFrame]:
    if n_trials <= 0:
        raise ValueError("n_trials must be positive.")

    ref = reference_edges_df.loc[:, ["X_permno", "Y_permno", lag_col]].dropna().copy()
    if ref.empty:
        raise ValueError("reference_edges_df must contain at least one valid edge.")

    ref["X_permno"] = ref["X_permno"].astype(int)
    ref["Y_permno"] = ref["Y_permno"].astype(int)
    ref[lag_col] = ref[lag_col].astype(int)

    asset_index = _normalize_asset_index(asset_ids)
    all_pairs = pd.DataFrame(
        list(itertools.permutations(asset_index.to_list(), 2)),
        columns=["X_permno", "Y_permno"],
    )
    if all_pairs.empty:
        raise ValueError("Need at least two distinct assets to sample random directed pairs.")

    pool = all_pairs.copy()
    if exclude_reference_edges:
        ref_pairs = set(zip(ref["X_permno"], ref["Y_permno"]))
        pool = pool.loc[
            ~pool.apply(lambda row: (int(row["X_permno"]), int(row["Y_permno"])) in ref_pairs, axis=1)
        ].reset_index(drop=True)
        if len(pool) < len(ref):
            pool = all_pairs.copy()

    if len(pool) < len(ref):
        raise ValueError("Not enough directed pairs available to match the reference edge count.")

    lag_values = ref[lag_col].to_numpy(dtype=int)
    rng = np.random.default_rng(seed)
    out = {}

    for trial_id in range(int(n_trials)):
        chosen = rng.choice(len(pool), size=len(ref), replace=False)
        trial_edges = pool.iloc[chosen].reset_index(drop=True).copy()
        if len(lag_values) == len(trial_edges):
            trial_edges["best_lag"] = rng.permutation(lag_values)
        else:
            trial_edges["best_lag"] = rng.choice(lag_values, size=len(trial_edges), replace=True)
        trial_edges["trial_id"] = int(trial_id)
        out[int(trial_id)] = trial_edges

    return out


def _get_pair_returns_from_panel(df: pd.DataFrame,
                                 permno_x: int,
                                 permno_y: int,
                                 ret_col: str = "ret_combined") -> pd.DataFrame:
    x = (
        df.loc[df["PERMNO"] == int(permno_x), ["date", ret_col]]
          .rename(columns={ret_col: "X"})
          .drop_duplicates(subset=["date"])
          .sort_values("date")
    )
    y = (
        df.loc[df["PERMNO"] == int(permno_y), ["date", ret_col]]
          .rename(columns={ret_col: "Y"})
          .drop_duplicates(subset=["date"])
          .sort_values("date")
    )
    pair = x.merge(y, on="date", how="inner").dropna().set_index("date").sort_index()
    return pair


def coerce_edges_for_trading(edges_df: pd.DataFrame,
                             lag_col_candidates=("best_lag", "dtwknn_best_lag", "gct_best_lag", "ngc_best_lag", "rnn_best_lag")) -> pd.DataFrame:
    if edges_df is None:
        raise ValueError("edges_df must be provided.")

    if len(edges_df) == 0:
        return pd.DataFrame(columns=["X_permno", "Y_permno", "best_lag"])

    out = edges_df.copy()
    if "X_permno" not in out.columns or "Y_permno" not in out.columns:
        raise ValueError("edges_df must contain X_permno and Y_permno columns.")

    lag_col = None
    for candidate in lag_col_candidates:
        if candidate in out.columns:
            lag_col = candidate
            break

    if lag_col is None:
        raise ValueError(
            f"Could not find a lag column in edges_df. Looked for: {list(lag_col_candidates)}"
        )

    out["X_permno"] = out["X_permno"].astype(int)
    out["Y_permno"] = out["Y_permno"].astype(int)
    out["best_lag"] = out[lag_col].astype(int)
    return out


def build_reverse_edge_table(edges_df: pd.DataFrame) -> pd.DataFrame:
    out = coerce_edges_for_trading(edges_df).copy()
    out = out.rename(columns={"X_permno": "Y_permno", "Y_permno": "X_permno"})
    out = out.loc[:, [col for col in out.columns if col in edges_df.columns or col == "best_lag"]]
    return out


def build_lagged_crosscorr_edges(train_df: pd.DataFrame,
                                 asset_ids,
                                 lag_min: int,
                                 lag_max: int,
                                 target_edge_count: int,
                                 ret_col: str = "ret_combined",
                                 min_obs: int = 20) -> pd.DataFrame:
    asset_index = _normalize_asset_index(asset_ids)
    if len(asset_index) < 2 or int(target_edge_count) <= 0:
        return pd.DataFrame(
            columns=["X_permno", "Y_permno", "best_lag", "corr", "corr_abs", "corr_n_obs"]
        )

    panel = (
        train_df.loc[train_df["PERMNO"].isin(asset_index), ["date", "PERMNO", ret_col]]
        .drop_duplicates(subset=["date", "PERMNO"])
        .pivot(index="date", columns="PERMNO", values=ret_col)
        .reindex(columns=asset_index)
        .sort_index()
    )
    if panel.empty:
        return pd.DataFrame(
            columns=["X_permno", "Y_permno", "best_lag", "corr", "corr_abs", "corr_n_obs"]
        )

    rows = []
    for x_permno, y_permno in itertools.permutations(asset_index.to_list(), 2):
        x_series = panel[int(x_permno)]
        y_series = panel[int(y_permno)]
        best = None
        for lag in range(int(lag_min), int(lag_max) + 1):
            aligned = pd.concat(
                [
                    x_series.shift(int(lag)).rename("x_lag"),
                    y_series.rename("y"),
                ],
                axis=1,
                join="inner",
            ).dropna()
            if len(aligned) < int(min_obs):
                continue

            corr = float(aligned["x_lag"].corr(aligned["y"]))
            if not np.isfinite(corr):
                continue

            candidate = {
                "X_permno": int(x_permno),
                "Y_permno": int(y_permno),
                "best_lag": int(lag),
                "corr": corr,
                "corr_abs": abs(corr),
                "corr_n_obs": int(len(aligned)),
            }
            if best is None:
                best = candidate
            elif candidate["corr_abs"] > best["corr_abs"]:
                best = candidate
            elif candidate["corr_abs"] == best["corr_abs"] and candidate["corr_n_obs"] > best["corr_n_obs"]:
                best = candidate

        if best is not None:
            rows.append(best)

    if not rows:
        return pd.DataFrame(
            columns=["X_permno", "Y_permno", "best_lag", "corr", "corr_abs", "corr_n_obs"]
        )

    out = (
        pd.DataFrame(rows)
        .sort_values(["corr_abs", "corr_n_obs", "X_permno", "Y_permno"], ascending=[False, False, True, True])
        .head(int(target_edge_count))
        .reset_index(drop=True)
    )
    return out


def summarize_edge_overlap(reference_edges_df: pd.DataFrame,
                           comparison_edges_df: pd.DataFrame,
                           include_lag: bool = False,
                           reference_label: str = "reference",
                           comparison_label: str = "comparison") -> pd.DataFrame:
    ref = coerce_edges_for_trading(reference_edges_df)
    cmp_df = coerce_edges_for_trading(comparison_edges_df)
    key_cols = ["X_permno", "Y_permno", "best_lag"] if include_lag else ["X_permno", "Y_permno"]

    ref_set = set(map(tuple, ref.loc[:, key_cols].drop_duplicates().to_numpy())) if len(ref) else set()
    cmp_set = set(map(tuple, cmp_df.loc[:, key_cols].drop_duplicates().to_numpy())) if len(cmp_df) else set()

    union = ref_set.union(cmp_set)
    intersection = ref_set.intersection(cmp_set)
    return pd.DataFrame(
        [
            {
                "reference_label": reference_label,
                "comparison_label": comparison_label,
                "reference_edges": int(len(ref_set)),
                "comparison_edges": int(len(cmp_set)),
                "overlap_edges": int(len(intersection)),
                "overlap_share_reference": float(len(intersection) / len(ref_set)) if len(ref_set) else np.nan,
                "overlap_share_comparison": float(len(intersection) / len(cmp_set)) if len(cmp_set) else np.nan,
                "jaccard_overlap": float(len(intersection) / len(union)) if len(union) else np.nan,
                "include_lag": bool(include_lag),
            }
        ]
    )


def _call_pair_builder(pair_builder, **kwargs):
    sig = inspect.signature(pair_builder)
    accepted = {name: value for name, value in kwargs.items() if name in sig.parameters}
    return pair_builder(**accepted)


def compute_equal_weight_portfolio_diagnostics(pair_details: dict) -> dict:
    if not pair_details:
        return {
            "turnover": pd.Series(dtype=float, name="portfolio_turnover"),
            "active_edges": pd.Series(dtype=float, name="portfolio_active_edges"),
        }

    turnover_cols = {}
    active_cols = {}
    for key, detail in pair_details.items():
        if detail is None or len(detail) == 0:
            continue
        if isinstance(key, tuple) and len(key) == 2:
            label = f"{int(key[0])}->{int(key[1])}"
        else:
            label = str(key)

        turnover_cols[label] = pd.Series(detail["turnover_units"], dtype=float).sort_index()
        active_cols[label] = (pd.Series(detail["position_held"], dtype=float).abs() > 0).astype(float).sort_index()

    if not turnover_cols:
        return {
            "turnover": pd.Series(dtype=float, name="portfolio_turnover"),
            "active_edges": pd.Series(dtype=float, name="portfolio_active_edges"),
        }

    turnover_mat = pd.concat(turnover_cols, axis=1).sort_index()
    active_mat = pd.concat(active_cols, axis=1).sort_index()
    turnover = turnover_mat.mean(axis=1, skipna=True)
    active_edges = active_mat.sum(axis=1, skipna=True)
    turnover.name = "portfolio_turnover"
    active_edges.name = "portfolio_active_edges"
    return {"turnover": turnover, "active_edges": active_edges}


def compute_weighted_portfolio_diagnostics(pair_details: dict,
                                           weights: pd.Series) -> dict:
    if not pair_details or weights is None or len(weights) == 0:
        return {
            "turnover": pd.Series(dtype=float, name="portfolio_turnover"),
            "active_edges": pd.Series(dtype=float, name="portfolio_active_edges"),
        }

    turnover_cols = {}
    active_cols = {}
    for key, detail in pair_details.items():
        if detail is None or len(detail) == 0:
            continue
        if isinstance(key, tuple) and len(key) == 2:
            label = f"{int(key[0])}->{int(key[1])}"
        else:
            label = str(key)
        if label not in weights.index:
            continue

        turnover_cols[label] = pd.Series(detail["turnover_units"], dtype=float).sort_index()
        active_cols[label] = (pd.Series(detail["position_held"], dtype=float).abs() > 0).astype(float).sort_index()

    if not turnover_cols:
        return {
            "turnover": pd.Series(dtype=float, name="portfolio_turnover"),
            "active_edges": pd.Series(dtype=float, name="portfolio_active_edges"),
        }

    turnover_mat = pd.concat(turnover_cols, axis=1).sort_index()
    active_mat = pd.concat(active_cols, axis=1).sort_index()
    aligned_weights = pd.Series(weights, dtype=float).reindex(turnover_mat.columns).fillna(0.0)
    if aligned_weights.abs().sum() <= 1e-12:
        return compute_equal_weight_portfolio_diagnostics(pair_details)

    weight_frame = pd.DataFrame(
        np.tile(aligned_weights.to_numpy(dtype=float), (len(turnover_mat), 1)),
        index=turnover_mat.index,
        columns=turnover_mat.columns,
    )
    weight_frame = weight_frame.where(turnover_mat.notna())
    row_weight_sum = weight_frame.sum(axis=1).replace(0.0, np.nan)
    norm_weight_frame = weight_frame.div(row_weight_sum, axis=0)

    turnover = turnover_mat.fillna(0.0).mul(norm_weight_frame, axis=1).sum(axis=1)
    active_edges = active_mat.fillna(0.0).mul((aligned_weights > 0).astype(float), axis=1).sum(axis=1)
    turnover.name = "portfolio_turnover"
    active_edges.name = "portfolio_active_edges"
    return {"turnover": turnover, "active_edges": active_edges}


def build_strategy_bundle_from_edges(df: pd.DataFrame,
                                     edges_df: pd.DataFrame,
                                     pair_builder,
                                     train_df: pd.DataFrame | None = None,
                                     ret_col: str = "ret_combined",
                                     signal_mode: str = "leader_sign",
                                     signal_threshold_quantile: float = 0.0,
                                     execution_delay: int = 0,
                                     use_short: bool = True,
                                     half_spread_bps: float = 0.0,
                                     commission_bps: float = 0.0,
                                     slippage_bps: float = 0.0,
                                     signal_config: dict | None = None,
                                     benchmark_universe_permnos=None,
                                     asset_cluster_map: pd.Series | None = None,
                                     include_benchmarks: bool = True,
                                     portfolio_label: str = "Strategy") -> dict:
    signal_config = {} if signal_config is None else dict(signal_config)
    edges = coerce_edges_for_trading(edges_df).copy()

    pair_returns_after_cost = {}
    pair_returns_before_cost = {}
    pair_details = {}
    edge_rows = []

    for row in edges.itertuples(index=False):
        x_permno = int(row.X_permno)
        y_permno = int(row.Y_permno)
        lag = int(row.best_lag)
        label = f"{x_permno}->{y_permno}"

        detail = _call_pair_builder(
            pair_builder,
            df=df,
            permno_x=x_permno,
            permno_y=y_permno,
            lag=lag,
            train_df=train_df,
            ret_col=ret_col,
            signal_mode=signal_mode,
            signal_threshold_quantile=signal_threshold_quantile,
            execution_delay=execution_delay,
            use_short=use_short,
            half_spread_bps=half_spread_bps,
            commission_bps=commission_bps,
            slippage_bps=slippage_bps,
            signal_config=signal_config,
        )
        if detail is None or len(detail) == 0:
            continue

        pair_returns_after_cost[(x_permno, y_permno)] = pd.Series(detail["ret_strategy"], dtype=float).rename(label)
        pair_returns_before_cost[(x_permno, y_permno)] = pd.Series(detail["ret_strategy_gross"], dtype=float).rename(label)
        pair_details[(x_permno, y_permno)] = detail.copy()
        edge_rows.append({"X_permno": x_permno, "Y_permno": y_permno, "best_lag": lag, "edge_label": label})

    if not pair_returns_after_cost:
        raise ValueError("No usable pair strategy returns were produced from the provided edge set.")

    strat_mat_after = _pair_return_dict_to_matrix(pair_returns_after_cost).dropna(how="all")
    strat_mat_before = _pair_return_dict_to_matrix(pair_returns_before_cost).dropna(how="all")
    if strat_mat_after.empty or strat_mat_before.empty:
        raise ValueError("Strategy return matrices are empty after building the edge bundle.")

    portfolio_after_cost = strat_mat_after.mean(axis=1)
    portfolio_before_cost = strat_mat_before.mean(axis=1)
    portfolio_after_cost.name = f"{portfolio_label}_AfterCost"
    portfolio_before_cost.name = f"{portfolio_label}_BeforeCost"

    ew_diag = compute_equal_weight_portfolio_diagnostics(pair_details)
    benchmarks = {}
    eval_index = portfolio_after_cost.index.intersection(portfolio_before_cost.index)
    eval_index = eval_index.intersection(ew_diag["turnover"].index).intersection(ew_diag["active_edges"].index)

    if include_benchmarks:
        follower_ids = pd.Index(pd.Series([key[1] for key in pair_returns_after_cost]).astype(int).unique(), name="PERMNO")
        benchmarks["buyhold_followers"] = build_equal_weight_buy_hold(
            df,
            follower_ids,
            ret_col=ret_col,
            series_name="BuyHold_Followers",
        )

        if benchmark_universe_permnos is None:
            benchmark_universe_permnos = pd.Index(df["PERMNO"].dropna().astype(int).unique(), name="PERMNO")

        benchmarks["buyhold_equalweight_universe_rebalanced"] = build_equal_weight_buy_hold(
            df,
            benchmark_universe_permnos,
            ret_col=ret_col,
            series_name="BuyHold_EqualWeight_Universe_Rebalanced",
        )
        benchmarks["buyhold_equalweight_universe_static"] = build_static_equal_weight_buy_hold(
            df,
            benchmark_universe_permnos,
            ret_col=ret_col,
            series_name="BuyHold_EqualWeight_Universe_Static",
        )

        if asset_cluster_map is not None and len(pd.Series(asset_cluster_map).dropna()) > 0:
            cluster_benchmark = build_cluster_matched_buy_hold(
                df,
                asset_cluster_map,
                follower_ids,
                ret_col=ret_col,
                series_name="BuyHold_VolClusterMatched",
            )
            if len(cluster_benchmark):
                benchmarks["buyhold_volcluster_matched"] = cluster_benchmark

        for series in benchmarks.values():
            eval_index = eval_index.intersection(series.index)

    if len(eval_index) == 0:
        raise ValueError("No overlapping evaluation dates between strategy outputs and the requested diagnostics.")

    portfolio_after_cost = portfolio_after_cost.loc[eval_index].copy()
    portfolio_before_cost = portfolio_before_cost.loc[eval_index].copy()
    ew_turnover = ew_diag["turnover"].loc[eval_index].copy()
    ew_active_edges = ew_diag["active_edges"].loc[eval_index].copy()
    benchmarks = {name: series.loc[eval_index].copy() for name, series in benchmarks.items()}
    if "buyhold_equalweight_universe_rebalanced" in benchmarks and "buyhold_equalweight_universe" not in benchmarks:
        benchmarks["buyhold_equalweight_universe"] = benchmarks["buyhold_equalweight_universe_rebalanced"].rename("BuyHold_EqualWeight_Universe")

    return {
        "portfolio_after_cost": portfolio_after_cost,
        "portfolio_before_cost": portfolio_before_cost,
        "portfolio_turnover": ew_turnover,
        "portfolio_active_edges": ew_active_edges,
        "benchmarks": benchmarks,
        "pair_returns_after_cost": pair_returns_after_cost,
        "pair_returns_before_cost": pair_returns_before_cost,
        "pair_details": pair_details,
        "edge_table": pd.DataFrame(edge_rows),
    }


def build_generic_random_pair_baseline(df: pd.DataFrame,
                                       reference_edges_df: pd.DataFrame,
                                       asset_ids,
                                       pair_builder,
                                       train_df: pd.DataFrame | None = None,
                                       ret_col: str = "ret_combined",
                                       signal_mode: str = "leader_sign",
                                       signal_threshold_quantile: float = 0.0,
                                       execution_delay: int = 0,
                                       use_short: bool = True,
                                       half_spread_bps: float = 0.0,
                                       commission_bps: float = 0.0,
                                       slippage_bps: float = 0.0,
                                       signal_config: dict | None = None,
                                       n_trials: int = 25,
                                       seed: int = 42) -> dict:
    trials = generate_random_edge_trials(
        reference_edges_df,
        asset_ids=asset_ids,
        lag_col="best_lag",
        n_trials=n_trials,
        seed=seed,
        exclude_reference_edges=True,
    )

    after_series = {}
    before_series = {}
    turnover_series = {}
    active_series = {}
    for trial_id, trial_edges in trials.items():
        bundle = build_strategy_bundle_from_edges(
            df,
            trial_edges,
            pair_builder=pair_builder,
            train_df=train_df,
            ret_col=ret_col,
            signal_mode=signal_mode,
            signal_threshold_quantile=signal_threshold_quantile,
            execution_delay=execution_delay,
            use_short=use_short,
            half_spread_bps=half_spread_bps,
            commission_bps=commission_bps,
            slippage_bps=slippage_bps,
            signal_config=signal_config,
            include_benchmarks=False,
            portfolio_label=f"RandomPairs_Trial{int(trial_id)}",
        )
        after_series[int(trial_id)] = bundle["portfolio_after_cost"]
        before_series[int(trial_id)] = bundle["portfolio_before_cost"]
        turnover_series[int(trial_id)] = bundle["portfolio_turnover"]
        active_series[int(trial_id)] = bundle["portfolio_active_edges"]

    after_mean = pd.concat(after_series, axis=1).mean(axis=1)
    before_mean = pd.concat(before_series, axis=1).mean(axis=1)
    turnover_mean = pd.concat(turnover_series, axis=1).mean(axis=1)
    active_mean = pd.concat(active_series, axis=1).mean(axis=1)
    after_mean.name = "RandomPairs_AfterCost_Mean"
    before_mean.name = "RandomPairs_BeforeCost_Mean"
    turnover_mean.name = "RandomPairs_Turnover_Mean"
    active_mean.name = "RandomPairs_ActiveEdges_Mean"

    return {
        "portfolio_after_cost_mean": after_mean,
        "portfolio_before_cost_mean": before_mean,
        "portfolio_turnover_mean": turnover_mean,
        "portfolio_active_edges_mean": active_mean,
        "trial_series_after_cost": after_series,
        "trial_series_before_cost": before_series,
        "trial_turnover": turnover_series,
        "trial_active_edges": active_series,
        "trial_edges": trials,
    }


def build_markowitz_bundle_from_strategy_bundle(strategy_bundle: dict,
                                                train_start=None,
                                                train_end=None,
                                                long_only: bool = True,
                                                shrinkage: float = 0.25,
                                                ridge: float = 1e-6,
                                                min_train_obs: int = 60,
                                                weight_cap: float | None = None) -> dict:
    markowitz = build_markowitz_portfolios(
        strategy_bundle["pair_returns_after_cost"],
        strategy_bundle["pair_returns_before_cost"],
        train_start=train_start,
        train_end=train_end,
        long_only=long_only,
        shrinkage=shrinkage,
        ridge=ridge,
        min_train_obs=min_train_obs,
        weight_cap=weight_cap,
    )
    diag = compute_weighted_portfolio_diagnostics(strategy_bundle["pair_details"], markowitz["weights"])
    common_index = (
        markowitz["portfolio_after_cost"].index
        .intersection(markowitz["portfolio_before_cost"].index)
        .intersection(diag["turnover"].index)
        .intersection(diag["active_edges"].index)
    )
    out = dict(markowitz)
    out["portfolio_after_cost"] = markowitz["portfolio_after_cost"].loc[common_index].copy()
    out["portfolio_before_cost"] = markowitz["portfolio_before_cost"].loc[common_index].copy()
    out["portfolio_turnover"] = diag["turnover"].loc[common_index].copy()
    out["portfolio_active_edges"] = diag["active_edges"].loc[common_index].copy()
    return out


def build_empty_markowitz_bundle(strategy_bundle: dict,
                                 reason: str = "") -> dict:
    reference_index = None
    for key in ["portfolio_after_cost", "portfolio_before_cost", "portfolio_turnover", "portfolio_active_edges"]:
        series = strategy_bundle.get(key)
        if series is None:
            continue
        idx = pd.Series(series).index
        if len(idx):
            reference_index = idx if reference_index is None else reference_index.intersection(idx)

    if reference_index is None:
        reference_index = pd.Index([], dtype="datetime64[ns]")

    nan_series = pd.Series(np.nan, index=reference_index, dtype=float)
    return {
        "portfolio_after_cost": nan_series.copy().rename("Markowitz_Portfolio_AfterCost"),
        "portfolio_before_cost": nan_series.copy().rename("Markowitz_Portfolio_BeforeCost"),
        "portfolio_turnover": nan_series.copy().rename("Markowitz_Portfolio_Turnover"),
        "portfolio_active_edges": nan_series.copy().rename("Markowitz_Portfolio_ActiveEdges"),
        "weights": pd.Series(dtype=float),
        "train_columns": [],
        "train_obs_per_column": pd.Series(dtype=float),
        "available": False,
        "reason": str(reason) if reason else "Markowitz unavailable.",
    }


def compute_extended_metrics(ret,
                             turnover=None,
                             active_edges=None,
                             freq: int = 252) -> dict:
    r = pd.Series(ret, dtype=float).dropna()
    out = {
        "n_obs": int(len(r)),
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
    if len(r) == 0:
        return out

    cum = (1.0 + r).cumprod()
    total_return = float(cum.iloc[-1] - 1.0)
    if (1.0 + total_return) > 0:
        ann_return = float((1.0 + total_return) ** (freq / len(r)) - 1.0)
    else:
        ann_return = np.nan
    ann_vol = float(r.std(ddof=1) * np.sqrt(freq))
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
            "mean_daily_return": float(r.mean()),
            "hit_rate": float((r > 0).mean()),
        }
    )

    if turnover is not None:
        turnover_aligned = pd.Series(turnover, dtype=float).reindex(r.index)
        out["avg_turnover"] = float(turnover_aligned.mean()) if turnover_aligned.notna().any() else np.nan
    if active_edges is not None:
        active_aligned = pd.Series(active_edges, dtype=float).reindex(r.index)
        out["avg_active_edges"] = float(active_aligned.mean()) if active_aligned.notna().any() else np.nan
    return out


def build_metrics_table_from_series(series_map: dict,
                                    turnover_map: dict | None = None,
                                    active_edge_map: dict | None = None,
                                    freq: int = 252) -> pd.DataFrame:
    turnover_map = {} if turnover_map is None else turnover_map
    active_edge_map = {} if active_edge_map is None else active_edge_map
    rows = {}
    for label, series in series_map.items():
        rows[label] = compute_extended_metrics(
            series,
            turnover=turnover_map.get(label),
            active_edges=active_edge_map.get(label),
            freq=freq,
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).T


def build_edge_attribution_table(pair_details: dict,
                                 edge_metadata: pd.DataFrame | None = None,
                                 freq: int = 252) -> pd.DataFrame:
    rows = []
    metadata = None
    if edge_metadata is not None and len(edge_metadata):
        metadata = coerce_edges_for_trading(edge_metadata).copy()
        metadata["edge_label"] = metadata["X_permno"].astype(str) + "->" + metadata["Y_permno"].astype(str)

    for key, detail in pair_details.items():
        if detail is None or len(detail) == 0:
            continue
        x_permno = int(key[0])
        y_permno = int(key[1])
        edge_label = f"{x_permno}->{y_permno}"
        metrics = compute_extended_metrics(
            detail["ret_strategy"],
            turnover=detail.get("turnover_units"),
            active_edges=(pd.Series(detail["position_held"], dtype=float).abs() > 0).astype(float),
            freq=freq,
        )

        long_contribution = float(
            (detail.loc[detail["position_held"] > 0, "ret_Y"] * detail.loc[detail["position_held"] > 0, "position_held"]).sum()
        )
        short_contribution = float(
            (detail.loc[detail["position_held"] < 0, "ret_Y"] * detail.loc[detail["position_held"] < 0, "position_held"]).sum()
        )
        row = {
            "edge_label": edge_label,
            "X_permno": x_permno,
            "Y_permno": y_permno,
            "cumulative_pnl": float(pd.Series(detail["ret_strategy"], dtype=float).sum()),
            "gross_pnl": float(pd.Series(detail["ret_strategy_gross"], dtype=float).sum()),
            "cost_drag": float(pd.Series(detail["trading_cost"], dtype=float).sum()),
            "long_contribution": long_contribution,
            "short_contribution": short_contribution,
            "avg_holding_intensity": float(pd.Series(detail["position_held"], dtype=float).abs().mean()),
        }
        row.update(metrics)

        if metadata is not None:
            match = metadata.loc[metadata["edge_label"] == edge_label]
            if len(match):
                for col in match.columns:
                    if col not in row:
                        row[col] = match.iloc[0][col]
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("cumulative_pnl", ascending=False).reset_index(drop=True)


def summarize_attribution_by(attribution_df: pd.DataFrame,
                             group_cols) -> pd.DataFrame:
    if attribution_df is None or len(attribution_df) == 0:
        return pd.DataFrame()
    if isinstance(group_cols, str):
        group_cols = [group_cols]

    grouped = (
        attribution_df.groupby(group_cols, dropna=False)
        .agg(
            n_edges=("edge_label", "nunique"),
            cumulative_pnl=("cumulative_pnl", "sum"),
            gross_pnl=("gross_pnl", "sum"),
            cost_drag=("cost_drag", "sum"),
            long_contribution=("long_contribution", "sum"),
            short_contribution=("short_contribution", "sum"),
            mean_ann_return=("ann_return", "mean"),
            mean_sharpe=("sharpe", "mean"),
            mean_turnover=("avg_turnover", "mean"),
            mean_hit_rate=("hit_rate", "mean"),
        )
        .reset_index()
        .sort_values("cumulative_pnl", ascending=False)
    )
    return grouped


def compute_concentration_diagnostics(attribution_df: pd.DataFrame) -> pd.DataFrame:
    if attribution_df is None or len(attribution_df) == 0:
        return pd.DataFrame(
            [{
                "top_1_share": np.nan,
                "top_3_share": np.nan,
                "top_5_share": np.nan,
                "pnl_hhi": np.nan,
            }]
        )

    abs_pnl = attribution_df["cumulative_pnl"].abs().sort_values(ascending=False).reset_index(drop=True)
    total = float(abs_pnl.sum())
    if total <= 1e-12:
        return pd.DataFrame(
            [{
                "top_1_share": np.nan,
                "top_3_share": np.nan,
                "top_5_share": np.nan,
                "pnl_hhi": np.nan,
            }]
        )

    shares = abs_pnl / total
    return pd.DataFrame(
        [{
            "top_1_share": float(shares.head(1).sum()),
            "top_3_share": float(shares.head(3).sum()),
            "top_5_share": float(shares.head(5).sum()),
            "pnl_hhi": float((shares ** 2).sum()),
        }]
    )


def _circular_block_bootstrap_indices(n_obs: int,
                                      block_length: int,
                                      rng: np.random.Generator) -> np.ndarray:
    if n_obs <= 0:
        return np.array([], dtype=int)
    block_length = max(1, int(block_length))
    indices = []
    while len(indices) < n_obs:
        start = int(rng.integers(0, n_obs))
        block = [(start + offset) % n_obs for offset in range(block_length)]
        indices.extend(block)
    return np.asarray(indices[:n_obs], dtype=int)


def bootstrap_series_metric_summary(series,
                                    turnover=None,
                                    block_length: int = 20,
                                    n_resamples: int = 2000,
                                    seed: int = 42,
                                    freq: int = 252,
                                    label: str | None = None) -> pd.DataFrame:
    r = pd.Series(series, dtype=float)
    cols = ["ret"]
    data = {"ret": r}
    if turnover is not None:
        data["turnover"] = pd.Series(turnover, dtype=float)
        cols.append("turnover")
    aligned = pd.concat(data, axis=1, join="inner").dropna()
    if aligned.empty:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    point = compute_extended_metrics(
        aligned["ret"],
        turnover=aligned["turnover"] if "turnover" in aligned else None,
        freq=freq,
    )

    draws = []
    for _ in range(int(n_resamples)):
        idx = _circular_block_bootstrap_indices(len(aligned), block_length, rng)
        sample = aligned.iloc[idx]
        draws.append(
            compute_extended_metrics(
                sample["ret"],
                turnover=sample["turnover"] if "turnover" in sample else None,
                freq=freq,
            )
        )
    draw_df = pd.DataFrame(draws)
    summary_rows = []
    for metric in ["ann_return", "sharpe", "max_drawdown"]:
        summary_rows.append(
            {
                "label": label,
                "metric": metric,
                "point_estimate": point.get(metric, np.nan),
                "ci_lower": float(draw_df[metric].quantile(0.025)),
                "ci_upper": float(draw_df[metric].quantile(0.975)),
                "bootstrap_mean": float(draw_df[metric].mean()),
            }
        )
    return pd.DataFrame(summary_rows)


def bootstrap_performance_difference(lhs_series,
                                     rhs_series,
                                     block_length: int = 20,
                                     n_resamples: int = 2000,
                                     seed: int = 42,
                                     freq: int = 252,
                                     lhs_label: str = "lhs",
                                     rhs_label: str = "rhs") -> pd.DataFrame:
    aligned = pd.concat(
        [
            pd.Series(lhs_series, dtype=float, name="lhs"),
            pd.Series(rhs_series, dtype=float, name="rhs"),
        ],
        axis=1,
        join="inner",
    ).dropna()
    if aligned.empty:
        return pd.DataFrame()

    point_lhs = compute_extended_metrics(aligned["lhs"], freq=freq)
    point_rhs = compute_extended_metrics(aligned["rhs"], freq=freq)
    point_diff = {
        "ann_return": point_lhs["ann_return"] - point_rhs["ann_return"],
        "sharpe": point_lhs["sharpe"] - point_rhs["sharpe"],
        "max_drawdown": point_lhs["max_drawdown"] - point_rhs["max_drawdown"],
    }

    rng = np.random.default_rng(seed)
    rows = []
    draws = {"ann_return": [], "sharpe": [], "max_drawdown": []}
    for _ in range(int(n_resamples)):
        idx = _circular_block_bootstrap_indices(len(aligned), block_length, rng)
        sample = aligned.iloc[idx]
        lhs_metrics = compute_extended_metrics(sample["lhs"], freq=freq)
        rhs_metrics = compute_extended_metrics(sample["rhs"], freq=freq)
        draws["ann_return"].append(lhs_metrics["ann_return"] - rhs_metrics["ann_return"])
        draws["sharpe"].append(lhs_metrics["sharpe"] - rhs_metrics["sharpe"])
        draws["max_drawdown"].append(lhs_metrics["max_drawdown"] - rhs_metrics["max_drawdown"])

    for metric, values in draws.items():
        draw = pd.Series(values, dtype=float)
        prob_non_positive = float((draw <= 0).mean())
        prob_non_negative = float((draw >= 0).mean())
        rows.append(
            {
                "lhs_label": lhs_label,
                "rhs_label": rhs_label,
                "metric": metric,
                "point_estimate": point_diff[metric],
                "ci_lower": float(draw.quantile(0.025)),
                "ci_upper": float(draw.quantile(0.975)),
                "p_two_sided": float(2.0 * min(prob_non_positive, prob_non_negative)),
            }
        )
    return pd.DataFrame(rows)


def compute_break_even_cost(strategy_ret,
                            turnover_series,
                            baseline_ret,
                            metric: str = "total_return",
                            max_extra_bps: float = 500.0,
                            tol_bps: float = 1e-3,
                            freq: int = 252) -> dict:
    aligned = pd.concat(
        [
            pd.Series(strategy_ret, dtype=float, name="strategy"),
            pd.Series(turnover_series, dtype=float, name="turnover"),
            pd.Series(baseline_ret, dtype=float, name="baseline"),
        ],
        axis=1,
        join="inner",
    ).dropna()
    if aligned.empty:
        return {"metric": metric, "break_even_extra_bps": np.nan}

    target = compute_extended_metrics(aligned["baseline"], freq=freq).get(metric, np.nan)

    def _metric_at_bps(extra_bps):
        adjusted = aligned["strategy"] - aligned["turnover"] * (float(extra_bps) / 10000.0)
        return compute_extended_metrics(adjusted, freq=freq).get(metric, np.nan)

    f_lo = _metric_at_bps(0.0) - target
    if not np.isfinite(f_lo):
        return {"metric": metric, "break_even_extra_bps": np.nan}
    if f_lo <= 0:
        return {"metric": metric, "break_even_extra_bps": 0.0}

    f_hi = _metric_at_bps(max_extra_bps) - target
    if np.isfinite(f_hi) and f_hi > 0:
        return {"metric": metric, "break_even_extra_bps": np.nan}

    lo, hi = 0.0, float(max_extra_bps)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f_mid = _metric_at_bps(mid) - target
        if not np.isfinite(f_mid):
            hi = mid
            continue
        if abs(f_mid) <= 1e-10 or (hi - lo) <= tol_bps:
            return {"metric": metric, "break_even_extra_bps": float(mid)}
        if f_mid > 0:
            lo = mid
        else:
            hi = mid

    return {"metric": metric, "break_even_extra_bps": float(0.5 * (lo + hi))}


def augment_dynamic_snapshot_metrics(snapshot_metrics_df: pd.DataFrame,
                                     edges_dynamic: pd.DataFrame,
                                     edge_persistence_df: pd.DataFrame | None = None,
                                     persistent_threshold: float = 0.50) -> pd.DataFrame:
    if snapshot_metrics_df is None or len(snapshot_metrics_df) == 0:
        return pd.DataFrame()

    edge_view = edges_dynamic.copy()
    if edge_persistence_df is not None and len(edge_persistence_df):
        persistence_cols = ["source_permno", "target_permno", "appearance_ratio", "max_consecutive_snapshots"]
        available = [col for col in persistence_cols if col in edge_persistence_df.columns]
        edge_view = edge_view.merge(
            edge_persistence_df.loc[:, available].drop_duplicates(),
            on=[col for col in ["source_permno", "target_permno"] if col in edge_view.columns and col in edge_persistence_df.columns],
            how="left",
        )
    else:
        edge_view["appearance_ratio"] = np.nan
        edge_view["max_consecutive_snapshots"] = np.nan

    rows = []
    for row in snapshot_metrics_df.itertuples(index=False):
        edge_slice = edge_view.loc[edge_view["window_id"] == int(row.window_id)].copy()
        if edge_slice.empty:
            rows.append(
                {
                    "window_id": int(row.window_id),
                    "avg_out_degree": 0.0,
                    "avg_in_degree": 0.0,
                    "leader_hhi": np.nan,
                    "cross_cluster_share": np.nan,
                    "within_cluster_share": np.nan,
                    "backbone_share": np.nan,
                }
            )
            continue

        out_degree = edge_slice.groupby("source_permno").size().astype(float)
        in_degree = edge_slice.groupby("target_permno").size().astype(float)
        out_strength = edge_slice.groupby("source_permno")["strength"].sum(min_count=1)
        total_strength = float(out_strength.sum())
        if np.isfinite(total_strength) and total_strength > 0:
            shares = out_strength / total_strength
            leader_hhi = float((shares ** 2).sum())
        else:
            leader_hhi = np.nan

        valid_cluster = edge_slice["source_cluster"].notna() & edge_slice["target_cluster"].notna()
        cross_share = np.nan
        within_share = np.nan
        if valid_cluster.any():
            cross_mask = edge_slice.loc[valid_cluster, "source_cluster"] != edge_slice.loc[valid_cluster, "target_cluster"]
            cross_share = float(cross_mask.mean())
            within_share = float((~cross_mask).mean())

        backbone_share = np.nan
        if "appearance_ratio" in edge_slice.columns and edge_slice["appearance_ratio"].notna().any():
            backbone_share = float((edge_slice["appearance_ratio"] >= float(persistent_threshold)).mean())

        rows.append(
            {
                "window_id": int(row.window_id),
                "avg_out_degree": float(out_degree.mean()) if len(out_degree) else 0.0,
                "avg_in_degree": float(in_degree.mean()) if len(in_degree) else 0.0,
                "leader_hhi": leader_hhi,
                "cross_cluster_share": cross_share,
                "within_cluster_share": within_share,
                "backbone_share": backbone_share,
            }
        )

    enriched = snapshot_metrics_df.merge(pd.DataFrame(rows), on="window_id", how="left")
    return enriched


def build_forward_window_table(rolling_windows: pd.DataFrame,
                               all_dates,
                               forward_length: int | None = None) -> pd.DataFrame:
    if rolling_windows is None or len(rolling_windows) == 0:
        return pd.DataFrame()
    date_series = pd.Series(pd.to_datetime(pd.Index(all_dates))).dropna().sort_values().drop_duplicates().reset_index(drop=True)
    rows = []
    for row in rolling_windows.itertuples(index=False):
        snapshot_date = pd.Timestamp(row.snapshot_date)
        n_forward = int(row.step_size if forward_length is None else forward_length)
        forward_dates = date_series[date_series > snapshot_date].iloc[:n_forward]
        if len(forward_dates) == 0:
            continue
        rows.append(
            {
                "window_id": int(row.window_id),
                "snapshot_date": snapshot_date,
                "forward_start": pd.Timestamp(forward_dates.iloc[0]),
                "forward_end": pd.Timestamp(forward_dates.iloc[-1]),
                "forward_n_dates": int(len(forward_dates)),
            }
        )
    return pd.DataFrame(rows)


def evaluate_dynamic_forward_performance(df: pd.DataFrame,
                                         rolling_windows: pd.DataFrame,
                                         edges_dynamic: pd.DataFrame,
                                         pair_builder,
                                         train_ret_col: str = "ret_combined",
                                         signal_mode: str = "leader_sign",
                                         signal_threshold_quantile: float = 0.0,
                                         execution_delay: int = 0,
                                         use_short: bool = True,
                                         half_spread_bps: float = 0.0,
                                         commission_bps: float = 0.0,
                                         slippage_bps: float = 0.0,
                                         signal_config: dict | None = None,
                                         forward_length: int | None = None,
                                         freq: int = 252) -> pd.DataFrame:
    if rolling_windows is None or len(rolling_windows) == 0:
        return pd.DataFrame()

    forward_windows = build_forward_window_table(rolling_windows, df["date"], forward_length=forward_length)
    rows = []
    for forward in forward_windows.itertuples(index=False):
        window_meta = rolling_windows.loc[rolling_windows["window_id"] == int(forward.window_id)].iloc[0]
        train_window_df = df.loc[
            (df["date"] >= pd.Timestamp(window_meta["window_start"]))
            & (df["date"] <= pd.Timestamp(window_meta["window_end"]))
        ].copy()
        eval_input_df = df.loc[df["date"] <= pd.Timestamp(forward.forward_end)].copy()
        window_edges = edges_dynamic.loc[edges_dynamic["window_id"] == int(forward.window_id)].copy()
        if len(window_edges) == 0:
            continue

        window_edges = window_edges.rename(columns={"source_permno": "X_permno", "target_permno": "Y_permno", "lag": "best_lag"})
        bundle = build_strategy_bundle_from_edges(
            eval_input_df,
            window_edges,
            pair_builder=pair_builder,
            train_df=train_window_df,
            ret_col=train_ret_col,
            signal_mode=signal_mode,
            signal_threshold_quantile=signal_threshold_quantile,
            execution_delay=execution_delay,
            use_short=use_short,
            half_spread_bps=half_spread_bps,
            commission_bps=commission_bps,
            slippage_bps=slippage_bps,
            signal_config=signal_config,
            include_benchmarks=False,
            portfolio_label="DynamicForward",
        )
        mask = (
            (bundle["portfolio_after_cost"].index >= pd.Timestamp(forward.forward_start))
            & (bundle["portfolio_after_cost"].index <= pd.Timestamp(forward.forward_end))
        )
        forward_ret = bundle["portfolio_after_cost"].loc[mask]
        forward_turnover = bundle["portfolio_turnover"].reindex(forward_ret.index)
        forward_active = bundle["portfolio_active_edges"].reindex(forward_ret.index)
        if forward_ret.empty:
            continue
        metrics = compute_extended_metrics(
            forward_ret,
            turnover=forward_turnover,
            active_edges=forward_active,
            freq=freq,
        )
        metrics = {f"forward_{key}": value for key, value in metrics.items()}
        rows.append(
            {
                "window_id": int(forward.window_id),
                "snapshot_date": pd.Timestamp(forward.snapshot_date),
                "forward_start": pd.Timestamp(forward.forward_start),
                "forward_end": pd.Timestamp(forward.forward_end),
                "forward_n_dates": int(forward.forward_n_dates),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def build_conditional_performance_table(snapshot_perf_df: pd.DataFrame,
                                        split_cols) -> pd.DataFrame:
    if snapshot_perf_df is None or len(snapshot_perf_df) == 0:
        return pd.DataFrame()
    if isinstance(split_cols, str):
        split_cols = [split_cols]

    rows = []
    for split_col in split_cols:
        if split_col not in snapshot_perf_df.columns:
            continue
        values = pd.Series(snapshot_perf_df[split_col], dtype=float)
        if values.dropna().empty:
            continue
        median_value = float(values.median())
        for regime_label, mask in {
            "Low": values <= median_value,
            "High": values > median_value,
        }.items():
            subset = snapshot_perf_df.loc[mask.fillna(False)].copy()
            if subset.empty:
                continue
            rows.append(
                {
                    "split_metric": split_col,
                    "regime": regime_label,
                    "median_cut": median_value,
                    "n_windows": int(len(subset)),
                    "avg_forward_ann_return": float(subset["forward_ann_return"].mean()),
                    "avg_forward_sharpe": float(subset["forward_sharpe"].mean()),
                    "avg_forward_hit_rate": float(subset["forward_hit_rate"].mean()),
                    "avg_forward_turnover": float(subset["forward_avg_turnover"].mean()),
                    "avg_forward_max_drawdown": float(subset["forward_max_drawdown"].mean()),
                }
            )
    return pd.DataFrame(rows)


def compute_source_hub_scores(edge_df: pd.DataFrame,
                              source_col: str = "X_permno",
                              strength_col: str = "strength") -> pd.DataFrame:
    if edge_df is None or len(edge_df) == 0 or source_col not in edge_df.columns:
        return pd.DataFrame(columns=[source_col, "source_out_degree", "source_out_strength"])

    work = edge_df.copy()
    out_degree = work.groupby(source_col).size().rename("source_out_degree")
    if strength_col in work.columns:
        out_strength = work.groupby(source_col)[strength_col].sum(min_count=1).rename("source_out_strength")
    else:
        out_strength = pd.Series(dtype=float, name="source_out_strength")

    out = pd.concat([out_degree, out_strength], axis=1).reset_index()
    return out


def annotate_edge_bucket_membership(edge_df: pd.DataFrame,
                                    persistent_min: float = 0.50,
                                    transient_max: float = 0.20,
                                    strength_col: str = "strength",
                                    hub_score_df: pd.DataFrame | None = None,
                                    source_col: str = "X_permno") -> pd.DataFrame:
    if edge_df is None or len(edge_df) == 0:
        return pd.DataFrame()

    out = edge_df.copy()
    if hub_score_df is not None and len(hub_score_df):
        out = out.merge(hub_score_df, on=source_col, how="left")
    elif source_col in out.columns:
        out = out.merge(compute_source_hub_scores(out, source_col=source_col, strength_col=strength_col), on=source_col, how="left")

    out["bucket_persistent"] = out.get("appearance_ratio", pd.Series(np.nan, index=out.index)) >= float(persistent_min)
    out["bucket_transient"] = out.get("appearance_ratio", pd.Series(np.nan, index=out.index)) <= float(transient_max)

    if strength_col in out.columns and out[strength_col].notna().sum() >= 3:
        strength_values = pd.Series(out[strength_col], dtype=float)
        lower_cut = float(strength_values.quantile(1 / 3))
        upper_cut = float(strength_values.quantile(2 / 3))
        out["bucket_high_strength"] = strength_values >= upper_cut
        out["bucket_low_strength"] = strength_values <= lower_cut
    else:
        out["bucket_high_strength"] = False
        out["bucket_low_strength"] = False

    source_cluster = out.get("source_cluster", pd.Series(np.nan, index=out.index))
    target_cluster = out.get("target_cluster", pd.Series(np.nan, index=out.index))
    valid_cluster = source_cluster.notna() & target_cluster.notna()
    out["bucket_cross_cluster"] = valid_cluster & (source_cluster != target_cluster)
    out["bucket_within_cluster"] = valid_cluster & (source_cluster == target_cluster)

    if "source_out_strength" in out.columns and out["source_out_strength"].notna().sum() >= 3:
        hub_cut = float(pd.Series(out["source_out_strength"], dtype=float).quantile(2 / 3))
        out["bucket_hub_led"] = pd.Series(out["source_out_strength"], dtype=float) >= hub_cut
        out["bucket_non_hub_led"] = pd.Series(out["source_out_strength"], dtype=float) < hub_cut
    elif "source_out_degree" in out.columns and out["source_out_degree"].notna().sum() >= 3:
        hub_cut = float(pd.Series(out["source_out_degree"], dtype=float).quantile(2 / 3))
        out["bucket_hub_led"] = pd.Series(out["source_out_degree"], dtype=float) >= hub_cut
        out["bucket_non_hub_led"] = pd.Series(out["source_out_degree"], dtype=float) < hub_cut
    else:
        out["bucket_hub_led"] = False
        out["bucket_non_hub_led"] = False

    return out


def build_edge_bucket_table(edge_df: pd.DataFrame) -> dict:
    bucket_map = {
        "Persistent": "bucket_persistent",
        "Transient": "bucket_transient",
        "HighStrength": "bucket_high_strength",
        "LowStrength": "bucket_low_strength",
        "CrossCluster": "bucket_cross_cluster",
        "WithinCluster": "bucket_within_cluster",
        "HubLed": "bucket_hub_led",
        "NonHubLed": "bucket_non_hub_led",
    }
    out = {}
    for label, col in bucket_map.items():
        if col not in edge_df.columns:
            continue
        subset = edge_df.loc[edge_df[col].fillna(False)].copy()
        if len(subset):
            out[label] = subset
    return out


def _equivalence_size_repr(value) -> str:
    if isinstance(value, pd.DataFrame):
        return f"{len(value)}x{len(value.columns)}"
    if isinstance(value, pd.Series):
        return str(len(value))
    if isinstance(value, pd.Index):
        return str(len(value))
    if isinstance(value, np.ndarray):
        return "x".join(map(str, value.shape))
    if isinstance(value, dict):
        return str(len(value))
    if isinstance(value, (list, tuple)):
        return str(len(value))
    return "1"


def _equivalence_is_numeric_scalar(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _normalize_edge_like_frame_for_equivalence(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(frame).copy()
    edge_cols = {"X_permno", "Y_permno"}
    alt_edge_cols = {"source_permno", "target_permno"}
    if not (edge_cols.issubset(out.columns) or alt_edge_cols.issubset(out.columns)):
        return out

    sort_candidates = [
        "window_id",
        "snapshot_date",
        "forward_start",
        "forward_end",
        "source_permno",
        "target_permno",
        "X_permno",
        "Y_permno",
        "best_lag",
        "dtwknn_best_lag",
        "gct_best_lag",
        "ngc_best_lag",
        "rnn_best_lag",
        "edge_label",
    ]
    sort_cols = [col for col in sort_candidates if col in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    return out


def _compute_numeric_diff_summary(baseline, candidate) -> tuple[float, float]:
    if isinstance(baseline, pd.Series) and isinstance(candidate, pd.Series):
        base_num = pd.to_numeric(baseline, errors="coerce")
        cand_num = pd.to_numeric(candidate, errors="coerce")
        aligned = pd.concat([base_num.rename("baseline"), cand_num.rename("candidate")], axis=1, join="outer")
        if aligned.empty:
            return np.nan, np.nan
        base_vals = aligned["baseline"].to_numpy(dtype=float)
        cand_vals = aligned["candidate"].to_numpy(dtype=float)
    elif isinstance(baseline, pd.DataFrame) and isinstance(candidate, pd.DataFrame):
        if list(baseline.columns) != list(candidate.columns):
            return np.nan, np.nan
        base_num = baseline.apply(pd.to_numeric, errors="coerce")
        cand_num = candidate.apply(pd.to_numeric, errors="coerce")
        aligned = pd.concat(
            {
                "baseline": base_num,
                "candidate": cand_num,
            },
            axis=1,
        )
        if aligned.empty:
            return np.nan, np.nan
        base_vals = aligned["baseline"].to_numpy(dtype=float)
        cand_vals = aligned["candidate"].to_numpy(dtype=float)
    else:
        try:
            base_vals = np.asarray(baseline, dtype=float)
            cand_vals = np.asarray(candidate, dtype=float)
        except Exception:
            return np.nan, np.nan

    valid_mask = np.isfinite(base_vals) & np.isfinite(cand_vals)
    if not np.any(valid_mask):
        return np.nan, np.nan

    abs_diff = np.abs(base_vals[valid_mask] - cand_vals[valid_mask])
    denom = np.maximum(np.abs(base_vals[valid_mask]), np.abs(cand_vals[valid_mask]))
    rel_diff = abs_diff / np.maximum(1e-12, denom)
    return float(abs_diff.max()) if abs_diff.size else 0.0, float(rel_diff.max()) if rel_diff.size else 0.0


def _build_equivalence_row(path: str,
                           kind: str,
                           status: str,
                           detail: str,
                           baseline,
                           candidate,
                           *,
                           max_abs_diff=np.nan,
                           max_rel_diff=np.nan) -> dict:
    return {
        "path": str(path),
        "kind": str(kind),
        "status": str(status),
        "detail": str(detail),
        "baseline_type": type(baseline).__name__,
        "candidate_type": type(candidate).__name__,
        "baseline_size": _equivalence_size_repr(baseline),
        "candidate_size": _equivalence_size_repr(candidate),
        "max_abs_diff": float(max_abs_diff) if np.isfinite(max_abs_diff) else np.nan,
        "max_rel_diff": float(max_rel_diff) if np.isfinite(max_rel_diff) else np.nan,
    }


def _equivalence_child_path(path: str, key) -> str:
    if isinstance(key, int):
        return f"{path}[{int(key)}]"
    if isinstance(key, str) and key.isidentifier():
        return f"{path}.{key}"
    return f"{path}[{key!r}]"


def _compare_equivalence_node(path: str,
                              baseline,
                              candidate,
                              rows: list[dict],
                              *,
                              atol: float,
                              rtol: float) -> None:
    if isinstance(baseline, pd.DataFrame) and isinstance(candidate, pd.DataFrame):
        base_frame = _normalize_edge_like_frame_for_equivalence(baseline)
        cand_frame = _normalize_edge_like_frame_for_equivalence(candidate)
        max_abs_diff, max_rel_diff = _compute_numeric_diff_summary(base_frame, cand_frame)
        try:
            assert_frame_equal(
                base_frame,
                cand_frame,
                check_dtype=False,
                check_exact=False,
                rtol=float(rtol),
                atol=float(atol),
                check_freq=False,
            )
            rows.append(
                _build_equivalence_row(
                    path,
                    "dataframe",
                    "match",
                    "DataFrame values match within tolerance.",
                    base_frame,
                    cand_frame,
                    max_abs_diff=max_abs_diff,
                    max_rel_diff=max_rel_diff,
                )
            )
        except AssertionError as exc:
            rows.append(
                _build_equivalence_row(
                    path,
                    "dataframe",
                    "mismatch",
                    str(exc).splitlines()[0],
                    base_frame,
                    cand_frame,
                    max_abs_diff=max_abs_diff,
                    max_rel_diff=max_rel_diff,
                )
            )
        return

    if isinstance(baseline, pd.Series) and isinstance(candidate, pd.Series):
        max_abs_diff, max_rel_diff = _compute_numeric_diff_summary(baseline, candidate)
        try:
            assert_series_equal(
                baseline,
                candidate,
                check_dtype=False,
                check_exact=False,
                rtol=float(rtol),
                atol=float(atol),
                check_freq=False,
            )
            rows.append(
                _build_equivalence_row(
                    path,
                    "series",
                    "match",
                    "Series values match within tolerance.",
                    baseline,
                    candidate,
                    max_abs_diff=max_abs_diff,
                    max_rel_diff=max_rel_diff,
                )
            )
        except AssertionError as exc:
            rows.append(
                _build_equivalence_row(
                    path,
                    "series",
                    "mismatch",
                    str(exc).splitlines()[0],
                    baseline,
                    candidate,
                    max_abs_diff=max_abs_diff,
                    max_rel_diff=max_rel_diff,
                )
            )
        return

    if isinstance(baseline, dict) and isinstance(candidate, dict):
        baseline_keys = list(baseline.keys())
        candidate_keys = list(candidate.keys())
        missing_in_candidate = [key for key in baseline_keys if key not in candidate]
        missing_in_baseline = [key for key in candidate_keys if key not in baseline]
        detail_parts = []
        if missing_in_candidate:
            detail_parts.append(f"missing in candidate: {[repr(key) for key in missing_in_candidate]}")
        if missing_in_baseline:
            detail_parts.append(f"missing in baseline: {[repr(key) for key in missing_in_baseline]}")
        rows.append(
            _build_equivalence_row(
                path,
                "dict",
                "match" if not detail_parts else "mismatch",
                "; ".join(detail_parts) if detail_parts else "Dictionary keys match.",
                baseline,
                candidate,
            )
        )
        common_keys = sorted((key for key in baseline_keys if key in candidate), key=lambda value: repr(value))
        for key in common_keys:
            _compare_equivalence_node(
                _equivalence_child_path(path, key),
                baseline[key],
                candidate[key],
                rows,
                atol=atol,
                rtol=rtol,
            )
        return

    if isinstance(baseline, (list, tuple)) and isinstance(candidate, (list, tuple)):
        same_length = len(baseline) == len(candidate)
        rows.append(
            _build_equivalence_row(
                path,
                type(baseline).__name__,
                "match" if same_length else "mismatch",
                "Sequence lengths match." if same_length else f"Sequence length mismatch: {len(baseline)} vs {len(candidate)}",
                baseline,
                candidate,
            )
        )
        for idx, (base_item, cand_item) in enumerate(zip(baseline, candidate)):
            _compare_equivalence_node(
                _equivalence_child_path(path, idx),
                base_item,
                cand_item,
                rows,
                atol=atol,
                rtol=rtol,
            )
        return

    if isinstance(baseline, pd.Index) and isinstance(candidate, pd.Index):
        arrays_match = bool(baseline.equals(candidate))
        rows.append(
            _build_equivalence_row(
                path,
                "index",
                "match" if arrays_match else "mismatch",
                "Index values match." if arrays_match else "Index values differ.",
                baseline,
                candidate,
            )
        )
        return

    if isinstance(baseline, np.ndarray) and isinstance(candidate, np.ndarray):
        same_shape = baseline.shape == candidate.shape
        max_abs_diff, max_rel_diff = _compute_numeric_diff_summary(baseline, candidate)
        arrays_match = False
        detail = ""
        if same_shape:
            if np.issubdtype(baseline.dtype, np.number) and np.issubdtype(candidate.dtype, np.number):
                arrays_match = bool(np.allclose(baseline, candidate, equal_nan=True, atol=float(atol), rtol=float(rtol)))
            else:
                arrays_match = bool(np.array_equal(baseline, candidate))
            detail = "Array values match within tolerance." if arrays_match else "Array values differ."
        else:
            detail = f"Array shape mismatch: {baseline.shape} vs {candidate.shape}"
        rows.append(
            _build_equivalence_row(
                path,
                "ndarray",
                "match" if same_shape and arrays_match else "mismatch",
                detail,
                baseline,
                candidate,
                max_abs_diff=max_abs_diff,
                max_rel_diff=max_rel_diff,
            )
        )
        return

    if _equivalence_is_numeric_scalar(baseline) and _equivalence_is_numeric_scalar(candidate):
        values_match = bool(np.isclose(float(baseline), float(candidate), equal_nan=True, atol=float(atol), rtol=float(rtol)))
        max_abs_diff = abs(float(baseline) - float(candidate)) if np.isfinite(float(baseline)) and np.isfinite(float(candidate)) else np.nan
        denom = max(abs(float(baseline)), abs(float(candidate)), 1e-12) if np.isfinite(max_abs_diff) else np.nan
        max_rel_diff = (max_abs_diff / denom) if np.isfinite(max_abs_diff) else np.nan
        rows.append(
            _build_equivalence_row(
                path,
                "scalar",
                "match" if values_match else "mismatch",
                "Scalar values match within tolerance." if values_match else f"Scalar mismatch: {baseline!r} vs {candidate!r}",
                baseline,
                candidate,
                max_abs_diff=max_abs_diff,
                max_rel_diff=max_rel_diff,
            )
        )
        return

    if isinstance(baseline, Path):
        baseline = str(baseline)
    if isinstance(candidate, Path):
        candidate = str(candidate)

    values_match = baseline == candidate
    rows.append(
        _build_equivalence_row(
            path,
            "value",
            "match" if values_match else "mismatch",
            "Values match." if values_match else f"Value mismatch: {baseline!r} vs {candidate!r}",
            baseline,
            candidate,
        )
    )


def build_equivalence_report(baseline,
                             candidate,
                             *,
                             atol: float = 1e-12,
                             rtol: float = 1e-9,
                             root_label: str = "root") -> pd.DataFrame:
    rows: list[dict] = []
    _compare_equivalence_node(
        str(root_label),
        baseline,
        candidate,
        rows,
        atol=float(atol),
        rtol=float(rtol),
    )
    if not rows:
        return pd.DataFrame(
            columns=[
                "path",
                "kind",
                "status",
                "detail",
                "baseline_type",
                "candidate_type",
                "baseline_size",
                "candidate_size",
                "max_abs_diff",
                "max_rel_diff",
            ]
        )
    return pd.DataFrame(rows)


def summarize_equivalence_report(report: pd.DataFrame) -> dict:
    if report is None or len(report) == 0:
        return {
            "all_passed": True,
            "n_checks": 0,
            "n_matches": 0,
            "n_mismatches": 0,
            "failed_paths": [],
        }

    status = report["status"].astype(str)
    mismatch_mask = status != "match"
    failed_paths = report.loc[mismatch_mask, "path"].astype(str).tolist()
    return {
        "all_passed": not bool(mismatch_mask.any()),
        "n_checks": int(len(report)),
        "n_matches": int((status == "match").sum()),
        "n_mismatches": int(mismatch_mask.sum()),
        "failed_paths": failed_paths,
    }


def assert_equivalence_report_clean(report: pd.DataFrame) -> pd.DataFrame:
    summary = summarize_equivalence_report(report)
    if summary["all_passed"]:
        return report

    failures = report.loc[report["status"].astype(str) != "match", ["path", "kind", "detail"]].copy()
    preview = failures.head(10).to_dict("records")
    raise AssertionError(
        f"Equivalence check failed with {summary['n_mismatches']} mismatches. "
        f"First failures: {preview}"
    )
