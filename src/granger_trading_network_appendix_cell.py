# Paste this entire file as a single code cell at the end of Granger Trading.ipynb.
# It adds cleaner GCT network views:
# 1) a volatility-cluster supergraph,
# 2) top-leader ego-network gallery,
# 3) a clustered adjacency heatmap,
# 4) a community + embedding view with graph analytics.

from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

try:
    from IPython.display import display
except ImportError:
    display = print


GCT_VIZ_CLUSTER_COLORS = {
    "low": "#4C78A8",
    "medium": "#F2B701",
    "high": "#E45756",
    "unassigned": "#9D9D9D",
}
GCT_VIZ_PERSISTENT_MIN = float(globals().get("AWARD_PERSISTENT_MIN", 0.50))


def _gct_viz_auto_save(fig, title, file_name):
    if "auto_save_figure" in globals():
        return auto_save_figure(fig, title=title, file_name=file_name)
    return None


def _gct_viz_scale(values, min_value=0.0, max_value=1.0, fallback=None):
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return np.array([], dtype=float)

    finite = np.isfinite(arr)
    if not finite.any():
        if fallback is None:
            fallback = 0.5 * (min_value + max_value)
        return np.full(arr.shape, float(fallback))

    arr = arr.copy()
    arr[~finite] = np.nanmin(arr[finite])
    lo = float(np.nanmin(arr))
    hi = float(np.nanmax(arr))
    if np.isclose(lo, hi):
        if fallback is None:
            fallback = 0.5 * (min_value + max_value)
        return np.full(arr.shape, float(fallback))

    return min_value + (arr - lo) * (max_value - min_value) / (hi - lo)


def _gct_viz_build_node_table():
    if "gct_dynamic_nodes_base" in globals() and len(gct_dynamic_nodes_base):
        node_df = gct_dynamic_nodes_base.copy()
    elif "gct_network_nodes" in globals() and len(gct_network_nodes):
        node_df = gct_network_nodes.copy()
    elif "gct_network_graph" in globals() and gct_network_graph.number_of_nodes():
        node_df = pd.DataFrame(
            [
                {
                    "permno": int(node),
                    "ticker": data.get("ticker", str(node)),
                    "vol_cluster": data.get("vol_cluster", "unassigned"),
                }
                for node, data in gct_network_graph.nodes(data=True)
            ]
        )
    elif "vol_feats_train" in globals() and "build_network_node_metadata" in globals():
        node_df = build_network_node_metadata(vol_feats_train).copy()
    else:
        raise NameError(
            "Could not find node metadata. Run the GCT network-analysis cells first so "
            "`gct_dynamic_nodes_base`, `gct_network_nodes`, or `vol_feats_train` exists."
        )

    node_df = node_df.rename(columns={"PERMNO": "permno", "TICKER": "ticker"})
    for required in ["permno", "ticker"]:
        if required not in node_df.columns:
            raise KeyError(f"Node metadata is missing required column `{required}`.")
    if "vol_cluster" not in node_df.columns:
        node_df["vol_cluster"] = "unassigned"

    node_df = node_df.loc[:, ["permno", "ticker", "vol_cluster"]].copy()
    node_df["permno"] = pd.to_numeric(node_df["permno"], errors="coerce").astype("Int64")
    node_df = node_df.dropna(subset=["permno"]).copy()
    node_df["permno"] = node_df["permno"].astype(int)
    node_df["ticker"] = node_df["ticker"].astype(str)
    node_df["vol_cluster"] = node_df["vol_cluster"].fillna("unassigned").astype(str)
    node_df = node_df.drop_duplicates(subset=["permno"]).sort_values("ticker").reset_index(drop=True)
    return node_df


def _gct_viz_standardize_edge_table(node_df):
    if "gct_final_edge_metadata" in globals() and len(gct_final_edge_metadata):
        edge_df = gct_final_edge_metadata.copy()
    elif "gct_network_edges" in globals() and len(gct_network_edges):
        edge_df = gct_network_edges.copy()
    elif all(name in globals() for name in ["edges_for_trading", "normalize_edge_layer_for_network"]):
        edge_df = normalize_edge_layer_for_network(edges_for_trading, node_df, edge_layer="gct").copy()
    else:
        raise NameError(
            "Could not find a GCT edge table. Run the GCT award/network cells first so "
            "`gct_final_edge_metadata` or `gct_network_edges` exists."
        )

    rename_map = {
        "X_permno": "source_permno",
        "Y_permno": "target_permno",
        "best_lag": "lag",
        "gct_best_lag": "lag",
        "gct_p": "p_value",
    }
    edge_df = edge_df.rename(columns={k: v for k, v in rename_map.items() if k in edge_df.columns})

    required = ["source_permno", "target_permno"]
    missing = [col for col in required if col not in edge_df.columns]
    if missing:
        raise KeyError(f"GCT edge table is missing required columns: {missing}")

    edge_df["source_permno"] = pd.to_numeric(edge_df["source_permno"], errors="coerce").astype("Int64")
    edge_df["target_permno"] = pd.to_numeric(edge_df["target_permno"], errors="coerce").astype("Int64")
    edge_df = edge_df.dropna(subset=["source_permno", "target_permno"]).copy()
    edge_df["source_permno"] = edge_df["source_permno"].astype(int)
    edge_df["target_permno"] = edge_df["target_permno"].astype(int)

    if "p_value" not in edge_df.columns:
        edge_df["p_value"] = np.nan
    edge_df["p_value"] = pd.to_numeric(edge_df["p_value"], errors="coerce")

    if "strength" not in edge_df.columns:
        clipped = edge_df["p_value"].clip(lower=1e-12)
        edge_df["strength"] = -np.log10(clipped)
    edge_df["strength"] = pd.to_numeric(edge_df["strength"], errors="coerce")

    for optional_col in ["lag", "appearance_ratio", "max_consecutive_snapshots", "gct_F"]:
        if optional_col not in edge_df.columns:
            edge_df[optional_col] = np.nan

    source_meta = node_df.rename(
        columns={
            "permno": "source_permno",
            "ticker": "source_ticker",
            "vol_cluster": "source_cluster",
        }
    )
    target_meta = node_df.rename(
        columns={
            "permno": "target_permno",
            "ticker": "target_ticker",
            "vol_cluster": "target_cluster",
        }
    )

    edge_df = edge_df.drop(
        columns=[
            col
            for col in ["source_ticker", "target_ticker", "source_cluster", "target_cluster"]
            if col in edge_df.columns
        ],
        errors="ignore",
    )
    edge_df = edge_df.merge(source_meta, on="source_permno", how="left")
    edge_df = edge_df.merge(target_meta, on="target_permno", how="left")

    edge_df["source_ticker"] = edge_df["source_ticker"].fillna(edge_df["source_permno"].astype(str))
    edge_df["target_ticker"] = edge_df["target_ticker"].fillna(edge_df["target_permno"].astype(str))
    edge_df["source_cluster"] = edge_df["source_cluster"].fillna("unassigned").astype(str)
    edge_df["target_cluster"] = edge_df["target_cluster"].fillna("unassigned").astype(str)
    edge_df["cluster_pair"] = edge_df["source_cluster"] + "->" + edge_df["target_cluster"]

    if "edge_label" not in edge_df.columns:
        edge_df["edge_label"] = edge_df["source_ticker"] + "->" + edge_df["target_ticker"]

    keep_cols = [
        "source_permno",
        "target_permno",
        "source_ticker",
        "target_ticker",
        "source_cluster",
        "target_cluster",
        "lag",
        "p_value",
        "strength",
        "appearance_ratio",
        "max_consecutive_snapshots",
        "gct_F",
        "cluster_pair",
        "edge_label",
    ]
    for col in keep_cols:
        if col not in edge_df.columns:
            edge_df[col] = np.nan

    edge_df = edge_df.loc[:, keep_cols].drop_duplicates(
        subset=["source_permno", "target_permno"]
    ).reset_index(drop=True)

    active_nodes = sorted(set(edge_df["source_permno"]).union(edge_df["target_permno"]))
    node_df = node_df.loc[node_df["permno"].isin(active_nodes)].copy().reset_index(drop=True)
    return node_df, edge_df


def _gct_viz_build_graph(node_df, edge_df):
    graph = nx.DiGraph()
    for row in node_df.itertuples(index=False):
        graph.add_node(
            int(row.permno),
            ticker=str(row.ticker),
            vol_cluster=str(row.vol_cluster),
        )

    for row in edge_df.itertuples(index=False):
        graph.add_edge(
            int(row.source_permno),
            int(row.target_permno),
            lag=row.lag,
            p_value=row.p_value,
            strength=row.strength,
            appearance_ratio=row.appearance_ratio,
            edge_label=row.edge_label,
        )

    active_nodes = sorted(set(edge_df["source_permno"]).union(edge_df["target_permno"]))
    return graph.subgraph(active_nodes).copy()


def _gct_viz_node_summary(graph):
    pagerank = nx.pagerank(graph, weight="strength") if graph.number_of_edges() else {}
    rows = []
    for node, data in graph.nodes(data=True):
        out_edges = list(graph.out_edges(node, data=True))
        in_edges = list(graph.in_edges(node, data=True))
        out_strength = float(sum(float(edge_data.get("strength", 0.0) or 0.0) for _, _, edge_data in out_edges))
        in_strength = float(sum(float(edge_data.get("strength", 0.0) or 0.0) for _, _, edge_data in in_edges))
        rows.append(
            {
                "permno": int(node),
                "ticker": data.get("ticker", str(node)),
                "vol_cluster": data.get("vol_cluster", "unassigned"),
                "out_degree": int(graph.out_degree(node)),
                "in_degree": int(graph.in_degree(node)),
                "total_degree": int(graph.degree(node)),
                "out_strength": out_strength,
                "in_strength": in_strength,
                "pagerank": float(pagerank.get(node, 0.0)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["out_strength", "out_degree", "ticker"], ascending=[False, False, True]
    ).reset_index(drop=True)


def _gct_viz_undirected_strength_graph(graph):
    undirected = nx.Graph()
    undirected.add_nodes_from(graph.nodes(data=True))
    for u, v, data in graph.edges(data=True):
        weight = float(data.get("strength", 1.0) or 0.0)
        if undirected.has_edge(u, v):
            undirected[u][v]["strength"] += weight
        else:
            undirected.add_edge(u, v, strength=weight)
    return undirected


def _gct_viz_detect_communities(graph):
    if graph.number_of_nodes() == 0:
        return {}, [], np.nan

    undirected = _gct_viz_undirected_strength_graph(graph)
    if undirected.number_of_edges() == 0:
        communities = [set([node]) for node in undirected.nodes()]
    else:
        communities = list(nx.algorithms.community.greedy_modularity_communities(undirected, weight="strength"))

    community_map = {}
    for idx, community in enumerate(sorted(communities, key=lambda members: (-len(members), sorted(members)))):
        for node in community:
            community_map[node] = int(idx)

    modularity = np.nan
    if undirected.number_of_edges() and communities:
        modularity = float(
            nx.algorithms.community.modularity(undirected, communities, weight="strength")
        )
    return community_map, communities, modularity


def _gct_viz_cluster_supergraph_df(edge_df):
    rows = []
    grouped = edge_df.groupby(["source_cluster", "target_cluster"], dropna=False)
    for (source_cluster, target_cluster), group in grouped:
        persistent_share = np.nan
        if group["appearance_ratio"].notna().any():
            persistent_share = float((group["appearance_ratio"] >= GCT_VIZ_PERSISTENT_MIN).mean())
        rows.append(
            {
                "source_cluster": str(source_cluster),
                "target_cluster": str(target_cluster),
                "cluster_pair": f"{source_cluster}->{target_cluster}",
                "edge_count": int(len(group)),
                "total_strength": float(group["strength"].fillna(0.0).sum()),
                "mean_strength": float(group["strength"].fillna(0.0).mean()),
                "median_strength": float(group["strength"].fillna(0.0).median()),
                "persistent_share": persistent_share,
            }
        )
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["edge_count", "total_strength"], ascending=[False, False]).reset_index(drop=True)
    return out


def _gct_viz_cluster_positions(clusters):
    preferred = [cluster for cluster in ["low", "medium", "high", "unassigned"] if cluster in clusters]
    remaining = [cluster for cluster in clusters if cluster not in preferred]
    ordered = preferred + remaining

    base_positions = {
        "low": (-1.15, -0.75),
        "medium": (0.0, 0.95),
        "high": (1.15, -0.75),
        "unassigned": (0.0, -1.35),
    }
    positions = {cluster: base_positions[cluster] for cluster in ordered if cluster in base_positions}

    extra = [cluster for cluster in ordered if cluster not in positions]
    if extra:
        angles = np.linspace(0.0, 2.0 * np.pi, len(extra), endpoint=False)
        for angle, cluster in zip(angles, extra):
            positions[cluster] = (1.45 * np.cos(angle), 1.45 * np.sin(angle))
    return positions


def _gct_viz_draw_cluster_supergraph(cluster_flow_df, node_stats):
    if cluster_flow_df.empty:
        print("Cluster supergraph skipped: no edges available.")
        return None, None

    clusters = sorted(
        set(cluster_flow_df["source_cluster"]).union(cluster_flow_df["target_cluster"]),
        key=lambda value: (["low", "medium", "high", "unassigned"].index(value) if value in ["low", "medium", "high", "unassigned"] else 99, value),
    )
    positions = _gct_viz_cluster_positions(clusters)

    cluster_node_stats = node_stats.groupby("vol_cluster", dropna=False).agg(
        node_count=("permno", "nunique"),
        total_out_strength=("out_strength", "sum"),
        total_in_strength=("in_strength", "sum"),
    ).reset_index().rename(columns={"vol_cluster": "cluster"})
    cluster_node_stats["node_size"] = _gct_viz_scale(
        cluster_node_stats["total_out_strength"] + cluster_node_stats["total_in_strength"],
        min_value=2200,
        max_value=4200,
        fallback=3000,
    )
    node_size_map = dict(zip(cluster_node_stats["cluster"], cluster_node_stats["node_size"]))

    edge_widths = _gct_viz_scale(
        cluster_flow_df["edge_count"],
        min_value=1.8,
        max_value=8.5,
        fallback=4.0,
    )

    fig, ax = plt.subplots(figsize=(11, 8))

    for cluster in clusters:
        x, y = positions[cluster]
        facecolor = GCT_VIZ_CLUSTER_COLORS.get(cluster, GCT_VIZ_CLUSTER_COLORS["unassigned"])
        node_count = int(cluster_node_stats.loc[cluster_node_stats["cluster"] == cluster, "node_count"].sum())
        ax.scatter(
            [x],
            [y],
            s=float(node_size_map.get(cluster, 2800.0)),
            color=facecolor,
            edgecolors="#1F1F1F",
            linewidths=1.6,
            alpha=0.96,
            zorder=4,
        )
        ax.text(
            x,
            y + 0.02,
            f"{cluster.title()}\n{node_count} nodes",
            ha="center",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="#111111",
            zorder=5,
        )

    pairs_seen = set()
    for idx, row in cluster_flow_df.iterrows():
        source = row["source_cluster"]
        target = row["target_cluster"]
        sx, sy = positions[source]
        tx, ty = positions[target]
        edge_color = GCT_VIZ_CLUSTER_COLORS.get(source, "#5B6574")
        linewidth = float(edge_widths[idx])
        persistence = row["persistent_share"]
        label = f"n={int(row['edge_count'])}\nmean s={row['mean_strength']:.1f}"
        if pd.notna(persistence):
            label += f"\npersist={persistence:.0%}"

        if source == target:
            start = (sx - 0.18, sy + 0.10)
            end = (sx + 0.18, sy + 0.10)
            loop = FancyArrowPatch(
                start,
                end,
                connectionstyle="arc3,rad=1.75",
                arrowstyle="-|>",
                mutation_scale=18,
                linewidth=linewidth,
                color=edge_color,
                alpha=0.78,
                zorder=3,
            )
            ax.add_patch(loop)
            ax.text(
                sx,
                sy + 0.58,
                label,
                ha="center",
                va="center",
                fontsize=10,
                color="#222222",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#D0D0D0", "alpha": 0.95},
                zorder=6,
            )
            continue

        pair_key = tuple(sorted([source, target]))
        curve_sign = 1.0 if pair_key not in pairs_seen else -1.0
        pairs_seen.add(pair_key)
        rad = 0.20 * curve_sign

        arrow = FancyArrowPatch(
            (sx, sy),
            (tx, ty),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>",
            mutation_scale=20,
            linewidth=linewidth,
            color=edge_color,
            alpha=0.75,
            shrinkA=34,
            shrinkB=34,
            zorder=2,
        )
        ax.add_patch(arrow)

        mx = 0.5 * (sx + tx)
        my = 0.5 * (sy + ty) + 0.22 * curve_sign
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=9.5,
            color="#222222",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#D0D0D0", "alpha": 0.92},
            zorder=6,
        )

    ax.set_title(
        "GCT Volatility-Cluster Supergraph\nNode size = total incident strength | Edge width = edge count",
        fontsize=15,
        fontweight="bold",
        pad=16,
    )
    ax.set_xlim(-1.85, 1.85)
    ax.set_ylim(-1.65, 1.75)
    ax.axis("off")
    _gct_viz_auto_save(fig, "GCT Volatility-Cluster Supergraph", "gct_volatility_cluster_supergraph.png")
    plt.show()
    return fig, ax


def _gct_viz_plot_leader_ego_gallery(graph, node_stats, top_n=4, max_out_neighbors=8, max_in_neighbors=4):
    if graph.number_of_edges() == 0:
        print("Leader ego-network gallery skipped: no edges available.")
        return None, None

    leaders = node_stats.sort_values(
        ["out_strength", "out_degree", "ticker"],
        ascending=[False, False, True],
    ).head(top_n)
    if leaders.empty:
        return None, None

    ncols = 2
    nrows = int(np.ceil(len(leaders) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 6 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, row in zip(axes, leaders.itertuples(index=False)):
        leader = int(row.permno)
        out_edges = sorted(
            graph.out_edges(leader, data=True),
            key=lambda edge: float(edge[2].get("strength", 0.0) or 0.0),
            reverse=True,
        )[:max_out_neighbors]
        in_edges = sorted(
            graph.in_edges(leader, data=True),
            key=lambda edge: float(edge[2].get("strength", 0.0) or 0.0),
            reverse=True,
        )[:max_in_neighbors]

        outgoing_nodes = [target for _, target, _ in out_edges]
        incoming_nodes = [source for source, _, _ in in_edges if source not in outgoing_nodes]
        neighbors = outgoing_nodes + incoming_nodes

        pos = {leader: (0.0, 0.0)}
        if neighbors:
            angles = np.linspace(0.0, 2.0 * np.pi, len(neighbors), endpoint=False)
            radius = 1.15
            for angle, node in zip(angles, neighbors):
                pos[node] = (radius * np.cos(angle), radius * np.sin(angle))

        nodes_to_draw = [leader] + neighbors
        node_colors = []
        node_sizes = []
        labels = {}
        for node in nodes_to_draw:
            cluster = graph.nodes[node].get("vol_cluster", "unassigned")
            node_colors.append(GCT_VIZ_CLUSTER_COLORS.get(cluster, GCT_VIZ_CLUSTER_COLORS["unassigned"]))
            if node == leader:
                node_sizes.append(2600.0)
            else:
                edge_strength = 0.0
                if graph.has_edge(leader, node):
                    edge_strength = max(edge_strength, float(graph[leader][node].get("strength", 0.0) or 0.0))
                if graph.has_edge(node, leader):
                    edge_strength = max(edge_strength, float(graph[node][leader].get("strength", 0.0) or 0.0))
                node_sizes.append(float(600.0 + 90.0 * edge_strength))
            labels[node] = graph.nodes[node].get("ticker", str(node))

        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=nodes_to_draw,
            node_color=node_colors,
            node_size=node_sizes,
            edgecolors="#202020",
            linewidths=1.3,
            ax=ax,
            alpha=0.97,
        )

        edge_widths = []
        edge_colors = []
        edge_list = []
        for source, target, data in out_edges + in_edges:
            edge_list.append((source, target))
            edge_widths.append(float(1.6 + 0.45 * float(data.get("strength", 0.0) or 0.0)))
            edge_colors.append(GCT_VIZ_CLUSTER_COLORS.get(graph.nodes[source].get("vol_cluster", "unassigned"), "#5B6574"))

        nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=edge_list,
            width=edge_widths,
            edge_color=edge_colors,
            alpha=0.78,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=20,
            connectionstyle="arc3,rad=0.08",
            min_source_margin=18,
            min_target_margin=16,
            ax=ax,
        )

        nx.draw_networkx_labels(
            graph,
            pos,
            labels=labels,
            font_size=9,
            font_weight="bold",
            font_color="#111111",
            ax=ax,
        )

        ax.set_title(
            f"{row.ticker}: ego network\nout-strength={row.out_strength:.1f} | out-degree={row.out_degree}",
            fontsize=12.5,
            fontweight="bold",
            pad=12,
        )
        ax.axis("off")

    for ax in axes[len(leaders):]:
        ax.axis("off")

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            markersize=9,
            markerfacecolor=color,
            markeredgecolor="#222222",
            linestyle="None",
            label=cluster.title(),
        )
        for cluster, color in GCT_VIZ_CLUSTER_COLORS.items()
    ]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Top GCT Transmitters: ego-network gallery", fontsize=15, fontweight="bold", y=1.03)
    fig.tight_layout()
    _gct_viz_auto_save(fig, "Top GCT Transmitters: ego-network gallery", "gct_top_transmitters_ego_gallery.png")
    plt.show()
    return fig, axes


def _gct_viz_node_order(node_stats, community_map):
    order_frame = node_stats.copy()
    order_frame["community_id"] = order_frame["permno"].map(community_map).fillna(-1).astype(int)
    cluster_rank = {"low": 0, "medium": 1, "high": 2, "unassigned": 3}
    order_frame["cluster_rank"] = order_frame["vol_cluster"].map(cluster_rank).fillna(99).astype(int)
    order_frame = order_frame.sort_values(
        ["cluster_rank", "community_id", "out_strength", "ticker"],
        ascending=[True, True, False, True],
    ).reset_index(drop=True)
    return order_frame


def _gct_viz_plot_clustered_heatmap(edge_df, order_frame):
    ordered_permnos = order_frame["permno"].tolist()
    ordered_tickers = order_frame["ticker"].tolist()
    ordered_clusters = order_frame["vol_cluster"].tolist()
    ordered_communities = order_frame["community_id"].tolist()

    matrix = pd.DataFrame(
        0.0,
        index=ordered_permnos,
        columns=ordered_permnos,
    )
    for row in edge_df.itertuples(index=False):
        if row.source_permno in matrix.index and row.target_permno in matrix.columns:
            matrix.loc[row.source_permno, row.target_permno] = float(row.strength or 0.0)

    values = matrix.to_numpy(dtype=float)
    positive = values[values > 0]
    vmax = float(np.quantile(positive, 0.98)) if positive.size else 1.0
    if vmax <= 0:
        vmax = 1.0

    fig, ax = plt.subplots(figsize=(13, 11))
    heatmap = ax.imshow(values, cmap="YlGnBu", aspect="auto", interpolation="nearest", vmin=0.0, vmax=vmax)
    colorbar = fig.colorbar(heatmap, ax=ax, fraction=0.03, pad=0.02)
    colorbar.set_label("Edge strength (-log10 p-value)", fontsize=10)

    tick_fontsize = 5.0 if len(ordered_tickers) > 45 else 6.5
    ax.set_xticks(np.arange(len(ordered_tickers)))
    ax.set_yticks(np.arange(len(ordered_tickers)))
    ax.set_xticklabels(ordered_tickers, rotation=90, fontsize=tick_fontsize)
    ax.set_yticklabels(ordered_tickers, fontsize=tick_fontsize)
    ax.set_xlabel("Follower / target node", fontsize=11, fontweight="bold")
    ax.set_ylabel("Leader / source node", fontsize=11, fontweight="bold")
    ax.set_title(
        "GCT clustered adjacency heatmap\nRows = leaders | Columns = followers",
        fontsize=15,
        fontweight="bold",
        pad=12,
    )

    for idx in range(1, len(order_frame)):
        if ordered_clusters[idx] != ordered_clusters[idx - 1]:
            ax.axhline(idx - 0.5, color="#202020", linewidth=1.6, alpha=0.75)
            ax.axvline(idx - 0.5, color="#202020", linewidth=1.6, alpha=0.75)
        elif ordered_communities[idx] != ordered_communities[idx - 1]:
            ax.axhline(idx - 0.5, color="white", linewidth=0.9, alpha=0.85)
            ax.axvline(idx - 0.5, color="white", linewidth=0.9, alpha=0.85)

    x_strip = np.array([mcolors.to_rgba(GCT_VIZ_CLUSTER_COLORS.get(cluster, "#9D9D9D")) for cluster in ordered_clusters])[None, :, :]
    y_strip = np.array([mcolors.to_rgba(GCT_VIZ_CLUSTER_COLORS.get(cluster, "#9D9D9D")) for cluster in ordered_clusters])[:, None, :]

    ax_top = ax.inset_axes([0.0, 1.01, 1.0, 0.03])
    ax_top.imshow(x_strip, aspect="auto")
    ax_top.axis("off")

    ax_left = ax.inset_axes([-0.045, 0.0, 0.03, 1.0])
    ax_left.imshow(y_strip, aspect="auto")
    ax_left.axis("off")

    fig.tight_layout()
    _gct_viz_auto_save(fig, "GCT clustered adjacency heatmap", "gct_clustered_adjacency_heatmap.png")
    plt.show()
    return fig, ax, matrix


def _gct_viz_embedding_positions(graph):
    undirected = _gct_viz_undirected_strength_graph(graph)
    try:
        pos0 = nx.spectral_layout(undirected, weight="strength", scale=1.0)
        pos = nx.spring_layout(
            undirected,
            pos=pos0,
            seed=42,
            k=1.25 / np.sqrt(max(undirected.number_of_nodes(), 1)),
            weight="strength",
            iterations=200,
        )
    except Exception:
        pos = nx.spring_layout(
            undirected,
            seed=42,
            k=1.25 / np.sqrt(max(undirected.number_of_nodes(), 1)),
            weight="strength",
            iterations=200,
        )
    return pos


def _gct_viz_plot_embedding_view(graph, node_stats, community_map, top_edge_share=0.18):
    if graph.number_of_edges() == 0:
        print("Embedding/community view skipped: no edges available.")
        return None, None

    edge_rows = []
    for source, target, data in graph.edges(data=True):
        edge_rows.append(
            {
                "source": source,
                "target": target,
                "strength": float(data.get("strength", 0.0) or 0.0),
            }
        )
    edge_frame = pd.DataFrame(edge_rows)
    keep_n = int(np.clip(round(len(edge_frame) * float(top_edge_share)), 30, 120))
    keep_n = min(keep_n, len(edge_frame))
    edge_frame = edge_frame.sort_values("strength", ascending=False).head(keep_n).reset_index(drop=True)
    subgraph = nx.DiGraph()
    subgraph.add_nodes_from(graph.nodes(data=True))
    for row in edge_frame.itertuples(index=False):
        subgraph.add_edge(int(row.source), int(row.target), strength=float(row.strength))

    pos = _gct_viz_embedding_positions(subgraph)
    draw_nodes = list(subgraph.nodes())
    draw_edges = list(subgraph.edges())

    node_stats = node_stats.copy()
    node_stats["community_id"] = node_stats["permno"].map(community_map).fillna(-1).astype(int)
    community_ids = sorted(node_stats["community_id"].unique())
    cmap = plt.cm.get_cmap("tab20", max(len(community_ids), 1))
    community_color_map = {community_id: cmap(idx) for idx, community_id in enumerate(community_ids)}

    node_facecolors = [community_color_map.get(community_map.get(node, -1), (0.7, 0.7, 0.7, 1.0)) for node in draw_nodes]
    node_edgecolors = [
        GCT_VIZ_CLUSTER_COLORS.get(subgraph.nodes[node].get("vol_cluster", "unassigned"), GCT_VIZ_CLUSTER_COLORS["unassigned"])
        for node in draw_nodes
    ]

    node_strength_map = dict(zip(node_stats["permno"], node_stats["out_strength"] + node_stats["in_strength"]))
    node_sizes = _gct_viz_scale(
        [node_strength_map.get(node, 0.0) for node in draw_nodes],
        min_value=350.0,
        max_value=1600.0,
        fallback=700.0,
    )

    fig, ax = plt.subplots(figsize=(13.5, 10))
    nx.draw_networkx_edges(
        subgraph,
        pos,
        edgelist=draw_edges,
        width=_gct_viz_scale(edge_frame["strength"], min_value=0.8, max_value=4.6, fallback=2.0),
        edge_color="#7A8797",
        alpha=0.28,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=14,
        connectionstyle="arc3,rad=0.05",
        ax=ax,
    )

    nx.draw_networkx_nodes(
        subgraph,
        pos,
        nodelist=draw_nodes,
        node_color=node_facecolors,
        node_size=node_sizes,
        edgecolors=node_edgecolors,
        linewidths=2.0,
        alpha=0.96,
        ax=ax,
    )

    label_nodes = node_stats.sort_values(
        ["out_strength", "pagerank", "ticker"],
        ascending=[False, False, True],
    ).head(12)["permno"].tolist()
    label_map = {
        node: subgraph.nodes[node].get("ticker", str(node))
        for node in label_nodes
        if node in subgraph.nodes
    }
    nx.draw_networkx_labels(
        subgraph,
        pos,
        labels=label_map,
        font_size=9,
        font_weight="bold",
        font_color="#111111",
        ax=ax,
    )

    cluster_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            markersize=9,
            markerfacecolor="white",
            markeredgewidth=2.0,
            markeredgecolor=color,
            linestyle="None",
            label=f"{cluster.title()} border",
        )
        for cluster, color in GCT_VIZ_CLUSTER_COLORS.items()
    ]
    ax.legend(handles=cluster_handles, loc="upper left", frameon=True, facecolor="white", title="Volatility cluster")

    ax.set_title(
        "GCT community / embedding view\nFace color = community | Border = volatility cluster | Edges = strongest subset",
        fontsize=15,
        fontweight="bold",
        pad=12,
    )
    ax.axis("off")
    _gct_viz_auto_save(fig, "GCT community / embedding view", "gct_community_embedding_view.png")
    plt.show()
    return fig, ax


def _gct_viz_community_summary(node_stats, community_map):
    out = node_stats.copy()
    out["community_id"] = out["permno"].map(community_map).fillna(-1).astype(int)
    if out.empty:
        return out

    community_rows = []
    for community_id, group in out.groupby("community_id", dropna=False):
        cluster_mode = group["vol_cluster"].mode()
        top_row = group.sort_values(["out_strength", "pagerank"], ascending=[False, False]).iloc[0]
        community_rows.append(
            {
                "community_id": int(community_id),
                "n_nodes": int(len(group)),
                "dominant_cluster": cluster_mode.iloc[0] if len(cluster_mode) else "unassigned",
                "top_hub": top_row["ticker"],
                "sum_out_strength": float(group["out_strength"].sum()),
                "mean_pagerank": float(group["pagerank"].mean()),
            }
        )
    return pd.DataFrame(community_rows).sort_values(
        ["n_nodes", "sum_out_strength"], ascending=[False, False]
    ).reset_index(drop=True)


gct_viz_nodes = _gct_viz_build_node_table()
gct_viz_nodes, gct_viz_edges = _gct_viz_standardize_edge_table(gct_viz_nodes)
gct_viz_graph = _gct_viz_build_graph(gct_viz_nodes, gct_viz_edges)
gct_viz_node_stats = _gct_viz_node_summary(gct_viz_graph)
gct_viz_community_map, gct_viz_communities, gct_viz_modularity = _gct_viz_detect_communities(gct_viz_graph)
gct_viz_node_stats["community_id"] = gct_viz_node_stats["permno"].map(gct_viz_community_map).fillna(-1).astype(int)
gct_viz_cluster_flow = _gct_viz_cluster_supergraph_df(gct_viz_edges)
gct_viz_order_frame = _gct_viz_node_order(gct_viz_node_stats, gct_viz_community_map)
gct_viz_community_summary_df = _gct_viz_community_summary(gct_viz_node_stats, gct_viz_community_map)

gct_viz_overview = pd.DataFrame(
    [
        {
            "n_nodes": int(gct_viz_graph.number_of_nodes()),
            "n_edges": int(gct_viz_graph.number_of_edges()),
            "density": float(nx.density(gct_viz_graph)) if gct_viz_graph.number_of_nodes() > 1 else 0.0,
            "n_communities": int(len(gct_viz_communities)),
            "modularity": float(gct_viz_modularity) if pd.notna(gct_viz_modularity) else np.nan,
            "persistent_threshold": float(GCT_VIZ_PERSISTENT_MIN),
        }
    ]
)

display(gct_viz_overview)
display(gct_viz_cluster_flow)
_ = _gct_viz_draw_cluster_supergraph(gct_viz_cluster_flow, gct_viz_node_stats)
_ = _gct_viz_plot_leader_ego_gallery(gct_viz_graph, gct_viz_node_stats, top_n=4, max_out_neighbors=8, max_in_neighbors=4)
_, _, gct_viz_adjacency_matrix = _gct_viz_plot_clustered_heatmap(gct_viz_edges, gct_viz_order_frame)
_ = _gct_viz_plot_embedding_view(gct_viz_graph, gct_viz_node_stats, gct_viz_community_map, top_edge_share=0.18)

display(
    gct_viz_node_stats.loc[
        :,
        ["ticker", "vol_cluster", "community_id", "out_degree", "in_degree", "out_strength", "in_strength", "pagerank"],
    ].sort_values(["out_strength", "pagerank"], ascending=[False, False]).head(12).reset_index(drop=True)
)
display(gct_viz_community_summary_df)

gct_viz_bundle = {
    "overview": gct_viz_overview,
    "node_stats": gct_viz_node_stats,
    "cluster_flow": gct_viz_cluster_flow,
    "community_summary": gct_viz_community_summary_df,
    "adjacency_matrix": gct_viz_adjacency_matrix,
    "community_map": gct_viz_community_map,
}
