# %% [markdown]
# # Neural Granger + PCMCI+ Trading Pipeline (RNN / SLURM)
# 
# This fork keeps the RNN / Neural Granger execution path from the full notebook and preserves the same shared preprocessing, evaluation, and `rnn_*` artifact schema so later comparisons against GCT and the MLP fork stay aligned.
# 

# %% [markdown]
# ## Cluster Planning Note
# 
# ### Recommended Cluster Ask
# - Request SLURM arrays rather than distributed training. This workload is many independent pair and rolling-window jobs, so `1 GPU per shard` is the right model.
# - Ask whether we can run `8-16` concurrent GPU array tasks on `A100` or `H100` nodes.
# - Ask for `8-16` CPU cores per GPU task so post-processing, caching, and bundle construction do not bottleneck the GPU stage.
# - Ask for node-local scratch via `$SLURM_TMPDIR`; this notebook now supports hybrid cache routing and benefits from local scratch for hot intermediates.
# - Ask for one short benchmark allocation on real `A100` / `H100` hardware to tune `bf16`, `tf32`, permutation batch sizes, multi-fit size, and `torch.compile`.
# 
# ### Current Runtime Estimate
# - These estimates assume the current `full` profile, the current cleaned dataset, the current fixed universe, and a single-GPU cold-cache run.
# - Expected single-GPU runtime is about `24-48h` on an `A100` and about `16-32h` on an `H100`.
# - With `8` GPU shards, expected wall-clock is about `4-10h` on `A100` and about `3-7h` on `H100`.
# - With `16` GPU shards, expected wall-clock is about `2-6h` on `A100` and about `1.5-4h` on `H100`.
# 
# ### Local Smoke Trial
# - Set `RUN_PROFILE = "smoke"` for a much smaller end-to-end sanity run on a MacBook.
# - The smoke profile uses `auto` device selection, shrinks the universe and rolling windows, and reduces RNN permutations, epochs, random baselines, and bootstrap resamples while still exercising the full notebook flow.
# 
# ### How This Notebook Runs
# 1. Load the cleaned stock panel, apply identity and exclusion rules, and select a fixed universe on the training sample.
# 2. Build pair return panels and run Neural Granger RNN tests on ordered asset pairs.
# 3. For each pair, sweep the configured lag range, fit restricted and unrestricted GRU models, and use permutation testing to decide whether to keep the directed edge.
# 4. Repeat the RNN edge-discovery stage over rolling windows (`252` days with `21`-day steps in the current full profile) to build the dynamic network.
# 5. Build trading bundles, forward-evaluation outputs, stress tests, cost sweeps, and award-analysis tables from the discovered edges.
# 6. In the current setup, the rolling-window RNN discovery stage is the main runtime driver by far.
# 
# ### Optimizations Already Implemented
# - Pair sharding now propagates through the rolling-window and award/sweep rebuild paths.
# - Pair sharding now happens before pair DataFrames are materialized, so each shard only builds its own jobs.
# - Hybrid cache routing is enabled: reusable artifacts stay on shared storage while hot intermediates can use `$SLURM_TMPDIR`.
# - Pair signal artifacts are cached separately from delay and trading-cost logic, so robustness variants reuse expensive signal builds.
# - Post-processing bundle construction can parallelize safely across CPU workers when the work is deterministic or when the required signal artifacts are already cached.
# - Award-analysis subset runs reuse the already-built full bundle instead of rebuilding from scratch when the requested edge set is a true subset.
# - An equivalence harness was added outside the notebook so future optimizations can be checked against baseline outputs.
# 
# ### Biggest Remaining Speed Lever
# - The biggest remaining performance item is real `A100` / `H100` tuning for `bf16`, `tf32`, permutation batch size, multi-fit size, and `torch.compile`.
# - That tuning needs actual cluster GPU access; the structural speedups that do not intentionally change outputs are already in place.
# 

# %%
#python packages
from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_squared_error
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from scipy.stats import f as f_dist
from scipy.stats import t as t_dist


try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None
    nn = None

try:
    from IPython.display import display
except Exception:
    def display(x):
        print(x)

import hashlib
import inspect
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

try:
    from joblib import Parallel, delayed
except Exception:
    Parallel = None
    delayed = None

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
from IPython.display import display

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import inspect
from tigramite.pcmci import PCMCI
from tigramite import data_processing as pp

from tigramite.independence_tests.parcorr import ParCorr

from joblib import Parallel, delayed

# %%



# %%



def _normalize_asset_index(asset_ids) -> pd.Index:
    return pd.Index(pd.Series(asset_ids).dropna().astype(int).unique(), name="PERMNO")


def _resolve_available_cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return max(1, int(os.cpu_count() or 1))


def resolve_neural_post_cpu_workers(workers=None, reserve=None) -> int:
    worker_value = globals().get("NEURAL_POST_CPU_WORKERS", None) if workers is None else workers
    reserve_cores = max(0, int(globals().get("NEURAL_POST_CPU_RESERVE", 1) if reserve is None else reserve))
    if worker_value is not None:
        return max(1, int(worker_value))

    slurm_value = (
        os.environ.get("SLURM_CPUS_PER_TASK")
        or os.environ.get("SLURM_CPUS_ON_NODE")
        or os.environ.get("SLURM_JOB_CPUS_PER_NODE")
    )
    if slurm_value:
        token = str(slurm_value).split("(")[0].split(",")[0].strip()
        if token.isdigit():
            return max(1, int(token) - reserve_cores)

    cpu_count = _resolve_available_cpu_count()
    auto_cap = 4 if bool(globals().get("IN_COLAB", False)) else 8
    return max(1, min(auto_cap, cpu_count - reserve_cores))


def resolve_neural_post_cpu_backend(backend=None) -> str:
    value = globals().get("NEURAL_POST_CPU_BACKEND", "loky") if backend is None else backend
    value = str(value).strip().lower()
    return value if value else "loky"


def resolve_neural_post_cpu_chunk_size(n_items, workers=None, chunk_size=None) -> int:
    explicit = globals().get("NEURAL_POST_CPU_CHUNK_SIZE", None) if chunk_size is None else chunk_size
    if explicit is not None:
        return max(1, int(explicit))
    n_items = max(0, int(n_items))
    if n_items <= 1:
        return 1
    worker_count = max(1, resolve_neural_post_cpu_workers(workers))
    return max(1, int(np.ceil(n_items / max(1, worker_count * 2))))


def _chunk_post_stage_items(items, chunk_size):
    chunk_size = max(1, int(chunk_size))
    for start in range(0, len(items), chunk_size):
        yield items[start:start + chunk_size]


def _run_post_stage_jobs_parallel(items, worker_fn, workers=None, backend=None):
    items = list(items)
    if not items:
        return []

    worker_count = max(1, resolve_neural_post_cpu_workers(workers))
    if worker_count <= 1 or len(items) <= 1:
        return [worker_fn(item) for item in items]

    try:
        from joblib import Parallel, delayed
    except Exception:
        return [worker_fn(item) for item in items]

    backend_name = resolve_neural_post_cpu_backend(backend)
    try:
        return Parallel(n_jobs=worker_count, backend=backend_name)(
            delayed(worker_fn)(item) for item in items
        )
    except Exception as exc:
        warnings.warn(
            f"Post-neural CPU parallelism unavailable ({exc}); falling back to sequential execution.",
            RuntimeWarning,
            stacklevel=2,
        )
        return [worker_fn(item) for item in items]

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


def _resolve_cache_root_value(root_value, default_root="paper_outputs/cache") -> Path:
    root = Path(default_root if root_value in (None, "") else root_value)
    if not root.is_absolute():
        root = Path.cwd() / root
    root.mkdir(parents=True, exist_ok=True)
    return root



def resolve_cache_storage_mode(namespace=None, stage=None, fixed_name=None, cluster_mode=None) -> str:
    mode_name = str(globals().get("CLUSTER_CACHE_MODE", "shared") if cluster_mode is None else cluster_mode).strip().lower()
    if mode_name not in {"shared", "slurm_tmpdir", "hybrid"}:
        raise ValueError(f"Unsupported CLUSTER_CACHE_MODE: {mode_name!r}")

    if mode_name == "shared":
        return "shared"
    if mode_name == "slurm_tmpdir":
        return "slurm_tmpdir" if os.environ.get("SLURM_TMPDIR") else "shared"

    if fixed_name is not None:
        return "shared"

    stage_name = str(stage).strip().lower() if stage is not None else ""
    namespace_name = str(namespace).strip().lower() if namespace is not None else ""
    local_stages = {
        str(value).strip().lower()
        for value in globals().get("CACHE_HYBRID_LOCAL_STAGES", ("window_pair_panels",))
    }
    local_namespaces = {
        str(value).strip().lower()
        for value in globals().get("CACHE_HYBRID_LOCAL_NAMESPACES", ())
    }
    use_local = stage_name in local_stages or namespace_name in local_namespaces
    return "slurm_tmpdir" if use_local and os.environ.get("SLURM_TMPDIR") else "shared"



def resolve_cache_root(default_root="paper_outputs/cache", *, namespace=None, stage=None, fixed_name=None, storage_mode=None) -> Path:
    storage_mode_name = resolve_cache_storage_mode(
        namespace=namespace,
        stage=stage,
        fixed_name=fixed_name,
    ) if storage_mode is None else str(storage_mode).strip().lower()

    if storage_mode_name == "slurm_tmpdir":
        root_value = globals().get("CACHE_LOCAL_ROOT", None)
        if root_value in (None, ""):
            tmpdir = os.environ.get("SLURM_TMPDIR")
            if tmpdir:
                root_value = str(Path(tmpdir) / str(globals().get("SLURM_TMP_CACHE_SUBDIR", "neural_granger_rnn_cache")))
        if root_value in (None, ""):
            root_value = globals().get("CACHE_SHARED_ROOT", globals().get("CACHE_ROOT", default_root))
        return _resolve_cache_root_value(root_value, default_root=default_root)

    shared_root_value = globals().get("CACHE_SHARED_ROOT", globals().get("CACHE_ROOT", default_root))
    return _resolve_cache_root_value(shared_root_value, default_root=default_root)



def resolve_cache_search_roots(default_root="paper_outputs/cache", *, namespace=None, stage=None, fixed_name=None):
    primary_root = resolve_cache_root(
        default_root=default_root,
        namespace=namespace,
        stage=stage,
        fixed_name=fixed_name,
    )
    roots = [primary_root]
    if bool(globals().get("CACHE_READ_SHARED_FALLBACK", True)):
        shared_root = resolve_cache_root(default_root=default_root, storage_mode="shared")
        if str(shared_root) not in {str(root) for root in roots}:
            roots.append(shared_root)
    return roots


def _cache_file_fingerprint(path_like):
    if path_like in (None, ""):
        return None
    path = Path(path_like)
    if not path.is_absolute():
        path = Path.cwd() / path
    payload = {"path": str(path)}
    try:
        stat = path.stat()
    except OSError:
        payload["exists"] = False
        return payload
    payload.update({
        "exists": True,
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    })
    return payload



def _cache_jsonable(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(value))
    if isinstance(value, (pd.Timedelta, np.timedelta64)):
        return str(pd.Timedelta(value))
    if isinstance(value, pd.Index):
        return [_cache_jsonable(v) for v in value.tolist()]
    if isinstance(value, pd.Series):
        return [_cache_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.ndarray):
        return [_cache_jsonable(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _cache_jsonable(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, set):
        return [_cache_jsonable(v) for v in sorted(value, key=lambda item: str(item))]
    if isinstance(value, (list, tuple)):
        return [_cache_jsonable(v) for v in value]
    return str(value)



def _build_cache_manifest(namespace, stage, metadata, cache_key, data_path: Path, fixed_name=None):
    return {
        "cache_version": str(globals().get("CACHE_VERSION", "artifact_v1")),
        "namespace": str(namespace),
        "stage": str(stage),
        "cache_key": str(cache_key),
        "fixed_name": fixed_name,
        "storage_mode": resolve_cache_storage_mode(namespace=namespace, stage=stage, fixed_name=fixed_name),
        "data_path": str(data_path),
        "created_at_utc": pd.Timestamp.utcnow().isoformat(),
        "metadata": _cache_jsonable(metadata),
    }


def _resolve_cache_artifact_spec(namespace, stage, metadata, fixed_name=None):
    cache_root = resolve_cache_root(namespace=namespace, stage=stage, fixed_name=fixed_name)
    search_roots = resolve_cache_search_roots(namespace=namespace, stage=stage, fixed_name=fixed_name)

    if fixed_name is None:
        payload = {
            "cache_version": str(globals().get("CACHE_VERSION", "artifact_v1")),
            "namespace": str(namespace),
            "stage": str(stage),
            "metadata": _cache_jsonable(metadata),
        }
        cache_key = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:24]
        relative_path = Path(str(namespace)) / str(stage) / f"{cache_key}.pkl"
    else:
        cache_key = Path(str(fixed_name)).stem
        relative_path = Path(str(fixed_name))

    data_path = cache_root / relative_path
    manifest_path = data_path.with_suffix(".json")
    search_paths = [root / relative_path for root in search_roots]
    return {
        "cache_key": cache_key,
        "cache_root": cache_root,
        "search_roots": search_roots,
        "relative_path": relative_path,
        "data_path": data_path,
        "manifest_path": manifest_path,
        "search_paths": search_paths,
    }


def load_cached_result(namespace,
                       stage,
                       metadata,
                       *,
                       fixed_name=None,
                       verbose=None):
    verbose = bool(globals().get("CACHE_VERBOSE", True) if verbose is None else verbose)
    spec = _resolve_cache_artifact_spec(namespace, stage, metadata, fixed_name=fixed_name)
    for candidate_root, candidate_path in zip(spec["search_roots"], spec["search_paths"]):
        if not candidate_path.exists():
            continue
        with candidate_path.open("rb") as handle:
            result = pickle.load(handle)
        if verbose:
            try:
                rel_path = candidate_path.relative_to(candidate_root)
            except ValueError:
                rel_path = candidate_path
            suffix = " [shared fallback]" if candidate_path != spec["data_path"] else ""
            print(f"[cache hit] {rel_path}{suffix}")
        return True, result
    return False, None


def write_cached_result(namespace,
                        stage,
                        metadata,
                        result,
                        *,
                        fixed_name=None,
                        use_cache=True,
                        verbose=None):
    use_cache = bool(use_cache)
    verbose = bool(globals().get("CACHE_VERBOSE", True) if verbose is None else verbose)
    if not use_cache:
        return result

    spec = _resolve_cache_artifact_spec(namespace, stage, metadata, fixed_name=fixed_name)
    spec["data_path"].parent.mkdir(parents=True, exist_ok=True)
    with spec["data_path"].open("wb") as handle:
        pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
    manifest = _build_cache_manifest(namespace, stage, metadata, spec["cache_key"], spec["data_path"], fixed_name=fixed_name)
    with spec["manifest_path"].open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    if verbose:
        try:
            rel_path = spec["data_path"].relative_to(spec["cache_root"])
        except ValueError:
            rel_path = spec["data_path"]
        print(f"[cache saved] {rel_path}")
    return result



def cache_result(namespace,
                 stage,
                 metadata,
                 compute_fn,
                 *,
                 fixed_name=None,
                 use_cache=None,
                 force=None,
                 verbose=None):
    use_cache = bool(globals().get("CACHE_ENABLE", True) if use_cache is None else use_cache)
    force = bool(globals().get("CACHE_FORCE_RECOMPUTE", False) if force is None else force)
    verbose = bool(globals().get("CACHE_VERBOSE", True) if verbose is None else verbose)
    cache_root = resolve_cache_root(namespace=namespace, stage=stage, fixed_name=fixed_name)
    search_roots = resolve_cache_search_roots(namespace=namespace, stage=stage, fixed_name=fixed_name)

    if fixed_name is None:
        payload = {
            "cache_version": str(globals().get("CACHE_VERSION", "artifact_v1")),
            "namespace": str(namespace),
            "stage": str(stage),
            "metadata": _cache_jsonable(metadata),
        }
        cache_key = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:24]
        relative_path = Path(str(namespace)) / str(stage) / f"{cache_key}.pkl"
    else:
        cache_key = Path(str(fixed_name)).stem
        relative_path = Path(str(fixed_name))

    data_path = cache_root / relative_path
    manifest_path = data_path.with_suffix(".json")
    search_paths = [root / relative_path for root in search_roots]

    data_path.parent.mkdir(parents=True, exist_ok=True)

    if use_cache and not force:
        for candidate_root, candidate_path in zip(search_roots, search_paths):
            if not candidate_path.exists():
                continue
            with candidate_path.open("rb") as handle:
                result = pickle.load(handle)
            if verbose:
                try:
                    rel_path = candidate_path.relative_to(candidate_root)
                except ValueError:
                    rel_path = candidate_path
                suffix = " [shared fallback]" if candidate_path != data_path else ""
                print(f"[cache hit] {rel_path}{suffix}")
            return result

    result = compute_fn()

    if use_cache:
        with data_path.open("wb") as handle:
            pickle.dump(result, handle, protocol=pickle.HIGHEST_PROTOCOL)
        manifest = _build_cache_manifest(namespace, stage, metadata, cache_key, data_path, fixed_name=fixed_name)
        with manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
        if verbose:
            try:
                rel_path = data_path.relative_to(cache_root)
            except ValueError:
                rel_path = data_path
            print(f"[cache saved] {rel_path}")

    return result



def save_named_cache_bundle(bundle, bundle_name, metadata=None, *, verbose=None):
    if not bool(globals().get("CACHE_ENABLE", True)):
        return None
    if not bool(globals().get("CACHE_SAVE_AWARD_RESULTS", True)):
        return None

    verbose = bool(globals().get("CACHE_VERBOSE", True) if verbose is None else verbose)
    file_name = str(bundle_name)
    if not file_name.endswith(".pkl"):
        file_name = f"{file_name}.pkl"
    cache_root = resolve_cache_root(namespace="named_bundle", stage="bundle", fixed_name=file_name)
    data_path = cache_root / file_name
    manifest_path = data_path.with_suffix(".json")
    data_path.parent.mkdir(parents=True, exist_ok=True)

    with data_path.open("wb") as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
    manifest = _build_cache_manifest("named_bundle", "bundle", metadata or {}, Path(file_name).stem, data_path, fixed_name=file_name)
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)

    if verbose:
        try:
            rel_path = data_path.relative_to(cache_root)
        except ValueError:
            rel_path = data_path
        print(f"[cache saved] {rel_path}")
    return data_path



def load_named_cache_bundle(bundle_name):
    file_name = str(bundle_name)
    if not file_name.endswith(".pkl"):
        file_name = f"{file_name}.pkl"
    for cache_root in resolve_cache_search_roots(namespace="named_bundle", stage="bundle", fixed_name=file_name):
        data_path = cache_root / file_name
        if not data_path.exists():
            continue
        with data_path.open("rb") as handle:
            return pickle.load(handle)
    return None


def resolve_artifact_root(default_root="paper_outputs") -> Path:
    root_value = globals().get("ARTIFACT_ROOT", default_root)
    root = Path(root_value)
    if not root.is_absolute():
        root = Path.cwd() / root
    root.mkdir(parents=True, exist_ok=True)
    return root


def run_storage_smell_test(strict=None,
                           verbose=True,
                           include_artifact_root=True):
    strict_mode = bool(globals().get("STORAGE_SMELL_TEST_STRICT", True) if strict is None else strict)
    job_id = str(
        os.environ.get("SLURM_JOB_ID")
        or os.environ.get("SLURM_JOBID")
        or "no_slurm_job"
    )
    host_name = str(os.environ.get("HOSTNAME") or os.uname().nodename)
    stamp = pd.Timestamp.utcnow().strftime("%Y%m%dT%H%M%SZ")

    checks = [
        {
            "label": "shared_pair_panels",
            "namespace": "neural_shared_inputs",
            "stage": "pair_panels",
        },
        {
            "label": "dynamic_window_pair_panels",
            "namespace": "neural_dynamic_inputs",
            "stage": "window_pair_panels",
        },
        {
            "label": "pair_signal_artifacts",
            "namespace": "pair_strategy_signals",
            "stage": "pair_signal_artifacts",
        },
    ]
    if include_artifact_root:
        checks.append(
            {
                "label": "artifact_root",
                "namespace": None,
                "stage": None,
            }
        )

    results = []
    if verbose:
        print(
            f"[storage smoke] start | job_id={job_id} | cluster_cache_mode={globals().get('CLUSTER_CACHE_MODE', 'shared')}",
            flush=True,
        )

    for spec in checks:
        label = str(spec["label"])
        namespace = spec["namespace"]
        stage = spec["stage"]
        if label == "artifact_root":
            storage_mode = "artifact_root"
            root = resolve_artifact_root()
            marker_dir = root / "_storage_smoke"
        else:
            storage_mode = resolve_cache_storage_mode(namespace=namespace, stage=stage)
            root = resolve_cache_root(namespace=namespace, stage=stage)
            marker_dir = root / str(namespace) / str(stage) / "_storage_smoke"

        marker_path = marker_dir / f"{label}_{job_id}_{stamp}.json"
        payload = {
            "label": label,
            "job_id": job_id,
            "host": host_name,
            "cwd": str(Path.cwd()),
            "storage_mode": storage_mode,
            "root": str(root),
            "marker_path": str(marker_path),
            "timestamp_utc": stamp,
            "cluster_cache_mode": str(globals().get("CLUSTER_CACHE_MODE", "shared")),
            "slurm_tmpdir": str(os.environ.get("SLURM_TMPDIR", "")),
        }

        ok = False
        error_message = ""
        try:
            marker_dir.mkdir(parents=True, exist_ok=True)
            with marker_path.open("w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
            with marker_path.open("r", encoding="utf-8") as handle:
                observed = json.load(handle)
            ok = observed == payload
            if not ok:
                error_message = "marker round-trip payload mismatch"
        except Exception as exc:
            error_message = f"{type(exc).__name__}: {exc}"

        results.append(
            {
                "label": label,
                "storage_mode": storage_mode,
                "root": str(root),
                "marker_path": str(marker_path),
                "ok": bool(ok),
                "error": error_message,
            }
        )

        if verbose:
            status = "PASS" if ok else "FAIL"
            detail = f" | error={error_message}" if error_message else ""
            print(
                f"[storage smoke] {status} | {label} | mode={storage_mode} | path={marker_path}{detail}",
                flush=True,
            )

    report = pd.DataFrame(results)
    if verbose:
        print(
            f"[storage smoke] summary | passed={int(report['ok'].sum())} | failed={int((~report['ok']).sum())}",
            flush=True,
        )

    failing = report.loc[~report["ok"]].copy()
    if strict_mode and len(failing):
        fail_labels = ", ".join(failing["label"].astype(str).tolist())
        raise RuntimeError(f"Storage smell test failed for: {fail_labels}")
    return report



def _artifact_slug(value) -> str:
    text = str(value).strip().lower()
    chars = [ch if ch.isalnum() else '_' for ch in text]
    slug = ''.join(chars)
    while '__' in slug:
        slug = slug.replace('__', '_')
    return slug.strip('_') or 'artifact'



def _coerce_export_series(value) -> pd.Series | None:
    if value is None:
        return None
    if isinstance(value, pd.Series):
        series = pd.to_numeric(value, errors="coerce")
    elif isinstance(value, pd.DataFrame) and value.shape[1] == 1:
        series = pd.to_numeric(value.iloc[:, 0], errors="coerce")
    else:
        return None
    series = pd.Series(series, copy=False).dropna()
    if len(series) == 0:
        return None
    try:
        return series.sort_index()
    except TypeError:
        return None



def _series_dict_to_frame(series_map) -> pd.DataFrame:
    if not isinstance(series_map, dict):
        return pd.DataFrame()
    clean = {}
    index_kind = None
    for key, value in series_map.items():
        series = _coerce_export_series(value)
        if series is None:
            continue
        current_kind = pd.api.types.infer_dtype(series.index, skipna=True)
        if index_kind is None:
            index_kind = current_kind
        elif current_kind != index_kind:
            continue
        clean[str(key)] = series
    if not clean:
        return pd.DataFrame()
    try:
        frame = pd.concat(clean, axis=1)
    except Exception:
        return pd.DataFrame()
    try:
        return frame.sort_index()
    except TypeError:
        return frame



def _export_bundle_dataframes(bundle: dict, tables_dir: Path, series_dir: Path) -> dict:
    exported = {
        "table_files": [],
        "series_files": [],
    }
    if not isinstance(bundle, dict):
        return exported

    tables_dir.mkdir(parents=True, exist_ok=True)
    series_dir.mkdir(parents=True, exist_ok=True)

    for key, value in bundle.items():
        safe_key = _artifact_slug(key)
        if isinstance(value, pd.DataFrame):
            path = tables_dir / f"{safe_key}.csv"
            value.to_csv(path, index=True)
            exported["table_files"].append(str(path))
        elif isinstance(value, pd.Series):
            path = series_dir / f"{safe_key}.csv"
            value.to_frame(name=str(key)).to_csv(path, index=True)
            exported["series_files"].append(str(path))
        elif isinstance(value, dict):
            frame = _series_dict_to_frame(value)
            if not frame.empty:
                path = series_dir / f"{safe_key}.csv"
                frame.to_csv(path, index=True)
                exported["series_files"].append(str(path))
    return exported



def _save_cumulative_return_figure(series_map,
                                   output_path: Path,
                                   title: str,
                                   include_labels=None,
                                   ylabel: str = "Cumulative Growth of $1",
                                   xlabel: str = "Date",
                                   legend_title: str = "Portfolio / Benchmark",
                                   label_map=None) -> Path | None:
    frame = _series_dict_to_frame(series_map)
    if frame.empty:
        return None

    labels = [str(label) for label in (include_labels or frame.columns.tolist()) if str(label) in frame.columns]
    if not labels:
        return None

    frame = frame.loc[:, labels].dropna(how="any")
    if frame.empty:
        return None

    import matplotlib.pyplot as plt

    display_map = {}
    display_map.update(globals().get("DISPLAY_LABEL_MAP", {}))
    if label_map:
        display_map.update(dict(label_map))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 6))
    for label in labels:
        series = pd.Series(frame[label], dtype=float)
        ax.plot(series.index, (1.0 + series).cumprod().values, linewidth=2.0, label=display_map.get(label, label.replace("_", " ")))
    ax.set_title(str(title), fontsize=14, fontweight="bold")
    ax.set_xlabel(str(xlabel))
    ax.set_ylabel(str(ylabel))
    ax.grid(alpha=0.3)
    ax.legend(loc="best", title=str(legend_title))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path



def export_award_run_artifacts(bundle,
                               method_label,
                               metadata=None,
                               *,
                               figure_specs=None,
                               verbose=None):
    verbose = bool(globals().get("CACHE_VERBOSE", True) if verbose is None else verbose)
    if bundle is None or not isinstance(bundle, dict):
        return None

    artifact_root = resolve_artifact_root()
    runs_root = artifact_root / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    method_slug = _artifact_slug(method_label)
    run_stamp = pd.Timestamp.utcnow().strftime("%Y%m%d_%H%M%SZ")
    run_dir = runs_root / f"{method_slug}_{run_stamp}"
    tables_dir = run_dir / "tables"
    series_dir = run_dir / "series"
    figures_dir = run_dir / "figures"
    for path in [run_dir, tables_dir, series_dir, figures_dir]:
        path.mkdir(parents=True, exist_ok=True)

    bundle_path = run_dir / f"{method_slug}_award_results.pkl"
    with bundle_path.open("wb") as handle:
        pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)

    export_summary = _export_bundle_dataframes(bundle, tables_dir, series_dir)

    figure_files = []
    for spec in (figure_specs or []):
        if not isinstance(spec, dict):
            continue
        file_name = str(spec.get("file_name", f"{method_slug}_cumulative_returns.png"))
        fig_path = figures_dir / file_name
        saved = _save_cumulative_return_figure(
            bundle.get("series_map_test", {}),
            fig_path,
            title=spec.get("title", f"Out-of-Sample Cumulative Returns: {method_label}"),
            include_labels=spec.get("include_labels"),
            ylabel=spec.get("ylabel", "Cumulative Growth of $1"),
            xlabel=spec.get("xlabel", "Date"),
            legend_title=spec.get("legend_title", "Portfolio / Benchmark"),
            label_map=spec.get("label_map"),
        )
        if saved is not None:
            figure_files.append(str(saved))

    manifest = {
        "artifact_version": "run_export_v1",
        "method_label": str(method_label),
        "method_slug": method_slug,
        "created_at_utc": pd.Timestamp.utcnow().isoformat(),
        "run_dir": str(run_dir),
        "bundle_path": str(bundle_path),
        "metadata": _cache_jsonable(metadata or {}),
        "bundle_keys": sorted(map(str, bundle.keys())),
        "table_files": export_summary["table_files"],
        "series_files": export_summary["series_files"],
        "figure_files": figure_files,
    }
    manifest_path = run_dir / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)

    latest_manifest_path = runs_root / f"latest_{method_slug}.json"
    with latest_manifest_path.open("w", encoding="utf-8") as handle:
        json.dump({
            "method_slug": method_slug,
            "run_dir": str(run_dir),
            "bundle_path": str(bundle_path),
            "manifest_path": str(manifest_path),
            "created_at_utc": manifest["created_at_utc"],
        }, handle, indent=2, sort_keys=True)

    if verbose:
        try:
            rel_path = run_dir.relative_to(artifact_root)
        except ValueError:
            rel_path = run_dir
        print(f"[artifact export] {rel_path}")
    return run_dir


def _resolve_optional_config_path(path_like):
    if path_like in (None, ""):
        return None
    path = Path(path_like)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path


def load_ticker_alias_map(alias_map=None, alias_path=None) -> dict:
    merged = {}

    path = _resolve_optional_config_path(alias_path)
    if path is not None and path.exists():
        alias_df = pd.read_csv(path)
        required = {"raw_ticker", "canonical_ticker"}
        if not required.issubset(alias_df.columns):
            raise ValueError(f"Ticker alias file must contain columns {sorted(required)}: {path}")
        for row in alias_df.loc[:, ["raw_ticker", "canonical_ticker"]].dropna().itertuples(index=False):
            raw = str(row.raw_ticker).strip().upper()
            canonical = str(row.canonical_ticker).strip().upper()
            if raw:
                merged[raw] = canonical or raw

    if alias_map:
        for raw, canonical in dict(alias_map).items():
            raw_clean = str(raw).strip().upper()
            canonical_clean = str(canonical).strip().upper()
            if raw_clean:
                merged[raw_clean] = canonical_clean or raw_clean

    return merged


def load_security_exclusion_rules(exclusion_rules=None, exclusion_path=None) -> pd.DataFrame:
    rows = []

    path = _resolve_optional_config_path(exclusion_path)
    if path is not None and path.exists():
        rows.extend(pd.read_csv(path).to_dict("records"))

    if exclusion_rules is not None:
        if isinstance(exclusion_rules, pd.DataFrame):
            rows.extend(exclusion_rules.to_dict("records"))
        else:
            rows.extend(list(exclusion_rules))

    if not rows:
        return pd.DataFrame(columns=["permno", "start_date", "end_date", "reason"])

    out = pd.DataFrame(rows).copy()
    if "permno" not in out.columns:
        raise ValueError("Security exclusion rules must include a 'permno' column.")
    for col in ["start_date", "end_date", "reason"]:
        if col not in out.columns:
            out[col] = pd.NaT if col.endswith("date") else ""
    out["permno"] = pd.to_numeric(out["permno"], errors="coerce")
    out = out.dropna(subset=["permno"]).copy()
    out["permno"] = out["permno"].astype(int)
    out["start_date"] = pd.to_datetime(out["start_date"], errors="coerce")
    out["end_date"] = pd.to_datetime(out["end_date"], errors="coerce")
    out["reason"] = out["reason"].fillna("").astype(str)
    return out.loc[:, ["permno", "start_date", "end_date", "reason"]].drop_duplicates().reset_index(drop=True)


def derive_latest_ticker_by_permno(df: pd.DataFrame,
                                   permno_col: str = "PERMNO",
                                   ticker_col: str = "ticker_after_alias",
                                   date_col: str = "date") -> pd.Series:
    required = {permno_col, ticker_col}
    if not required.issubset(df.columns):
        return pd.Series(dtype=object)

    work = df.loc[:, [permno_col, ticker_col] + ([date_col] if date_col in df.columns else [])].copy()
    work[permno_col] = pd.to_numeric(work[permno_col], errors="coerce")
    work[ticker_col] = work[ticker_col].astype(str).str.strip().str.upper()
    work[ticker_col] = work[ticker_col].where(~work[ticker_col].isin(["", "NAN", "NONE"]), np.nan)
    work = work.dropna(subset=[permno_col, ticker_col]).copy()
    if work.empty:
        return pd.Series(dtype=object)

    sort_cols = [permno_col]
    if date_col in work.columns:
        work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
        sort_cols.append(date_col)
    work["_obs_order"] = np.arange(len(work))
    sort_cols.append("_obs_order")
    work = work.sort_values(sort_cols)
    latest = work.groupby(permno_col)[ticker_col].last()
    latest.index = latest.index.astype(int)
    latest.name = "canonical_ticker"
    return latest


def get_security_identity_cache_metadata() -> dict:
    alias_map = load_ticker_alias_map(
        alias_map=globals().get("IDENTITY_TICKER_ALIASES", {}),
        alias_path=globals().get("IDENTITY_TICKER_ALIAS_PATH"),
    )
    exclusion_rules = load_security_exclusion_rules(
        exclusion_rules=globals().get("IDENTITY_EXCLUSION_RULES", []),
        exclusion_path=globals().get("IDENTITY_EXCLUSION_PATH"),
    )
    return {
        "canonical_ticker_mode": str(globals().get("IDENTITY_CANONICAL_TICKER_MODE", "latest_per_permno")),
        "ticker_alias_map": alias_map,
        "security_exclusions": exclusion_rules.to_dict("records"),
    }


def apply_security_identity_rules(df: pd.DataFrame,
                                  permno_col: str = "PERMNO",
                                  ticker_col: str = "TICKER",
                                  date_col: str = "date",
                                  alias_map=None,
                                  alias_path=None,
                                  exclusion_rules=None,
                                  exclusion_path=None,
                                  canonical_ticker_mode=None) -> pd.DataFrame:
    out = df.copy()
    alias_lookup = load_ticker_alias_map(alias_map=alias_map, alias_path=alias_path)
    exclusion_df = load_security_exclusion_rules(exclusion_rules=exclusion_rules, exclusion_path=exclusion_path)
    canonical_mode = str(
        globals().get("IDENTITY_CANONICAL_TICKER_MODE", "latest_per_permno")
        if canonical_ticker_mode is None else canonical_ticker_mode
    ).strip().lower()

    if date_col in out.columns:
        out[date_col] = pd.to_datetime(out[date_col], errors="coerce")

    if ticker_col in out.columns:
        raw_ticker = out[ticker_col].astype(str).str.strip().str.upper()
        raw_ticker = raw_ticker.where(~raw_ticker.isin(["", "NAN", "NONE"]), np.nan)
        out["raw_ticker"] = raw_ticker
        ticker_after_alias = raw_ticker.map(alias_lookup).fillna(raw_ticker)
        out["ticker_after_alias"] = ticker_after_alias
        if canonical_mode == "latest_per_permno" and permno_col in out.columns:
            permno_numeric = pd.to_numeric(out[permno_col], errors="coerce")
            latest_ticker = derive_latest_ticker_by_permno(
                pd.DataFrame({
                    permno_col: permno_numeric,
                    "ticker_after_alias": ticker_after_alias,
                    date_col: out[date_col] if date_col in out.columns else pd.NaT,
                }),
                permno_col=permno_col,
                ticker_col="ticker_after_alias",
                date_col=date_col,
            )
            out["canonical_ticker"] = permno_numeric.map(latest_ticker).fillna(ticker_after_alias)
        else:
            out["canonical_ticker"] = ticker_after_alias
        out[ticker_col] = out["canonical_ticker"]

    exclusions_applied = []
    if permno_col in out.columns and len(exclusion_df):
        permno_numeric = pd.to_numeric(out[permno_col], errors="coerce")
        keep_mask = pd.Series(True, index=out.index)
        for rule in exclusion_df.itertuples(index=False):
            rule_mask = permno_numeric.eq(int(rule.permno))
            if date_col in out.columns:
                if pd.notna(rule.start_date):
                    rule_mask &= out[date_col] >= pd.Timestamp(rule.start_date)
                if pd.notna(rule.end_date):
                    rule_mask &= out[date_col] <= pd.Timestamp(rule.end_date)
            removed_rows = int(rule_mask.sum())
            if removed_rows:
                exclusions_applied.append({
                    "permno": int(rule.permno),
                    "start_date": str(pd.Timestamp(rule.start_date).date()) if pd.notna(rule.start_date) else None,
                    "end_date": str(pd.Timestamp(rule.end_date).date()) if pd.notna(rule.end_date) else None,
                    "reason": str(rule.reason),
                    "removed_rows": removed_rows,
                })
            keep_mask &= ~rule_mask
        out = out.loc[keep_mask].copy()

    out.attrs["identity_alias_map"] = alias_lookup
    out.attrs["identity_canonical_ticker_mode"] = canonical_mode
    out.attrs["identity_exclusion_rules"] = exclusion_df.to_dict("records")
    out.attrs["identity_exclusions_applied"] = exclusions_applied
    return out


def build_security_identity_audit(df: pd.DataFrame,
                                  permno_col: str = "PERMNO",
                                  ticker_col: str = "TICKER",
                                  raw_ticker_col: str = "raw_ticker",
                                  canonical_ticker_col: str = "canonical_ticker",
                                  permco_col: str = "PERMCO") -> dict:
    work = df.copy()
    summary = {
        "n_rows": int(len(work)),
        "n_permnos": int(work[permno_col].nunique()) if permno_col in work.columns else 0,
        "n_tickers": int(work[ticker_col].nunique()) if ticker_col in work.columns else 0,
        "n_raw_tickers": int(work[raw_ticker_col].nunique()) if raw_ticker_col in work.columns else 0,
        "permnos_with_multiple_raw_tickers": 0,
        "permcos_with_multiple_permnos": 0,
        "alias_changes_detected": 0,
        "canonical_ticker_mode": str(work.attrs.get("identity_canonical_ticker_mode", "latest_per_permno")),
        "excluded_rule_hits": int(sum(item.get("removed_rows", 0) for item in work.attrs.get("identity_exclusions_applied", []))),
    }

    if permno_col in work.columns and raw_ticker_col in work.columns:
        permno_ticker_counts = (
            work.dropna(subset=[permno_col, raw_ticker_col])
                .groupby(permno_col)[raw_ticker_col]
                .nunique()
                .rename("n_raw_tickers")
        )
        multi_ticker_permnos = permno_ticker_counts[permno_ticker_counts > 1].reset_index()
        summary["permnos_with_multiple_raw_tickers"] = int(len(multi_ticker_permnos))
    else:
        multi_ticker_permnos = pd.DataFrame(columns=[permno_col, "n_raw_tickers"])

    if raw_ticker_col in work.columns and canonical_ticker_col in work.columns:
        alias_changes = (
            work.loc[
                work[raw_ticker_col].notna() & work[canonical_ticker_col].notna() & (work[raw_ticker_col] != work[canonical_ticker_col]),
                [raw_ticker_col, canonical_ticker_col],
            ]
            .drop_duplicates()
            .sort_values([raw_ticker_col, canonical_ticker_col])
            .reset_index(drop=True)
        )
        summary["alias_changes_detected"] = int(len(alias_changes))
    else:
        alias_changes = pd.DataFrame(columns=[raw_ticker_col, canonical_ticker_col])

    if permco_col in work.columns and permno_col in work.columns:
        permco_permno_counts = (
            work.dropna(subset=[permco_col, permno_col])
                .groupby(permco_col)[permno_col]
                .nunique()
                .rename("n_permnos")
        )
        multi_permco = permco_permno_counts[permco_permno_counts > 1].reset_index()
        summary["permcos_with_multiple_permnos"] = int(len(multi_permco))
    else:
        multi_permco = pd.DataFrame(columns=[permco_col, "n_permnos"])

    exclusion_hits = pd.DataFrame(work.attrs.get("identity_exclusions_applied", []))
    return {
        "summary": pd.DataFrame([summary]),
        "alias_changes": alias_changes,
        "permnos_with_multiple_raw_tickers": multi_ticker_permnos,
        "permcos_with_multiple_permnos": multi_permco,
        "exclusion_hits": exclusion_hits,
    }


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



def read_tabular_dataset(path_like,
                         data_format: str = "auto",
                         read_kwargs: dict | None = None) -> pd.DataFrame:
    path = _resolve_optional_config_path(path_like)
    if path is None or not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path_like}")

    read_kwargs = dict(read_kwargs or {})
    fmt = str(data_format or "auto").strip().lower()
    if fmt == "auto":
        suffix = path.suffix.lower()
        if suffix in {".parquet", ".pq"}:
            fmt = "parquet"
        elif suffix in {".feather", ".ft"}:
            fmt = "feather"
        else:
            fmt = "csv"

    if fmt == "csv":
        return pd.read_csv(path, **read_kwargs)
    if fmt == "parquet":
        return pd.read_parquet(path, **read_kwargs)
    if fmt == "feather":
        return pd.read_feather(path, **read_kwargs)
    raise ValueError(f"Unsupported data format: {data_format!r}")



def write_tabular_dataset(df: pd.DataFrame,
                          path_like,
                          data_format: str = "auto",
                          *,
                          index: bool = False) -> Path:
    path = Path(path_like)
    if not path.is_absolute():
        path = Path.cwd() / path
    path.parent.mkdir(parents=True, exist_ok=True)

    fmt = str(data_format or "auto").strip().lower()
    if fmt == "auto":
        suffix = path.suffix.lower()
        if suffix in {".parquet", ".pq"}:
            fmt = "parquet"
        elif suffix in {".feather", ".ft"}:
            fmt = "feather"
        else:
            fmt = "csv"

    if fmt == "csv":
        df.to_csv(path, index=index)
        return path
    if fmt == "parquet":
        df.to_parquet(path, index=index)
        return path
    if fmt == "feather":
        if index:
            df.reset_index().to_feather(path)
        else:
            df.to_feather(path)
        return path
    raise ValueError(f"Unsupported data format: {data_format!r}")



def maybe_export_preprocessed_dataset(df: pd.DataFrame,
                                      output_path=None,
                                      *,
                                      data_format: str = "auto",
                                      export_enabled: bool = False,
                                      verbose: bool = True) -> Path | None:
    if not bool(export_enabled) or output_path in {None, "", False}:
        return None
    export_path = write_tabular_dataset(df, output_path, data_format=data_format, index=False)
    if verbose:
        print(f"[preprocessed export] {export_path}")
    return export_path



def standardize_dataset_columns(df: pd.DataFrame,
                                column_map: dict | None = None) -> pd.DataFrame:
    out = df.copy()
    rename_map = {}
    for canonical_col, source_col in dict(column_map or {}).items():
        canonical_col = str(canonical_col)
        source_col = str(source_col)
        if source_col in out.columns and canonical_col not in out.columns:
            rename_map[source_col] = canonical_col
    if rename_map:
        out = out.rename(columns=rename_map)
    return out



def validate_dataset_schema(df: pd.DataFrame,
                            required_cols,
                            path_like=None) -> None:
    missing = [col for col in list(required_cols) if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset {path_like!r} is missing required columns: {missing}. "
            "Use DATA_COLUMN_MAP or provide a richer input file."
        )



def attach_sector_labels(df: pd.DataFrame,
                         permno_col: str = "PERMNO",
                         sector_col: str | None = None,
                         sector_map_path=None,
                         sector_map_key_col: str = "PERMNO",
                         sector_map_value_col: str = "sector") -> pd.DataFrame:
    out = df.copy()

    if sector_col and sector_col in out.columns:
        out["sector"] = out[sector_col].astype(str).str.strip()
        out["sector"] = out["sector"].where(~out["sector"].isin(["", "nan", "None"]), np.nan)
        return out

    map_path = _resolve_optional_config_path(sector_map_path)
    if map_path is None or not map_path.exists():
        if "sector" not in out.columns:
            out["sector"] = np.nan
        return out

    sector_df = read_tabular_dataset(map_path, data_format="auto")
    required = {sector_map_key_col, sector_map_value_col}
    missing = required - set(sector_df.columns)
    if missing:
        raise ValueError(f"Sector mapping file is missing columns {sorted(missing)}: {map_path}")

    sector_df = sector_df.loc[:, [sector_map_key_col, sector_map_value_col]].copy()
    sector_df[sector_map_key_col] = pd.to_numeric(sector_df[sector_map_key_col], errors="coerce")
    sector_df = sector_df.dropna(subset=[sector_map_key_col]).copy()
    sector_df[sector_map_key_col] = sector_df[sector_map_key_col].astype(int)
    sector_df[sector_map_value_col] = sector_df[sector_map_value_col].astype(str).str.strip()
    sector_df[sector_map_value_col] = sector_df[sector_map_value_col].where(
        ~sector_df[sector_map_value_col].isin(["", "nan", "None"]),
        np.nan,
    )
    sector_df = sector_df.drop_duplicates(subset=[sector_map_key_col], keep="last")

    out[permno_col] = pd.to_numeric(out[permno_col], errors="coerce")
    out = out.merge(
        sector_df.rename(columns={sector_map_key_col: permno_col, sector_map_value_col: "sector"}),
        on=permno_col,
        how="left",
    )
    return out



def compute_universe_selection_metrics(train_df: pd.DataFrame,
                                       formation_window_days: int | None = 63,
                                       permno_col: str = "PERMNO",
                                       date_col: str = "date",
                                       ticker_col: str = "TICKER",
                                       sector_col: str = "sector",
                                       price_col: str = "PRC",
                                       volume_col: str = "VOL",
                                       shares_col: str = "SHROUT") -> pd.DataFrame:
    work = train_df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=[permno_col, date_col]).copy()
    work[permno_col] = pd.to_numeric(work[permno_col], errors="coerce")
    work = work.dropna(subset=[permno_col]).copy()
    work[permno_col] = work[permno_col].astype(int)

    if formation_window_days is not None:
        unique_dates = pd.Index(work[date_col].dropna().sort_values().unique())
        if len(unique_dates):
            selected_dates = unique_dates[: max(int(formation_window_days), 1)]
            work = work[work[date_col].isin(selected_dates)].copy()

    price = pd.to_numeric(work.get(price_col, np.nan), errors="coerce").abs()
    volume = pd.to_numeric(work.get(volume_col, np.nan), errors="coerce")
    shares = pd.to_numeric(work.get(shares_col, np.nan), errors="coerce")

    work["_formation_price"] = price
    work["_formation_dollar_volume"] = price * volume
    work["_formation_market_cap"] = price * shares

    def _first_valid(series):
        series = series.dropna()
        if len(series) == 0:
            return np.nan
        return series.iloc[-1]

    summary = work.groupby(permno_col, group_keys=False).agg(
        formation_obs=(date_col, "size"),
        median_dollar_volume=("_formation_dollar_volume", "median"),
        median_market_cap=("_formation_market_cap", "median"),
        median_price=("_formation_price", "median"),
    ).reset_index()

    if ticker_col in work.columns:
        ticker_df = (
            work.groupby(permno_col, group_keys=False)[ticker_col]
                .apply(_first_valid)
                .rename("formation_ticker")
                .reset_index()
        )
        summary = summary.merge(ticker_df, on=permno_col, how="left")

    if sector_col in work.columns:
        sector_df = (
            work.groupby(permno_col, group_keys=False)[sector_col]
                .apply(_first_valid)
                .rename("sector")
                .reset_index()
        )
        summary = summary.merge(sector_df, on=permno_col, how="left")
    elif "sector" not in summary.columns:
        summary["sector"] = np.nan

    summary["has_market_cap"] = summary["median_market_cap"].notna()
    summary["has_dollar_volume"] = summary["median_dollar_volume"].notna()
    return summary.sort_values(
        ["has_market_cap", "median_market_cap", "median_dollar_volume", "formation_obs", permno_col],
        ascending=[False, False, False, False, True],
    ).reset_index(drop=True)



def _coerce_custom_permnos(custom_permnos):
    if custom_permnos in (None, "", []):
        return pd.Index([], dtype=int)
    return pd.Index(pd.Series(custom_permnos).dropna().astype(int).unique(), name="PERMNO")



def build_universe_selection_audit(selected_df: pd.DataFrame,
                                   universe_mode: str,
                                   formation_window_days: int | None = None,
                                   max_assets=None) -> dict:
    selected = selected_df.copy()
    summary = pd.DataFrame([
        {
            "universe_mode": universe_mode,
            "formation_window_days": formation_window_days,
            "n_assets": int(selected["PERMNO"].nunique()) if "PERMNO" in selected.columns else 0,
            "n_sectors": int(selected["sector"].dropna().nunique()) if "sector" in selected.columns else 0,
            "max_assets_cap": max_assets,
        }
    ])

    if "sector" in selected.columns:
        sector_counts = (
            selected.loc[selected["sector"].notna(), ["sector", "PERMNO"]]
                    .drop_duplicates()
                    .groupby("sector")
                    .size()
                    .rename("n_assets")
                    .sort_values(ascending=False)
                    .reset_index()
        )
    else:
        sector_counts = pd.DataFrame(columns=["sector", "n_assets"])

    preview_cols = [
        col for col in [
            "PERMNO",
            "TICKER",
            "formation_ticker",
            "sector",
            "vol_cluster",
            "median_market_cap",
            "median_dollar_volume",
            "formation_obs",
        ]
        if col in selected.columns
    ]
    preview = selected.loc[:, preview_cols].head(15).copy() if preview_cols else selected.head(15).copy()

    return {
        "summary": summary,
        "sector_counts": sector_counts,
        "selection_preview": preview,
    }



def select_fixed_universe(train_df: pd.DataFrame,
                          vol_feats_train: pd.DataFrame,
                          universe_mode: str = "all",
                          target_cluster: str | None = None,
                          max_assets=None,
                          formation_window_days: int | None = 63,
                          top_k_per_sector: int = 5,
                          top_n: int = 100,
                          custom_permnos=None,
                          permno_col: str = "PERMNO",
                          sector_col: str = "sector"):
    mode = str(universe_mode or "all").strip().lower()
    vol_base = vol_feats_train.copy()
    if permno_col not in vol_base.columns:
        raise ValueError(f"vol_feats_train is missing {permno_col!r}")
    vol_base[permno_col] = pd.to_numeric(vol_base[permno_col], errors="coerce")
    vol_base = vol_base.dropna(subset=[permno_col]).copy()
    vol_base[permno_col] = vol_base[permno_col].astype(int)

    metrics = compute_universe_selection_metrics(
        train_df,
        formation_window_days=formation_window_days,
        permno_col=permno_col,
        sector_col=sector_col,
    )
    metrics_cols = [col for col in metrics.columns if col != "formation_ticker"]
    universe_df = vol_base.merge(metrics.loc[:, metrics_cols], on=permno_col, how="left")

    ranked_df = universe_df.sort_values(
        ["has_market_cap", "median_market_cap", "median_dollar_volume", "formation_obs", permno_col],
        ascending=[False, False, False, False, True],
        na_position="last",
    ).reset_index(drop=True)

    if mode in {"all", "all_train_vol", "vol_train_all"}:
        selected = ranked_df.copy()
    elif mode == "cluster":
        if "vol_cluster" not in ranked_df.columns:
            raise ValueError("Cluster-based universe selection requires vol_cluster in vol_feats_train.")
        selected = ranked_df.loc[ranked_df["vol_cluster"] == target_cluster].copy()
    elif mode == "balanced_sector_top_k":
        if "sector" not in ranked_df.columns or ranked_df["sector"].dropna().empty:
            raise ValueError("balanced_sector_top_k requires sector data in the main file or an external sector mapping.")
        selected = (
            ranked_df.loc[ranked_df["sector"].notna()]
                     .groupby("sector", group_keys=False)
                     .head(int(top_k_per_sector))
                     .reset_index(drop=True)
        )
    elif mode == "top_n_overall":
        selected = ranked_df.head(int(top_n)).copy()
    elif mode == "custom_list":
        custom_index = _coerce_custom_permnos(custom_permnos)
        selected = ranked_df.loc[ranked_df[permno_col].isin(custom_index)].copy()
    else:
        raise ValueError(
            "UNIVERSE_MODE must be one of {'all', 'cluster', 'balanced_sector_top_k', 'top_n_overall', 'custom_list'}."
        )

    if max_assets is not None:
        selected = selected.head(int(max_assets)).copy()

    selected = selected.drop_duplicates(subset=[permno_col]).reset_index(drop=True)
    audit = build_universe_selection_audit(
        selected,
        universe_mode=mode,
        formation_window_days=formation_window_days,
        max_assets=max_assets,
    )
    return selected, audit



def get_dataset_universe_cache_metadata() -> dict:
    return {
        "data_path": str(globals().get("DATA_PATH", globals().get("data_path", ""))),
        "data_format": str(globals().get("DATA_FORMAT", "auto")),
        "data_column_map": _cache_jsonable(globals().get("DATA_COLUMN_MAP", {})),
        "data_required_columns": _cache_jsonable(globals().get("DATA_REQUIRED_COLUMNS", [])),
        "data_sector_col": globals().get("DATA_SECTOR_COL"),
        "sector_map_path": str(_resolve_optional_config_path(globals().get("SECTOR_MAP_PATH")) or ""),
        "sector_map_key_col": globals().get("SECTOR_MAP_KEY_COL", "PERMNO"),
        "sector_map_value_col": globals().get("SECTOR_MAP_VALUE_COL", "sector"),
        "universe_mode": globals().get("UNIVERSE_MODE", "all"),
        "target_cluster": globals().get("TARGET_CLUSTER"),
        "formation_window_days": globals().get("FORMATION_WINDOW_DAYS"),
        "universe_top_k_per_sector": globals().get("UNIVERSE_TOP_K_PER_SECTOR"),
        "universe_top_n": globals().get("UNIVERSE_TOP_N"),
        "universe_custom_permnos": _cache_jsonable(globals().get("UNIVERSE_CUSTOM_PERMNOS")),
        "universe_max_assets": globals().get("UNIVERSE_MAX_ASSETS", globals().get("MAX_ASSETS")),
        "identity_rules": get_security_identity_cache_metadata(),
    }



def load_fama_french_factor_file(path_like,
                                 date_col: str = "date",
                                 market_excess_col: str = "mktrf",
                                 rf_col: str = "rf",
                                 values_in_percent: bool = False) -> pd.DataFrame:
    path = _resolve_optional_config_path(path_like)
    base_cols = ["date", "market_excess", "rf", "market_total"]
    if path is None or not path.exists():
        return pd.DataFrame(columns=base_cols)

    factor_df = pd.read_csv(path)
    required = {date_col, market_excess_col, rf_col}
    missing = required - set(factor_df.columns)
    if missing:
        raise ValueError(f"Factor file '{path}' is missing required columns: {sorted(missing)}")

    factor_df = factor_df.copy()
    factor_df[date_col] = pd.to_datetime(factor_df[date_col], errors="coerce")
    numeric_cols = [col for col in factor_df.columns if col != date_col]
    for col in numeric_cols:
        factor_df[col] = pd.to_numeric(factor_df[col], errors="coerce")
    if values_in_percent:
        factor_df.loc[:, numeric_cols] = factor_df.loc[:, numeric_cols] / 100.0

    factor_df["date"] = factor_df[date_col]
    factor_df["market_excess"] = factor_df[market_excess_col]
    factor_df["rf"] = factor_df[rf_col]
    factor_df["market_total"] = factor_df["market_excess"] + factor_df["rf"]
    factor_df = factor_df.dropna(subset=["date", "market_excess", "rf"]).copy()
    factor_df = factor_df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return factor_df



def build_factor_return_series(factor_df: pd.DataFrame,
                               value_col: str,
                               start=None,
                               end=None,
                               series_name: str | None = None) -> pd.Series:
    if factor_df is None or len(factor_df) == 0 or value_col not in factor_df.columns:
        return pd.Series(dtype=float, name=series_name or value_col)

    frame = factor_df.loc[:, ["date", value_col]].dropna().copy()
    if start is not None:
        frame = frame.loc[frame["date"] >= pd.Timestamp(start)]
    if end is not None:
        frame = frame.loc[frame["date"] <= pd.Timestamp(end)]
    if frame.empty:
        return pd.Series(dtype=float, name=series_name or value_col)

    series = frame.set_index("date")[value_col].sort_index()
    series = pd.Series(series, dtype=float)
    series.name = series_name or value_col
    return series



def build_capm_market_series_from_factors(factor_df: pd.DataFrame,
                                          start=None,
                                          end=None,
                                          series_name: str = "CAPM_FamaFrench_Market") -> pd.Series:
    return build_factor_return_series(
        factor_df,
        value_col="market_total",
        start=start,
        end=end,
        series_name=series_name,
    )



def build_capm_rf_series_from_factors(factor_df: pd.DataFrame,
                                      start=None,
                                      end=None,
                                      series_name: str = "CAPM_FamaFrench_RiskFree") -> pd.Series:
    return build_factor_return_series(
        factor_df,
        value_col="rf",
        start=start,
        end=end,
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


def _frame_cache_signature(df: pd.DataFrame | None, label: str) -> dict:
    if df is None:
        return {
            f"{label}_n_rows": 0,
            f"{label}_n_dates": 0,
            f"{label}_start": "",
            f"{label}_end": "",
        }
    date_index = pd.Index(pd.to_datetime(df["date"], errors="coerce")).dropna().sort_values() if "date" in df.columns else pd.Index([], dtype="datetime64[ns]")
    return {
        f"{label}_n_rows": int(len(df)),
        f"{label}_n_dates": int(date_index.nunique()) if len(date_index) else 0,
        f"{label}_start": str(pd.Timestamp(date_index.min()).date()) if len(date_index) else "",
        f"{label}_end": str(pd.Timestamp(date_index.max()).date()) if len(date_index) else "",
    }


def _frame_cache_signature(df: pd.DataFrame | None, label: str) -> dict:
    if df is None:
        return {
            f"{label}_n_rows": 0,
            f"{label}_n_dates": 0,
            f"{label}_start": "",
            f"{label}_end": "",
        }
    date_index = pd.Index(pd.to_datetime(df["date"], errors="coerce")).dropna().sort_values() if "date" in df.columns else pd.Index([], dtype="datetime64[ns]")
    return {
        f"{label}_n_rows": int(len(df)),
        f"{label}_n_dates": int(date_index.nunique()) if len(date_index) else 0,
        f"{label}_start": str(pd.Timestamp(date_index.min()).date()) if len(date_index) else "",
        f"{label}_end": str(pd.Timestamp(date_index.max()).date()) if len(date_index) else "",
    }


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
                                     portfolio_label: str = "Strategy",
                                     pair_panel=None,
                                     train_pair_panel=None,
                                     pair_detail_cache_namespace: str = "pair_strategy_details",
                                     cache_pair_details: bool = True,
                                     post_cpu_workers=None,
                                     post_cpu_backend=None,
                                     parallel_pair_details=None) -> dict:
    signal_config = {} if signal_config is None else dict(signal_config)
    edges = coerce_edges_for_trading(edges_df).copy()

    asset_ids = sorted(
        map(
            int,
            pd.Index(
                pd.concat(
                    [
                        pd.Series(edges["X_permno"], dtype="Int64"),
                        pd.Series(edges["Y_permno"], dtype="Int64"),
                    ],
                    ignore_index=True,
                ).dropna().astype(int).unique()
            ).tolist(),
        )
    )
    if pair_panel is None:
        pair_panel = load_cached_pair_return_panel(
            df,
            asset_ids,
            ret_col=ret_col,
            cache_namespace="neural_shared_inputs",
            stage="pair_panels",
            extra_meta={"role": "strategy_eval"},
        )
    else:
        pair_panel = coerce_pair_return_panel(pair_panel, asset_ids)
    if train_df is not None:
        if train_pair_panel is None:
            train_pair_panel = load_cached_pair_return_panel(
                train_df,
                asset_ids,
                ret_col=ret_col,
                cache_namespace="neural_shared_inputs",
                stage="pair_panels",
                extra_meta={"role": "strategy_train"},
            )
        else:
            train_pair_panel = coerce_pair_return_panel(train_pair_panel, asset_ids)

    pair_returns_after_cost = {}
    pair_returns_before_cost = {}
    pair_details = {}
    edge_rows = []
    runtime_cache = globals().setdefault("_PAIR_STRATEGY_DETAIL_MEM_CACHE", {})
    pair_builder_name = getattr(pair_builder, "__name__", str(pair_builder))
    worker_count = resolve_neural_post_cpu_workers(post_cpu_workers)
    signal_mode_name = str(signal_mode).strip().lower()

    base_meta = {
        "pair_builder": pair_builder_name,
        "ret_col": str(ret_col),
        "signal_mode": str(signal_mode),
        "signal_threshold_quantile": float(signal_threshold_quantile),
        "execution_delay": int(execution_delay),
        "use_short": bool(use_short),
        "half_spread_bps": float(half_spread_bps),
        "commission_bps": float(commission_bps),
        "slippage_bps": float(slippage_bps),
        "signal_config": _cache_jsonable(signal_config),
        "asset_ids": asset_ids,
        "data_path": str(globals().get("DATA_PATH", "")),
        **_frame_cache_signature(df, "eval"),
        **_frame_cache_signature(train_df, "train"),
    }

    def _build_edge_job(position, row):
        x_permno = int(row.X_permno)
        y_permno = int(row.Y_permno)
        lag = int(row.best_lag)
        label = f"{x_permno}->{y_permno}"
        detail_meta = {
            **base_meta,
            "x_permno": x_permno,
            "y_permno": y_permno,
            "lag": lag,
        }
        return {
            "position": int(position),
            "x_permno": x_permno,
            "y_permno": y_permno,
            "lag": lag,
            "label": label,
            "detail_meta": detail_meta,
            "cache_key": json.dumps(_cache_jsonable(detail_meta), sort_keys=True),
        }

    def _compute_detail_for_job(job, use_cache=False):
        def _compute_detail():
            return _call_pair_builder(
                pair_builder,
                df=df,
                permno_x=job["x_permno"],
                permno_y=job["y_permno"],
                lag=job["lag"],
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
                pair_panel=pair_panel,
                train_pair_panel=train_pair_panel,
            )

        if use_cache and cache_pair_details:
            detail = cache_result(
                namespace=pair_detail_cache_namespace,
                stage="pair_details",
                metadata=job["detail_meta"],
                compute_fn=_compute_detail,
                use_cache=bool(globals().get("CACHE_ENABLE", True)),
            )
        else:
            detail = _compute_detail()
        return pd.DataFrame(detail).copy()

    edge_jobs = [
        _build_edge_job(position, row)
        for position, row in enumerate(edges.itertuples(index=False))
    ]
    if parallel_pair_details is None:
        parallel_edge_details = False
        if worker_count > 1 and len(edge_jobs) > 1:
            if signal_mode_name not in {"mlp_causal_forecast", "rnn_causal_forecast"}:
                parallel_edge_details = True
            elif pair_builder_name == "build_pair_strategy_returns":
                cache_ready_fn = globals().get("_pair_signal_artifact_cache_available")
                if callable(cache_ready_fn):
                    backend_name = resolve_neural_post_cpu_backend(post_cpu_backend)
                    allow_runtime_cache = backend_name == "threading"
                    try:
                        parallel_edge_details = all(
                            bool(
                                cache_ready_fn(
                                    df,
                                    job["x_permno"],
                                    job["y_permno"],
                                    job["lag"],
                                    train_df=train_df,
                                    ret_col=ret_col,
                                    signal_mode=signal_mode,
                                    signal_threshold_quantile=signal_threshold_quantile,
                                    signal_config=signal_config,
                                    pair_panel=pair_panel,
                                    train_pair_panel=train_pair_panel,
                                    allow_runtime_cache=allow_runtime_cache,
                                )
                            )
                            for job in edge_jobs
                        )
                    except Exception:
                        parallel_edge_details = False
    else:
        parallel_edge_details = bool(parallel_pair_details) and worker_count > 1 and len(edge_jobs) > 1
    edge_detail_map = {}
    pending_jobs = []

    for job in edge_jobs:
        detail = runtime_cache.get(job["cache_key"])
        if detail is not None:
            edge_detail_map[job["position"]] = pd.DataFrame(detail).copy()
            continue
        if parallel_edge_details:
            pending_jobs.append(job)
            continue
        detail = _compute_detail_for_job(job, use_cache=True)
        runtime_cache[job["cache_key"]] = detail.copy()
        edge_detail_map[job["position"]] = detail

    if pending_jobs:
        chunk_size = resolve_neural_post_cpu_chunk_size(len(pending_jobs), workers=worker_count)
        job_chunks = list(_chunk_post_stage_items(pending_jobs, chunk_size))

        def _worker(job_chunk):
            return [
                (
                    job["position"],
                    job["cache_key"],
                    _compute_detail_for_job(job, use_cache=False),
                )
                for job in job_chunk
            ]

        for chunk_results in _run_post_stage_jobs_parallel(
            job_chunks,
            _worker,
            workers=worker_count,
            backend=post_cpu_backend,
        ):
            for position, cache_key, detail in chunk_results:
                detail_df = pd.DataFrame(detail).copy()
                runtime_cache[cache_key] = detail_df.copy()
                edge_detail_map[int(position)] = detail_df

    for job in edge_jobs:
        x_permno = int(job["x_permno"])
        y_permno = int(job["y_permno"])
        lag = int(job["lag"])
        label = str(job["label"])
        detail = pd.DataFrame(edge_detail_map.get(job["position"])).copy()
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
                                       seed: int = 42,
                                       pair_panel=None,
                                       train_pair_panel=None,
                                       post_cpu_workers=None,
                                       post_cpu_backend=None) -> dict:
    trials = generate_random_edge_trials(
        reference_edges_df,
        asset_ids=asset_ids,
        lag_col="best_lag",
        n_trials=n_trials,
        seed=seed,
        exclude_reference_edges=True,
    )

    trial_asset_ids = sorted(map(int, pd.Index(asset_ids).dropna().astype(int).unique().tolist()))
    if pair_panel is None:
        pair_panel = load_cached_pair_return_panel(
            df,
            trial_asset_ids,
            ret_col=ret_col,
            cache_namespace="neural_shared_inputs",
            stage="pair_panels",
            extra_meta={"role": "random_baseline_eval"},
        )
    else:
        pair_panel = coerce_pair_return_panel(pair_panel, trial_asset_ids)
    if train_df is not None:
        if train_pair_panel is None:
            train_pair_panel = load_cached_pair_return_panel(
                train_df,
                trial_asset_ids,
                ret_col=ret_col,
                cache_namespace="neural_shared_inputs",
                stage="pair_panels",
                extra_meta={"role": "random_baseline_train"},
            )
        else:
            train_pair_panel = coerce_pair_return_panel(train_pair_panel, trial_asset_ids)

    trial_items = [(int(trial_id), trial_edges.copy()) for trial_id, trial_edges in trials.items()]
    worker_count = resolve_neural_post_cpu_workers(post_cpu_workers)
    chunk_size = resolve_neural_post_cpu_chunk_size(len(trial_items), workers=worker_count)
    trial_chunks = list(_chunk_post_stage_items(trial_items, chunk_size))
    enable_pair_detail_cache = bool(worker_count <= 1)

    def _worker(trial_chunk):
        chunk_results = []
        for trial_id, trial_edges in trial_chunk:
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
                pair_panel=pair_panel,
                train_pair_panel=train_pair_panel,
                cache_pair_details=enable_pair_detail_cache,
            )
            chunk_results.append(
                (
                    int(trial_id),
                    bundle["portfolio_after_cost"],
                    bundle["portfolio_before_cost"],
                    bundle["portfolio_turnover"],
                    bundle["portfolio_active_edges"],
                    trial_edges,
                )
            )
        return chunk_results

    after_series = {}
    before_series = {}
    turnover_series = {}
    active_series = {}
    trial_edges_map = {}
    for chunk_results in _run_post_stage_jobs_parallel(
        trial_chunks,
        _worker,
        workers=worker_count,
        backend=post_cpu_backend,
    ):
        for trial_id, after_cost, before_cost, turnover, active_edges, trial_edges in chunk_results:
            after_series[int(trial_id)] = after_cost
            before_series[int(trial_id)] = before_cost
            turnover_series[int(trial_id)] = turnover
            active_series[int(trial_id)] = active_edges
            trial_edges_map[int(trial_id)] = trial_edges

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
        "trial_edges": trial_edges_map,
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


def _get_bootstrap_index_matrix(n_obs: int,
                                block_length: int,
                                n_resamples: int,
                                seed: int) -> np.ndarray:
    cache = globals().setdefault("_BOOTSTRAP_INDEX_MATRIX_CACHE", {})
    key = (int(n_obs), int(block_length), int(n_resamples), int(seed))
    if key in cache:
        return cache[key]
    rng = np.random.default_rng(int(seed))
    matrix = np.vstack([
        _circular_block_bootstrap_indices(n_obs, block_length, rng)
        for _ in range(int(n_resamples))
    ]) if n_obs > 0 and int(n_resamples) > 0 else np.empty((0, max(int(n_obs), 0)), dtype=int)
    cache[key] = matrix
    return matrix

def _get_bootstrap_index_matrix(n_obs: int,
                                block_length: int,
                                n_resamples: int,
                                seed: int) -> np.ndarray:
    cache = globals().setdefault("_BOOTSTRAP_INDEX_MATRIX_CACHE", {})
    key = (int(n_obs), int(block_length), int(n_resamples), int(seed))
    if key in cache:
        return cache[key]
    rng = np.random.default_rng(int(seed))
    matrix = np.vstack([
        _circular_block_bootstrap_indices(n_obs, block_length, rng)
        for _ in range(int(n_resamples))
    ]) if n_obs > 0 and int(n_resamples) > 0 else np.empty((0, max(int(n_obs), 0)), dtype=int)
    cache[key] = matrix
    return matrix

def bootstrap_series_metric_summary(series,
                                    turnover=None,
                                    block_length: int = 20,
                                    n_resamples: int = 2000,
                                    seed: int = 42,
                                    freq: int = 252,
                                    label: str | None = None,
                                    post_cpu_workers=None,
                                    post_cpu_backend=None) -> pd.DataFrame:
    r = pd.Series(series, dtype=float)
    cols = ["ret"]
    data = {"ret": r}
    if turnover is not None:
        data["turnover"] = pd.Series(turnover, dtype=float)
        cols.append("turnover")
    aligned = pd.concat(data, axis=1, join="inner").dropna()
    if aligned.empty:
        return pd.DataFrame()

    point = compute_extended_metrics(
        aligned["ret"],
        turnover=aligned["turnover"] if "turnover" in aligned else None,
        freq=freq,
    )

    idx_matrix = _get_bootstrap_index_matrix(len(aligned), block_length, n_resamples, seed)
    worker_count = resolve_neural_post_cpu_workers(post_cpu_workers)
    chunk_size = resolve_neural_post_cpu_chunk_size(len(idx_matrix), workers=worker_count)
    idx_chunks = list(_chunk_post_stage_items(list(idx_matrix), chunk_size))

    def _worker(idx_chunk):
        local_draws = []
        for idx in idx_chunk:
            sample = aligned.iloc[idx]
            local_draws.append(
                compute_extended_metrics(
                    sample["ret"],
                    turnover=sample["turnover"] if "turnover" in sample else None,
                    freq=freq,
                )
            )
        return local_draws

    draws = []
    for local_draws in _run_post_stage_jobs_parallel(
        idx_chunks,
        _worker,
        workers=worker_count,
        backend=post_cpu_backend,
    ):
        draws.extend(local_draws)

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
                                     rhs_label: str = "rhs",
                                     post_cpu_workers=None,
                                     post_cpu_backend=None) -> pd.DataFrame:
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

    idx_matrix = _get_bootstrap_index_matrix(len(aligned), block_length, n_resamples, seed)
    worker_count = resolve_neural_post_cpu_workers(post_cpu_workers)
    chunk_size = resolve_neural_post_cpu_chunk_size(len(idx_matrix), workers=worker_count)
    idx_chunks = list(_chunk_post_stage_items(list(idx_matrix), chunk_size))

    def _worker(idx_chunk):
        local_draws = {"ann_return": [], "sharpe": [], "max_drawdown": []}
        for idx in idx_chunk:
            sample = aligned.iloc[idx]
            lhs_metrics = compute_extended_metrics(sample["lhs"], freq=freq)
            rhs_metrics = compute_extended_metrics(sample["rhs"], freq=freq)
            local_draws["ann_return"].append(lhs_metrics["ann_return"] - rhs_metrics["ann_return"])
            local_draws["sharpe"].append(lhs_metrics["sharpe"] - rhs_metrics["sharpe"])
            local_draws["max_drawdown"].append(lhs_metrics["max_drawdown"] - rhs_metrics["max_drawdown"])
        return local_draws

    draws = {"ann_return": [], "sharpe": [], "max_drawdown": []}
    for local_draws in _run_post_stage_jobs_parallel(
        idx_chunks,
        _worker,
        workers=worker_count,
        backend=post_cpu_backend,
    ):
        for metric, values in local_draws.items():
            draws[metric].extend(values)

    rows = []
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
                                         post_cpu_workers=None,
                                         post_cpu_backend=None,
                                         parallel_pair_details=None,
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
            post_cpu_workers=post_cpu_workers,
            post_cpu_backend=post_cpu_backend,
            parallel_pair_details=parallel_pair_details,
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


# %% [markdown]
# ## Config
# 

# %%
# ---------- Environment Helpers ----------
def _env_str(name, default=None):
    raw = os.environ.get(name, None)
    if raw is None:
        return default
    value = str(raw).strip()
    return default if value == "" else value


def _env_int(name, default=None):
    raw = _env_str(name, None)
    return default if raw is None else int(raw)


def _env_bool(name, default=None):
    raw = _env_str(name, None)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Environment flag {name!r} must be one of 1/0/true/false/yes/no/on/off; got {raw!r}.")


def _env_csv_tuple(name, default=()):
    raw = _env_str(name, None)
    if raw is None:
        return tuple(default)
    tokens = [token.strip() for token in str(raw).split(",")]
    return tuple(token for token in tokens if token)


SLURM_JOB_ACTIVE = bool(_env_str("SLURM_JOB_ID", None) or _env_str("SLURM_JOBID", None))


# ---------- Data ----------
DATA_PATH = "StockDataSetFull_cleaned.csv"
DATA_FORMAT = "auto"
PREPROCESSED_DATA_EXPORT_PATH = "StockDataSetFull_preprocessed_export.csv"
PREPROCESSED_DATA_EXPORT_FORMAT = "auto"
EXPORT_PREPROCESSED_DATA = False
DATA_COLUMN_MAP = {}
DATA_REQUIRED_COLUMNS = ["PERMNO", "date", "PRC", "OPENPRC", "BIDLO", "ASKHI", "VOL"]
DATA_SECTOR_COL = None
SECTOR_MAP_PATH = None
SECTOR_MAP_KEY_COL = "PERMNO"
SECTOR_MAP_VALUE_COL = "sector"
RET_COL = "ret_combined"
TRAIN_FRACTION = 0.70

# ---------- Run Profile ----------
RUN_PROFILE = _env_str("NEURAL_RUN_PROFILE", "full")  # "smoke", "fast", "medium", "full", or None for custom manual settings

# ---------- Universe ----------
VOL_WINDOW = 21
MIN_VOL_OBS = 60
UNIVERSE_MODE = _env_str("NEURAL_UNIVERSE_MODE", "top_n_overall")      # "all", "cluster", "balanced_sector_top_k", "top_n_overall", or "custom_list"
TARGET_CLUSTER = _env_str("NEURAL_TARGET_CLUSTER", "medium")  # used when UNIVERSE_MODE == "cluster"
FORMATION_WINDOW_DAYS = _env_int("NEURAL_FORMATION_WINDOW_DAYS", 63)
UNIVERSE_TOP_K_PER_SECTOR = _env_int("NEURAL_UNIVERSE_TOP_K_PER_SECTOR", 5)
UNIVERSE_TOP_N = _env_int("NEURAL_UNIVERSE_TOP_N", 100)
UNIVERSE_CUSTOM_PERMNOS = None
MAX_ASSETS = _env_int("NEURAL_MAX_ASSETS", 20)           # used when RUN_PROFILE is None

# ---------- Neural Granger ----------
NGC_LAG_MIN = 2
NGC_LAG_MAX = 15
NGC_TEST_FRAC = 0.30
NGC_N_PERM = 99
NGC_P_THRESH = 0.10
NGC_MIN_REL_GAIN = 0.0

NGC_HIDDEN = (32, 16)
NGC_ALPHA = 1e-4
NGC_MAX_ITER = 300
NGC_BACKEND = "torch"  # "sklearn" or "torch"
NGC_TORCH_LR = 1e-3
NGC_TORCH_BATCH_SIZE = 64
NGC_TORCH_PATIENCE = 20
NGC_TORCH_DROPOUT = 0.0

# ---------- Neural Optimization ----------
NEURAL_OPT_MODE = _env_str("NEURAL_OPT_MODE", "accelerated")  # "strict" or "accelerated"
NEURAL_ACCEL_ENGINE = _env_str("NEURAL_ACCEL_ENGINE", "batched")  # Cluster / SLURM RNN default
NEURAL_PAIR_WORKERS = _env_int("NEURAL_PAIR_WORKERS", None)
NEURAL_RNN_PREP_WORKERS = _env_int("NEURAL_RNN_PREP_WORKERS", None)
NEURAL_RNN_PAIR_MULTI_FIT_SIZE = _env_int("NEURAL_RNN_PAIR_MULTI_FIT_SIZE", 2)
NEURAL_PERM_BATCH_SIZE = _env_int("NEURAL_PERM_BATCH_SIZE", 16)
NEURAL_BATCHED_MULTI_FIT_SIZE = _env_int("NEURAL_BATCHED_MULTI_FIT_SIZE", 8)
NEURAL_AMP = _env_str("NEURAL_AMP", "auto")  # "auto", "on", "off"
NEURAL_AMP_DTYPE = _env_str("NEURAL_AMP_DTYPE", "bfloat16")
NEURAL_TF32 = _env_str("NEURAL_TF32", "auto")  # "auto", "on", "off"
NEURAL_TORCH_COMPILE = _env_str("NEURAL_TORCH_COMPILE", "auto")  # "auto", "on", "off"
NEURAL_BENCHMARK_WINDOWS = 3
NEURAL_BENCHMARK_PAIR_SAMPLE = 100
NEURAL_BENCHMARK_INCLUDE_FULL_ROLLING = False
RUN_NEURAL_OPT_VALIDATION = False
RUN_NEURAL_OPT_BENCHMARKS = False
NEURAL_PAIR_SHARD_INDEX = _env_int("NEURAL_PAIR_SHARD_INDEX", 0)
NEURAL_PAIR_SHARD_COUNT = _env_int("NEURAL_PAIR_SHARD_COUNT", 1)
NEURAL_WINDOW_ID_START = _env_int("NEURAL_WINDOW_ID_START", None)
NEURAL_WINDOW_ID_END = _env_int("NEURAL_WINDOW_ID_END", None)
NEURAL_SWEEP_THRESHOLD_SHARD_INDEX = _env_int("NEURAL_SWEEP_THRESHOLD_SHARD_INDEX", 0)
NEURAL_SWEEP_THRESHOLD_SHARD_COUNT = _env_int("NEURAL_SWEEP_THRESHOLD_SHARD_COUNT", 1)
NEURAL_SWEEP_LAG_SHARD_INDEX = _env_int("NEURAL_SWEEP_LAG_SHARD_INDEX", 0)
NEURAL_SWEEP_LAG_SHARD_COUNT = _env_int("NEURAL_SWEEP_LAG_SHARD_COUNT", 1)

# ---------- Cluster / SLURM RNN Fork ----------
NOTEBOOK_METHOD_KEY = "rnn"
NOTEBOOK_METHOD_LABEL = "RNN / Neural Granger"
COMPARISON_TARGET_METHODS = ("GCT", "MLP")
COMPARISON_BUNDLE_NAME = "rnn_cluster_comparison_bundle"
CLUSTER_CACHE_MODE = _env_str("NEURAL_CLUSTER_CACHE_MODE", "hybrid")   # "shared", "slurm_tmpdir", or "hybrid"
SLURM_TMP_CACHE_SUBDIR = _env_str("NEURAL_SLURM_TMP_CACHE_SUBDIR", "neural_granger_rnn_cache")
CACHE_SHARED_ROOT = _env_str("NEURAL_CACHE_SHARED_ROOT", "paper_outputs/cache")
CACHE_LOCAL_ROOT = _env_str("NEURAL_CACHE_LOCAL_ROOT", str(Path(os.environ["SLURM_TMPDIR"]) / SLURM_TMP_CACHE_SUBDIR) if os.environ.get("SLURM_TMPDIR") else CACHE_SHARED_ROOT)
CACHE_HYBRID_LOCAL_STAGES = _env_csv_tuple("NEURAL_CACHE_HYBRID_LOCAL_STAGES", ("pair_signal_artifacts",))
CACHE_HYBRID_LOCAL_NAMESPACES = ()
CACHE_READ_SHARED_FALLBACK = True
NEURAL_SLURM_ARRAY_MODE = _env_str("NEURAL_SLURM_ARRAY_MODE", None)   # None, "pair", "window", "threshold", or "lag"
NEURAL_RNN_WINDOWS_ONLY = _env_bool("NEURAL_RNN_WINDOWS_ONLY", False)

# ---------- Dynamic Network ----------
DYN_WINDOW_DAYS = _env_int("NEURAL_DYN_WINDOW_DAYS", 252)
DYN_STEP_DAYS = _env_int("NEURAL_DYN_STEP_DAYS", 21)
DYN_ENSURE_LAST = True
DYN_TOP_TRANSMITTERS = 5

PROFILE_OVERRIDES = {
    "smoke": {
        "MAX_ASSETS": 4,
        "DYN_WINDOW_DAYS": 252,
        "DYN_STEP_DAYS": 252,
        "NGC_LAG_MIN": 2,
        "NGC_LAG_MAX": 3,
        "NGC_N_PERM": 9,
        "NGC_MAX_ITER": 50,
        "NGC_HIDDEN": (8, 4),
    },
    "fast": {
        "MAX_ASSETS": 6,
        "DYN_WINDOW_DAYS": 252,
        "DYN_STEP_DAYS": 63,
        "NGC_LAG_MIN": 2,
        "NGC_LAG_MAX": 5,
        "NGC_N_PERM": 19,
        "NGC_MAX_ITER": 100,
        "NGC_HIDDEN": (16, 8),
    },
    "medium": {
        "MAX_ASSETS": 9,
        "DYN_WINDOW_DAYS": 252,
        "DYN_STEP_DAYS": 42,
        "NGC_LAG_MIN": 2,
        "NGC_LAG_MAX": 7,
        "NGC_N_PERM": 49,
        "NGC_MAX_ITER": 150,
        "NGC_HIDDEN": (32, 16),
    },
    "full": {
        "MAX_ASSETS": 20,
        "DYN_WINDOW_DAYS": 252,
        "DYN_STEP_DAYS": 21,
        "NGC_LAG_MIN": 2,
        "NGC_LAG_MAX": 15,
        "NGC_N_PERM": 99,
        "NGC_MAX_ITER": 300,
        "NGC_HIDDEN": (32, 16),
    },
}

if RUN_PROFILE is None:
    ACTIVE_RUN_PROFILE = "custom"
else:
    profile_key = str(RUN_PROFILE).strip().lower()
    if profile_key not in PROFILE_OVERRIDES:
        raise ValueError(f"RUN_PROFILE must be one of {sorted(PROFILE_OVERRIDES)} or None; got {RUN_PROFILE!r}.")
    for key, value in PROFILE_OVERRIDES[profile_key].items():
        globals()[key] = value
    ACTIVE_RUN_PROFILE = profile_key

POST_PROFILE_ENV_OVERRIDES = {
    "MAX_ASSETS": _env_int("NEURAL_MAX_ASSETS", MAX_ASSETS),
    "DYN_WINDOW_DAYS": _env_int("NEURAL_DYN_WINDOW_DAYS", DYN_WINDOW_DAYS),
    "DYN_STEP_DAYS": _env_int("NEURAL_DYN_STEP_DAYS", DYN_STEP_DAYS),
    "NGC_LAG_MIN": _env_int("NEURAL_NGC_LAG_MIN", NGC_LAG_MIN),
    "NGC_LAG_MAX": _env_int("NEURAL_NGC_LAG_MAX", NGC_LAG_MAX),
    "NGC_N_PERM": _env_int("NEURAL_NGC_N_PERM", NGC_N_PERM),
    "NGC_MAX_ITER": _env_int("NEURAL_NGC_MAX_ITER", NGC_MAX_ITER),
}
for key, value in POST_PROFILE_ENV_OVERRIDES.items():
    globals()[key] = value

CACHE_ROOT = CACHE_SHARED_ROOT
CACHE_ENABLE = _env_bool("NEURAL_CACHE_ENABLE", True)
CACHE_FORCE_RECOMPUTE = _env_bool("NEURAL_CACHE_FORCE_RECOMPUTE", False)
CACHE_DYNAMIC_WINDOW_LEVEL = True
CACHE_PAIR_SIGNAL_ARTIFACT_LEVEL = True
CACHE_SAVE_AWARD_RESULTS = True
CACHE_VERSION = "artifact_v14_neural_rnn_slurm_only"
CACHE_VERBOSE = True
RUN_STORAGE_SMELL_TEST = _env_bool("NEURAL_RUN_STORAGE_SMELL_TEST", SLURM_JOB_ACTIVE)
STORAGE_SMELL_TEST_STRICT = _env_bool("NEURAL_STORAGE_SMELL_TEST_STRICT", SLURM_JOB_ACTIVE)
IDENTITY_CANONICAL_TICKER_MODE = "latest_per_permno"
IDENTITY_TICKER_ALIAS_PATH = "identity_rules/ticker_aliases.csv"
IDENTITY_EXCLUSION_PATH = "identity_rules/security_exclusions.csv"
IDENTITY_TICKER_ALIASES = {"FB": "META"}
IDENTITY_EXCLUSION_RULES = [
    {"permno": 21413, "reason": "Exclude unwanted spin-off / Metaverse security"},
    {"permno": 79338, "reason": "Exclude LNW from thesis study universe"},
    {"permno": 11703, "reason": "Exclude historical-only DD security ending 2017-09-01"},
    {"permno": 88668, "reason": "Exclude historical-only MON security ending 2018-06-07"},
    {"permno": 20847, "reason": "Exclude historical-only MON security ending 2022-12-27"},
]

print("Cache enabled:", CACHE_ENABLE, "| Force recompute:", CACHE_FORCE_RECOMPUTE)
print("Shared cache root:", resolve_cache_root(storage_mode="shared"))
print("Local cache root:", resolve_cache_root(storage_mode="slurm_tmpdir"))
print("Cluster cache mode:", CLUSTER_CACHE_MODE, "| SLURM tmpdir present:", bool(os.environ.get("SLURM_TMPDIR")))
print("SLURM job active:", SLURM_JOB_ACTIVE, "| Array mode:", NEURAL_SLURM_ARRAY_MODE)
print("RNN windows-only mode:", NEURAL_RNN_WINDOWS_ONLY)
print("Hybrid local stages:", list(CACHE_HYBRID_LOCAL_STAGES), "| namespaces:", list(CACHE_HYBRID_LOCAL_NAMESPACES), "| shared fallback:", CACHE_READ_SHARED_FALLBACK)
print("Dynamic window cache:", CACHE_DYNAMIC_WINDOW_LEVEL, "| Pair signal artifact cache:", CACHE_PAIR_SIGNAL_ARTIFACT_LEVEL, "| Save award bundles:", CACHE_SAVE_AWARD_RESULTS)
print("Storage smell test:", RUN_STORAGE_SMELL_TEST, "| strict:", STORAGE_SMELL_TEST_STRICT)
print("Canonical ticker mode:", IDENTITY_CANONICAL_TICKER_MODE)
print("Ticker alias path:", _resolve_optional_config_path(IDENTITY_TICKER_ALIAS_PATH))
print("Security exclusion path:", _resolve_optional_config_path(IDENTITY_EXCLUSION_PATH))

# ---------- PCMCI+ / fallback ----------
PCMCI_METHOD = "pcmci_plus"  # force PCMCI+ and fail explicitly if unavailable
PCMCI_PLUS_TAU_MAX = 5
PCMCI_PLUS_ALPHA = 0.10
PCMCI_PLUS_PC_ALPHA = 0.10

PCMCI_ALPHA = 0.10      # fallback partial-corr alpha
PCMCI_RHO_MIN = 0.03    # fallback partial-corr abs(rho) threshold

# ---------- ETE ----------
ETE_N_BINS = 4
ETE_N_SHUFFLES = 100
ETE_ALPHA = 0.20
ETE_SURROGATE = "full"   # "full" or "block"
MAX_TE_LAG = None         # None = use the method-specific best lag directly
USE_ETE_FILTER = False    # keep ETE as an experimental diagnostic by default

# ---------- DTW + KNN ----------
DTW_LAG_MIN = 1
DTW_LAG_MAX = 10
KNN_K = 5
KNN_TEST_FRAC = 0.30

# ---------- Markowitz ----------
MARKOWITZ_LONG_ONLY = True
MARKOWITZ_COV_SHRINKAGE = 0.25
MARKOWITZ_RIDGE = 1e-6
MARKOWITZ_MIN_TRAIN_OBS = 60
MARKOWITZ_WEIGHT_CAP = None

# ---------- Trading ----------
PRIMARY_NEURAL_BRANCH = "rnn"
MLP_TRADING_SIGNAL_MODE = "mlp_causal_forecast"
RNN_TRADING_SIGNAL_MODE = "rnn_causal_forecast"
SIGNAL_THRESHOLD_QUANTILE = 0.50
EXECUTION_DELAY = 0
ALLOW_SHORT = True
RANDOM_PAIR_N_TRIALS = 25
RANDOM_PAIR_SEED = 42

HALF_SPREAD_BPS = 5.0
COMMISSION_BPS = 0.0
SLIPPAGE_BPS = 0.0

TORCH_DEVICE_PREFERENCE = _env_str("NEURAL_TORCH_DEVICE_PREFERENCE", "auto" if SLURM_JOB_ACTIVE else "cuda")   # auto, mps, cuda, cpu
TORCH_ENABLE_MPS_FALLBACK = _env_bool("NEURAL_TORCH_ENABLE_MPS_FALLBACK", True)

TRADING_PROFILE_OVERRIDES = {
    "smoke": {
        "RANDOM_PAIR_N_TRIALS": 5,
        "TORCH_DEVICE_PREFERENCE": "auto",
    },
}

if ACTIVE_RUN_PROFILE in TRADING_PROFILE_OVERRIDES:
    for key, value in TRADING_PROFILE_OVERRIDES[ACTIVE_RUN_PROFILE].items():
        globals()[key] = value

TORCH_DEVICE_PREFERENCE = _env_str("NEURAL_TORCH_DEVICE_PREFERENCE", TORCH_DEVICE_PREFERENCE)
TORCH_ENABLE_MPS_FALLBACK = _env_bool("NEURAL_TORCH_ENABLE_MPS_FALLBACK", TORCH_ENABLE_MPS_FALLBACK)

print("Config loaded.")
print("Run profile:", ACTIVE_RUN_PROFILE)
print(f"Universe mode={UNIVERSE_MODE}, cap={MAX_ASSETS}, dynamic window={DYN_WINDOW_DAYS}, step={DYN_STEP_DAYS}")
print("Data path:", DATA_PATH, "| format:", DATA_FORMAT)
print("Preprocessed export:", PREPROCESSED_DATA_EXPORT_PATH, "| enabled:", EXPORT_PREPROCESSED_DATA)
print(f"NGC p-threshold={NGC_P_THRESH}, permutations={NGC_N_PERM}, min attainable p={1/(NGC_N_PERM+1):.4f}")
print("NGC backend:", NGC_BACKEND, "| Torch LR:", NGC_TORCH_LR, "| Torch batch size:", NGC_TORCH_BATCH_SIZE)
print("Neural optimization mode:", NEURAL_OPT_MODE, "| Accel engine:", NEURAL_ACCEL_ENGINE, "| Pair workers:", NEURAL_PAIR_WORKERS, "| Pair multi-fit size:", NEURAL_RNN_PAIR_MULTI_FIT_SIZE, "| Perm batch size:", NEURAL_PERM_BATCH_SIZE, "| Batched multi-fit size:", NEURAL_BATCHED_MULTI_FIT_SIZE, "| AMP:", NEURAL_AMP, "| AMP dtype:", NEURAL_AMP_DTYPE, "| TF32:", NEURAL_TF32, "| Torch compile:", NEURAL_TORCH_COMPILE)
print("RNN CPU prep workers:", NEURAL_RNN_PREP_WORKERS)
print("Pair shard:", f"{int(NEURAL_PAIR_SHARD_INDEX) + 1}/{int(NEURAL_PAIR_SHARD_COUNT)}" if int(NEURAL_PAIR_SHARD_COUNT) > 1 else "full")
print("Dynamic window chunk:", (NEURAL_WINDOW_ID_START, NEURAL_WINDOW_ID_END))
print("Sweep shard (threshold):", f"{int(NEURAL_SWEEP_THRESHOLD_SHARD_INDEX) + 1}/{int(NEURAL_SWEEP_THRESHOLD_SHARD_COUNT)}" if int(NEURAL_SWEEP_THRESHOLD_SHARD_COUNT) > 1 else "full")
print("Sweep shard (lag):", f"{int(NEURAL_SWEEP_LAG_SHARD_INDEX) + 1}/{int(NEURAL_SWEEP_LAG_SHARD_COUNT)}" if int(NEURAL_SWEEP_LAG_SHARD_COUNT) > 1 else "full")
print("Markowitz long-only:", MARKOWITZ_LONG_ONLY)
print("Markowitz covariance shrinkage:", MARKOWITZ_COV_SHRINKAGE)
print("Markowitz ridge:", MARKOWITZ_RIDGE)
print("Markowitz min train obs:", MARKOWITZ_MIN_TRAIN_OBS)
print("Markowitz weight cap:", MARKOWITZ_WEIGHT_CAP)
print("Random pair trials:", RANDOM_PAIR_N_TRIALS, "| Random seed:", RANDOM_PAIR_SEED)
print("Torch device preference:", TORCH_DEVICE_PREFERENCE, "| Enable MPS fallback:", TORCH_ENABLE_MPS_FALLBACK)
CAPM_FACTOR_PATH = "FamaFrenchFull.csv"
CAPM_FACTOR_DATE_COL = "date"
CAPM_FACTOR_MARKET_EXCESS_COL = "mktrf"
CAPM_FACTOR_RF_COL = "rf"
CAPM_FACTOR_VALUES_IN_PERCENT = False

print("CAPM factor file:", CAPM_FACTOR_PATH)
print("Primary neural trading branch:", PRIMARY_NEURAL_BRANCH)


# %%
# ---------- Post-Neural CPU / SLURM Parallelism ----------
# Used by CPU-only stages such as ETE, DTW/KNN lag refinement,
# random baselines, and bootstrap analysis.
# Leave workers as None to auto-detect from SLURM_CPUS_PER_TASK when available.
NEURAL_POST_CPU_WORKERS = _env_int("NEURAL_POST_CPU_WORKERS", None)
NEURAL_POST_CPU_RESERVE = _env_int("NEURAL_POST_CPU_RESERVE", 1)
NEURAL_POST_CPU_BACKEND = _env_str("NEURAL_POST_CPU_BACKEND", "loky")   # "loky" or "threading"
NEURAL_POST_CPU_CHUNK_SIZE = _env_int("NEURAL_POST_CPU_CHUNK_SIZE", None)

POST_CPU_PROFILE_OVERRIDES = {
    "smoke": {
        "NEURAL_POST_CPU_WORKERS": 1,
        "NEURAL_POST_CPU_RESERVE": 0,
        "NEURAL_POST_CPU_BACKEND": "threading",
    },
}

if ACTIVE_RUN_PROFILE in POST_CPU_PROFILE_OVERRIDES:
    for key, value in POST_CPU_PROFILE_OVERRIDES[ACTIVE_RUN_PROFILE].items():
        globals()[key] = value

NEURAL_POST_CPU_WORKERS = _env_int("NEURAL_POST_CPU_WORKERS", NEURAL_POST_CPU_WORKERS)
NEURAL_POST_CPU_RESERVE = _env_int("NEURAL_POST_CPU_RESERVE", NEURAL_POST_CPU_RESERVE)
NEURAL_POST_CPU_BACKEND = _env_str("NEURAL_POST_CPU_BACKEND", NEURAL_POST_CPU_BACKEND)
NEURAL_POST_CPU_CHUNK_SIZE = _env_int("NEURAL_POST_CPU_CHUNK_SIZE", NEURAL_POST_CPU_CHUNK_SIZE)


# %%
# ---------- SLURM Array Window Sharding ----------
# If NEURAL_SLURM_WINDOW_CHUNK_SIZE is set, dynamic window runs can map
# SLURM array tasks to window_id ranges automatically.
# Set NEURAL_SLURM_ARRAY_MODE=pair to map array tasks to pair shards automatically.
# Set NEURAL_SLURM_ARRAY_MODE=threshold or lag to map array tasks to sweep shards automatically.
# Example:
#   sbatch --array=0-11 ...
#   NEURAL_SLURM_WINDOW_CHUNK_SIZE = 10
# or for one-indexed arrays:
#   sbatch --array=1-12 ...
#   leave NEURAL_SLURM_ARRAY_TASK_MIN = None so it reads SLURM_ARRAY_TASK_MIN
NEURAL_SLURM_WINDOW_CHUNK_SIZE = _env_int("NEURAL_SLURM_WINDOW_CHUNK_SIZE", None)
NEURAL_SLURM_ARRAY_TASK_ID = _env_int("NEURAL_SLURM_ARRAY_TASK_ID", None)
NEURAL_SLURM_ARRAY_TASK_MIN = _env_int("NEURAL_SLURM_ARRAY_TASK_MIN", None)

print("SLURM window chunk size:", NEURAL_SLURM_WINDOW_CHUNK_SIZE)
print("SLURM array task override:", NEURAL_SLURM_ARRAY_TASK_ID, "| task min override:", NEURAL_SLURM_ARRAY_TASK_MIN)


# %% [markdown]
# ## Cluster / SLURM RNN Fork Notes
# 
# This notebook is trimmed to the RNN execution path and keeps the regular notebook’s SLURM-aware config cells. Leave `NEURAL_POST_CPU_WORKERS = None` to read `SLURM_CPUS_PER_TASK`, use `NEURAL_SLURM_WINDOW_CHUNK_SIZE` with SLURM arrays for rolling-window sharding, and keep the data/universe/trading settings aligned with the GCT and MLP notebooks for direct comparisons later.
# 

# %% [markdown]
# ## Data Processing
# 

# %%
def load_and_preprocess_crsp(path: str,
                             *,
                             data_format: str = "auto",
                             column_map=None,
                             sector_col: str | None = None,
                             sector_map_path=None,
                             sector_map_key_col: str = "PERMNO",
                             sector_map_value_col: str = "sector",
                             required_cols=None,
                             ret_col: str = "ret_combined") -> pd.DataFrame:
    """Load and clean CRSP-style daily data with configurable schema mapping."""
    df = read_tabular_dataset(path, data_format=data_format)
    df = standardize_dataset_columns(df, column_map=column_map)
    df = attach_sector_labels(
        df,
        permno_col="PERMNO",
        sector_col=sector_col,
        sector_map_path=sector_map_path,
        sector_map_key_col=sector_map_key_col,
        sector_map_value_col=sector_map_value_col,
    )
    validate_dataset_schema(
        df,
        required_cols or ["PERMNO", "date", "PRC", "OPENPRC", "BIDLO", "ASKHI", "VOL"],
        path_like=path,
    )

    if "TICKER" not in df.columns:
        df["TICKER"] = pd.to_numeric(df["PERMNO"], errors="coerce").astype("Int64").astype(str)
    if "PERMCO" not in df.columns:
        df["PERMCO"] = np.nan

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = apply_security_identity_rules(
        df,
        permno_col="PERMNO",
        ticker_col="TICKER",
        date_col="date",
        alias_map=IDENTITY_TICKER_ALIASES,
        alias_path=IDENTITY_TICKER_ALIAS_PATH,
        exclusion_rules=IDENTITY_EXCLUSION_RULES,
        exclusion_path=IDENTITY_EXCLUSION_PATH,
    )
    df = df.sort_values(["PERMNO", "date"]).reset_index(drop=True)

    if "PRC" in df.columns:
        df["PRC"] = pd.to_numeric(df["PRC"], errors="coerce").abs()
    if "OPENPRC" in df.columns:
        df["OPENPRC"] = pd.to_numeric(df["OPENPRC"], errors="coerce").abs()

    cfacpr = pd.to_numeric(df.get("CFACPR", 1.0), errors="coerce")
    cfacpr = cfacpr.replace(0, np.nan).fillna(1.0)

    df["adj_open"] = pd.to_numeric(df.get("OPENPRC", np.nan), errors="coerce") / cfacpr
    df["adj_close"] = pd.to_numeric(df.get("PRC", np.nan), errors="coerce") / cfacpr
    df["adj_high"] = pd.to_numeric(df.get("ASKHI", np.nan), errors="coerce") / cfacpr
    df["adj_low"] = pd.to_numeric(df.get("BIDLO", np.nan), errors="coerce") / cfacpr

    cfacshr = pd.to_numeric(df.get("CFACSHR", 1.0), errors="coerce")
    cfacshr = cfacshr.replace(0, np.nan).fillna(1.0)
    df["adj_vol"] = pd.to_numeric(df.get("VOL", np.nan), errors="coerce") * cfacshr

    ret = pd.to_numeric(df.get("RET", 0.0), errors="coerce")
    dlret = pd.to_numeric(df.get("DLRET", 0.0), errors="coerce")

    ret_f = (1.0 + ret).fillna(1.0)
    dlret_f = (1.0 + dlret).fillna(1.0)
    df[ret_col] = ret_f * dlret_f - 1.0

    return df


def _compute_vol_estimators_for_item(item):
    item_index, permno, group_df, window, trading_days = item
    g = group_df.sort_values("date").copy()

    if "PERMNO" not in g.columns:
        g["PERMNO"] = permno

    o = np.log(g["adj_open"])
    h = np.log(g["adj_high"])
    l = np.log(g["adj_low"])
    c = np.log(g["adj_close"])

    log_hl = h - l
    log_co = c - o

    pk_var_daily = (log_hl ** 2) / (4.0 * np.log(2.0))
    gk_var_daily = 0.5 * (log_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (log_co ** 2)

    log_hc = h - c
    log_lc = l - c
    log_ho = h - o
    log_lo = l - o
    rs_var_daily = log_hc * log_ho + log_lc * log_lo

    log_oc_prev = o - c.shift(1)
    if window > 1:
        k = 0.34 / (1.34 + (window + 1) / (window - 1))
    else:
        k = 0.34 / 1.34

    sigma_o2 = log_oc_prev.rolling(window).var(ddof=1)
    sigma_c2 = log_co.rolling(window).var(ddof=1)
    sigma_rs2 = rs_var_daily.rolling(window).mean()
    yz_var = sigma_o2 + k * sigma_c2 + (1.0 - k) * sigma_rs2

    pk_var = pk_var_daily.rolling(window).mean().clip(lower=0)
    gk_var = gk_var_daily.rolling(window).mean().clip(lower=0)
    rs_var = rs_var_daily.rolling(window).mean().clip(lower=0)
    yz_var = yz_var.clip(lower=0)

    g["pk_vol"] = np.sqrt(pk_var * trading_days)
    g["gk_vol"] = np.sqrt(gk_var * trading_days)
    g["rs_vol"] = np.sqrt(rs_var * trading_days)
    g["yz_vol"] = np.sqrt(yz_var * trading_days)
    return item_index, g


def add_vol_estimators(df: pd.DataFrame, window: int = 21, trading_days: int = 252) -> pd.DataFrame:
    """Add Parkinson, Garman-Klass, Rogers-Satchell, and Yang-Zhang volatility estimators."""

    work = df.sort_values(["PERMNO", "date"]).copy()
    grouped = list(work.groupby("PERMNO", sort=True, group_keys=False))
    if not grouped:
        return work.reset_index(drop=True)

    items = [
        (idx, permno, group.copy(), int(window), int(trading_days))
        for idx, (permno, group) in enumerate(grouped)
    ]
    results = _run_post_stage_jobs_parallel(
        items,
        _compute_vol_estimators_for_item,
    )
    frames = [frame for _, frame in sorted(results, key=lambda item: item[0])]
    out = pd.concat(frames, axis=0, ignore_index=True) if frames else work.reset_index(drop=True)

    

    if "PERMNO" not in out.columns:
        raise ValueError("add_vol_estimators failed to preserve 'PERMNO'.")
    
    return out


def _build_frame_cache_metadata(df: pd.DataFrame) -> dict:
    out = {
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "columns": [str(col) for col in df.columns],
    }
    if "date" in df.columns:
        date_index = pd.Index(pd.to_datetime(df["date"], errors="coerce")).dropna().sort_values()
        out["date_start"] = str(pd.Timestamp(date_index.min()).date()) if len(date_index) else ""
        out["date_end"] = str(pd.Timestamp(date_index.max()).date()) if len(date_index) else ""
        out["n_dates"] = int(len(date_index.unique())) if len(date_index) else 0
    if "PERMNO" in df.columns:
        permno_values = pd.to_numeric(df["PERMNO"], errors="coerce")
        out["n_permnos"] = int(permno_values.nunique(dropna=True))
    return out


def load_cached_preprocessed_crsp(path: str,
                                  *,
                                  data_format: str = "auto",
                                  column_map=None,
                                  sector_col: str | None = None,
                                  sector_map_path=None,
                                  sector_map_key_col: str = "PERMNO",
                                  sector_map_value_col: str = "sector",
                                  required_cols=None,
                                  ret_col: str = "ret_combined",
                                  cache_namespace: str = "neural_shared_inputs") -> pd.DataFrame:
    metadata = {
        "data_path": _cache_file_fingerprint(path),
        "data_format": str(data_format),
        "column_map": _cache_jsonable(column_map or {}),
        "sector_col": sector_col,
        "sector_map_path": _cache_file_fingerprint(sector_map_path),
        "sector_map_key_col": str(sector_map_key_col),
        "sector_map_value_col": str(sector_map_value_col),
        "required_cols": [str(col) for col in (required_cols or ["PERMNO", "date", "PRC", "OPENPRC", "BIDLO", "ASKHI", "VOL"])],
        "ret_col": str(ret_col),
        "identity_rules": get_security_identity_cache_metadata(),
    }

    def _compute():
        return load_and_preprocess_crsp(
            path,
            data_format=data_format,
            column_map=column_map,
            sector_col=sector_col,
            sector_map_path=sector_map_path,
            sector_map_key_col=sector_map_key_col,
            sector_map_value_col=sector_map_value_col,
            required_cols=required_cols,
            ret_col=ret_col,
        )

    return pd.DataFrame(
        cache_result(
            namespace=cache_namespace,
            stage="preprocessed_crsp",
            metadata=metadata,
            compute_fn=_compute,
            use_cache=bool(globals().get("CACHE_ENABLE", True)),
        )
    )


def add_cached_vol_estimators(df: pd.DataFrame,
                              window: int = 21,
                              trading_days: int = 252,
                              *,
                              cache_namespace: str = "neural_shared_inputs") -> pd.DataFrame:
    work = df.copy()
    metadata = {
        "source_frame": _build_frame_cache_metadata(work),
        "source_data_path": _cache_file_fingerprint(globals().get("DATA_PATH", "")),
        "identity_rules": get_security_identity_cache_metadata(),
        "window": int(window),
        "trading_days": int(trading_days),
    }

    def _compute():
        return add_vol_estimators(work, window=window, trading_days=trading_days)

    return pd.DataFrame(
        cache_result(
            namespace=cache_namespace,
            stage="volatility_estimators",
            metadata=metadata,
            compute_fn=_compute,
            use_cache=bool(globals().get("CACHE_ENABLE", True)),
        )
    )


def build_vol_feature_matrix(df: pd.DataFrame, min_obs: int = 60) -> pd.DataFrame:
    """Aggregate daily volatility series into a stable per-asset feature table."""
    print("build_vol_feature_matrix columns:", list(df.columns))
    print("PERMNO in columns?", "PERMNO" in df.columns)
    if "PERMNO" in df.columns:
        print("PERMNO dtype:", df["PERMNO"].dtype)
        print("PERMNO nulls:", df["PERMNO"].isna().sum())
        print("PERMNO sample:", df["PERMNO"].head(10).tolist())
        print(df[["PERMNO", "TICKER"]].head(10))
    else:
        print(df.head(10))
    print("Unique PERMNO count:", df["PERMNO"].nunique())
    print("First 10 unique PERMNOs:", df["PERMNO"].dropna().astype(str).unique()[:10])

    vol_cols = ["pk_vol", "gk_vol", "rs_vol", "yz_vol"]
    output_cols = ["PERMNO", "TICKER", "n_obs"] + [f"{col}_{stat}" for col in vol_cols for stat in ("mean", "std")]
    records = []

    for permno, x in df.groupby("PERMNO", sort=True):
        x = x.dropna(subset=vol_cols)
        if len(x) < min_obs:
            continue
        record = {
            "PERMNO": x["PERMNO"].iloc[0],
            "TICKER": x["TICKER"].iloc[0] if "TICKER" in x.columns else str(permno),
            "n_obs": int(len(x)),
        }
        for c in vol_cols:
            record[f"{c}_mean"] = x[c].mean()
            record[f"{c}_std"] = x[c].std(ddof=1)
        records.append(record)

    if not records:
        return pd.DataFrame(columns=output_cols)

    feats = pd.DataFrame.from_records(records)
    feats = feats.dropna(axis=0, how="any").reset_index(drop=True)
    if "PERMNO" in feats.columns:
        feats["PERMNO"] = pd.to_numeric(feats["PERMNO"], errors="coerce").astype("Int64")
    return feats
def gmm_cluster_vol(feats: pd.DataFrame, n_components: int = 3, random_state: int = 42):
    """Cluster assets by volatility profile."""
    feature_cols = [c for c in feats.columns if c.endswith("_mean") or c.endswith("_std")]

    X = feats[feature_cols].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    gmm = GaussianMixture(n_components=n_components, covariance_type="full", random_state=random_state)
    cluster_id = gmm.fit_predict(Xs)

    out = feats.copy()
    out["cluster_id"] = cluster_id

    ordered = out.groupby("cluster_id")["yz_vol_mean"].mean().sort_values().index.to_list()
    names = ["low", "medium", "high", "very_high", "ultra"]
    label_map = {cid: names[i] for i, cid in enumerate(ordered)}
    out["vol_cluster"] = out["cluster_id"].map(label_map)
    return out, gmm, scaler


# %% [markdown]
# ## Causal Inference Helpers
# 

# %%
def coerce_pair_return_panel(panel, universe_permnos):
    asset_index = pd.Index(pd.Series(universe_permnos).dropna().astype(int).unique(), name="PERMNO")
    if panel is None:
        return pd.DataFrame(columns=asset_index)

    wide = pd.DataFrame(panel).copy()
    try:
        wide.index = pd.Index(pd.to_datetime(wide.index, errors="coerce"), name=getattr(wide.index, "name", None) or "date")
    except Exception:
        wide.index = pd.Index(wide.index, name=getattr(wide.index, "name", None) or "date")
    wide = wide[~pd.isna(wide.index)].copy()

    if len(wide.columns):
        wide.columns = pd.Index(pd.to_numeric(pd.Index(wide.columns), errors="coerce").astype("Int64"), name="PERMNO")
    else:
        wide.columns = pd.Index([], dtype="Int64", name="PERMNO")

    return wide.reindex(columns=asset_index).sort_index()


def slice_pair_return_panel(panel, universe_permnos, window_start=None, window_end=None):
    wide = coerce_pair_return_panel(panel, universe_permnos)
    if len(wide) == 0:
        return wide

    mask = pd.Series(True, index=wide.index)
    if window_start is not None:
        mask &= wide.index >= pd.Timestamp(window_start)
    if window_end is not None:
        mask &= wide.index <= pd.Timestamp(window_end)
    return wide.loc[mask].copy()


def build_pair_return_panel(df, universe_permnos, ret_col=RET_COL):
    """Build a reusable date x asset panel for pair extraction."""
    asset_index = pd.Index(pd.Series(universe_permnos).dropna().astype(int).unique(), name="PERMNO")
    sub = (
        df.loc[df["PERMNO"].isin(asset_index), ["date", "PERMNO", ret_col]]
          .drop_duplicates(subset=["date", "PERMNO"])
          .copy()
    )
    if sub.empty:
        empty_panel = pd.DataFrame(index=pd.Index([], name="date"), columns=asset_index)
        return coerce_pair_return_panel(empty_panel, universe_permnos)

    wide = (
        sub.pivot(index="date", columns="PERMNO", values=ret_col)
           .reindex(columns=asset_index)
           .sort_index()
    )
    return coerce_pair_return_panel(wide, universe_permnos)


def get_pair_returns(df, permno_x, permno_y, ret_col=RET_COL, panel=None):
    """Align pair returns as Y (target) and X (driver)."""
    if panel is None:
        panel = build_pair_return_panel(df, [permno_x, permno_y], ret_col=ret_col)
    else:
        panel = coerce_pair_return_panel(panel, [permno_x, permno_y])

    columns = pd.Index(panel.columns)
    if int(permno_y) not in columns or int(permno_x) not in columns:
        return pd.DataFrame(columns=["Y", "X"])

    wide = panel.loc[:, [int(permno_y), int(permno_x)]].dropna()
    return pd.DataFrame({"Y": wide.iloc[:, 0], "X": wide.iloc[:, 1]}, index=wide.index)


def get_returns_matrix(df, universe_permnos, ret_col=RET_COL, panel=None):
    """Build date x asset return matrix for selected universe."""
    if panel is None:
        panel = build_pair_return_panel(df, universe_permnos, ret_col=ret_col)
    else:
        panel = coerce_pair_return_panel(panel, universe_permnos)
    return build_returns_matrix_from_panel(panel, universe_permnos)


def build_returns_matrix_from_panel(panel, universe_permnos):
    wide = coerce_pair_return_panel(panel, universe_permnos)
    return wide.dropna(axis=0, how="any").sort_index()


def _shared_pair_input_metadata_from_panel(panel, universe_permnos, ret_col=RET_COL, extra_meta=None):
    wide = coerce_pair_return_panel(panel, universe_permnos)
    asset_ids = sorted(map(int, pd.Index(universe_permnos).dropna().astype(int).unique().tolist()))
    panel_index = pd.Index(pd.to_datetime(wide.index, errors="coerce")).dropna().sort_values()
    metadata = {
        "ret_col": str(ret_col),
        "asset_ids": asset_ids,
        "panel_n_rows": int(len(wide)),
        "panel_n_dates": int(panel_index.nunique()) if len(panel_index) else 0,
        "panel_start": str(pd.Timestamp(panel_index.min()).date()) if len(panel_index) else "",
        "panel_end": str(pd.Timestamp(panel_index.max()).date()) if len(panel_index) else "",
    }
    if extra_meta is not None:
        metadata["extra"] = _cache_jsonable(extra_meta)
    return metadata


def load_cached_pair_return_panel(df,
                                  universe_permnos,
                                  ret_col=RET_COL,
                                  cache_namespace="neural_shared_inputs",
                                  stage="pair_panels",
                                  extra_meta=None):
    asset_ids = sorted(map(int, pd.Index(universe_permnos).dropna().astype(int).unique().tolist()))
    date_index = pd.Index(pd.to_datetime(df["date"], errors="coerce")).dropna().sort_values()
    metadata = {
        "ret_col": str(ret_col),
        "asset_ids": asset_ids,
        "source_n_rows": int(len(df)),
        "source_n_dates": int(date_index.nunique()) if len(date_index) else 0,
        "dataset_start": str(pd.Timestamp(date_index.min()).date()) if len(date_index) else "",
        "dataset_end": str(pd.Timestamp(date_index.max()).date()) if len(date_index) else "",
    }
    if extra_meta is not None:
        metadata["extra"] = _cache_jsonable(extra_meta)

    def _compute():
        return build_pair_return_panel(df, universe_permnos, ret_col=ret_col)

    panel = cache_result(
        namespace=cache_namespace,
        stage=stage,
        metadata=metadata,
        compute_fn=_compute,
        use_cache=bool(globals().get("CACHE_ENABLE", True)),
    )
    return coerce_pair_return_panel(panel, universe_permnos)


def load_cached_returns_matrix(df,
                               universe_permnos,
                               ret_col=RET_COL,
                               cache_namespace="neural_shared_inputs",
                               stage="returns_matrices",
                               extra_meta=None,
                               pair_panel=None):
    if pair_panel is None:
        pair_panel = load_cached_pair_return_panel(
            df,
            universe_permnos,
            ret_col=ret_col,
            cache_namespace=cache_namespace,
            stage="pair_panels",
            extra_meta=extra_meta,
        )
    else:
        pair_panel = coerce_pair_return_panel(pair_panel, universe_permnos)

    metadata = _shared_pair_input_metadata_from_panel(
        pair_panel,
        universe_permnos,
        ret_col=ret_col,
        extra_meta=extra_meta,
    )

    def _compute():
        return build_returns_matrix_from_panel(pair_panel, universe_permnos)

    returns_df = cache_result(
        namespace=cache_namespace,
        stage=stage,
        metadata=metadata,
        compute_fn=_compute,
        use_cache=bool(globals().get("CACHE_ENABLE", True)),
    )
    return pd.DataFrame(returns_df).sort_index()

def build_returns_matrix_from_panel(panel, universe_permnos):
    wide = coerce_pair_return_panel(panel, universe_permnos)
    return wide.dropna(axis=0, how="any").sort_index()


def _shared_pair_input_metadata_from_panel(panel, universe_permnos, ret_col=RET_COL, extra_meta=None):
    wide = coerce_pair_return_panel(panel, universe_permnos)
    asset_ids = sorted(map(int, pd.Index(universe_permnos).dropna().astype(int).unique().tolist()))
    panel_index = pd.Index(pd.to_datetime(wide.index, errors="coerce")).dropna().sort_values()
    metadata = {
        "ret_col": str(ret_col),
        "asset_ids": asset_ids,
        "panel_n_rows": int(len(wide)),
        "panel_n_dates": int(panel_index.nunique()) if len(panel_index) else 0,
        "panel_start": str(pd.Timestamp(panel_index.min()).date()) if len(panel_index) else "",
        "panel_end": str(pd.Timestamp(panel_index.max()).date()) if len(panel_index) else "",
    }
    if extra_meta is not None:
        metadata["extra"] = _cache_jsonable(extra_meta)
    return metadata


def load_cached_pair_return_panel(df,
                                  universe_permnos,
                                  ret_col=RET_COL,
                                  cache_namespace="neural_shared_inputs",
                                  stage="pair_panels",
                                  extra_meta=None):
    asset_ids = sorted(map(int, pd.Index(universe_permnos).dropna().astype(int).unique().tolist()))
    date_index = pd.Index(pd.to_datetime(df["date"], errors="coerce")).dropna().sort_values()
    metadata = {
        "ret_col": str(ret_col),
        "asset_ids": asset_ids,
        "source_n_rows": int(len(df)),
        "source_n_dates": int(date_index.nunique()) if len(date_index) else 0,
        "dataset_start": str(pd.Timestamp(date_index.min()).date()) if len(date_index) else "",
        "dataset_end": str(pd.Timestamp(date_index.max()).date()) if len(date_index) else "",
    }
    if extra_meta is not None:
        metadata["extra"] = _cache_jsonable(extra_meta)

    def _compute():
        return build_pair_return_panel(df, universe_permnos, ret_col=ret_col)

    panel = cache_result(
        namespace=cache_namespace,
        stage=stage,
        metadata=metadata,
        compute_fn=_compute,
        use_cache=bool(globals().get("CACHE_ENABLE", True)),
    )
    return coerce_pair_return_panel(panel, universe_permnos)


def load_cached_returns_matrix(df,
                               universe_permnos,
                               ret_col=RET_COL,
                               cache_namespace="neural_shared_inputs",
                               stage="returns_matrices",
                               extra_meta=None,
                               pair_panel=None):
    if pair_panel is None:
        pair_panel = load_cached_pair_return_panel(
            df,
            universe_permnos,
            ret_col=ret_col,
            cache_namespace=cache_namespace,
            stage="pair_panels",
            extra_meta=extra_meta,
        )
    else:
        pair_panel = coerce_pair_return_panel(pair_panel, universe_permnos)

    metadata = _shared_pair_input_metadata_from_panel(
        pair_panel,
        universe_permnos,
        ret_col=ret_col,
        extra_meta=extra_meta,
    )

    def _compute():
        return build_returns_matrix_from_panel(pair_panel, universe_permnos)

    returns_df = cache_result(
        namespace=cache_namespace,
        stage=stage,
        metadata=metadata,
        compute_fn=_compute,
        use_cache=bool(globals().get("CACHE_ENABLE", True)),
    )
    return pd.DataFrame(returns_df).sort_index()



# %% [markdown]
# ## Neural Granger (Nonlinear)
# 

# %%

_ORIGINAL_GET_DATASET_UNIVERSE_CACHE_METADATA = globals().get("get_dataset_universe_cache_metadata")


def resolve_neural_opt_mode(mode=None):
    mode_value = globals().get("NEURAL_OPT_MODE", "strict") if mode is None else mode
    mode_name = str(mode_value).strip().lower()
    if mode_name not in {"strict", "accelerated"}:
        raise ValueError(f"NEURAL_OPT_MODE must be 'strict' or 'accelerated'; got {mode_value!r}.")
    return mode_name


def resolve_neural_perm_batch_size(batch_size=None):
    batch_value = globals().get("NEURAL_PERM_BATCH_SIZE", 8) if batch_size is None else batch_size
    return max(1, int(batch_value))


def resolve_neural_accel_engine(engine=None):
    engine_value = globals().get("NEURAL_ACCEL_ENGINE", "classic") if engine is None else engine
    engine_name = str(engine_value).strip().lower()
    if engine_name not in {"classic", "batched"}:
        raise ValueError(f"NEURAL_ACCEL_ENGINE must be 'classic' or 'batched'; got {engine_value!r}.")
    return engine_name


def resolve_neural_batched_multi_fit_size(size=None):
    size_value = globals().get("NEURAL_BATCHED_MULTI_FIT_SIZE", 8) if size is None else size
    return max(1, int(size_value))


def resolve_rnn_pair_multi_fit_size(size=None, device=None):
    size_value = globals().get("NEURAL_RNN_PAIR_MULTI_FIT_SIZE", 2) if size is None else size
    size_value = max(1, int(size_value))
    device_name = resolve_runtime_torch_device_name(device)
    if device_name not in {"cuda", "mps"}:
        return 1
    return size_value


def resolve_neural_torch_compile_mode(mode=None):
    mode_value = globals().get("NEURAL_TORCH_COMPILE", "auto") if mode is None else mode
    mode_name = str(mode_value).strip().lower()
    if mode_name not in {"auto", "on", "off"}:
        raise ValueError(f"NEURAL_TORCH_COMPILE must be 'auto', 'on', or 'off'; got {mode_value!r}.")
    return mode_name


def resolve_neural_torch_compile_enabled(device=None, mode=None):
    mode_name = resolve_neural_torch_compile_mode(mode)
    if mode_name == "off":
        return False
    if globals().get("torch") is None or not hasattr(torch, "compile"):
        return False
    if mode_name == "on":
        return True

    device_name = _resolve_neural_runtime_device_name(backend="torch", device=device)
    return resolve_neural_opt_mode() == "accelerated" and device_name == "cuda"


def resolve_neural_tf32_mode(mode=None):
    mode_value = globals().get("NEURAL_TF32", "auto") if mode is None else mode
    mode_name = str(mode_value).strip().lower()
    if mode_name not in {"auto", "on", "off"}:
        raise ValueError(f"NEURAL_TF32 must be 'auto', 'on', or 'off'; got {mode_value!r}.")
    return mode_name


def resolve_neural_tf32_enabled(device=None, mode=None):
    mode_name = resolve_neural_tf32_mode(mode)
    if mode_name == "off" or globals().get("torch") is None:
        return False
    device_name = _resolve_neural_runtime_device_name(backend="torch", device=device)
    if device_name != "cuda":
        return False
    if mode_name == "on":
        return True
    return resolve_neural_opt_mode() == "accelerated"


def configure_neural_cuda_runtime(device=None, tf32_mode=None):
    tf32_enabled = resolve_neural_tf32_enabled(device=device, mode=tf32_mode)
    if globals().get("torch") is None:
        return tf32_enabled

    try:
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high" if tf32_enabled else "highest")
    except Exception:
        pass

    try:
        cuda_backend = getattr(torch.backends, "cuda", None)
        matmul_backend = getattr(cuda_backend, "matmul", None)
        if matmul_backend is not None and hasattr(matmul_backend, "allow_tf32"):
            matmul_backend.allow_tf32 = bool(tf32_enabled)
    except Exception:
        pass

    try:
        cudnn_backend = getattr(torch.backends, "cudnn", None)
        if cudnn_backend is not None and hasattr(cudnn_backend, "allow_tf32"):
            cudnn_backend.allow_tf32 = bool(tf32_enabled)
    except Exception:
        pass

    return tf32_enabled

def resolve_neural_amp_mode(mode=None):
    mode_value = globals().get("NEURAL_AMP", "auto") if mode is None else mode
    mode_name = str(mode_value).strip().lower()
    if mode_name not in {"auto", "on", "off"}:
        raise ValueError(f"NEURAL_AMP must be 'auto', 'on', or 'off'; got {mode_value!r}.")
    return mode_name


def resolve_neural_amp_dtype_name(dtype_name=None):
    dtype_value = globals().get("NEURAL_AMP_DTYPE", "bfloat16") if dtype_name is None else dtype_name
    dtype_name = str(dtype_value).strip().lower()
    if dtype_name != "bfloat16":
        raise ValueError(f"NEURAL_AMP_DTYPE currently supports only 'bfloat16'; got {dtype_value!r}.")
    return dtype_name


def resolve_neural_amp_enabled(device=None, mode=None, dtype_name=None):
    mode_name = resolve_neural_amp_mode(mode)
    if mode_name == "off" or globals().get("torch") is None:
        return False
    if resolve_neural_amp_dtype_name(dtype_name) != "bfloat16":
        return False
    device_name = _resolve_neural_runtime_device_name(backend="torch", device=device)
    if device_name != "cuda":
        return False
    try:
        is_bf16_supported = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(is_bf16_supported) and not bool(is_bf16_supported()):
            return False
    except Exception:
        return False
    if mode_name == "on":
        return True
    return resolve_neural_opt_mode() == "accelerated"


def _resolve_neural_amp_dtype(dtype_name=None):
    if globals().get("torch") is None:
        return None
    dtype_name = resolve_neural_amp_dtype_name(dtype_name)
    if dtype_name == "bfloat16":
        return torch.bfloat16
    return None


def _neural_autocast_context(device=None, enabled=None, amp_mode=None, amp_dtype_name=None):
    if globals().get("torch") is None:
        return nullcontext()
    device_name = _resolve_neural_runtime_device_name(backend="torch", device=device)
    amp_enabled = resolve_neural_amp_enabled(device=device_name, mode=amp_mode, dtype_name=amp_dtype_name) if enabled is None else bool(enabled)
    if not amp_enabled or device_name != "cuda":
        return nullcontext()
    amp_dtype = _resolve_neural_amp_dtype(amp_dtype_name)
    if amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=amp_dtype)

def _resolve_neural_runtime_device_name(backend=None, device=None):
    backend_name = str(backend).strip().lower() if backend is not None else ""
    if backend_name != "torch":
        return None

    if device is not None:
        return device.type.lower() if hasattr(device, "type") else str(device).strip().lower()

    for resolver_name in ("resolve_runtime_torch_device_name", "resolve_ngc_torch_device_name"):
        resolver = globals().get(resolver_name)
        if callable(resolver):
            try:
                return str(resolver()).strip().lower()
            except Exception:
                continue
    return None


def resolve_neural_pair_workers(backend=None, device=None, workers=None):
    worker_value = globals().get("NEURAL_PAIR_WORKERS", None) if workers is None else workers
    device_name = _resolve_neural_runtime_device_name(backend=backend, device=device)
    if device_name in {"cuda", "mps"}:
        return 1
    if worker_value is not None:
        return max(1, int(worker_value))
    cpu_count = os.cpu_count() or 1
    return max(1, min(8, cpu_count - 1))


def resolve_rnn_cpu_prep_workers(workers=None, device=None):
    worker_value = globals().get("NEURAL_RNN_PREP_WORKERS", None) if workers is None else workers
    if worker_value is not None:
        return max(0, int(worker_value))

    device_name = resolve_runtime_torch_device_name(device)
    if device_name not in {"cuda", "mps"}:
        return 0

    # Keep the prep pool conservative so the GPU owner thread still has headroom.
    auto_workers = resolve_neural_post_cpu_workers()
    return max(0, min(2, int(auto_workers) - 1))


def _run_rnn_pair_jobs_with_cpu_prep(pair_jobs, prepare_fn, compute_fn, prep_workers, compute_packet_fn=None, compute_packet_size=None):
    pair_jobs = list(pair_jobs)
    prep_workers = max(0, int(prep_workers))
    if not pair_jobs:
        return []
    if prep_workers <= 0:
        if callable(compute_packet_fn) and max(1, int(compute_packet_size or 1)) > 1:
            packet_result = compute_packet_fn(pair_jobs, [None] * len(pair_jobs))
            if isinstance(packet_result, tuple) and len(packet_result) == 2:
                return packet_result
            return packet_result, {}
        return [compute_fn(job, None) for job in pair_jobs], {}

    results = []
    summary_stats = {}
    pending = {}
    submit_index = 0
    consume_index = 0
    max_pending = max(1, prep_workers)
    packet_jobs = []
    packet_prepared = []
    packet_size = max(1, int(compute_packet_size or 1))

    def _flush_packet():
        nonlocal packet_jobs, packet_prepared, results
        if not packet_jobs:
            return
        if callable(compute_packet_fn) and len(packet_jobs) > 1:
            packet_result = compute_packet_fn(packet_jobs, packet_prepared)
            if isinstance(packet_result, tuple) and len(packet_result) == 2:
                packet_rows, packet_stats = packet_result
                results.extend(packet_rows)
                for key, value in dict(packet_stats or {}).items():
                    if isinstance(value, (int, float, np.integer, np.floating)):
                        summary_stats[key] = summary_stats.get(key, 0) + value
                    else:
                        summary_stats[key] = value
            else:
                results.extend(packet_result)
        else:
            results.extend(compute_fn(job, prepared_job) for job, prepared_job in zip(packet_jobs, packet_prepared))
        packet_jobs = []
        packet_prepared = []

    with ThreadPoolExecutor(max_workers=prep_workers) as executor:
        while consume_index < len(pair_jobs):
            while submit_index < len(pair_jobs) and len(pending) < max_pending:
                idx = int(submit_index)
                pending[idx] = executor.submit(prepare_fn, pair_jobs[idx])
                submit_index += 1

            future = pending.pop(int(consume_index))
            prepared_job = future.result()
            packet_jobs.append(pair_jobs[consume_index])
            packet_prepared.append(prepared_job)
            if len(packet_jobs) >= packet_size:
                _flush_packet()
            consume_index += 1

    _flush_packet()

    return results, summary_stats


def get_dataset_universe_cache_metadata() -> dict:
    base = {}
    if callable(_ORIGINAL_GET_DATASET_UNIVERSE_CACHE_METADATA):
        try:
            base.update(_ORIGINAL_GET_DATASET_UNIVERSE_CACHE_METADATA())
        except Exception:
            base = {}
    base.update(
        {
            "neural_opt_mode": resolve_neural_opt_mode(),
            "neural_accel_engine": resolve_neural_accel_engine(),
            "neural_batched_multi_fit_size": resolve_neural_batched_multi_fit_size(),
            "neural_pair_workers": resolve_neural_pair_workers(
                backend=globals().get("NGC_BACKEND", globals().get("RNN_TYPE", None)),
                device=globals().get("TORCH_DEVICE_PREFERENCE", None),
            ),
            "neural_perm_batch_size": resolve_neural_perm_batch_size(),
            "neural_amp_mode": resolve_neural_amp_mode(),
            "neural_amp_dtype": resolve_neural_amp_dtype_name(),
            "neural_tf32": resolve_neural_tf32_mode(),
            "neural_torch_compile": resolve_neural_torch_compile_mode(),
            "neural_pair_shard_strategy": "ordered_candidate_pairs_v2",
        }
    )
    return base


_NEURAL_ACCEL_WARNING_KEYS = set()


def _warn_neural_accel_once(key, message):
    if key in _NEURAL_ACCEL_WARNING_KEYS:
        return
    _NEURAL_ACCEL_WARNING_KEYS.add(key)
    warnings.warn(str(message))


def resolve_neural_effective_accel_engine(engine=None, opt_mode=None, backend=None, device=None, branch=None, warn=True):
    requested_engine = resolve_neural_accel_engine(engine)
    if resolve_neural_opt_mode(opt_mode) != "accelerated":
        return "classic"
    if requested_engine != "batched":
        return "classic"

    branch_name = "" if branch is None else str(branch).strip().lower()
    backend_hint = backend if backend is not None else ("torch" if branch_name == "rnn" else globals().get("NGC_BACKEND", "torch"))
    backend_name = str(backend_hint).strip().lower() if backend_hint is not None else ""
    device_name = _resolve_neural_runtime_device_name(
        backend=("torch" if branch_name == "rnn" else backend_name),
        device=device,
    )
    supports_batched = globals().get("torch") is not None and device_name == "cuda"
    if branch_name == "ngc":
        supports_batched = supports_batched and backend_name == "torch"
    elif branch_name == "rnn":
        supports_batched = supports_batched
    else:
        supports_batched = supports_batched and backend_name in {"", "torch"}

    if supports_batched:
        return "batched"

    if warn:
        _warn_neural_accel_once(
            ("accel-engine-fallback", branch_name, backend_name, device_name),
            f"Requested batched accelerated engine for {branch_name or 'neural'} but runtime backend/device "
            f"({backend_name or 'unknown'} / {device_name or 'unknown'}) does not support it; falling back to accelerated/classic.",
        )
    return "classic"

def _chunk_sequence(items, chunk_size):
    chunk_size = max(1, int(chunk_size))
    for start in range(0, len(items), chunk_size):
        yield items[start:start + chunk_size]


def _coerce_optional_nonnegative_int(value):
    if value is None:
        return None
    value = int(value)
    if value < 0:
        raise ValueError(f"Expected a nonnegative integer or None; got {value}.")
    return value


def _resolve_neural_slurm_relative_task_id(task_id=None, task_min=None):
    task_raw = globals().get("NEURAL_SLURM_ARRAY_TASK_ID", None) if task_id is None else task_id
    if task_raw is None:
        task_raw = os.environ.get("SLURM_ARRAY_TASK_ID", None)

    task_min_raw = globals().get("NEURAL_SLURM_ARRAY_TASK_MIN", None) if task_min is None else task_min
    if task_min_raw is None:
        task_min_raw = os.environ.get("SLURM_ARRAY_TASK_MIN", None)

    task_id_value = _coerce_optional_nonnegative_int(task_raw)
    task_min_value = _coerce_optional_nonnegative_int(task_min_raw)
    if task_id_value is None:
        return None
    if task_min_value is None:
        task_min_value = 0
    relative_task = int(task_id_value) - int(task_min_value)
    if relative_task < 0:
        raise ValueError(
            f"Resolved SLURM array position is negative; got task_id={task_id_value}, task_min={task_min_value}."
        )
    return int(relative_task)


def _resolve_neural_slurm_array_task_count():
    count_raw = os.environ.get("SLURM_ARRAY_TASK_COUNT", None)
    count = _coerce_optional_nonnegative_int(count_raw)
    if count is not None and int(count) > 0:
        return int(count)

    task_min_raw = globals().get("NEURAL_SLURM_ARRAY_TASK_MIN", None)
    if task_min_raw is None:
        task_min_raw = os.environ.get("SLURM_ARRAY_TASK_MIN", None)
    task_max_raw = os.environ.get("SLURM_ARRAY_TASK_MAX", None)
    task_min = _coerce_optional_nonnegative_int(task_min_raw)
    task_max = _coerce_optional_nonnegative_int(task_max_raw)
    if task_min is not None and task_max is not None and int(task_max) >= int(task_min):
        return int(task_max) - int(task_min) + 1
    return None


def resolve_neural_pair_shard(shard_index=None, shard_count=None):
    if shard_index is None and shard_count is None and str(globals().get("NEURAL_SLURM_ARRAY_MODE", "") or "").strip().lower() == "pair":
        rel_task = _resolve_neural_slurm_relative_task_id()
        task_count = _resolve_neural_slurm_array_task_count()
        if rel_task is not None and task_count is not None:
            shard_index, shard_count = rel_task, task_count

    shard_index = globals().get("NEURAL_PAIR_SHARD_INDEX", 0) if shard_index is None else shard_index
    shard_count = globals().get("NEURAL_PAIR_SHARD_COUNT", 1) if shard_count is None else shard_count
    shard_index = int(shard_index)
    shard_count = int(shard_count)
    if shard_count < 1:
        raise ValueError(f"NEURAL_PAIR_SHARD_COUNT must be >= 1; got {shard_count}.")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(
            f"NEURAL_PAIR_SHARD_INDEX must be in [0, {shard_count - 1}] when shard_count={shard_count}; got {shard_index}."
        )
    return shard_index, shard_count


def resolve_neural_window_id_range(window_id_start=None, window_id_end=None):
    window_id_start = globals().get("NEURAL_WINDOW_ID_START", None) if window_id_start is None else window_id_start
    window_id_end = globals().get("NEURAL_WINDOW_ID_END", None) if window_id_end is None else window_id_end
    start = _coerce_optional_nonnegative_int(window_id_start)
    end = _coerce_optional_nonnegative_int(window_id_end)

    if start is None and end is None:
        chunk_raw = globals().get("NEURAL_SLURM_WINDOW_CHUNK_SIZE", None)
        chunk_size = _coerce_optional_nonnegative_int(chunk_raw)
        if chunk_size is not None and int(chunk_size) > 0:
            relative_task = _resolve_neural_slurm_relative_task_id()
            if relative_task is not None:
                start = int(relative_task) * int(chunk_size)
                end = start + int(chunk_size) - 1

    if start is not None and end is not None and end < start:
        raise ValueError(f"NEURAL_WINDOW_ID_END must be >= NEURAL_WINDOW_ID_START; got start={start}, end={end}.")
    return start, end

def resolve_neural_sweep_shard(kind, shard_index=None, shard_count=None):
    kind_name = str(kind).strip().lower()
    if kind_name not in {"threshold", "lag"}:
        raise ValueError(f"Sweep shard kind must be 'threshold' or 'lag'; got {kind!r}.")
    prefix = "NEURAL_SWEEP_THRESHOLD" if kind_name == "threshold" else "NEURAL_SWEEP_LAG"
    if shard_index is None and shard_count is None and str(globals().get("NEURAL_SLURM_ARRAY_MODE", "") or "").strip().lower() == kind_name:
        rel_task = _resolve_neural_slurm_relative_task_id()
        task_count = _resolve_neural_slurm_array_task_count()
        if rel_task is not None and task_count is not None:
            shard_index, shard_count = rel_task, task_count

    shard_index = globals().get(f"{prefix}_SHARD_INDEX", 0) if shard_index is None else shard_index
    shard_count = globals().get(f"{prefix}_SHARD_COUNT", 1) if shard_count is None else shard_count
    shard_index = int(shard_index)
    shard_count = int(shard_count)
    if shard_count < 1:
        raise ValueError(f"{prefix}_SHARD_COUNT must be >= 1; got {shard_count}.")
    if shard_index < 0 or shard_index >= shard_count:
        raise ValueError(
            f"{prefix}_SHARD_INDEX must be in [0, {shard_count - 1}] when shard_count={shard_count}; got {shard_index}."
        )
    return shard_index, shard_count


def _slice_items_for_shard(items, shard_index, shard_count):
    items = list(items)
    if int(shard_count) <= 1:
        return items
    return [item for pos, item in enumerate(items) if pos % int(shard_count) == int(shard_index)]


def _max_feasible_pair_lag(n_rows, test_frac=0.3, min_train=50, min_test=20):
    n_rows = int(n_rows)
    if n_rows <= 0:
        return -1

    best = -1
    split_ratio = 1.0 - float(test_frac)
    for lag in range(n_rows):
        n_obs = n_rows - lag
        split = int(np.floor(split_ratio * n_obs))
        if split >= int(min_train) and (n_obs - split) >= int(min_test):
            best = lag
    return int(best)


def _null_pair_lag_result(lag, n_obs):
    return {
        "lag": int(lag),
        "n_obs": int(max(int(n_obs), 0)),
        "mse_restricted": np.nan,
        "mse_full": np.nan,
        "delta_mse": np.nan,
        "rel_gain": np.nan,
        "p_value": np.nan,
    }


def _maybe_compile_torch_module(model, enabled=False):
    if not enabled or globals().get("torch") is None or not hasattr(torch, "compile"):
        return model
    try:
        return torch.compile(model)
    except Exception:
        return model


def _fit_torch_regressor_model(
    model,
    X_core_t,
    y_core_t,
    X_val_t,
    y_val_t,
    optimizer,
    loss_fn,
    max_epochs,
    batch_size,
    patience,
    random_state=42,
    grad_clip_max_norm=None,
    use_torch_shuffle=False,
    amp_enabled=None,
    amp_dtype_name=None,
):
    n_core = int(y_core_t.shape[0])
    if n_core < 1:
        return model

    batch_size = max(1, min(int(batch_size), n_core))
    rng = None if bool(use_torch_shuffle) else np.random.default_rng(int(random_state))
    torch_generator = None
    if bool(use_torch_shuffle):
        torch_generator = torch.Generator()
        torch_generator.manual_seed(int(random_state))

    best_state = None
    best_val = np.inf
    epochs_without_improve = 0
    device_hint = getattr(X_core_t, "device", None)

    for _epoch in range(int(max_epochs)):
        model.train()
        if batch_size >= n_core:
            optimizer.zero_grad(set_to_none=True)
            with _neural_autocast_context(device=device_hint, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
                pred = model(X_core_t).squeeze(-1)
            loss = loss_fn(pred.float(), y_core_t.float())
            loss.backward()
            if grad_clip_max_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_max_norm))
            optimizer.step()
        else:
            if torch_generator is not None:
                epoch_perm = torch.randperm(n_core, generator=torch_generator).to(X_core_t.device)
            else:
                epoch_perm = torch.as_tensor(
                    rng.permutation(n_core),
                    dtype=torch.long,
                    device=X_core_t.device,
                )

            for start in range(0, n_core, batch_size):
                batch_idx = epoch_perm[start:start + batch_size]
                xb = X_core_t.index_select(0, batch_idx)
                yb = y_core_t.index_select(0, batch_idx)
                optimizer.zero_grad(set_to_none=True)
                with _neural_autocast_context(device=device_hint, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
                    pred = model(xb).squeeze(-1)
                loss = loss_fn(pred.float(), yb.float())
                loss.backward()
                if grad_clip_max_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_max_norm))
                optimizer.step()

        model.eval()
        with torch.no_grad():
            with _neural_autocast_context(device=device_hint, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
                val_pred = model(X_val_t).squeeze(-1)
            val_loss = float(loss_fn(val_pred.float(), y_val_t.float()).item())

        if val_loss + 1e-8 < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= int(patience):
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model

def _combine_random_states(random_states):
    if random_states is None:
        values = [0]
    elif np.isscalar(random_states):
        values = [int(random_states)]
    else:
        values = [int(value) for value in list(random_states)]
    seed_seq = np.random.SeedSequence(values)
    return int(seed_seq.generate_state(1, dtype=np.uint32)[0])


class BatchedLinear(nn.Module):
    def __init__(self, model_count, in_features, out_features):
        super().__init__()
        self.model_count = int(model_count)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(self.model_count, self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.empty(self.model_count, self.out_features))
        self.reset_parameters()

    def reset_parameters(self):
        for model_idx in range(self.model_count):
            nn.init.kaiming_uniform_(self.weight[model_idx], a=np.sqrt(5.0))
            fan_in = self.in_features
            bound = 1.0 / np.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias[model_idx], -bound, bound)

    def forward(self, x):
        return torch.einsum("bni,boi->bno", x, self.weight) + self.bias[:, None, :]


class BatchedTorchMLPRegressor(nn.Module):
    def __init__(self, model_count, input_dim, hidden_layer_sizes=(32, 16), dropout=0.0):
        super().__init__()
        self.model_count = int(model_count)
        self.dropout = float(dropout)
        hidden_sizes = tuple(int(h) for h in hidden_layer_sizes)
        dims = (int(input_dim),) + hidden_sizes + (1,)
        self.layers = nn.ModuleList(
            [BatchedLinear(self.model_count, dims[idx], dims[idx + 1]) for idx in range(len(dims) - 1)]
        )

    def forward(self, x):
        out = x
        last_idx = len(self.layers) - 1
        for layer_idx, layer in enumerate(self.layers):
            out = layer(out)
            if layer_idx != last_idx:
                out = torch.relu(out)
                if self.dropout > 0:
                    out = nn.functional.dropout(out, p=self.dropout, training=self.training)
        return out.squeeze(-1)


def _fit_batched_torch_models_shared_targets(
    model,
    X_core_t,
    y_core_t,
    X_val_t,
    y_val_t,
    optimizer,
    max_epochs,
    batch_size,
    patience,
    random_state=42,
    grad_clip_max_norm=None,
    use_torch_shuffle=False,
    amp_enabled=None,
    amp_dtype_name=None,
):
    n_models = int(X_core_t.shape[0])
    n_core = int(X_core_t.shape[1])
    if n_models < 1 or n_core < 1:
        return model

    batch_size = max(1, min(int(batch_size), n_core))
    rng = None if bool(use_torch_shuffle) else np.random.default_rng(int(random_state))
    torch_generator = None
    if bool(use_torch_shuffle):
        torch_generator = torch.Generator()
        torch_generator.manual_seed(int(random_state))

    best_state = None
    best_val = np.inf
    epochs_without_improve = 0
    device_hint = getattr(X_core_t, "device", None)

    for _epoch in range(int(max_epochs)):
        model.train()
        if batch_size >= n_core:
            optimizer.zero_grad(set_to_none=True)
            with _neural_autocast_context(device=device_hint, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
                pred = model(X_core_t)
            target = y_core_t.unsqueeze(0).expand_as(pred)
            loss = nn.functional.mse_loss(pred.float(), target.float())
            loss.backward()
            if grad_clip_max_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_max_norm))
            optimizer.step()
        else:
            if torch_generator is not None:
                epoch_perm = torch.randperm(n_core, generator=torch_generator).to(X_core_t.device)
            else:
                epoch_perm = torch.as_tensor(
                    rng.permutation(n_core),
                    dtype=torch.long,
                    device=X_core_t.device,
                )

            for start in range(0, n_core, batch_size):
                batch_idx = epoch_perm[start:start + batch_size]
                xb = X_core_t.index_select(1, batch_idx)
                yb = y_core_t.index_select(0, batch_idx)
                optimizer.zero_grad(set_to_none=True)
                with _neural_autocast_context(device=device_hint, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
                    pred = model(xb)
                target = yb.unsqueeze(0).expand_as(pred)
                loss = nn.functional.mse_loss(pred.float(), target.float())
                loss.backward()
                if grad_clip_max_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_max_norm))
                optimizer.step()

        model.eval()
        with torch.no_grad():
            with _neural_autocast_context(device=device_hint, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
                val_pred = model(X_val_t)
            val_target = y_val_t.unsqueeze(0).expand_as(val_pred)
            val_loss = float(nn.functional.mse_loss(val_pred.float(), val_target.float()).item())

        if val_loss + 1e-8 < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= int(patience):
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model

def _to_device_float_tensor(value, device_obj):
    if globals().get("torch") is None:
        raise ImportError("PyTorch is required for device tensor operations.")
    if torch.is_tensor(value):
        return value.to(device=device_obj, dtype=torch.float32)
    return torch.as_tensor(value, dtype=torch.float32, device=device_obj)


def _fit_batched_torch_mlp_mse_prepared(
    X_train_stack_s,
    y_train_s,
    X_test_stack_s,
    y_test,
    y_mu,
    y_sd,
    hidden_layer_sizes=(32, 16),
    alpha=1e-4,
    max_iter=300,
    random_states=None,
    device=None,
    torch_lr=1e-3,
    torch_batch_size=64,
    torch_patience=20,
    torch_dropout=0.0,
    compile_model=None,
):
    device_name = resolve_ngc_torch_device_name(device)
    device_obj = torch.device(device_name)
    configure_neural_cuda_runtime(device=device_name)
    amp_enabled = resolve_neural_amp_enabled(device=device_name)
    amp_dtype_name = resolve_neural_amp_dtype_name()

    X_train_stack_t = _to_device_float_tensor(X_train_stack_s, device_obj)
    X_test_stack_t = _to_device_float_tensor(X_test_stack_s, device_obj)
    if globals().get("torch") is not None and torch.is_tensor(y_train_s):
        y_train_s = y_train_s.detach().cpu().numpy()
    if globals().get("torch") is not None and torch.is_tensor(y_test):
        y_test = y_test.detach().cpu().numpy()
    y_train_s = np.asarray(y_train_s, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=float)

    if X_train_stack_t.ndim != 3 or X_test_stack_t.ndim != 3:
        raise ValueError("Batched MLP tensors must have shape [model, sample, feature].")

    n_models, n_obs, input_dim = (int(dim) for dim in X_train_stack_t.shape)
    if n_models < 1:
        return np.asarray([], dtype=float)
    if n_obs < 10:
        return np.full(n_models, np.nan, dtype=float)

    val_n = max(1, int(np.floor(0.15 * n_obs)))
    if n_obs - val_n < 5:
        val_n = 1
    if n_obs - val_n < 1:
        return np.full(n_models, np.nan, dtype=float)

    X_core_t = X_train_stack_t[:, :-val_n, :]
    y_core = y_train_s[:-val_n]
    X_val_t = X_train_stack_t[:, -val_n:, :]
    y_val = y_train_s[-val_n:]
    if len(y_core) == 0:
        return np.full(n_models, np.nan, dtype=float)

    combined_seed = _combine_random_states(random_states)
    torch.manual_seed(int(combined_seed))
    if device_name == "cuda":
        torch.cuda.manual_seed_all(int(combined_seed))

    compile_enabled = (
        resolve_neural_torch_compile_enabled(device=device_name)
        if compile_model is None else bool(compile_model)
    )

    model = BatchedTorchMLPRegressor(
        n_models,
        input_dim=input_dim,
        hidden_layer_sizes=hidden_layer_sizes,
        dropout=torch_dropout,
    ).to(device_obj)
    model = _maybe_compile_torch_module(model, enabled=compile_enabled)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(torch_lr), weight_decay=float(alpha))

    y_core_t = torch.as_tensor(y_core, dtype=torch.float32, device=device_obj)
    y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=device_obj)
    batch_size = max(1, min(int(torch_batch_size), len(y_core)))

    model = _fit_batched_torch_models_shared_targets(
        model,
        X_core_t,
        y_core_t,
        X_val_t,
        y_val_t,
        optimizer,
        max_epochs=max_iter,
        batch_size=batch_size,
        patience=torch_patience,
        random_state=combined_seed,
        grad_clip_max_norm=None,
        use_torch_shuffle=False,
        amp_enabled=amp_enabled,
        amp_dtype_name=amp_dtype_name,
    )

    with torch.no_grad():
        with _neural_autocast_context(device=device_name, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
            pred_test_s = model(X_test_stack_t).float().detach().cpu().numpy()

    pred_test = pred_test_s * y_sd + y_mu
    errors = (pred_test - y_test.reshape(1, -1)) ** 2
    return np.asarray(np.mean(errors, axis=1), dtype=float)

def _build_ngc_batched_device_cache(prepared, device=None):
    if globals().get("torch") is None:
        return None
    device_name = resolve_ngc_torch_device_name(device)
    if device_name != "cuda":
        return None
    device_obj = torch.device(device_name)
    configure_neural_cuda_runtime(device=device_name)
    return {
        "device_name": device_name,
        "device_obj": device_obj,
        "Xy_train_t": _to_device_float_tensor(prepared["Xy_train_s"], device_obj),
        "Xx_train_t": _to_device_float_tensor(prepared["Xx_train_s"], device_obj),
        "Xy_test_t": _to_device_float_tensor(prepared["Xy_test_s"], device_obj),
        "Xx_test_t": _to_device_float_tensor(prepared["Xx_test_s"], device_obj),
    }


def _assemble_ngc_batched_perm_packet_on_device(device_cache, packet):
    if not packet:
        return None

    device_obj = device_cache["device_obj"]
    idx_tr_t = torch.as_tensor(
        np.stack([np.asarray(idx_tr, dtype=np.int64) for idx_tr, _, _ in packet], axis=0),
        dtype=torch.long,
        device=device_obj,
    )
    idx_te_t = torch.as_tensor(
        np.stack([np.asarray(idx_te, dtype=np.int64) for _, idx_te, _ in packet], axis=0),
        dtype=torch.long,
        device=device_obj,
    )
    batch_size = int(idx_tr_t.shape[0])
    train_fixed_t = device_cache["Xy_train_t"].unsqueeze(0).expand(batch_size, -1, -1)
    test_fixed_t = device_cache["Xy_test_t"].unsqueeze(0).expand(batch_size, -1, -1)
    train_perm_t = device_cache["Xx_train_t"][idx_tr_t]
    test_perm_t = device_cache["Xx_test_t"][idx_te_t]
    packet_train_t = torch.cat([train_fixed_t, train_perm_t], dim=-1).contiguous()
    packet_test_t = torch.cat([test_fixed_t, test_perm_t], dim=-1).contiguous()
    packet_seeds = [int(seed) for _, _, seed in packet]
    return packet_train_t, packet_test_t, packet_seeds


def _compute_ngc_classic_perm_mses(
    prepared,
    perm_specs,
    hidden_layer_sizes,
    alpha,
    max_iter,
    backend,
    device,
    torch_lr,
    torch_batch_size,
    torch_patience,
    torch_dropout,
    compile_model,
):
    if not perm_specs:
        return np.asarray([], dtype=float)

    mses = []
    for idx_tr, idx_te, seed in perm_specs:
        X_train_perm = np.column_stack([prepared["Xy_train_s"], prepared["Xx_train_s"][idx_tr]])
        X_test_perm = np.column_stack([prepared["Xy_test_s"], prepared["Xx_test_s"][idx_te]])
        mse_perm = _fit_mlp_mse_prepared(
            X_train_perm,
            prepared["y_train_s"],
            X_test_perm,
            prepared["y_test"],
            prepared["y_mu"],
            prepared["y_sd"],
            hidden_layer_sizes=hidden_layer_sizes,
            alpha=alpha,
            max_iter=max_iter,
            random_state=int(seed),
            backend=backend,
            device=device,
            torch_lr=torch_lr,
            torch_batch_size=torch_batch_size,
            torch_patience=torch_patience,
            torch_dropout=torch_dropout,
            compile_model=compile_model,
        )
        mses.append(mse_perm)
    return np.asarray(mses, dtype=float)


def _compute_ngc_batched_perm_mses(
    prepared,
    perm_specs,
    hidden_layer_sizes,
    alpha,
    max_iter,
    device,
    torch_lr,
    torch_batch_size,
    torch_patience,
    torch_dropout,
    compile_model,
    batched_multi_fit_size=None,
):
    if not perm_specs:
        return np.asarray([], dtype=float)

    packet_size = resolve_neural_batched_multi_fit_size(batched_multi_fit_size)
    device_cache = _build_ngc_batched_device_cache(prepared, device=device)
    mses = []
    for packet in _chunk_sequence(list(perm_specs), packet_size):
        packet_train_np = None
        packet_test_np = None
        packet_seeds = None
        try:
            if device_cache is not None:
                packet_train, packet_test, packet_seeds = _assemble_ngc_batched_perm_packet_on_device(device_cache, packet)
            else:
                packet_train_np = []
                packet_test_np = []
                packet_seeds = []
                for idx_tr, idx_te, seed in packet:
                    packet_train_np.append(np.column_stack([prepared["Xy_train_s"], prepared["Xx_train_s"][idx_tr]]))
                    packet_test_np.append(np.column_stack([prepared["Xy_test_s"], prepared["Xx_test_s"][idx_te]]))
                    packet_seeds.append(int(seed))
                packet_train = np.stack(packet_train_np, axis=0)
                packet_test = np.stack(packet_test_np, axis=0)

            packet_mses = _fit_batched_torch_mlp_mse_prepared(
                packet_train,
                prepared["y_train_s"],
                packet_test,
                prepared["y_test"],
                prepared["y_mu"],
                prepared["y_sd"],
                hidden_layer_sizes=hidden_layer_sizes,
                alpha=alpha,
                max_iter=max_iter,
                random_states=packet_seeds,
                device=device,
                torch_lr=torch_lr,
                torch_batch_size=torch_batch_size,
                torch_patience=torch_patience,
                torch_dropout=torch_dropout,
                compile_model=compile_model,
            )
        except Exception as exc:
            _warn_neural_accel_once(
                ("ngc-batched-fallback", type(exc).__name__),
                f"NGC batched permutation packet failed with {type(exc).__name__}: {exc}. Falling back to accelerated/classic for that packet.",
            )
            if globals().get("torch") is not None:
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            packet_mses = _compute_ngc_classic_perm_mses(
                prepared,
                packet,
                hidden_layer_sizes=hidden_layer_sizes,
                alpha=alpha,
                max_iter=max_iter,
                backend="torch",
                device=device,
                torch_lr=torch_lr,
                torch_batch_size=torch_batch_size,
                torch_patience=torch_patience,
                torch_dropout=torch_dropout,
                compile_model=compile_model,
            )
        mses.extend(np.asarray(packet_mses, dtype=float).tolist())
    return np.asarray(mses, dtype=float)

def _build_pair_lag_cache(pair_df, max_lag):
    if pair_df is None:
        return None
    z = pair_df[["Y", "X"]].copy().sort_index()
    if len(z) <= int(max_lag):
        return None

    y = z["Y"].to_numpy(dtype=float)
    x = z["X"].to_numpy(dtype=float)
    n = len(z)
    max_lag = int(max_lag)

    y_lags = np.full((n, max_lag), np.nan, dtype=float)
    x_lags = np.full((n, max_lag), np.nan, dtype=float)
    for lag in range(1, max_lag + 1):
        y_lags[lag:, lag - 1] = y[:-lag]
        x_lags[lag:, lag - 1] = x[:-lag]

    return {
        "y_current": y,
        "y_lags": y_lags,
        "x_lags": x_lags,
        "max_lag": max_lag,
        "n_total": int(n),
        "index": z.index.copy(),
    }


def _slice_lagged_ngc_matrices_from_cache(pair_cache, lag: int):
    if pair_cache is None:
        return None

    lag = int(lag)
    if lag <= 0 or lag > int(pair_cache["max_lag"]):
        return None
    if int(pair_cache["n_total"]) <= lag:
        return None

    start = lag
    y = np.asarray(pair_cache["y_current"][start:], dtype=float)
    X_y = np.asarray(pair_cache["y_lags"][start:, :lag], dtype=float)
    X_x = np.asarray(pair_cache["x_lags"][start:, :lag], dtype=float)
    if len(y) == 0:
        return None

    return {
        "y": y,
        "X_y": X_y,
        "X_x": X_x,
        "n_obs": int(len(y)),
    }


def _build_ordered_pair_jobs(pair_panel, universe_permnos, pair_shard_index=None, pair_shard_count=None):
    asset_index = pd.Index(pd.Series(universe_permnos).dropna().astype(int).unique(), name="PERMNO")
    available = asset_index[asset_index.isin(pair_panel.columns)]

    if pair_shard_index is None and pair_shard_count is None:
        shard_index, shard_count = 0, 1
    else:
        shard_index, shard_count = resolve_neural_pair_shard(pair_shard_index, pair_shard_count)

    jobs = []
    pair_job_index = 0
    total_candidate_jobs = max(0, int(len(available)) * max(int(len(available)) - 1, 0))
    for y_permno in available:
        for x_permno in available:
            if int(x_permno) == int(y_permno):
                continue

            job_index = int(pair_job_index)
            pair_job_index += 1
            if int(shard_count) > 1 and (job_index % int(shard_count)) != int(shard_index):
                continue

            aligned = pair_panel.loc[:, [int(y_permno), int(x_permno)]].dropna()
            if aligned.empty:
                continue

            job = {
                "permno_x": int(x_permno),
                "permno_y": int(y_permno),
                "pair_df": pd.DataFrame(
                    {"Y": aligned.iloc[:, 0], "X": aligned.iloc[:, 1]},
                    index=aligned.index,
                ),
                "pair_job_index": job_index,
                "pair_job_count_total": total_candidate_jobs,
            }
            if int(shard_count) > 1:
                job["pair_shard_index"] = int(shard_index)
                job["pair_shard_count"] = int(shard_count)
            jobs.append(job)
    return jobs

def _build_neural_pair_cache_metadata(pair_df,
                                      permno_x,
                                      permno_y,
                                      method_key,
                                      lag_min,
                                      lag_max,
                                      method_kwargs):
    pair_index = pd.Index(pair_df.index) if pair_df is not None else pd.Index([])
    pair_start = str(pd.Timestamp(pair_index.min()).date()) if len(pair_index) else ""
    pair_end = str(pd.Timestamp(pair_index.max()).date()) if len(pair_index) else ""
    return {
        **get_dataset_universe_cache_metadata(),
        "method_key": str(method_key),
        "pair_x": int(permno_x),
        "pair_y": int(permno_y),
        "pair_start": pair_start,
        "pair_end": pair_end,
        "pair_n_rows": int(len(pair_df)) if pair_df is not None else 0,
        "lag_min": int(lag_min),
        "lag_max": int(lag_max),
        "method_kwargs": _cache_jsonable(method_kwargs),
    }


def _run_pair_jobs_parallel(pair_jobs, worker_fn, n_jobs):
    if not pair_jobs:
        return []
    if int(n_jobs) <= 1 or Parallel is None or delayed is None:
        return [worker_fn(job) for job in pair_jobs]
    try:
        return Parallel(n_jobs=int(n_jobs), backend="loky")(
            delayed(worker_fn)(job) for job in pair_jobs
        )
    except Exception as exc:
        warnings.warn(
            f"Pair-level loky parallelism unavailable ({exc}); falling back to sequential execution.",
            RuntimeWarning,
            stacklevel=2,
        )
        return [worker_fn(job) for job in pair_jobs]


def _build_lagged_ngc_matrices(pair_df: pd.DataFrame, lag: int, pair_cache=None):
    if pair_cache is None:
        pair_cache = _build_pair_lag_cache(pair_df, max_lag=lag)
    return _slice_lagged_ngc_matrices_from_cache(pair_cache, lag)


def _chrono_train_test_split(y, X_y, X_x, test_frac=0.3, min_train=50, min_test=20):
    n = len(y)
    split = int(np.floor((1.0 - test_frac) * n))
    if split < min_train or (n - split) < min_test:
        return None
    return {
        "y_train": np.asarray(y[:split], dtype=float),
        "y_test": np.asarray(y[split:], dtype=float),
        "Xy_train": np.asarray(X_y[:split], dtype=float),
        "Xy_test": np.asarray(X_y[split:], dtype=float),
        "Xx_train": np.asarray(X_x[:split], dtype=float),
        "Xx_test": np.asarray(X_x[split:], dtype=float),
    }


def resolve_ngc_backend_name(backend=None):
    backend_value = globals().get("NGC_BACKEND", "sklearn") if backend is None else backend
    backend_name = str(backend_value).strip().lower()
    if backend_name not in {"sklearn", "torch"}:
        raise ValueError(f"NGC_BACKEND must be 'sklearn' or 'torch'; got {backend_value!r}.")
    return backend_name


def _ngc_torch_available():
    return globals().get("torch") is not None and globals().get("nn") is not None


def _ngc_torch_mps_is_available():
    if not _ngc_torch_available():
        return False
    try:
        return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:
        return False


def resolve_ngc_torch_device_name(device=None):
    if not _ngc_torch_available():
        raise ImportError("PyTorch is required for NGC_BACKEND='torch', but torch is unavailable in this environment.")

    pref_value = globals().get("TORCH_DEVICE_PREFERENCE", "auto") if device is None else device
    pref = pref_value.type.lower() if isinstance(pref_value, torch.device) else str(pref_value).strip().lower()
    if bool(globals().get("TORCH_ENABLE_MPS_FALLBACK", True)):
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        raise RuntimeError("CUDA requested for NGC torch backend but not available.")
    if pref == "mps":
        if _ngc_torch_mps_is_available():
            return "mps"
        raise RuntimeError("MPS requested for NGC torch backend but not available.")
    if pref != "auto":
        raise ValueError(f"TORCH_DEVICE_PREFERENCE must be one of {'auto', 'mps', 'cuda', 'cpu'}; got {pref_value!r}.")

    if torch.cuda.is_available():
        return "cuda"
    if _ngc_torch_mps_is_available():
        return "mps"
    return "cpu"


def _build_torch_mlp_module(input_dim, hidden_layer_sizes=(32, 16), dropout=0.0):
    if not _ngc_torch_available():
        raise ImportError("PyTorch is required for NGC torch backend.")

    layers = []
    prev_dim = int(input_dim)
    hidden_sizes = tuple(int(h) for h in hidden_layer_sizes)
    for hidden_dim in hidden_sizes:
        layers.append(nn.Linear(prev_dim, hidden_dim))
        layers.append(nn.ReLU())
        if float(dropout) > 0:
            layers.append(nn.Dropout(float(dropout)))
        prev_dim = hidden_dim
    layers.append(nn.Linear(prev_dim, 1))
    return nn.Sequential(*layers)


def _fit_torch_mlp_forecaster(X_train, y_train,
                              hidden_layer_sizes=(32, 16),
                              alpha=1e-4,
                              max_iter=300,
                              random_state=42,
                              device=None,
                              torch_lr=1e-3,
                              torch_batch_size=64,
                              torch_patience=20,
                              torch_dropout=0.0):
    device_name = resolve_ngc_torch_device_name(device)
    device_obj = torch.device(device_name)
    configure_neural_cuda_runtime(device=device_name)

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    X_train_s = x_scaler.fit_transform(np.asarray(X_train, dtype=float)).astype(np.float32)
    y_train_s = y_scaler.fit_transform(np.asarray(y_train, dtype=float).reshape(-1, 1)).ravel().astype(np.float32)

    n_obs = len(y_train_s)
    if n_obs < 10:
        return None

    val_n = max(1, int(np.floor(0.15 * n_obs)))
    if n_obs - val_n < 5:
        val_n = 1
    if n_obs - val_n < 1:
        return None

    X_core = X_train_s[:-val_n]
    y_core = y_train_s[:-val_n]
    X_val = X_train_s[-val_n:]
    y_val = y_train_s[-val_n:]
    if len(y_core) == 0:
        return None

    torch.manual_seed(int(random_state))
    if device_name == "cuda":
        torch.cuda.manual_seed_all(int(random_state))

    model = _build_torch_mlp_module(
        input_dim=X_core.shape[1],
        hidden_layer_sizes=hidden_layer_sizes,
        dropout=torch_dropout,
    ).to(device_obj)
    model = _maybe_compile_torch_module(
        model,
        enabled=resolve_neural_torch_compile_enabled(device=device_name),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=float(torch_lr), weight_decay=float(alpha))
    loss_fn = nn.MSELoss()

    X_core_t = torch.as_tensor(X_core, dtype=torch.float32, device=device_obj)
    y_core_t = torch.as_tensor(y_core, dtype=torch.float32, device=device_obj)
    X_val_t = torch.as_tensor(X_val, dtype=torch.float32, device=device_obj)
    y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=device_obj)
    batch_size = max(1, min(int(torch_batch_size), len(y_core)))

    model = _fit_torch_regressor_model(
        model,
        X_core_t,
        y_core_t,
        X_val_t,
        y_val_t,
        optimizer,
        loss_fn,
        max_epochs=max_iter,
        batch_size=batch_size,
        patience=torch_patience,
        random_state=random_state,
        grad_clip_max_norm=None,
        use_torch_shuffle=False,
    )

    return {
        "model": model,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "backend": "torch",
        "device": device_name,
    }

def _fit_mlp_forecaster(X_train, y_train,
                        hidden_layer_sizes=(32, 16),
                        alpha=1e-4,
                        max_iter=300,
                        random_state=42,
                        backend=None,
                        device=None,
                        torch_lr=1e-3,
                        torch_batch_size=64,
                        torch_patience=20,
                        torch_dropout=0.0):
    backend_name = resolve_ngc_backend_name(backend)
    if backend_name == "torch":
        return _fit_torch_mlp_forecaster(
            X_train,
            y_train,
            hidden_layer_sizes=hidden_layer_sizes,
            alpha=alpha,
            max_iter=max_iter,
            random_state=random_state,
            device=device,
            torch_lr=torch_lr,
            torch_batch_size=torch_batch_size,
            torch_patience=torch_patience,
            torch_dropout=torch_dropout,
        )

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train_s = x_scaler.fit_transform(X_train)
    y_train_s = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    model = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=alpha,
        max_iter=max_iter,
        early_stopping=True,
        n_iter_no_change=20,
        random_state=random_state,
    )

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        model.fit(X_train_s, y_train_s)

    return {
        "model": model,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "backend": "sklearn",
        "device": None,
    }


def _predict_mlp_forecaster(fitted, X):
    X_s = fitted["x_scaler"].transform(X)
    if fitted.get("backend", "sklearn") == "torch":
        device_name = fitted.get("device") or resolve_ngc_torch_device_name()
        X_t = torch.as_tensor(X_s, dtype=torch.float32, device=torch.device(device_name))
        with torch.no_grad():
            pred_s = fitted["model"](X_t).detach().cpu().numpy().ravel()
    else:
        pred_s = fitted["model"].predict(X_s)
    return fitted["y_scaler"].inverse_transform(np.asarray(pred_s).reshape(-1, 1)).ravel()


def _fit_mlp_mse(X_train, y_train, X_test, y_test,
                 hidden_layer_sizes=(32, 16), alpha=1e-4, max_iter=300,
                 random_state=42,
                 backend=None,
                 device=None,
                 torch_lr=1e-3,
                 torch_batch_size=64,
                 torch_patience=20,
                 torch_dropout=0.0):
    fitted = _fit_mlp_forecaster(
        X_train,
        y_train,
        hidden_layer_sizes=hidden_layer_sizes,
        alpha=alpha,
        max_iter=max_iter,
        random_state=random_state,
        backend=backend,
        device=device,
        torch_lr=torch_lr,
        torch_batch_size=torch_batch_size,
        torch_patience=torch_patience,
        torch_dropout=torch_dropout,
    )
    if fitted is None:
        return np.nan
    pred = _predict_mlp_forecaster(fitted, X_test)
    return float(mean_squared_error(y_test, pred))


def _standardize_feature_block(train_block, test_block, eps=1e-8):
    train_arr = np.asarray(train_block, dtype=float)
    test_arr = np.asarray(test_block, dtype=float)
    mu = train_arr.mean(axis=0, keepdims=True)
    sd = train_arr.std(axis=0, keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)
    return ((train_arr - mu) / sd).astype(np.float32), ((test_arr - mu) / sd).astype(np.float32)


def _standardize_targets(y_train, y_test, eps=1e-8):
    y_train_arr = np.asarray(y_train, dtype=float)
    y_test_arr = np.asarray(y_test, dtype=float)
    mu = float(np.mean(y_train_arr))
    sd = float(np.std(y_train_arr))
    if sd < eps:
        sd = 1.0
    return ((y_train_arr - mu) / sd).astype(np.float32), y_test_arr, mu, sd


def _fit_torch_mlp_mse_prepared(X_train_s,
                                y_train_s,
                                X_test_s,
                                y_test,
                                y_mu,
                                y_sd,
                                hidden_layer_sizes=(32, 16),
                                alpha=1e-4,
                                max_iter=300,
                                random_state=42,
                                device=None,
                                torch_lr=1e-3,
                                torch_batch_size=64,
                                torch_patience=20,
                                torch_dropout=0.0,
                                compile_model=None):
    device_name = resolve_ngc_torch_device_name(device)
    device_obj = torch.device(device_name)
    configure_neural_cuda_runtime(device=device_name)
    amp_enabled = resolve_neural_amp_enabled(device=device_name)
    amp_dtype_name = resolve_neural_amp_dtype_name()

    X_train_s = np.asarray(X_train_s, dtype=np.float32)
    y_train_s = np.asarray(y_train_s, dtype=np.float32)
    X_test_s = np.asarray(X_test_s, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=float)

    n_obs = len(y_train_s)
    if n_obs < 10:
        return np.nan

    val_n = max(1, int(np.floor(0.15 * n_obs)))
    if n_obs - val_n < 5:
        val_n = 1
    if n_obs - val_n < 1:
        return np.nan

    X_core = X_train_s[:-val_n]
    y_core = y_train_s[:-val_n]
    X_val = X_train_s[-val_n:]
    y_val = y_train_s[-val_n:]
    if len(y_core) == 0:
        return np.nan

    torch.manual_seed(int(random_state))
    if device_name == "cuda":
        torch.cuda.manual_seed_all(int(random_state))

    compile_enabled = (
        resolve_neural_torch_compile_enabled(device=device_name)
        if compile_model is None else bool(compile_model)
    )

    model = _build_torch_mlp_module(
        input_dim=X_core.shape[1],
        hidden_layer_sizes=hidden_layer_sizes,
        dropout=torch_dropout,
    ).to(device_obj)
    model = _maybe_compile_torch_module(model, enabled=compile_enabled)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(torch_lr), weight_decay=float(alpha))
    loss_fn = nn.MSELoss()

    X_core_t = torch.as_tensor(X_core, dtype=torch.float32, device=device_obj)
    y_core_t = torch.as_tensor(y_core, dtype=torch.float32, device=device_obj)
    X_val_t = torch.as_tensor(X_val, dtype=torch.float32, device=device_obj)
    y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=device_obj)
    batch_size = max(1, min(int(torch_batch_size), len(y_core)))

    model = _fit_torch_regressor_model(
        model,
        X_core_t,
        y_core_t,
        X_val_t,
        y_val_t,
        optimizer,
        loss_fn,
        max_epochs=max_iter,
        batch_size=batch_size,
        patience=torch_patience,
        random_state=random_state,
        grad_clip_max_norm=None,
        use_torch_shuffle=False,
        amp_enabled=amp_enabled,
        amp_dtype_name=amp_dtype_name,
    )

    X_test_t = torch.as_tensor(X_test_s, dtype=torch.float32, device=device_obj)
    with torch.no_grad():
        with _neural_autocast_context(device=device_name, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
            pred_test_s = model(X_test_t).float().detach().cpu().numpy().ravel()

    pred_test = pred_test_s * y_sd + y_mu
    return float(np.mean((pred_test - y_test) ** 2))

def _fit_sklearn_mlp_mse_prepared(X_train_s,
                                  y_train_s,
                                  X_test_s,
                                  y_test,
                                  y_mu,
                                  y_sd,
                                  hidden_layer_sizes=(32, 16),
                                  alpha=1e-4,
                                  max_iter=300,
                                  random_state=42):
    model = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=alpha,
        max_iter=max_iter,
        early_stopping=True,
        n_iter_no_change=20,
        random_state=random_state,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        model.fit(np.asarray(X_train_s, dtype=float), np.asarray(y_train_s, dtype=float))

    pred_test_s = model.predict(np.asarray(X_test_s, dtype=float))
    pred_test = np.asarray(pred_test_s, dtype=float) * y_sd + y_mu
    return float(np.mean((pred_test - np.asarray(y_test, dtype=float)) ** 2))


def _fit_mlp_mse_prepared(X_train_s,
                          y_train_s,
                          X_test_s,
                          y_test,
                          y_mu,
                          y_sd,
                          hidden_layer_sizes=(32, 16),
                          alpha=1e-4,
                          max_iter=300,
                          random_state=42,
                          backend=None,
                          device=None,
                          torch_lr=1e-3,
                          torch_batch_size=64,
                          torch_patience=20,
                          torch_dropout=0.0,
                          compile_model=False):
    backend_name = resolve_ngc_backend_name(backend)
    if backend_name == "torch":
        return _fit_torch_mlp_mse_prepared(
            X_train_s,
            y_train_s,
            X_test_s,
            y_test,
            y_mu,
            y_sd,
            hidden_layer_sizes=hidden_layer_sizes,
            alpha=alpha,
            max_iter=max_iter,
            random_state=random_state,
            device=device,
            torch_lr=torch_lr,
            torch_batch_size=torch_batch_size,
            torch_patience=torch_patience,
            torch_dropout=torch_dropout,
            compile_model=compile_model,
        )
    return _fit_sklearn_mlp_mse_prepared(
        X_train_s,
        y_train_s,
        X_test_s,
        y_test,
        y_mu,
        y_sd,
        hidden_layer_sizes=hidden_layer_sizes,
        alpha=alpha,
        max_iter=max_iter,
        random_state=random_state,
    )


def _prepare_ngc_accelerated_inputs(split):
    y_train_s, y_test_raw, y_mu, y_sd = _standardize_targets(split["y_train"], split["y_test"])
    Xy_train_s, Xy_test_s = _standardize_feature_block(split["Xy_train"], split["Xy_test"])
    Xx_train_s, Xx_test_s = _standardize_feature_block(split["Xx_train"], split["Xx_test"])
    return {
        "y_train_s": y_train_s,
        "y_test": y_test_raw,
        "y_mu": y_mu,
        "y_sd": y_sd,
        "Xy_train_s": Xy_train_s,
        "Xy_test_s": Xy_test_s,
        "Xx_train_s": Xx_train_s,
        "Xx_test_s": Xx_test_s,
    }


def _neural_granger_pair_test_strict(split,
                                     n_obs,
                                     n_perm=99,
                                     hidden_layer_sizes=(32, 16),
                                     alpha=1e-4,
                                     max_iter=300,
                                     random_state=42,
                                     backend=None,
                                     device=None,
                                     torch_lr=1e-3,
                                     torch_batch_size=64,
                                     torch_patience=20,
                                     torch_dropout=0.0):
    y_train, y_test = split["y_train"], split["y_test"]
    Xr_train, Xr_test = split["Xy_train"], split["Xy_test"]
    Xu_train = np.column_stack([split["Xy_train"], split["Xx_train"]])
    Xu_test = np.column_stack([split["Xy_test"], split["Xx_test"]])

    rng = np.random.default_rng(random_state)

    mse_r = _fit_mlp_mse(
        Xr_train,
        y_train,
        Xr_test,
        y_test,
        hidden_layer_sizes=hidden_layer_sizes,
        alpha=alpha,
        max_iter=max_iter,
        random_state=int(rng.integers(1_000_000_000)),
        backend=backend,
        device=device,
        torch_lr=torch_lr,
        torch_batch_size=torch_batch_size,
        torch_patience=torch_patience,
        torch_dropout=torch_dropout,
    )

    mse_u = _fit_mlp_mse(
        Xu_train,
        y_train,
        Xu_test,
        y_test,
        hidden_layer_sizes=hidden_layer_sizes,
        alpha=alpha,
        max_iter=max_iter,
        random_state=int(rng.integers(1_000_000_000)),
        backend=backend,
        device=device,
        torch_lr=torch_lr,
        torch_batch_size=torch_batch_size,
        torch_patience=torch_patience,
        torch_dropout=torch_dropout,
    )

    delta_mse = mse_r - mse_u
    rel_gain = (delta_mse / mse_r) if mse_r > 0 else np.nan

    perm_gains = []
    for _ in range(int(n_perm)):
        idx_tr = rng.permutation(len(y_train))
        idx_te = rng.permutation(len(y_test))

        Xu_train_perm = np.column_stack([split["Xy_train"], split["Xx_train"][idx_tr]])
        Xu_test_perm = np.column_stack([split["Xy_test"], split["Xx_test"][idx_te]])

        mse_perm = _fit_mlp_mse(
            Xu_train_perm,
            y_train,
            Xu_test_perm,
            y_test,
            hidden_layer_sizes=hidden_layer_sizes,
            alpha=alpha,
            max_iter=max_iter,
            random_state=int(rng.integers(1_000_000_000)),
            backend=backend,
            device=device,
            torch_lr=torch_lr,
            torch_batch_size=torch_batch_size,
            torch_patience=torch_patience,
            torch_dropout=torch_dropout,
        )
        if mse_r > 0:
            perm_gains.append((mse_r - mse_perm) / mse_r)

    perm_gains = np.asarray([g for g in perm_gains if np.isfinite(g)], dtype=float)
    p_value = np.nan if perm_gains.size == 0 or not np.isfinite(rel_gain) else float((np.sum(perm_gains >= rel_gain) + 1) / (len(perm_gains) + 1))

    return {
        "n_obs": int(n_obs),
        "mse_restricted": float(mse_r),
        "mse_full": float(mse_u),
        "delta_mse": float(delta_mse),
        "rel_gain": float(rel_gain),
        "p_value": p_value,
    }


def _neural_granger_pair_test_accelerated(split,
                                          n_obs,
                                          n_perm=99,
                                          hidden_layer_sizes=(32, 16),
                                          alpha=1e-4,
                                          max_iter=300,
                                          random_state=42,
                                          backend=None,
                                          device=None,
                                          torch_lr=1e-3,
                                          torch_batch_size=64,
                                          torch_patience=20,
                                          torch_dropout=0.0,
                                          perm_batch_size=None,
                                          accel_engine=None,
                                          batched_multi_fit_size=None):
    prepared = _prepare_ngc_accelerated_inputs(split)
    rng = np.random.default_rng(random_state)
    backend_name = resolve_ngc_backend_name(backend)
    effective_accel_engine = resolve_neural_effective_accel_engine(
        accel_engine,
        opt_mode="accelerated",
        backend=backend_name,
        device=device,
        branch="ngc",
    )
    compile_model = (
        backend_name == "torch"
        and resolve_neural_torch_compile_enabled(device=device)
    )

    Xr_train_s = prepared["Xy_train_s"]
    Xr_test_s = prepared["Xy_test_s"]
    Xu_train_s = np.column_stack([prepared["Xy_train_s"], prepared["Xx_train_s"]])
    Xu_test_s = np.column_stack([prepared["Xy_test_s"], prepared["Xx_test_s"]])

    mse_r = _fit_mlp_mse_prepared(
        Xr_train_s,
        prepared["y_train_s"],
        Xr_test_s,
        prepared["y_test"],
        prepared["y_mu"],
        prepared["y_sd"],
        hidden_layer_sizes=hidden_layer_sizes,
        alpha=alpha,
        max_iter=max_iter,
        random_state=int(rng.integers(1_000_000_000)),
        backend=backend_name,
        device=device,
        torch_lr=torch_lr,
        torch_batch_size=torch_batch_size,
        torch_patience=torch_patience,
        torch_dropout=torch_dropout,
        compile_model=compile_model,
    )

    mse_u = _fit_mlp_mse_prepared(
        Xu_train_s,
        prepared["y_train_s"],
        Xu_test_s,
        prepared["y_test"],
        prepared["y_mu"],
        prepared["y_sd"],
        hidden_layer_sizes=hidden_layer_sizes,
        alpha=alpha,
        max_iter=max_iter,
        random_state=int(rng.integers(1_000_000_000)),
        backend=backend_name,
        device=device,
        torch_lr=torch_lr,
        torch_batch_size=torch_batch_size,
        torch_patience=torch_patience,
        torch_dropout=torch_dropout,
        compile_model=compile_model,
    )

    delta_mse = mse_r - mse_u
    rel_gain = (delta_mse / mse_r) if mse_r > 0 else np.nan

    perm_specs = [
        (
            rng.permutation(len(prepared["Xx_train_s"])),
            rng.permutation(len(prepared["Xx_test_s"])),
            int(rng.integers(1_000_000_000)),
        )
        for _ in range(int(n_perm))
    ]
    perm_gains = []
    for batch in _chunk_sequence(perm_specs, resolve_neural_perm_batch_size(perm_batch_size)):
        if effective_accel_engine == "batched":
            batch_mses = _compute_ngc_batched_perm_mses(
                prepared,
                batch,
                hidden_layer_sizes=hidden_layer_sizes,
                alpha=alpha,
                max_iter=max_iter,
                device=device,
                torch_lr=torch_lr,
                torch_batch_size=torch_batch_size,
                torch_patience=torch_patience,
                torch_dropout=torch_dropout,
                compile_model=compile_model,
                batched_multi_fit_size=batched_multi_fit_size,
            )
        else:
            batch_mses = _compute_ngc_classic_perm_mses(
                prepared,
                batch,
                hidden_layer_sizes=hidden_layer_sizes,
                alpha=alpha,
                max_iter=max_iter,
                backend=backend_name,
                device=device,
                torch_lr=torch_lr,
                torch_batch_size=torch_batch_size,
                torch_patience=torch_patience,
                torch_dropout=torch_dropout,
                compile_model=compile_model,
            )
        if mse_r > 0 and len(batch_mses):
            perm_gains.extend(((mse_r - np.asarray(batch_mses, dtype=float)) / mse_r).tolist())

    perm_gains = np.asarray([g for g in perm_gains if np.isfinite(g)], dtype=float)
    p_value = np.nan if perm_gains.size == 0 or not np.isfinite(rel_gain) else float((np.sum(perm_gains >= rel_gain) + 1) / (len(perm_gains) + 1))

    return {
        "n_obs": int(n_obs),
        "mse_restricted": float(mse_r),
        "mse_full": float(mse_u),
        "delta_mse": float(delta_mse),
        "rel_gain": float(rel_gain),
        "p_value": p_value,
    }

def neural_granger_pair_test(pair_df,
                             lag,
                             test_frac=0.3,
                             n_perm=99,
                             hidden_layer_sizes=(32, 16),
                             alpha=1e-4,
                             max_iter=300,
                             random_state=42,
                             backend=None,
                             device=None,
                             torch_lr=1e-3,
                             torch_batch_size=64,
                             torch_patience=20,
                             torch_dropout=0.0,
                             pair_cache=None,
                             opt_mode=None,
                             perm_batch_size=None,
                             accel_engine=None,
                             batched_multi_fit_size=None):
    '''
    Nonlinear Granger test:
    restricted model uses Y lags; unrestricted adds X lags.
    p-value from permutation null over relative out-of-sample gain.
    '''
    opt_mode_name = resolve_neural_opt_mode(opt_mode)
    if pair_cache is None:
        pair_cache = _build_pair_lag_cache(pair_df, max_lag=lag)

    mats = _slice_lagged_ngc_matrices_from_cache(pair_cache, lag)
    if mats is None:
        return {"lag": int(lag), "n_obs": 0, "mse_restricted": np.nan, "mse_full": np.nan,
                "delta_mse": np.nan, "rel_gain": np.nan, "p_value": np.nan}

    split = _chrono_train_test_split(mats["y"], mats["X_y"], mats["X_x"], test_frac=test_frac)
    if split is None:
        return {"lag": int(lag), "n_obs": int(mats["n_obs"]), "mse_restricted": np.nan, "mse_full": np.nan,
                "delta_mse": np.nan, "rel_gain": np.nan, "p_value": np.nan}

    if opt_mode_name == "accelerated":
        result = _neural_granger_pair_test_accelerated(
            split,
            mats["n_obs"],
            n_perm=n_perm,
            hidden_layer_sizes=hidden_layer_sizes,
            alpha=alpha,
            max_iter=max_iter,
            random_state=random_state,
            backend=backend,
            device=device,
            torch_lr=torch_lr,
            torch_batch_size=torch_batch_size,
            torch_patience=torch_patience,
            torch_dropout=torch_dropout,
            perm_batch_size=perm_batch_size,
            accel_engine=accel_engine,
            batched_multi_fit_size=batched_multi_fit_size,
        )
    else:
        result = _neural_granger_pair_test_strict(
            split,
            mats["n_obs"],
            n_perm=n_perm,
            hidden_layer_sizes=hidden_layer_sizes,
            alpha=alpha,
            max_iter=max_iter,
            random_state=random_state,
            backend=backend,
            device=device,
            torch_lr=torch_lr,
            torch_batch_size=torch_batch_size,
            torch_patience=torch_patience,
            torch_dropout=torch_dropout,
        )

    return {"lag": int(lag), **result}

def scan_neural_granger_lags(df,
                             permno_x,
                             permno_y,
                             ret_col=RET_COL,
                             lag_min=2,
                             lag_max=10,
                             test_frac=0.3,
                             n_perm=99,
                             hidden_layer_sizes=(32, 16),
                             alpha=1e-4,
                             max_iter=300,
                             random_state=42,
                             backend=None,
                             device=None,
                             torch_lr=1e-3,
                             torch_batch_size=64,
                             torch_patience=20,
                             torch_dropout=0.0,
                             pair_panel=None,
                             opt_mode=None,
                             perm_batch_size=None,
                             accel_engine=None,
                             batched_multi_fit_size=None):
    pair = get_pair_returns(df, permno_x, permno_y, ret_col=ret_col, panel=pair_panel)
    pair_cache = _build_pair_lag_cache(pair, max_lag=lag_max)
    rows = []
    for L in range(int(lag_min), int(lag_max) + 1):
        rows.append(
            neural_granger_pair_test(
                pair,
                lag=L,
                test_frac=test_frac,
                n_perm=n_perm,
                hidden_layer_sizes=hidden_layer_sizes,
                alpha=alpha,
                max_iter=max_iter,
                random_state=random_state + L,
                backend=backend,
                device=device,
                torch_lr=torch_lr,
                torch_batch_size=torch_batch_size,
                torch_patience=torch_patience,
                torch_dropout=torch_dropout,
                pair_cache=pair_cache,
                opt_mode=opt_mode,
                perm_batch_size=perm_batch_size,
                accel_engine=accel_engine,
                batched_multi_fit_size=batched_multi_fit_size,
            )
        )
    return pd.DataFrame(rows)

def _compute_ngc_pair_lag_table(job,
                                lag_min,
                                lag_max,
                                test_frac,
                                n_perm,
                                hidden_layer_sizes,
                                alpha,
                                max_iter,
                                random_state,
                                backend,
                                device,
                                torch_lr,
                                torch_batch_size,
                                torch_patience,
                                torch_dropout,
                                opt_mode,
                                perm_batch_size,
                                accel_engine,
                                batched_multi_fit_size,
                                cache_namespace):
    pair_df = job["pair_df"]
    permno_x = int(job["permno_x"])
    permno_y = int(job["permno_y"])
    feasible_max_lag = min(int(lag_max), _max_feasible_pair_lag(len(pair_df), test_frac=test_frac))
    requested_accel_engine = resolve_neural_accel_engine(accel_engine)
    effective_accel_engine = resolve_neural_effective_accel_engine(
        requested_accel_engine,
        opt_mode=opt_mode,
        backend=backend,
        device=device,
        branch="ngc",
        warn=False,
    )
    method_kwargs = {
        "test_frac": float(test_frac),
        "n_perm": int(n_perm),
        "hidden_layer_sizes": list(hidden_layer_sizes),
        "alpha": float(alpha),
        "max_iter": int(max_iter),
        "random_state": int(random_state),
        "backend": resolve_ngc_backend_name(backend),
        "device": device,
        "torch_lr": float(torch_lr),
        "torch_batch_size": int(torch_batch_size),
        "torch_patience": int(torch_patience),
        "torch_dropout": float(torch_dropout),
        "opt_mode": resolve_neural_opt_mode(opt_mode),
        "perm_batch_size": resolve_neural_perm_batch_size(perm_batch_size),
        "amp_mode": resolve_neural_amp_mode(),
        "amp_dtype": resolve_neural_amp_dtype_name(),
        "tf32_mode": resolve_neural_tf32_mode(),
        "accel_engine_requested": requested_accel_engine,
        "accel_engine_effective": effective_accel_engine,
        "batched_multi_fit_size": resolve_neural_batched_multi_fit_size(batched_multi_fit_size),
        "feasible_max_lag": int(feasible_max_lag),
    }
    metadata = _build_neural_pair_cache_metadata(
        pair_df,
        permno_x,
        permno_y,
        method_key="ngc",
        lag_min=lag_min,
        lag_max=lag_max,
        method_kwargs=method_kwargs,
    )

    def _compute():
        rows = []
        if feasible_max_lag < int(lag_min):
            return pd.DataFrame(
                [_null_pair_lag_result(lag, max(len(pair_df) - int(lag), 0)) for lag in range(int(lag_min), int(lag_max) + 1)]
            )

        pair_cache = _build_pair_lag_cache(pair_df, max_lag=feasible_max_lag)
        for lag in range(int(lag_min), int(lag_max) + 1):
            if lag > feasible_max_lag:
                rows.append(_null_pair_lag_result(lag, max(len(pair_df) - int(lag), 0)))
                continue
            rows.append(
                neural_granger_pair_test(
                    pair_df,
                    lag=lag,
                    test_frac=test_frac,
                    n_perm=n_perm,
                    hidden_layer_sizes=hidden_layer_sizes,
                    alpha=alpha,
                    max_iter=max_iter,
                    random_state=random_state + lag,
                    backend=backend,
                    device=device,
                    torch_lr=torch_lr,
                    torch_batch_size=torch_batch_size,
                    torch_patience=torch_patience,
                    torch_dropout=torch_dropout,
                    pair_cache=pair_cache,
                    opt_mode=opt_mode,
                    perm_batch_size=perm_batch_size,
                    accel_engine=requested_accel_engine,
                    batched_multi_fit_size=batched_multi_fit_size,
                )
            )
        return pd.DataFrame(rows)

    tbl = cache_result(
        namespace=cache_namespace,
        stage="pair_lag_tables",
        metadata=metadata,
        compute_fn=_compute,
        use_cache=bool(globals().get("CACHE_ENABLE", True)),
    )
    return permno_x, permno_y, pd.DataFrame(tbl)

def build_neural_granger_edges(df,
                               universe_permnos,
                               lag_min=2,
                               lag_max=10,
                               p_thresh=0.10,
                               min_rel_gain=0.0,
                               ret_col=RET_COL,
                               test_frac=0.3,
                               n_perm=99,
                               hidden_layer_sizes=(32, 16),
                               alpha=1e-4,
                               max_iter=300,
                               random_state=42,
                               backend=None,
                               device=None,
                               torch_lr=1e-3,
                               torch_batch_size=64,
                               torch_patience=20,
                               torch_dropout=0.0,
                               opt_mode=None,
                               pair_workers=None,
                               perm_batch_size=None,
                               accel_engine=None,
                               batched_multi_fit_size=None,
                               pair_shard_index=None,
                               pair_shard_count=None,
                               cache_namespace="ngc",
                               pair_panel=None):
    backend_name = resolve_ngc_backend_name(backend)
    device_name = resolve_ngc_torch_device_name(device) if backend_name == "torch" else None
    opt_mode_name = resolve_neural_opt_mode(opt_mode)
    perm_batch_size = resolve_neural_perm_batch_size(perm_batch_size)
    accel_engine_name = resolve_neural_accel_engine(accel_engine)
    batched_multi_fit_size = resolve_neural_batched_multi_fit_size(batched_multi_fit_size)
    if pair_shard_index is None and pair_shard_count is None:
        shard_index, shard_count = 0, 1
    else:
        shard_index, shard_count = resolve_neural_pair_shard(pair_shard_index, pair_shard_count)

    if pair_panel is None:
        if df is None:
            raise ValueError("df must be provided when pair_panel is not supplied.")
        pair_panel = load_cached_pair_return_panel(
            df,
            universe_permnos,
            ret_col=ret_col,
            cache_namespace="neural_shared_inputs",
            stage="pair_panels",
            extra_meta={"role": "ngc_builder"},
        )
    else:
        pair_panel = coerce_pair_return_panel(pair_panel, universe_permnos)

    pair_jobs = _build_ordered_pair_jobs(
        pair_panel,
        universe_permnos,
        pair_shard_index=shard_index,
        pair_shard_count=shard_count,
    )
    if not pair_jobs:
        return pd.DataFrame(columns=["X_permno", "Y_permno", "ngc_best_lag", "ngc_p", "ngc_rel_gain", "ngc_delta_mse", "ngc_n"]), {}

    worker_count = resolve_neural_pair_workers(backend=backend_name, device=device_name, workers=pair_workers)

    def _worker(job):
        return _compute_ngc_pair_lag_table(
            job,
            lag_min=lag_min,
            lag_max=lag_max,
            test_frac=test_frac,
            n_perm=n_perm,
            hidden_layer_sizes=hidden_layer_sizes,
            alpha=alpha,
            max_iter=max_iter,
            random_state=random_state,
            backend=backend_name,
            device=device_name,
            torch_lr=torch_lr,
            torch_batch_size=torch_batch_size,
            torch_patience=torch_patience,
            torch_dropout=torch_dropout,
            opt_mode=opt_mode_name,
            perm_batch_size=perm_batch_size,
            accel_engine=accel_engine_name,
            batched_multi_fit_size=batched_multi_fit_size,
            cache_namespace=cache_namespace,
        )

    pair_results = _run_pair_jobs_parallel(pair_jobs, _worker, worker_count)

    rows = []
    lag_tables = {}
    for permno_x, permno_y, tbl in pair_results:
        lag_tables[(int(permno_x), int(permno_y))] = tbl
        valid = tbl.dropna(subset=["p_value", "rel_gain", "delta_mse"])
        keep = valid[
            (valid["p_value"] <= p_thresh)
            & (valid["rel_gain"] >= min_rel_gain)
            & (valid["delta_mse"] > 0)
        ]
        if keep.empty:
            continue

        best = keep.sort_values(["p_value", "rel_gain", "delta_mse"], ascending=[True, False, False]).iloc[0]
        rows.append(
            {
                "X_permno": int(permno_x),
                "Y_permno": int(permno_y),
                "ngc_best_lag": int(best["lag"]),
                "ngc_p": float(best["p_value"]),
                "ngc_rel_gain": float(best["rel_gain"]),
                "ngc_delta_mse": float(best["delta_mse"]),
                "ngc_n": int(best["n_obs"]),
            }
        )

    return pd.DataFrame(rows), lag_tables


# %% [markdown]
# ## PCMCI+ (with fallback)
# 

# %%
def partial_corr_two(returns_df: pd.DataFrame, i, j) -> dict:
    cols = list(returns_df.columns)
    X = returns_df[i].values
    Y = returns_df[j].values

    Z_cols = [c for c in cols if c not in (i, j)]
    Z = returns_df[Z_cols].values

    n = len(X)
    k = Z.shape[1]

    if k == 0:
        rho = np.corrcoef(X, Y)[0, 1]
        df = n - 2
    else:
        ZX = np.column_stack([np.ones(n), Z])
        beta_X = np.linalg.lstsq(ZX, X, rcond=None)[0]
        eps_X = X - ZX @ beta_X

        beta_Y = np.linalg.lstsq(ZX, Y, rcond=None)[0]
        eps_Y = Y - ZX @ beta_Y

        rho = np.corrcoef(eps_X, eps_Y)[0, 1]
        df = n - k - 2

    if np.isnan(rho) or df <= 0:
        return {"i": i, "j": j, "rho": np.nan, "p_value": 1.0, "n": n, "k": k}

    t_stat = rho * np.sqrt(df / (1.0 - rho**2))
    p_value = 2.0 * (1.0 - t_dist.cdf(np.abs(t_stat), df))
    return {"i": i, "j": j, "rho": rho, "p_value": p_value, "n": n, "k": k}


def partial_corr_matrix(returns_df: pd.DataFrame):
    assets = list(returns_df.columns)
    m = len(assets)

    rho_mat = pd.DataFrame(np.eye(m), index=assets, columns=assets, dtype=float)
    pval_mat = pd.DataFrame(np.zeros((m, m)), index=assets, columns=assets, dtype=float)

    for a in range(m):
        for b in range(a + 1, m):
            i, j = assets[a], assets[b]
            res = partial_corr_two(returns_df, i, j)
            rho_mat.at[i, j] = rho_mat.at[j, i] = res["rho"]
            pval_mat.at[i, j] = pval_mat.at[j, i] = res["p_value"]

    return rho_mat, pval_mat


def filter_edges_by_partial_corr(edges_df, rho_mat, pval_mat, alpha=0.10, rho_min=0.03):
    out = edges_df.copy()
    out["rho_pcmci"] = [rho_mat.at[x, y] if x in rho_mat.index and y in rho_mat.columns else np.nan
                         for x, y in zip(out["X_permno"], out["Y_permno"])]
    out["p_pcmci"] = [pval_mat.at[x, y] if x in pval_mat.index and y in pval_mat.columns else np.nan
                       for x, y in zip(out["X_permno"], out["Y_permno"])]

    mask = out["p_pcmci"].notna() & (out["p_pcmci"] <= alpha) & (out["rho_pcmci"].abs() >= rho_min)
    return out[mask].reset_index(drop=True)


def run_pcmci_plus_links(returns_df, tau_max=5, alpha_level=0.10, pc_alpha=0.10):
    """Run PCMCI+ from tigramite and extract best lag per directed pair."""
    # Tigramite's PCMCI+ API changed across releases, so keep this helper
    # version-aware instead of hardcoding one signature.
    import inspect
    from tigramite import data_processing as pp
    from tigramite.pcmci import PCMCI
    from tigramite.independence_tests.parcorr import ParCorr

    df_tig = pp.DataFrame(
        returns_df.to_numpy(),
        datatime=np.arange(len(returns_df)),
        var_names=[str(c) for c in returns_df.columns],
    )

    pcmci = PCMCI(
        dataframe=df_tig,
        cond_ind_test=ParCorr(significance="analytic"),
        verbosity=0,
    )

    run_kwargs = {
        "tau_min": 1,
        "tau_max": tau_max,
        "pc_alpha": pc_alpha,
    }
    sig = inspect.signature(pcmci.run_pcmciplus)
    if "alpha_level" in sig.parameters:
        run_kwargs["alpha_level"] = alpha_level

    res = pcmci.run_pcmciplus(**run_kwargs)

    p_matrix = np.asarray(res["p_matrix"], dtype=float)
    val_matrix = np.asarray(res["val_matrix"], dtype=float)

    rows = []
    n_vars = p_matrix.shape[0]
    for target in range(n_vars):
        for source in range(n_vars):
            if source == target:
                continue

            p_lags = p_matrix[target, source, 1:tau_max + 1]
            if p_lags.size == 0 or np.all(np.isnan(p_lags)):
                continue

            p_safe = np.where(np.isnan(p_lags), np.inf, p_lags)
            best_idx = int(np.argmin(p_safe))
            best_lag = best_idx + 1
            best_p = float(p_lags[best_idx])

            if (not np.isfinite(best_p)) or (best_p > alpha_level):
                continue

            rows.append({
                "X_permno": int(returns_df.columns[source]),
                "Y_permno": int(returns_df.columns[target]),
                "pcmci_best_lag": int(best_lag),
                "pcmci_p": best_p,
                "pcmci_val": float(val_matrix[target, source, best_lag]),
            })

    return pd.DataFrame(rows)


def apply_pcmci_stage_filter(edges_df, clean_df, universe_permnos,
                             ret_col=RET_COL,
                             method="auto",
                             pcmci_plus_tau_max=5,
                             pcmci_plus_alpha=0.10,
                             pcmci_plus_pc_alpha=0.10,
                             fallback_alpha=0.10,
                             fallback_rho_min=0.03,
                             returns_df=None,
                             cache_namespace="neural_shared_inputs"):
    if edges_df.empty:
        return edges_df.copy(), pd.DataFrame(), "none", pd.DataFrame()

    if returns_df is None:
        if clean_df is None:
            raise ValueError("clean_df is required when returns_df is not supplied.")
        returns_df = load_cached_returns_matrix(
            clean_df,
            universe_permnos,
            ret_col=ret_col,
            cache_namespace=cache_namespace,
            stage="returns_matrices",
            extra_meta={"role": "pcmci"},
        )
    else:
        returns_df = pd.DataFrame(returns_df).sort_index()

    pcmci_links = pd.DataFrame()
    method_used = method

    if method in ("auto", "pcmci_plus"):
        try:
            pcmci_meta = {
                "ret_col": str(ret_col),
                "asset_ids": sorted(map(int, pd.Index(universe_permnos).dropna().astype(int).unique().tolist())),
                "n_rows": int(len(returns_df)),
                "n_cols": int(returns_df.shape[1]),
                "dataset_start": str(pd.Timestamp(returns_df.index.min()).date()) if len(returns_df) else "",
                "dataset_end": str(pd.Timestamp(returns_df.index.max()).date()) if len(returns_df) else "",
                "tau_max": int(pcmci_plus_tau_max),
                "alpha_level": float(pcmci_plus_alpha),
                "pc_alpha": float(pcmci_plus_pc_alpha),
            }
            pcmci_links = cache_result(
                namespace=cache_namespace,
                stage="pcmci_links",
                metadata=pcmci_meta,
                compute_fn=lambda: run_pcmci_plus_links(
                    returns_df,
                    tau_max=pcmci_plus_tau_max,
                    alpha_level=pcmci_plus_alpha,
                    pc_alpha=pcmci_plus_pc_alpha,
                ),
                use_cache=bool(globals().get("CACHE_ENABLE", True)),
            )
            pcmci_links = pd.DataFrame(pcmci_links)
            method_used = "pcmci_plus"
        except Exception as exc:
            if method == "pcmci_plus":
                raise
            print(f"PCMCI+ unavailable ({exc}). Falling back to partial_corr.")
            method_used = "partial_corr"

    if method_used == "partial_corr":
        rho_mat, pval_mat = partial_corr_matrix(returns_df)
        filtered = filter_edges_by_partial_corr(
            edges_df,
            rho_mat,
            pval_mat,
            alpha=fallback_alpha,
            rho_min=fallback_rho_min,
        )
        return filtered, pcmci_links, method_used, returns_df

    if pcmci_links.empty:
        return edges_df.iloc[0:0].copy(), pcmci_links, method_used, returns_df

    filtered = edges_df.merge(
        pcmci_links[["X_permno", "Y_permno", "pcmci_best_lag", "pcmci_p", "pcmci_val"]],
        on=["X_permno", "Y_permno"],
        how="inner",
    )
    return filtered.reset_index(drop=True), pcmci_links, method_used, returns_df



# %% [markdown]
# ## Effective Transfer Entropy (Corrected)
# 

# %%
def _entropy_from_counts(counts):
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    return -np.sum(p * np.log(p))


def _discretize_series(x, n_bins=4):
    s = pd.Series(np.asarray(x, dtype=float))
    if s.isna().all() or s.nunique(dropna=True) < 2:
        return np.full(len(s), -1, dtype=int)
    try:
        binned = pd.qcut(s, q=n_bins, labels=False, duplicates="drop")
    except ValueError:
        eps = np.random.default_rng().normal(scale=1e-6, size=len(s))
        binned = pd.qcut(s + eps, q=n_bins, labels=False, duplicates="drop")
    out = binned.to_numpy()
    if pd.isna(out).any():
        return np.full(len(s), -1, dtype=int)
    return out.astype(int)


def block_permute_1d(x, block_len, rng):
    x = np.asarray(x)
    n = len(x)
    if block_len <= 1 or block_len >= n:
        y = x.copy()
        rng.shuffle(y)
        return y
    blocks = [x[i:i + block_len] for i in range(0, n, block_len)]
    idx = np.arange(len(blocks))
    rng.shuffle(idx)
    y = np.concatenate([blocks[i] for i in idx], axis=0)
    return y[:n]


def transfer_entropy_discrete(y, x, lag=1, n_bins=4):
    """TE_{X->Y} for continuous y,x via quantile discretization."""
    y = np.asarray(y)
    x = np.asarray(x)
    assert y.shape == x.shape
    T = len(y)

    if lag < 1 or T <= lag:
        return np.nan, 0

    y_disc = _discretize_series(y, n_bins=n_bins)
    x_disc = _discretize_series(x, n_bins=n_bins)
    if np.any(y_disc < 0) or np.any(x_disc < 0):
        return np.nan, 0

    Y_t = y_disc[lag:]
    Y_p = np.stack([y_disc[lag - k:-k] for k in range(1, lag + 1)], axis=1)
    X_p = np.stack([x_disc[lag - k:-k] for k in range(1, lag + 1)], axis=1)

    n_eff = len(Y_t)
    if n_eff <= 0:
        return np.nan, 0

    def encode_states(mat, base):
        mat = np.asarray(mat, dtype=int)
        powers = (base ** np.arange(mat.shape[1], dtype=int))[::-1]
        return (mat * powers).sum(axis=1)

    base = max(n_bins, int(max(y_disc.max(), x_disc.max()) + 1))
    Yp_state = encode_states(Y_p, base=base)
    Xp_state = encode_states(X_p, base=base)

    df1 = pd.DataFrame({"Y_t": Y_t, "Yp": Yp_state})
    H_Y_Yp = _entropy_from_counts(df1.value_counts().values)
    H_Yp = _entropy_from_counts(df1["Yp"].value_counts().values)

    df2 = pd.DataFrame({"Y_t": Y_t, "Yp": Yp_state, "Xp": Xp_state})
    H_Y_Yp_Xp = _entropy_from_counts(df2.value_counts().values)
    H_Yp_Xp = _entropy_from_counts(df2[["Yp", "Xp"]].value_counts().values)

    H_Y_given_Yp = H_Y_Yp - H_Yp
    H_Y_given_Yp_Xp = H_Y_Yp_Xp - H_Yp_Xp

    te = H_Y_given_Yp - H_Y_given_Yp_Xp
    return te, n_eff


def effective_transfer_entropy(pair_df, lag=1, n_bins=4, n_shuffles=100,
                               random_state=42, surrogate="full", block_len=None):
    """Correct ETE for X -> Y using TE(Y_t; X_past | Y_past)."""
    rng = np.random.default_rng(random_state)

    y = pair_df["Y"].to_numpy(dtype=float)
    x = pair_df["X"].to_numpy(dtype=float)

    te_obs, n_eff = transfer_entropy_discrete(y, x, lag=lag, n_bins=n_bins)
    if (not np.isfinite(te_obs)) or (n_eff <= 0):
        return {
            "te": np.nan,
            "te_shuffled_mean": np.nan,
            "ete": np.nan,
            "p_value": np.nan,
            "n_eff": int(max(n_eff, 0)),
            "te_shuffled_all": np.array([]),
            "surrogate": surrogate,
            "block_len_used": (block_len if surrogate == "block" else None),
        }

    te_shuff = []
    for _ in range(n_shuffles):
        if surrogate == "full":
            x_surr = x.copy()
            rng.shuffle(x_surr)
        elif surrogate == "block":
            block_len_eff = max(2, int(np.sqrt(max(n_eff, 1)))) if block_len is None else int(block_len)
            x_surr = block_permute_1d(x, block_len_eff, rng)
        else:
            raise ValueError("surrogate must be 'full' or 'block'")

        te_s, _ = transfer_entropy_discrete(y, x_surr, lag=lag, n_bins=n_bins)
        if np.isfinite(te_s):
            te_shuff.append(float(te_s))

    te_shuff = np.asarray(te_shuff, dtype=float)
    if te_shuff.size == 0:
        return {
            "te": float(te_obs),
            "te_shuffled_mean": np.nan,
            "ete": np.nan,
            "p_value": np.nan,
            "n_eff": int(n_eff),
            "te_shuffled_all": te_shuff,
            "surrogate": surrogate,
            "block_len_used": (block_len if surrogate == "block" else None),
        }

    te_shuff_mean = float(np.mean(te_shuff))
    ete = float(te_obs - te_shuff_mean)
    p = float((np.sum(te_shuff >= te_obs) + 1) / (len(te_shuff) + 1))

    return {
        "te": float(te_obs),
        "te_shuffled_mean": te_shuff_mean,
        "ete": ete,
        "p_value": p,
        "n_eff": int(n_eff),
        "te_shuffled_all": te_shuff,
        "surrogate": surrogate,
        "block_len_used": (block_len if surrogate == "block" else None),
    }


def add_ete_to_edges(edges_df, clean_df,
                     lag_col="ngc_best_lag",
                     n_bins=4,
                     n_shuffles=100,
                     ete_alpha=0.20,
                     surrogate="full",
                     ret_col=RET_COL,
                     max_te_lag=None,
                     pair_panel=None,
                     cache_namespace="neural_post_filters",
                     post_cpu_workers=None,
                     post_cpu_backend=None):
    rows = []

    if edges_df.empty:
        empty = edges_df.copy()
        for c in ["ete", "ete_te", "ete_p", "ete_n", "ete_lag_used"]:
            empty[c] = pd.Series(dtype=float)
        return empty, empty.copy()

    asset_ids = sorted(
        map(
            int,
            pd.Index(
                pd.concat(
                    [
                        pd.Series(edges_df["X_permno"], dtype="Int64"),
                        pd.Series(edges_df["Y_permno"], dtype="Int64"),
                    ],
                    ignore_index=True,
                ).dropna().astype(int).unique()
            ).tolist(),
        )
    )
    if pair_panel is None:
        if clean_df is None:
            raise ValueError("clean_df is required when pair_panel is not supplied.")
        pair_panel = load_cached_pair_return_panel(
            clean_df,
            asset_ids,
            ret_col=ret_col,
            cache_namespace="neural_shared_inputs",
            stage="pair_panels",
            extra_meta={"role": "ete"},
        )
    else:
        pair_panel = coerce_pair_return_panel(pair_panel, asset_ids)

    panel_meta = _shared_pair_input_metadata_from_panel(pair_panel, asset_ids, ret_col=ret_col, extra_meta={"role": "ete"})
    tasks = []
    for _, row in edges_df.iterrows():
        if lag_col not in row or pd.isna(row[lag_col]):
            continue
        lag_value = int(row[lag_col])
        lag_use = max(lag_value, 1)
        if max_te_lag is not None:
            lag_use = min(lag_use, int(max_te_lag))
        tasks.append(
            {
                "row_data": row.to_dict(),
                "x_permno": int(row["X_permno"]),
                "y_permno": int(row["Y_permno"]),
                "lag_use": int(lag_use),
            }
        )

    if not tasks:
        edges_ete_all = edges_df.iloc[0:0].copy()
        for c in ["ete", "ete_te", "ete_p", "ete_n", "ete_lag_used"]:
            edges_ete_all[c] = pd.Series(dtype=float)
        return edges_ete_all.copy(), edges_ete_all

    worker_count = resolve_neural_post_cpu_workers(post_cpu_workers)
    chunk_size = resolve_neural_post_cpu_chunk_size(len(tasks), workers=worker_count)
    task_chunks = list(_chunk_post_stage_items(tasks, chunk_size))

    def _worker(task_chunk):
        chunk_rows = []
        for task in task_chunk:
            x = int(task["x_permno"])
            y = int(task["y_permno"])
            lag_use = int(task["lag_use"])
            pair = get_pair_returns(pair_panel, x, y, ret_col=ret_col, panel=pair_panel)
            ete_meta = {
                **panel_meta,
                "x_permno": x,
                "y_permno": y,
                "lag": lag_use,
                "n_bins": int(n_bins),
                "n_shuffles": int(n_shuffles),
                "surrogate": str(surrogate),
                "pair_n_obs": int(len(pair)),
            }
            ete_res = cache_result(
                namespace=cache_namespace,
                stage="ete_pair_tests",
                metadata=ete_meta,
                compute_fn=lambda pair_df=pair.copy(), lag=lag_use: effective_transfer_entropy(
                    pair_df,
                    lag=lag,
                    n_bins=n_bins,
                    n_shuffles=n_shuffles,
                    random_state=42,
                    surrogate=surrogate,
                ),
                use_cache=bool(globals().get("CACHE_ENABLE", True)),
            )

            new_row = dict(task["row_data"])
            new_row.update({
                "ete": ete_res["ete"],
                "ete_te": ete_res["te"],
                "ete_p": ete_res["p_value"],
                "ete_n": ete_res["n_eff"],
                "ete_lag_used": lag_use,
            })
            chunk_rows.append(new_row)
        return chunk_rows

    rows = []
    for chunk_rows in _run_post_stage_jobs_parallel(
        task_chunks,
        _worker,
        workers=worker_count,
        backend=post_cpu_backend,
    ):
        rows.extend(chunk_rows)

    edges_ete_all = pd.DataFrame(rows)
    mask = edges_ete_all["ete"].notna() & (edges_ete_all["ete"] > 0) & (edges_ete_all["ete_p"] <= ete_alpha)
    edges_ete_keep = edges_ete_all[mask].reset_index(drop=True)
    return edges_ete_keep, edges_ete_all



# %% [markdown]
# ## Lag Refinement + Trading
# 

# %%
def dtw_distance(x, y, window=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n, m = len(x), len(y)

    if window is None:
        window = max(n, m)
    window = max(window, abs(n - m))

    INF = np.inf
    D = np.full((n + 1, m + 1), INF)
    D[0, 0] = 0.0

    for i in range(1, n + 1):
        j_start = max(1, i - window)
        j_end = min(m, i + window)
        for j in range(j_start, j_end + 1):
            cost = (x[i - 1] - y[j - 1]) ** 2
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])

    return float(np.sqrt(D[n, m]))


def knn_lag_accuracy(pair_df, lag, k_neighbors=5, test_frac=0.3):
    df = pair_df.sort_index().copy()
    df["X_lag"] = df["X"].shift(lag)
    df["Y_dir"] = (df["Y"] >= 0).astype(int)

    df = df.dropna(subset=["X_lag", "Y_dir"])
    n = len(df)
    if n < 20:
        return np.nan, n

    X_feat = df[["X_lag"]].values
    y_lab = df["Y_dir"].values

    split = int(np.floor((1.0 - test_frac) * n))
    if split <= 0 or split >= n:
        return np.nan, n

    X_train, X_test = X_feat[:split], X_feat[split:]
    y_train, y_test = y_lab[:split], y_lab[split:]

    clf = KNeighborsClassifier(n_neighbors=k_neighbors)
    clf.fit(X_train, y_train)
    return float(clf.score(X_test, y_test)), n


def evaluate_lags_dtw_knn(pair_df,
                          lag_min=1,
                          lag_max=10,
                          k_neighbors=5,
                          test_frac=0.3,
                          dtw_window=None):
    df = pair_df.sort_index().copy()
    X_full = df["X"].to_numpy()
    Y_full = df["Y"].to_numpy()

    rows = []
    for L in range(lag_min, lag_max + 1):
        if len(X_full) > L:
            dtw_dist = dtw_distance(X_full[:-L], Y_full[L:], window=dtw_window)
        else:
            dtw_dist = np.nan

        acc, n_eff = knn_lag_accuracy(df, lag=L, k_neighbors=k_neighbors, test_frac=test_frac)
        rows.append({"lag": L, "n_eff": n_eff, "knn_acc": acc, "dtw_dist": dtw_dist})

    out = pd.DataFrame(rows)
    valid = out.dropna(subset=["knn_acc"])
    if valid.empty:
        return out, None

    max_acc = valid["knn_acc"].max()
    cand = valid[valid["knn_acc"] == max_acc]
    best_lag = int(cand.loc[cand["dtw_dist"].idxmin(), "lag"])
    return out, best_lag


def add_dtw_knn_lag(edges_df, clean_df,
                    lag_min=1,
                    lag_max=10,
                    k_neighbors=5,
                    test_frac=0.3,
                    ret_col=RET_COL,
                    pair_panel=None,
                    cache_namespace="neural_post_filters",
                    post_cpu_workers=None,
                    post_cpu_backend=None):
    rows = []
    all_results = {}

    if edges_df.empty:
        return pd.DataFrame(columns=list(edges_df.columns) + ["dtwknn_best_lag"]), all_results

    asset_ids = sorted(
        map(
            int,
            pd.Index(
                pd.concat(
                    [
                        pd.Series(edges_df["X_permno"], dtype="Int64"),
                        pd.Series(edges_df["Y_permno"], dtype="Int64"),
                    ],
                    ignore_index=True,
                ).dropna().astype(int).unique()
            ).tolist(),
        )
    )
    if pair_panel is None:
        if clean_df is None:
            raise ValueError("clean_df is required when pair_panel is not supplied.")
        pair_panel = load_cached_pair_return_panel(
            clean_df,
            asset_ids,
            ret_col=ret_col,
            cache_namespace="neural_shared_inputs",
            stage="pair_panels",
            extra_meta={"role": "dtw"},
        )
    else:
        pair_panel = coerce_pair_return_panel(pair_panel, asset_ids)

    panel_meta = _shared_pair_input_metadata_from_panel(pair_panel, asset_ids, ret_col=ret_col, extra_meta={"role": "dtw"})
    tasks = []
    for _, row in edges_df.iterrows():
        tasks.append(
            {
                "row_data": row.to_dict(),
                "x_permno": int(row["X_permno"]),
                "y_permno": int(row["Y_permno"]),
            }
        )

    worker_count = resolve_neural_post_cpu_workers(post_cpu_workers)
    chunk_size = resolve_neural_post_cpu_chunk_size(len(tasks), workers=worker_count)
    task_chunks = list(_chunk_post_stage_items(tasks, chunk_size))

    def _worker(task_chunk):
        chunk_results = []
        for task in task_chunk:
            x = int(task["x_permno"])
            y = int(task["y_permno"])
            pair = get_pair_returns(pair_panel, x, y, ret_col=ret_col, panel=pair_panel)
            dtw_meta = {
                **panel_meta,
                "x_permno": x,
                "y_permno": y,
                "lag_min": int(lag_min),
                "lag_max": int(lag_max),
                "k_neighbors": int(k_neighbors),
                "test_frac": float(test_frac),
                "pair_n_obs": int(len(pair)),
            }
            res_table, best_lag = cache_result(
                namespace=cache_namespace,
                stage="dtw_pair_lag_tables",
                metadata=dtw_meta,
                compute_fn=lambda pair_df=pair.copy(): evaluate_lags_dtw_knn(
                    pair_df,
                    lag_min=lag_min,
                    lag_max=lag_max,
                    k_neighbors=k_neighbors,
                    test_frac=test_frac,
                    dtw_window=None,
                ),
                use_cache=bool(globals().get("CACHE_ENABLE", True)),
            )
            new_row = dict(task["row_data"])
            new_row["dtwknn_best_lag"] = best_lag
            chunk_results.append((x, y, pd.DataFrame(res_table), new_row))
        return chunk_results

    for chunk_results in _run_post_stage_jobs_parallel(
        task_chunks,
        _worker,
        workers=worker_count,
        backend=post_cpu_backend,
    ):
        for x, y, res_table, new_row in chunk_results:
            all_results[(int(x), int(y))] = pd.DataFrame(res_table)
            rows.append(new_row)

    return pd.DataFrame(rows), all_results

def compute_metrics(ret, freq=252):
    r = pd.Series(ret).dropna()
    if len(r) == 0:
        return {
            "total_return": np.nan,
            "ann_return": np.nan,
            "ann_vol": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
        }

    cum = (1 + r).cumprod()
    total_return = cum.iloc[-1] - 1.0
    ann_return = (1 + total_return) ** (freq / len(r)) - 1.0
    ann_vol = r.std(ddof=1) * np.sqrt(freq)
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan

    peak = cum.cummax()
    drawdown = (cum / peak) - 1.0

    return {
        "total_return": total_return,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": drawdown.min(),
    }


def _build_lagged_signal_frame(pair_df, lag):
    z = pair_df[["Y", "X"]].copy().sort_index()
    for k in range(1, lag + 1):
        z[f"Y_lag{k}"] = z["Y"].shift(k)
        z[f"X_lag{k}"] = z["X"].shift(k)
    return z.dropna().copy()


def _compute_signal_threshold(train_signal, signal_threshold_quantile):
    abs_train = np.asarray(np.abs(train_signal), dtype=float)
    abs_train = abs_train[np.isfinite(abs_train)]
    if signal_threshold_quantile <= 0 or abs_train.size == 0:
        return 0.0
    q = min(max(float(signal_threshold_quantile), 0.0), 1.0)
    return float(np.nanquantile(abs_train, q))



def _fit_mlp_causal_models(train_pair,
                           lag,
                           hidden_layer_sizes=(32, 16),
                           alpha=1e-4,
                           max_iter=300,
                           random_state=42,
                           backend=None,
                           device=None,
                           torch_lr=1e-3,
                           torch_batch_size=64,
                           torch_patience=20,
                           torch_dropout=0.0):
    z_train = _build_lagged_signal_frame(train_pair, lag)
    if z_train.empty:
        return None

    y_lag_cols = [f"Y_lag{k}" for k in range(1, lag + 1)]
    x_lag_cols = [f"X_lag{k}" for k in range(1, lag + 1)]

    y_train = z_train["Y"].to_numpy(dtype=float)
    Xr_train = z_train[y_lag_cols].to_numpy(dtype=float)
    Xu_train = z_train[y_lag_cols + x_lag_cols].to_numpy(dtype=float)

    rng = np.random.default_rng(random_state)
    backend_name = resolve_ngc_backend_name(backend)
    device_name = resolve_ngc_torch_device_name(device) if backend_name == "torch" else None

    restricted = _fit_mlp_forecaster(
        Xr_train,
        y_train,
        hidden_layer_sizes=hidden_layer_sizes,
        alpha=alpha,
        max_iter=max_iter,
        random_state=int(rng.integers(1_000_000_000)),
        backend=backend_name,
        device=device_name,
        torch_lr=torch_lr,
        torch_batch_size=torch_batch_size,
        torch_patience=torch_patience,
        torch_dropout=torch_dropout,
    )
    unrestricted = _fit_mlp_forecaster(
        Xu_train,
        y_train,
        hidden_layer_sizes=hidden_layer_sizes,
        alpha=alpha,
        max_iter=max_iter,
        random_state=int(rng.integers(1_000_000_000)),
        backend=backend_name,
        device=device_name,
        torch_lr=torch_lr,
        torch_batch_size=torch_batch_size,
        torch_patience=torch_patience,
        torch_dropout=torch_dropout,
    )

    delta_train = _predict_mlp_forecaster(unrestricted, Xu_train) - _predict_mlp_forecaster(restricted, Xr_train)
    return {
        "restricted": restricted,
        "unrestricted": unrestricted,
        "delta_train": delta_train,
        "y_lag_cols": y_lag_cols,
        "x_lag_cols": x_lag_cols,
    }


def _build_mlp_causal_signal_pair(train_df,
                                  eval_df,
                                  permno_x,
                                  permno_y,
                                  lag,
                                  ret_col=RET_COL,
                                  signal_threshold_quantile=0.0,
                                  hidden_layer_sizes=(32, 16),
                                  alpha=1e-4,
                                  max_iter=300,
                                  random_state=42,
                                  backend=None,
                                  device=None,
                                  torch_lr=1e-3,
                                  torch_batch_size=64,
                                  torch_patience=20,
                                  torch_dropout=0.0,
                                  train_pair_panel=None,
                                  pair_panel=None):
    train_pair = get_pair_returns(train_df, permno_x, permno_y, ret_col=ret_col, panel=train_pair_panel).sort_index()
    eval_pair = get_pair_returns(eval_df, permno_x, permno_y, ret_col=ret_col, panel=pair_panel).sort_index()

    fitted = _fit_mlp_causal_models(
        train_pair,
        lag,
        hidden_layer_sizes=hidden_layer_sizes,
        alpha=alpha,
        max_iter=max_iter,
        random_state=random_state,
        backend=backend,
        device=device,
        torch_lr=torch_lr,
        torch_batch_size=torch_batch_size,
        torch_patience=torch_patience,
        torch_dropout=torch_dropout,
    )
    if fitted is None:
        return pd.DataFrame(columns=["ret_Y", "X_lag", "signal_value", "signal_threshold"])

    z_eval = _build_lagged_signal_frame(eval_pair, lag)
    if z_eval.empty:
        return pd.DataFrame(columns=["ret_Y", "X_lag", "signal_value", "signal_threshold"])

    Xr_eval = z_eval[fitted["y_lag_cols"]].to_numpy(dtype=float)
    Xu_eval = z_eval[fitted["y_lag_cols"] + fitted["x_lag_cols"]].to_numpy(dtype=float)
    signal_value = _predict_mlp_forecaster(fitted["unrestricted"], Xu_eval) - _predict_mlp_forecaster(fitted["restricted"], Xr_eval)
    signal_threshold = _compute_signal_threshold(fitted["delta_train"], signal_threshold_quantile)

    out = z_eval[[f"X_lag{lag}", "Y"]].copy()
    out = out.rename(columns={f"X_lag{lag}": "X_lag", "Y": "ret_Y"})
    out["signal_value"] = signal_value
    out["signal_threshold"] = signal_threshold
    return out

def _fit_rnn_forecaster(
    seq_train,
    y_train,
    hidden_size=32,
    num_layers=1,
    rnn_type="GRU",
    dropout=0.0,
    lr=1e-3,
    weight_decay=1e-5,
    max_epochs=60,
    batch_size=64,
    patience=8,
    random_state=42,
    device=None,
):
    device = resolve_runtime_torch_device_name(device)
    if len(y_train) < 10:
        return None

    torch.manual_seed(int(random_state))
    np.random.seed(int(random_state))

    Xtr = np.asarray(seq_train, dtype=float)
    ytr = np.asarray(y_train, dtype=float)
    val_n = max(1, int(0.15 * len(ytr)))
    if len(ytr) - val_n < 5:
        val_n = 1
    if len(ytr) - val_n < 1:
        return None

    X_train_core = Xtr[:-val_n]
    y_train_core = ytr[:-val_n]
    X_val = Xtr[-val_n:]
    y_val = ytr[-val_n:]

    X_train_core_s, X_val_s = _standardize_seq(X_train_core, X_val)
    y_train_core_s, y_val_s, y_mu, y_sd = _standardize_y(y_train_core, y_val)

    seq_mu = X_train_core.mean(axis=(0, 1), keepdims=True)
    seq_sd = X_train_core.std(axis=(0, 1), keepdims=True)
    seq_sd = np.where(seq_sd < 1e-8, 1.0, seq_sd)

    train_ds = TensorDataset(
        torch.tensor(X_train_core_s, dtype=torch.float32),
        torch.tensor(y_train_core_s, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)

    model = RNNForecaster(
        input_size=Xtr.shape[2],
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val_s, dtype=torch.float32, device=device)

    best_state = None
    best_val = np.inf
    bad_epochs = 0

    for _ in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(X_val_t), y_val_t).item())

        if val_loss < best_val - 1e-8:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    return {
        "model": model,
        "seq_mu": seq_mu,
        "seq_sd": seq_sd,
        "y_mu": y_mu,
        "y_sd": y_sd,
        "device": device,
    }


def _predict_rnn_forecaster(fitted, seq):
    seq = np.asarray(seq, dtype=float)
    seq_s = (seq - fitted["seq_mu"]) / fitted["seq_sd"]
    X_t = torch.tensor(seq_s, dtype=torch.float32, device=fitted["device"])
    fitted["model"].eval()
    with torch.no_grad():
        pred_s = fitted["model"](X_t).detach().cpu().numpy()
    return pred_s * fitted["y_sd"] + fitted["y_mu"]


def _fit_rnn_causal_models(train_pair,
                           lag,
                           hidden_size=32,
                           num_layers=1,
                           rnn_type="GRU",
                           dropout=0.0,
                           lr=1e-3,
                           weight_decay=1e-5,
                           max_epochs=60,
                           batch_size=64,
                           patience=8,
                           random_state=42,
                           device=None):
    device = resolve_runtime_torch_device_name(device)
    mats = _build_rnn_sequences(train_pair, lag=lag)
    if mats is None or len(mats["y"]) < 10:
        return None

    rng = np.random.default_rng(random_state)
    restricted = _fit_rnn_forecaster(
        mats["seq_r"],
        mats["y"],
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=int(rng.integers(1_000_000_000)),
        device=device,
    )
    unrestricted = _fit_rnn_forecaster(
        mats["seq_u"],
        mats["y"],
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=int(rng.integers(1_000_000_000)),
        device=device,
    )

    if restricted is None or unrestricted is None:
        return None

    delta_train = _predict_rnn_forecaster(unrestricted, mats["seq_u"]) - _predict_rnn_forecaster(restricted, mats["seq_r"])
    return {
        "restricted": restricted,
        "unrestricted": unrestricted,
        "delta_train": delta_train,
    }


def _build_rnn_causal_signal_pair(train_df,
                                  eval_df,
                                  permno_x,
                                  permno_y,
                                  lag,
                                  ret_col=RET_COL,
                                  signal_threshold_quantile=0.0,
                                  hidden_size=32,
                                  num_layers=1,
                                  rnn_type="GRU",
                                  dropout=0.0,
                                  lr=1e-3,
                                  weight_decay=1e-5,
                                  max_epochs=60,
                                  batch_size=64,
                                  patience=8,
                                  random_state=42,
                                  device=None,
                                  train_pair_panel=None,
                                  pair_panel=None):
    device = resolve_runtime_torch_device_name(device)
    train_pair = get_pair_returns(train_df, permno_x, permno_y, ret_col=ret_col, panel=train_pair_panel).sort_index()
    eval_pair = get_pair_returns(eval_df, permno_x, permno_y, ret_col=ret_col, panel=pair_panel).sort_index()

    fitted = _fit_rnn_causal_models(
        train_pair,
        lag,
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=random_state,
        device=device,
    )
    if fitted is None:
        return pd.DataFrame(columns=["ret_Y", "X_lag", "signal_value", "signal_threshold"])

    z_eval = _build_lagged_signal_frame(eval_pair, lag)
    mats_eval = _build_rnn_sequences(eval_pair, lag=lag)
    if z_eval.empty or mats_eval is None:
        return pd.DataFrame(columns=["ret_Y", "X_lag", "signal_value", "signal_threshold"])

    signal_value = _predict_rnn_forecaster(fitted["unrestricted"], mats_eval["seq_u"]) - _predict_rnn_forecaster(fitted["restricted"], mats_eval["seq_r"])
    signal_threshold = _compute_signal_threshold(fitted["delta_train"], signal_threshold_quantile)

    out = z_eval[[f"X_lag{lag}", "Y"]].copy()
    out = out.rename(columns={f"X_lag{lag}": "X_lag", "Y": "ret_Y"})
    out["signal_value"] = signal_value
    out["signal_threshold"] = signal_threshold
    return out


def _pair_signal_artifact_columns():
    return ["ret_Y", "X_lag", "signal_value", "signal_threshold"]


def _empty_pair_signal_artifact_frame():
    return pd.DataFrame(columns=_pair_signal_artifact_columns())


def _coerce_pair_signal_artifact_frame(frame):
    columns = _pair_signal_artifact_columns()
    out = pd.DataFrame(frame).copy()
    if out.empty:
        return pd.DataFrame(columns=columns)
    for col in columns:
        if col not in out.columns:
            out[col] = np.nan
    return out.loc[:, columns].sort_index()


def _pair_signal_input_cache_metadata(df,
                                      pair_panel,
                                      permno_x,
                                      permno_y,
                                      ret_col=RET_COL,
                                      label="eval"):
    if pair_panel is not None:
        panel_meta = _shared_pair_input_metadata_from_panel(
            pair_panel,
            [permno_x, permno_y],
            ret_col=ret_col,
        )
        return {f"{label}_{key}": value for key, value in panel_meta.items()}
    return _frame_cache_signature(df, label)


def _build_pair_signal_artifact_uncached(df,
                                        permno_x,
                                        permno_y,
                                        lag,
                                        train_df=None,
                                        ret_col=RET_COL,
                                        signal_mode="leader_sign",
                                        signal_threshold_quantile=0.0,
                                        signal_config=None,
                                        pair_panel=None,
                                        train_pair_panel=None):
    signal_config = {} if signal_config is None else dict(signal_config)
    signal_mode_name = str(signal_mode).strip().lower()

    if signal_mode_name == "mlp_causal_forecast":
        if train_df is None:
            raise ValueError("train_df is required when signal_mode='mlp_causal_forecast'.")
        pair = _build_mlp_causal_signal_pair(
            train_df,
            df,
            permno_x,
            permno_y,
            lag,
            ret_col=ret_col,
            signal_threshold_quantile=signal_threshold_quantile,
            train_pair_panel=train_pair_panel,
            pair_panel=pair_panel,
            **signal_config,
        )
    elif signal_mode_name == "rnn_causal_forecast":
        if train_df is None:
            raise ValueError("train_df is required when signal_mode='rnn_causal_forecast'.")
        pair = _build_rnn_causal_signal_pair(
            train_df,
            df,
            permno_x,
            permno_y,
            lag,
            ret_col=ret_col,
            signal_threshold_quantile=signal_threshold_quantile,
            train_pair_panel=train_pair_panel,
            pair_panel=pair_panel,
            **signal_config,
        )
    elif signal_mode_name == "leader_sign":
        pair = get_pair_returns(df, permno_x, permno_y, ret_col=ret_col, panel=pair_panel).copy().sort_index()
        pair["X_lag"] = pair["X"].shift(lag)
        pair["ret_Y"] = pair["Y"]

        if train_df is not None and signal_threshold_quantile > 0:
            train_pair = get_pair_returns(train_df, permno_x, permno_y, ret_col=ret_col, panel=train_pair_panel).copy().sort_index()
            train_pair["X_lag"] = train_pair["X"].shift(lag)
            signal_threshold = _compute_signal_threshold(train_pair["X_lag"].dropna().to_numpy(), signal_threshold_quantile)
        else:
            signal_threshold = 0.0

        pair["signal_value"] = pair["X_lag"]
        pair["signal_threshold"] = signal_threshold
        pair = pair.dropna(subset=["ret_Y", "signal_value"]).copy()
    else:
        raise ValueError(f"Unsupported signal_mode: {signal_mode}")

    return _coerce_pair_signal_artifact_frame(pair)


def _build_pair_signal_artifact_cache_identity(df,
                                               permno_x,
                                               permno_y,
                                               lag,
                                               train_df=None,
                                               ret_col=RET_COL,
                                               signal_mode="leader_sign",
                                               signal_threshold_quantile=0.0,
                                               signal_config=None,
                                               pair_panel=None,
                                               train_pair_panel=None,
                                               cache_namespace="pair_strategy_signals",
                                               cache_stage="pair_signal_artifacts"):
    signal_config = {} if signal_config is None else dict(signal_config)
    metadata = {
        "permno_x": int(permno_x),
        "permno_y": int(permno_y),
        "lag": int(lag),
        "ret_col": str(ret_col),
        "signal_mode": str(signal_mode).strip().lower(),
        "signal_threshold_quantile": float(signal_threshold_quantile),
        "signal_config": _cache_jsonable(signal_config),
        "signal_artifact_cache_version": 1,
        "data_path": str(globals().get("DATA_PATH", "")),
        **_pair_signal_input_cache_metadata(df, pair_panel, permno_x, permno_y, ret_col=ret_col, label="eval"),
        **_pair_signal_input_cache_metadata(train_df, train_pair_panel, permno_x, permno_y, ret_col=ret_col, label="train"),
    }
    payload = {
        "cache_version": str(globals().get("CACHE_VERSION", "artifact_v1")),
        "namespace": str(cache_namespace),
        "stage": str(cache_stage),
        "metadata": _cache_jsonable(metadata),
    }
    runtime_cache_key = json.dumps(payload, sort_keys=True)
    cache_key = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    relative_path = Path(str(cache_namespace)) / str(cache_stage) / f"{cache_key}.pkl"
    return {
        "metadata": metadata,
        "payload": payload,
        "runtime_cache_key": runtime_cache_key,
        "relative_path": relative_path,
    }


def _pair_signal_artifact_cache_available(df,
                                          permno_x,
                                          permno_y,
                                          lag,
                                          train_df=None,
                                          ret_col=RET_COL,
                                          signal_mode="leader_sign",
                                          signal_threshold_quantile=0.0,
                                          signal_config=None,
                                          pair_panel=None,
                                          train_pair_panel=None,
                                          cache_namespace="pair_strategy_signals",
                                          cache_stage="pair_signal_artifacts",
                                          allow_runtime_cache=True):
    cache_enabled = bool(globals().get("CACHE_ENABLE", True)) and bool(globals().get("CACHE_PAIR_SIGNAL_ARTIFACT_LEVEL", True))
    if not cache_enabled:
        return False

    identity = _build_pair_signal_artifact_cache_identity(
        df,
        permno_x,
        permno_y,
        lag,
        train_df=train_df,
        ret_col=ret_col,
        signal_mode=signal_mode,
        signal_threshold_quantile=signal_threshold_quantile,
        signal_config=signal_config,
        pair_panel=pair_panel,
        train_pair_panel=train_pair_panel,
        cache_namespace=cache_namespace,
        cache_stage=cache_stage,
    )

    if allow_runtime_cache:
        runtime_cache = globals().get("_PAIR_SIGNAL_ARTIFACT_MEM_CACHE", {})
        if identity["runtime_cache_key"] in runtime_cache:
            return True

    for cache_root in resolve_cache_search_roots(namespace=cache_namespace, stage=cache_stage):
        if (cache_root / identity["relative_path"]).exists():
            return True
    return False


def _load_cached_pair_signal_artifact(df,
                                      permno_x,
                                      permno_y,
                                      lag,
                                      train_df=None,
                                      ret_col=RET_COL,
                                      signal_mode="leader_sign",
                                      signal_threshold_quantile=0.0,
                                      signal_config=None,
                                      pair_panel=None,
                                      train_pair_panel=None,
                                      cache_namespace="pair_strategy_signals",
                                      cache_stage="pair_signal_artifacts"):
    signal_config = {} if signal_config is None else dict(signal_config)
    cache_identity = _build_pair_signal_artifact_cache_identity(
        df,
        permno_x,
        permno_y,
        lag,
        train_df=train_df,
        ret_col=ret_col,
        signal_mode=signal_mode,
        signal_threshold_quantile=signal_threshold_quantile,
        signal_config=signal_config,
        pair_panel=pair_panel,
        train_pair_panel=train_pair_panel,
        cache_namespace=cache_namespace,
        cache_stage=cache_stage,
    )
    metadata = cache_identity["metadata"]

    cache_enabled = bool(globals().get("CACHE_ENABLE", True)) and bool(globals().get("CACHE_PAIR_SIGNAL_ARTIFACT_LEVEL", True))
    runtime_cache = globals().setdefault("_PAIR_SIGNAL_ARTIFACT_MEM_CACHE", {}) if cache_enabled else None
    runtime_cache_key = cache_identity["runtime_cache_key"]
    if cache_enabled:
        cached = runtime_cache.get(runtime_cache_key)
        if cached is not None:
            return _coerce_pair_signal_artifact_frame(cached)

    def _compute():
        return _build_pair_signal_artifact_uncached(
            df,
            permno_x,
            permno_y,
            lag,
            train_df=train_df,
            ret_col=ret_col,
            signal_mode=signal_mode,
            signal_threshold_quantile=signal_threshold_quantile,
            signal_config=signal_config,
            pair_panel=pair_panel,
            train_pair_panel=train_pair_panel,
        )

    artifact = cache_result(
        namespace=cache_namespace,
        stage=cache_stage,
        metadata=metadata,
        compute_fn=_compute,
        use_cache=cache_enabled,
    )
    artifact_df = _coerce_pair_signal_artifact_frame(artifact)
    if cache_enabled:
        runtime_cache[runtime_cache_key] = artifact_df.copy()
    return artifact_df

def build_pair_strategy_returns(df,
                                permno_x,
                                permno_y,
                                lag,
                                train_df=None,
                                ret_col=RET_COL,
                                signal_mode="leader_sign",
                                signal_threshold_quantile=0.0,
                                execution_delay=0,
                                use_short=True,
                                half_spread_bps=0.0,
                                commission_bps=0.0,
                                slippage_bps=0.0,
                                signal_config=None,
                                pair_panel=None,
                                train_pair_panel=None):
    signal_config = signal_config or {}
    if execution_delay < 0:
        raise ValueError("execution_delay must be nonnegative.")

    pair = _load_cached_pair_signal_artifact(
        df,
        permno_x,
        permno_y,
        lag,
        train_df=train_df,
        ret_col=ret_col,
        signal_mode=signal_mode,
        signal_threshold_quantile=signal_threshold_quantile,
        signal_config=signal_config,
        pair_panel=pair_panel,
        train_pair_panel=train_pair_panel,
    ).copy()

    if pair.empty:
        return pd.DataFrame(
            columns=[
                "ret_Y",
                "X_lag",
                "signal_value",
                "signal_threshold",
                "position",
                "position_held",
                "turnover_units",
                "trading_cost",
                "ret_strategy_gross",
                "ret_strategy",
            ]
        )

    thresh = pair["signal_threshold"]
    if use_short:
        pair["position"] = np.where(
            pair["signal_value"] > thresh,
            1.0,
            np.where(pair["signal_value"] < -thresh, -1.0, 0.0),
        )
    else:
        pair["position"] = (pair["signal_value"] > thresh).astype(float)

    if execution_delay == 0:
        pair["position_held"] = pair["position"]
    else:
        pair["position_held"] = pair["position"].shift(execution_delay)

    pair["ret_strategy_gross"] = pair["position_held"] * pair["ret_Y"]

    one_way_cost_rate = (half_spread_bps + commission_bps + slippage_bps) / 10000.0
    prev_held = pair["position_held"].shift(1).fillna(0.0)
    curr_held = pair["position_held"].fillna(0.0)
    pair["turnover_units"] = (curr_held - prev_held).abs()
    pair["trading_cost"] = one_way_cost_rate * pair["turnover_units"]
    pair["ret_strategy"] = pair["ret_strategy_gross"] - pair["trading_cost"]

    out = pair.dropna(subset=["ret_strategy"]).copy()
    return out[
        [
            "ret_Y",
            "X_lag",
            "signal_value",
            "signal_threshold",
            "position",
            "position_held",
            "turnover_units",
            "trading_cost",
            "ret_strategy_gross",
            "ret_strategy",
        ]
    ]

def _build_equal_weight_buy_hold(df,
                                 asset_ids,
                                 ret_col=RET_COL,
                                 series_name="BuyHold_EqualWeight"):
    asset_index = pd.Index(pd.Series(asset_ids).dropna().astype(int).unique(), name="PERMNO")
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


def build_portfolio_from_edges(df,
                               edges_df,
                               train_df=None,
                               ret_col=RET_COL,
                               signal_mode="leader_sign",
                               signal_threshold_quantile=0.0,
                               execution_delay=0,
                               use_short=True,
                               half_spread_bps=0.0,
                               commission_bps=0.0,
                               slippage_bps=0.0,
                               signal_config=None,
                               benchmark_universe_permnos=None,
                               pair_panel=None,
                               train_pair_panel=None):
    pair_returns = {}
    edges = coerce_edges_for_trading(edges_df).copy()
    asset_ids = sorted(
        map(
            int,
            pd.Index(
                pd.concat(
                    [
                        pd.Series(edges["X_permno"], dtype="Int64"),
                        pd.Series(edges["Y_permno"], dtype="Int64"),
                    ],
                    ignore_index=True,
                ).dropna().astype(int).unique()
            ).tolist(),
        )
    )
    if pair_panel is None:
        pair_panel = load_cached_pair_return_panel(
            df,
            asset_ids,
            ret_col=ret_col,
            cache_namespace="neural_shared_inputs",
            stage="pair_panels",
            extra_meta={"role": "portfolio_eval"},
        )
    else:
        pair_panel = coerce_pair_return_panel(pair_panel, asset_ids)
    if train_df is not None:
        if train_pair_panel is None:
            train_pair_panel = load_cached_pair_return_panel(
                train_df,
                asset_ids,
                ret_col=ret_col,
                cache_namespace="neural_shared_inputs",
                stage="pair_panels",
                extra_meta={"role": "portfolio_train"},
            )
        else:
            train_pair_panel = coerce_pair_return_panel(train_pair_panel, asset_ids)

    for _, row in edges.iterrows():
        x = int(row["X_permno"])
        y = int(row["Y_permno"])
        L = int(row["best_lag"])

        strat_df = build_pair_strategy_returns(
            df,
            x,
            y,
            L,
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
            pair_panel=pair_panel,
            train_pair_panel=train_pair_panel,
        )
        pair_returns[(x, y)] = strat_df["ret_strategy"]

    if len(pair_returns) == 0:
        raise ValueError("edges_df is empty; no pairs to trade.")

    strat_mat = pd.concat(pair_returns.values(), axis=1).dropna(how="all")
    if strat_mat.empty:
        raise ValueError("No pair strategy returns available after signal construction.")

    port_ret = strat_mat.mean(axis=1)

    follower_ids = pd.Index(edges["Y_permno"].astype(int).unique(), name="PERMNO")
    bh_ret_followers = _build_equal_weight_buy_hold(
        df,
        follower_ids,
        ret_col=ret_col,
        series_name="BuyHold_Followers",
    )

    if benchmark_universe_permnos is None:
        benchmark_universe_permnos = pd.Index(df["PERMNO"].dropna().astype(int).unique(), name="PERMNO")

    bh_ret_universe_rebalanced = _build_equal_weight_buy_hold(
        df,
        benchmark_universe_permnos,
        ret_col=ret_col,
        series_name="BuyHold_EqualWeight_Universe_Rebalanced",
    )
    bh_ret_universe_static = build_static_equal_weight_buy_hold(
        df,
        benchmark_universe_permnos,
        ret_col=ret_col,
        series_name="BuyHold_EqualWeight_Universe_Static",
    )

    eval_index = port_ret.index.intersection(bh_ret_followers.index).intersection(bh_ret_universe_rebalanced.index).intersection(bh_ret_universe_static.index)
    if len(eval_index) == 0:
        raise ValueError("No overlapping evaluation dates between strategy and benchmarks.")

    port_ret = port_ret.loc[eval_index]
    bh_ret_followers = bh_ret_followers.loc[eval_index]
    bh_ret_universe_rebalanced = bh_ret_universe_rebalanced.loc[eval_index]
    bh_ret_universe_static = bh_ret_universe_static.loc[eval_index]

    port_ret.name = "NeuralGranger_Portfolio"
    return port_ret, bh_ret_followers, bh_ret_universe_rebalanced, bh_ret_universe_static, pair_returns



# %% [markdown]
# ## Shared + RNN Sanity Checks

# %%
def run_synthetic_ete_sanity(T=4000, sigma_eps=0.1, lags=(1, 2, 3),
                             n_bins=4, n_shuffles=100, seed=123, alpha=0.05):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=T)
    eps = rng.normal(0.0, sigma_eps, size=T)

    Y = np.empty(T)
    Y[0] = eps[0]
    Y[1:] = X[:-1] + eps[1:]

    rows = []
    for L in lags:
        res_xy = effective_transfer_entropy(
            pd.DataFrame({"Y": Y, "X": X}),
            lag=L, n_bins=n_bins, n_shuffles=n_shuffles, random_state=seed,
        )
        res_yx = effective_transfer_entropy(
            pd.DataFrame({"Y": X, "X": Y}),
            lag=L, n_bins=n_bins, n_shuffles=n_shuffles, random_state=seed,
        )
        rows.append({
            "lag": L,
            "ETE(X->Y)": res_xy["ete"],
            "p(X->Y)": res_xy["p_value"],
            "ETE(Y->X)": res_yx["ete"],
            "p(Y->X)": res_yx["p_value"],
        })

    out = pd.DataFrame(rows).sort_values("lag").reset_index(drop=True)
    row1 = out[out["lag"] == 1].iloc[0]

    assert np.isfinite(row1["ETE(X->Y)"]), "ETE(X->Y) at lag=1 is not finite"
    assert row1["ETE(X->Y)"] > row1["ETE(Y->X)"], "Directionality failed in synthetic sanity"
    assert row1["p(X->Y)"] <= alpha, f"Expected significant X->Y at lag=1 (p<={alpha})"

    return out

sanity_df = run_synthetic_ete_sanity()
print("Synthetic ETE sanity passed.")
display(sanity_df)


# %%
# Shared helpers for the sanity cells below.
def _make_synthetic_causal_pair(T=2500, sigma=0.05, lag=1, seed=123):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=T)
    Y = np.empty(T)
    Y[:lag] = rng.normal(scale=sigma, size=lag)
    Y[lag:] = X[:-lag] + rng.normal(scale=sigma, size=T - lag)
    return pd.DataFrame({"Y": Y, "X": X})


def _swap_pair_direction(pair_df):
    return pd.DataFrame({
        "Y": pair_df["X"].to_numpy(dtype=float),
        "X": pair_df["Y"].to_numpy(dtype=float),
    })


def _make_synthetic_null_pair(T=2500, seed=456):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "Y": rng.normal(0.0, 1.0, size=T),
        "X": rng.normal(0.0, 1.0, size=T),
    })


def run_synthetic_rnn_sanity(T=1200,
                             sigma=0.05,
                             lag=1,
                             seed=123,
                             test_frac=0.3,
                             n_perm=9,
                             hidden_size=8,
                             num_layers=1,
                             rnn_type="GRU",
                             dropout=0.0,
                             lr=1e-3,
                             weight_decay=1e-5,
                             max_epochs=12,
                             batch_size=32,
                             patience=3,
                             random_state=123):
    pair_df = _make_synthetic_causal_pair(T=T, sigma=sigma, lag=lag, seed=seed)
    forward = rnn_granger_pair_test(
        pair_df,
        lag=lag,
        test_frac=test_frac,
        n_perm=n_perm,
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=random_state,
    )
    reverse = rnn_granger_pair_test(
        _swap_pair_direction(pair_df),
        lag=lag,
        test_frac=test_frac,
        n_perm=n_perm,
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=random_state + 1,
    )
    out = pd.DataFrame([
        {"direction": "X->Y", **forward},
        {"direction": "Y->X", **reverse},
    ])
    assert np.isfinite(float(forward["rel_gain"])), "Forward synthetic RNN sanity should produce a finite relative gain"
    assert np.isfinite(float(reverse["rel_gain"])), "Reverse synthetic RNN sanity should produce a finite relative gain"
    assert float(forward["rel_gain"]) > float(reverse["rel_gain"]), "Directionality failed in synthetic RNN sanity"
    return out


def run_synthetic_rnn_null_sanity(T=1200,
                                  lag=1,
                                  seed=456,
                                  test_frac=0.3,
                                  n_perm=9,
                                  hidden_size=8,
                                  num_layers=1,
                                  rnn_type="GRU",
                                  dropout=0.0,
                                  lr=1e-3,
                                  weight_decay=1e-5,
                                  max_epochs=12,
                                  batch_size=32,
                                  patience=3,
                                  random_state=456):
    pair_df = _make_synthetic_null_pair(T=T, seed=seed)
    forward = rnn_granger_pair_test(
        pair_df,
        lag=lag,
        test_frac=test_frac,
        n_perm=n_perm,
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=random_state,
    )
    reverse = rnn_granger_pair_test(
        _swap_pair_direction(pair_df),
        lag=lag,
        test_frac=test_frac,
        n_perm=n_perm,
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=random_state + 1,
    )
    out = pd.DataFrame([
        {"direction": "X->Y", **forward},
        {"direction": "Y->X", **reverse},
    ])
    strong_mask = (out["p_value"].fillna(1.0) <= 0.10) & (out["rel_gain"].fillna(0.0) > 0.10)
    assert not bool(strong_mask.any()), "Null-series RNN sanity produced a spurious strong directed edge"
    return out


# %%
# PCMCI+ sanity: confirm the helper matches the installed Tigramite API.


pcmci_sig = inspect.signature(PCMCI.run_pcmciplus)
toy_returns = pd.DataFrame(np.random.default_rng(0).normal(size=(60, 3)), columns=[101, 102, 103])
toy_links = run_pcmci_plus_links(toy_returns, tau_max=2, alpha_level=0.10, pc_alpha=0.10)

assert isinstance(toy_links, pd.DataFrame), "PCMCI+ sanity should return a DataFrame"

print("PCMCI+ API sanity passed.")
print("run_pcmciplus parameters:", list(pcmci_sig.parameters.keys()))
print("Toy PCMCI+ link rows:", len(toy_links))


# %% [markdown]
# ## Nonlinear Extension: RNN Granger
# 
# These cells add an RNN-based Granger implementation that is compatible with the same downstream PCMCI+, ETE, DTW+KNN, and trading pipeline.
# 

# %%
# ---------- RNN config ----------
RNN_LAG_MIN = NGC_LAG_MIN
RNN_LAG_MAX = NGC_LAG_MAX
RNN_TEST_FRAC = NGC_TEST_FRAC
RNN_N_PERM = 49
RNN_P_THRESH = NGC_P_THRESH
RNN_MIN_REL_GAIN = NGC_MIN_REL_GAIN

RNN_TYPE = "GRU"      # "GRU" or "LSTM"
RNN_HIDDEN_SIZE = 32
RNN_NUM_LAYERS = 1
RNN_DROPOUT = 0.0
RNN_LR = 1e-3
RNN_WEIGHT_DECAY = 1e-5
RNN_MAX_EPOCHS = 60
RNN_BATCH_SIZE = 64
RNN_PATIENCE = 8

RNN_PROFILE_OVERRIDES = {
    "smoke": {
        "RNN_N_PERM": 9,
        "RNN_HIDDEN_SIZE": 8,
        "RNN_MAX_EPOCHS": 8,
        "RNN_BATCH_SIZE": 32,
        "RNN_PATIENCE": 3,
    },
    "fast": {
        "RNN_N_PERM": 19,
        "RNN_HIDDEN_SIZE": 16,
        "RNN_MAX_EPOCHS": 30,
    },
    "medium": {
        "RNN_N_PERM": 29,
        "RNN_HIDDEN_SIZE": 24,
        "RNN_MAX_EPOCHS": 45,
    },
    "full": {
        "RNN_N_PERM": 49,
        "RNN_HIDDEN_SIZE": 32,
        "RNN_MAX_EPOCHS": 60,
    },
}

if ACTIVE_RUN_PROFILE in RNN_PROFILE_OVERRIDES:
    for key, value in RNN_PROFILE_OVERRIDES[ACTIVE_RUN_PROFILE].items():
        globals()[key] = value

print("RNN config loaded.")
print(
    f"RNN lag range={RNN_LAG_MIN}-{RNN_LAG_MAX}, permutations={RNN_N_PERM}, "
    f"hidden={RNN_HIDDEN_SIZE}, max_epochs={RNN_MAX_EPOCHS}"
)


# %%

def torch_mps_is_built() -> bool:
    try:
        return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_built())
    except Exception:
        return False


def torch_mps_is_available() -> bool:
    try:
        return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception:
        return False


def resolve_torch_device_name(preference=None, enable_mps_fallback=None) -> str:
    pref_value = globals().get("TORCH_DEVICE_PREFERENCE", "auto") if preference is None else preference
    if isinstance(pref_value, torch.device):
        pref = pref_value.type.lower()
    else:
        pref = str(pref_value).strip().lower()
    enable_mps_fallback = bool(globals().get("TORCH_ENABLE_MPS_FALLBACK", True) if enable_mps_fallback is None else enable_mps_fallback)

    if enable_mps_fallback:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    if pref == "cpu":
        return "cpu"
    if pref == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        raise RuntimeError("CUDA requested but not available.")
    if pref == "mps":
        if torch_mps_is_available():
            return "mps"
        raise RuntimeError("MPS requested but not available.")
    if pref != "auto":
        raise ValueError(f"TORCH_DEVICE_PREFERENCE must be one of {'auto', 'mps', 'cuda', 'cpu'}; got {pref_value!r}.")

    if torch.cuda.is_available():
        return "cuda"
    if torch_mps_is_available():
        return "mps"
    return "cpu"


def resolve_runtime_torch_device_name(device=None) -> str:
    return resolve_torch_device_name(
        preference=(globals().get("TORCH_DEVICE_PREFERENCE", "auto") if device is None else device),
        enable_mps_fallback=globals().get("TORCH_ENABLE_MPS_FALLBACK", True),
    )


def summarize_torch_backends() -> dict:
    return {
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_built": torch_mps_is_built(),
        "mps_available": torch_mps_is_available(),
    }


class RNNForecaster(nn.Module):
    def __init__(self, input_size, hidden_size=32, num_layers=1, rnn_type="GRU", dropout=0.0):
        super().__init__()
        rnn_type = rnn_type.upper()
        rnn_cls = nn.GRU if rnn_type == "GRU" else nn.LSTM
        self.rnn_type = rnn_type
        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=(dropout if num_layers > 1 else 0.0),
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        h_last = out[:, -1, :]
        return self.head(h_last).squeeze(-1)


class BatchedGRUCellIndependent(nn.Module):
    def __init__(self, model_count, input_size, hidden_size):
        super().__init__()
        self.model_count = int(model_count)
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        gate_dim = 3 * self.hidden_size
        self.weight_ih = nn.Parameter(torch.empty(self.model_count, gate_dim, self.input_size))
        self.weight_hh = nn.Parameter(torch.empty(self.model_count, gate_dim, self.hidden_size))
        self.bias_ih = nn.Parameter(torch.empty(self.model_count, gate_dim))
        self.bias_hh = nn.Parameter(torch.empty(self.model_count, gate_dim))
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1.0 / np.sqrt(self.hidden_size) if self.hidden_size > 0 else 0.0
        for model_idx in range(self.model_count):
            nn.init.xavier_uniform_(self.weight_ih[model_idx])
            nn.init.orthogonal_(self.weight_hh[model_idx])
            nn.init.uniform_(self.bias_ih[model_idx], -bound, bound)
            nn.init.uniform_(self.bias_hh[model_idx], -bound, bound)

    def forward(self, x_t, h_prev):
        gates_x = torch.einsum("bni,boi->bno", x_t, self.weight_ih) + self.bias_ih[:, None, :]
        gates_h = torch.einsum("bni,boi->bno", h_prev, self.weight_hh) + self.bias_hh[:, None, :]
        x_r, x_z, x_n = gates_x.chunk(3, dim=-1)
        h_r, h_z, h_n = gates_h.chunk(3, dim=-1)
        reset_gate = torch.sigmoid(x_r + h_r)
        update_gate = torch.sigmoid(x_z + h_z)
        new_gate = torch.tanh(x_n + reset_gate * h_n)
        return new_gate + update_gate * (h_prev - new_gate)


class BatchedLSTMCellIndependent(nn.Module):
    def __init__(self, model_count, input_size, hidden_size):
        super().__init__()
        self.model_count = int(model_count)
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        gate_dim = 4 * self.hidden_size
        self.weight_ih = nn.Parameter(torch.empty(self.model_count, gate_dim, self.input_size))
        self.weight_hh = nn.Parameter(torch.empty(self.model_count, gate_dim, self.hidden_size))
        self.bias_ih = nn.Parameter(torch.empty(self.model_count, gate_dim))
        self.bias_hh = nn.Parameter(torch.empty(self.model_count, gate_dim))
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1.0 / np.sqrt(self.hidden_size) if self.hidden_size > 0 else 0.0
        for model_idx in range(self.model_count):
            nn.init.xavier_uniform_(self.weight_ih[model_idx])
            nn.init.orthogonal_(self.weight_hh[model_idx])
            nn.init.uniform_(self.bias_ih[model_idx], -bound, bound)
            nn.init.uniform_(self.bias_hh[model_idx], -bound, bound)

    def forward(self, x_t, h_prev, c_prev):
        gates = (
            torch.einsum("bni,boi->bno", x_t, self.weight_ih)
            + self.bias_ih[:, None, :]
            + torch.einsum("bni,boi->bno", h_prev, self.weight_hh)
            + self.bias_hh[:, None, :]
        )
        ingate, forgetgate, cellgate, outgate = gates.chunk(4, dim=-1)
        ingate = torch.sigmoid(ingate)
        forgetgate = torch.sigmoid(forgetgate)
        cellgate = torch.tanh(cellgate)
        outgate = torch.sigmoid(outgate)
        c_next = forgetgate * c_prev + ingate * cellgate
        h_next = outgate * torch.tanh(c_next)
        return h_next, c_next


class BatchedRNNForecaster(nn.Module):
    def __init__(self, model_count, input_size, hidden_size=32, num_layers=1, rnn_type="GRU", dropout=0.0):
        super().__init__()
        self.model_count = int(model_count)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.rnn_type = str(rnn_type).upper()
        if self.rnn_type not in {"GRU", "LSTM"}:
            raise ValueError(f"Unsupported rnn_type {rnn_type!r}; expected 'GRU' or 'LSTM'.")
        self.dropout = float(dropout if self.num_layers > 1 else 0.0)
        self.layers = nn.ModuleList()
        layer_input_size = int(input_size)
        for _layer_idx in range(self.num_layers):
            if self.rnn_type == "GRU":
                cell = BatchedGRUCellIndependent(self.model_count, layer_input_size, self.hidden_size)
            else:
                cell = BatchedLSTMCellIndependent(self.model_count, layer_input_size, self.hidden_size)
            self.layers.append(cell)
            layer_input_size = self.hidden_size
        self.head = BatchedLinear(self.model_count, self.hidden_size, 1)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError("Batched RNN input must have shape [model, sample, time, channel].")

        model_count, batch_size, seq_len, _ = x.shape
        h_states = [x.new_zeros((model_count, batch_size, self.hidden_size)) for _ in range(self.num_layers)]
        c_states = (
            [x.new_zeros((model_count, batch_size, self.hidden_size)) for _ in range(self.num_layers)]
            if self.rnn_type == "LSTM" else None
        )

        last_output = None
        for time_idx in range(seq_len):
            layer_input = x[:, :, time_idx, :]
            for layer_idx, layer in enumerate(self.layers):
                if self.rnn_type == "GRU":
                    h_states[layer_idx] = layer(layer_input, h_states[layer_idx])
                    layer_input = h_states[layer_idx]
                else:
                    h_states[layer_idx], c_states[layer_idx] = layer(
                        layer_input,
                        h_states[layer_idx],
                        c_states[layer_idx],
                    )
                    layer_input = h_states[layer_idx]
                if self.dropout > 0 and layer_idx < self.num_layers - 1:
                    layer_input = nn.functional.dropout(layer_input, p=self.dropout, training=self.training)
            last_output = layer_input

        return self.head(last_output).squeeze(-1)


def _update_batched_state_slices(best_state, current_state, model_indices):
    if best_state is None:
        return
    model_indices = np.asarray(model_indices, dtype=int)
    if model_indices.size == 0:
        return
    for key, current_value in current_state.items():
        target_value = best_state.get(key)
        current_cpu = current_value.detach().cpu()
        if target_value is None:
            best_state[key] = current_cpu.clone()
            continue
        if current_cpu.ndim > 0 and target_value.ndim > 0 and current_cpu.shape[0] == target_value.shape[0]:
            target_value[model_indices] = current_cpu[model_indices]
        else:
            best_state[key] = current_cpu.clone()


def _initialize_batched_rnn_model_independent(model, model_seeds):
    if globals().get("torch") is None or model_seeds is None:
        return model

    device = next(model.parameters()).device
    cuda_devices = [device] if getattr(device, "type", "") == "cuda" else []
    seeds = [int(seed) for seed in list(model_seeds)]
    if len(seeds) != int(model.model_count):
        raise ValueError("model_seeds length must match BatchedRNNForecaster model_count.")

    for model_idx, seed in enumerate(seeds):
        with torch.random.fork_rng(devices=cuda_devices, enabled=True):
            torch.manual_seed(int(seed))
            if getattr(device, "type", "") == "cuda":
                torch.cuda.manual_seed_all(int(seed))
            for layer in model.layers:
                if isinstance(layer, BatchedGRUCellIndependent):
                    nn.init.xavier_uniform_(layer.weight_ih[model_idx])
                    nn.init.orthogonal_(layer.weight_hh[model_idx])
                    bound = 1.0 / np.sqrt(layer.hidden_size) if layer.hidden_size > 0 else 0.0
                    nn.init.uniform_(layer.bias_ih[model_idx], -bound, bound)
                    nn.init.uniform_(layer.bias_hh[model_idx], -bound, bound)
                elif isinstance(layer, BatchedLSTMCellIndependent):
                    nn.init.xavier_uniform_(layer.weight_ih[model_idx])
                    nn.init.orthogonal_(layer.weight_hh[model_idx])
                    bound = 1.0 / np.sqrt(layer.hidden_size) if layer.hidden_size > 0 else 0.0
                    nn.init.uniform_(layer.bias_ih[model_idx], -bound, bound)
                    nn.init.uniform_(layer.bias_hh[model_idx], -bound, bound)
            nn.init.kaiming_uniform_(model.head.weight[model_idx], a=np.sqrt(5.0))
            fan_in = int(model.head.in_features)
            bound = 1.0 / np.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(model.head.bias[model_idx], -bound, bound)
    return model


def _fit_batched_torch_models_independent_targets(
    model,
    X_core_t,
    y_core_t,
    X_val_t,
    y_val_t,
    optimizer,
    max_epochs,
    batch_size,
    patience,
    model_random_states=None,
    grad_clip_max_norm=None,
    use_torch_shuffle=False,
    amp_enabled=None,
    amp_dtype_name=None,
):
    n_models = int(X_core_t.shape[0])
    n_core = int(X_core_t.shape[1])
    if n_models < 1 or n_core < 1:
        return model

    batch_size = max(1, min(int(batch_size), n_core))
    if model_random_states is None:
        model_random_states = [42 + model_idx for model_idx in range(n_models)]
    model_random_states = [int(state) for state in list(model_random_states)]
    if len(model_random_states) != n_models:
        raise ValueError("model_random_states length must match the number of batched models.")

    rngs = None if bool(use_torch_shuffle) else [np.random.default_rng(int(state)) for state in model_random_states]
    torch_generators = None
    if bool(use_torch_shuffle):
        torch_generators = []
        for state in model_random_states:
            generator = torch.Generator()
            generator.manual_seed(int(state))
            torch_generators.append(generator)

    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    best_val = np.full(n_models, np.inf, dtype=float)
    epochs_without_improve = np.zeros(n_models, dtype=int)
    active_mask_np = np.ones(n_models, dtype=bool)
    device_hint = getattr(X_core_t, "device", None)
    model_index_t = torch.arange(n_models, device=X_core_t.device, dtype=torch.long).unsqueeze(1)

    for _epoch in range(int(max_epochs)):
        if not bool(active_mask_np.any()):
            break

        active_mask_t = torch.as_tensor(active_mask_np, dtype=torch.bool, device=X_core_t.device)
        model.train()
        if batch_size >= n_core:
            optimizer.zero_grad(set_to_none=True)
            with _neural_autocast_context(device=device_hint, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
                pred = model(X_core_t)
            loss_per_model = ((pred.float() - y_core_t.float()) ** 2).mean(dim=1)
            active_losses = loss_per_model.masked_select(active_mask_t)
            if active_losses.numel() == 0:
                break
            loss = active_losses.sum()
            loss.backward()
            if grad_clip_max_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_max_norm))
            optimizer.step()
        else:
            if torch_generators is not None:
                epoch_perm = torch.stack(
                    [
                        torch.randperm(n_core, generator=generator, dtype=torch.long)
                        for generator in torch_generators
                    ],
                    dim=0,
                ).to(X_core_t.device)
            else:
                epoch_perm = torch.as_tensor(
                    np.stack([rng.permutation(n_core) for rng in rngs], axis=0),
                    dtype=torch.long,
                    device=X_core_t.device,
                )

            for start in range(0, n_core, batch_size):
                batch_idx = epoch_perm[:, start:start + batch_size]
                xb = X_core_t[model_index_t, batch_idx]
                yb = y_core_t[model_index_t, batch_idx]
                optimizer.zero_grad(set_to_none=True)
                with _neural_autocast_context(device=device_hint, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
                    pred = model(xb)
                loss_per_model = ((pred.float() - yb.float()) ** 2).mean(dim=1)
                active_losses = loss_per_model.masked_select(active_mask_t)
                if active_losses.numel() == 0:
                    continue
                loss = active_losses.sum()
                loss.backward()
                if grad_clip_max_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_max_norm))
                optimizer.step()

        model.eval()
        with torch.no_grad():
            with _neural_autocast_context(device=device_hint, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
                val_pred = model(X_val_t)
            val_loss_vec = ((val_pred.float() - y_val_t.float()) ** 2).mean(dim=1).detach().cpu().numpy()

        improved_mask = active_mask_np & (val_loss_vec + 1e-8 < best_val)
        if bool(improved_mask.any()):
            current_state = model.state_dict()
            _update_batched_state_slices(best_state, current_state, np.flatnonzero(improved_mask))
            best_val[improved_mask] = val_loss_vec[improved_mask]
            epochs_without_improve[improved_mask] = 0

        stale_mask = active_mask_np & ~improved_mask
        epochs_without_improve[stale_mask] += 1
        active_mask_np = active_mask_np & (epochs_without_improve < int(patience))

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def _fit_batched_rnn_mse_prepared(
    seq_train_stack_s,
    y_train_s,
    seq_test_stack_s,
    y_test,
    y_mu,
    y_sd,
    hidden_size=32,
    num_layers=1,
    rnn_type="GRU",
    dropout=0.0,
    lr=1e-3,
    weight_decay=1e-5,
    max_epochs=60,
    batch_size=64,
    patience=8,
    random_states=None,
    device=None,
    compile_model=None,
):
    device_name = resolve_runtime_torch_device_name(device)
    device_obj = torch.device(device_name)
    configure_neural_cuda_runtime(device=device_name)
    amp_enabled = resolve_neural_amp_enabled(device=device_name)
    amp_dtype_name = resolve_neural_amp_dtype_name()

    seq_train_stack_t = _to_device_float_tensor(seq_train_stack_s, device_obj)
    seq_test_stack_t = _to_device_float_tensor(seq_test_stack_s, device_obj)
    if globals().get("torch") is not None and torch.is_tensor(y_train_s):
        y_train_s = y_train_s.detach().cpu().numpy()
    if globals().get("torch") is not None and torch.is_tensor(y_test):
        y_test = y_test.detach().cpu().numpy()
    y_train_s = np.asarray(y_train_s, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=float)

    if seq_train_stack_t.ndim != 4 or seq_test_stack_t.ndim != 4:
        raise ValueError("Batched RNN tensors must have shape [model, sample, time, channel].")

    n_models = int(seq_train_stack_t.shape[0])
    ntr = int(seq_train_stack_t.shape[1])
    if n_models < 1:
        return np.asarray([], dtype=float)

    val_n = max(1, int(0.15 * ntr))
    if ntr - val_n < 5:
        val_n = 1
    if ntr - val_n < 1:
        return np.full(n_models, np.nan, dtype=float)

    X_train_core_t = seq_train_stack_t[:, :-val_n, :, :]
    y_train_core = y_train_s[:-val_n]
    X_val_t = seq_train_stack_t[:, -val_n:, :, :]
    y_val = y_train_s[-val_n:]
    if len(y_train_core) == 0:
        return np.full(n_models, np.nan, dtype=float)

    combined_seed = _combine_random_states(random_states)
    torch.manual_seed(int(combined_seed))
    np.random.seed(int(combined_seed))
    if device_name == "cuda":
        torch.cuda.manual_seed_all(int(combined_seed))

    compile_enabled = (
        resolve_neural_torch_compile_enabled(device=device_name)
        if compile_model is None else bool(compile_model)
    )

    model = BatchedRNNForecaster(
        n_models,
        input_size=int(seq_train_stack_t.shape[3]),
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
    ).to(device_obj)
    model = _maybe_compile_torch_module(model, enabled=compile_enabled)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    y_train_core_t = torch.as_tensor(y_train_core, dtype=torch.float32, device=device_obj)
    y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=device_obj)
    batch_size = max(1, min(int(batch_size), len(y_train_core)))

    model = _fit_batched_torch_models_shared_targets(
        model,
        X_train_core_t,
        y_train_core_t,
        X_val_t,
        y_val_t,
        optimizer,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=combined_seed,
        grad_clip_max_norm=1.0,
        use_torch_shuffle=True,
        amp_enabled=amp_enabled,
        amp_dtype_name=amp_dtype_name,
    )

    with torch.no_grad():
        with _neural_autocast_context(device=device_name, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
            pred_test_s = model(seq_test_stack_t).float().detach().cpu().numpy()

    pred_test = pred_test_s * y_sd + y_mu
    errors = (pred_test - y_test.reshape(1, -1)) ** 2
    return np.asarray(np.mean(errors, axis=1), dtype=float)


def _fit_batched_rnn_mse_prepared_independent(
    seq_train_stack_s,
    y_train_stack_s,
    seq_test_stack_s,
    y_test_stack,
    y_mu_stack,
    y_sd_stack,
    hidden_size=32,
    num_layers=1,
    rnn_type="GRU",
    dropout=0.0,
    lr=1e-3,
    weight_decay=1e-5,
    max_epochs=60,
    batch_size=64,
    patience=8,
    random_states=None,
    device=None,
    compile_model=None,
):
    device_name = resolve_runtime_torch_device_name(device)
    device_obj = torch.device(device_name)
    configure_neural_cuda_runtime(device=device_name)
    amp_enabled = resolve_neural_amp_enabled(device=device_name)
    amp_dtype_name = resolve_neural_amp_dtype_name()

    X_train_stack_t = _to_device_float_tensor(seq_train_stack_s, device_obj)
    X_test_stack_t = _to_device_float_tensor(seq_test_stack_s, device_obj)
    y_train_stack = np.asarray(y_train_stack_s, dtype=np.float32)
    y_test_stack = np.asarray(y_test_stack, dtype=float)
    y_mu_stack = np.asarray(y_mu_stack, dtype=float)
    y_sd_stack = np.asarray(y_sd_stack, dtype=float)

    if X_train_stack_t.ndim != 4 or X_test_stack_t.ndim != 4:
        raise ValueError("Independent batched RNN tensors must have shape [model, sample, time, channel].")
    if y_train_stack.ndim != 2 or y_test_stack.ndim != 2:
        raise ValueError("Independent batched targets must have shape [model, sample].")

    n_models = int(X_train_stack_t.shape[0])
    ntr = int(X_train_stack_t.shape[1])
    if n_models < 1:
        return np.asarray([], dtype=float)
    if len(y_train_stack) != n_models or len(y_test_stack) != n_models:
        raise ValueError("Target stacks must align with the batched model dimension.")

    val_n = max(1, int(0.15 * ntr))
    if ntr - val_n < 5:
        val_n = 1
    if ntr - val_n < 1:
        return np.full(n_models, np.nan, dtype=float)

    X_train_core_t = X_train_stack_t[:, :-val_n, :, :]
    y_train_core = y_train_stack[:, :-val_n]
    X_val_t = X_train_stack_t[:, -val_n:, :, :]
    y_val = y_train_stack[:, -val_n:]
    if int(y_train_core.shape[1]) == 0:
        return np.full(n_models, np.nan, dtype=float)

    if random_states is None:
        random_states = [42 + idx for idx in range(n_models)]
    model_random_states = [int(state) for state in list(random_states)]
    if len(model_random_states) != n_models:
        raise ValueError("random_states length must match the batched model dimension.")

    compile_enabled = (
        resolve_neural_torch_compile_enabled(device=device_name)
        if compile_model is None else bool(compile_model)
    )

    model = BatchedRNNForecaster(
        n_models,
        input_size=int(X_train_stack_t.shape[3]),
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
    ).to(device_obj)
    model = _initialize_batched_rnn_model_independent(model, model_random_states)
    model = _maybe_compile_torch_module(model, enabled=compile_enabled)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    y_train_core_t = torch.as_tensor(y_train_core, dtype=torch.float32, device=device_obj)
    y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=device_obj)
    batch_size = max(1, min(int(batch_size), int(y_train_core.shape[1])))

    model = _fit_batched_torch_models_independent_targets(
        model,
        X_train_core_t,
        y_train_core_t,
        X_val_t,
        y_val_t,
        optimizer,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        model_random_states=model_random_states,
        grad_clip_max_norm=1.0,
        use_torch_shuffle=True,
        amp_enabled=amp_enabled,
        amp_dtype_name=amp_dtype_name,
    )

    with torch.no_grad():
        with _neural_autocast_context(device=device_name, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
            pred_test_s = model(X_test_stack_t).float().detach().cpu().numpy()

    pred_test = pred_test_s * y_sd_stack[:, None] + y_mu_stack[:, None]
    errors = (pred_test - y_test_stack) ** 2
    return np.asarray(np.mean(errors, axis=1), dtype=float)

def _build_rnn_batched_device_cache(prepared, device=None):
    if globals().get("torch") is None:
        return None
    device_name = resolve_runtime_torch_device_name(device)
    if device_name != "cuda":
        return None
    device_obj = torch.device(device_name)
    configure_neural_cuda_runtime(device=device_name)
    U_train_t = _to_device_float_tensor(prepared["U_train_s"], device_obj)
    U_test_t = _to_device_float_tensor(prepared["U_test_s"], device_obj)
    return {
        "device_name": device_name,
        "device_obj": device_obj,
        "U_train_fixed_t": U_train_t[..., :1].contiguous(),
        "U_train_driver_t": U_train_t[..., 1].contiguous(),
        "U_test_fixed_t": U_test_t[..., :1].contiguous(),
        "U_test_driver_t": U_test_t[..., 1].contiguous(),
    }


def _assemble_rnn_batched_perm_packet_on_device(device_cache, packet):
    if not packet:
        return None

    device_obj = device_cache["device_obj"]
    idx_tr_t = torch.as_tensor(
        np.stack([np.asarray(idx_tr, dtype=np.int64) for idx_tr, _, _ in packet], axis=0),
        dtype=torch.long,
        device=device_obj,
    )
    idx_te_t = torch.as_tensor(
        np.stack([np.asarray(idx_te, dtype=np.int64) for _, idx_te, _ in packet], axis=0),
        dtype=torch.long,
        device=device_obj,
    )
    batch_size = int(idx_tr_t.shape[0])
    train_fixed_t = device_cache["U_train_fixed_t"].unsqueeze(0).expand(batch_size, -1, -1, -1)
    test_fixed_t = device_cache["U_test_fixed_t"].unsqueeze(0).expand(batch_size, -1, -1, -1)
    train_driver_t = device_cache["U_train_driver_t"][idx_tr_t].unsqueeze(-1)
    test_driver_t = device_cache["U_test_driver_t"][idx_te_t].unsqueeze(-1)
    packet_train_t = torch.cat([train_fixed_t, train_driver_t], dim=-1).contiguous()
    packet_test_t = torch.cat([test_fixed_t, test_driver_t], dim=-1).contiguous()
    packet_seeds = [int(seed) for _, _, seed in packet]
    return packet_train_t, packet_test_t, packet_seeds


def _compute_rnn_classic_perm_mses(
    prepared,
    perm_specs,
    hidden_size,
    num_layers,
    rnn_type,
    dropout,
    lr,
    weight_decay,
    max_epochs,
    batch_size,
    patience,
    device,
    compile_model,
):
    if not perm_specs:
        return np.asarray([], dtype=float)

    mses = []
    for idx_tr, idx_te, seed in perm_specs:
        Utr_perm = prepared["U_train_s"].copy()
        Ute_perm = prepared["U_test_s"].copy()
        Utr_perm[:, :, 1] = Utr_perm[idx_tr, :, 1]
        Ute_perm[:, :, 1] = Ute_perm[idx_te, :, 1]
        mse_perm = _fit_rnn_mse_prepared(
            Utr_perm,
            prepared["y_train_s"],
            Ute_perm,
            prepared["y_test"],
            prepared["y_mu"],
            prepared["y_sd"],
            hidden_size=hidden_size,
            num_layers=num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            batch_size=batch_size,
            patience=patience,
            random_state=int(seed),
            device=device,
            compile_model=compile_model,
        )
        mses.append(mse_perm)
    return np.asarray(mses, dtype=float)


def _compute_rnn_batched_perm_mses(
    prepared,
    perm_specs,
    hidden_size,
    num_layers,
    rnn_type,
    dropout,
    lr,
    weight_decay,
    max_epochs,
    batch_size,
    patience,
    device,
    compile_model,
    batched_multi_fit_size=None,
):
    if not perm_specs:
        return np.asarray([], dtype=float)

    packet_size = resolve_neural_batched_multi_fit_size(batched_multi_fit_size)
    device_cache = _build_rnn_batched_device_cache(prepared, device=device)
    mses = []
    for packet in _chunk_sequence(list(perm_specs), packet_size):
        try:
            if device_cache is not None:
                packet_train, packet_test, packet_seeds = _assemble_rnn_batched_perm_packet_on_device(device_cache, packet)
            else:
                packet_train_np = []
                packet_test_np = []
                packet_seeds = []
                for idx_tr, idx_te, seed in packet:
                    Utr_perm = prepared["U_train_s"].copy()
                    Ute_perm = prepared["U_test_s"].copy()
                    Utr_perm[:, :, 1] = Utr_perm[idx_tr, :, 1]
                    Ute_perm[:, :, 1] = Ute_perm[idx_te, :, 1]
                    packet_train_np.append(Utr_perm)
                    packet_test_np.append(Ute_perm)
                    packet_seeds.append(int(seed))
                packet_train = np.stack(packet_train_np, axis=0)
                packet_test = np.stack(packet_test_np, axis=0)

            packet_mses = _fit_batched_rnn_mse_prepared(
                packet_train,
                prepared["y_train_s"],
                packet_test,
                prepared["y_test"],
                prepared["y_mu"],
                prepared["y_sd"],
                hidden_size=hidden_size,
                num_layers=num_layers,
                rnn_type=rnn_type,
                dropout=dropout,
                lr=lr,
                weight_decay=weight_decay,
                max_epochs=max_epochs,
                batch_size=batch_size,
                patience=patience,
                random_states=packet_seeds,
                device=device,
                compile_model=compile_model,
            )
        except Exception as exc:
            _warn_neural_accel_once(
                ("rnn-batched-fallback", type(exc).__name__),
                f"RNN batched permutation packet failed with {type(exc).__name__}: {exc}. Falling back to accelerated/classic for that packet.",
            )
            if globals().get("torch") is not None:
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            packet_mses = _compute_rnn_classic_perm_mses(
                prepared,
                packet,
                hidden_size=hidden_size,
                num_layers=num_layers,
                rnn_type=rnn_type,
                dropout=dropout,
                lr=lr,
                weight_decay=weight_decay,
                max_epochs=max_epochs,
                batch_size=batch_size,
                patience=patience,
                device=device,
                compile_model=compile_model,
            )
        mses.extend(np.asarray(packet_mses, dtype=float).tolist())
    return np.asarray(mses, dtype=float)

def _build_rnn_sequences(pair_df, lag, pair_cache=None):
    if pair_cache is None:
        pair_cache = _build_pair_lag_cache(pair_df, max_lag=lag)
    if pair_cache is None:
        return None

    mats = _slice_lagged_ngc_matrices_from_cache(pair_cache, lag)
    if mats is None:
        return None

    seq_r = mats["X_y"][:, ::-1].reshape(len(mats["y"]), int(lag), 1)
    seq_u = np.stack([mats["X_y"][:, ::-1], mats["X_x"][:, ::-1]], axis=2)
    return {
        "y": np.asarray(mats["y"], dtype=float),
        "seq_r": np.asarray(seq_r, dtype=float),
        "seq_u": np.asarray(seq_u, dtype=float),
    }


def _split_rnn_data(y, seq_r, seq_u, test_frac=0.3, min_train=50, min_test=20):
    n = len(y)
    split = int(np.floor((1.0 - test_frac) * n))
    if split < min_train or (n - split) < min_test:
        return None

    out = {
        "y_train": np.asarray(y[:split], dtype=float),
        "y_test": np.asarray(y[split:], dtype=float),
        "R_train": np.asarray(seq_r[:split], dtype=float),
        "R_test": np.asarray(seq_r[split:], dtype=float),
        "U_train": np.asarray(seq_u[:split], dtype=float),
        "U_test": np.asarray(seq_u[split:], dtype=float),
    }
    return out


def _standardize_seq(train_seq, test_seq, eps=1e-8):
    mu = train_seq.mean(axis=(0, 1), keepdims=True)
    sd = train_seq.std(axis=(0, 1), keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)
    return ((train_seq - mu) / sd).astype(np.float32), ((test_seq - mu) / sd).astype(np.float32)


def _standardize_y(y_train, y_test, eps=1e-8):
    mu = float(np.mean(y_train))
    sd = float(np.std(y_train))
    if sd < eps:
        sd = 1.0
    return ((y_train - mu) / sd).astype(np.float32), np.asarray(y_test, dtype=float), mu, sd


def _fit_rnn_mse(
    seq_train,
    y_train,
    seq_test,
    y_test,
    hidden_size=32,
    num_layers=1,
    rnn_type="GRU",
    dropout=0.0,
    lr=1e-3,
    weight_decay=1e-5,
    max_epochs=60,
    batch_size=64,
    patience=8,
    random_state=42,
    device=None,
    compile_model=None,
):
    device_name = resolve_runtime_torch_device_name(device)
    device_obj = torch.device(device_name)
    configure_neural_cuda_runtime(device=device_name)
    torch.manual_seed(int(random_state))
    np.random.seed(int(random_state))

    Xtr, Xte = _standardize_seq(seq_train, seq_test)
    ytr_s, yte_raw, y_mu, y_sd = _standardize_y(y_train, y_test)

    ntr = len(ytr_s)
    val_n = max(1, int(0.15 * ntr))
    if ntr - val_n < 5:
        val_n = 1
    if ntr - val_n < 1:
        return np.nan

    X_train_core = Xtr[:-val_n]
    y_train_core = ytr_s[:-val_n]
    X_val = Xtr[-val_n:]
    y_val = ytr_s[-val_n:]
    if len(y_train_core) == 0:
        return np.nan

    compile_enabled = (
        resolve_neural_torch_compile_enabled(device=device_name)
        if compile_model is None else bool(compile_model)
    )

    model = RNNForecaster(
        input_size=Xtr.shape[2],
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
    ).to(device_obj)
    model = _maybe_compile_torch_module(model, enabled=compile_enabled)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    X_train_core_t = torch.as_tensor(X_train_core, dtype=torch.float32, device=device_obj)
    y_train_core_t = torch.as_tensor(y_train_core, dtype=torch.float32, device=device_obj)
    X_val_t = torch.as_tensor(X_val, dtype=torch.float32, device=device_obj)
    y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=device_obj)
    batch_size = max(1, min(int(batch_size), len(y_train_core)))

    model = _fit_torch_regressor_model(
        model,
        X_train_core_t,
        y_train_core_t,
        X_val_t,
        y_val_t,
        opt,
        loss_fn,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=random_state,
        grad_clip_max_norm=1.0,
        use_torch_shuffle=True,
    )

    X_test_t = torch.as_tensor(Xte, dtype=torch.float32, device=device_obj)
    with torch.no_grad():
        pred_test_s = model(X_test_t).detach().cpu().numpy()

    pred_test = pred_test_s * y_sd + y_mu
    mse = float(np.mean((pred_test - yte_raw) ** 2))
    return mse

def _fit_rnn_mse_prepared(
    seq_train_s,
    y_train_s,
    seq_test_s,
    y_test,
    y_mu,
    y_sd,
    hidden_size=32,
    num_layers=1,
    rnn_type="GRU",
    dropout=0.0,
    lr=1e-3,
    weight_decay=1e-5,
    max_epochs=60,
    batch_size=64,
    patience=8,
    random_state=42,
    device=None,
    compile_model=None,
):
    device_name = resolve_runtime_torch_device_name(device)
    device_obj = torch.device(device_name)
    configure_neural_cuda_runtime(device=device_name)
    amp_enabled = resolve_neural_amp_enabled(device=device_name)
    amp_dtype_name = resolve_neural_amp_dtype_name()
    torch.manual_seed(int(random_state))
    np.random.seed(int(random_state))

    Xtr = np.asarray(seq_train_s, dtype=np.float32)
    Xte = np.asarray(seq_test_s, dtype=np.float32)
    ytr_s = np.asarray(y_train_s, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=float)

    ntr = len(ytr_s)
    val_n = max(1, int(0.15 * ntr))
    if ntr - val_n < 5:
        val_n = 1
    if ntr - val_n < 1:
        return np.nan

    X_train_core = Xtr[:-val_n]
    y_train_core = ytr_s[:-val_n]
    X_val = Xtr[-val_n:]
    y_val = ytr_s[-val_n:]
    if len(y_train_core) == 0:
        return np.nan

    compile_enabled = (
        resolve_neural_torch_compile_enabled(device=device_name)
        if compile_model is None else bool(compile_model)
    )

    model = RNNForecaster(
        input_size=Xtr.shape[2],
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
    ).to(device_obj)
    model = _maybe_compile_torch_module(model, enabled=compile_enabled)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    X_train_core_t = torch.as_tensor(X_train_core, dtype=torch.float32, device=device_obj)
    y_train_core_t = torch.as_tensor(y_train_core, dtype=torch.float32, device=device_obj)
    X_val_t = torch.as_tensor(X_val, dtype=torch.float32, device=device_obj)
    y_val_t = torch.as_tensor(y_val, dtype=torch.float32, device=device_obj)
    batch_size = max(1, min(int(batch_size), len(y_train_core)))

    model = _fit_torch_regressor_model(
        model,
        X_train_core_t,
        y_train_core_t,
        X_val_t,
        y_val_t,
        opt,
        loss_fn,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=random_state,
        grad_clip_max_norm=1.0,
        use_torch_shuffle=True,
        amp_enabled=amp_enabled,
        amp_dtype_name=amp_dtype_name,
    )

    X_test_t = torch.as_tensor(Xte, dtype=torch.float32, device=device_obj)
    with torch.no_grad():
        with _neural_autocast_context(device=device_name, enabled=amp_enabled, amp_dtype_name=amp_dtype_name):
            pred_test_s = model(X_test_t).float().detach().cpu().numpy()

    pred_test = pred_test_s * y_sd + y_mu
    return float(np.mean((pred_test - y_test) ** 2))

def _prepare_rnn_accelerated_inputs(split):
    y_train_s, y_test_raw, y_mu, y_sd = _standardize_y(split["y_train"], split["y_test"])
    R_train_s, R_test_s = _standardize_seq(split["R_train"], split["R_test"])
    U_train_s, U_test_s = _standardize_seq(split["U_train"], split["U_test"])
    return {
        "y_train_s": y_train_s,
        "y_test": y_test_raw,
        "y_mu": y_mu,
        "y_sd": y_sd,
        "R_train_s": R_train_s,
        "R_test_s": R_test_s,
        "U_train_s": U_train_s,
        "U_test_s": U_test_s,
    }


def _rnn_granger_pair_test_accelerated_from_prepared(
    prepared,
    n_obs,
    n_perm=49,
    hidden_size=32,
    num_layers=1,
    rnn_type="GRU",
    dropout=0.0,
    lr=1e-3,
    weight_decay=1e-5,
    max_epochs=60,
    batch_size=64,
    patience=8,
    random_state=42,
    device=None,
    perm_batch_size=None,
    accel_engine=None,
    batched_multi_fit_size=None,
):
    rng = np.random.default_rng(random_state)
    effective_accel_engine = resolve_neural_effective_accel_engine(
        accel_engine,
        opt_mode="accelerated",
        backend="torch",
        device=device,
        branch="rnn",
    )
    compile_model = resolve_neural_torch_compile_enabled(device=device)

    mse_r = _fit_rnn_mse_prepared(
        prepared["R_train_s"],
        prepared["y_train_s"],
        prepared["R_test_s"],
        prepared["y_test"],
        prepared["y_mu"],
        prepared["y_sd"],
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=int(rng.integers(1_000_000_000)),
        device=device,
        compile_model=compile_model,
    )

    mse_u = _fit_rnn_mse_prepared(
        prepared["U_train_s"],
        prepared["y_train_s"],
        prepared["U_test_s"],
        prepared["y_test"],
        prepared["y_mu"],
        prepared["y_sd"],
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=int(rng.integers(1_000_000_000)),
        device=device,
        compile_model=compile_model,
    )

    delta_mse = mse_r - mse_u
    rel_gain = (delta_mse / mse_r) if mse_r > 0 else np.nan

    perm_specs = [
        (
            rng.permutation(len(prepared["U_train_s"])),
            rng.permutation(len(prepared["U_test_s"])),
            int(rng.integers(1_000_000_000)),
        )
        for _ in range(int(n_perm))
    ]
    perm_gains = []
    for batch in _chunk_sequence(perm_specs, resolve_neural_perm_batch_size(perm_batch_size)):
        if effective_accel_engine == "batched":
            batch_mses = _compute_rnn_batched_perm_mses(
                prepared,
                batch,
                hidden_size=hidden_size,
                num_layers=num_layers,
                rnn_type=rnn_type,
                dropout=dropout,
                lr=lr,
                weight_decay=weight_decay,
                max_epochs=max_epochs,
                batch_size=batch_size,
                patience=patience,
                device=device,
                compile_model=compile_model,
                batched_multi_fit_size=batched_multi_fit_size,
            )
        else:
            batch_mses = _compute_rnn_classic_perm_mses(
                prepared,
                batch,
                hidden_size=hidden_size,
                num_layers=num_layers,
                rnn_type=rnn_type,
                dropout=dropout,
                lr=lr,
                weight_decay=weight_decay,
                max_epochs=max_epochs,
                batch_size=batch_size,
                patience=patience,
                device=device,
                compile_model=compile_model,
            )
        if mse_r > 0 and len(batch_mses):
            perm_gains.extend(((mse_r - np.asarray(batch_mses, dtype=float)) / mse_r).tolist())

    perm_gains = np.asarray([g for g in perm_gains if np.isfinite(g)], dtype=float)
    p_value = np.nan if perm_gains.size == 0 or not np.isfinite(rel_gain) else float((np.sum(perm_gains >= rel_gain) + 1) / (len(perm_gains) + 1))

    return {
        "n_obs": int(n_obs),
        "mse_restricted": float(mse_r),
        "mse_full": float(mse_u),
        "delta_mse": float(delta_mse),
        "rel_gain": float(rel_gain),
        "p_value": p_value,
    }


def _build_rnn_pair_test_execution_spec(prepared, n_obs, random_state, n_perm):
    rng = np.random.default_rng(int(random_state))
    return {
        "prepared": prepared,
        "n_obs": int(n_obs),
        "random_state": int(random_state),
        "mse_r_seed": int(rng.integers(1_000_000_000)),
        "mse_u_seed": int(rng.integers(1_000_000_000)),
        "perm_specs": [
            (
                rng.permutation(len(prepared["U_train_s"])),
                rng.permutation(len(prepared["U_test_s"])),
                int(rng.integers(1_000_000_000)),
            )
            for _ in range(int(n_perm))
        ],
    }


def _build_rnn_prepared_fit_signature(prepared):
    return (
        tuple(np.asarray(prepared["R_train_s"]).shape),
        tuple(np.asarray(prepared["R_test_s"]).shape),
        tuple(np.asarray(prepared["U_train_s"]).shape),
        tuple(np.asarray(prepared["U_test_s"]).shape),
        tuple(np.asarray(prepared["y_train_s"]).shape),
        tuple(np.asarray(prepared["y_test"]).shape),
    )


def _compute_rnn_pair_test_accelerated_packet(
    specs,
    n_perm=49,
    hidden_size=32,
    num_layers=1,
    rnn_type="GRU",
    dropout=0.0,
    lr=1e-3,
    weight_decay=1e-5,
    max_epochs=60,
    batch_size=64,
    patience=8,
    device=None,
    perm_batch_size=None,
    accel_engine=None,
    batched_multi_fit_size=None,
):
    specs = list(specs)
    if not specs:
        return []
    if len(specs) == 1:
        spec = specs[0]
        return [
            _rnn_granger_pair_test_accelerated_from_prepared(
                spec["prepared"],
                spec["n_obs"],
                n_perm=n_perm,
                hidden_size=hidden_size,
                num_layers=num_layers,
                rnn_type=rnn_type,
                dropout=dropout,
                lr=lr,
                weight_decay=weight_decay,
                max_epochs=max_epochs,
                batch_size=batch_size,
                patience=patience,
                random_state=spec["random_state"],
                device=device,
                perm_batch_size=perm_batch_size,
                accel_engine=accel_engine,
                batched_multi_fit_size=batched_multi_fit_size,
            )
        ]

    compile_model = resolve_neural_torch_compile_enabled(device=device)
    effective_accel_engine = resolve_neural_effective_accel_engine(
        accel_engine,
        opt_mode="accelerated",
        backend="torch",
        device=device,
        branch="rnn",
    )

    try:
        mse_r_vec = _fit_batched_rnn_mse_prepared_independent(
            np.stack([spec["prepared"]["R_train_s"] for spec in specs], axis=0),
            np.stack([spec["prepared"]["y_train_s"] for spec in specs], axis=0),
            np.stack([spec["prepared"]["R_test_s"] for spec in specs], axis=0),
            np.stack([spec["prepared"]["y_test"] for spec in specs], axis=0),
            np.asarray([spec["prepared"]["y_mu"] for spec in specs], dtype=float),
            np.asarray([spec["prepared"]["y_sd"] for spec in specs], dtype=float),
            hidden_size=hidden_size,
            num_layers=num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            batch_size=batch_size,
            patience=patience,
            random_states=[spec["mse_r_seed"] for spec in specs],
            device=device,
            compile_model=compile_model,
        )
        mse_u_vec = _fit_batched_rnn_mse_prepared_independent(
            np.stack([spec["prepared"]["U_train_s"] for spec in specs], axis=0),
            np.stack([spec["prepared"]["y_train_s"] for spec in specs], axis=0),
            np.stack([spec["prepared"]["U_test_s"] for spec in specs], axis=0),
            np.stack([spec["prepared"]["y_test"] for spec in specs], axis=0),
            np.asarray([spec["prepared"]["y_mu"] for spec in specs], dtype=float),
            np.asarray([spec["prepared"]["y_sd"] for spec in specs], dtype=float),
            hidden_size=hidden_size,
            num_layers=num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            batch_size=batch_size,
            patience=patience,
            random_states=[spec["mse_u_seed"] for spec in specs],
            device=device,
            compile_model=compile_model,
        )
    except Exception as exc:
        _warn_neural_accel_once(
            ("rnn-pair-batched-fallback", type(exc).__name__),
            f"Cross-pair batched RNN base fits failed with {type(exc).__name__}: {exc}. Falling back to per-pair execution for that packet.",
        )
        return [
            _rnn_granger_pair_test_accelerated_from_prepared(
                spec["prepared"],
                spec["n_obs"],
                n_perm=n_perm,
                hidden_size=hidden_size,
                num_layers=num_layers,
                rnn_type=rnn_type,
                dropout=dropout,
                lr=lr,
                weight_decay=weight_decay,
                max_epochs=max_epochs,
                batch_size=batch_size,
                patience=patience,
                random_state=spec["random_state"],
                device=device,
                perm_batch_size=perm_batch_size,
                accel_engine=accel_engine,
                batched_multi_fit_size=batched_multi_fit_size,
            )
            for spec in specs
        ]

    results = []
    for spec, mse_r, mse_u in zip(specs, np.asarray(mse_r_vec, dtype=float), np.asarray(mse_u_vec, dtype=float)):
        delta_mse = mse_r - mse_u
        rel_gain = (delta_mse / mse_r) if mse_r > 0 else np.nan
        perm_gains = []
        for batch in _chunk_sequence(spec["perm_specs"], resolve_neural_perm_batch_size(perm_batch_size)):
            if effective_accel_engine == "batched":
                batch_mses = _compute_rnn_batched_perm_mses(
                    spec["prepared"],
                    batch,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    rnn_type=rnn_type,
                    dropout=dropout,
                    lr=lr,
                    weight_decay=weight_decay,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    patience=patience,
                    device=device,
                    compile_model=compile_model,
                    batched_multi_fit_size=batched_multi_fit_size,
                )
            else:
                batch_mses = _compute_rnn_classic_perm_mses(
                    spec["prepared"],
                    batch,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    rnn_type=rnn_type,
                    dropout=dropout,
                    lr=lr,
                    weight_decay=weight_decay,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    patience=patience,
                    device=device,
                    compile_model=compile_model,
                )
            if mse_r > 0 and len(batch_mses):
                perm_gains.extend(((mse_r - np.asarray(batch_mses, dtype=float)) / mse_r).tolist())

        perm_gains = np.asarray([gain for gain in perm_gains if np.isfinite(gain)], dtype=float)
        p_value = np.nan if perm_gains.size == 0 or not np.isfinite(rel_gain) else float((np.sum(perm_gains >= rel_gain) + 1) / (len(perm_gains) + 1))
        results.append(
            {
                "n_obs": int(spec["n_obs"]),
                "mse_restricted": float(mse_r),
                "mse_full": float(mse_u),
                "delta_mse": float(delta_mse),
                "rel_gain": float(rel_gain),
                "p_value": p_value,
            }
        )
    return results


def _rnn_granger_pair_test_strict(
    split,
    n_obs,
    n_perm=49,
    hidden_size=32,
    num_layers=1,
    rnn_type="GRU",
    dropout=0.0,
    lr=1e-3,
    weight_decay=1e-5,
    max_epochs=60,
    batch_size=64,
    patience=8,
    random_state=42,
    device=None,
):
    rng = np.random.default_rng(random_state)

    mse_r = _fit_rnn_mse(
        split["R_train"],
        split["y_train"],
        split["R_test"],
        split["y_test"],
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=int(rng.integers(1_000_000_000)),
        device=device,
    )

    mse_u = _fit_rnn_mse(
        split["U_train"],
        split["y_train"],
        split["U_test"],
        split["y_test"],
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=int(rng.integers(1_000_000_000)),
        device=device,
    )

    delta_mse = mse_r - mse_u
    rel_gain = (delta_mse / mse_r) if mse_r > 0 else np.nan

    perm_gains = []
    for _ in range(int(n_perm)):
        idx_tr = rng.permutation(len(split["U_train"]))
        idx_te = rng.permutation(len(split["U_test"]))

        Utr_perm = split["U_train"].copy()
        Ute_perm = split["U_test"].copy()
        Utr_perm[:, :, 1] = Utr_perm[idx_tr, :, 1]
        Ute_perm[:, :, 1] = Ute_perm[idx_te, :, 1]

        mse_perm = _fit_rnn_mse(
            Utr_perm,
            split["y_train"],
            Ute_perm,
            split["y_test"],
            hidden_size=hidden_size,
            num_layers=num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            batch_size=batch_size,
            patience=patience,
            random_state=int(rng.integers(1_000_000_000)),
            device=device,
        )
        if mse_r > 0:
            perm_gains.append((mse_r - mse_perm) / mse_r)

    perm_gains = np.asarray([g for g in perm_gains if np.isfinite(g)], dtype=float)
    p_value = np.nan if perm_gains.size == 0 or not np.isfinite(rel_gain) else float((np.sum(perm_gains >= rel_gain) + 1) / (len(perm_gains) + 1))

    return {
        "n_obs": int(n_obs),
        "mse_restricted": float(mse_r),
        "mse_full": float(mse_u),
        "delta_mse": float(delta_mse),
        "rel_gain": float(rel_gain),
        "p_value": p_value,
    }


def _rnn_granger_pair_test_accelerated(
    split,
    n_obs,
    n_perm=49,
    hidden_size=32,
    num_layers=1,
    rnn_type="GRU",
    dropout=0.0,
    lr=1e-3,
    weight_decay=1e-5,
    max_epochs=60,
    batch_size=64,
    patience=8,
    random_state=42,
    device=None,
    perm_batch_size=None,
    accel_engine=None,
    batched_multi_fit_size=None,
):
    prepared = _prepare_rnn_accelerated_inputs(split)
    return _rnn_granger_pair_test_accelerated_from_prepared(
        prepared,
        n_obs,
        n_perm=n_perm,
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=random_state,
        device=device,
        perm_batch_size=perm_batch_size,
        accel_engine=accel_engine,
        batched_multi_fit_size=batched_multi_fit_size,
    )

def rnn_granger_pair_test(
    pair_df,
    lag,
    test_frac=0.3,
    n_perm=49,
    hidden_size=32,
    num_layers=1,
    rnn_type="GRU",
    dropout=0.0,
    lr=1e-3,
    weight_decay=1e-5,
    max_epochs=60,
    batch_size=64,
    patience=8,
    random_state=42,
    device=None,
    pair_cache=None,
    opt_mode=None,
    perm_batch_size=None,
    accel_engine=None,
    batched_multi_fit_size=None,
):
    device = resolve_runtime_torch_device_name(device)
    opt_mode_name = resolve_neural_opt_mode(opt_mode)
    if pair_cache is None:
        pair_cache = _build_pair_lag_cache(pair_df, max_lag=lag)
    mats = _build_rnn_sequences(pair_df, lag=lag, pair_cache=pair_cache)
    if mats is None:
        return {
            "lag": int(lag),
            "n_obs": 0,
            "mse_restricted": np.nan,
            "mse_full": np.nan,
            "delta_mse": np.nan,
            "rel_gain": np.nan,
            "p_value": np.nan,
        }

    split = _split_rnn_data(mats["y"], mats["seq_r"], mats["seq_u"], test_frac=test_frac)
    if split is None:
        return {
            "lag": int(lag),
            "n_obs": int(len(mats["y"])),
            "mse_restricted": np.nan,
            "mse_full": np.nan,
            "delta_mse": np.nan,
            "rel_gain": np.nan,
            "p_value": np.nan,
        }

    if opt_mode_name == "accelerated":
        result = _rnn_granger_pair_test_accelerated(
            split,
            len(mats["y"]),
            n_perm=n_perm,
            hidden_size=hidden_size,
            num_layers=num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            batch_size=batch_size,
            patience=patience,
            random_state=random_state,
            device=device,
            perm_batch_size=perm_batch_size,
            accel_engine=accel_engine,
            batched_multi_fit_size=batched_multi_fit_size,
        )
    else:
        result = _rnn_granger_pair_test_strict(
            split,
            len(mats["y"]),
            n_perm=n_perm,
            hidden_size=hidden_size,
            num_layers=num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            batch_size=batch_size,
            patience=patience,
            random_state=random_state,
            device=device,
        )

    return {"lag": int(lag), **result}

def scan_rnn_granger_lags(
    df,
    permno_x,
    permno_y,
    ret_col=RET_COL,
    lag_min=2,
    lag_max=10,
    test_frac=0.3,
    n_perm=49,
    hidden_size=32,
    num_layers=1,
    rnn_type="GRU",
    dropout=0.0,
    lr=1e-3,
    weight_decay=1e-5,
    max_epochs=60,
    batch_size=64,
    patience=8,
    random_state=42,
    device=None,
    pair_panel=None,
    opt_mode=None,
    perm_batch_size=None,
    accel_engine=None,
    batched_multi_fit_size=None,
):
    device = resolve_runtime_torch_device_name(device)
    pair = get_pair_returns(df, permno_x, permno_y, ret_col=ret_col, panel=pair_panel)
    pair_cache = _build_pair_lag_cache(pair, max_lag=lag_max)
    rows = []
    for L in range(int(lag_min), int(lag_max) + 1):
        rows.append(
            rnn_granger_pair_test(
                pair,
                lag=L,
                test_frac=test_frac,
                n_perm=n_perm,
                hidden_size=hidden_size,
                num_layers=num_layers,
                rnn_type=rnn_type,
                dropout=dropout,
                lr=lr,
                weight_decay=weight_decay,
                max_epochs=max_epochs,
                batch_size=batch_size,
                patience=patience,
                random_state=random_state + L,
                device=device,
                pair_cache=pair_cache,
                opt_mode=opt_mode,
                perm_batch_size=perm_batch_size,
                accel_engine=accel_engine,
                batched_multi_fit_size=batched_multi_fit_size,
            )
        )
    return pd.DataFrame(rows)


def _build_rnn_pair_lag_table_cache_metadata(
    job,
    lag_min,
    lag_max,
    test_frac,
    n_perm,
    hidden_size,
    num_layers,
    rnn_type,
    dropout,
    lr,
    weight_decay,
    max_epochs,
    batch_size,
    patience,
    random_state,
    device,
    opt_mode,
    perm_batch_size,
    accel_engine,
    batched_multi_fit_size,
):
    pair_df = job["pair_df"]
    permno_x = int(job["permno_x"])
    permno_y = int(job["permno_y"])
    feasible_max_lag = min(int(lag_max), _max_feasible_pair_lag(len(pair_df), test_frac=test_frac))
    requested_accel_engine = resolve_neural_accel_engine(accel_engine)
    effective_accel_engine = resolve_neural_effective_accel_engine(
        requested_accel_engine,
        opt_mode=opt_mode,
        backend="torch",
        device=device,
        branch="rnn",
        warn=False,
    )
    method_kwargs = {
        "test_frac": float(test_frac),
        "n_perm": int(n_perm),
        "hidden_size": int(hidden_size),
        "num_layers": int(num_layers),
        "rnn_type": str(rnn_type),
        "dropout": float(dropout),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "max_epochs": int(max_epochs),
        "batch_size": int(batch_size),
        "patience": int(patience),
        "random_state": int(random_state),
        "device": str(device),
        "opt_mode": resolve_neural_opt_mode(opt_mode),
        "perm_batch_size": resolve_neural_perm_batch_size(perm_batch_size),
        "amp_mode": resolve_neural_amp_mode(),
        "amp_dtype": resolve_neural_amp_dtype_name(),
        "tf32_mode": resolve_neural_tf32_mode(),
        "accel_engine_requested": requested_accel_engine,
        "accel_engine_effective": effective_accel_engine,
        "batched_multi_fit_size": resolve_neural_batched_multi_fit_size(batched_multi_fit_size),
        "feasible_max_lag": int(feasible_max_lag),
    }
    metadata = _build_neural_pair_cache_metadata(
        pair_df,
        permno_x,
        permno_y,
        method_key="rnn",
        lag_min=lag_min,
        lag_max=lag_max,
        method_kwargs=method_kwargs,
    )
    return {
        "pair_df": pair_df,
        "permno_x": permno_x,
        "permno_y": permno_y,
        "feasible_max_lag": int(feasible_max_lag),
        "requested_accel_engine": requested_accel_engine,
        "effective_accel_engine": effective_accel_engine,
        "method_kwargs": method_kwargs,
        "metadata": metadata,
    }


def _compute_rnn_pair_lag_table(
    job,
    lag_min,
    lag_max,
    test_frac,
    n_perm,
    hidden_size,
    num_layers,
    rnn_type,
    dropout,
    lr,
    weight_decay,
    max_epochs,
    batch_size,
    patience,
    random_state,
    device,
    opt_mode,
    perm_batch_size,
    accel_engine,
    batched_multi_fit_size,
    cache_namespace,
    prepared_job=None,
):
    cache_spec = _build_rnn_pair_lag_table_cache_metadata(
        job,
        lag_min=lag_min,
        lag_max=lag_max,
        test_frac=test_frac,
        n_perm=n_perm,
        hidden_size=hidden_size,
        num_layers=num_layers,
        rnn_type=rnn_type,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        random_state=random_state,
        device=device,
        opt_mode=opt_mode,
        perm_batch_size=perm_batch_size,
        accel_engine=accel_engine,
        batched_multi_fit_size=batched_multi_fit_size,
    )
    pair_df = cache_spec["pair_df"]
    permno_x = cache_spec["permno_x"]
    permno_y = cache_spec["permno_y"]
    feasible_max_lag = cache_spec["feasible_max_lag"]
    requested_accel_engine = cache_spec["requested_accel_engine"]
    metadata = cache_spec["metadata"]

    def _compute():
        rows = []
        if feasible_max_lag < int(lag_min):
            return pd.DataFrame(
                [_null_pair_lag_result(lag, max(len(pair_df) - int(lag), 0)) for lag in range(int(lag_min), int(lag_max) + 1)]
            )

        use_prepared = prepared_job is not None and resolve_neural_opt_mode(opt_mode) == "accelerated"
        pair_cache = None if use_prepared else _build_pair_lag_cache(pair_df, max_lag=feasible_max_lag)
        for lag in range(int(lag_min), int(lag_max) + 1):
            if lag > feasible_max_lag:
                rows.append(_null_pair_lag_result(lag, max(len(pair_df) - int(lag), 0)))
                continue
            if use_prepared:
                prepared_inputs = prepared_job["prepared_by_lag"].get(int(lag))
                lag_n_obs = int(prepared_job["n_obs_by_lag"].get(int(lag), max(len(pair_df) - int(lag), 0)))
                if prepared_inputs is None:
                    rows.append(_null_pair_lag_result(lag, lag_n_obs))
                    continue
                rows.append(
                    {
                        "lag": int(lag),
                        **_rnn_granger_pair_test_accelerated_from_prepared(
                            prepared_inputs,
                            lag_n_obs,
                            n_perm=n_perm,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            rnn_type=rnn_type,
                            dropout=dropout,
                            lr=lr,
                            weight_decay=weight_decay,
                            max_epochs=max_epochs,
                            batch_size=batch_size,
                            patience=patience,
                            random_state=random_state + lag,
                            device=device,
                            perm_batch_size=perm_batch_size,
                            accel_engine=requested_accel_engine,
                            batched_multi_fit_size=batched_multi_fit_size,
                        ),
                    }
                )
                continue
            rows.append(
                rnn_granger_pair_test(
                    pair_df,
                    lag=lag,
                    test_frac=test_frac,
                    n_perm=n_perm,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    rnn_type=rnn_type,
                    dropout=dropout,
                    lr=lr,
                    weight_decay=weight_decay,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    patience=patience,
                    random_state=random_state + lag,
                    device=device,
                    pair_cache=pair_cache,
                    opt_mode=opt_mode,
                    perm_batch_size=perm_batch_size,
                    accel_engine=requested_accel_engine,
                    batched_multi_fit_size=batched_multi_fit_size,
                )
            )
        return pd.DataFrame(rows)

    tbl = cache_result(
        namespace=cache_namespace,
        stage="pair_lag_tables",
        metadata=metadata,
        compute_fn=_compute,
        use_cache=bool(globals().get("CACHE_ENABLE", True)),
    )
    return permno_x, permno_y, pd.DataFrame(tbl)


def _prepare_rnn_pair_job_for_gpu(job, lag_min, lag_max, test_frac):
    pair_df = job["pair_df"]
    feasible_max_lag = min(int(lag_max), _max_feasible_pair_lag(len(pair_df), test_frac=test_frac))
    prepared_by_lag = {}
    n_obs_by_lag = {}
    if feasible_max_lag < int(lag_min):
        return {
            "prepared_by_lag": prepared_by_lag,
            "n_obs_by_lag": n_obs_by_lag,
            "feasible_max_lag": int(feasible_max_lag),
        }

    pair_cache = _build_pair_lag_cache(pair_df, max_lag=feasible_max_lag)
    for lag in range(int(lag_min), int(feasible_max_lag) + 1):
        mats = _build_rnn_sequences(pair_df, lag=lag, pair_cache=pair_cache)
        if mats is None:
            n_obs_by_lag[int(lag)] = 0
            prepared_by_lag[int(lag)] = None
            continue

        n_obs_by_lag[int(lag)] = int(len(mats["y"]))
        split = _split_rnn_data(mats["y"], mats["seq_r"], mats["seq_u"], test_frac=test_frac)
        if split is None:
            prepared_by_lag[int(lag)] = None
            continue
        prepared_by_lag[int(lag)] = _prepare_rnn_accelerated_inputs(split)

    return {
        "prepared_by_lag": prepared_by_lag,
        "n_obs_by_lag": n_obs_by_lag,
        "feasible_max_lag": int(feasible_max_lag),
    }


def _compute_rnn_pair_lag_tables_packet(
    packet_jobs,
    packet_prepared_jobs,
    *,
    lag_min,
    lag_max,
    test_frac,
    n_perm,
    hidden_size,
    num_layers,
    rnn_type,
    dropout,
    lr,
    weight_decay,
    max_epochs,
    batch_size,
    patience,
    random_state,
    device,
    opt_mode,
    perm_batch_size,
    accel_engine,
    batched_multi_fit_size,
    cache_namespace,
    pair_multi_fit_size,
):
    packet_jobs = list(packet_jobs)
    packet_prepared_jobs = list(packet_prepared_jobs)
    if len(packet_jobs) != len(packet_prepared_jobs):
        raise ValueError("packet_jobs and packet_prepared_jobs must have matching lengths.")

    use_cache = bool(globals().get("CACHE_ENABLE", True))
    force_cache = bool(globals().get("CACHE_FORCE_RECOMPUTE", False))
    packet_fit_size = resolve_rnn_pair_multi_fit_size(pair_multi_fit_size, device=device)
    results_by_pos = {}
    pending_entries = []
    stats = {
        "packets_total": 1,
        "packet_jobs_total": int(len(packet_jobs)),
        "packet_jobs_cache_hits": 0,
        "packet_jobs_cache_misses": 0,
        "packet_jobs_missing_prepared": 0,
        "lag_groups_total": 0,
        "lag_groups_multi_candidate": 0,
        "batched_chunks_total": 0,
        "batched_models_total": 0,
        "single_groups_total": 0,
        "max_batched_chunk_size": 0,
    }

    for pos, (job, prepared_job) in enumerate(zip(packet_jobs, packet_prepared_jobs)):
        if prepared_job is None:
            stats["packet_jobs_missing_prepared"] += 1
            results_by_pos[pos] = _compute_rnn_pair_lag_table(
                job,
                lag_min=lag_min,
                lag_max=lag_max,
                test_frac=test_frac,
                n_perm=n_perm,
                hidden_size=hidden_size,
                num_layers=num_layers,
                rnn_type=rnn_type,
                dropout=dropout,
                lr=lr,
                weight_decay=weight_decay,
                max_epochs=max_epochs,
                batch_size=batch_size,
                patience=patience,
                random_state=random_state,
                device=device,
                opt_mode=opt_mode,
                perm_batch_size=perm_batch_size,
                accel_engine=accel_engine,
                batched_multi_fit_size=batched_multi_fit_size,
                cache_namespace=cache_namespace,
                prepared_job=prepared_job,
            )
            continue

        cache_spec = _build_rnn_pair_lag_table_cache_metadata(
            job,
            lag_min=lag_min,
            lag_max=lag_max,
            test_frac=test_frac,
            n_perm=n_perm,
            hidden_size=hidden_size,
            num_layers=num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            batch_size=batch_size,
            patience=patience,
            random_state=random_state,
            device=device,
            opt_mode=opt_mode,
            perm_batch_size=perm_batch_size,
            accel_engine=accel_engine,
            batched_multi_fit_size=batched_multi_fit_size,
        )
        if use_cache and not force_cache:
            found, cached_tbl = load_cached_result(
                cache_namespace,
                "pair_lag_tables",
                cache_spec["metadata"],
            )
            if found:
                stats["packet_jobs_cache_hits"] += 1
                results_by_pos[pos] = (
                    cache_spec["permno_x"],
                    cache_spec["permno_y"],
                    pd.DataFrame(cached_tbl),
                )
                continue

        stats["packet_jobs_cache_misses"] += 1
        pending_entries.append(
            {
                "result_pos": int(pos),
                "job": job,
                "prepared_job": prepared_job,
                "cache_spec": cache_spec,
            }
        )

    if pending_entries:
        rows_by_pos = {entry["result_pos"]: [] for entry in pending_entries}
        for lag in range(int(lag_min), int(lag_max) + 1):
            compatible_groups = {}
            for entry in pending_entries:
                cache_spec = entry["cache_spec"]
                pair_df = cache_spec["pair_df"]
                feasible_max_lag = int(cache_spec["feasible_max_lag"])
                result_pos = int(entry["result_pos"])
                if lag > feasible_max_lag:
                    rows_by_pos[result_pos].append(_null_pair_lag_result(lag, max(len(pair_df) - int(lag), 0)))
                    continue

                prepared_inputs = entry["prepared_job"]["prepared_by_lag"].get(int(lag))
                lag_n_obs = int(entry["prepared_job"]["n_obs_by_lag"].get(int(lag), max(len(pair_df) - int(lag), 0)))
                if prepared_inputs is None:
                    rows_by_pos[result_pos].append(_null_pair_lag_result(lag, lag_n_obs))
                    continue

                execution_spec = _build_rnn_pair_test_execution_spec(
                    prepared_inputs,
                    lag_n_obs,
                    random_state=int(random_state) + int(lag),
                    n_perm=n_perm,
                )
                signature = _build_rnn_prepared_fit_signature(prepared_inputs)
                compatible_groups.setdefault(signature, []).append((result_pos, execution_spec))

            for grouped_specs in compatible_groups.values():
                stats["lag_groups_total"] += 1
                if len(grouped_specs) > 1 and int(packet_fit_size) > 1:
                    stats["lag_groups_multi_candidate"] += 1
                    for chunk in _chunk_sequence(grouped_specs, packet_fit_size):
                        chunk_size = int(len(chunk))
                        if chunk_size > 1:
                            stats["batched_chunks_total"] += 1
                            stats["batched_models_total"] += chunk_size
                            stats["max_batched_chunk_size"] = max(stats["max_batched_chunk_size"], chunk_size)
                        else:
                            stats["single_groups_total"] += 1
                        chunk_specs = [spec for _, spec in chunk]
                        chunk_results = _compute_rnn_pair_test_accelerated_packet(
                            chunk_specs,
                            n_perm=n_perm,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            rnn_type=rnn_type,
                            dropout=dropout,
                            lr=lr,
                            weight_decay=weight_decay,
                            max_epochs=max_epochs,
                            batch_size=batch_size,
                            patience=patience,
                            device=device,
                            perm_batch_size=perm_batch_size,
                            accel_engine=accel_engine,
                            batched_multi_fit_size=batched_multi_fit_size,
                        )
                        for (result_pos, _), result in zip(chunk, chunk_results):
                            rows_by_pos[int(result_pos)].append({"lag": int(lag), **result})
                else:
                    stats["single_groups_total"] += len(grouped_specs)
                    for result_pos, execution_spec in grouped_specs:
                        result = _rnn_granger_pair_test_accelerated_from_prepared(
                            execution_spec["prepared"],
                            execution_spec["n_obs"],
                            n_perm=n_perm,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            rnn_type=rnn_type,
                            dropout=dropout,
                            lr=lr,
                            weight_decay=weight_decay,
                            max_epochs=max_epochs,
                            batch_size=batch_size,
                            patience=patience,
                            random_state=execution_spec["random_state"],
                            device=device,
                            perm_batch_size=perm_batch_size,
                            accel_engine=accel_engine,
                            batched_multi_fit_size=batched_multi_fit_size,
                        )
                        rows_by_pos[int(result_pos)].append({"lag": int(lag), **result})

        for entry in pending_entries:
            result_pos = int(entry["result_pos"])
            cache_spec = entry["cache_spec"]
            tbl = pd.DataFrame(rows_by_pos[result_pos])
            write_cached_result(
                cache_namespace,
                "pair_lag_tables",
                cache_spec["metadata"],
                tbl,
                use_cache=use_cache,
            )
            results_by_pos[result_pos] = (
                cache_spec["permno_x"],
                cache_spec["permno_y"],
                pd.DataFrame(tbl),
            )

    return [results_by_pos[idx] for idx in range(len(packet_jobs))], stats

def build_rnn_granger_edges(
    df,
    universe_permnos,
    lag_min=2,
    lag_max=10,
    p_thresh=0.10,
    min_rel_gain=0.0,
    ret_col=RET_COL,
    test_frac=0.3,
    n_perm=49,
    hidden_size=32,
    num_layers=1,
    rnn_type="GRU",
    dropout=0.0,
    lr=1e-3,
    weight_decay=1e-5,
    max_epochs=60,
    batch_size=64,
    patience=8,
    random_state=42,
    device=None,
    opt_mode=None,
    pair_workers=None,
    perm_batch_size=None,
    accel_engine=None,
    batched_multi_fit_size=None,
    pair_shard_index=None,
    pair_shard_count=None,
    cache_namespace="rnn",
    pair_panel=None,
):
    device = resolve_runtime_torch_device_name(device)
    opt_mode_name = resolve_neural_opt_mode(opt_mode)
    perm_batch_size = resolve_neural_perm_batch_size(perm_batch_size)
    accel_engine_name = resolve_neural_accel_engine(accel_engine)
    batched_multi_fit_size = resolve_neural_batched_multi_fit_size(batched_multi_fit_size)
    if pair_shard_index is None and pair_shard_count is None:
        shard_index, shard_count = 0, 1
    else:
        shard_index, shard_count = resolve_neural_pair_shard(pair_shard_index, pair_shard_count)

    if pair_panel is None:
        if df is None:
            raise ValueError("df must be provided when pair_panel is not supplied.")
        pair_panel = load_cached_pair_return_panel(
            df,
            universe_permnos,
            ret_col=ret_col,
            cache_namespace="neural_shared_inputs",
            stage="pair_panels",
            extra_meta={"role": "rnn_builder"},
        )
    else:
        pair_panel = coerce_pair_return_panel(pair_panel, universe_permnos)

    pair_jobs = _build_ordered_pair_jobs(
        pair_panel,
        universe_permnos,
        pair_shard_index=shard_index,
        pair_shard_count=shard_count,
    )
    if not pair_jobs:
        return pd.DataFrame(columns=["X_permno", "Y_permno", "rnn_best_lag", "rnn_p", "rnn_rel_gain", "rnn_delta_mse", "rnn_n", "ngc_best_lag"]), {}

    worker_count = resolve_neural_pair_workers(backend="torch", device=device, workers=pair_workers)
    prep_worker_count = resolve_rnn_cpu_prep_workers(device=device)
    pair_multi_fit_size = resolve_rnn_pair_multi_fit_size(device=device)

    def _worker(job):
        return _compute_rnn_pair_lag_table(
            job,
            lag_min=lag_min,
            lag_max=lag_max,
            test_frac=test_frac,
            n_perm=n_perm,
            hidden_size=hidden_size,
            num_layers=num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            max_epochs=max_epochs,
            batch_size=batch_size,
            patience=patience,
            random_state=random_state,
            device=device,
            opt_mode=opt_mode_name,
            perm_batch_size=perm_batch_size,
            accel_engine=accel_engine_name,
            batched_multi_fit_size=batched_multi_fit_size,
            cache_namespace=cache_namespace,
        )

    use_cpu_prep_pipeline = (
        int(worker_count) == 1
        and int(prep_worker_count) > 0
        and str(device).strip().lower() in {"cuda", "mps"}
        and str(opt_mode_name).strip().lower() == "accelerated"
    )

    if use_cpu_prep_pipeline:
        def _prepare_job(job):
            return _prepare_rnn_pair_job_for_gpu(
                job,
                lag_min=lag_min,
                lag_max=lag_max,
                test_frac=test_frac,
            )

        def _compute_prepared(job, prepared_job):
            return _compute_rnn_pair_lag_table(
                job,
                lag_min=lag_min,
                lag_max=lag_max,
                test_frac=test_frac,
                n_perm=n_perm,
                hidden_size=hidden_size,
                num_layers=num_layers,
                rnn_type=rnn_type,
                dropout=dropout,
                lr=lr,
                weight_decay=weight_decay,
                max_epochs=max_epochs,
                batch_size=batch_size,
                patience=patience,
                random_state=random_state,
                device=device,
                opt_mode=opt_mode_name,
                perm_batch_size=perm_batch_size,
                accel_engine=accel_engine_name,
                batched_multi_fit_size=batched_multi_fit_size,
                cache_namespace=cache_namespace,
                prepared_job=prepared_job,
            )

        def _compute_prepared_packet(packet_jobs, packet_prepared_jobs):
            return _compute_rnn_pair_lag_tables_packet(
                packet_jobs,
                packet_prepared_jobs,
                lag_min=lag_min,
                lag_max=lag_max,
                test_frac=test_frac,
                n_perm=n_perm,
                hidden_size=hidden_size,
                num_layers=num_layers,
                rnn_type=rnn_type,
                dropout=dropout,
                lr=lr,
                weight_decay=weight_decay,
                max_epochs=max_epochs,
                batch_size=batch_size,
                patience=patience,
                random_state=random_state,
                device=device,
                opt_mode=opt_mode_name,
                perm_batch_size=perm_batch_size,
                accel_engine=accel_engine_name,
                batched_multi_fit_size=batched_multi_fit_size,
                cache_namespace=cache_namespace,
                pair_multi_fit_size=pair_multi_fit_size,
            )

        pair_results, prep_pipeline_stats = _run_rnn_pair_jobs_with_cpu_prep(
            pair_jobs,
            prepare_fn=_prepare_job,
            compute_fn=_compute_prepared,
            prep_workers=prep_worker_count,
            compute_packet_fn=_compute_prepared_packet,
            compute_packet_size=pair_multi_fit_size,
        )
    else:
        pair_results = _run_pair_jobs_parallel(pair_jobs, _worker, worker_count)
        prep_pipeline_stats = {}

    if prep_pipeline_stats:
        batched_chunks_total = int(prep_pipeline_stats.get("batched_chunks_total", 0))
        batched_models_total = int(prep_pipeline_stats.get("batched_models_total", 0))
        avg_batched_chunk = (batched_models_total / batched_chunks_total) if batched_chunks_total > 0 else 0.0
        print(
            "[rnn pair batching] "
            f"jobs={int(prep_pipeline_stats.get('packet_jobs_total', 0))} | "
            f"cache_hits={int(prep_pipeline_stats.get('packet_jobs_cache_hits', 0))} | "
            f"cache_misses={int(prep_pipeline_stats.get('packet_jobs_cache_misses', 0))} | "
            f"missing_prepared={int(prep_pipeline_stats.get('packet_jobs_missing_prepared', 0))} | "
            f"lag_groups={int(prep_pipeline_stats.get('lag_groups_total', 0))} | "
            f"multi_candidate_groups={int(prep_pipeline_stats.get('lag_groups_multi_candidate', 0))} | "
            f"batched_chunks={batched_chunks_total} | "
            f"batched_models={batched_models_total} | "
            f"avg_batched_chunk={avg_batched_chunk:.2f} | "
            f"max_batched_chunk={int(prep_pipeline_stats.get('max_batched_chunk_size', 0))} | "
            f"single_groups={int(prep_pipeline_stats.get('single_groups_total', 0))}",
            flush=True,
        )

    rows = []
    lag_tables = {}

    for permno_x, permno_y, tbl in pair_results:
        lag_tables[(int(permno_x), int(permno_y))] = tbl

        valid = tbl.dropna(subset=["p_value", "rel_gain", "delta_mse"])
        keep = valid[(valid["p_value"] <= p_thresh) & (valid["rel_gain"] >= min_rel_gain) & (valid["delta_mse"] > 0)]
        if keep.empty:
            continue

        best = keep.sort_values(["p_value", "rel_gain", "delta_mse"], ascending=[True, False, False]).iloc[0]

        rows.append(
            {
                "X_permno": int(permno_x),
                "Y_permno": int(permno_y),
                "rnn_best_lag": int(best["lag"]),
                "rnn_p": float(best["p_value"]),
                "rnn_rel_gain": float(best["rel_gain"]),
                "rnn_delta_mse": float(best["delta_mse"]),
                "rnn_n": int(best["n_obs"]),
                "ngc_best_lag": int(best["lag"]),
            }
        )

    return pd.DataFrame(rows), lag_tables


# %% [markdown]
# ## RNN Sanity Checks
# 

# %%
# RNN sanity: the true X -> Y direction should beat the reverse direction.
rnn_sanity_df = run_synthetic_rnn_sanity()
print("Synthetic RNN directionality sanity passed.")
display(rnn_sanity_df)


# %%
# RNN sanity: independent series should not repeatedly generate strong edges.
rnn_null_df = run_synthetic_rnn_null_sanity()
print("Synthetic RNN null sanity passed.")
display(rnn_null_df)


# %%
# RNN guardrail: short samples should return NaNs instead of misleading scores.
short_pair_rnn = _make_synthetic_causal_pair(T=40, sigma=0.10, lag=1, seed=5)
short_rnn = rnn_granger_pair_test(
    short_pair_rnn,
    lag=10,
    test_frac=0.3,
    n_perm=5,
    hidden_size=8,
    max_epochs=20,
    batch_size=16,
    patience=3,
    random_state=5,
)
assert np.isnan(short_rnn["p_value"]), "Short-sample RNN sanity should return NaNs when the split is invalid"
print("RNN guardrail sanity passed.")
display(pd.DataFrame([{**short_rnn}]))


# %% [markdown]
# ## Run All (RNN / One Cell)

# %%
# 1) Load and preprocess
print("[stage] starting raw preprocess", flush=True)
assert 0.0 < TRAIN_FRACTION < 1.0, "TRAIN_FRACTION must lie strictly between 0 and 1."
assert 0.0 <= SIGNAL_THRESHOLD_QUANTILE <= 1.0, "SIGNAL_THRESHOLD_QUANTILE must lie in [0, 1]."
assert EXECUTION_DELAY >= 0, "EXECUTION_DELAY must be nonnegative."

storage_smell_report = None
if RUN_STORAGE_SMELL_TEST:
    storage_smell_report = run_storage_smell_test(
        strict=STORAGE_SMELL_TEST_STRICT,
        verbose=True,
    )

clean_df = load_cached_preprocessed_crsp(
    DATA_PATH,
    data_format=DATA_FORMAT,
    column_map=DATA_COLUMN_MAP,
    sector_col=DATA_SECTOR_COL,
    sector_map_path=SECTOR_MAP_PATH,
    sector_map_key_col=SECTOR_MAP_KEY_COL,
    sector_map_value_col=SECTOR_MAP_VALUE_COL,
    required_cols=DATA_REQUIRED_COLUMNS,
    ret_col=RET_COL,
)
preprocessed_data_export_path = maybe_export_preprocessed_dataset(
    clean_df,
    PREPROCESSED_DATA_EXPORT_PATH,
    data_format=PREPROCESSED_DATA_EXPORT_FORMAT,
    export_enabled=EXPORT_PREPROCESSED_DATA,
    verbose=True,
)
identity_audit = build_security_identity_audit(clean_df)

clean_vol_df = add_cached_vol_estimators(clean_df, window=VOL_WINDOW)
print("clean_vol_df columns:", list(clean_vol_df.columns))
print("clean_vol_df index name:", clean_vol_df.index.name)
print(clean_vol_df.head())


print("Canonical ticker mode:", IDENTITY_CANONICAL_TICKER_MODE)
print("Identity audit summary:")
display(identity_audit["summary"])
if len(identity_audit["alias_changes"]):
    print("Ticker aliases applied:")
    display(identity_audit["alias_changes"])
if len(identity_audit["exclusion_hits"]):
    print("Security exclusions applied:")
    display(identity_audit["exclusion_hits"])

all_dates = np.sort(clean_df["date"].dropna().unique())
n_dates = len(all_dates)
assert n_dates >= 2, "Need at least two distinct dates to build a train/test split."

split_idx = int(np.floor(n_dates * TRAIN_FRACTION))
split_idx = min(max(split_idx, 1), n_dates - 1)

train_dates = all_dates[:split_idx]
test_dates = all_dates[split_idx:]

train_start = pd.Timestamp(train_dates[0])
train_end = pd.Timestamp(train_dates[-1])
test_start = pd.Timestamp(test_dates[0])
test_end = pd.Timestamp(test_dates[-1])

assert train_start <= train_end < test_start <= test_end, "Derived train/test windows must be ordered and non-overlapping."

train_df = clean_df[clean_df["date"].isin(train_dates)].copy()
test_df = clean_df[clean_df["date"].isin(test_dates)].copy()
train_vol_df = clean_vol_df[clean_vol_df["date"].isin(train_dates)].copy()
trade_input_df = clean_df[clean_df["date"] <= test_end].copy()


capm_factor_df = load_fama_french_factor_file(
    CAPM_FACTOR_PATH,
    date_col=CAPM_FACTOR_DATE_COL,
    market_excess_col=CAPM_FACTOR_MARKET_EXCESS_COL,
    rf_col=CAPM_FACTOR_RF_COL,
    values_in_percent=CAPM_FACTOR_VALUES_IN_PERCENT,
)
capm_factor_available = len(capm_factor_df) > 0

assert not train_df.empty and not test_df.empty, "Train/test split produced an empty sample."
assert train_df["date"].max() < test_df["date"].min(), "Train and test windows overlap."
print(f"[stage] finished raw preprocess | rows={len(clean_df)}", flush=True)

# 2) Build volatility features and select a fixed universe using train only
print("[Build vol features] starting", flush=True)

print("train_vol_df columns:", list(train_vol_df.columns))
print("train_vol_df index name:", train_vol_df.index.name)
print(train_vol_df.head())
print("PERMNO in columns?", "PERMNO" in train_vol_df.columns)
print("permno in columns?", "permno" in train_vol_df.columns)

vol_feats_train = build_vol_feature_matrix(train_vol_df, min_obs=MIN_VOL_OBS)
vol_feats_train, gmm_model, vol_scaler = gmm_cluster_vol(vol_feats_train, n_components=3)
vol_feats = vol_feats_train.copy()  # compatibility for exploratory cells

universe_df_train, universe_selection_audit = select_fixed_universe(
    train_df,
    vol_feats_train,
    universe_mode=UNIVERSE_MODE,
    target_cluster=TARGET_CLUSTER,
    max_assets=MAX_ASSETS,
    formation_window_days=FORMATION_WINDOW_DAYS,
    top_k_per_sector=UNIVERSE_TOP_K_PER_SECTOR,
    top_n=UNIVERSE_TOP_N,
    custom_permnos=UNIVERSE_CUSTOM_PERMNOS,
)
universe_permnos = universe_df_train["PERMNO"].astype(int).unique()
assert len(universe_permnos) >= 2, "Need at least two assets in the train-selected universe."

print("Split mode  : fraction")
print("Train share :", f"{TRAIN_FRACTION:.0%}")
print("Train window:", train_start.date(), "to", train_end.date())
print("Test window :", test_start.date(), "to", test_end.date())
print("Universe assets selected on train:", len(universe_permnos))
display(universe_selection_audit["summary"])
if len(universe_selection_audit["sector_counts"]):
    print("Selected-universe sector counts:")
    display(universe_selection_audit["sector_counts"])

print("Primary neural branch:", PRIMARY_NEURAL_BRANCH)
print("RNN trading signal mode:", RNN_TRADING_SIGNAL_MODE)
print("Signal threshold quantile:", SIGNAL_THRESHOLD_QUANTILE)
print("Execution delay:", EXECUTION_DELAY)
print("One-way trading cost (bps):", HALF_SPREAD_BPS + COMMISSION_BPS + SLIPPAGE_BPS)
print("CAPM factor rows:", len(capm_factor_df), "| loaded:", capm_factor_available)

print("[build vol features] finished ", flush=True)
# %% [markdown]
# ## Directed Neural Networks (Analysis View)

# %%


# --- NETWORK HELPERS: ANALYSIS-STYLE NEURAL VIEW ---
def build_network_node_metadata(vol_feats_df):
    required = {"PERMNO", "TICKER", "vol_cluster"}
    missing = required.difference(vol_feats_df.columns)
    if missing:
        raise KeyError(f"vol_feats_df is missing required columns: {sorted(missing)}")

    node_df = vol_feats_df.loc[:, ["PERMNO", "TICKER", "vol_cluster"]].copy()
    node_df["permno"] = node_df["PERMNO"].astype(int)
    node_df["ticker"] = node_df["TICKER"].astype(str)
    node_df["vol_cluster"] = node_df["vol_cluster"].fillna("unassigned").astype(str)

    node_df = (
        node_df.loc[:, ["permno", "ticker", "vol_cluster"]]
        .drop_duplicates(subset="permno")
        .sort_values("ticker")
        .reset_index(drop=True)
    )
    return node_df


def normalize_neural_edge_layer_for_network(edges_df,
                                            node_df,
                                            edge_layer="ngc",
                                            min_p_value=1e-12):
    layer_specs = {
        "ngc": {
            "label": "Neural Granger",
            "lag_col": "ngc_best_lag",
            "p_col": "ngc_p",
            "gain_col": "ngc_rel_gain",
            "delta_col": "ngc_delta_mse",
            "method": "ngc",
        },
        "rnn": {
            "label": "RNN Granger",
            "lag_col": "rnn_best_lag",
            "p_col": "rnn_p",
            "gain_col": "rnn_rel_gain",
            "delta_col": "rnn_delta_mse",
            "method": "rnn",
        },
    }
    if edge_layer not in layer_specs:
        raise ValueError(
            f"Unsupported edge_layer '{edge_layer}'. Add an adapter here before reusing the renderer."
        )

    spec = layer_specs[edge_layer]
    required = {"X_permno", "Y_permno", spec["lag_col"], spec["p_col"]}
    missing = required.difference(edges_df.columns)
    if missing:
        raise KeyError(f"edges_df is missing required {edge_layer} columns: {sorted(missing)}")

    edge_df = edges_df.copy()
    edge_df = edge_df.dropna(subset=["X_permno", "Y_permno", spec["lag_col"], spec["p_col"]]).copy()

    columns = [
        "source_permno",
        "target_permno",
        "source_ticker",
        "target_ticker",
        "source_cluster",
        "target_cluster",
        "lag",
        "p_value",
        "strength",
        "rel_gain",
        "delta_mse",
        "method",
        "edge_layer",
        "edge_label",
    ]
    if edge_df.empty:
        return pd.DataFrame(columns=columns)

    edge_df["source_permno"] = edge_df["X_permno"].astype(int)
    edge_df["target_permno"] = edge_df["Y_permno"].astype(int)
    edge_df["lag"] = edge_df[spec["lag_col"]].astype(int)
    edge_df["p_value"] = edge_df[spec["p_col"]].astype(float).clip(lower=min_p_value)
    edge_df["strength"] = -np.log10(edge_df["p_value"])
    edge_df["rel_gain"] = edge_df[spec["gain_col"]].astype(float) if spec["gain_col"] in edge_df.columns else np.nan
    edge_df["delta_mse"] = edge_df[spec["delta_col"]].astype(float) if spec["delta_col"] in edge_df.columns else np.nan
    edge_df["method"] = spec["method"]
    edge_df["edge_layer"] = edge_layer
    edge_df["edge_label"] = spec["label"]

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

    edge_df = edge_df.merge(source_meta, on="source_permno", how="left")
    edge_df = edge_df.merge(target_meta, on="target_permno", how="left")

    missing_sources = sorted(edge_df.loc[edge_df["source_ticker"].isna(), "source_permno"].unique().tolist())
    missing_targets = sorted(edge_df.loc[edge_df["target_ticker"].isna(), "target_permno"].unique().tolist())
    if missing_sources or missing_targets:
        raise ValueError(
            "Missing node metadata for source permnos "
            f"{missing_sources} and target permnos {missing_targets}."
        )

    edge_df = edge_df[columns].drop_duplicates(subset=["source_permno", "target_permno"])
    return edge_df.sort_values(["source_ticker", "target_ticker"]).reset_index(drop=True)


def build_directed_network(node_df, edge_df):
    graph = nx.DiGraph()
    for row in node_df.itertuples(index=False):
        graph.add_node(
            row.permno,
            ticker=row.ticker,
            vol_cluster=row.vol_cluster,
        )

    for row in edge_df.itertuples(index=False):
        graph.add_edge(
            row.source_permno,
            row.target_permno,
            lag=row.lag,
            p_value=row.p_value,
            strength=row.strength,
            rel_gain=row.rel_gain,
            delta_mse=row.delta_mse,
            method=row.method,
            edge_layer=row.edge_layer,
            edge_label=row.edge_label,
        )

    active_nodes = sorted(set(edge_df["source_permno"]).union(edge_df["target_permno"]))
    return graph.subgraph(active_nodes).copy()


def scale_edge_widths(strengths, min_width=1.2, max_width=6.0):
    values = np.asarray(list(strengths), dtype=float)
    if values.size == 0:
        return []

    finite = np.isfinite(values)
    if not finite.any():
        return [min_width] * len(values)

    values = values.copy()
    values[~finite] = np.nanmin(values[finite])
    lo = float(np.nanmin(values))
    hi = float(np.nanmax(values))
    if np.isclose(lo, hi):
        return [0.5 * (min_width + max_width)] * len(values)

    scaled = min_width + (values - lo) * (max_width - min_width) / (hi - lo)
    return scaled.tolist()


def summarize_directed_network(graph):
    columns = [
        "permno",
        "ticker",
        "vol_cluster",
        "out_degree",
        "in_degree",
        "total_degree",
        "out_strength",
        "in_strength",
    ]
    rows = []
    for node in graph.nodes():
        out_strength = sum(graph.edges[edge].get("strength", 0.0) for edge in graph.out_edges(node))
        in_strength = sum(graph.edges[edge].get("strength", 0.0) for edge in graph.in_edges(node))
        rows.append(
            {
                "permno": node,
                "ticker": graph.nodes[node].get("ticker", str(node)),
                "vol_cluster": graph.nodes[node].get("vol_cluster", "unassigned"),
                "out_degree": int(graph.out_degree(node)),
                "in_degree": int(graph.in_degree(node)),
                "total_degree": int(graph.degree(node)),
                "out_strength": float(out_strength),
                "in_strength": float(in_strength),
            }
        )

    if not rows:
        return pd.DataFrame(columns=columns)

    summary_df = pd.DataFrame(rows)
    return summary_df.sort_values(
        ["out_degree", "in_degree", "ticker"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def _style_professional_axis(ax,
                             title,
                             xlabel=None,
                             ylabel=None,
                             legend=False,
                             legend_title=None,
                             x_is_date=False,
                             grid_axis="y"):
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=11)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(alpha=0.22, linestyle="--", linewidth=0.8, axis=grid_axis)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if x_is_date:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
        formatter = mdates.ConciseDateFormatter(locator)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)
    if legend:
        ax.legend(title=legend_title, loc="best", frameon=True, facecolor="white")
    return ax


DISPLAY_LABEL_MAP = {
    "NGC_AfterCost": "Neural Granger (After Costs)",
    "NGC_BeforeCost": "Neural Granger (Before Costs)",
    "NGC_Markowitz_AfterCost": "Neural Granger Markowitz (After Costs)",
    "NGC_Markowitz_BeforeCost": "Neural Granger Markowitz (Before Costs)",
    "RNN_AfterCost": "RNN Granger (After Costs)",
    "RNN_BeforeCost": "RNN Granger (Before Costs)",
    "RNN_Markowitz_AfterCost": "RNN Granger Markowitz (After Costs)",
    "RNN_Markowitz_BeforeCost": "RNN Granger Markowitz (Before Costs)",
    "NGC_Delay1_AfterCost": "Neural Granger (After Costs, 1-Day Delay)",
    "NGC_Delay1_BeforeCost": "Neural Granger (Before Costs, 1-Day Delay)",
    "NGC_Delay1_Markowitz_AfterCost": "Neural Granger Markowitz (After Costs, 1-Day Delay)",
    "NGC_Delay1_Markowitz_BeforeCost": "Neural Granger Markowitz (Before Costs, 1-Day Delay)",
    "NGC_FollowerControlled_AfterCost": "Neural Granger (Follower-Controlled, After Costs)",
    "NGC_FollowerControlled_BeforeCost": "Neural Granger (Follower-Controlled, Before Costs)",
    "RNN_Delay1_AfterCost": "RNN Granger (After Costs, 1-Day Delay)",
    "RNN_Delay1_BeforeCost": "RNN Granger (Before Costs, 1-Day Delay)",
    "RNN_Delay1_Markowitz_AfterCost": "RNN Granger Markowitz (After Costs, 1-Day Delay)",
    "RNN_Delay1_Markowitz_BeforeCost": "RNN Granger Markowitz (Before Costs, 1-Day Delay)",
    "RNN_FollowerControlled_AfterCost": "RNN Granger (Follower-Controlled, After Costs)",
    "RNN_FollowerControlled_BeforeCost": "RNN Granger (Follower-Controlled, Before Costs)",
    "LaggedCorr_AfterCost": "Lagged Cross-Correlation (After Costs)",
    "LaggedCorr_BeforeCost": "Lagged Cross-Correlation (Before Costs)",
    "ReverseEdge_AfterCost": "Reversed Direction (After Costs)",
    "ReverseEdge_BeforeCost": "Reversed Direction (Before Costs)",
    "RandomPairs_AfterCost_Mean": "Random Pairs (Average After Costs)",
    "RandomPairs_BeforeCost_Mean": "Random Pairs (Average Before Costs)",
    "BuyHold_Followers": "Follower Buy-and-Hold",
    "BuyHold_EqualWeight_Universe_Rebalanced": "Equal-Weight Universe (Rebalanced)",
    "BuyHold_EqualWeight_Universe_Static": "Equal-Weight Universe (Buy-and-Hold)",
    "BuyHold_VolClusterMatched": "Volatility-Cluster-Matched Benchmark",
    "Markowitz_AfterCost": "Markowitz Portfolio (After Costs)",
    "Markowitz_BeforeCost": "Markowitz Portfolio (Before Costs)",
}


def format_display_label(label) -> str:
    label = str(label)
    if label in DISPLAY_LABEL_MAP:
        return DISPLAY_LABEL_MAP[label]
    return label.replace("_", " ")


def plot_cumulative_return_comparison(series_map,
                                      include_labels,
                                      title,
                                      ylabel="Cumulative Growth of $1",
                                      xlabel="Date",
                                      legend_title="Series",
                                      figsize=(14, 6)):
    include_set = list(include_labels)
    fig, ax = plt.subplots(figsize=figsize)
    plotted = False
    for label in include_set:
        series = series_map.get(label)
        if series is None or len(series) == 0:
            continue
        wealth = (1.0 + pd.Series(series, dtype=float)).cumprod()
        ax.plot(wealth.index, wealth.values, linewidth=2.0, label=format_display_label(label))
        plotted = True
    if not plotted:
        print("No cumulative return series available for plotting.")
        return None, None
    _style_professional_axis(
        ax,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        legend=True,
        legend_title=legend_title,
        x_is_date=True,
        grid_axis="both",
    )
    fig.tight_layout()
    return fig, ax


def plot_analysis_network(graph,
                          title="Train-Sample Neural Causal Network",
                          cluster_colors=None,
                          layout_seed=42,
                          figsize=(14, 10)):
    if graph.number_of_edges() == 0:
        print("No edges available for network plotting.")
        return None, None

    if cluster_colors is None:
        cluster_colors = {
            "low": "#4C78A8",
            "medium": "#F2B701",
            "high": "#E45756",
            "unassigned": "#9D9D9D",
        }

    node_count = max(graph.number_of_nodes(), 1)
    layout_k = 1.4 / np.sqrt(node_count)
    pos = nx.spring_layout(graph, seed=layout_seed, k=layout_k)

    node_order = list(graph.nodes())
    node_colors = [
        cluster_colors.get(graph.nodes[node].get("vol_cluster", "unassigned"), cluster_colors["unassigned"])
        for node in node_order
    ]
    node_sizes = [850 + 70 * graph.degree(node) for node in node_order]

    edge_order = list(graph.edges())
    edge_strengths = [graph.edges[edge].get("strength", 1.0) for edge in edge_order]
    edge_widths = scale_edge_widths(edge_strengths)

    fig, ax = plt.subplots(figsize=figsize)

    nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=node_order,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="#2F2F2F",
        linewidths=1.0,
        alpha=0.96,
        ax=ax,
    )

    nx.draw_networkx_edges(
        graph,
        pos,
        edgelist=edge_order,
        width=edge_widths,
        edge_color="#5B6574",
        alpha=0.78,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=18,
        connectionstyle="arc3,rad=0.10",
        min_source_margin=14,
        min_target_margin=16,
        ax=ax,
    )

    labels = {node: graph.nodes[node].get("ticker", str(node)) for node in node_order}
    nx.draw_networkx_labels(
        graph,
        pos,
        labels=labels,
        font_size=9,
        font_weight="bold",
        font_color="#111111",
        ax=ax,
    )

    present_clusters = sorted({graph.nodes[node].get("vol_cluster", "unassigned") for node in node_order})
    legend_handles = [
        mpatches.Patch(
            color=cluster_colors.get(cluster, cluster_colors["unassigned"]),
            label=f"{cluster.title()} volatility",
        )
        for cluster in present_clusters
    ]
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            title="Volatility Cluster",
            loc="upper left",
            frameon=True,
            facecolor="white",
        )

    ax.set_title(title, fontsize=15, fontweight="bold", pad=16)
    ax.text(
        0.01,
        0.01,
        "Directed network view | Arrow direction = leader to follower | Edge width = statistical significance (-log10 p-value)",
        transform=ax.transAxes,
        fontsize=9,
        color="#444444",
        ha="left",
        va="bottom",
    )
    ax.axis("off")
    fig.tight_layout()
    return fig, ax


def render_neural_edge_network(edges_df,
                               node_df,
                               edge_layer,
                               title):
    edge_df = normalize_neural_edge_layer_for_network(
        edges_df,
        node_df,
        edge_layer=edge_layer,
    )
    graph = build_directed_network(node_df, edge_df)

    expected_nodes = set(edge_df["source_permno"]).union(edge_df["target_permno"])
    assert graph.number_of_edges() == len(edge_df),         "Graph edge count does not match the normalized edge table."
    assert set(graph.nodes()) == expected_nodes,         "Graph nodes do not match the active PERMNOs implied by the normalized edge table."

    _ = plot_analysis_network(graph, title=title)

    summary_df = summarize_directed_network(graph)
    overview_df = pd.DataFrame(
        [
            {
                "edge_layer": edge_layer,
                "n_nodes": graph.number_of_nodes(),
                "n_edges": graph.number_of_edges(),
                "density": float(nx.density(graph)) if graph.number_of_nodes() > 1 else 0.0,
                "avg_out_degree": float(np.mean([deg for _, deg in graph.out_degree()])) if graph.number_of_nodes() else 0.0,
                "avg_in_degree": float(np.mean([deg for _, deg in graph.in_degree()])) if graph.number_of_nodes() else 0.0,
            }
        ]
    )

    display(overview_df)
    label = edge_df["edge_label"].iloc[0] if len(edge_df) else edge_layer.upper()

    print(f"Top transmitters ({label}, by out-degree):")
    display(
        summary_df.sort_values(
            ["out_degree", "out_strength", "ticker"],
            ascending=[False, False, True],
        ).head(10)
    )

    print(f"Top receivers ({label}, by in-degree):")
    display(
        summary_df.sort_values(
            ["in_degree", "in_strength", "ticker"],
            ascending=[False, False, True],
        ).head(10)
    )

    return graph, edge_df, summary_df


# %% [markdown]
# ### Dynamic RNN Granger Network (Rolling Analysis View)
# 

# %%
# --- DYNAMIC NEURAL HELPERS: ROLLING ANALYSIS VIEW ---
def get_dynamic_neural_layer_spec(edge_layer):
    specs = {
        "ngc": {
            "label": "Neural Granger",
            "n_col": "ngc_n",
        },
        "rnn": {
            "label": "RNN Granger",
            "n_col": "rnn_n",
        },
    }
    if edge_layer not in specs:
        raise ValueError(f"Unsupported edge_layer '{edge_layer}'.")
    return specs[edge_layer]


def build_rolling_windows_from_dates(dates,
                                     window_length=252,
                                     step_size=21,
                                     ensure_last=True):
    if int(window_length) <= 1:
        raise ValueError("window_length must be greater than 1.")
    if int(step_size) <= 0:
        raise ValueError("step_size must be positive.")

    date_series = pd.Series(pd.to_datetime(pd.Index(dates))).dropna().sort_values().drop_duplicates().reset_index(drop=True)
    if len(date_series) < int(window_length):
        raise ValueError(
            f"Need at least {int(window_length)} dates to build rolling windows; found {len(date_series)}."
        )

    max_start = len(date_series) - int(window_length)
    start_idx = list(range(0, max_start + 1, int(step_size)))
    if ensure_last and start_idx[-1] != max_start:
        start_idx.append(max_start)
    start_idx = sorted(set(start_idx))

    rows = []
    for window_id, start in enumerate(start_idx):
        window_dates = date_series.iloc[start:start + int(window_length)]
        rows.append(
            {
                "window_id": int(window_id),
                "window_start": pd.Timestamp(window_dates.iloc[0]),
                "window_end": pd.Timestamp(window_dates.iloc[-1]),
                "snapshot_date": pd.Timestamp(window_dates.iloc[-1]),
                "window_length": int(window_length),
                "step_size": int(step_size),
            }
        )

    return pd.DataFrame(rows)



def _load_dynamic_base_pair_panel(panel_df,
                                  universe_permnos,
                                  ret_col=RET_COL,
                                  cache_namespace="neural_dynamic_inputs"):
    asset_ids = sorted(map(int, pd.Index(universe_permnos).astype(int).tolist()))
    date_index = pd.Index(pd.to_datetime(panel_df["date"], errors="coerce")).dropna().sort_values()
    metadata = {
        "ret_col": str(ret_col),
        "asset_ids": asset_ids,
        "source_n_rows": int(len(panel_df)),
        "source_n_dates": int(date_index.nunique()),
        "dataset_start": str(pd.Timestamp(date_index.min()).date()) if len(date_index) else "",
        "dataset_end": str(pd.Timestamp(date_index.max()).date()) if len(date_index) else "",
    }

    def _compute():
        return build_pair_return_panel(panel_df, universe_permnos, ret_col=ret_col)

    panel = cache_result(
        namespace=cache_namespace,
        stage="full_pair_panels",
        metadata=metadata,
        compute_fn=_compute,
        use_cache=bool(globals().get("CACHE_ENABLE", True)),
    )
    return coerce_pair_return_panel(panel, universe_permnos)


def _load_dynamic_window_pair_panel(full_pair_panel,
                                    universe_permnos,
                                    window_row,
                                    ret_col=RET_COL,
                                    cache_namespace="neural_dynamic_inputs"):
    asset_ids = sorted(map(int, pd.Index(universe_permnos).astype(int).tolist()))
    pair_panel = coerce_pair_return_panel(full_pair_panel, universe_permnos)
    full_index = pd.Index(pd.to_datetime(pair_panel.index, errors="coerce")).dropna().sort_values()
    metadata = {
        "ret_col": str(ret_col),
        "asset_ids": asset_ids,
        "full_panel_start": str(pd.Timestamp(full_index.min()).date()) if len(full_index) else "",
        "full_panel_end": str(pd.Timestamp(full_index.max()).date()) if len(full_index) else "",
        "full_panel_n_dates": int(len(full_index)),
        "window_id": int(window_row.window_id),
        "window_start": str(pd.Timestamp(window_row.window_start).date()),
        "window_end": str(pd.Timestamp(window_row.window_end).date()),
        "snapshot_date": str(pd.Timestamp(window_row.snapshot_date).date()),
    }

    def _compute():
        return slice_pair_return_panel(
            pair_panel,
            universe_permnos,
            window_start=window_row.window_start,
            window_end=window_row.window_end,
        )

    panel = cache_result(
        namespace=cache_namespace,
        stage="window_pair_panels",
        metadata=metadata,
        compute_fn=_compute,
        use_cache=bool(globals().get("CACHE_ENABLE", True)),
    )
    return coerce_pair_return_panel(panel, universe_permnos)


def build_dynamic_neural_edge_table(df,
                                    universe_permnos,
                                    node_df,
                                    edge_layer,
                                    edge_builder,
                                    edge_builder_kwargs=None,
                                    window_length=252,
                                    step_size=21,
                                    ensure_last=True,
                                    cache_namespace=None,
                                    window_id_start=None,
                                    window_id_end=None):
    print("Build Drynamic Neural Edge Started", flush=True)
    panel_df = df[df["PERMNO"].isin(universe_permnos)].copy()
    if panel_df.empty:
        raise ValueError("No rows available for the requested fixed-universe panel.")

    edge_builder_kwargs = {} if edge_builder_kwargs is None else dict(edge_builder_kwargs)
    shard_index, shard_count = resolve_neural_pair_shard(
        edge_builder_kwargs.get("pair_shard_index"),
        edge_builder_kwargs.get("pair_shard_count"),
    )
    edge_builder_kwargs.setdefault("pair_shard_index", shard_index)
    edge_builder_kwargs.setdefault("pair_shard_count", shard_count)
    ret_col = edge_builder_kwargs.get("ret_col", RET_COL)
    shared_input_namespace = "neural_dynamic_inputs"
    full_pair_panel = _load_dynamic_base_pair_panel(
        panel_df,
        universe_permnos,
        ret_col=ret_col,
        cache_namespace=shared_input_namespace,
    )
    if full_pair_panel.empty:
        raise ValueError("No rows available for the requested fixed-universe panel.")

    rolling_windows = build_rolling_windows_from_dates(
        full_pair_panel.index,
        window_length=window_length,
        step_size=step_size,
        ensure_last=ensure_last,
    )

    window_id_start, window_id_end = resolve_neural_window_id_range(window_id_start, window_id_end)
    if window_id_start is not None:
        rolling_windows = rolling_windows.loc[rolling_windows["window_id"] >= int(window_id_start)].copy()
    if window_id_end is not None:
        rolling_windows = rolling_windows.loc[rolling_windows["window_id"] <= int(window_id_end)].copy()
    rolling_windows = rolling_windows.reset_index(drop=True)

    spec = get_dynamic_neural_layer_spec(edge_layer)
    cache_namespace = edge_layer if cache_namespace is None else cache_namespace
    builder_meta = dict(edge_builder_kwargs)
    builder_meta.setdefault("opt_mode", resolve_neural_opt_mode())
    builder_meta.setdefault("accel_engine", resolve_neural_accel_engine())
    builder_meta.setdefault(
        "pair_workers",
        resolve_neural_pair_workers(
            backend=edge_builder_kwargs.get("backend"),
            device=edge_builder_kwargs.get("device"),
        ),
    )
    builder_meta.setdefault("perm_batch_size", resolve_neural_perm_batch_size())
    builder_meta.setdefault("amp_mode", resolve_neural_amp_mode())
    builder_meta.setdefault("amp_dtype", resolve_neural_amp_dtype_name())
    builder_meta.setdefault("tf32_mode", resolve_neural_tf32_mode())
    builder_meta.setdefault("batched_multi_fit_size", resolve_neural_batched_multi_fit_size())
    edge_columns = [
        "window_id",
        "window_start",
        "window_end",
        "snapshot_date",
        "window_length",
        "step_size",
        "source_permno",
        "target_permno",
        "source_ticker",
        "target_ticker",
        "source_cluster",
        "target_cluster",
        "lag",
        "p_value",
        "strength",
        "rel_gain",
        "delta_mse",
        "n_obs",
        "method",
        "edge_layer",
        "edge_label",
    ]

    full_index = pd.Index(pd.to_datetime(full_pair_panel.index, errors="coerce")).dropna().sort_values()
    base_cache_meta = {
        "edge_layer": edge_layer,
        "dataset_start": str(pd.Timestamp(full_index.min()).date()) if len(full_index) else "",
        "dataset_end": str(pd.Timestamp(full_index.max()).date()) if len(full_index) else "",
        "identity_rules": get_security_identity_cache_metadata(),
        "asset_ids": sorted(map(int, pd.Index(universe_permnos).astype(int).tolist())),
        "window_length": int(window_length),
        "step_size": int(step_size),
        "ensure_last": bool(ensure_last),
        "builder_kwargs": _cache_jsonable(builder_meta),
    }
    use_window_cache = bool(globals().get("CACHE_ENABLE", True)) and bool(globals().get("CACHE_DYNAMIC_WINDOW_LEVEL", True))

    def _load_window_pair_panel_for_row(window_row):
        return _load_dynamic_window_pair_panel(
            full_pair_panel,
            universe_permnos,
            window_row,
            ret_col=ret_col,
            cache_namespace=shared_input_namespace,
        )

    window_rows = list(rolling_windows.itertuples(index=False))
    edge_frames = []
    prefetch_executor = ThreadPoolExecutor(max_workers=1) if len(window_rows) > 1 else None
    prefetched_future = None
    prefetched_window_id = None

    try:
        for idx, window in enumerate(window_rows):
            if prefetched_future is not None and prefetched_window_id == int(window.window_id):
                window_pair_panel = prefetched_future.result()
                prefetched_future = None
                prefetched_window_id = None
            else:
                window_pair_panel = _load_window_pair_panel_for_row(window)

            if prefetch_executor is not None and idx + 1 < len(window_rows):
                next_window = window_rows[idx + 1]
                prefetched_window_id = int(next_window.window_id)
                prefetched_future = prefetch_executor.submit(_load_window_pair_panel_for_row, next_window)

            window_meta = {
                **base_cache_meta,
                "window_id": int(window.window_id),
                "window_start": str(pd.Timestamp(window.window_start).date()),
                "window_end": str(pd.Timestamp(window.window_end).date()),
                "snapshot_date": str(pd.Timestamp(window.snapshot_date).date()),
            }

            def _compute_window_edges(window_row=window, current_window_pair_panel=window_pair_panel):
                if current_window_pair_panel is None or len(current_window_pair_panel) == 0:
                    return pd.DataFrame(columns=edge_columns)

                builder_call_kwargs = dict(edge_builder_kwargs)
                builder_call_kwargs["pair_panel"] = current_window_pair_panel
                raw_result = edge_builder(None, universe_permnos, **builder_call_kwargs)
                raw_edges = raw_result[0] if isinstance(raw_result, tuple) else raw_result
                if raw_edges is None or len(raw_edges) == 0:
                    return pd.DataFrame(columns=edge_columns)

                edge_df = normalize_neural_edge_layer_for_network(raw_edges, node_df, edge_layer=edge_layer)
                n_col = spec["n_col"]
                if n_col in raw_edges.columns:
                    edge_df = edge_df.merge(
                        raw_edges.loc[:, ["X_permno", "Y_permno", n_col]].rename(
                            columns={
                                "X_permno": "source_permno",
                                "Y_permno": "target_permno",
                                n_col: "n_obs",
                            }
                        ),
                        on=["source_permno", "target_permno"],
                        how="left",
                    )
                else:
                    edge_df["n_obs"] = np.nan

                edge_df["window_id"] = int(window_row.window_id)
                edge_df["window_start"] = pd.Timestamp(window_row.window_start)
                edge_df["window_end"] = pd.Timestamp(window_row.window_end)
                edge_df["snapshot_date"] = pd.Timestamp(window_row.snapshot_date)
                edge_df["window_length"] = int(window_row.window_length)
                edge_df["step_size"] = int(window_row.step_size)
                return edge_df.loc[:, edge_columns]

            edge_df = cache_result(
                namespace=cache_namespace,
                stage="dynamic_window_edges",
                metadata=window_meta,
                compute_fn=_compute_window_edges,
                use_cache=use_window_cache,
            )
            if edge_df is None or len(edge_df) == 0:
                continue
            edge_frames.append(pd.DataFrame(edge_df).loc[:, edge_columns])
    finally:
        if prefetch_executor is not None:
            prefetch_executor.shutdown(wait=True)

    if edge_frames:
        edges_dynamic = (
            pd.concat(edge_frames, axis=0, ignore_index=True)
            .sort_values(["window_id", "source_ticker", "target_ticker"])
            .reset_index(drop=True)
        )
    else:
        edges_dynamic = pd.DataFrame(columns=edge_columns)

    return rolling_windows, edges_dynamic

def build_dynamic_node_tables(rolling_windows, node_df, edges_dynamic):
    node_columns = [
        "window_id",
        "window_start",
        "window_end",
        "snapshot_date",
        "permno",
        "ticker",
        "vol_cluster",
        "is_active",
    ]
    metric_columns = node_columns + [
        "out_degree",
        "in_degree",
        "total_degree",
        "out_strength",
        "in_strength",
    ]

    node_frames = []
    metric_frames = []
    for window in rolling_windows.itertuples(index=False):
        edge_slice = edges_dynamic[edges_dynamic["window_id"] == int(window.window_id)].copy()
        active_nodes = set(edge_slice["source_permno"].tolist()).union(edge_slice["target_permno"].tolist())

        base = node_df.copy()
        base["window_id"] = int(window.window_id)
        base["window_start"] = pd.Timestamp(window.window_start)
        base["window_end"] = pd.Timestamp(window.window_end)
        base["snapshot_date"] = pd.Timestamp(window.snapshot_date)
        base["is_active"] = base["permno"].isin(active_nodes)

        out_degree = edge_slice.groupby("source_permno").size() if len(edge_slice) else pd.Series(dtype=float)
        in_degree = edge_slice.groupby("target_permno").size() if len(edge_slice) else pd.Series(dtype=float)
        out_strength = edge_slice.groupby("source_permno")["strength"].sum() if len(edge_slice) else pd.Series(dtype=float)
        in_strength = edge_slice.groupby("target_permno")["strength"].sum() if len(edge_slice) else pd.Series(dtype=float)

        base["out_degree"] = base["permno"].map(out_degree).fillna(0).astype(int)
        base["in_degree"] = base["permno"].map(in_degree).fillna(0).astype(int)
        base["total_degree"] = base["out_degree"] + base["in_degree"]
        base["out_strength"] = base["permno"].map(out_strength).fillna(0.0).astype(float)
        base["in_strength"] = base["permno"].map(in_strength).fillna(0.0).astype(float)

        node_frames.append(base.loc[:, node_columns])
        metric_frames.append(base.loc[:, metric_columns])

    if node_frames:
        nodes_dynamic = pd.concat(node_frames, axis=0, ignore_index=True)
        node_metrics_dynamic = pd.concat(metric_frames, axis=0, ignore_index=True)
    else:
        nodes_dynamic = pd.DataFrame(columns=node_columns)
        node_metrics_dynamic = pd.DataFrame(columns=metric_columns)

    return nodes_dynamic, node_metrics_dynamic


def build_dynamic_snapshot_metrics(rolling_windows,
                                   node_df,
                                   node_metrics_df,
                                   edges_dynamic):
    fixed_node_count = int(len(node_df))
    fixed_possible_edges = fixed_node_count * max(fixed_node_count - 1, 0)

    rows = []
    for window in rolling_windows.itertuples(index=False):
        node_slice = node_metrics_df[node_metrics_df["window_id"] == int(window.window_id)].copy()
        edge_slice = edges_dynamic[edges_dynamic["window_id"] == int(window.window_id)].copy()

        active_node_count = int(node_slice["is_active"].sum()) if len(node_slice) else 0
        active_possible_edges = active_node_count * max(active_node_count - 1, 0)
        n_edges = int(len(edge_slice))

        if len(node_slice):
            top_transmitter = node_slice.sort_values(
                ["out_degree", "out_strength", "ticker"],
                ascending=[False, False, True],
            ).iloc[0]
            top_receiver = node_slice.sort_values(
                ["in_degree", "in_strength", "ticker"],
                ascending=[False, False, True],
            ).iloc[0]
        else:
            top_transmitter = {"ticker": None, "out_degree": 0}
            top_receiver = {"ticker": None, "in_degree": 0}

        rows.append(
            {
                "window_id": int(window.window_id),
                "window_start": pd.Timestamp(window.window_start),
                "window_end": pd.Timestamp(window.window_end),
                "snapshot_date": pd.Timestamp(window.snapshot_date),
                "window_length": int(window.window_length),
                "step_size": int(window.step_size),
                "n_nodes_fixed": fixed_node_count,
                "n_nodes_active": active_node_count,
                "n_edges": n_edges,
                "density_fixed": (n_edges / fixed_possible_edges) if fixed_possible_edges > 0 else 0.0,
                "density_active": (n_edges / active_possible_edges) if active_possible_edges > 0 else 0.0,
                "active_node_share": (active_node_count / fixed_node_count) if fixed_node_count > 0 else 0.0,
                "top_transmitter": top_transmitter["ticker"],
                "top_transmitter_out_degree": int(top_transmitter["out_degree"]),
                "top_receiver": top_receiver["ticker"],
                "top_receiver_in_degree": int(top_receiver["in_degree"]),
            }
        )

    return pd.DataFrame(rows)


def compute_snapshot_overlap(rolling_windows, edges_dynamic):
    edge_sets = {}
    for window_id in rolling_windows["window_id"].astype(int).tolist():
        edge_slice = edges_dynamic[edges_dynamic["window_id"] == window_id]
        edge_sets[window_id] = set(
            map(tuple, edge_slice.loc[:, ["source_permno", "target_permno"]].drop_duplicates().to_numpy())
        ) if len(edge_slice) else set()

    rows = []
    previous_set = None
    previous_snapshot_date = None
    for window in rolling_windows.itertuples(index=False):
        current_set = edge_sets.get(int(window.window_id), set())
        if previous_set is None:
            jaccard = np.nan
            entered_edges = len(current_set)
            exited_edges = np.nan
        else:
            union = previous_set.union(current_set)
            jaccard = (len(previous_set.intersection(current_set)) / len(union)) if len(union) else np.nan
            entered_edges = len(current_set.difference(previous_set))
            exited_edges = len(previous_set.difference(current_set))

        rows.append(
            {
                "window_id": int(window.window_id),
                "snapshot_date": pd.Timestamp(window.snapshot_date),
                "previous_snapshot_date": pd.Timestamp(previous_snapshot_date) if previous_snapshot_date is not None else pd.NaT,
                "jaccard_to_previous": jaccard,
                "entered_edges": entered_edges,
                "exited_edges": exited_edges,
            }
        )
        previous_set = current_set
        previous_snapshot_date = pd.Timestamp(window.snapshot_date)

    return pd.DataFrame(rows)


def compute_edge_persistence(edges_dynamic, total_snapshots):
    columns = [
        "source_permno",
        "target_permno",
        "source_ticker",
        "target_ticker",
        "n_snapshots_present",
        "appearance_ratio",
        "first_snapshot",
        "last_snapshot",
        "max_consecutive_snapshots",
    ]
    if edges_dynamic.empty:
        return pd.DataFrame(columns=columns)

    edge_view = (
        edges_dynamic.loc[:, [
            "window_id",
            "snapshot_date",
            "source_permno",
            "target_permno",
            "source_ticker",
            "target_ticker",
        ]]
        .drop_duplicates()
        .sort_values(["source_ticker", "target_ticker", "window_id"])
    )

    rows = []
    for _, group in edge_view.groupby(["source_permno", "target_permno", "source_ticker", "target_ticker"], sort=False):
        group = group.sort_values("window_id")
        window_ids = group["window_id"].astype(int).tolist()

        max_run = 0
        current_run = 0
        previous_id = None
        for window_id in window_ids:
            if previous_id is None or (window_id - previous_id) == 1:
                current_run += 1
            else:
                max_run = max(max_run, current_run)
                current_run = 1
            previous_id = window_id
        max_run = max(max_run, current_run)

        rows.append(
            {
                "source_permno": int(group["source_permno"].iloc[0]),
                "target_permno": int(group["target_permno"].iloc[0]),
                "source_ticker": group["source_ticker"].iloc[0],
                "target_ticker": group["target_ticker"].iloc[0],
                "n_snapshots_present": int(len(group)),
                "appearance_ratio": float(len(group) / total_snapshots) if total_snapshots > 0 else np.nan,
                "first_snapshot": pd.Timestamp(group["snapshot_date"].iloc[0]),
                "last_snapshot": pd.Timestamp(group["snapshot_date"].iloc[-1]),
                "max_consecutive_snapshots": int(max_run),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(["n_snapshots_present", "max_consecutive_snapshots", "source_ticker", "target_ticker"], ascending=[False, False, True, True])
        .reset_index(drop=True)
    )


def select_dynamic_neural_snapshots(snapshot_metrics_df):
    columns = ["selection_label"] + snapshot_metrics_df.columns.tolist()
    if snapshot_metrics_df.empty:
        return pd.DataFrame(columns=columns)

    metrics = snapshot_metrics_df.sort_values("snapshot_date").reset_index(drop=True)
    used_window_ids = set()
    rows = []

    def _add_pick(selection_label, candidate_window_ids):
        for candidate in candidate_window_ids:
            window_id = int(candidate)
            if window_id in used_window_ids:
                continue
            row = metrics.loc[metrics["window_id"] == window_id].iloc[0].to_dict()
            row["selection_label"] = selection_label
            rows.append(row)
            used_window_ids.add(window_id)
            return

    _add_pick("earliest", [metrics.iloc[0]["window_id"]])
    _add_pick("middle", [metrics.iloc[len(metrics) // 2]["window_id"]])
    _add_pick("latest", [metrics.iloc[-1]["window_id"]])
    _add_pick(
        "densest",
        metrics.sort_values(["density_fixed", "n_edges", "snapshot_date"], ascending=[False, False, True])["window_id"].tolist(),
    )
    overlap_candidates = metrics.dropna(subset=["jaccard_to_previous"])
    _add_pick(
        "lowest_overlap",
        overlap_candidates.sort_values(["jaccard_to_previous", "snapshot_date"], ascending=[True, True])["window_id"].tolist(),
    )

    return pd.DataFrame(rows).sort_values("snapshot_date").reset_index(drop=True)


def plot_dynamic_neural_summary(snapshot_metrics_df,
                                node_metrics_df,
                                label,
                                top_n=5):
    if snapshot_metrics_df.empty:
        print(f"No dynamic {label} snapshot metrics available for plotting.")
        return None

    metrics = snapshot_metrics_df.sort_values("snapshot_date").copy()
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

    axes[0].plot(metrics["snapshot_date"], metrics["n_edges"], marker="o", linewidth=1.8, color="#5B6574", label="Directed edges")
    _style_professional_axis(
        axes[0],
        title=f"Dynamic {label} Network: Directed Edge Count",
        ylabel="Number of Directed Edges",
        legend=True,
        x_is_date=True,
    )

    axes[1].plot(metrics["snapshot_date"], metrics["density_fixed"], marker="o", linewidth=1.8, color="#E45756", label="Network density")
    _style_professional_axis(
        axes[1],
        title=f"Dynamic {label} Network: Density Over Time",
        ylabel="Network Density",
        legend=True,
        x_is_date=True,
    )

    axes[2].plot(metrics["snapshot_date"], metrics["jaccard_to_previous"], marker="o", linewidth=1.8, color="#4C78A8", label="Adjacent-snapshot overlap")
    _style_professional_axis(
        axes[2],
        title=f"Dynamic {label} Network: Adjacent Snapshot Stability",
        xlabel="Snapshot Date",
        ylabel="Jaccard Overlap",
        legend=True,
        x_is_date=True,
    )

    fig.tight_layout()

    if node_metrics_df.empty or int(top_n) <= 0:
        return fig

    top_tickers = (
        node_metrics_df.groupby(["permno", "ticker"], as_index=False)["out_degree"]
        .mean()
        .sort_values(["out_degree", "ticker"], ascending=[False, True])
        .head(int(top_n))["ticker"]
        .tolist()
    )
    if not top_tickers:
        return fig

    pivot = (
        node_metrics_df[node_metrics_df["ticker"].isin(top_tickers)]
        .pivot(index="snapshot_date", columns="ticker", values="out_degree")
        .sort_index()
        .fillna(0.0)
    )

    fig_top, ax_top = plt.subplots(figsize=(14, 5))
    pivot.plot(ax=ax_top, marker="o", linewidth=1.6)
    _style_professional_axis(
        ax_top,
        title=f"Dynamic {label} Network: Top {len(pivot.columns)} Transmitters by Out-Degree",
        xlabel="Snapshot Date",
        ylabel="Out-Degree",
        legend=True,
        legend_title="Ticker",
        x_is_date=True,
    )
    fig_top.tight_layout()

    return fig, fig_top


def plot_selected_dynamic_neural_snapshots(selected_df,
                                          edges_dynamic,
                                          node_df,
                                          label):
    if selected_df.empty:
        print(f"No selected dynamic {label} snapshots available.")
        return

    for row in selected_df.sort_values("snapshot_date").itertuples(index=False):
        edge_slice = edges_dynamic[edges_dynamic["window_id"] == int(row.window_id)].copy()
        print(
            f"{str(row.selection_label).replace('_', ' ').title()}: "
            f"snapshot {pd.Timestamp(row.snapshot_date).date()} | "
            f"window {pd.Timestamp(row.window_start).date()} to {pd.Timestamp(row.window_end).date()} | "
            f"edges={int(row.n_edges)} | density={float(row.density_fixed):.3f}"
        )
        graph = build_directed_network(node_df, edge_slice)
        title = (
            f"Dynamic {label} Snapshot: {str(row.selection_label).replace('_', ' ').title()}\n"
            f"Snapshot: {pd.Timestamp(row.snapshot_date).date()} | "
            f"Window: {pd.Timestamp(row.window_start).date()} to {pd.Timestamp(row.window_end).date()}"
        )
        _ = plot_analysis_network(graph, title=title)


# %%
# ---------- Run pipeline with RNN Granger edges ----------
# Assumes train_df/test_df/trade_input_df and universe_permnos are already available.

device = resolve_torch_device_name(TORCH_DEVICE_PREFERENCE, enable_mps_fallback=TORCH_ENABLE_MPS_FALLBACK)
torch_backend_summary = summarize_torch_backends()
print("RNN device preference:", TORCH_DEVICE_PREFERENCE)
print("RNN resolved device:", device)
print("Torch backend summary:", torch_backend_summary)
print("RNN branch is the primary neural trading configuration for this notebook.")
rnn_pair_shard_index, rnn_pair_shard_count = resolve_neural_pair_shard()
print("RNN pair shard:", f"{rnn_pair_shard_index + 1}/{rnn_pair_shard_count}" if rnn_pair_shard_count > 1 else "full")
if rnn_pair_shard_count > 1:
    print("RNN pair sharding is active; downstream train-stage artifacts in this run are shard-local until shards are merged.")

rnn_train_cache_base = {
    **get_dataset_universe_cache_metadata(),
    "train_start": str(pd.Timestamp(train_start).date()),
    "train_end": str(pd.Timestamp(train_end).date()),
    "asset_ids": sorted(map(int, pd.Index(universe_permnos).astype(int).tolist())),
    "method": "rnn",
    "ret_col": RET_COL,
    "torch_device_preference": TORCH_DEVICE_PREFERENCE,
    "torch_resolved_device": device,
    "torch_enable_mps_fallback": bool(TORCH_ENABLE_MPS_FALLBACK),
    "pair_shard_index": int(rnn_pair_shard_index),
    "pair_shard_count": int(rnn_pair_shard_count),
}


def run_rnn_dynamic_analysis(*, render_outputs=True):
    print("Dynamic RNN ROlling Analysis Begins", flush=True)
    rnn_dynamic_node_source = vol_feats_train[
        vol_feats_train["PERMNO"].astype(int).isin(universe_permnos)
    ].copy()
    rnn_dynamic_nodes_base = build_network_node_metadata(rnn_dynamic_node_source)
    rnn_dynamic_device = resolve_torch_device_name(
        TORCH_DEVICE_PREFERENCE,
        enable_mps_fallback=TORCH_ENABLE_MPS_FALLBACK,
    )

    rnn_dynamic_builder_kwargs = {
        "lag_min": RNN_LAG_MIN,
        "lag_max": RNN_LAG_MAX,
        "p_thresh": RNN_P_THRESH,
        "min_rel_gain": RNN_MIN_REL_GAIN,
        "ret_col": RET_COL,
        "test_frac": RNN_TEST_FRAC,
        "n_perm": RNN_N_PERM,
        "hidden_size": RNN_HIDDEN_SIZE,
        "num_layers": RNN_NUM_LAYERS,
        "rnn_type": RNN_TYPE,
        "dropout": RNN_DROPOUT,
        "lr": RNN_LR,
        "weight_decay": RNN_WEIGHT_DECAY,
        "max_epochs": RNN_MAX_EPOCHS,
        "batch_size": RNN_BATCH_SIZE,
        "patience": RNN_PATIENCE,
        "random_state": 42,
        "device": rnn_dynamic_device,
    }

    rolling_windows_rnn, edges_rnn_dynamic = build_dynamic_neural_edge_table(
        clean_df,
        universe_permnos,
        rnn_dynamic_nodes_base,
        edge_layer="rnn",
        edge_builder=build_rnn_granger_edges,
        edge_builder_kwargs=rnn_dynamic_builder_kwargs,
        window_length=DYN_WINDOW_DAYS,
        step_size=DYN_STEP_DAYS,
        ensure_last=DYN_ENSURE_LAST,
    )

    nodes_rnn_dynamic, rnn_node_metrics_dynamic = build_dynamic_node_tables(
        rolling_windows_rnn,
        rnn_dynamic_nodes_base,
        edges_rnn_dynamic,
    )

    rnn_snapshot_metrics = build_dynamic_snapshot_metrics(
        rolling_windows_rnn,
        rnn_dynamic_nodes_base,
        rnn_node_metrics_dynamic,
        edges_rnn_dynamic,
    )
    rnn_snapshot_overlap = compute_snapshot_overlap(rolling_windows_rnn, edges_rnn_dynamic)
    rnn_snapshot_metrics = rnn_snapshot_metrics.merge(
        rnn_snapshot_overlap.loc[:, ["window_id", "jaccard_to_previous", "entered_edges", "exited_edges"]],
        on="window_id",
        how="left",
    )
    rnn_edge_persistence = compute_edge_persistence(
        edges_rnn_dynamic,
        total_snapshots=len(rolling_windows_rnn),
    )
    selected_rnn_snapshots = select_dynamic_neural_snapshots(rnn_snapshot_metrics)

    assert rolling_windows_rnn["snapshot_date"].is_monotonic_increasing, "Rolling windows should be chronological."
    assert len(nodes_rnn_dynamic) == len(rolling_windows_rnn) * len(rnn_dynamic_nodes_base), \
        "Node snapshot table should cover the fixed universe in every window."
    assert rnn_snapshot_metrics["window_id"].nunique() == len(rolling_windows_rnn), \
        "Snapshot metrics should produce exactly one row per rolling window."

    print("Dynamic RNN Granger windows:", len(rolling_windows_rnn))
    print("Dynamic RNN snapshots with at least one edge:", edges_rnn_dynamic["window_id"].nunique() if len(edges_rnn_dynamic) else 0)
    print("Dynamic window length:", DYN_WINDOW_DAYS, "| Step size:", DYN_STEP_DAYS)
    print("Dynamic fixed-universe assets:", len(rnn_dynamic_nodes_base))
    print("Dynamic RNN device:", rnn_dynamic_device)

    if render_outputs:
        display(
            rnn_snapshot_metrics.loc[:, [
                "snapshot_date",
                "window_start",
                "window_end",
                "n_edges",
                "density_fixed",
                "jaccard_to_previous",
                "top_transmitter",
                "top_receiver",
            ]].head()
        )

        print("Most persistent RNN Granger edges:")
        display(rnn_edge_persistence.head(10))

        print("Selected RNN Granger snapshots:")
        display(
            selected_rnn_snapshots.loc[:, [
                "selection_label",
                "snapshot_date",
                "window_start",
                "window_end",
                "n_edges",
                "density_fixed",
                "jaccard_to_previous",
            ]]
        )

        _ = plot_dynamic_neural_summary(
            rnn_snapshot_metrics,
            rnn_node_metrics_dynamic,
            label="RNN Granger",
            top_n=DYN_TOP_TRANSMITTERS,
        )
        plot_selected_dynamic_neural_snapshots(
            selected_rnn_snapshots,
            edges_rnn_dynamic,
            rnn_dynamic_nodes_base,
            label="RNN Granger",
        )

    print("Dynamic RNN ROlling Analysis Ends", flush=True)
    return (
        rolling_windows_rnn,
        edges_rnn_dynamic,
        rnn_dynamic_nodes_base,
        nodes_rnn_dynamic,
        rnn_node_metrics_dynamic,
        rnn_snapshot_metrics,
        rnn_edge_persistence,
        selected_rnn_snapshots,
    )


if NEURAL_RNN_WINDOWS_ONLY:
    print(
        "RNN windows-only mode active: skipping train-stage RNN discovery and running only the dynamic rolling-window section.",
        flush=True,
    )
    (
        rolling_windows_rnn,
        edges_rnn_dynamic,
        rnn_dynamic_nodes_base,
        nodes_rnn_dynamic,
        rnn_node_metrics_dynamic,
        rnn_snapshot_metrics,
        rnn_edge_persistence,
        selected_rnn_snapshots,
    ) = run_rnn_dynamic_analysis(render_outputs=False)
    print("RNN windows-only mode complete; exiting before train-stage and award-analysis sections.", flush=True)
    raise SystemExit(0)

edges_rnn_train, rnn_tables_train = cache_result(
    namespace="rnn",
    stage="raw_train_edges",
    metadata={
        **rnn_train_cache_base,
        "lag_min": int(RNN_LAG_MIN),
        "lag_max": int(RNN_LAG_MAX),
        "p_thresh": float(RNN_P_THRESH),
        "min_rel_gain": float(RNN_MIN_REL_GAIN),
        "test_frac": float(RNN_TEST_FRAC),
        "n_perm": int(RNN_N_PERM),
        "hidden_size": int(RNN_HIDDEN_SIZE),
        "num_layers": int(RNN_NUM_LAYERS),
        "rnn_type": RNN_TYPE,
        "dropout": float(RNN_DROPOUT),
        "lr": float(RNN_LR),
        "weight_decay": float(RNN_WEIGHT_DECAY),
        "max_epochs": int(RNN_MAX_EPOCHS),
        "batch_size": int(RNN_BATCH_SIZE),
        "patience": int(RNN_PATIENCE),
        "random_state": 42,
    },
    compute_fn=lambda: build_rnn_granger_edges(
    train_df,
    universe_permnos,
    lag_min=RNN_LAG_MIN,
    lag_max=RNN_LAG_MAX,
    p_thresh=RNN_P_THRESH,
    min_rel_gain=RNN_MIN_REL_GAIN,
    ret_col=RET_COL,
    test_frac=RNN_TEST_FRAC,
    n_perm=RNN_N_PERM,
    hidden_size=RNN_HIDDEN_SIZE,
    num_layers=RNN_NUM_LAYERS,
    rnn_type=RNN_TYPE,
    dropout=RNN_DROPOUT,
    lr=RNN_LR,
    weight_decay=RNN_WEIGHT_DECAY,
    max_epochs=RNN_MAX_EPOCHS,
    batch_size=RNN_BATCH_SIZE,
    patience=RNN_PATIENCE,
    random_state=42,
    device=device,
    pair_shard_index=rnn_pair_shard_index,
    pair_shard_count=rnn_pair_shard_count,
    ),
)

print("RNN Granger edges on train:", len(edges_rnn_train))
display(edges_rnn_train.head())

edges_pcmci_rnn_train, pcmci_links_rnn_train, pcmci_method_rnn_train, returns_df_rnn_train = cache_result(
    namespace="rnn",
    stage="pcmci_train_filter",
    metadata={
        **rnn_train_cache_base,
        "lag_min": int(RNN_LAG_MIN),
        "lag_max": int(RNN_LAG_MAX),
        "p_thresh": float(RNN_P_THRESH),
        "min_rel_gain": float(RNN_MIN_REL_GAIN),
        "test_frac": float(RNN_TEST_FRAC),
        "n_perm": int(RNN_N_PERM),
        "hidden_size": int(RNN_HIDDEN_SIZE),
        "num_layers": int(RNN_NUM_LAYERS),
        "rnn_type": RNN_TYPE,
        "dropout": float(RNN_DROPOUT),
        "lr": float(RNN_LR),
        "weight_decay": float(RNN_WEIGHT_DECAY),
        "max_epochs": int(RNN_MAX_EPOCHS),
        "batch_size": int(RNN_BATCH_SIZE),
        "patience": int(RNN_PATIENCE),
        "random_state": 42,
        "pcmci_method": PCMCI_METHOD,
        "pcmci_plus_tau_max": int(PCMCI_PLUS_TAU_MAX),
        "pcmci_plus_alpha": float(PCMCI_PLUS_ALPHA),
        "pcmci_plus_pc_alpha": float(PCMCI_PLUS_PC_ALPHA),
        "fallback_alpha": float(PCMCI_ALPHA),
        "fallback_rho_min": float(PCMCI_RHO_MIN),
        "raw_edge_count": int(len(edges_rnn_train)),
    },
    compute_fn=lambda: apply_pcmci_stage_filter(
        edges_rnn_train,
        train_df,
        universe_permnos,
        ret_col=RET_COL,
        method=PCMCI_METHOD,
        pcmci_plus_tau_max=PCMCI_PLUS_TAU_MAX,
        pcmci_plus_alpha=PCMCI_PLUS_ALPHA,
        pcmci_plus_pc_alpha=PCMCI_PLUS_PC_ALPHA,
        fallback_alpha=PCMCI_ALPHA,
        fallback_rho_min=PCMCI_RHO_MIN,
    ),
)

print("PCMCI method used (RNN):", pcmci_method_rnn_train)
print("After PCMCI stage (RNN, train):", len(edges_pcmci_rnn_train))

edges_ete_rnn_train, edges_ete_all_rnn_train = cache_result(
    namespace="rnn",
    stage="ete_train_filter",
    metadata={
        **rnn_train_cache_base,
        "lag_min": int(RNN_LAG_MIN),
        "lag_max": int(RNN_LAG_MAX),
        "p_thresh": float(RNN_P_THRESH),
        "min_rel_gain": float(RNN_MIN_REL_GAIN),
        "test_frac": float(RNN_TEST_FRAC),
        "n_perm": int(RNN_N_PERM),
        "hidden_size": int(RNN_HIDDEN_SIZE),
        "num_layers": int(RNN_NUM_LAYERS),
        "rnn_type": RNN_TYPE,
        "dropout": float(RNN_DROPOUT),
        "lr": float(RNN_LR),
        "weight_decay": float(RNN_WEIGHT_DECAY),
        "max_epochs": int(RNN_MAX_EPOCHS),
        "batch_size": int(RNN_BATCH_SIZE),
        "patience": int(RNN_PATIENCE),
        "random_state": 42,
        "lag_col": "rnn_best_lag",
        "ete_n_bins": int(ETE_N_BINS),
        "ete_n_shuffles": int(ETE_N_SHUFFLES),
        "ete_alpha": float(ETE_ALPHA),
        "ete_surrogate": ETE_SURROGATE,
        "max_te_lag": int(MAX_TE_LAG) if MAX_TE_LAG is not None else None,
        "pcmci_edge_count": int(len(edges_pcmci_rnn_train)),
    },
    compute_fn=lambda: add_ete_to_edges(
        edges_pcmci_rnn_train,
        train_df,
        lag_col="rnn_best_lag",
        n_bins=ETE_N_BINS,
        n_shuffles=ETE_N_SHUFFLES,
        ete_alpha=ETE_ALPHA,
        surrogate=ETE_SURROGATE,
        ret_col=RET_COL,
        max_te_lag=MAX_TE_LAG,
    ),
)

if len(edges_ete_all_rnn_train):
    print("Experimental ETE diagnostic (RNN train) max:", edges_ete_all_rnn_train["ete"].max())
    print("Experimental ETE diagnostic (RNN train) min:", edges_ete_all_rnn_train["ete"].min())
else:
    print("Experimental ETE diagnostic unavailable for RNN train edges.")

print("ETE survivors on train (RNN):", len(edges_ete_rnn_train))
edges_for_dtw_rnn_train = edges_ete_rnn_train if USE_ETE_FILTER else edges_ete_all_rnn_train
print("ETE stage mode (RNN):", "hard filter" if USE_ETE_FILTER else "experimental diagnostic only")
print("Edges passed to DTW+KNN (RNN train):", len(edges_for_dtw_rnn_train))

edges_dtw_rnn_train, dtw_tables_rnn_train = cache_result(
    namespace="rnn",
    stage="dtw_train_lags",
    metadata={
        **rnn_train_cache_base,
        "lag_min": int(RNN_LAG_MIN),
        "lag_max": int(RNN_LAG_MAX),
        "p_thresh": float(RNN_P_THRESH),
        "min_rel_gain": float(RNN_MIN_REL_GAIN),
        "test_frac": float(RNN_TEST_FRAC),
        "n_perm": int(RNN_N_PERM),
        "hidden_size": int(RNN_HIDDEN_SIZE),
        "num_layers": int(RNN_NUM_LAYERS),
        "rnn_type": RNN_TYPE,
        "dropout": float(RNN_DROPOUT),
        "lr": float(RNN_LR),
        "weight_decay": float(RNN_WEIGHT_DECAY),
        "max_epochs": int(RNN_MAX_EPOCHS),
        "batch_size": int(RNN_BATCH_SIZE),
        "patience": int(RNN_PATIENCE),
        "random_state": 42,
        "use_ete_filter": bool(USE_ETE_FILTER),
        "dtw_input_edges": int(len(edges_for_dtw_rnn_train)),
        "dtw_lag_min": int(DTW_LAG_MIN),
        "dtw_lag_max": int(DTW_LAG_MAX),
        "knn_k": int(KNN_K),
        "knn_test_frac": float(KNN_TEST_FRAC),
    },
    compute_fn=lambda: add_dtw_knn_lag(
        edges_for_dtw_rnn_train,
        train_df,
        lag_min=DTW_LAG_MIN,
        lag_max=DTW_LAG_MAX,
        k_neighbors=KNN_K,
        test_frac=KNN_TEST_FRAC,
        ret_col=RET_COL,
    ),
)

print("After DTW+KNN stage (RNN, train):", len(edges_dtw_rnn_train))

edges_for_trading_rnn_train = edges_dtw_rnn_train.rename(columns={"dtwknn_best_lag": "best_lag"}).copy()
rnn_trading_config = {
    "hidden_size": RNN_HIDDEN_SIZE,
    "num_layers": RNN_NUM_LAYERS,
    "rnn_type": RNN_TYPE,
    "dropout": RNN_DROPOUT,
    "lr": RNN_LR,
    "weight_decay": RNN_WEIGHT_DECAY,
    "max_epochs": RNN_MAX_EPOCHS,
    "batch_size": RNN_BATCH_SIZE,
    "patience": RNN_PATIENCE,
    "random_state": 42,
    "device": device,
}

if len(edges_for_trading_rnn_train) == 0:
    print("No train-discovered RNN edges survived the downstream pipeline.")
else:
    port_ret_rnn_full, bh_ret_rnn_followers_full, bh_ret_rnn_universe_rebalanced_full, bh_ret_rnn_universe_static_full, pair_ret_map_rnn_full = build_portfolio_from_edges(
        trade_input_df,
        edges_for_trading_rnn_train,
        train_df=train_df,
        ret_col=RET_COL,
        signal_mode=RNN_TRADING_SIGNAL_MODE,
        signal_threshold_quantile=SIGNAL_THRESHOLD_QUANTILE,
        execution_delay=EXECUTION_DELAY,
        use_short=ALLOW_SHORT,
        half_spread_bps=HALF_SPREAD_BPS,
        commission_bps=COMMISSION_BPS,
        slippage_bps=SLIPPAGE_BPS,
        signal_config=rnn_trading_config,
        benchmark_universe_permnos=universe_permnos,
    )

    port_ret_rnn_test = port_ret_rnn_full.loc[(port_ret_rnn_full.index >= test_start) & (port_ret_rnn_full.index <= test_end)].copy()
    bh_ret_rnn_followers_test = bh_ret_rnn_followers_full.loc[(bh_ret_rnn_followers_full.index >= test_start) & (bh_ret_rnn_followers_full.index <= test_end)].copy()
    bh_ret_rnn_universe_rebalanced_test = bh_ret_rnn_universe_rebalanced_full.loc[(bh_ret_rnn_universe_rebalanced_full.index >= test_start) & (bh_ret_rnn_universe_rebalanced_full.index <= test_end)].copy()
    bh_ret_rnn_universe_static_test = bh_ret_rnn_universe_static_full.loc[(bh_ret_rnn_universe_static_full.index >= test_start) & (bh_ret_rnn_universe_static_full.index <= test_end)].copy()
    bh_ret_rnn_universe_test = bh_ret_rnn_universe_rebalanced_test
    pair_ret_map_rnn = {
        k: v.loc[(v.index >= test_start) & (v.index <= test_end)].copy()
        for k, v in pair_ret_map_rnn_full.items()
    }

    assert not port_ret_rnn_test.empty, "RNN test portfolio returns are empty after applying the train/test split."
    metrics_port_rnn_test = compute_metrics(port_ret_rnn_test)
    metrics_bh_rnn_followers_test = compute_metrics(bh_ret_rnn_followers_test)
    metrics_bh_rnn_universe_rebalanced_test = compute_metrics(bh_ret_rnn_universe_rebalanced_test)
    metrics_bh_rnn_universe_static_test = compute_metrics(bh_ret_rnn_universe_static_test)
    metrics_bh_rnn_universe_test = metrics_bh_rnn_universe_rebalanced_test

    print("\n==== Primary RNN Neural Causal-Forecast Test Metrics ====")
    print("Evaluated on held-out test window:", test_start.date(), "to", test_end.date())
    print("Trading signal mode:", RNN_TRADING_SIGNAL_MODE)
    print("Signal threshold quantile:", SIGNAL_THRESHOLD_QUANTILE)
    print("Execution delay:", EXECUTION_DELAY)
    print("Applied one-way trading cost (bps):", HALF_SPREAD_BPS + COMMISSION_BPS + SLIPPAGE_BPS)
    for k, v in metrics_port_rnn_test.items():
        print(f"{k:15s}: {v: .4f}")

    print("\n==== Buy & Hold Followers Test Metrics (RNN universe) ====")
    for k, v in metrics_bh_rnn_followers_test.items():
        print(f"{k:15s}: {v: .4f}")

    print("\n==== Buy & Hold Equal-Weight Universe Test Metrics (RNN universe, Rebalanced) ====")
    for k, v in metrics_bh_rnn_universe_rebalanced_test.items():
        print(f"{k:15s}: {v: .4f}")

    print("\n==== Buy & Hold Equal-Weight Universe Test Metrics (RNN universe, Static) ====")
    for k, v in metrics_bh_rnn_universe_static_test.items():
        print(f"{k:15s}: {v: .4f}")

    cum_port_rnn_test = (1 + port_ret_rnn_test).cumprod()
    cum_bh_rnn_followers_test = (1 + bh_ret_rnn_followers_test).cumprod()
    cum_bh_rnn_universe_rebalanced_test = (1 + bh_ret_rnn_universe_rebalanced_test).cumprod()
    cum_bh_rnn_universe_static_test = (1 + bh_ret_rnn_universe_static_test).cumprod()
    display(pd.concat([cum_port_rnn_test, cum_bh_rnn_followers_test, cum_bh_rnn_universe_rebalanced_test, cum_bh_rnn_universe_static_test], axis=1).tail())

display(edges_pcmci_rnn_train.head())
display(edges_ete_all_rnn_train.head())
display(edges_dtw_rnn_train.head())

rnn_stage_counts = {
    "RNN_train": len(edges_rnn_train),
    "PCMCI_train": len(edges_pcmci_rnn_train),
    "ETE_pass_train": len(edges_ete_rnn_train),
    "DTW_input_train": len(edges_for_dtw_rnn_train),
    "DTW_train": len(edges_dtw_rnn_train),
}
assert rnn_stage_counts["RNN_train"] >= rnn_stage_counts["PCMCI_train"], f"RNN stage counts invalid: {rnn_stage_counts}"
assert rnn_stage_counts["DTW_input_train"] >= rnn_stage_counts["DTW_train"], f"RNN DTW stage counts invalid: {rnn_stage_counts}"
if USE_ETE_FILTER:
    assert rnn_stage_counts["PCMCI_train"] >= rnn_stage_counts["ETE_pass_train"] == rnn_stage_counts["DTW_input_train"], \
        f"RNN ETE hard-filter stage counts invalid: {rnn_stage_counts}"
else:
    assert rnn_stage_counts["PCMCI_train"] == rnn_stage_counts["DTW_input_train"], \
        f"RNN diagnostic ETE stage counts invalid: {rnn_stage_counts}"
if len(edges_for_trading_rnn_train):
    assert port_ret_rnn_test.index.min() >= test_start and port_ret_rnn_test.index.max() <= test_end
    assert bh_ret_rnn_followers_test.index.min() >= test_start and bh_ret_rnn_followers_test.index.max() <= test_end
    assert bh_ret_rnn_universe_test.index.min() >= test_start and bh_ret_rnn_universe_test.index.max() <= test_end
    assert bh_ret_rnn_universe_static_test.index.min() >= test_start and bh_ret_rnn_universe_static_test.index.max() <= test_end
print("RNN stage-count sanity passed:", rnn_stage_counts, "| ETE filter active:", USE_ETE_FILTER)
print("RNN split sanity passed: train ends", train_end.date(), "and test begins", test_start.date())


# %%
# --- RNN NETWORK RENDER: ANALYSIS VIEW ---
rnn_network_nodes = build_network_node_metadata(vol_feats_train)
rnn_network_graph, rnn_network_edges, rnn_network_summary = render_neural_edge_network(
    edges_rnn_train,
    rnn_network_nodes,
    edge_layer="rnn",
    title="Train-Sample RNN Granger Network (Analysis View)",
)

display(rnn_network_edges.head())


# %% [markdown]
# ### Dynamic RNN Granger Network (Rolling Analysis View)
# 
# This section mirrors the rolling Neural Granger analysis for the RNN branch, producing summary metrics through time plus selected dated snapshot graphs.
# 

# %%
# --- DYNAMIC RNN ROLLING ANALYSIS VIEW ---
(
    rolling_windows_rnn,
    edges_rnn_dynamic,
    rnn_dynamic_nodes_base,
    nodes_rnn_dynamic,
    rnn_node_metrics_dynamic,
    rnn_snapshot_metrics,
    rnn_edge_persistence,
    selected_rnn_snapshots,
) = run_rnn_dynamic_analysis(render_outputs=True)
# %% [markdown]
# ## RNN Thesis / Comparison Outputs

# %%
# --- AWARD THESIS ANALYSIS CONFIG: RNN / Neural ---
asset_cluster_map_neural = build_asset_cluster_map(vol_feats_train)

NEURAL_AWARD_BOOTSTRAP_BLOCK = 20
NEURAL_AWARD_BOOTSTRAP_RESAMPLES = 2000
NEURAL_AWARD_BOOTSTRAP_SEED = 42
NEURAL_AWARD_PERSISTENT_MIN = 0.50
NEURAL_AWARD_TRANSIENT_MAX = 0.20
NEURAL_AWARD_FORWARD_LENGTH = DYN_STEP_DAYS
NEURAL_AWARD_COST_SWEEP_BPS = [0.0, 5.0, 10.0, 25.0, 50.0]
NEURAL_AWARD_BREAK_EVEN_MAX_BPS = 500.0
NEURAL_AWARD_RUN_RNN_THRESHOLD_SWEEP = False
NEURAL_AWARD_RUN_RNN_LAG_SWEEP = False
NEURAL_AWARD_THRESHOLD_GRID_RNN = sorted({max(0.01, float(RNN_P_THRESH) / 2.0), float(RNN_P_THRESH), min(0.20, float(RNN_P_THRESH) * 2.0)})
NEURAL_AWARD_LAG_GRID_RNN = {
    "narrow": (int(RNN_LAG_MIN), max(int(RNN_LAG_MIN) + 1, min(int(RNN_LAG_MAX), int(max(RNN_LAG_MIN + 1, (RNN_LAG_MAX + DTW_LAG_MAX) // 2))))),
    "base": (int(RNN_LAG_MIN), int(RNN_LAG_MAX)),
    "wide": (int(RNN_LAG_MIN), max(int(RNN_LAG_MAX), int(DTW_LAG_MAX))),
}

NEURAL_AWARD_PROFILE_OVERRIDES = {
    "smoke": {
        "NEURAL_AWARD_BOOTSTRAP_BLOCK": 10,
        "NEURAL_AWARD_BOOTSTRAP_RESAMPLES": 100,
        "NEURAL_AWARD_COST_SWEEP_BPS": [0.0, 25.0],
        "NEURAL_AWARD_BREAK_EVEN_MAX_BPS": 100.0,
    },
}

if ACTIVE_RUN_PROFILE in NEURAL_AWARD_PROFILE_OVERRIDES:
    for key, value in NEURAL_AWARD_PROFILE_OVERRIDES[ACTIVE_RUN_PROFILE].items():
        globals()[key] = value

print("Neural award bootstrap block:", NEURAL_AWARD_BOOTSTRAP_BLOCK)
print("Neural award bootstrap resamples:", NEURAL_AWARD_BOOTSTRAP_RESAMPLES)
print("Neural run profile:", RUN_PROFILE)
print("Run heavy RNN sweeps:", NEURAL_AWARD_RUN_RNN_THRESHOLD_SWEEP, NEURAL_AWARD_RUN_RNN_LAG_SWEEP)
print("Comparison targets:", COMPARISON_TARGET_METHODS)
threshold_shard_index, threshold_shard_count = resolve_neural_sweep_shard("threshold")
lag_shard_index, lag_shard_count = resolve_neural_sweep_shard("lag")
print("Sweep shard (threshold):", f"{threshold_shard_index + 1}/{threshold_shard_count}" if threshold_shard_count > 1 else "full")
print("Sweep shard (lag):", f"{lag_shard_index + 1}/{lag_shard_count}" if lag_shard_count > 1 else "full")

def _slice_neural_series_to_test(series):
    s = pd.Series(series, dtype=float).sort_index()
    return s.loc[(s.index >= pd.Timestamp(test_start)) & (s.index <= pd.Timestamp(test_end))].copy()


def _slice_neural_bundle_to_test(bundle):
    sliced = {}
    for key in ["portfolio_after_cost", "portfolio_before_cost", "portfolio_turnover", "portfolio_active_edges"]:
        sliced[key] = _slice_neural_series_to_test(bundle[key])
    sliced["benchmarks"] = {
        name: _slice_neural_series_to_test(series)
        for name, series in bundle.get("benchmarks", {}).items()
    }
    sliced["pair_returns_after_cost"] = {
        edge: _slice_neural_series_to_test(series)
        for edge, series in bundle.get("pair_returns_after_cost", {}).items()
    }
    sliced["pair_returns_before_cost"] = {
        edge: _slice_neural_series_to_test(series)
        for edge, series in bundle.get("pair_returns_before_cost", {}).items()
    }
    sliced["pair_details"] = {}
    for edge, detail in bundle.get("pair_details", {}).items():
        if detail is None or len(detail) == 0:
            sliced["pair_details"][edge] = detail.copy()
            continue
        mask = (detail.index >= pd.Timestamp(test_start)) & (detail.index <= pd.Timestamp(test_end))
        sliced["pair_details"][edge] = detail.loc[mask].copy()
    sliced["edge_table"] = bundle.get("edge_table", pd.DataFrame()).copy()
    return sliced


def _slice_neural_markowitz_to_test(bundle):
    out = {"weights": bundle.get("weights", pd.Series(dtype=float))}
    for key in ["portfolio_after_cost", "portfolio_before_cost", "portfolio_turnover", "portfolio_active_edges"]:
        out[key] = _slice_neural_series_to_test(bundle[key])
    for key in ["available", "reason", "train_columns", "train_obs_per_column"]:
        if key in bundle:
            out[key] = bundle[key]
    return out


def _align_neural_series_family(series_map, turnover_map=None, active_map=None):
    turnover_map = {} if turnover_map is None else dict(turnover_map)
    active_map = {} if active_map is None else dict(active_map)
    common_index = None
    for label, series in series_map.items():
        s = pd.Series(series, dtype=float).dropna()
        if s.empty:
            raise ValueError(f"Series '{label}' is empty after dropping NaNs.")
        common_index = s.index if common_index is None else common_index.intersection(s.index)
    if common_index is None or len(common_index) == 0:
        raise ValueError("No overlapping dates across the neural comparison series family.")
    aligned_series = {label: pd.Series(series, dtype=float).loc[common_index].copy() for label, series in series_map.items()}
    aligned_turnover = {label: pd.Series(series, dtype=float).loc[common_index].copy() for label, series in turnover_map.items() if label in aligned_series}
    aligned_active = {label: pd.Series(series, dtype=float).loc[common_index].copy() for label, series in active_map.items() if label in aligned_series}
    return common_index, aligned_series, aligned_turnover, aligned_active


def _build_neural_bundle(edges_df,
                         signal_mode,
                         signal_config,
                         portfolio_label,
                         half_spread_bps_override=None,
                         trade_df_override=None,
                         train_df_override=None,
                         slice_to_test=True):
    trade_df_use = trade_input_df if trade_df_override is None else trade_df_override
    train_df_use = train_df if train_df_override is None else train_df_override
    half_spread_use = HALF_SPREAD_BPS if half_spread_bps_override is None else float(half_spread_bps_override)
    raw_bundle = build_strategy_bundle_from_edges(
        trade_df_use,
        edges_df,
        pair_builder=build_pair_strategy_returns,
        train_df=train_df_use,
        ret_col=RET_COL,
        signal_mode=signal_mode,
        signal_threshold_quantile=SIGNAL_THRESHOLD_QUANTILE,
        execution_delay=EXECUTION_DELAY,
        use_short=ALLOW_SHORT,
        half_spread_bps=half_spread_use,
        commission_bps=COMMISSION_BPS,
        slippage_bps=SLIPPAGE_BPS,
        signal_config=signal_config,
        benchmark_universe_permnos=universe_permnos,
        asset_cluster_map=asset_cluster_map_neural,
        include_benchmarks=True,
        portfolio_label=portfolio_label,
        post_cpu_workers=NEURAL_POST_CPU_WORKERS,
        post_cpu_backend=NEURAL_POST_CPU_BACKEND,
    )
    return _slice_neural_bundle_to_test(raw_bundle) if slice_to_test else raw_bundle


def _build_neural_markowitz_bundle(strategy_bundle):
    try:
        markowitz_raw = build_markowitz_bundle_from_strategy_bundle(
            strategy_bundle,
            train_start=train_start,
            train_end=train_end,
            long_only=MARKOWITZ_LONG_ONLY,
            shrinkage=MARKOWITZ_COV_SHRINKAGE,
            ridge=MARKOWITZ_RIDGE,
            min_train_obs=MARKOWITZ_MIN_TRAIN_OBS,
            weight_cap=MARKOWITZ_WEIGHT_CAP,
        )
        markowitz_raw["available"] = True
        markowitz_raw["reason"] = ""
    except ValueError as exc:
        markowitz_raw = build_empty_markowitz_bundle(strategy_bundle, reason=str(exc))
        print(f"Neural Markowitz unavailable: {exc}")
    return _slice_neural_markowitz_to_test(markowitz_raw)


def _neural_series_metrics_row(stage_label,
                               edge_df,
                               after_series,
                               before_series,
                               after_turnover=None,
                               after_active=None,
                               before_turnover=None,
                               before_active=None):
    edge_view = coerce_edges_for_trading(edge_df)
    row = {
        "stage": stage_label,
        "edge_count": int(len(edge_view)),
        "unique_leaders": int(edge_view["X_permno"].nunique()) if len(edge_view) else 0,
        "unique_followers": int(edge_view["Y_permno"].nunique()) if len(edge_view) else 0,
    }
    after_metrics = compute_extended_metrics(after_series, turnover=after_turnover, active_edges=after_active)
    before_metrics = compute_extended_metrics(before_series, turnover=before_turnover, active_edges=before_active)
    for key, value in after_metrics.items():
        row[f"after_{key}"] = value
    for key, value in before_metrics.items():
        row[f"before_{key}"] = value
    return row


def _merge_neural_edge_metadata(final_edges_df, raw_edges_df, dynamic_edges_df, edge_persistence_df, spec):
    meta = coerce_edges_for_trading(final_edges_df).copy()
    meta["edge_label"] = meta["X_permno"].astype(str) + "->" + meta["Y_permno"].astype(str)
    meta["source_cluster"] = meta["X_permno"].map(pd.Series(asset_cluster_map_neural))
    meta["target_cluster"] = meta["Y_permno"].map(pd.Series(asset_cluster_map_neural))

    p_col = spec["p_col"]
    gain_col = spec["gain_col"]
    delta_col = spec["delta_col"]
    raw_cols = [col for col in [p_col, gain_col, delta_col] if col in raw_edges_df.columns]
    if raw_cols:
        raw_meta = raw_edges_df.loc[:, ["X_permno", "Y_permno", *raw_cols]].copy()
        raw_meta["X_permno"] = raw_meta["X_permno"].astype(int)
        raw_meta["Y_permno"] = raw_meta["Y_permno"].astype(int)
        raw_meta = raw_meta.drop_duplicates(subset=["X_permno", "Y_permno"])
        raw_meta = raw_meta.rename(columns={col: f"{col}_raw" for col in raw_cols})
        meta = meta.merge(raw_meta, on=["X_permno", "Y_permno"], how="left")
    for col in [p_col, gain_col, delta_col]:
        if col not in meta.columns:
            meta[col] = np.nan
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
        raw_col = f"{col}_raw"
        if raw_col in meta.columns:
            meta[col] = meta[col].combine_first(pd.to_numeric(meta[raw_col], errors="coerce"))
            meta = meta.drop(columns=[raw_col])
    existing_strength = pd.to_numeric(meta["strength"], errors="coerce") if "strength" in meta.columns else pd.Series(np.nan, index=meta.index, dtype=float)
    p_strength = -np.log10(pd.to_numeric(meta[p_col], errors="coerce").clip(lower=1e-12))
    meta["strength"] = p_strength.where(p_strength.notna(), existing_strength)

    if edge_persistence_df is not None and len(edge_persistence_df):
        persistence = edge_persistence_df.loc[:, ["source_permno", "target_permno", "appearance_ratio", "max_consecutive_snapshots"]].copy()
        persistence = persistence.rename(columns={"source_permno": "X_permno", "target_permno": "Y_permno"})
        meta = meta.merge(persistence, on=["X_permno", "Y_permno"], how="left")
    else:
        meta["appearance_ratio"] = np.nan
        meta["max_consecutive_snapshots"] = np.nan

    hub_source = dynamic_edges_df.rename(columns={"source_permno": "X_permno"}).copy() if dynamic_edges_df is not None else pd.DataFrame()
    hub_scores = compute_source_hub_scores(hub_source, source_col="X_permno", strength_col="strength") if len(hub_source) else pd.DataFrame(columns=["X_permno", "source_out_degree", "source_out_strength"])
    meta = annotate_edge_bucket_membership(
        meta,
        persistent_min=NEURAL_AWARD_PERSISTENT_MIN,
        transient_max=NEURAL_AWARD_TRANSIENT_MAX,
        strength_col="strength",
        hub_score_df=hub_scores,
        source_col="X_permno",
    )
    meta["cluster_pair"] = meta["source_cluster"].astype(str) + "->" + meta["target_cluster"].astype(str)
    meta["persistence_bucket"] = np.where(meta.get("bucket_persistent", False), "Persistent", np.where(meta.get("bucket_transient", False), "Transient", "Middle"))
    meta["hub_bucket"] = np.where(meta.get("bucket_hub_led", False), "HubLed", np.where(meta.get("bucket_non_hub_led", False), "NonHubLed", "Middle"))
    return meta


def _build_neural_pipeline(method_key, spec, p_thresh, lag_min=None, lag_max=None):
    lag_min_use = int(spec["lag_min"] if lag_min is None else lag_min)
    lag_max_use = int(spec["lag_max"] if lag_max is None else lag_max)
    threshold_use = float(p_thresh)
    builder_kwargs = dict(spec["builder_kwargs"])
    pair_shard_index, pair_shard_count = resolve_neural_pair_shard(
        builder_kwargs.get("pair_shard_index"),
        builder_kwargs.get("pair_shard_count"),
    )
    builder_kwargs.setdefault("pair_shard_index", pair_shard_index)
    builder_kwargs.setdefault("pair_shard_count", pair_shard_count)
    builder_kwargs["lag_min"] = lag_min_use
    builder_kwargs["lag_max"] = lag_max_use
    builder_kwargs["p_thresh"] = threshold_use
    metadata_builder_kwargs = {k: v for k, v in builder_kwargs.items() if k != "device"}
    base_meta = {
        "method": method_key,
        "data_path": DATA_PATH,
        "identity_rules": get_security_identity_cache_metadata(),
        "train_start": str(pd.Timestamp(train_start).date()),
        "train_end": str(pd.Timestamp(train_end).date()),
        "asset_ids": sorted(map(int, pd.Index(universe_permnos).astype(int).tolist())),
        "builder_kwargs": _cache_jsonable(metadata_builder_kwargs),
    }

    raw_edges, _ = cache_result(
        namespace=method_key,
        stage="raw_train_edges",
        metadata=base_meta,
        compute_fn=lambda: spec["builder"](train_df, universe_permnos, **builder_kwargs),
    )

    pcmci_meta = {
        **base_meta,
        "pcmci_method": PCMCI_METHOD,
        "pcmci_plus_tau_max": int(PCMCI_PLUS_TAU_MAX),
        "pcmci_plus_alpha": float(PCMCI_PLUS_ALPHA),
        "pcmci_plus_pc_alpha": float(PCMCI_PLUS_PC_ALPHA),
        "fallback_alpha": float(PCMCI_ALPHA),
        "fallback_rho_min": float(PCMCI_RHO_MIN),
        "raw_edge_count": int(len(raw_edges)),
    }
    pcmci_edges, _, _, _ = cache_result(
        namespace=method_key,
        stage="pcmci_train_filter",
        metadata=pcmci_meta,
        compute_fn=lambda: apply_pcmci_stage_filter(
            raw_edges,
            train_df,
            universe_permnos,
            ret_col=RET_COL,
            method=PCMCI_METHOD,
            pcmci_plus_tau_max=PCMCI_PLUS_TAU_MAX,
            pcmci_plus_alpha=PCMCI_PLUS_ALPHA,
            pcmci_plus_pc_alpha=PCMCI_PLUS_PC_ALPHA,
            fallback_alpha=PCMCI_ALPHA,
            fallback_rho_min=PCMCI_RHO_MIN,
        ),
    )

    ete_meta = {
        **pcmci_meta,
        "lag_col": spec["lag_col"],
        "ete_n_bins": int(ETE_N_BINS),
        "ete_n_shuffles": int(ETE_N_SHUFFLES),
        "ete_alpha": float(ETE_ALPHA),
        "ete_surrogate": ETE_SURROGATE,
        "max_te_lag": int(MAX_TE_LAG) if MAX_TE_LAG is not None else None,
        "pcmci_edge_count": int(len(pcmci_edges)),
    }
    ete_edges, ete_all_edges = cache_result(
        namespace=method_key,
        stage="ete_train_filter",
        metadata=ete_meta,
        compute_fn=lambda: add_ete_to_edges(
            pcmci_edges,
            train_df,
            lag_col=spec["lag_col"],
            n_bins=ETE_N_BINS,
            n_shuffles=ETE_N_SHUFFLES,
            ete_alpha=ETE_ALPHA,
            surrogate=ETE_SURROGATE,
            ret_col=RET_COL,
            max_te_lag=MAX_TE_LAG,
        ),
    )

    edges_for_dtw = ete_edges if USE_ETE_FILTER else ete_all_edges
    dtw_meta = {
        **ete_meta,
        "use_ete_filter": bool(USE_ETE_FILTER),
        "dtw_input_edges": int(len(edges_for_dtw)),
        "dtw_lag_min": int(DTW_LAG_MIN),
        "dtw_lag_max": int(DTW_LAG_MAX),
        "knn_k": int(KNN_K),
        "knn_test_frac": float(KNN_TEST_FRAC),
    }
    dtw_edges, _ = cache_result(
        namespace=method_key,
        stage="dtw_train_lags",
        metadata=dtw_meta,
        compute_fn=lambda: add_dtw_knn_lag(
            edges_for_dtw,
            train_df,
            lag_min=DTW_LAG_MIN,
            lag_max=DTW_LAG_MAX,
            k_neighbors=KNN_K,
            test_frac=KNN_TEST_FRAC,
            ret_col=RET_COL,
        ),
    )
    final_edges = coerce_edges_for_trading(dtw_edges)
    return {
        "raw": coerce_edges_for_trading(raw_edges),
        "pcmci": coerce_edges_for_trading(pcmci_edges),
        "ete": coerce_edges_for_trading(ete_edges),
        "dtw": final_edges,
        "final": final_edges,
    }

def _build_neural_subset_bundle_from_source(source_bundle,
                                            subset_edges_df,
                                            portfolio_label,
                                            slice_to_test=True):
    if source_bundle is None:
        return None

    source_edge_table = coerce_edges_for_trading(source_bundle.get("edge_table", pd.DataFrame())).copy()
    subset_edge_table = coerce_edges_for_trading(subset_edges_df).copy()
    if source_edge_table.empty or subset_edge_table.empty:
        return None

    source_edge_table["edge_label"] = source_edge_table["X_permno"].astype(str) + "->" + source_edge_table["Y_permno"].astype(str)
    subset_edge_table["edge_label"] = subset_edge_table["X_permno"].astype(str) + "->" + subset_edge_table["Y_permno"].astype(str)
    source_lag_map = {
        (int(row.X_permno), int(row.Y_permno)): int(row.best_lag)
        for row in source_edge_table.drop_duplicates(subset=["X_permno", "Y_permno"]).itertuples(index=False)
    }

    source_after = source_bundle.get("pair_returns_after_cost", {})
    source_before = source_bundle.get("pair_returns_before_cost", {})
    source_details = source_bundle.get("pair_details", {})
    selected_after = {}
    selected_before = {}
    selected_details = {}
    edge_rows = []

    for row in subset_edge_table.itertuples(index=False):
        key = (int(row.X_permno), int(row.Y_permno))
        lag = int(row.best_lag)
        if int(source_lag_map.get(key, -1)) != lag:
            return None

        detail = source_details.get(key)
        after_series = source_after.get(key)
        before_series = source_before.get(key)
        if detail is None or after_series is None or before_series is None:
            return None

        selected_after[key] = pd.Series(after_series, dtype=float).copy()
        selected_before[key] = pd.Series(before_series, dtype=float).copy()
        selected_details[key] = pd.DataFrame(detail).copy()
        edge_rows.append({
            "X_permno": key[0],
            "Y_permno": key[1],
            "best_lag": lag,
            "edge_label": f"{key[0]}->{key[1]}",
        })

    if not selected_after:
        return None

    strat_mat_after = _pair_return_dict_to_matrix(selected_after).dropna(how="all")
    strat_mat_before = _pair_return_dict_to_matrix(selected_before).dropna(how="all")
    if strat_mat_after.empty or strat_mat_before.empty:
        return None

    portfolio_after_cost = strat_mat_after.mean(axis=1)
    portfolio_before_cost = strat_mat_before.mean(axis=1)
    portfolio_after_cost.name = f"{portfolio_label}_AfterCost"
    portfolio_before_cost.name = f"{portfolio_label}_BeforeCost"

    diagnostics = compute_equal_weight_portfolio_diagnostics(selected_details)
    benchmarks = {
        name: pd.Series(series, dtype=float).copy()
        for name, series in source_bundle.get("benchmarks", {}).items()
    }
    eval_index = (
        portfolio_after_cost.index
        .intersection(portfolio_before_cost.index)
        .intersection(diagnostics["turnover"].index)
        .intersection(diagnostics["active_edges"].index)
    )
    for series in benchmarks.values():
        eval_index = eval_index.intersection(pd.Series(series, dtype=float).index)
    if len(eval_index) == 0:
        return None

    benchmarks = {name: pd.Series(series, dtype=float).loc[eval_index].copy() for name, series in benchmarks.items()}
    if "buyhold_equalweight_universe_rebalanced" in benchmarks and "buyhold_equalweight_universe" not in benchmarks:
        benchmarks["buyhold_equalweight_universe"] = benchmarks["buyhold_equalweight_universe_rebalanced"].rename("BuyHold_EqualWeight_Universe")

    bundle = {
        "portfolio_after_cost": portfolio_after_cost.loc[eval_index].copy(),
        "portfolio_before_cost": portfolio_before_cost.loc[eval_index].copy(),
        "portfolio_turnover": diagnostics["turnover"].loc[eval_index].copy(),
        "portfolio_active_edges": diagnostics["active_edges"].loc[eval_index].copy(),
        "benchmarks": benchmarks,
        "pair_returns_after_cost": selected_after,
        "pair_returns_before_cost": selected_before,
        "pair_details": selected_details,
        "edge_table": pd.DataFrame(edge_rows),
        "portfolio_metadata": {
            "reuse_mode": "subset_from_source_bundle",
            "source_edge_count": int(len(source_edge_table)),
            "selected_edge_count": int(len(edge_rows)),
        },
    }
    return _slice_neural_bundle_to_test(bundle) if slice_to_test else bundle


def _build_neural_bundle_reuse_or_rebuild(edges_df,
                                          spec,
                                          portfolio_label,
                                          source_bundle=None,
                                          half_spread_bps_override=None,
                                          slice_to_test=True):
    if source_bundle is not None and half_spread_bps_override is None:
        reused_bundle = _build_neural_subset_bundle_from_source(
            source_bundle,
            edges_df,
            portfolio_label=portfolio_label,
            slice_to_test=slice_to_test,
        )
        if reused_bundle is not None:
            return reused_bundle
    return _build_neural_bundle(
        edges_df,
        signal_mode=spec["signal_mode"],
        signal_config=spec["signal_config"],
        portfolio_label=portfolio_label,
        half_spread_bps_override=half_spread_bps_override,
        slice_to_test=slice_to_test,
    )


def _evaluate_neural_stress_bundle(edges_df, spec, excluded_assets=None, excluded_edge_labels=None, half_spread_bps_override=None, source_bundle=None):
    edge_view = spec["metadata_builder"](edges_df)
    if excluded_assets is not None:
        excluded_assets = {int(x) for x in excluded_assets}
        edge_view = edge_view.loc[(~edge_view["X_permno"].isin(excluded_assets)) & (~edge_view["Y_permno"].isin(excluded_assets))].copy()
    if excluded_edge_labels is not None:
        excluded_edge_labels = set(excluded_edge_labels)
        edge_view = edge_view.loc[~edge_view["edge_label"].isin(excluded_edge_labels)].copy()
    if edge_view.empty:
        return None
    return _build_neural_bundle_reuse_or_rebuild(
        edge_view,
        spec,
        portfolio_label=f"{spec['label']}_Stress",
        source_bundle=source_bundle,
        half_spread_bps_override=half_spread_bps_override,
    )


def _plot_neural_pipeline_diagram(title):
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.axis("off")
    boxes = [
        (0.02, 0.2, 0.14, 0.6, "Discovery\n(Neural)"),
        (0.20, 0.2, 0.14, 0.6, "PCMCI\nFilter"),
        (0.38, 0.2, 0.14, 0.6, "ETE\nFilter"),
        (0.56, 0.2, 0.14, 0.6, "DTW/KNN\nLag"),
        (0.74, 0.2, 0.14, 0.6, "Signal +\nPortfolio"),
    ]
    for x, y, w, h, label in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor="#eef7ec", edgecolor="#2e6f3e", linewidth=2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=11, weight="bold")
    for left, right in zip(boxes[:-1], boxes[1:]):
        ax.annotate("", xy=(right[0], 0.5), xytext=(left[0] + left[2], 0.5), arrowprops=dict(arrowstyle="->", lw=2, color="#2e6f3e"))
    ax.set_title(title, fontsize=14, weight="bold")
    plt.show()


def _run_neural_award_analysis(spec):
    label = spec["label"]
    _plot_neural_pipeline_diagram(f"{label} Thesis Research Pipeline")

    final_bundle_full = _build_neural_bundle(
        spec["final_edges"],
        signal_mode=spec["signal_mode"],
        signal_config=spec["signal_config"],
        portfolio_label=label,
        slice_to_test=False,
    )
    final_bundle = _slice_neural_bundle_to_test(final_bundle_full)
    markowitz_bundle = _build_neural_markowitz_bundle(final_bundle_full)
    markowitz_available = bool(markowitz_bundle.get("available", True))
    if not markowitz_available:
        print(f"{label} Markowitz skipped: {markowitz_bundle.get('reason', 'Markowitz unavailable.')}")

    lagged_corr_edges = build_lagged_crosscorr_edges(
        train_df,
        universe_permnos,
        lag_min=spec["lag_min"],
        lag_max=spec["lag_max"],
        target_edge_count=len(coerce_edges_for_trading(spec["final_edges"])),
        ret_col=RET_COL,
    )
    lagged_corr_overlap = summarize_edge_overlap(
        spec["final_edges"],
        lagged_corr_edges,
        include_lag=False,
        reference_label=f"{label}_Final",
        comparison_label="LaggedCorr",
    )
    lagged_corr_bundle = _build_neural_bundle(
        lagged_corr_edges,
        signal_mode=spec["signal_mode"],
        signal_config=spec["signal_config"],
        portfolio_label=f"{label}_LaggedCorr",
    )

    reverse_edges = build_reverse_edge_table(spec["final_edges"])
    reverse_overlap = summarize_edge_overlap(
        spec["final_edges"],
        reverse_edges,
        include_lag=True,
        reference_label=f"{label}_Final",
        comparison_label="ReverseEdge",
    )
    reverse_bundle = _build_neural_bundle(
        reverse_edges,
        signal_mode=spec["signal_mode"],
        signal_config=spec["signal_config"],
        portfolio_label=f"{label}_ReverseEdge",
    )

    random_baseline = build_generic_random_pair_baseline(
        trade_input_df,
        reference_edges_df=spec["final_edges"],
        asset_ids=universe_permnos,
        pair_builder=build_pair_strategy_returns,
        train_df=train_df,
        ret_col=RET_COL,
        signal_mode=spec["signal_mode"],
        signal_threshold_quantile=SIGNAL_THRESHOLD_QUANTILE,
        execution_delay=EXECUTION_DELAY,
        use_short=ALLOW_SHORT,
        half_spread_bps=HALF_SPREAD_BPS,
        commission_bps=COMMISSION_BPS,
        slippage_bps=SLIPPAGE_BPS,
        signal_config=spec["signal_config"],
        n_trials=RANDOM_PAIR_N_TRIALS,
        seed=RANDOM_PAIR_SEED,
    )
    random_series_after = _slice_neural_series_to_test(random_baseline["portfolio_after_cost_mean"])
    random_series_before = _slice_neural_series_to_test(random_baseline["portfolio_before_cost_mean"])
    random_turnover = _slice_neural_series_to_test(random_baseline["portfolio_turnover_mean"])
    random_active = _slice_neural_series_to_test(random_baseline["portfolio_active_edges_mean"])

    series_map = {
        f"{label}_AfterCost": final_bundle["portfolio_after_cost"],
        f"{label}_BeforeCost": final_bundle["portfolio_before_cost"],
        "BuyHold_Followers": final_bundle["benchmarks"]["buyhold_followers"],
        "BuyHold_EqualWeight_Universe_Rebalanced": final_bundle["benchmarks"]["buyhold_equalweight_universe_rebalanced"],
        "BuyHold_EqualWeight_Universe_Static": final_bundle["benchmarks"]["buyhold_equalweight_universe_static"],
        "LaggedCorr_AfterCost": lagged_corr_bundle["portfolio_after_cost"],
        "LaggedCorr_BeforeCost": lagged_corr_bundle["portfolio_before_cost"],
        "ReverseEdge_AfterCost": reverse_bundle["portfolio_after_cost"],
        "ReverseEdge_BeforeCost": reverse_bundle["portfolio_before_cost"],
        "RandomPairs_AfterCost_Mean": random_series_after,
        "RandomPairs_BeforeCost_Mean": random_series_before,
    }
    if markowitz_available:
        series_map[f"{label}_Markowitz_AfterCost"] = markowitz_bundle["portfolio_after_cost"]
        series_map[f"{label}_Markowitz_BeforeCost"] = markowitz_bundle["portfolio_before_cost"]
    if "buyhold_volcluster_matched" in final_bundle["benchmarks"]:
        series_map["BuyHold_VolClusterMatched"] = final_bundle["benchmarks"]["buyhold_volcluster_matched"]

    turnover_map = {
        f"{label}_AfterCost": final_bundle["portfolio_turnover"],
        f"{label}_BeforeCost": final_bundle["portfolio_turnover"],
        "LaggedCorr_AfterCost": lagged_corr_bundle["portfolio_turnover"],
        "LaggedCorr_BeforeCost": lagged_corr_bundle["portfolio_turnover"],
        "ReverseEdge_AfterCost": reverse_bundle["portfolio_turnover"],
        "ReverseEdge_BeforeCost": reverse_bundle["portfolio_turnover"],
        "RandomPairs_AfterCost_Mean": random_turnover,
        "RandomPairs_BeforeCost_Mean": random_turnover,
    }
    if markowitz_available:
        turnover_map[f"{label}_Markowitz_AfterCost"] = markowitz_bundle["portfolio_turnover"]
        turnover_map[f"{label}_Markowitz_BeforeCost"] = markowitz_bundle["portfolio_turnover"]
    active_map = {
        f"{label}_AfterCost": final_bundle["portfolio_active_edges"],
        f"{label}_BeforeCost": final_bundle["portfolio_active_edges"],
        "LaggedCorr_AfterCost": lagged_corr_bundle["portfolio_active_edges"],
        "LaggedCorr_BeforeCost": lagged_corr_bundle["portfolio_active_edges"],
        "ReverseEdge_AfterCost": reverse_bundle["portfolio_active_edges"],
        "ReverseEdge_BeforeCost": reverse_bundle["portfolio_active_edges"],
        "RandomPairs_AfterCost_Mean": random_active,
        "RandomPairs_BeforeCost_Mean": random_active,
    }
    if markowitz_available:
        active_map[f"{label}_Markowitz_AfterCost"] = markowitz_bundle["portfolio_active_edges"]
        active_map[f"{label}_Markowitz_BeforeCost"] = markowitz_bundle["portfolio_active_edges"]

    common_index, series_map_aligned, turnover_map_aligned, active_map_aligned = _align_neural_series_family(series_map, turnover_map=turnover_map, active_map=active_map)
    metrics_table = build_metrics_table_from_series(series_map_aligned, turnover_map=turnover_map_aligned, active_edge_map=active_map_aligned)

    bootstrap_summary = pd.concat(
        [
            bootstrap_series_metric_summary(
                series,
                turnover=turnover_map_aligned.get(name),
                block_length=NEURAL_AWARD_BOOTSTRAP_BLOCK,
                n_resamples=NEURAL_AWARD_BOOTSTRAP_RESAMPLES,
                seed=NEURAL_AWARD_BOOTSTRAP_SEED,
                label=name,
            )
            for name, series in series_map_aligned.items()
        ],
        ignore_index=True,
    )
    bootstrap_diff_frames = [
        bootstrap_performance_difference(
            series_map_aligned[f"{label}_AfterCost"],
            series_map_aligned["LaggedCorr_AfterCost"],
            block_length=NEURAL_AWARD_BOOTSTRAP_BLOCK,
            n_resamples=NEURAL_AWARD_BOOTSTRAP_RESAMPLES,
            seed=NEURAL_AWARD_BOOTSTRAP_SEED,
            lhs_label=f"{label}_AfterCost",
            rhs_label="LaggedCorr_AfterCost",
        ),
        bootstrap_performance_difference(
            series_map_aligned[f"{label}_AfterCost"],
            series_map_aligned["RandomPairs_AfterCost_Mean"],
            block_length=NEURAL_AWARD_BOOTSTRAP_BLOCK,
            n_resamples=NEURAL_AWARD_BOOTSTRAP_RESAMPLES,
            seed=NEURAL_AWARD_BOOTSTRAP_SEED,
            lhs_label=f"{label}_AfterCost",
            rhs_label="RandomPairs_AfterCost_Mean",
        ),
        bootstrap_performance_difference(
            series_map_aligned[f"{label}_AfterCost"],
            series_map_aligned["ReverseEdge_AfterCost"],
            block_length=NEURAL_AWARD_BOOTSTRAP_BLOCK,
            n_resamples=NEURAL_AWARD_BOOTSTRAP_RESAMPLES,
            seed=NEURAL_AWARD_BOOTSTRAP_SEED,
            lhs_label=f"{label}_AfterCost",
            rhs_label="ReverseEdge_AfterCost",
        ),
    ]
    if markowitz_available:
        bootstrap_diff_frames.append(
            bootstrap_performance_difference(
                series_map_aligned[f"{label}_Markowitz_AfterCost"],
                series_map_aligned[f"{label}_AfterCost"],
                block_length=NEURAL_AWARD_BOOTSTRAP_BLOCK,
                n_resamples=NEURAL_AWARD_BOOTSTRAP_RESAMPLES,
                seed=NEURAL_AWARD_BOOTSTRAP_SEED,
                lhs_label=f"{label}_Markowitz_AfterCost",
                rhs_label=f"{label}_AfterCost",
            )
        )
    bootstrap_diff_table = pd.concat(bootstrap_diff_frames, ignore_index=True)
    break_even_table = pd.DataFrame(
        [
            {
                "comparison": "vs_BuyHold_EqualWeight_Universe_Rebalanced",
                **compute_break_even_cost(
                    series_map_aligned[f"{label}_AfterCost"],
                    turnover_map_aligned[f"{label}_AfterCost"],
                    series_map_aligned["BuyHold_EqualWeight_Universe_Rebalanced"],
                    metric="total_return",
                    max_extra_bps=NEURAL_AWARD_BREAK_EVEN_MAX_BPS,
                ),
            },
            {
                "comparison": "vs_BuyHold_EqualWeight_Universe_Static",
                **compute_break_even_cost(
                    series_map_aligned[f"{label}_AfterCost"],
                    turnover_map_aligned[f"{label}_AfterCost"],
                    series_map_aligned["BuyHold_EqualWeight_Universe_Static"],
                    metric="total_return",
                    max_extra_bps=NEURAL_AWARD_BREAK_EVEN_MAX_BPS,
                ),
            },
            {
                "comparison": "vs_LaggedCorr_AfterCost",
                **compute_break_even_cost(
                    series_map_aligned[f"{label}_AfterCost"],
                    turnover_map_aligned[f"{label}_AfterCost"],
                    series_map_aligned["LaggedCorr_AfterCost"],
                    metric="total_return",
                    max_extra_bps=NEURAL_AWARD_BREAK_EVEN_MAX_BPS,
                ),
            },
        ]
    )

    final_edge_metadata = spec["metadata_builder"](spec["final_edges"])
    attribution_table = build_edge_attribution_table(final_bundle["pair_details"], final_edge_metadata)
    attribution_by_leader = summarize_attribution_by(attribution_table, "X_permno")
    attribution_by_follower = summarize_attribution_by(attribution_table, "Y_permno")
    attribution_by_cluster_pair = summarize_attribution_by(attribution_table, "cluster_pair")
    attribution_by_persistence = summarize_attribution_by(attribution_table, "persistence_bucket")
    attribution_by_hub = summarize_attribution_by(attribution_table, "hub_bucket")
    concentration = compute_concentration_diagnostics(attribution_table)

    edge_bucket_map = build_edge_bucket_table(final_edge_metadata)
    edge_bucket_metrics_rows = []
    parent_cum_pnl = float(final_bundle["portfolio_after_cost"].sum())
    for bucket_label, bucket_edges in edge_bucket_map.items():
        bucket_bundle = _build_neural_bundle_reuse_or_rebuild(
            bucket_edges,
            spec,
            portfolio_label=f"{label}_{bucket_label}",
            source_bundle=final_bundle_full,
        )
        row = _neural_series_metrics_row(
            bucket_label,
            bucket_edges,
            bucket_bundle["portfolio_after_cost"],
            bucket_bundle["portfolio_before_cost"],
            after_turnover=bucket_bundle["portfolio_turnover"],
            after_active=bucket_bundle["portfolio_active_edges"],
            before_turnover=bucket_bundle["portfolio_turnover"],
            before_active=bucket_bundle["portfolio_active_edges"],
        )
        row["contribution_share_of_parent_pnl"] = float(bucket_bundle["portfolio_after_cost"].sum() / parent_cum_pnl) if abs(parent_cum_pnl) > 1e-12 else np.nan
        edge_bucket_metrics_rows.append(row)
    edge_bucket_metrics = pd.DataFrame(edge_bucket_metrics_rows)
    if len(edge_bucket_metrics):
        edge_bucket_metrics = edge_bucket_metrics.sort_values("after_sharpe", ascending=False).reset_index(drop=True)

    ablation_rows = []
    for stage_label, stage_edges in spec["stage_map"].items():
        if len(coerce_edges_for_trading(stage_edges)) == 0:
            continue
        stage_bundle = _build_neural_bundle_reuse_or_rebuild(
            stage_edges,
            spec,
            portfolio_label=f"{label}_{stage_label}",
            source_bundle=final_bundle_full,
        )
        ablation_rows.append(
            _neural_series_metrics_row(
                stage_label,
                stage_edges,
                stage_bundle["portfolio_after_cost"],
                stage_bundle["portfolio_before_cost"],
                after_turnover=stage_bundle["portfolio_turnover"],
                after_active=stage_bundle["portfolio_active_edges"],
                before_turnover=stage_bundle["portfolio_turnover"],
                before_active=stage_bundle["portfolio_active_edges"],
            )
        )
    ablation_rows.append(
        _neural_series_metrics_row(
            "Final_EqualWeight",
            spec["final_edges"],
            final_bundle["portfolio_after_cost"],
            final_bundle["portfolio_before_cost"],
            after_turnover=final_bundle["portfolio_turnover"],
            after_active=final_bundle["portfolio_active_edges"],
            before_turnover=final_bundle["portfolio_turnover"],
            before_active=final_bundle["portfolio_active_edges"],
        )
    )
    if markowitz_available:
        ablation_rows.append(
            _neural_series_metrics_row(
                "Final_Markowitz",
                spec["final_edges"],
                markowitz_bundle["portfolio_after_cost"],
                markowitz_bundle["portfolio_before_cost"],
                after_turnover=markowitz_bundle["portfolio_turnover"],
                after_active=markowitz_bundle["portfolio_active_edges"],
                before_turnover=markowitz_bundle["portfolio_turnover"],
                before_active=markowitz_bundle["portfolio_active_edges"],
            )
        )
    ablation_table = pd.DataFrame(ablation_rows)

    snapshot_metrics_award = augment_dynamic_snapshot_metrics(
        spec["snapshot_metrics"],
        spec["dynamic_edges"],
        spec["edge_persistence"],
        persistent_threshold=NEURAL_AWARD_PERSISTENT_MIN,
    )
    dynamic_forward = evaluate_dynamic_forward_performance(
        clean_df,
        spec["rolling_windows"],
        spec["dynamic_edges"],
        pair_builder=build_pair_strategy_returns,
        train_ret_col=RET_COL,
        signal_mode=spec["signal_mode"],
        signal_threshold_quantile=SIGNAL_THRESHOLD_QUANTILE,
        execution_delay=EXECUTION_DELAY,
        use_short=ALLOW_SHORT,
        half_spread_bps=HALF_SPREAD_BPS,
        commission_bps=COMMISSION_BPS,
        slippage_bps=SLIPPAGE_BPS,
        signal_config=spec["signal_config"],
        forward_length=NEURAL_AWARD_FORWARD_LENGTH,
        post_cpu_workers=NEURAL_POST_CPU_WORKERS,
        post_cpu_backend=NEURAL_POST_CPU_BACKEND,
    )
    snapshot_performance = snapshot_metrics_award.merge(dynamic_forward, on=["window_id", "snapshot_date"], how="left")
    conditional_performance = build_conditional_performance_table(
        snapshot_performance,
        ["density_fixed", "backbone_share", "jaccard_to_previous", "leader_hhi", "cross_cluster_share"],
    )

    backbone_edges = spec["dynamic_edges"].merge(
        spec["edge_persistence"].loc[:, ["source_permno", "target_permno", "appearance_ratio"]],
        on=["source_permno", "target_permno"],
        how="left",
    )
    backbone_edges = backbone_edges.loc[backbone_edges["appearance_ratio"] >= NEURAL_AWARD_PERSISTENT_MIN].drop_duplicates(subset=["source_permno", "target_permno"])
    if len(backbone_edges):
        backbone_graph = build_directed_network(spec["nodes_base"], backbone_edges)
        backbone_summary = summarize_directed_network(backbone_graph)
        _ = plot_analysis_network(
            backbone_graph,
            title=f"Persistent {label} Backbone Network (appearance >= {NEURAL_AWARD_PERSISTENT_MIN:.2f})",
        )
    else:
        backbone_summary = pd.DataFrame()

    leave_one_asset_rows = []
    for permno in sorted(map(int, universe_permnos)):
        stress_bundle = _evaluate_neural_stress_bundle(spec["final_edges"], spec, excluded_assets={permno}, source_bundle=final_bundle_full)
        if stress_bundle is None:
            continue
        leave_one_asset_rows.append(
            {"removed_asset": int(permno), **compute_extended_metrics(stress_bundle["portfolio_after_cost"], turnover=stress_bundle["portfolio_turnover"], active_edges=stress_bundle["portfolio_active_edges"])}
        )
    leave_one_asset_table = pd.DataFrame(leave_one_asset_rows)
    if len(leave_one_asset_table) and "ann_return" in leave_one_asset_table.columns:
        leave_one_asset_table = leave_one_asset_table.sort_values("ann_return", ascending=False).reset_index(drop=True)

    top_contributor_edge = attribution_table.iloc[0]["edge_label"] if len(attribution_table) else None
    if top_contributor_edge is not None:
        leave_top_edge_bundle = _evaluate_neural_stress_bundle(spec["final_edges"], spec, excluded_edge_labels={top_contributor_edge}, source_bundle=final_bundle_full)
        if leave_top_edge_bundle is None:
            leave_top_edge_table = pd.DataFrame(
                [{
                    "removed_edge": top_contributor_edge,
                    "available": False,
                    "reason": "No viable portfolio remained after removing the top-contributor edge.",
                }]
            )
        else:
            leave_top_edge_table = pd.DataFrame(
                [{
                    "removed_edge": top_contributor_edge,
                    "available": True,
                    **compute_extended_metrics(leave_top_edge_bundle["portfolio_after_cost"], turnover=leave_top_edge_bundle["portfolio_turnover"], active_edges=leave_top_edge_bundle["portfolio_active_edges"]),
                }]
            )
    else:
        leave_top_edge_table = pd.DataFrame()

    top_leader = int(final_edge_metadata["X_permno"].value_counts().idxmax()) if len(final_edge_metadata) else None
    if top_leader is not None:
        leave_top_leader_bundle = _evaluate_neural_stress_bundle(spec["final_edges"], spec, excluded_assets={top_leader}, source_bundle=final_bundle_full)
        if leave_top_leader_bundle is None:
            leave_top_leader_table = pd.DataFrame(
                [{
                    "removed_leader": top_leader,
                    "available": False,
                    "reason": "No viable portfolio remained after removing the top leader.",
                }]
            )
        else:
            leave_top_leader_table = pd.DataFrame(
                [{
                    "removed_leader": top_leader,
                    "available": True,
                    **compute_extended_metrics(leave_top_leader_bundle["portfolio_after_cost"], turnover=leave_top_leader_bundle["portfolio_turnover"], active_edges=leave_top_leader_bundle["portfolio_active_edges"]),
                }]
            )
    else:
        leave_top_leader_table = pd.DataFrame()

    cost_sweep_rows = []
    for extra_bps in NEURAL_AWARD_COST_SWEEP_BPS:
        bundle = _build_neural_bundle(
            spec["final_edges"],
            signal_mode=spec["signal_mode"],
            signal_config=spec["signal_config"],
            portfolio_label=f"{label}_Cost_{extra_bps:g}",
            half_spread_bps_override=float(extra_bps),
        )
        cost_sweep_rows.append(
            {
                "one_way_half_spread_bps": float(extra_bps),
                **compute_extended_metrics(bundle["portfolio_after_cost"], turnover=bundle["portfolio_turnover"], active_edges=bundle["portfolio_active_edges"]),
            }
        )
    cost_sweep_table = pd.DataFrame(cost_sweep_rows)

    threshold_sweep_rows = []
    threshold_shard_index, threshold_shard_count = resolve_neural_sweep_shard("threshold")
    threshold_grid = _slice_items_for_shard(list(spec["threshold_grid"]), threshold_shard_index, threshold_shard_count)
    if spec["run_threshold_sweep"]:
        for threshold in threshold_grid:
            pipeline = _build_neural_pipeline(spec["key"], spec, threshold)
            if len(pipeline["final"]) == 0:
                continue
            bundle = _build_neural_bundle(
                pipeline["final"],
                signal_mode=spec["signal_mode"],
                signal_config=spec["signal_config"],
                portfolio_label=f"{label}_Threshold_{threshold:.3f}",
            )
            threshold_sweep_rows.append(
                {
                    f"{spec['key']}_p_thresh": float(threshold),
                    "raw_edges": int(len(pipeline["raw"])),
                    "pcmci_edges": int(len(pipeline["pcmci"])),
                    "ete_edges": int(len(pipeline["ete"])),
                    "final_edges": int(len(pipeline["final"])),
                    "threshold_shard_index": int(threshold_shard_index),
                    "threshold_shard_count": int(threshold_shard_count),
                    **compute_extended_metrics(bundle["portfolio_after_cost"], turnover=bundle["portfolio_turnover"], active_edges=bundle["portfolio_active_edges"]),
                }
            )
    threshold_sweep_table = pd.DataFrame(threshold_sweep_rows)

    lag_sweep_rows = []
    lag_shard_index, lag_shard_count = resolve_neural_sweep_shard("lag")
    lag_grid_items = _slice_items_for_shard(list(spec["lag_grid"].items()), lag_shard_index, lag_shard_count)
    if spec["run_lag_sweep"]:
        for lag_label, (lag_min_use, lag_max_use) in lag_grid_items:
            pipeline = _build_neural_pipeline(spec["key"], spec, spec["base_p_thresh"], lag_min=lag_min_use, lag_max=lag_max_use)
            if len(pipeline["final"]) == 0:
                continue
            bundle = _build_neural_bundle(
                pipeline["final"],
                signal_mode=spec["signal_mode"],
                signal_config=spec["signal_config"],
                portfolio_label=f"{label}_Lag_{lag_label}",
            )
            lag_sweep_rows.append(
                {
                    "lag_grid_label": lag_label,
                    "lag_min": int(lag_min_use),
                    "lag_max": int(lag_max_use),
                    "final_edges": int(len(pipeline["final"])),
                    "lag_shard_index": int(lag_shard_index),
                    "lag_shard_count": int(lag_shard_count),
                    **compute_extended_metrics(bundle["portfolio_after_cost"], turnover=bundle["portfolio_turnover"], active_edges=bundle["portfolio_active_edges"]),
                }
            )
    lag_sweep_table = pd.DataFrame(lag_sweep_rows)

    results = {
        "label": label,
        "series_map_test": series_map_aligned,
        "turnover_map_test": turnover_map_aligned,
        "active_map_test": active_map_aligned,
        "metrics_table": metrics_table,
        "bootstrap_summary": bootstrap_summary,
        "bootstrap_diff_table": bootstrap_diff_table,
        "break_even_table": break_even_table,
        "lagged_corr_edges": lagged_corr_edges,
        "lagged_corr_overlap": lagged_corr_overlap,
        "reverse_overlap": reverse_overlap,
        "final_edge_metadata": final_edge_metadata,
        "ablation_table": ablation_table,
        "dynamic_snapshot_metrics": snapshot_metrics_award,
        "dynamic_forward_table": dynamic_forward,
        "dynamic_snapshot_performance": snapshot_performance,
        "conditional_performance": conditional_performance,
        "attribution_table": attribution_table,
        "attribution_by_leader": attribution_by_leader,
        "attribution_by_follower": attribution_by_follower,
        "attribution_by_cluster_pair": attribution_by_cluster_pair,
        "attribution_by_persistence": attribution_by_persistence,
        "attribution_by_hub": attribution_by_hub,
        "concentration": concentration,
        "edge_bucket_metrics": edge_bucket_metrics,
        "cost_sweep_table": cost_sweep_table,
        "threshold_sweep_table": threshold_sweep_table,
        "threshold_sweep_grid_used": list(threshold_grid),
        "threshold_sweep_shard_index": int(threshold_shard_index),
        "threshold_sweep_shard_count": int(threshold_shard_count),
        "lag_sweep_table": lag_sweep_table,
        "lag_sweep_grid_used": [str(label) for label, _ in lag_grid_items],
        "lag_sweep_shard_index": int(lag_shard_index),
        "lag_sweep_shard_count": int(lag_shard_count),
        "leave_one_asset_table": leave_one_asset_table,
        "leave_top_edge_table": leave_top_edge_table,
        "leave_top_leader_table": leave_top_leader_table,
        "markowitz_available": markowitz_available,
        "markowitz_reason": markowitz_bundle.get("reason", ""),
        "markowitz_weights": markowitz_bundle["weights"],
        "backbone_summary": backbone_summary,
    }

    print(f"==== {label} Benchmark Horse Race ====")
    display(metrics_table)
    print(f"==== {label} Lagged-Correlation Overlap ====")
    display(lagged_corr_overlap)
    print(f"==== {label} Reverse-Edge Overlap ====")
    display(reverse_overlap)
    print(f"==== {label} Ablation Table ====")
    display(ablation_table)
    print(f"==== {label} Bootstrap Summary ====")
    display(bootstrap_summary)
    print(f"==== {label} Bootstrap Differences ====")
    display(bootstrap_diff_table)
    print(f"==== {label} Break-Even Costs ====")
    display(break_even_table)
    print(f"==== {label} Conditional Dynamic Performance ====")
    display(conditional_performance)
    print(f"==== {label} Edge Bucket Metrics ====")
    display(edge_bucket_metrics)
    print(f"==== {label} Attribution by Leader ====")
    display(attribution_by_leader.head(10))
    print(f"==== {label} Attribution by Cluster Pair ====")
    display(attribution_by_cluster_pair.head(10))
    print(f"==== {label} Concentration Diagnostics ====")
    display(concentration)
    print(f"==== {label} Cost Sweep ====")
    display(cost_sweep_table)
    if len(threshold_sweep_table):
        print(f"==== {label} Threshold Sweep ====")
        display(threshold_sweep_table)
    if len(lag_sweep_table):
        print(f"==== {label} Lag Sweep ====")
        display(lag_sweep_table)
    print(f"==== {label} Leave-One-Asset-Out ====")
    display(leave_one_asset_table)
    if len(leave_top_edge_table):
        print(f"==== {label} Leave-Top-Contributor-Edge-Out ====")
        display(leave_top_edge_table)
    if len(leave_top_leader_table):
        print(f"==== {label} Leave-Top-Leader-Out ====")
        display(leave_top_leader_table)

    award_plot_labels = [
        f"{label}_AfterCost",
        f"{label}_Markowitz_AfterCost",
        "LaggedCorr_AfterCost",
        "ReverseEdge_AfterCost",
        "RandomPairs_AfterCost_Mean",
        "BuyHold_EqualWeight_Universe_Rebalanced",
        "BuyHold_EqualWeight_Universe_Static",
    ]
    _ = plot_cumulative_return_comparison(
        series_map_aligned,
        include_labels=award_plot_labels,
        title=f"Out-of-Sample Cumulative Returns: {label} vs Benchmarks",
        ylabel="Cumulative Growth of $1",
        xlabel="Date",
        legend_title="Portfolio / Benchmark",
    )

    fig, ax = plt.subplots(figsize=(12, 5))
    metric_labels = {
        "density_fixed": "Network density",
        "leader_hhi": "Leader concentration (HHI)",
        "cross_cluster_share": "Cross-cluster edge share",
        "forward_ann_return": "Forward annualized return",
    }
    for metric, pretty_label in metric_labels.items():
        if metric in snapshot_performance.columns:
            ax.plot(snapshot_performance["snapshot_date"], snapshot_performance[metric], linewidth=1.9, label=pretty_label)
    _style_professional_axis(
        ax,
        title=f"Dynamic {label} Structure and Forward Performance",
        xlabel="Snapshot Date",
        ylabel="Metric Value",
        legend=True,
        legend_title="Metric",
        x_is_date=True,
        grid_axis="both",
    )
    fig.tight_layout()
    plt.show()

    return results


# %%
# --- AWARD THESIS ANALYSIS: RNN / Neural ---
rnn_award_device = resolve_torch_device_name(TORCH_DEVICE_PREFERENCE, enable_mps_fallback=TORCH_ENABLE_MPS_FALLBACK)
rnn_signal_config_award = dict(rnn_trading_config) if "rnn_trading_config" in globals() else {
    "hidden_size": RNN_HIDDEN_SIZE,
    "num_layers": RNN_NUM_LAYERS,
    "rnn_type": RNN_TYPE,
    "dropout": RNN_DROPOUT,
    "lr": RNN_LR,
    "weight_decay": RNN_WEIGHT_DECAY,
    "max_epochs": RNN_MAX_EPOCHS,
    "batch_size": RNN_BATCH_SIZE,
    "patience": RNN_PATIENCE,
    "random_state": 42,
    "device": rnn_award_device,
}

rnn_award_spec = {
    "key": "rnn",
    "label": "RNN",
    "final_edges": edges_for_trading_rnn_train,
    "signal_mode": RNN_TRADING_SIGNAL_MODE,
    "signal_config": rnn_signal_config_award,
    "lag_min": RNN_LAG_MIN,
    "lag_max": RNN_LAG_MAX,
    "base_p_thresh": RNN_P_THRESH,
    "builder": build_rnn_granger_edges,
    "builder_kwargs": {
        "ret_col": RET_COL,
        "test_frac": RNN_TEST_FRAC,
        "n_perm": RNN_N_PERM,
        "hidden_size": RNN_HIDDEN_SIZE,
        "num_layers": RNN_NUM_LAYERS,
        "rnn_type": RNN_TYPE,
        "dropout": RNN_DROPOUT,
        "lr": RNN_LR,
        "weight_decay": RNN_WEIGHT_DECAY,
        "max_epochs": RNN_MAX_EPOCHS,
        "batch_size": RNN_BATCH_SIZE,
        "patience": RNN_PATIENCE,
        "min_rel_gain": RNN_MIN_REL_GAIN,
        "random_state": 42,
        "device": rnn_signal_config_award["device"],
    },
    "lag_col": "rnn_best_lag",
    "p_col": "rnn_p",
    "gain_col": "rnn_rel_gain",
    "delta_col": "rnn_delta_mse",
    "stage_map": {
        "Raw": edges_rnn_train,
        "Raw_PCMCI": edges_pcmci_rnn_train,
        "Raw_PCMCI_ETE": edges_ete_rnn_train,
        "Raw_PCMCI_ETE_DTWKNN": edges_dtw_rnn_train,
    },
    "dynamic_edges": edges_rnn_dynamic,
    "rolling_windows": rolling_windows_rnn,
    "snapshot_metrics": rnn_snapshot_metrics,
    "edge_persistence": rnn_edge_persistence,
    "nodes_base": rnn_dynamic_nodes_base,
    "threshold_grid": NEURAL_AWARD_THRESHOLD_GRID_RNN,
    "lag_grid": NEURAL_AWARD_LAG_GRID_RNN,
    "run_threshold_sweep": NEURAL_AWARD_RUN_RNN_THRESHOLD_SWEEP,
    "run_lag_sweep": NEURAL_AWARD_RUN_RNN_LAG_SWEEP,
}
rnn_award_spec["metadata_builder"] = lambda edges_df, spec=rnn_award_spec: _merge_neural_edge_metadata(edges_df, edges_rnn_train, edges_rnn_dynamic, rnn_edge_persistence, spec)

rnn_award_results = _run_neural_award_analysis(rnn_award_spec)

save_named_cache_bundle(
    rnn_award_results,
    "rnn_award_results",
    metadata={
        "label": "RNN",
        "train_start": str(pd.Timestamp(train_start).date()),
        "train_end": str(pd.Timestamp(train_end).date()),
        "test_start": str(pd.Timestamp(test_start).date()),
        "test_end": str(pd.Timestamp(test_end).date()),
        "asset_ids": sorted(map(int, pd.Index(universe_permnos).astype(int).tolist())),
        "run_profile": ACTIVE_RUN_PROFILE,
        "comparison_targets": list(COMPARISON_TARGET_METHODS),
    },
)

rnn_award_main_rows = {
    "RNN_AfterCost": rnn_award_results["metrics_table"].loc["RNN_AfterCost"],
    "BuyHold_EqualWeight_Universe_Rebalanced": rnn_award_results["metrics_table"].loc["BuyHold_EqualWeight_Universe_Rebalanced"],
    "BuyHold_EqualWeight_Universe_Static": rnn_award_results["metrics_table"].loc["BuyHold_EqualWeight_Universe_Static"],
    "LaggedCorr_AfterCost": rnn_award_results["metrics_table"].loc["LaggedCorr_AfterCost"],
    "RandomPairs_AfterCost_Mean": rnn_award_results["metrics_table"].loc["RandomPairs_AfterCost_Mean"],
}
if rnn_award_results.get("markowitz_available"):
    rnn_award_main_rows["RNN_Markowitz_AfterCost"] = rnn_award_results["metrics_table"].loc["RNN_Markowitz_AfterCost"]
rnn_award_main_comparison = pd.DataFrame(rnn_award_main_rows).T

print("==== RNN Main Method Comparison ====")
display(rnn_award_main_comparison)

rnn_award_combined_returns = {
    "RNN_AfterCost": rnn_award_results["series_map_test"]["RNN_AfterCost"],
    "BuyHold_EqualWeight_Universe_Rebalanced": rnn_award_results["series_map_test"]["BuyHold_EqualWeight_Universe_Rebalanced"],
    "BuyHold_EqualWeight_Universe_Static": rnn_award_results["series_map_test"]["BuyHold_EqualWeight_Universe_Static"],
}
if rnn_award_results.get("markowitz_available"):
    rnn_award_combined_returns["RNN_Markowitz_AfterCost"] = rnn_award_results["series_map_test"]["RNN_Markowitz_AfterCost"]
_, rnn_award_combined_returns_aligned, _, _ = _align_neural_series_family(rnn_award_combined_returns)

_ = plot_cumulative_return_comparison(
    rnn_award_combined_returns_aligned,
    include_labels=list(rnn_award_combined_returns_aligned.keys()),
    title="Out-of-Sample Cumulative Returns: RNN / Neural Granger Core Portfolios",
    ylabel="Cumulative Growth of $1",
    xlabel="Date",
    legend_title="Portfolio",
)


# %%
# --- TRADING ROBUSTNESS: NEURAL METHODS ---
DISPLAY_LABEL_MAP.update({
    "RNN_Delay1_AfterCost": "RNN Granger (After Costs, 1-Day Delay)",
    "RNN_Delay1_BeforeCost": "RNN Granger (Before Costs, 1-Day Delay)",
    "RNN_Delay1_Markowitz_AfterCost": "RNN Granger Markowitz (After Costs, 1-Day Delay)",
    "RNN_Delay1_Markowitz_BeforeCost": "RNN Granger Markowitz (Before Costs, 1-Day Delay)",
    "RNN_FollowerControlled_AfterCost": "RNN Granger (Follower-Controlled, After Costs)",
    "RNN_FollowerControlled_BeforeCost": "RNN Granger (Follower-Controlled, Before Costs)",
})


def _neural_edge_key_to_pair_tuple(edge_key):
    if isinstance(edge_key, tuple) and len(edge_key) == 2:
        return int(edge_key[0]), int(edge_key[1])
    edge_label = str(edge_key)
    if "->" not in edge_label:
        raise ValueError(f"Unsupported edge key format: {edge_key!r}")
    source, target = edge_label.split("->", 1)
    return int(source), int(target)



def _neural_edge_distribution_stats(edge_df):
    edge_view = coerce_edges_for_trading(edge_df)
    if len(edge_view) == 0:
        return {
            "edge_count": 0,
            "unique_followers": 0,
            "avg_edges_per_follower": np.nan,
            "max_edges_per_follower": 0,
        }
    follower_counts = edge_view["Y_permno"].astype(int).value_counts().sort_index()
    return {
        "edge_count": int(len(edge_view)),
        "unique_followers": int(edge_view["Y_permno"].nunique()),
        "avg_edges_per_follower": float(follower_counts.mean()) if len(follower_counts) else np.nan,
        "max_edges_per_follower": int(follower_counts.max()) if len(follower_counts) else 0,
    }



def _build_neural_follower_controlled_bundle(source_bundle,
                                             portfolio_label,
                                             half_spread_bps,
                                             commission_bps=0.0,
                                             slippage_bps=0.0):
    edge_table = coerce_edges_for_trading(source_bundle.get("edge_table", pd.DataFrame())).copy()
    pair_details = source_bundle.get("pair_details", {})
    if edge_table.empty or not pair_details:
        raise ValueError("Follower-controlled portfolio requires non-empty pair details and edge metadata.")

    grouped_members = {}
    for edge_key, detail in pair_details.items():
        if detail is None or len(detail) == 0:
            continue
        _, follower_permno = _neural_edge_key_to_pair_tuple(edge_key)
        grouped_members.setdefault(int(follower_permno), []).append(detail.copy())

    if not grouped_members:
        raise ValueError("No usable follower groups were found for the follower-controlled portfolio.")

    one_way_cost_rate = (float(half_spread_bps) + float(commission_bps) + float(slippage_bps)) / 10000.0
    grouped_after = {}
    grouped_before = {}
    grouped_details = {}
    grouped_counts = {}
    base_cols = ["ret_Y", "signal_value", "signal_threshold", "position", "position_held"]

    for follower_permno, member_details in grouped_members.items():
        aligned_frames = []
        member_labels = []
        for member_idx, detail in enumerate(member_details, start=1):
            frame = pd.DataFrame(index=detail.index.copy())
            for col in base_cols:
                if col in detail.columns:
                    frame[col] = pd.to_numeric(detail[col], errors="coerce")
                else:
                    frame[col] = np.nan
            aligned_frames.append(frame)
            member_labels.append(f"member_{member_idx}")

        stacked = pd.concat(aligned_frames, axis=1, keys=member_labels).sort_index()
        follower_detail = pd.DataFrame(index=stacked.index.unique().sort_values())
        for col in base_cols:
            follower_detail[col] = stacked.xs(col, axis=1, level=1).mean(axis=1, skipna=True)

        prev_held = follower_detail["position_held"].shift(1).fillna(0.0)
        curr_held = follower_detail["position_held"].fillna(0.0)
        follower_detail["turnover_units"] = (curr_held - prev_held).abs()
        follower_detail["ret_strategy_gross"] = follower_detail["position_held"] * follower_detail["ret_Y"]
        follower_detail["trading_cost"] = one_way_cost_rate * follower_detail["turnover_units"]
        follower_detail["ret_strategy"] = follower_detail["ret_strategy_gross"] - follower_detail["trading_cost"]
        follower_detail["group_size"] = len(member_details)
        follower_detail["follower_permno"] = int(follower_permno)

        grouped_details[int(follower_permno)] = follower_detail
        grouped_counts[int(follower_permno)] = int(len(member_details))
        grouped_after[int(follower_permno)] = pd.Series(follower_detail["ret_strategy"], dtype=float).rename(f"Follower_{int(follower_permno)}")
        grouped_before[int(follower_permno)] = pd.Series(follower_detail["ret_strategy_gross"], dtype=float).rename(f"Follower_{int(follower_permno)}")

    strat_mat_after = _pair_return_dict_to_matrix(grouped_after).dropna(how="all")
    strat_mat_before = _pair_return_dict_to_matrix(grouped_before).dropna(how="all")
    if strat_mat_after.empty or strat_mat_before.empty:
        raise ValueError("Follower-controlled return matrices are empty after grouping by follower.")

    portfolio_after_cost = strat_mat_after.mean(axis=1)
    portfolio_before_cost = strat_mat_before.mean(axis=1)
    portfolio_after_cost.name = f"{portfolio_label}_AfterCost"
    portfolio_before_cost.name = f"{portfolio_label}_BeforeCost"

    diagnostics = compute_equal_weight_portfolio_diagnostics(grouped_details)
    benchmarks = {name: pd.Series(series, dtype=float).copy() for name, series in source_bundle.get("benchmarks", {}).items()}
    eval_index = (
        portfolio_after_cost.index
        .intersection(portfolio_before_cost.index)
        .intersection(diagnostics["turnover"].index)
        .intersection(diagnostics["active_edges"].index)
    )
    for series in benchmarks.values():
        eval_index = eval_index.intersection(pd.Series(series, dtype=float).index)
    if len(eval_index) == 0:
        raise ValueError("No overlapping dates remain after building the follower-controlled bundle.")

    benchmarks = {name: pd.Series(series, dtype=float).loc[eval_index].copy() for name, series in benchmarks.items()}
    return {
        "portfolio_after_cost": portfolio_after_cost.loc[eval_index].copy(),
        "portfolio_before_cost": portfolio_before_cost.loc[eval_index].copy(),
        "portfolio_turnover": diagnostics["turnover"].loc[eval_index].copy(),
        "portfolio_active_edges": diagnostics["active_edges"].loc[eval_index].copy(),
        "benchmarks": benchmarks,
        "pair_returns_after_cost": grouped_after,
        "pair_returns_before_cost": grouped_before,
        "pair_details": grouped_details,
        "edge_table": edge_table.copy(),
        "portfolio_metadata": {
            "group_mode": "follower_equal_weight",
            "group_sizes": grouped_counts,
        },
    }



def _build_neural_bundle_robust(spec,
                                portfolio_label,
                                execution_delay_override=None,
                                portfolio_weighting_mode="edge_equal_weight",
                                half_spread_bps_override=None,
                                trade_df_override=None,
                                train_df_override=None,
                                slice_to_test=True):
    trade_df_use = trade_input_df if trade_df_override is None else trade_df_override
    train_df_use = train_df if train_df_override is None else train_df_override
    half_spread_use = HALF_SPREAD_BPS if half_spread_bps_override is None else float(half_spread_bps_override)
    execution_delay_use = EXECUTION_DELAY if execution_delay_override is None else int(execution_delay_override)

    raw_bundle = build_strategy_bundle_from_edges(
        trade_df_use,
        spec["final_edges"],
        pair_builder=build_pair_strategy_returns,
        train_df=train_df_use,
        ret_col=RET_COL,
        signal_mode=spec["signal_mode"],
        signal_threshold_quantile=SIGNAL_THRESHOLD_QUANTILE,
        execution_delay=execution_delay_use,
        use_short=ALLOW_SHORT,
        half_spread_bps=half_spread_use,
        commission_bps=COMMISSION_BPS,
        slippage_bps=SLIPPAGE_BPS,
        signal_config=spec["signal_config"],
        benchmark_universe_permnos=universe_permnos,
        asset_cluster_map=asset_cluster_map_neural,
        include_benchmarks=True,
        portfolio_label=portfolio_label,
        post_cpu_workers=NEURAL_POST_CPU_WORKERS,
        post_cpu_backend=NEURAL_POST_CPU_BACKEND,
    )

    if portfolio_weighting_mode == "follower_equal_weight":
        raw_bundle = _build_neural_follower_controlled_bundle(
            raw_bundle,
            portfolio_label=portfolio_label,
            half_spread_bps=half_spread_use,
            commission_bps=COMMISSION_BPS,
            slippage_bps=SLIPPAGE_BPS,
        )
    elif portfolio_weighting_mode != "edge_equal_weight":
        raise ValueError(f"Unsupported portfolio_weighting_mode: {portfolio_weighting_mode}")

    return _slice_neural_bundle_to_test(raw_bundle) if slice_to_test else raw_bundle



def _build_neural_robust_metric_frame(metric_spec):
    series_map = {}
    turnover_map = {}
    active_map = {}
    for label, series, turnover, active in metric_spec:
        if series is None:
            continue
        series_map[label] = pd.Series(series, dtype=float)
        if turnover is not None:
            turnover_map[label] = pd.Series(turnover, dtype=float)
        if active is not None:
            active_map[label] = pd.Series(active, dtype=float)
    if not series_map:
        return pd.DataFrame()
    return build_metrics_table_from_series(series_map, turnover_map=turnover_map, active_edge_map=active_map)



def _build_neural_trading_robustness_row(label,
                                         bundle,
                                         edge_df,
                                         execution_delay,
                                         weighting_mode,
                                         variant_group,
                                         available=True,
                                         reason=""):
    row = {
        "label": label,
        "variant_group": variant_group,
        "execution_delay": int(execution_delay),
        "weighting_mode": str(weighting_mode),
        "available": bool(available),
        "reason": str(reason),
    }
    row.update(_neural_edge_distribution_stats(edge_df))
    after_metrics = compute_extended_metrics(
        bundle.get("portfolio_after_cost"),
        turnover=bundle.get("portfolio_turnover"),
        active_edges=bundle.get("portfolio_active_edges"),
    )
    before_metrics = compute_extended_metrics(
        bundle.get("portfolio_before_cost"),
        turnover=bundle.get("portfolio_turnover"),
        active_edges=bundle.get("portfolio_active_edges"),
    )
    for key, value in after_metrics.items():
        row[f"after_{key}"] = value
    for key, value in before_metrics.items():
        row[f"before_{key}"] = value
    return row



def _extend_neural_results_with_trading_robustness(results, spec):
    label = spec["label"]
    final_edges = spec["final_edges"]

    delay1_bundle_full = _build_neural_bundle_robust(
        spec,
        portfolio_label=f"{label}_Delay1",
        execution_delay_override=1,
        slice_to_test=False,
    )
    delay1_bundle = _slice_neural_bundle_to_test(delay1_bundle_full)
    delay1_markowitz_bundle = _build_neural_markowitz_bundle(delay1_bundle_full)
    delay1_markowitz_available = bool(delay1_markowitz_bundle.get("available", True))
    if not delay1_markowitz_available:
        print(f"{label} Delay-1 Markowitz skipped: {delay1_markowitz_bundle.get('reason', 'Markowitz unavailable.')}")

    follower_controlled_bundle_full = _build_neural_bundle_robust(
        spec,
        portfolio_label=f"{label}_FollowerControlled",
        portfolio_weighting_mode="follower_equal_weight",
        slice_to_test=False,
    )
    follower_controlled_bundle = _slice_neural_bundle_to_test(follower_controlled_bundle_full)

    series_updates = {
        f"{label}_Delay1_AfterCost": delay1_bundle["portfolio_after_cost"],
        f"{label}_Delay1_BeforeCost": delay1_bundle["portfolio_before_cost"],
        f"{label}_FollowerControlled_AfterCost": follower_controlled_bundle["portfolio_after_cost"],
        f"{label}_FollowerControlled_BeforeCost": follower_controlled_bundle["portfolio_before_cost"],
    }
    turnover_updates = {
        f"{label}_Delay1_AfterCost": delay1_bundle["portfolio_turnover"],
        f"{label}_Delay1_BeforeCost": delay1_bundle["portfolio_turnover"],
        f"{label}_FollowerControlled_AfterCost": follower_controlled_bundle["portfolio_turnover"],
        f"{label}_FollowerControlled_BeforeCost": follower_controlled_bundle["portfolio_turnover"],
    }
    active_updates = {
        f"{label}_Delay1_AfterCost": delay1_bundle["portfolio_active_edges"],
        f"{label}_Delay1_BeforeCost": delay1_bundle["portfolio_active_edges"],
        f"{label}_FollowerControlled_AfterCost": follower_controlled_bundle["portfolio_active_edges"],
        f"{label}_FollowerControlled_BeforeCost": follower_controlled_bundle["portfolio_active_edges"],
    }
    if delay1_markowitz_available:
        series_updates.update({
            f"{label}_Delay1_Markowitz_AfterCost": delay1_markowitz_bundle["portfolio_after_cost"],
            f"{label}_Delay1_Markowitz_BeforeCost": delay1_markowitz_bundle["portfolio_before_cost"],
        })
        turnover_updates.update({
            f"{label}_Delay1_Markowitz_AfterCost": delay1_markowitz_bundle["portfolio_turnover"],
            f"{label}_Delay1_Markowitz_BeforeCost": delay1_markowitz_bundle["portfolio_turnover"],
        })
        active_updates.update({
            f"{label}_Delay1_Markowitz_AfterCost": delay1_markowitz_bundle["portfolio_active_edges"],
            f"{label}_Delay1_Markowitz_BeforeCost": delay1_markowitz_bundle["portfolio_active_edges"],
        })

    results.setdefault("series_map_test", {}).update(series_updates)
    results.setdefault("turnover_map_test", {}).update(turnover_updates)
    results.setdefault("active_map_test", {}).update(active_updates)

    robust_metric_frame = _build_neural_robust_metric_frame([
        (f"{label}_Delay1_AfterCost", delay1_bundle["portfolio_after_cost"], delay1_bundle["portfolio_turnover"], delay1_bundle["portfolio_active_edges"]),
        (f"{label}_Delay1_BeforeCost", delay1_bundle["portfolio_before_cost"], delay1_bundle["portfolio_turnover"], delay1_bundle["portfolio_active_edges"]),
        (f"{label}_FollowerControlled_AfterCost", follower_controlled_bundle["portfolio_after_cost"], follower_controlled_bundle["portfolio_turnover"], follower_controlled_bundle["portfolio_active_edges"]),
        (f"{label}_FollowerControlled_BeforeCost", follower_controlled_bundle["portfolio_before_cost"], follower_controlled_bundle["portfolio_turnover"], follower_controlled_bundle["portfolio_active_edges"]),
        *([
            (f"{label}_Delay1_Markowitz_AfterCost", delay1_markowitz_bundle["portfolio_after_cost"], delay1_markowitz_bundle["portfolio_turnover"], delay1_markowitz_bundle["portfolio_active_edges"]),
            (f"{label}_Delay1_Markowitz_BeforeCost", delay1_markowitz_bundle["portfolio_before_cost"], delay1_markowitz_bundle["portfolio_turnover"], delay1_markowitz_bundle["portfolio_active_edges"]),
        ] if delay1_markowitz_available else []),
    ])
    robust_index = list(robust_metric_frame.index)
    results["metrics_table"] = pd.concat(
        [results.get("metrics_table", pd.DataFrame()).drop(index=robust_index, errors="ignore"), robust_metric_frame],
        axis=0,
    )

    robustness_rows = [
        _build_neural_trading_robustness_row(
            f"{label}_Base_EqualWeight",
            {"portfolio_after_cost": results["series_map_test"][f"{label}_AfterCost"], "portfolio_before_cost": results["series_map_test"][f"{label}_BeforeCost"], "portfolio_turnover": results["turnover_map_test"][f"{label}_AfterCost"], "portfolio_active_edges": results["active_map_test"][f"{label}_AfterCost"]},
            final_edges,
            execution_delay=EXECUTION_DELAY,
            weighting_mode="edge_equal_weight",
            variant_group="Base",
        ),
        _build_neural_trading_robustness_row(
            f"{label}_Delay1_EqualWeight",
            delay1_bundle,
            final_edges,
            execution_delay=1,
            weighting_mode="edge_equal_weight",
            variant_group="Delay1",
        ),
        _build_neural_trading_robustness_row(
            f"{label}_FollowerControlled_EqualWeight",
            follower_controlled_bundle,
            final_edges,
            execution_delay=EXECUTION_DELAY,
            weighting_mode="follower_equal_weight",
            variant_group="FollowerControlled",
        ),
    ]
    if results.get("markowitz_available"):
        robustness_rows.append(
            _build_neural_trading_robustness_row(
                f"{label}_Base_Markowitz",
                {"portfolio_after_cost": results["series_map_test"][f"{label}_Markowitz_AfterCost"], "portfolio_before_cost": results["series_map_test"][f"{label}_Markowitz_BeforeCost"], "portfolio_turnover": results["turnover_map_test"][f"{label}_Markowitz_AfterCost"], "portfolio_active_edges": results["active_map_test"][f"{label}_Markowitz_AfterCost"]},
                final_edges,
                execution_delay=EXECUTION_DELAY,
                weighting_mode="markowitz_edge_weight",
                variant_group="Base",
            )
        )
    if delay1_markowitz_available:
        robustness_rows.append(
            _build_neural_trading_robustness_row(
                f"{label}_Delay1_Markowitz",
                delay1_markowitz_bundle,
                final_edges,
                execution_delay=1,
                weighting_mode="markowitz_edge_weight",
                variant_group="Delay1",
            )
        )

    results["trading_robustness_table"] = pd.DataFrame(robustness_rows).set_index("label")
    results["delay1_bundle_test"] = delay1_bundle
    results["delay1_markowitz_bundle_test"] = delay1_markowitz_bundle
    results["follower_controlled_bundle_test"] = follower_controlled_bundle
    results["delay1_markowitz_available"] = delay1_markowitz_available
    results["delay1_markowitz_reason"] = delay1_markowitz_bundle.get("reason", "")

    plot_labels = [
        f"{label}_AfterCost",
        f"{label}_Delay1_AfterCost",
        f"{label}_FollowerControlled_AfterCost",
    ]
    if results.get("markowitz_available"):
        plot_labels.append(f"{label}_Markowitz_AfterCost")
    if delay1_markowitz_available:
        plot_labels.append(f"{label}_Delay1_Markowitz_AfterCost")

    print(f"==== {label} Trading Robustness ====")
    display(results["trading_robustness_table"])
    _ = plot_cumulative_return_comparison(
        results["series_map_test"],
        include_labels=[plot_label for plot_label in plot_labels if plot_label in results["series_map_test"]],
        title=f"Trading Robustness: {label} Portfolio Variants",
        ylabel="Cumulative Growth of $1",
        xlabel="Date",
        legend_title="Portfolio Variant",
    )
    return results



rnn_award_results = _extend_neural_results_with_trading_robustness(rnn_award_results, rnn_award_spec)

save_named_cache_bundle(
    rnn_award_results,
    "rnn_award_results",
    metadata={
        "label": "RNN",
        "train_start": str(pd.Timestamp(train_start).date()),
        "train_end": str(pd.Timestamp(train_end).date()),
        "test_start": str(pd.Timestamp(test_start).date()),
        "test_end": str(pd.Timestamp(test_end).date()),
        "asset_ids": sorted(map(int, pd.Index(universe_permnos).astype(int).tolist())),
        "run_profile": ACTIVE_RUN_PROFILE,
        "trading_robustness": True,
        "comparison_targets": list(COMPARISON_TARGET_METHODS),
    },
)

rnn_artifact_core_labels = [
    "RNN_AfterCost",
    "BuyHold_EqualWeight_Universe_Rebalanced",
    "BuyHold_EqualWeight_Universe_Static",
    "LaggedCorr_AfterCost",
    "RandomPairs_AfterCost_Mean",
]
if rnn_award_results.get("markowitz_available"):
    rnn_artifact_core_labels.insert(1, "RNN_Markowitz_AfterCost")
if "BuyHold_VolClusterMatched" in rnn_award_results.get("series_map_test", {}):
    rnn_artifact_core_labels.append("BuyHold_VolClusterMatched")

rnn_artifact_run_dir = export_award_run_artifacts(
    rnn_award_results,
    "RNN",
    metadata={
        "label": "RNN",
        "train_start": str(pd.Timestamp(train_start).date()),
        "train_end": str(pd.Timestamp(train_end).date()),
        "test_start": str(pd.Timestamp(test_start).date()),
        "test_end": str(pd.Timestamp(test_end).date()),
        "asset_ids": sorted(map(int, pd.Index(universe_permnos).astype(int).tolist())),
        "run_profile": ACTIVE_RUN_PROFILE,
        "universe_mode": globals().get("UNIVERSE_MODE"),
        "signal_mode": RNN_TRADING_SIGNAL_MODE,
        "rnn_device": rnn_award_device,
        "torch_device_preference": globals().get("TORCH_DEVICE_PREFERENCE", "auto"),
        "execution_delay": int(EXECUTION_DELAY),
        "half_spread_bps": float(HALF_SPREAD_BPS),
        "commission_bps": float(COMMISSION_BPS),
        "slippage_bps": float(SLIPPAGE_BPS),
        "cache_version": globals().get("CACHE_VERSION", "artifact_v1"),
        "comparison_targets": list(COMPARISON_TARGET_METHODS),
    },
    figure_specs=[
        {
            "file_name": "rnn_core_method_vs_benchmarks.png",
            "title": "Out-of-Sample Cumulative Returns: RNN Granger vs Benchmarks",
            "include_labels": [label for label in rnn_artifact_core_labels if label in rnn_award_results.get("series_map_test", {})],
            "legend_title": "Portfolio / Benchmark",
        },
        {
            "file_name": "rnn_trading_robustness.png",
            "title": "Trading Robustness: RNN Granger Portfolio Variants",
            "include_labels": [label for label in [
                "RNN_AfterCost",
                "RNN_Delay1_AfterCost",
                "RNN_FollowerControlled_AfterCost",
                "RNN_Markowitz_AfterCost",
                "RNN_Delay1_Markowitz_AfterCost",
            ] if label in rnn_award_results.get("series_map_test", {})],
            "legend_title": "Portfolio Variant",
        },
    ],
)
print("RNN artifact run directory:", rnn_artifact_run_dir)


# %%
# --- COMPARISON HANDOFF: RNN / Neural ---
rnn_cluster_comparison_bundle = {
    "method_key": NOTEBOOK_METHOD_KEY,
    "method_label": NOTEBOOK_METHOD_LABEL,
    "comparison_targets": list(COMPARISON_TARGET_METHODS),
    "data_path": DATA_PATH,
    "run_profile": ACTIVE_RUN_PROFILE,
    "train_start": str(pd.Timestamp(train_start).date()),
    "train_end": str(pd.Timestamp(train_end).date()),
    "test_start": str(pd.Timestamp(test_start).date()),
    "test_end": str(pd.Timestamp(test_end).date()),
    "universe_permnos": sorted(map(int, pd.Index(universe_permnos).astype(int).tolist())),
    "final_edges": edges_for_trading_rnn_train.copy(),
    "dynamic_edges": edges_rnn_dynamic.copy(),
    "rolling_windows": rolling_windows_rnn.copy(),
    "snapshot_metrics": rnn_snapshot_metrics.copy(),
    "metrics_table": rnn_award_results.get("metrics_table", pd.DataFrame()).copy(),
    "trading_robustness_table": rnn_award_results.get("trading_robustness_table", pd.DataFrame()).copy(),
    "series_map_test": {key: pd.Series(series, dtype=float).copy() for key, series in rnn_award_results.get("series_map_test", {}).items()},
    "artifact_run_dir": str(rnn_artifact_run_dir) if "rnn_artifact_run_dir" in globals() else "",
}

save_named_cache_bundle(
    rnn_cluster_comparison_bundle,
    COMPARISON_BUNDLE_NAME,
    metadata={
        "method_key": NOTEBOOK_METHOD_KEY,
        "method_label": NOTEBOOK_METHOD_LABEL,
        "comparison_targets": list(COMPARISON_TARGET_METHODS),
        "data_path": DATA_PATH,
        "run_profile": ACTIVE_RUN_PROFILE,
        "train_start": str(pd.Timestamp(train_start).date()),
        "train_end": str(pd.Timestamp(train_end).date()),
        "test_start": str(pd.Timestamp(test_start).date()),
        "test_end": str(pd.Timestamp(test_end).date()),
        "asset_ids": sorted(map(int, pd.Index(universe_permnos).astype(int).tolist())),
    },
)

comparison_handoff_summary = pd.DataFrame([{
    "method": NOTEBOOK_METHOD_LABEL,
    "comparison_targets": ", ".join(COMPARISON_TARGET_METHODS),
    "run_profile": ACTIVE_RUN_PROFILE,
    "assets": len(universe_permnos),
    "final_edges": len(edges_for_trading_rnn_train),
    "dynamic_windows": len(rolling_windows_rnn),
    "dynamic_edges": len(edges_rnn_dynamic),
    "artifact_run_dir": str(rnn_artifact_run_dir) if "rnn_artifact_run_dir" in globals() else "",
}])

print("Saved comparison handoff bundle:", COMPARISON_BUNDLE_NAME)
display(comparison_handoff_summary)


# %% [markdown]
# ## RNN Optimization Benchmarks

# %%
# --- RNN OPTIMIZATION BENCHMARKS ---


@contextmanager
def temporary_globals(**updates):
    sentinel = object()
    previous = {key: globals().get(key, sentinel) for key in updates}
    try:
        for key, value in updates.items():
            globals()[key] = value
        yield
    finally:
        for key, value in previous.items():
            if value is sentinel:
                globals().pop(key, None)
            else:
                globals()[key] = value


def _subset_dynamic_benchmark_df(df, window_length, step_size, n_windows):
    unique_dates = pd.Index(pd.to_datetime(df["date"], errors="coerce")).dropna().drop_duplicates().sort_values()
    n_windows = max(1, int(n_windows))
    keep_n = int(window_length) + int(step_size) * max(n_windows - 1, 0)
    keep_n = min(len(unique_dates), keep_n)
    selected_dates = unique_dates[:keep_n]
    return df.loc[df["date"].isin(selected_dates)].copy()


def _normalize_rnn_edges_for_benchmark(edge_df):
    if edge_df is None or len(edge_df) == 0:
        return pd.DataFrame(columns=["source_permno", "target_permno", "lag", "p_value", "rel_gain", "delta_mse"])
    return edge_df.loc[:, ["X_permno", "Y_permno", "rnn_best_lag", "rnn_p", "rnn_rel_gain", "rnn_delta_mse"]].rename(
        columns={
            "X_permno": "source_permno",
            "Y_permno": "target_permno",
            "rnn_best_lag": "lag",
            "rnn_p": "p_value",
            "rnn_rel_gain": "rel_gain",
            "rnn_delta_mse": "delta_mse",
        }
    )


def _compare_edge_frames(left_df, right_df):
    left_norm = left_df.copy()
    right_norm = right_df.copy()
    if left_norm.empty and right_norm.empty:
        return {
            "left_edges": 0,
            "right_edges": 0,
            "edge_jaccard": 1.0,
            "lag_agreement_rate": 1.0,
            "mean_abs_delta_p_value": 0.0,
            "mean_abs_delta_rel_gain": 0.0,
            "mean_abs_delta_delta_mse": 0.0,
        }

    left_set = set(map(tuple, left_norm.loc[:, ["source_permno", "target_permno"]].astype(int).to_numpy()))
    right_set = set(map(tuple, right_norm.loc[:, ["source_permno", "target_permno"]].astype(int).to_numpy()))
    union = left_set | right_set
    inter = left_set & right_set

    merged = left_norm.merge(
        right_norm,
        on=["source_permno", "target_permno"],
        how="inner",
        suffixes=("_left", "_right"),
    )
    lag_agreement = float((merged["lag_left"] == merged["lag_right"]).mean()) if len(merged) else np.nan
    mean_abs_delta_p = float(np.nanmean(np.abs(merged["p_value_left"] - merged["p_value_right"]))) if len(merged) else np.nan
    mean_abs_delta_gain = float(np.nanmean(np.abs(merged["rel_gain_left"] - merged["rel_gain_right"]))) if len(merged) else np.nan
    mean_abs_delta_mse = float(np.nanmean(np.abs(merged["delta_mse_left"] - merged["delta_mse_right"]))) if len(merged) else np.nan

    return {
        "left_edges": int(len(left_norm)),
        "right_edges": int(len(right_norm)),
        "edge_jaccard": float(len(inter) / len(union)) if union else 1.0,
        "lag_agreement_rate": lag_agreement,
        "mean_abs_delta_p_value": mean_abs_delta_p,
        "mean_abs_delta_rel_gain": mean_abs_delta_gain,
        "mean_abs_delta_delta_mse": mean_abs_delta_mse,
    }


def _rnn_benchmark_spec():
    return {
        "label": NOTEBOOK_METHOD_LABEL,
        "builder": build_rnn_granger_edges,
        "builder_kwargs": {
            "lag_min": RNN_LAG_MIN,
            "lag_max": RNN_LAG_MAX,
            "p_thresh": RNN_P_THRESH,
            "min_rel_gain": RNN_MIN_REL_GAIN,
            "ret_col": RET_COL,
            "test_frac": RNN_TEST_FRAC,
            "n_perm": RNN_N_PERM,
            "hidden_size": RNN_HIDDEN_SIZE,
            "num_layers": RNN_NUM_LAYERS,
            "rnn_type": RNN_TYPE,
            "dropout": RNN_DROPOUT,
            "lr": RNN_LR,
            "weight_decay": RNN_WEIGHT_DECAY,
            "max_epochs": RNN_MAX_EPOCHS,
            "batch_size": RNN_BATCH_SIZE,
            "patience": RNN_PATIENCE,
            "random_state": 42,
            "device": resolve_runtime_torch_device_name(),
        },
        "dynamic_edge_layer": "rnn",
    }


def _neural_benchmark_variants():
    return [
        {
            "mode": "strict",
            "accel_engine": "classic",
            "global_updates": {
                "NEURAL_OPT_MODE": "strict",
                "NEURAL_ACCEL_ENGINE": "classic",
            },
        },
        {
            "mode": "accelerated",
            "accel_engine": "classic",
            "global_updates": {
                "NEURAL_OPT_MODE": "accelerated",
                "NEURAL_ACCEL_ENGINE": "classic",
            },
        },
        {
            "mode": "accelerated",
            "accel_engine": "batched",
            "global_updates": {
                "NEURAL_OPT_MODE": "accelerated",
                "NEURAL_ACCEL_ENGINE": "batched",
            },
        },
    ]


def run_rnn_optimization_benchmark(benchmark_windows=None, include_full_rolling=None):
    spec = _rnn_benchmark_spec()
    benchmark_windows = NEURAL_BENCHMARK_WINDOWS if benchmark_windows is None else int(benchmark_windows)
    include_full_rolling = bool(NEURAL_BENCHMARK_INCLUDE_FULL_ROLLING if include_full_rolling is None else include_full_rolling)

    node_source = vol_feats_train[vol_feats_train["PERMNO"].astype(int).isin(universe_permnos)].copy()
    node_df = build_network_node_metadata(node_source)
    subset_df = _subset_dynamic_benchmark_df(clean_df, DYN_WINDOW_DAYS, DYN_STEP_DAYS, benchmark_windows)

    timing_rows = []
    comparison_rows = []
    artifacts = {}
    variants = _neural_benchmark_variants()

    for variant in variants:
        mode = variant["mode"]
        accel_engine = variant["accel_engine"]
        variant_key = (mode, accel_engine)
        with temporary_globals(
            **variant["global_updates"],
            CACHE_ENABLE=False,
            CACHE_FORCE_RECOMPUTE=True,
        ):
            train_start_ts = time.perf_counter()
            train_edges, train_lag_tables = spec["builder"](
                train_df,
                universe_permnos,
                **spec["builder_kwargs"],
            )
            train_elapsed = time.perf_counter() - train_start_ts

            timing_rows.append(
                {
                    "branch": "rnn",
                    "label": spec["label"],
                    "stage": "train_full_universe",
                    "mode": mode,
                    "accel_engine": accel_engine,
                    "runtime_seconds": float(train_elapsed),
                    "ordered_pairs": int(len(universe_permnos) * (len(universe_permnos) - 1)),
                    "lag_count": int(spec["builder_kwargs"]["lag_max"] - spec["builder_kwargs"]["lag_min"] + 1),
                    "permutations": int(spec["builder_kwargs"]["n_perm"]),
                    "window_count": 1,
                    "edge_count": int(len(train_edges)),
                }
            )

            rolling_start_ts = time.perf_counter()
            rolling_windows, edges_dynamic = build_dynamic_neural_edge_table(
                subset_df,
                universe_permnos,
                node_df,
                edge_layer=spec["dynamic_edge_layer"],
                edge_builder=spec["builder"],
                edge_builder_kwargs=spec["builder_kwargs"],
                window_length=DYN_WINDOW_DAYS,
                step_size=DYN_STEP_DAYS,
                ensure_last=DYN_ENSURE_LAST,
            )
            rolling_elapsed = time.perf_counter() - rolling_start_ts
            nodes_dynamic, _ = build_dynamic_node_tables(rolling_windows, node_df, edges_dynamic)

            timing_rows.append(
                {
                    "branch": "rnn",
                    "label": spec["label"],
                    "stage": f"rolling_subset_{benchmark_windows}_windows",
                    "mode": mode,
                    "accel_engine": accel_engine,
                    "runtime_seconds": float(rolling_elapsed),
                    "ordered_pairs": int(len(universe_permnos) * (len(universe_permnos) - 1)),
                    "lag_count": int(spec["builder_kwargs"]["lag_max"] - spec["builder_kwargs"]["lag_min"] + 1),
                    "permutations": int(spec["builder_kwargs"]["n_perm"]),
                    "window_count": int(len(rolling_windows)),
                    "edge_count": int(len(edges_dynamic)),
                    "node_rows": int(len(nodes_dynamic)),
                }
            )

            artifacts[variant_key] = {
                "train_edges": _normalize_rnn_edges_for_benchmark(train_edges),
                "train_lag_tables": train_lag_tables,
                "rolling_windows": rolling_windows,
                "rolling_edges": edges_dynamic.loc[:, ["source_permno", "target_permno", "lag", "p_value", "rel_gain", "delta_mse"]].copy(),
                "node_rows": int(len(nodes_dynamic)),
            }

            if include_full_rolling:
                full_start_ts = time.perf_counter()
                full_windows, full_edges = build_dynamic_neural_edge_table(
                    clean_df,
                    universe_permnos,
                    node_df,
                    edge_layer=spec["dynamic_edge_layer"],
                    edge_builder=spec["builder"],
                    edge_builder_kwargs=spec["builder_kwargs"],
                    window_length=DYN_WINDOW_DAYS,
                    step_size=DYN_STEP_DAYS,
                    ensure_last=DYN_ENSURE_LAST,
                )
                full_elapsed = time.perf_counter() - full_start_ts
                timing_rows.append(
                    {
                        "branch": "rnn",
                        "label": spec["label"],
                        "stage": "rolling_full_sample",
                        "mode": mode,
                        "accel_engine": accel_engine,
                        "runtime_seconds": float(full_elapsed),
                        "ordered_pairs": int(len(universe_permnos) * (len(universe_permnos) - 1)),
                        "lag_count": int(spec["builder_kwargs"]["lag_max"] - spec["builder_kwargs"]["lag_min"] + 1),
                        "permutations": int(spec["builder_kwargs"]["n_perm"]),
                        "window_count": int(len(full_windows)),
                        "edge_count": int(len(full_edges)),
                    }
                )

    comparison_specs = [
        (("strict", "classic"), ("accelerated", "classic"), "strict_vs_accelerated_classic"),
        (("strict", "classic"), ("accelerated", "batched"), "strict_vs_accelerated_batched"),
        (("accelerated", "classic"), ("accelerated", "batched"), "accelerated_classic_vs_batched"),
    ]

    for left_key, right_key, comparison_name in comparison_specs:
        comparison_rows.append(
            {
                "branch": "rnn",
                "label": spec["label"],
                "stage": "train_full_universe",
                "comparison": comparison_name,
                "left_mode": left_key[0],
                "left_accel_engine": left_key[1],
                "right_mode": right_key[0],
                "right_accel_engine": right_key[1],
                **_compare_edge_frames(artifacts[left_key]["train_edges"], artifacts[right_key]["train_edges"]),
            }
        )
        comparison_rows.append(
            {
                "branch": "rnn",
                "label": spec["label"],
                "stage": f"rolling_subset_{benchmark_windows}_windows",
                "comparison": comparison_name,
                "left_mode": left_key[0],
                "left_accel_engine": left_key[1],
                "right_mode": right_key[0],
                "right_accel_engine": right_key[1],
                "left_node_rows": artifacts[left_key]["node_rows"],
                "right_node_rows": artifacts[right_key]["node_rows"],
                **_compare_edge_frames(artifacts[left_key]["rolling_edges"], artifacts[right_key]["rolling_edges"]),
            }
        )

    return pd.DataFrame(timing_rows), pd.DataFrame(comparison_rows), artifacts


if RUN_NEURAL_OPT_BENCHMARKS:
    rnn_benchmark_timing, rnn_benchmark_compare, rnn_benchmark_artifacts = run_rnn_optimization_benchmark(
        benchmark_windows=NEURAL_BENCHMARK_WINDOWS,
        include_full_rolling=NEURAL_BENCHMARK_INCLUDE_FULL_ROLLING,
    )
    neural_opt_benchmark_timing = rnn_benchmark_timing.copy()
    neural_opt_benchmark_compare = rnn_benchmark_compare.copy()

    print("RNN optimization timing benchmark:")
    display(neural_opt_benchmark_timing.sort_values(["stage", "mode", "accel_engine"]).reset_index(drop=True))
    print("RNN optimization output comparison:")
    display(neural_opt_benchmark_compare.sort_values(["stage", "comparison"]).reset_index(drop=True))
else:
    print("Set RUN_NEURAL_OPT_BENCHMARKS = True to compare strict, accelerated/classic, and accelerated/batched for the RNN branch.")


# %% [markdown]
# ## Thesis Note Template: RNN / Neural Granger SLURM Fork
# 
# This notebook isolates the RNN / Neural Granger branch for cluster and SLURM execution while preserving the same cleaned dataset, train/test split logic, fixed-universe selection, rolling-window design, and `rnn_*` output schema used in the broader neural workflow. That keeps later comparisons against GCT and the MLP fork method-focused: the estimator changes, but the surrounding evaluation pipeline stays aligned.
# 
# For later direct comparisons, keep these settings synchronized across notebooks:
# 
# 1. `DATA_PATH`, identity rules, and preprocessing assumptions
# 2. `TRAIN_FRACTION` and the resulting train/test date boundaries
# 3. universe-selection settings such as `UNIVERSE_MODE`, `UNIVERSE_TOP_N`, and `FORMATION_WINDOW_DAYS`
# 4. dynamic-network settings such as `DYN_WINDOW_DAYS`, `DYN_STEP_DAYS`, and `DYN_ENSURE_LAST`
# 5. trading frictions and signal settings such as `HALF_SPREAD_BPS`, `COMMISSION_BPS`, `SLIPPAGE_BPS`, and `SIGNAL_THRESHOLD_QUANTILE`
# 
# This fork keeps the key RNN outputs comparison-ready by preserving:
# 
# - `edges_rnn_train`, `edges_for_trading_rnn_train`, `edges_rnn_dynamic`, and `rolling_windows_rnn`
# - the `rnn_award_results` cache bundle
# - the `rnn_cluster_comparison_bundle` handoff artifact for later GCT/MLP merge work
# - the same benchmark normalization columns used in the full neural notebook
# 
# Recommended thesis phrasing:
# 
# > To support longer uninterrupted cluster runs, the neural notebook was split into an RNN-focused SLURM fork that retained the original preprocessing, rolling-window design, and `rnn_*` output schema while removing the separate MLP execution path. This allowed the recurrent Neural Granger estimator to be benchmarked and evaluated under the same data and trading pipeline used for later GCT and MLP comparisons, with cross-method alignment preserved through shared artifact schemas and comparison handoff bundles.
# 
print(
    "Assets used:",
    ", ".join(
        f"{str(row.TICKER)} ({int(row.PERMNO)})" if hasattr(row, "TICKER") else str(int(row.PERMNO))
        for row in (
            universe_df_train.loc[:, [col for col in ["TICKER", "PERMNO"] if col in universe_df_train.columns]]
            .drop_duplicates(subset=["PERMNO"])
            .sort_values("TICKER" if "TICKER" in universe_df_train.columns else "PERMNO")
            .itertuples(index=False)
        )
    ),
)
