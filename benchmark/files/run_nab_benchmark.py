"""
Run our LSTM change-point detector against the FULL NAB corpus (58 files)
across 5 random seeds and score with NAB's official Sweeper.

Runs both Iter 1 (single-fit) and Iter 2 (online retraining).
Output: combined JSON under iter1/iter2 keys + per-category breakdown.
"""

import os, sys, json, time, warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.enums import Window, Training, Model, BenchmarkPaths, BenchmarkConfig
from src.model import LSTMForecaster
from src.training import train_forecaster, train_forecaster_online, compute_residuals
from src.detector import change_point_score
from src.htm_encoder import htm_anomaly_score
from src.data import make_windows

NAB_ROOT = REPO_ROOT / BenchmarkPaths.NAB_ROOT
sys.path.insert(0, str(NAB_ROOT))
from nab.sweeper import Sweeper

PROFILES = {
    "standard":         {"tpWeight": 1.0, "fpWeight": 0.11, "fnWeight": 1.0, "tnWeight": 1.0},
    "reward_low_FP":    {"tpWeight": 1.0, "fpWeight": 0.22, "fnWeight": 1.0, "tnWeight": 1.0},
    "reward_low_FN":    {"tpWeight": 1.0, "fpWeight": 0.11, "fnWeight": 2.0, "tnWeight": 1.0},
}

SEEDS = BenchmarkConfig.SEEDS.value

with open(REPO_ROOT / BenchmarkPaths.NAB_LABELS_JSON) as f:
    LABELS = json.load(f)
CSV_FILES = sorted(LABELS.keys())
print(f"Found {len(CSV_FILES)} labeled files in NAB corpus")

# ---------------------------------------------------------------------------
# Scoring helpers (shared by both iterations)
# ---------------------------------------------------------------------------
def build_window_limits(df, file_key):
    ts_str = df.timestamp.astype(str).tolist()
    limits = []
    for s, e in LABELS[file_key]:
        s_ts, e_ts = pd.Timestamp(s), pd.Timestamp(e)
        idxs = df.index[(df.timestamp >= s_ts) & (df.timestamp <= e_ts)]
        if len(idxs):
            limits.append((ts_str[int(idxs[0])], ts_str[int(idxs[-1])]))
    return limits


def score_file_set(file_dicts):
    """Run NAB Sweeper across a list of (key, info) dicts; return {profile: norm}."""
    results = {}
    for profile_name, costs in PROFILES.items():
        sweeper = Sweeper(probationPercent=0.15, costMatrix=costs)
        agg = {}
        file_anomaly_lists = {}
        for key, info in file_dicts:
            anom = sweeper.calcSweepScore(
                info["timestamps"], info["scores"], info["limits"], key
            )
            file_anomaly_lists[key] = anom
            for th_row in sweeper.calcScoreByThreshold(anom):
                agg.setdefault(th_row.threshold, 0.0)
                agg[th_row.threshold] += th_row.score

        best_thr, best_total = max(agg.items(), key=lambda kv: kv[1])
        null_total = 0.0; perfect_total = 0.0
        for key, info in file_dicts:
            anom = file_anomaly_lists[key]
            rows = sweeper.calcScoreByThreshold(anom)
            null_total += max(r.score for r in rows if r.threshold >= 1.1)
            n = info["n_rows"]
            ts = info["timestamps"]
            scores_p = [0.0] * n
            for s_ts, e_ts in info["limits"]:
                si = ts.index(s_ts)
                ei = ts.index(e_ts)
                for i in range(si, ei + 1):
                    scores_p[i] = 1.0
            anom_p = sweeper.calcSweepScore(ts, scores_p, info["limits"], key)
            rows_p = sweeper.calcScoreByThreshold(anom_p)
            perfect_total += max(r.score for r in rows_p)

        norm = 100.0 * (best_total - null_total) / (perfect_total - null_total + 1e-9)
        results[profile_name] = {"norm": norm, "threshold": best_thr}
    return results

# ---------------------------------------------------------------------------
# Iter 1 detector: single fit on first 50%
# ---------------------------------------------------------------------------
def detector_iter1(csv_path, seed, device):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    df = pd.read_csv(csv_path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    train_end = max(int(Window.HISTORY) + 50, int(n * float(BenchmarkConfig.TRAIN_FRACTION.value)))
    mu = df.value.iloc[:train_end].mean()
    sd = df.value.iloc[:train_end].std() + 1e-9
    df["scaled"] = (df.value - mu) / sd

    X_tr, y_tr = make_windows(df.scaled.iloc[:train_end])
    if len(X_tr) < BenchmarkConfig.MIN_TRAIN_ROWS.value:
        return [0.0] * n

    model = LSTMForecaster().to(device)
    train_forecaster(model, X_tr, y_tr, epochs=Training.EPOCHS.value,
                     batch_size=BenchmarkConfig.DATALOADER_BATCH.value,
                     lr=Training.LR.value, device=device, verbose=False)

    X_all, y_all = make_windows(df.scaled)
    if len(X_all) == 0:
        return [0.0] * n
    res = compute_residuals(model, X_all, y_all, device)

    train_end_adj = train_end - int(Window.HISTORY)
    train_res = res[:train_end_adj] if train_end_adj < len(res) else res[:max(1, len(res)//2)]
    rmu, rsd = train_res.mean(), train_res.std() + 1e-9
    z = (res - rmu) / rsd
    cp = change_point_score(z)

    train_cp = cp[:train_end_adj]
    train_cp = train_cp[np.isfinite(train_cp)]
    mu_cp  = float(np.nanmean(train_cp)) if len(train_cp) else 0.0
    sd_cp  = float(np.nanstd(train_cp)) + 1e-6 if len(train_cp) else 1.0
    s = 1.0 / (1.0 + np.exp(-((cp - mu_cp) / sd_cp)))

    full = np.zeros(n, dtype=np.float32)
    full[int(Window.HISTORY):] = s
    return full.tolist()

# ---------------------------------------------------------------------------
# Iter 2 detector: online sliding-window retraining
# ---------------------------------------------------------------------------
def detector_iter2(csv_path, seed, device):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    df = pd.read_csv(csv_path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    train_end = max(int(Window.HISTORY) + 50, int(n * float(BenchmarkConfig.TRAIN_FRACTION.value)))
    mu = df.value.iloc[:train_end].mean()
    sd = df.value.iloc[:train_end].std() + 1e-9
    df["scaled"] = (df.value - mu) / sd

    model = LSTMForecaster().to(device)
    res, refit_at = train_forecaster_online(model, df.scaled.values, device=device, verbose=False)

    if len(res) == 0 or np.all(res == 0):
        return [0.0] * n

    # Compute z-score and Platt per segment (between refit points + initial)
    H = int(Window.HISTORY)

    # Short-file fallback: no refit segments, single pass
    if not refit_at:
        train_end_adj = train_end - H
        train_res_i1 = res[:train_end_adj] if train_end_adj < len(res) else res[:max(1, len(res)//2)]
        rmu_i1 = float(train_res_i1.mean())
        rsd_i1 = float(train_res_i1.std()) + 1e-9
        z_i1 = (res - rmu_i1) / rsd_i1
        cp_i1 = change_point_score(z_i1)
        train_cp_i1 = cp_i1[:len(train_res_i1)]
        train_cp_i1 = train_cp_i1[np.isfinite(train_cp_i1)]
        mu_cp_i1  = float(np.nanmean(train_cp_i1)) if len(train_cp_i1) else 0.0
        sd_cp_i1  = float(np.nanstd(train_cp_i1)) + 1e-6 if len(train_cp_i1) else 1.0
        s_i1 = 1.0 / (1.0 + np.exp(-((cp_i1 - mu_cp_i1) / sd_cp_i1)))
        full = np.zeros(n, dtype=np.float32)
        full[H:] = s_i1[H:]
        return full.tolist()

    full = np.zeros(n, dtype=np.float32)
    segments = list(refit_at) + [len(res)]

    for s_idx in range(len(segments) - 1):
        seg_start = segments[s_idx]
        seg_end   = segments[s_idx + 1]
        seg_res   = res[seg_start:seg_end]

        if len(seg_res) < H + 1:
            continue

        # Training baseline: residuals from the refit window prior to this segment
        if s_idx == 0:
            train_slice = res[H:min(H + int(Window.ONLINE_REFIT_WINDOW), seg_end)]
        else:
            refit_pt = segments[s_idx]
            train_slice = res[max(H, refit_pt - int(Window.ONLINE_REFIT_WINDOW)):refit_pt]

        if len(train_slice) < 2:
            train_slice = seg_res[:max(1, len(seg_res)//2)]

        rmu_s = float(train_slice.mean())
        rsd_s = float(train_slice.std()) + 1e-9
        z_seg = (seg_res - rmu_s) / rsd_s

        cp_seg = change_point_score(z_seg)

        train_cp_seg = cp_seg[:min(len(train_slice), len(cp_seg))]
        train_cp_seg = train_cp_seg[np.isfinite(train_cp_seg)]
        mu_cp_s  = float(np.nanmean(train_cp_seg)) if len(train_cp_seg) else 0.0
        sd_cp_s  = float(np.nanstd(train_cp_seg)) + 1e-6 if len(train_cp_seg) else 1.0
        s_seg = 1.0 / (1.0 + np.exp(-((cp_seg - mu_cp_s) / sd_cp_s)))

        # Place segment scores, skipping first H (overlap with previous segment)
        tgt_start = seg_start + H
        tgt_end   = min(seg_start + len(s_seg), n)
        if tgt_end > tgt_start:
            s_offset = H
            full[tgt_start:tgt_end] = s_seg[s_offset:s_offset + tgt_end - tgt_start]

    return full.tolist()

# ---------------------------------------------------------------------------
# Iter 3 detector: HTM-style sparse encoder + temporal anomaly scorer
# ---------------------------------------------------------------------------
def detector_iter3(csv_path, seed, device):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    df = pd.read_csv(csv_path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    H = int(Window.HISTORY)

    # Train range: empirical min/max from train portion only (no leakage)
    train_end = max(H + 50, int(n * float(BenchmarkConfig.TRAIN_FRACTION.value)))
    train_vals = df.value.iloc[:train_end].values
    train_min = float(train_vals.min())
    train_max = float(train_vals.max())

    # HTM anomaly score — replaces z from LSTM pipeline
    scores = htm_anomaly_score(df.value.values, (train_min, train_max))

    # Same decision layer as Iter 1: change-point → Platt sigmoid
    cp = change_point_score(scores)

    train_cp = cp[:train_end]
    train_cp = train_cp[np.isfinite(train_cp)]
    mu_cp  = float(np.nanmean(train_cp)) if len(train_cp) else 0.0
    sd_cp  = float(np.nanstd(train_cp)) + 1e-6 if len(train_cp) else 1.0
    s = 1.0 / (1.0 + np.exp(-((cp - mu_cp) / sd_cp)))

    full = np.zeros(n, dtype=np.float32)
    full[H:] = s[H:]
    return full.tolist()


# ---------------------------------------------------------------------------
# Seed runner (parameterised by detector function and cache tag)
# ---------------------------------------------------------------------------
def score_seed(seed, detector_fn, cache_tag):
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(f"\n{'='*60}")
    print(f"Seed {seed}  [{cache_tag}]")
    print(f"{'='*60}")

    cache_file = REPO_ROOT / BenchmarkPaths.CACHE_FILE
    seed_cache = cache_file.parent / f"nab_per_file_cache_{cache_tag}_seed{seed}.json"

    if seed_cache.exists():
        print(f"   Loading cached predictions from {seed_cache}")
        with open(seed_cache) as f:
            per_file_raw = json.load(f)
        per_file = {}
        for key, info in per_file_raw.items():
            info["limits"] = [tuple(x) for x in info["limits"]]
            per_file[key] = info
    else:
        per_file = {}
        for i, key in enumerate(CSV_FILES, 1):
            csv_path = REPO_ROOT / BenchmarkPaths.NAB_DATA_DIR / key
            df = pd.read_csv(csv_path, parse_dates=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            scores = detector_fn(csv_path, seed, DEVICE)
            limits = build_window_limits(df, key)
            per_file[key] = {
                "timestamps": df.timestamp.astype(str).tolist(),
                "scores":     scores,
                "limits":     limits,
                "n_rows":     len(df),
                "n_windows":  len(limits),
            }
            if i % 5 == 0 or i == len(CSV_FILES):
                print(f"   {i:3d}/{len(CSV_FILES)}   {key}")
        seed_cache.parent.mkdir(parents=True, exist_ok=True)
        with open(seed_cache, "w") as f:
            json.dump(per_file, f)
        print(f"   Cached -> {seed_cache}")

    # Score
    results = {}
    for profile_name, costs in PROFILES.items():
        sweeper = Sweeper(probationPercent=0.15, costMatrix=costs)
        agg = {}
        file_anomaly_lists = {}
        for key, info in per_file.items():
            anom = sweeper.calcSweepScore(
                info["timestamps"], info["scores"], info["limits"], key
            )
            file_anomaly_lists[key] = anom
            for th_row in sweeper.calcScoreByThreshold(anom):
                agg.setdefault(th_row.threshold, 0.0)
                agg[th_row.threshold] += th_row.score

        best_thr, best_total = max(agg.items(), key=lambda kv: kv[1])
        null_total = 0.0; perfect_total = 0.0
        for key, info in per_file.items():
            anom = file_anomaly_lists[key]
            rows = sweeper.calcScoreByThreshold(anom)
            null_total += max(r.score for r in rows if r.threshold >= 1.1)
            n = info["n_rows"]
            ts = info["timestamps"]
            scores_p = [0.0] * n
            for s_ts, e_ts in info["limits"]:
                si = ts.index(s_ts)
                ei = ts.index(e_ts)
                for i in range(si, ei + 1):
                    scores_p[i] = 1.0
            anom_p = sweeper.calcSweepScore(ts, scores_p, info["limits"], key)
            rows_p = sweeper.calcScoreByThreshold(anom_p)
            perfect_total += max(r.score for r in rows_p)

        norm = 100.0 * (best_total - null_total) / (perfect_total - null_total + 1e-9)
        results[profile_name] = {"norm": norm, "threshold": best_thr}
        print(f"   {profile_name:15s}  NORM={norm:6.2f}  @thr={best_thr:.3f}")

    return results, per_file


def aggregate_results(all_results):
    profiles = list(PROFILES.keys())
    profile_data = {p: [] for p in profiles}
    for seed_key, seed_res in all_results.items():
        for p in profiles:
            profile_data[p].append(seed_res[p]["norm"])
    agg = {}
    for p in profiles:
        vals = np.array(profile_data[p])
        agg[p] = {
            "median": float(np.median(vals)),
            "iqr":    float(np.percentile(vals, 75) - np.percentile(vals, 25)),
            "min":    float(vals.min()),
            "max":    float(vals.max()),
            "n":      int(len(vals)),
        }
    return agg


# ---------------------------------------------------------------------------
# Run iterations
# ---------------------------------------------------------------------------
BASELINE_V1 = {"standard": 51.1, "reward_low_FP": 51.0, "reward_low_FN": 67.4}
out = {}

# --- Iter 1 ---
print("\n" + "=" * 70)
print("ITERATION 1 — Single-fit baseline")
print("=" * 70)
t0 = time.time()
all_i1 = {}
per_file_i1 = None
for seed in SEEDS:
    res, pfs = score_seed(seed, detector_iter1, "iter1")
    all_i1[str(seed)] = res
    if per_file_i1 is None:
        per_file_i1 = pfs
t1 = time.time()
out["iter1"] = {
    "seeds": list(SEEDS),
    "per_seed": all_i1,
    "aggregate": aggregate_results(all_i1),
}
print(f"\nIter 1 wall-clock: {t1 - t0:.0f}s")

# --- Per-category breakdown for Iter 1 (seed 42) ---
by_cat = defaultdict(list)
for key, info in per_file_i1.items():
    cat = key.split("/")[0]
    by_cat[cat].append((key, info))
out["iter1"]["per_category"] = {}
for cat in sorted(by_cat):
    scores = score_file_set(by_cat[cat])
    out["iter1"]["per_category"][cat] = {
        "standard": scores["standard"]["norm"],
        "n_files": len(by_cat[cat]),
    }

# --- Iter 3 (HTM sparse encoder) ---
print("\n" + "=" * 70)
print("ITERATION 3 — HTM-style sparse encoder")
print("=" * 70)
t2 = time.time()
all_i3 = {}
per_file_i3 = None
for seed in SEEDS:
    res, pfs = score_seed(seed, detector_iter3, "iter3")
    all_i3[str(seed)] = res
    if per_file_i3 is None:
        per_file_i3 = pfs
t3 = time.time()
out["iter3"] = {
    "seeds": list(SEEDS),
    "per_seed": all_i3,
    "aggregate": aggregate_results(all_i3),
}
print(f"\nIter 3 wall-clock: {t3 - t2:.0f}s")

# --- Per-category for Iter 3 (seed 42) ---
by_cat3 = defaultdict(list)
for key, info in per_file_i3.items():
    cat = key.split("/")[0]
    by_cat3[cat].append((key, info))
out["iter3"]["per_category"] = {}
for cat in sorted(by_cat3):
    scores = score_file_set(by_cat3[cat])
    out["iter3"]["per_category"][cat] = {
        "standard": scores["standard"]["norm"],
        "n_files": len(by_cat3[cat]),
    }

# --- Iter 2 (reverted — experimental, not in default path) ---
# Kept callable via `eval` or manual uncommenting.
# out["iter2"] = { ... }  # Uncomment to re-run Iter 2

out["baseline_v1"] = BASELINE_V1

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
out_json = REPO_ROOT / BenchmarkPaths.OUTPUT_JSON
with open(out_json, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved -> {out_json}")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
profiles = list(PROFILES.keys())
for tag in ["iter1", "iter3"]:
    agg = out[tag]["aggregate"]
    print(f"\n--- {tag.upper()} ---")
    for p in profiles:
        med = agg[p]["median"]
        iqr = agg[p]["iqr"]
        print(f"  {p:20s}: median={med:6.1f}  IQR={iqr:.2f}")
    std_gap = agg["standard"]["median"] - agg["reward_low_FP"]["median"]
    print(f"  Standard - Low_FP gap: {std_gap:.2f}")

if "iter3" in out:
    i3_med = out["iter3"]["aggregate"]["standard"]["median"]
    i1_med = out["iter1"]["aggregate"]["standard"]["median"]
    if i3_med > i1_med:
        delta = i3_med - i1_med
        print(f"\n  Iter 3 Standard gain vs Iter 1: +{delta:.2f}")
    else:
        delta = i1_med - i3_med
        print(f"\n  Iter 3 Standard change vs Iter 1: -{delta:.2f}")
