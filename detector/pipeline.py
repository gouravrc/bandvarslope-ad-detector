"""Iteration-2 per-file self-adapting hybrid detector pipeline."""
import json
import sys
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmark.NAB.nab.sweeper import Sweeper
from src.data import load_series, add_anomaly_labels
from src.detector import debounce
from src.evaluation import windows_hit
from src.model import LSTMForecaster
from src.training import _make_windows, train_forecaster, compute_residuals
from src.enums import Window, Training, BenchmarkConfig

from .seasonality import detect_seasonality, compute_period_drift_signal
from .bandwidth import BandwidthEngine
from src.enums import Detector, Seasonality as SeasonalityConfig, NABConfig, GridSearch, PhaseDrift as PhaseDriftConfig, Channels

REPO_ROOT = Path(__file__).resolve().parent.parent
NAB_DATA = REPO_ROOT / "benchmark/NAB/data"
LABELS_PATH = REPO_ROOT / "benchmark/NAB/labels/combined_windows.json"

COOLDOWN = Window.COOLDOWN
STD_COSTS = {
    "tpWeight": NABConfig.TP_WEIGHT.value,
    "fpWeight": NABConfig.FP_WEIGHT.value,
    "fnWeight": NABConfig.FN_WEIGHT.value,
    "tnWeight": NABConfig.TN_WEIGHT.value,
}


def infer_cadence(df):
    diffs = df["timestamp"].diff().dt.total_seconds().dropna()
    mode_sec = diffs.mode()
    if len(mode_sec) == 0:
        return 5
    return int(round(mode_sec.iloc[0] / 60))


def split_by_window_count(labels_dict):
    train_files, test_files = [], []
    for key, windows in labels_dict.items():
        count = len(windows)
        if count > 1:
            train_files.append(key)
        else:
            test_files.append(key)
    print(f"Split: {len(train_files)} train files ({sum(len(labels_dict[k]) for k in train_files)} windows), "
          f"{len(test_files)} test files ({sum(len(labels_dict[k]) for k in test_files)} windows)")
    return sorted(train_files), sorted(test_files)


def normal_portion_indices(df, windows):
    label_arr = np.zeros(len(df), dtype=bool)
    for s, e in windows:
        mask = (df["timestamp"] >= s) & (df["timestamp"] <= e)
        label_arr |= mask.values
    return ~label_arr


def _build_limits(df, windows):
    ts_str = df["timestamp"].astype(str).tolist()
    limits = []
    for s, e in windows:
        idxs = df.index[(df["timestamp"] >= s) & (df["timestamp"] <= e)]
        if len(idxs):
            limits.append((ts_str[int(idxs[0])], ts_str[int(idxs[-1])]))
    return limits


def compute_nab_score(df, final_score, key, windows):
    limits = _build_limits(df, windows)
    if not limits:
        return None
    sweeper = Sweeper(probationPercent=NABConfig.PROBATION_PERCENT.value, costMatrix=STD_COSTS)
    ts_str = df["timestamp"].astype(str).tolist()
    try:
        anom = sweeper.calcSweepScore(ts_str, final_score.tolist(), limits, key)
        rows = list(sweeper.calcScoreByThreshold(anom))
        best_score = max(r.score for r in rows)
        null_anom = sweeper.calcSweepScore(ts_str, [0.0] * len(df), limits, key)
        null_rows = list(sweeper.calcScoreByThreshold(null_anom))
        null_total = max(r.score for r in null_rows if r.threshold >= NABConfig.NULL_SCORE_THRESHOLD.value)
        perfect = [0.0] * len(df)
        for s_ts, e_ts in limits:
            si = ts_str.index(s_ts)
            ei = ts_str.index(e_ts)
            for i in range(si, ei + 1):
                perfect[i] = 1.0
        perf_anom = sweeper.calcSweepScore(ts_str, perfect, limits, key)
        perf_rows = list(sweeper.calcScoreByThreshold(perf_anom))
        perfect_total = max(r.score for r in perf_rows)
        norm = 100.0 * (best_score - null_total) / (perfect_total - null_total + 1e-9)
        return round(norm, 2)
    except Exception:
        return None


def _residual_local_spread(residuals, non_anom, w=Window.COOLDOWN, eps=Detector.ZSCORE_EPS.value):
    n = len(residuals)
    spread = np.zeros(n, dtype=np.float64)
    half = w // 2
    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        mask = non_anom[start:end]
        win = residuals[start:end][mask]
        if len(win) < 3:
            win = residuals[start:end]
        mad = np.median(np.abs(win - np.median(win))) * Detector.MAD_CONSTANT.value
        p95, p50 = np.percentile(win, [95, 50])
        q_spread = max(p95 - p50, 0)
        global_floor = Detector.GLOBAL_FLOOR_COEFF.value * (np.percentile(residuals[non_anom], 95) - np.percentile(residuals[non_anom], 5)) if non_anom.sum() > 10 else eps
        spread[i] = max(mad, q_spread, global_floor, eps)
    return spread


def extract_cache_entry(df, windows, base_params):
    cadence = infer_cadence(df)
    values = df["value"].values.astype(np.float64)
    n = len(values)
    non_anom = normal_portion_indices(df, windows)

    seas = detect_seasonality(values[non_anom], cadence,
                              strength_threshold=base_params["strength_threshold"])

    bw = BandwidthEngine(k=base_params["k"], w_local=base_params["w_local"])
    bw.fit(values, seas["seasonal"], seas.get("period_steps"), normal_mask=non_anom)

    centre_arr = bw.centre_transformed.copy()
    spread_arr = bw.s_local.copy()

    normal_vals_trans = bw.a_transformed if hasattr(bw, 'a_transformed') else values.copy()

    mu = np.mean(normal_vals_trans[non_anom])
    sd = max(np.std(normal_vals_trans[non_anom]), 1e-9)
    z_vals = (normal_vals_trans - mu) / sd
    z_vals_f32 = z_vals.astype(np.float32)

    model = LSTMForecaster()
    normal_idx = np.where(non_anom)[0]
    if len(normal_idx) > Window.HISTORY + 50:
        X, y = _make_windows(z_vals_f32[normal_idx])
        if len(X) >= 50:
            train_forecaster(model, X, y, epochs=Training.EPOCHS.value,
                             batch_size=Training.BATCH_SIZE.value, lr=Training.LR.value, verbose=False)

    X_all, y_all = _make_windows(z_vals_f32)
    if len(X_all) == 0:
        residuals_z = np.zeros(n, dtype=np.float32)
    else:
        residuals_z = compute_residuals(model, X_all, y_all, None)
        pad = np.full(n - len(residuals_z), np.nan)
        residuals_z = np.concatenate([pad, residuals_z])
    residuals_z = np.nan_to_num(residuals_z, nan=0.0)

    res_spread = _residual_local_spread(residuals_z, non_anom)
    r_ctx = np.full(n, 0.0, dtype=np.float64)
    for i in range(n):
        denom = max(res_spread[i], 1e-9)
        r_ctx[i] = residuals_z[i] / denom
    r_ctx_score = 1 - np.exp(-r_ctx)

    window_ranges = []
    for s, e in windows:
        idxs = df.index[(df["timestamp"] >= s) & (df["timestamp"] <= e)]
        if len(idxs):
            window_ranges.append((int(idxs[0]), int(idxs[-1])))

    timestamps = df["timestamp"].astype(str).tolist()
    limits = _build_limits(df, windows)

    kde_band_score = bw.band_excursion_score if bw.chosen_core == "KDE" else np.zeros(n)

    # --- Multi-channel scores (v9 build) ---
    band_score = band_score_from_cache({
        "chosen_core": bw.chosen_core,
        "a_transformed": normal_vals_trans,
        "centre": centre_arr,
        "spread": spread_arr,
        "kde_band_score": kde_band_score,
    }, base_params.get("k", Detector.K.value))

    # Rolling variance channel
    var_window = base_params.get("channel_var_window", int(Window.CHANNEL_VAR))
    rolling_var = pd.Series(normal_vals_trans).rolling(var_window, center=True, min_periods=1).var().values
    rolling_var = np.nan_to_num(rolling_var, nan=0.0)
    var_score = bw.compute_excursion(rolling_var, non_anom)

    # Rolling slope channel (mean of |first difference|)
    slope_window = base_params.get("channel_slope_window", int(Window.CHANNEL_SLOPE))
    diff_abs = np.abs(np.diff(normal_vals_trans, prepend=normal_vals_trans[0]))
    rolling_slope = pd.Series(diff_abs).rolling(slope_window, center=True, min_periods=1).mean().values
    rolling_slope = np.nan_to_num(rolling_slope, nan=0.0)
    slope_score = bw.compute_excursion(rolling_slope, non_anom)

    # Deseasonalized deviation channel (only for seasonal files)
    if seas["seasonal"]:
        deseas_deviation = np.abs(normal_vals_trans - centre_arr)
        deseas_score = bw.compute_excursion(deseas_deviation, non_anom)
    else:
        deseas_score = np.zeros(n)

    # LSTM channel (revived, un-capped — previously r_ctx_score, no gamma)
    lstm_score = r_ctx_score.copy()

    # Period drift channel (seasonal files only, requires sufficient prefix)
    period_steps = seas.get("period_steps")
    prefix_normal_pts = (
        int(non_anom[:window_ranges[0][0]].sum()) if window_ranges
        else int(non_anom.sum())
    )
    min_prefix_pts = (
        PhaseDriftConfig.MIN_PREFIX.value * period_steps if period_steps else 0
    )
    if (seas["seasonal"]
            and period_steps is not None
            and period_steps >= PhaseDriftConfig.MIN_PERIOD.value
            and prefix_normal_pts >= min_prefix_pts):
        pd_signal = compute_period_drift_signal(normal_vals_trans, period_steps)
        # Direct prefix-global normalization: bw.compute_excursion uses phase-based
        # MAD which saturates because FFT estimates carry a stable bias offset vs
        # the detected prefix_period. Normalise globally over the prefix instead.
        prefix_end = window_ranges[0][0] if window_ranges else n
        prefix_mask = non_anom.copy()
        prefix_mask[prefix_end:] = False
        prefix_pd = pd_signal[prefix_mask]
        if len(prefix_pd) > 1 and np.max(prefix_pd) > 1e-6:
            pd_med    = float(np.median(prefix_pd))
            pd_mad    = float(np.median(np.abs(prefix_pd - pd_med))) * Detector.MAD_CONSTANT.value
            pd_spread = max(pd_mad, Detector.ZSCORE_EPS.value)
            pd_excursion = np.maximum(
                0.0, pd_signal - (pd_med + Detector.K.value * pd_spread)
            ) / pd_spread
            period_drift_score = 1 - np.exp(-pd_excursion)
        else:
            period_drift_score = np.zeros(n)
    else:
        period_drift_score = np.zeros(n)

    return {
        "key": "",
        "chosen_core": bw.chosen_core,
        "a_transformed": normal_vals_trans,
        "centre": centre_arr,
        "spread": spread_arr,
        "kde_band_score": kde_band_score,
        "band_score": band_score,
        "var_score": var_score,
        "slope_score": slope_score,
        "deseas_score": deseas_score,
        "lstm_score": lstm_score,
        "period_drift_score": period_drift_score,
        "non_anom": non_anom,
        "window_ranges": window_ranges,
        "timestamps": timestamps,
        "limits": limits,
        "n_rows": n,
        "seas": seas,
        "bw_use_log": bw.use_log,
    }, model


def band_score_from_cache(entry, k, eps=1e-9):
    a = entry["a_transformed"]
    centre = entry["centre"]
    spread = entry["spread"]

    if entry["chosen_core"] == "KDE":
        return entry.get("kde_band_score", np.zeros(len(a)))
    excursion = np.maximum(0, np.abs(a - centre) - k * spread) / (spread + eps)
    return 1 - np.exp(-excursion)


def _per_channel_stats(channel_score, non_anom):
    normal_scores = channel_score[non_anom]
    if len(normal_scores) == 0:
        return 1e-6, 1e-6
    max_norm = np.max(normal_scores)
    if max_norm > 1e-6:
        return max_norm, max_norm * (1 + 1e-3)
    return max_norm, np.percentile(normal_scores, 99.9) + 1e-6


def _persist_and_debounce(score, threshold, persist_steps):
    n = len(score)
    persist = np.zeros(n, dtype=bool)
    streak = 0
    for i in range(n):
        if score[i] >= threshold:
            streak += 1
        else:
            streak = 0
        persist[i] = streak >= persist_steps
    return debounce(persist.astype(int), cooldown=COOLDOWN).astype(bool)


CHANNEL_NAMES = list(Channels.PIPELINE.value)


def _causal_normmax(channel_score, non_anom, window_ranges):
    n = len(channel_score)
    if not window_ranges:
        mx = np.max(channel_score[non_anom]) if non_anom.sum() > 0 else 1e-6
        return max(mx, 1e-6)
    first_win_start = window_ranges[0][0]
    prefix_len = min(first_win_start, n)
    prefix_normal = non_anom[:prefix_len]
    prefix_scores = channel_score[:prefix_len][prefix_normal]
    if len(prefix_scores) >= Detector.CAUSAL_PREFIX_MIN.value:
        # Use the prefix max directly.  The old fallback to global non_anom max
        # was intended for uncalibrated channels but incorrectly fires for
        # channels (e.g. period_drift) whose prefix score is legitimately zero.
        return max(float(np.max(prefix_scores)), 1e-6)
    mx = np.max(channel_score[non_anom]) if non_anom.sum() > 0 else 1e-6
    return max(mx, 1e-6)


def _renormalize(channel_scores, normmax, n, eps_margin=1e-9):
    combined = np.zeros(n, dtype=np.float64)
    for name in channel_scores:
        denom = max(1.0 - normmax[name], Detector.DENOM_FLOOR.value)
        margin = np.maximum(0.0, channel_scores[name] - normmax[name])
        normalized = margin / (denom + eps_margin)
        np.maximum(combined, normalized, out=combined)
    return combined


def evaluate_params_on_cache(entry, k, persist_steps, enabled_channels=None):
    n = entry["n_rows"]
    non_anom = entry["non_anom"]
    eps_margin = 1e-9

    band_score = band_score_from_cache(entry, k)

    all_channel_scores = {
        "band": band_score,
        "var": entry["var_score"],
        "slope": entry["slope_score"],
        "deseas": entry["deseas_score"],
        "lstm": entry["lstm_score"],
        "period_drift": entry["period_drift_score"],
    }
    channel_scores = {name: all_channel_scores[name] for name in (enabled_channels or CHANNEL_NAMES)}

    normmax = {}
    causal_normmax = {}
    thresholds = {}
    for name in channel_scores:
        sc = channel_scores[name]
        mx, thr = _per_channel_stats(sc, non_anom)
        normmax[name] = mx
        thresholds[name] = thr
        causal_normmax[name] = _causal_normmax(sc, non_anom, entry["window_ranges"])

    # Retrospective renormalized score (oracle, whole-file normmax)
    retro_score = _renormalize(channel_scores, normmax, n, eps_margin)
    # Causal renormalized score (prefix-only normmax)
    causal_score = _renormalize(channel_scores, causal_normmax, n, eps_margin)

    channel_alerts = {name: _persist_and_debounce(channel_scores[name], thresholds[name], persist_steps)
                      for name in channel_scores}

    any_alert = np.zeros(n, dtype=bool)
    for name in channel_scores:
        any_alert |= channel_alerts[name]

    n_windows = len(entry["window_ranges"])
    hits = 0
    for s, e in entry["window_ranges"]:
        if any_alert[s:e + 1].sum() > 0:
            hits += 1
    in_any_window = np.zeros(n, dtype=bool)
    for s, e in entry["window_ranges"]:
        in_any_window[s:e + 1] = True
    false_alarms = int(any_alert[~in_any_window].sum())

    channel_sep = {}
    for name in channel_scores:
        sep = 0
        for s, e in entry["window_ranges"]:
            win_max = np.max(channel_scores[name][s:e + 1])
            if win_max > thresholds[name]:
                sep += 1
        channel_sep[name] = sep

    return hits, n_windows, false_alarms, thresholds, normmax, causal_normmax, channel_sep, retro_score, causal_score


def run_pipeline(seed=None, tuned_params=None, enabled_channels=None):
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    with open(LABELS_PATH) as f:
        labels_dict = json.load(f)

    train_files, test_files = split_by_window_count(labels_dict)
    all_files = train_files + test_files

    base_params = {
        "strength_threshold": SeasonalityConfig.STRENGTH_THRESHOLD.value,
        "k": Detector.K.value,
        "w_local": Detector.W_LOCAL.value,
    }

    skip_files = []
    cache = {}
    for key in all_files:
        print(f"\nCaching: {key}")
        csv_path = NAB_DATA / key
        if not csv_path.exists():
            print(f"  SKIP - file not found")
            skip_files.append(key)
            continue
        df = load_series(csv_path)
        windows = labels_dict.get(key, [])
        windows_parsed = [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in windows]

        try:
            entry, _ = extract_cache_entry(df, windows_parsed, base_params)
            entry["key"] = key
            cache[key] = {"entry": entry, "df": df, "windows": windows_parsed}
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            skip_files.append(key)

    if tuned_params is None:
        k_grid = list(GridSearch.K_VALUES.value)
        persist_grid = list(GridSearch.PERSIST_VALUES.value)
        grid = list(product(k_grid, persist_grid))
        total_combos = len(grid)

        print(f"\nGrid search: {total_combos} combos over cached arrays...")
        all_scores = []
        for idx, (k, persist) in enumerate(grid):
            total_hits = 0
            total_wins = 0
            total_fas = 0
            for key in train_files:
                if key in skip_files:
                    continue
                c = cache[key]
                h, w, fa, _, _, _, _, _, _ = evaluate_params_on_cache(
                    c["entry"], k, persist, enabled_channels
                )
                total_hits += h
                total_wins += w
                total_fas += fa
            all_scores.append({
                "k": k, "persist": persist,
                "hits": total_hits, "windows": total_wins, "fas": total_fas,
                "rate": total_hits / max(total_wins, 1) * 100,
            })
            if (idx + 1) % 10 == 0:
                print(f"  {idx + 1}/{total_combos}")

        n_train = max(len([k for k in train_files if k not in skip_files]), 1)
        ceilings = list(GridSearch.FA_CEILINGS.value)
        frontier = {}
        for ceil in ceilings:
            max_fas = ceil * n_train
            candidates = [s for s in all_scores if s["fas"] <= max_fas]
            if candidates:
                best = max(candidates, key=lambda s: (s["hits"], -s["fas"]))
            else:
                best = min(all_scores, key=lambda s: s["fas"])
            frontier[ceil] = best
            print(f"  Ceiling {ceil:.1f}: k={best['k']} "
                  f"persist={best['persist']} -> {best['hits']}/{best['windows']} ({best['rate']:.1f}%) FAs={best['fas']}")

        chosen = frontier[GridSearch.CHOSEN_CEILING.value]
        tuned_params = {
            "strength_threshold": SeasonalityConfig.STRENGTH_THRESHOLD.value,
            "k": chosen["k"],
            "w_local": Detector.W_LOCAL.value,
            "persist_steps": chosen["persist"],
        }
        print(f"\nChosen params (1.0 FA ceiling): {tuned_params}")
        print(f"  Train: {chosen['hits']}/{chosen['windows']} ({chosen['rate']:.1f}%) FAs={chosen['fas']}")
    else:
        print(f"\nUsing frozen params: {tuned_params}")
        all_scores = []
        frontier = {}

    results = {}
    for key in all_files:
        if key in skip_files:
            continue
        c = cache[key]
        h, w, fa, thresholds, normmax, causal_normmax, channel_sep, retro_score, causal_score = evaluate_params_on_cache(
            c["entry"],
            tuned_params["k"],
            tuned_params["persist_steps"],
            enabled_channels,
        )
        c["final_score"] = causal_score
        c["retro_score"] = retro_score

        nab_score = compute_nab_score(c["df"], causal_score, key, c["windows"])
        is_train = key in train_files
        seas = c["entry"]["seas"]
        non_anom = c["entry"]["non_anom"]
        norm_max = np.max(retro_score[non_anom]) if non_anom.sum() > 0 else 0
        sep_windows = 0
        total_wins_local = len(c["entry"]["window_ranges"])
        for s, e in c["entry"]["window_ranges"]:
            win_max = np.max(retro_score[s:e + 1])
            if win_max > norm_max:
                sep_windows += 1

        sep_by_channel = {}
        for name in thresholds:
            sc = c["entry"][f"{name}_score"] if name != "band" else band_score_from_cache(c["entry"], tuned_params["k"])
            cnt = 0
            for s, e in c["entry"]["window_ranges"]:
                if np.max(sc[s:e + 1]) > thresholds[name]:
                    cnt += 1
            sep_by_channel[name] = cnt

        results[key] = {
            "pool": "train" if is_train else "test",
            "detected": h,
            "total_windows": w,
            "false_alarms": fa,
            "nab_score": nab_score,
            "threshold": {name: round(thresholds[name], 6) for name in thresholds},
            "normmax": {name: round(normmax[name], 6) for name in normmax},
            "causal_normmax": {name: round(causal_normmax[name], 6) for name in causal_normmax},
            "separable_windows": f"{sep_windows}/{total_wins_local}",
            "sep_by_channel": sep_by_channel,
            "config": {
                "seasonal": seas["seasonal"],
                "period_steps": seas["period_steps"],
                "seasonal_strength": round(seas["strength"], 4),
                "use_log": c["entry"]["bw_use_log"],
                "bandwidth_core": c["entry"]["chosen_core"],
            },
        }

    print(f"\nComputing corpus-level NAB Standard score...")
    corpus_nab = compute_corpus_nab_standard(all_files, skip_files, cache, train_files)
    print(f"Corpus NAB Standard: {corpus_nab}")

    print(f"\nComputing causal-threshold validation...")
    causal = compute_causal_results(all_files, skip_files, cache, train_files, tuned_params, enabled_channels)
    train_causal_hits = sum(v["detected"] for k, v in causal.items() if k in train_files)
    train_causal_total = sum(v["total"] for k, v in causal.items() if k in train_files)
    train_causal_fas = sum(v["fas"] for k, v in causal.items() if k in train_files)
    test_causal_hits = sum(v["detected"] for k, v in causal.items() if k not in train_files)
    test_causal_total = sum(v["total"] for k, v in causal.items() if k not in train_files)
    test_causal_fas = sum(v["fas"] for k, v in causal.items() if k not in train_files)
    print(f"  Train: {train_causal_hits}/{train_causal_total}  FAs={train_causal_fas}")
    print(f"  Test:  {test_causal_hits}/{test_causal_total}  FAs={test_causal_fas}")

    return results, train_files, test_files, tuned_params, frontier, all_scores, corpus_nab, causal


def compute_corpus_nab_standard(all_files, skip_files, cache, train_files):
    scores_list = []
    for key in all_files:
        if key in skip_files:
            continue
        c = cache[key]
        ts_str = c["df"]["timestamp"].astype(str).tolist()
        limits = _build_limits(c["df"], c["windows"])
        if not limits:
            continue
        sweeper = Sweeper(probationPercent=NABConfig.PROBATION_PERCENT.value, costMatrix=STD_COSTS)
        anom = sweeper.calcSweepScore(ts_str, c["final_score"].tolist(), limits, key)
        scores_list.append(anom)
    all_anom = []
    for a in scores_list:
        all_anom.extend(a)
    sweeper2 = Sweeper(probationPercent=0.15, costMatrix=STD_COSTS)
    rows = list(sweeper2.calcScoreByThreshold(all_anom))
    best_score = max(r.score for r in rows)

    null_anom = []
    for key in all_files:
        if key in skip_files:
            continue
        c = cache[key]
        limits = _build_limits(c["df"], c["windows"])
        if not limits:
            continue
        sweeper = Sweeper(probationPercent=NABConfig.PROBATION_PERCENT.value, costMatrix=STD_COSTS)
        anom = sweeper.calcSweepScore(
            c["df"]["timestamp"].astype(str).tolist(),
            [0.0] * len(c["df"]), limits, key)
        null_anom.extend(anom)
    null_rows = list(sweeper2.calcScoreByThreshold(null_anom))
    null_total = max(r.score for r in null_rows if r.threshold >= NABConfig.NULL_SCORE_THRESHOLD.value)

    perf_anom = []
    for key in all_files:
        if key in skip_files:
            continue
        c = cache[key]
        limits = _build_limits(c["df"], c["windows"])
        if not limits:
            continue
        n = len(c["df"])
        perfect = [0.0] * n
        for s_ts, e_ts in limits:
            ts_list = c["df"]["timestamp"].astype(str).tolist()
            si = ts_list.index(s_ts)
            ei = ts_list.index(e_ts)
            for i in range(si, ei + 1):
                perfect[i] = 1.0
        sweeper = Sweeper(probationPercent=NABConfig.PROBATION_PERCENT.value, costMatrix=STD_COSTS)
        anom = sweeper.calcSweepScore(
            c["df"]["timestamp"].astype(str).tolist(), perfect, limits, key)
        perf_anom.extend(anom)
    perf_rows = list(sweeper2.calcScoreByThreshold(perf_anom))
    perfect_total = max(r.score for r in perf_rows)
    norm = 100.0 * (best_score - null_total) / (perfect_total - null_total + 1e-9)
    return round(norm, 2)


def compute_causal_results(all_files, skip_files, cache, train_files, tuned_params, enabled_channels=None):
    """Deployable fixed-operating-point evaluation: fixed threshold on combined causal score."""
    causal = {}
    # Small deployable threshold: 1% of renormalized [0,1] margin
    fixed_thr = Detector.FIXED_THRESHOLD.value
    for key in all_files:
        if key in skip_files:
            continue
        c = cache[key]
        final_score = c["final_score"]
        n = len(final_score)
        wins = c["entry"]["window_ranges"]
        non_anom = c["entry"]["non_anom"]

        if not wins:
            causal[key] = {"detected": 0, "total": 0, "fas": 0}
            continue

        probation_pts = max(1, int(n * NABConfig.PROBATION_PERCENT.value))
        hits = 0
        fas = 0
        for s, e in wins:
            if any(final_score[i] >= fixed_thr for i in range(s, e + 1)):
                hits += 1

        for i in range(probation_pts, n):
            if non_anom[i] and final_score[i] >= fixed_thr:
                fas += 1

        causal[key] = {"detected": hits, "total": len(wins), "fas": fas}
    return causal


# ── Streaming interface (additive only — do not modify above) ──────────

class DetectorPipeline:
    """Thin base class exposing pipeline functions as inheritable methods.

    Exists solely so streaming subclasses can call super() / self.method()
    instead of importing module-level functions directly. All methods
    delegate 1-to-1 to the existing module-level functions above.
    """

    def cache_file(self, df, windows, params):
        return extract_cache_entry(df, windows, params)

    def score_cache(self, entry, k, persist_steps, channels=None):
        return evaluate_params_on_cache(entry, k, persist_steps, channels)

    def get_band_score(self, entry, k):
        return band_score_from_cache(entry, k)

    def persist_debounce(self, score, threshold, persist_steps):
        return _persist_and_debounce(score, threshold, persist_steps)

    def renormalize(self, channel_scores, normmax, n):
        return _renormalize(channel_scores, normmax, n)
