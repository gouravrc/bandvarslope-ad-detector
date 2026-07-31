"""
Diagnostic plots for the ARTime NAB detector, built from precomputed results.

ARTime (github.com/MarkNZed/ARTimeNAB.jl) runs in Julia via `juliacall`, which
is not installed in this environment. Rather than installing a new language
runtime, this script plots directly from the results ARTime already produced
in `benchmark/NAB/results/ARTime/<category>/ARTime_<file>.csv`, which contain
per-row timestamp, value, anomaly_score, and ground-truth label for all 58
NAB files.

Generates one two-panel figure per file, styled to match plot_diagnostics.py:
  Panel 0 : raw time series + anomaly windows (shaded) + alert markers
  Panel 1 : ARTime anomaly_score + NAB-optimized "standard" threshold + alerts

Alerts are the first row of each contiguous run where anomaly_score crosses
the single global threshold NAB's optimizer found for ARTime under the
"standard" cost profile (benchmark/NAB/config/thresholds.json). This mirrors
how NAB scoring treats a detector: one threshold, applied uniformly.

Run from repo root:
    python3 plot_diagnostics_artime.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "benchmark" / "NAB" / "results" / "ARTime"
THRESHOLDS_PATH = REPO_ROOT / "benchmark" / "NAB" / "config" / "thresholds.json"
OUTPUT_DIR = REPO_ROOT / "output" / "diagnostic_plots" / "ARTime"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PROBATION_PERCENT = 0.15  # NAB convention: ignore false alarms in the warm-up window

# ── Visual style (matches plot_diagnostics.py) ──────────────────────────────
WINDOW_COLOR   = "#ef4444"
ALERT_COLOR    = "#ef4444"
SERIES_COLOR   = "#1e40af"
SCORE_COLOR    = "#0d9488"   # teal — distinguishes ARTime's single score from
                              # our detector's purple "combined causal score"
THR_COLOR      = "#f59e0b"


def _dedupe_legend(ax, loc="upper left"):
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    uniq = [(h, l) for h, l in zip(handles, labels)
            if not (l in seen or seen.update({l: 1}))]
    if uniq:
        ax.legend(*zip(*uniq), loc=loc, fontsize=8)


def _label_windows(label_col):
    """Contiguous runs of label==1 as (start_idx, end_idx) inclusive."""
    windows = []
    in_window = False
    start = None
    for i, v in enumerate(label_col):
        if v and not in_window:
            in_window = True
            start = i
        elif not v and in_window:
            in_window = False
            windows.append((start, i - 1))
    if in_window:
        windows.append((start, len(label_col) - 1))
    return windows


def _shade_windows(ax, timestamps, window_ranges, alpha=0.12):
    for i, (s, e) in enumerate(window_ranges):
        label = "anomaly window" if i == 0 else "_"
        ax.axvspan(timestamps[s], timestamps[e],
                   color=WINDOW_COLOR, alpha=alpha, label=label)


def _alert_dots(ax, timestamps, alert_mask, y_values, size=14):
    t = timestamps[alert_mask]
    v = y_values[alert_mask]
    if len(t):
        ax.scatter(t, v, color=ALERT_COLOR, s=size, zorder=6, label="alert")


def _first_crossings(score, threshold):
    """First row of each contiguous run where score >= threshold."""
    above = score >= threshold
    mask = np.zeros(len(score), dtype=bool)
    prev = False
    for i, a in enumerate(above):
        if a and not prev:
            mask[i] = True
        prev = a
    return mask


def plot_file(key, category, fname, df, window_ranges, threshold):
    n = len(df)
    timestamps = pd.to_datetime(df["timestamp"]).values
    values = df["value"].values
    score = df["anomaly_score"].values

    alert_mask = _first_crossings(score, threshold)

    probation_n = int(n * PROBATION_PERCENT)
    in_any_window = np.zeros(n, dtype=bool)
    for s, e in window_ranges:
        in_any_window[s:e + 1] = True
    false_alarms = int(np.sum(alert_mask[probation_n:] & ~in_any_window[probation_n:]))
    hits = sum(1 for s, e in window_ranges if alert_mask[s:e + 1].any())

    fig, axes = plt.subplots(2, 1, figsize=(15, 5.6), sharex=False)

    fig.suptitle(
        f"{category} / {fname}  (ARTime — Adaptive Resonance Theory, Julia/HTM-style online detector)\n"
        f"detected={hits}/{len(window_ranges)} windows  false_alarms={false_alarms}  "
        f"threshold={threshold:.5f} (NAB standard profile, global)",
        fontsize=11, fontweight="bold", y=1.03,
    )

    # Panel 0: raw series
    ax = axes[0]
    ax.plot(timestamps, values, lw=0.7, color=SERIES_COLOR, label="value", zorder=2)
    _shade_windows(ax, timestamps, window_ranges, alpha=0.18)
    _alert_dots(ax, timestamps, alert_mask, values, size=14)
    ax.set_ylabel("value", fontsize=9)
    ax.set_title("Raw time series — anomaly windows (shaded) + alerts (red dots)", fontsize=9)
    _dedupe_legend(ax)

    # Panel 1: ARTime anomaly_score
    ax = axes[1]
    ax.fill_between(timestamps, score, alpha=0.25, color=SCORE_COLOR)
    ax.plot(timestamps, score, lw=0.7, color=SCORE_COLOR, label="ARTime anomaly_score")
    ax.axhline(threshold, color=THR_COLOR, lw=1.1, ls="--",
               label=f"threshold = {threshold:.5f}")
    _shade_windows(ax, timestamps, window_ranges, alpha=0.10)
    _alert_dots(ax, timestamps, alert_mask, score, size=16)
    ax.set_ylabel("score [0, 1]", fontsize=9)
    ax.set_title("ARTime anomaly_score — alerts (red dots) at first threshold crossing per run", fontsize=9)
    ax.set_ylim(-0.02, 1.05)
    _dedupe_legend(ax)

    plt.tight_layout()
    safe_name = f"{category}_{fname}"
    out_path = OUTPUT_DIR / f"{safe_name}.png"
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path, hits, len(window_ranges), false_alarms


def main():
    with open(THRESHOLDS_PATH) as f:
        threshold = json.load(f)["ARTime"]["standard"]["threshold"]

    csv_paths = sorted(RESULTS_DIR.glob("*/ARTime_*.csv"))
    print(f"Found {len(csv_paths)} ARTime result files. Global standard threshold = {threshold:.6f}")

    saved = []
    for csv_path in csv_paths:
        category = csv_path.parent.name
        fname = csv_path.stem[len("ARTime_"):]
        key = f"{category}/{fname}.csv"

        df = pd.read_csv(csv_path)
        window_ranges = _label_windows(df["label"].values)

        print(f"\n{'-'*60}\n  {key}  rows={len(df)}  windows={len(window_ranges)}")
        try:
            out, hits, n_windows, fas = plot_file(key, category, fname, df, window_ranges, threshold)
            print(f"  detected={hits}/{n_windows}  FAs={fas}\n  -> {out}")
            saved.append(out)
        except Exception as exc:
            import traceback
            print(f"  ERROR: {exc}")
            traceback.print_exc()

    print(f"\n{'='*60}\nSaved {len(saved)} plots to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
