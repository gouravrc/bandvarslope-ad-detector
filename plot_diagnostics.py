"""
Diagnostic plots for the multi-channel anomaly detector (Iteration 3).

Generates one multi-panel figure per file showing:
  Panel 0 : raw time series + anomaly windows + alert markers
  Panel 1+ : per-channel score (band, var, slope, period_drift) + threshold
  Last     : combined causal score + alert markers

Run from repo root:
    python3 plot_diagnostics.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from src.data import load_series
from src.enums import Detector, Channels
from detector.pipeline import (
    extract_cache_entry,
    evaluate_params_on_cache,
    band_score_from_cache,
    _persist_and_debounce,
    LABELS_PATH,
    NAB_DATA,
)

# ── Config ────────────────────────────────────────────────────────────────────

BANKED_PARAMS = {"strength_threshold": 0.3, "k": 3.0, "w_local": 48}
K             = 3.0
PERSIST       = 1
ENABLED       = list(Channels.STREAMING.value)
FIXED_THR     = Detector.FIXED_THRESHOLD.value

# All 58 labeled NAB files — loaded dynamically from the labels JSON at runtime.
# FILES_TO_PLOT is built in main() after reading LABELS_PATH.
FILES_TO_PLOT = None

OUTPUT_DIR = REPO_ROOT / "output" / "diagnostic_plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Visual style ──────────────────────────────────────────────────────────────

CH_COLOR = {
    "band":         "#2563eb",   # blue
    "var":          "#16a34a",   # green
    "slope":        "#dc2626",   # red
    "period_drift": "#7c3aed",   # purple
}
CH_LABEL = {
    "band":         "Band (MAD/KDE excursion)",
    "var":          "Var (rolling variance excursion)",
    "slope":        "Slope (rolling |Δ| excursion)",
    "period_drift": "Period Drift (ACF lag drop)",
}
WINDOW_COLOR  = "#ef4444"
ALERT_COLOR   = "#ef4444"
SERIES_COLOR  = "#1e40af"
COMBINED_COLOR= "#7c3aed"
THR_COLOR     = "#f59e0b"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _dedupe_legend(ax, loc="upper left"):
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    uniq = [(h, l) for h, l in zip(handles, labels)
            if not (l in seen or seen.update({l: 1}))]
    if uniq:
        ax.legend(*zip(*uniq), loc=loc, fontsize=8)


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


# ── Per-file plot ─────────────────────────────────────────────────────────────

def plot_file(key, subtitle, df, entry, causal_score, thresholds, causal_normmax):
    n          = len(df)
    timestamps = pd.to_datetime(df["timestamp"]).values
    values     = df["value"].values
    win_ranges = entry["window_ranges"]

    # Collect channel scores
    ch_scores = {}
    for ch in ENABLED:
        if ch == "band":
            ch_scores[ch] = band_score_from_cache(entry, K)
        else:
            s = entry.get(f"{ch}_score")
            if s is not None:
                ch_scores[ch] = s

    # Re-derive actual alert mask (per-channel persist+debounce OR-ed)
    alert_mask = np.zeros(n, dtype=bool)
    for ch, sc in ch_scores.items():
        thr = thresholds.get(ch, 0.0)
        if thr > 0:
            ch_alerts = _persist_and_debounce(sc, thr, PERSIST).astype(bool)
            alert_mask |= ch_alerts

    n_panels = 1 + len(ch_scores) + 1   # series + channels + combined
    fig, axes = plt.subplots(n_panels, 1,
                             figsize=(15, 2.8 * n_panels),
                             sharex=False)
    if n_panels == 1:
        axes = [axes]

    fname    = Path(key).stem
    category = Path(key).parent.name
    seas     = entry["seas"]
    fig.suptitle(
        f"{category} / {fname}\n"
        f"{subtitle}\n"
        f"seasonal={seas['seasonal']}  period={seas['period_steps']}  "
        f"strength={seas['strength']:.3f}  core={entry['chosen_core']}",
        fontsize=11, fontweight="bold", y=1.01,
    )

    # ── Panel 0: raw series ──────────────────────────────────────────────
    ax = axes[0]
    ax.plot(timestamps, values, lw=0.7, color=SERIES_COLOR, label="value", zorder=2)
    _shade_windows(ax, timestamps, win_ranges, alpha=0.18)
    _alert_dots(ax, timestamps, alert_mask, values, size=14)
    ax.set_ylabel("value", fontsize=9)
    ax.set_title("Raw time series — anomaly windows (shaded) + alerts (red dots)", fontsize=9)
    _dedupe_legend(ax)

    # ── Panels 1..N: channel scores ──────────────────────────────────────
    for i, (ch, sc) in enumerate(ch_scores.items()):
        ax  = axes[i + 1]
        col = CH_COLOR.get(ch, "gray")
        ax.fill_between(timestamps, sc, alpha=0.25, color=col)
        ax.plot(timestamps, sc, lw=0.7, color=col, label=CH_LABEL[ch])

        thr = thresholds.get(ch, 0.0)
        cnm = causal_normmax.get(ch, 0.0)
        ax.axhline(thr, color=THR_COLOR, lw=1.1, ls="--",
                   label=f"threshold = {thr:.5f}")
        ax.axhline(cnm, color="gray", lw=0.7, ls=":",
                   label=f"causal_normmax = {cnm:.5f}")

        _shade_windows(ax, timestamps, win_ranges, alpha=0.10)
        ax.set_ylabel("score [0, 1)", fontsize=9)
        ax.set_title(CH_LABEL[ch], fontsize=9)
        ax.set_ylim(bottom=-0.02)
        _dedupe_legend(ax)

    # ── Last panel: combined causal score ────────────────────────────────
    ax = axes[-1]
    ax.fill_between(timestamps, causal_score, alpha=0.20, color=COMBINED_COLOR)
    ax.plot(timestamps, causal_score, lw=0.8, color=COMBINED_COLOR,
            label="combined causal score")
    ax.axhline(FIXED_THR, color=THR_COLOR, lw=1.1, ls="--",
               label=f"alert threshold = {FIXED_THR}")
    _shade_windows(ax, timestamps, win_ranges, alpha=0.10)
    _alert_dots(ax, timestamps, alert_mask, causal_score, size=16)
    ax.set_ylabel("score", fontsize=9)
    ax.set_title("Combined causal score (max-pool across channels) — alerts (red dots)", fontsize=9)
    ax.set_ylim(bottom=-0.02)
    _dedupe_legend(ax)

    plt.tight_layout()
    safe_name = key.replace("/", "_").replace(".csv", "")
    out_path  = OUTPUT_DIR / f"{safe_name}.png"
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    with open(LABELS_PATH) as f:
        labels_dict = json.load(f)

    # Build file list: all 58 labeled files, subtitle = category / window count / pool
    all_keys = sorted(labels_dict.keys())
    multi_window_keys = {k for k, v in labels_dict.items() if len(v) > 1}

    files_to_plot = []
    for key in all_keys:
        n_wins = len(labels_dict[key])
        pool   = "train" if key in multi_window_keys else "test"
        cat    = Path(key).parent.name
        files_to_plot.append((key, f"{cat} | {n_wins} window(s) | {pool}"))

    print(f"Plotting all {len(files_to_plot)} labeled NAB files...")

    saved = []
    for key, subtitle in files_to_plot:
        print(f"\n{'─'*60}")
        print(f"  {key}")
        csv_path = NAB_DATA / key
        if not csv_path.exists():
            print(f"  SKIP — file not found at {csv_path}")
            continue

        df             = load_series(csv_path)
        windows        = labels_dict.get(key, [])
        windows_parsed = [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in windows]

        print(f"  rows={len(df)}  windows={len(windows_parsed)}")

        try:
            entry, _ = extract_cache_entry(df, windows_parsed, BANKED_PARAMS)
            entry["key"] = key

            (hits, n_windows, false_alarms, thresholds, normmax,
             causal_normmax, channel_sep, retro_score, causal_score) = evaluate_params_on_cache(
                entry, k=K, persist_steps=PERSIST, enabled_channels=ENABLED
            )
            print(f"  detected={hits}/{n_windows}  FAs={false_alarms}  "
                  f"core={entry['chosen_core']}  seasonal={entry['seas']['seasonal']}")

            out = plot_file(key, subtitle, df, entry,
                            causal_score, thresholds, causal_normmax)
            print(f"  → {out}")
            saved.append(out)

        except Exception as exc:
            import traceback
            print(f"  ERROR: {exc}")
            traceback.print_exc()

    print(f"\n{'='*60}")
    print(f"Saved {len(saved)} plots to: {OUTPUT_DIR}")
    for p in saved:
        print(f"  {p}")


if __name__ == "__main__":
    main()
