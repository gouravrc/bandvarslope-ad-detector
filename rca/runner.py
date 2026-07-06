"""RCA corpus runner — runs band+var+slope detection on NAB corpus,
then applies RCA engine. Writes per-file JSON to master/iteration_4/results/
and a corpus summary to master/iteration_4/analysis/analysis_v1.md.

Usage: python -m rca.runner
"""
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_series
from src.enums import Window
from detector.pipeline import (
    extract_cache_entry,
    evaluate_params_on_cache,
    band_score_from_cache,
)
from rca.engine.engine import rcas_for_file, summarize_alerts

REPO_ROOT = Path(__file__).resolve().parent.parent
NAB_DATA = REPO_ROOT / "benchmark/NAB/data"
LABELS_PATH = REPO_ROOT / "benchmark/NAB/labels/combined_windows.json"
RESULTS_DIR = REPO_ROOT / "master/iteration_4/results"
ANALYSIS_DIR = REPO_ROOT / "master/iteration_4/analysis"

PARAMS = {
    "k": 3.0,
    "persist": 1,
    "strength_threshold": 0.3,
    "w_local": 48,
    "enabled_channels": ["band", "var", "slope"],
}

COOLDOWN = Window.COOLDOWN


def load_labels(path: Path) -> dict:
    with open(path) as f:
        raw = json.load(f)
    return raw


def key_to_category_basename(key: str):
    parts = key.split("/")
    if len(parts) >= 2:
        return parts[0], parts[-1].replace(".csv", "")
    return "uncategorized", parts[-1].replace(".csv", "")


def main():
    print("=" * 60)
    print("RCA Corpus Runner")
    print(f"Started: {datetime.now().isoformat()}")
    print("=" * 60)

    labels_dict = load_labels(LABELS_PATH)
    all_keys = sorted(labels_dict.keys())
    print(f"Processing {len(all_keys)} NAB files...")

    all_alerts = []
    per_file_summaries = []

    for idx, key in enumerate(all_keys):
        print(f"\n[{idx + 1}/{len(all_keys)}] {key}")

        csv_path = NAB_DATA / key
        if not csv_path.exists():
            print(f"  SKIP — file not found")
            continue

        df = load_series(csv_path)
        windows = labels_dict.get(key, [])
        windows_parsed = [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in windows]

        try:
            entry, _ = extract_cache_entry(
                df, windows_parsed,
                {"strength_threshold": PARAMS["strength_threshold"],
                 "k": PARAMS["k"], "w_local": PARAMS["w_local"]},
            )
        except Exception as e:
            print(f"  ERROR in extract_cache_entry: {e}")
            import traceback
            traceback.print_exc()
            continue

        try:
            hits, n_windows, fas, thresholds, normmax, causal_normmax, channel_sep, retro_score, causal_score = \
                evaluate_params_on_cache(
                    entry, k=PARAMS["k"], persist_steps=PARAMS["persist"],
                    enabled_channels=PARAMS["enabled_channels"],
                )
        except Exception as e:
            print(f"  ERROR in evaluate_params_on_cache: {e}")
            import traceback
            traceback.print_exc()
            continue

        band_sc = band_score_from_cache(entry, k=PARAMS["k"])
        var_sc = entry["var_score"]
        slope_sc = entry["slope_score"]
        channel_scores = {"band": band_sc, "var": var_sc, "slope": slope_sc}

        raw_values = df["value"].values
        timestamps = df["timestamp"].astype(str).tolist()

        COMBINED_THRESHOLD = 0.01
        alert_indices = []
        in_run = False
        cooldown_until = -1
        for row_i, sc in enumerate(causal_score):
            if sc >= COMBINED_THRESHOLD:
                if not in_run:
                    in_run = True
                    if row_i > cooldown_until:
                        alert_indices.append(row_i)
                        cooldown_until = row_i + COOLDOWN
            else:
                in_run = False

        alerts = rcas_for_file(
            channel_scores,
            causal_normmax,
            thresholds,
            causal_score,
            raw_values,
            timestamps,
            alert_indices=alert_indices,
            combined_threshold=COMBINED_THRESHOLD,
        )

        summary = summarize_alerts(alerts)
        summary["file"] = key
        summary["detected_windows"] = hits
        summary["total_windows"] = n_windows
        summary["false_alarms"] = fas
        summary["core"] = entry["chosen_core"]
        summary["seasonal"] = entry["seas"]["seasonal"]
        per_file_summaries.append(summary)
        all_alerts.extend(alerts)

        category, basename = key_to_category_basename(key)
        out_dir = RESULTS_DIR / category
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{basename}.json"

        file_output = {
            "file": key,
            "total_alerts": len(alerts),
            "alerts": alerts,
        }
        with open(out_path, "w") as f:
            json.dump(file_output, f, indent=2, default=str)

        print(f"  Alerts: {len(alerts)}  Windows: {hits}/{n_windows}  FAs: {fas}")
        if alerts:
            top_type = Counter(a["type"] for a in alerts).most_common(1)[0][0]
            print(f"  Top type: {top_type}")

    corpus_summary = summarize_alerts(all_alerts)
    corpus_summary["total_files"] = len(per_file_summaries)

    type_counter: Counter = Counter()
    for s in per_file_summaries:
        type_counter.update(s.get("by_type", {}))
    corpus_summary["corpus_by_type"] = dict(type_counter.most_common())

    severity_counter: Counter = Counter()
    for s in per_file_summaries:
        severity_counter.update(s.get("by_severity", {}))
    corpus_summary["corpus_by_severity"] = dict(severity_counter.most_common())

    channel_counter: Counter = Counter()
    for s in per_file_summaries:
        channel_counter.update(s.get("top_channels", {}))
    corpus_summary["corpus_top_channels"] = dict(channel_counter.most_common())

    total_windows_detected = sum(s["detected_windows"] for s in per_file_summaries)
    total_windows = sum(s["total_windows"] for s in per_file_summaries)
    total_false_alarms = sum(s["false_alarms"] for s in per_file_summaries)
    corpus_summary["total_windows_detected"] = total_windows_detected
    corpus_summary["total_windows"] = total_windows
    corpus_summary["total_false_alarms"] = total_false_alarms
    corpus_summary["uncalibrated_count"] = sum(1 for a in all_alerts if a.get("has_uncalibrated_channels", False))

    example_alerts = []
    seen_types: set[str] = set()
    for a in all_alerts:
        if a["type"] not in seen_types:
            example_alerts.append(a)
            seen_types.add(a["type"])
            if len(seen_types) >= 5:
                break

    print("\n" + "=" * 60)
    print("CORPUS SUMMARY")
    print("=" * 60)
    print(f"Files processed: {len(per_file_summaries)}")
    print(f"Total alerts: {corpus_summary['total_alerts']}")
    print(f"Windows detected: {total_windows_detected}/{total_windows}")
    print(f"Total FAs: {total_false_alarms}")
    print(f"By type: {corpus_summary['corpus_by_type']}")
    print(f"By severity: {corpus_summary['corpus_by_severity']}")
    print(f"Top channels: {corpus_summary['corpus_top_channels']}")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_VERSION = "v4"
    report_path = ANALYSIS_DIR / f"analysis_{REPORT_VERSION}.md"

    with open(report_path, "w") as f:
        f.write(f"# Analysis {REPORT_VERSION} (iteration 4) — RCA Corpus Run (calibration threshold fix)\n\n")
        f.write(f"Date: {datetime.now().isoformat()}\n")
        f.write(f"Author\n\n")
        f.write("---\n\n")

        f.write("## Diff vs analysis_v3 (pre-fix baseline)\n\n")
        f.write("| Metric | v3 | v4 (fixed) | Delta |\n")
        f.write("|---|---|---|---|\n")
        f.write(f"| Total alerts | 196 | {corpus_summary['total_alerts']} | {corpus_summary['total_alerts'] - 196} |\n")
        f.write(f"| Windows detected | 96/116 | {total_windows_detected}/{total_windows} | {total_windows_detected - 96} |\n")
        f.write(f"| FAs | 0 | {total_false_alarms} | {total_false_alarms} |\n")
        f.write(f"| Uncalibrated alert count | 0 | {corpus_summary.get('uncalibrated_count', '?')} | — |\n\n")
        f.write("| Parameter | Value |\n")
        f.write("|---|---|\n")
        for k, v in PARAMS.items():
            if k == "enabled_channels":
                f.write(f"| {k} | {', '.join(v)} |\n")
            else:
                f.write(f"| {k} | {v} |\n")
        f.write(f"| cooldown | {COOLDOWN} |\n\n")

        f.write("## Corpus Summary\n\n")
        f.write(f"- **Files processed**: {len(per_file_summaries)}\n")
        f.write(f"- **Total alerts**: {corpus_summary['total_alerts']}\n")
        f.write(f"- **Windows detected**: {total_windows_detected}/{total_windows}\n")
        f.write(f"- **Total false alarms**: {total_false_alarms}\n\n")

        f.write("### By Type\n\n")
        f.write("| Type | Count |\n")
        f.write("|---|---|\n")
        for typ, cnt in corpus_summary["corpus_by_type"].items():
            f.write(f"| {typ} | {cnt} |\n")
        f.write("\n")

        f.write("### By Severity\n\n")
        f.write("| Severity | Count |\n")
        f.write("|---|---|\n")
        for sev, cnt in corpus_summary["corpus_by_severity"].items():
            f.write(f"| {sev} | {cnt} |\n")
        f.write("\n")

        f.write("### Top Contributing Channels\n\n")
        f.write("| Channel | Count (as primary) |\n")
        f.write("|---|---|\n")
        for ch, cnt in corpus_summary["corpus_top_channels"].items():
            f.write(f"| {ch} | {cnt} |\n")
        f.write("\n")

        f.write("## Per-File Breakdown\n\n")
        f.write("| File | Alerts | Detected Windows | FAs | Top Type | Severities | Primary Channel | Core |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for s in sorted(per_file_summaries, key=lambda x: x["file"]):
            top_type = list(s.get("by_type", {}).keys())[0] if s.get("by_type") else "—"
            sev_str = ", ".join(f"{k}={v}" for k, v in s.get("by_severity", {}).items())
            top_ch = list(s.get("top_channels", {}).keys())[0] if s.get("top_channels") else "—"
            f.write(f"| {s['file']} | {s['total_alerts']} | {s['detected_windows']}/{s['total_windows']} | {s['false_alarms']} | {top_type} | {sev_str} | {top_ch} | {s['core']} |\n")
        f.write("\n")

        f.write("## Example Alert Explanations\n\n")
        f.write("```\n")
        for a in example_alerts:
            f.write(f"[{a['type']}] sev={a['severity_ratio']} dir={a['direction']} rows={a['duration_rows']} "
                    f"channels={','.join(a['active_channels'])} | {a['explanation']}\n")
        f.write("```\n")

    print(f"\nReport written to: {report_path}")
    print("Done.")


if __name__ == "__main__":
    main()
