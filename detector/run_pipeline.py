"""Entry point for iteration-2 v9 multi-channel pipeline. Run: python -m detector.run_pipeline"""
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from src.enums import Window

from .pipeline import run_pipeline, CHANNEL_NAMES

def _category_breakdown(results):
    """Group results by NAB data category (top-level directory prefix)."""
    categories = {}
    for key, v in results.items():
        cat = key.split("/")[0]
        if cat not in categories:
            categories[cat] = {"detected": 0, "total_windows": 0, "false_alarms": 0}
        categories[cat]["detected"]      += v["detected"]
        categories[cat]["total_windows"] += v["total_windows"]
        categories[cat]["false_alarms"]  += v["false_alarms"]
    return dict(sorted(categories.items()))


def main():
    seed = None
    if len(sys.argv) > 1:
        seed = int(sys.argv[1])

    tuned_params = None
    if seed is not None and len(sys.argv) > 2:
        import json
        tuned_params = json.loads(sys.argv[2])

    print("=" * 60)
    label = f" seed={seed}" if seed is not None else ""
    print(f"Iteration 2 v9 - Multi-channel detector{label}")
    print(f"Started: {datetime.now().isoformat()}")
    print("=" * 60)

    results, train_files, test_files, tuned_params, frontier, all_scores, corpus_nab, causal = run_pipeline(seed=seed, tuned_params=tuned_params)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    train_rows = [(k, v) for k, v in results.items() if v["pool"] == "train"]
    test_rows = [(k, v) for k, v in results.items() if v["pool"] == "test"]

    train_detected = sum(v["detected"] for _, v in train_rows)
    train_total = sum(v["total_windows"] for _, v in train_rows)
    train_fas = sum(v["false_alarms"] for _, v in train_rows)

    test_detected = sum(v["detected"] for _, v in test_rows)
    test_total = sum(v["total_windows"] for _, v in test_rows)
    test_fas = sum(v["false_alarms"] for _, v in test_rows)

    print(f"\nTrain pool ({len(train_rows)} files):")
    print(f"  Windows: {train_detected}/{train_total}  FAs: {train_fas}")
    print(f"  Detection rate: {train_detected/max(train_total,1)*100:.1f}%")

    print(f"\nTest pool ({len(test_rows)} files):")
    print(f"  Windows: {test_detected}/{test_total}  FAs: {test_fas}")
    print(f"  Detection rate: {test_detected/max(test_total,1)*100:.1f}%")

    # Per-channel separability summary
    print("\nPer-channel separability (train pool):")
    for ch in CHANNEL_NAMES:
        total_sep = 0
        for _, v in train_rows:
            total_sep += v.get("sep_by_channel", {}).get(ch, 0)
        print(f"  {ch:6s}: {total_sep}/{train_total}")

    print("\nPer-file results (test pool):")
    for key in sorted(results):
        v = results[key]
        if v["pool"] == "test":
            nab = f"NAB={v['nab_score']}" if v['nab_score'] is not None else "NAB=N/A"
            sep = v.get("separable_windows", "?/?")
            print(f"  {key:50s}  {v['detected']}/{v['total_windows']}  FAs={v['false_alarms']}  {nab}  "
                  f"sep={sep}  core={v['config']['bandwidth_core']}  seas={v['config']['seasonal']}")

    print("\nPer-file results (train pool):")
    for key in sorted(results):
        v = results[key]
        if v["pool"] == "train":
            nab = f"NAB={v['nab_score']}" if v['nab_score'] is not None else "NAB=N/A"
            sep = v.get("separable_windows", "?/?")
            ch_sep = ",".join(f"{ch}={v.get('sep_by_channel',{}).get(ch,0)}" for ch in CHANNEL_NAMES)
            print(f"  {key:50s}  {v['detected']}/{v['total_windows']}  FAs={v['false_alarms']}  {nab}  "
                  f"sep={sep} [{ch_sep}]  core={v['config']['bandwidth_core']}  seas={v['config']['seasonal']}")

    print(f"\nCorpus NAB Standard: {corpus_nab}  (iteration 1: 51.61)")

    categories = _category_breakdown(results)
    print("\nDetection by category:")
    for cat, stats in categories.items():
        rate = stats["detected"] / max(stats["total_windows"], 1) * 100
        print(f"  {cat:35s}  {stats['detected']}/{stats['total_windows']}  FAs={stats['false_alarms']}  ({rate:.1f}%)")

    train_causal_hits = sum(v["detected"] for k, v in causal.items() if k in train_files)
    train_causal_total = sum(v["total"] for k, v in causal.items() if k in train_files)
    train_causal_fas = sum(v["fas"] for k, v in causal.items() if k in train_files)
    test_causal_hits = sum(v["detected"] for k, v in causal.items() if k not in train_files)
    test_causal_total = sum(v["total"] for k, v in causal.items() if k not in train_files)
    test_causal_fas = sum(v["fas"] for k, v in causal.items() if k not in train_files)
    print(f"\nCausal-threshold validation (prefix-derived threshold, forward only):")
    print(f"  Train: {train_causal_hits}/{train_causal_total}  FAs={train_causal_fas}")
    print(f"  Test:  {test_causal_hits}/{test_causal_total}  FAs={test_causal_fas}")

    analysis_dir = Path(__file__).resolve().parent.parent / "master/interation_2_latest/analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(analysis_dir.glob("analysis_v*.md"))
    version = len(existing) + 1
    report_path = analysis_dir / f"analysis_v{version}.md"

    with open(report_path, "w") as f:
        f.write(f"# Analysis v{version} - Iteration 2 v9 multi-channel recall build\n\n")
        f.write(f"Date: {datetime.now().isoformat()}\n")
        f.write(f"Author\n\n---\n\n")
        f.write("## Channels\n\n")
        f.write("| Channel | Description | Source |\n")
        f.write("|---|---|---|\n")
        f.write("| band | Value-band excursion (existing) | BandwidthEngine on raw value |\n")
        f.write("| var | Rolling variance (window=6) | BandwidthEngine on rolling variance of transformed values |\n")
        f.write("| slope | Rolling slope (window=6, mean of |diff|) | BandwidthEngine on rolling mean absolute diff |\n")
        f.write("| deseas | Deseasonalized deviation | BandwidthEngine on |actual - seasonal expected| |\n")
        f.write("| lstm | LSTM forecast-error (revived, un-capped) | 1 - exp(-|residual|/spread) |\n\n")

        f.write("Combination: MAX of all channel scores per point (for NAB sweeper). "
                "Detection: OR across channels, each thresholded above its own normal-max.\n\n")

        f.write("## Tuned global parameters\n\n")
        f.write("Parameter | Value\n")
        f.write("---|---\n")
        for k, v in tuned_params.items():
            f.write(f"{k} | {v}\n")
        f.write(f"COOLDOWN | {Window.COOLDOWN}\n\n")

        if frontier:
            f.write("## Frontier at three FA ceilings\n\n")
            f.write("Ceiling (mean FA/file) | k | persist | hits | windows | rate | total FAs\n")
            f.write("---|---|---|---|---|---|---|---\n")
            for ceil, best in frontier.items():
                f.write(f"{ceil} | {best['k']} | {best['persist']} | "
                        f"{best['hits']} | {best['windows']} | {best['rate']:.1f}% | {best['fas']}\n")
            f.write("\n")

        if all_scores:
            f.write("## Grid search top 10\n\n")
            sorted_scores = sorted(all_scores, key=lambda x: (-x["hits"], x["fas"]))
            f.write("k | persist | hits | windows | rate | FAs\n")
            f.write("---|---|---|---|---|---|---\n")
            for s in sorted_scores[:10]:
                f.write(f"{s['k']} | {s['persist']} | "
                        f"{s['hits']} | {s['windows']} | {s['rate']:.1f}% | {s['fas']}\n")
            f.write("\n")

        f.write("## Train pool results\n\n")
        f.write("File | Detected | Total | FAs | NAB Score | Core | Seasonal | Separable | Sep by channel\n")
        f.write("---|---|---|---|---|---|---|---|---\n")
        for key in sorted(results):
            v = results[key]
            if v["pool"] == "train":
                nab = str(v["nab_score"]) if v['nab_score'] is not None else "N/A"
                ch_sep = ",".join(f"{ch}={v.get('sep_by_channel',{}).get(ch,0)}" for ch in CHANNEL_NAMES)
                f.write(f"{key} | {v['detected']}/{v['total_windows']} | "
                        f"{v['false_alarms']} | {nab} | "
                        f"{v['config']['bandwidth_core']} | {v['config']['seasonal']} | "
                        f"{v['separable_windows']} | {ch_sep}\n")
        f.write(f"\nTrain total: {train_detected}/{train_total} windows, {train_fas} FAs\n\n")

        f.write("## Test pool results\n\n")
        f.write("File | Detected | Total | FAs | NAB Score | Core | Seasonal | Separable\n")
        f.write("---|---|---|---|---|---|---|---\n")
        for key in sorted(results):
            v = results[key]
            if v["pool"] == "test":
                nab = str(v["nab_score"]) if v['nab_score'] is not None else "N/A"
                f.write(f"{key} | {v['detected']}/{v['total_windows']} | "
                        f"{v['false_alarms']} | {nab} | "
                        f"{v['config']['bandwidth_core']} | {v['config']['seasonal']} | "
                        f"{v['separable_windows']}\n")
        f.write(f"\nTest total: {test_detected}/{test_total} windows, {test_fas} FAs\n\n")
        f.write(f"Test detection rate: {test_detected/max(test_total,1)*100:.1f}%\n\n")

        f.write("## Combined separability (max in-window > max normal of combined score)\n\n")
        train_sep = sum(int(v["separable_windows"].split("/")[0]) for v in results.values() if v["pool"] == "train")
        train_sep_total = sum(int(v["separable_windows"].split("/")[1]) for v in results.values() if v["pool"] == "train")
        test_sep = sum(int(v["separable_windows"].split("/")[0]) for v in results.values() if v["pool"] == "test")
        test_sep_total = sum(int(v["separable_windows"].split("/")[1]) for v in results.values() if v["pool"] == "test")
        f.write(f"Train pool: {train_sep}/{train_sep_total} windows separable\n")
        f.write(f"Test pool: {test_sep}/{test_sep_total} windows separable\n\n")

        print(f"\nCombined separability (max in-window > max normal):")
        print(f"  Train pool: {train_sep}/{train_sep_total} windows")
        print(f"  Test pool: {test_sep}/{test_sep_total} windows")

        f.write("## Per-channel separability (train pool)\n\n")
        f.write("Channel | Separable windows\n")
        f.write("---|---\n")
        ch_summary = {}
        for ch in CHANNEL_NAMES:
            total_sep = sum(v.get("sep_by_channel", {}).get(ch, 0) for v in results.values() if v["pool"] == "train")
            ch_summary[ch] = total_sep
            f.write(f"{ch} | {total_sep}/{train_sep_total}\n")
        f.write("\n")

        f.write("## Detection by category\n\n")
        f.write("| Category | Detected | Windows | FAs | Rate |\n")
        f.write("|---|---|---|---|---|\n")
        for cat, stats in categories.items():
            rate = stats["detected"] / max(stats["total_windows"], 1) * 100
            f.write(f"| {cat} | {stats['detected']} | {stats['total_windows']} | {stats['false_alarms']} | {rate:.1f}% |\n")
        f.write("\n")

        f.write("## Config audit\n\n")
        core_counts = Counter(v["config"]["bandwidth_core"] for v in results.values())
        seas_counts = Counter(str(v["config"]["seasonal"]) for v in results.values())
        f.write("| Config | Files chosen |\n")
        f.write("|---|---|\n")
        for core, cnt in core_counts.most_common():
            f.write(f"| Core: {core} | {cnt} files |\n")
        for s, cnt in seas_counts.most_common():
            f.write(f"| Seasonal: {s} | {cnt} files |\n")

        train_causal_hits = sum(v["detected"] for k, v in causal.items() if k in train_files)
        train_causal_total = sum(v["total"] for k, v in causal.items() if k in train_files)
        train_causal_fas = sum(v["fas"] for k, v in causal.items() if k in train_files)
        test_causal_hits = sum(v["detected"] for k, v in causal.items() if k not in train_files)
        test_causal_total = sum(v["total"] for k, v in causal.items() if k not in train_files)
        test_causal_fas = sum(v["fas"] for k, v in causal.items() if k not in train_files)

        f.write(f"\n## Corpus NAB Standard\n\n")
        f.write(f"Corpus NAB Standard: {corpus_nab} (iteration 1: 51.61, iteration 2 band-only: 56.12)\n\n")

        f.write("## Causal-threshold validation\n\n")
        f.write("| Pool | Detection (forward) | FAs (forward) | Detection (retrospective) | FAs (retrospective) |\n")
        f.write("|---|---|---|---|---|\n")
        f.write(f"| Train | {train_causal_hits}/{train_causal_total} | {train_causal_fas} | "
                f"{train_detected}/{train_total} | {train_fas} |\n")
        f.write(f"| Test | {test_causal_hits}/{test_causal_total} | {test_causal_fas} | "
                f"{test_detected}/{test_total} | {test_fas} |\n")

    print(f"\nAnalysis report written to: {report_path}")


if __name__ == "__main__":
    main()
