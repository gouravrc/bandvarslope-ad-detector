"""Multi-seed runner for iteration-2. Runs seeds 42-46 with frozen params."""
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median, stdev

import numpy as np

from src.enums import BenchmarkConfig, Window
from .pipeline import run_pipeline

FROZEN_PARAMS = {
    "strength_threshold": 0.3,
    "k": 3.0,
    "w_local": 48,
    "persist_steps": 1,
}
SEEDS = BenchmarkConfig.SEEDS.value  # (42, 43, 44, 45, 46)


def _iqr(vals):
    if len(vals) < 2:
        return 0.0
    p25, p75 = np.percentile(vals, [25, 75])
    return round(p75 - p25, 2)


def main():
    print("=" * 60)
    print("Iteration 2 - Multi-seed verification")
    print(f"Frozen params: {FROZEN_PARAMS}")
    print(f"Seeds: {SEEDS}")
    print(f"Started: {datetime.now().isoformat()}")
    print("=" * 60)

    per_seed = {}
    for seed in SEEDS:
        print(f"\n--- Seed {seed} ---")
        results, train_files, test_files, _, _, _, corpus_nab, causal = run_pipeline(
            seed=seed, tuned_params=FROZEN_PARAMS
        )

        train_rows = [(k, v) for k, v in results.items() if v["pool"] == "train"]
        test_rows = [(k, v) for k, v in results.items() if v["pool"] == "test"]

        train_detected = sum(v["detected"] for _, v in train_rows)
        train_total = sum(v["total_windows"] for _, v in train_rows)
        train_fas = sum(v["false_alarms"] for _, v in train_rows)

        test_detected = sum(v["detected"] for _, v in test_rows)
        test_total = sum(v["total_windows"] for _, v in test_rows)
        test_fas = sum(v["false_alarms"] for _, v in test_rows)

        train_sep = sum(int(v["separable_windows"].split("/")[0]) for v in results.values() if v["pool"] == "train")
        train_sep_total = sum(int(v["separable_windows"].split("/")[1]) for v in results.values() if v["pool"] == "train")
        test_sep = sum(int(v["separable_windows"].split("/")[0]) for v in results.values() if v["pool"] == "test")
        test_sep_total = sum(int(v["separable_windows"].split("/")[1]) for v in results.values() if v["pool"] == "test")

        train_causal_hits = sum(v["detected"] for k, v in causal.items() if k in train_files)
        train_causal_total = sum(v["total"] for k, v in causal.items() if k in train_files)
        train_causal_fas = sum(v["fas"] for k, v in causal.items() if k in train_files)
        test_causal_hits = sum(v["detected"] for k, v in causal.items() if k not in train_files)
        test_causal_total = sum(v["total"] for k, v in causal.items() if k not in train_files)
        test_causal_fas = sum(v["fas"] for k, v in causal.items() if k not in train_files)

        per_seed[seed] = {
            "corpus_nab": corpus_nab,
            "train_detected": train_detected,
            "train_total": train_total,
            "train_fas": train_fas,
            "test_detected": test_detected,
            "test_total": test_total,
            "test_fas": test_fas,
            "train_sep": train_sep,
            "train_sep_total": train_sep_total,
            "test_sep": test_sep,
            "test_sep_total": test_sep_total,
            "train_causal_hits": train_causal_hits,
            "train_causal_total": train_causal_total,
            "train_causal_fas": train_causal_fas,
            "test_causal_hits": test_causal_hits,
            "test_causal_total": test_causal_total,
            "test_causal_fas": test_causal_fas,
        }

        print(f"  Seed {seed} done: NAB={corpus_nab}")

    nab_vals = [v["corpus_nab"] for v in per_seed.values()]
    nab_median = round(median(nab_vals), 2)
    nab_iqr = _iqr(nab_vals)

    train_det_vals = [v["train_detected"] for v in per_seed.values()]
    train_sep_vals = [v["train_sep"] for v in per_seed.values()]
    train_causal_hit_vals = [v["train_causal_hits"] for v in per_seed.values()]
    train_causal_fa_vals = [v["train_causal_fas"] for v in per_seed.values()]

    test_det_vals = [v["test_detected"] for v in per_seed.values()]
    test_sep_vals = [v["test_sep"] for v in per_seed.values()]
    test_causal_hit_vals = [v["test_causal_hits"] for v in per_seed.values()]
    test_causal_fa_vals = [v["test_causal_fas"] for v in per_seed.values()]

    train_total = per_seed[SEEDS[0]]["train_total"]
    train_sep_total = per_seed[SEEDS[0]]["train_sep_total"]
    test_total = per_seed[SEEDS[0]]["test_total"]
    test_sep_total = per_seed[SEEDS[0]]["test_sep_total"]

    print("\n" + "=" * 60)
    print("MULTI-SEED RESULTS")
    print("=" * 60)

    print(f"\nPer-seed corpus NAB:")
    for seed in SEEDS:
        print(f"  Seed {seed:2d}: {per_seed[seed]['corpus_nab']:6.2f}")
    print(f"  Iter1 median: 51.61")
    print(f"  Iter2 median: {nab_median}  IQR: {nab_iqr}")

    print(f"\nCorpus NAB Standard:")
    print(f"  Iteration 2 (5-seed median): {nab_median}  IQR={nab_iqr}")
    print(f"  Iteration 1 (5-seed median): 51.61")

    print(f"\nPool-level metrics (5-seed median):")
    print(f"  Metric                          Train    Test")
    print(f"  Separability                    {median(train_sep_vals):2d}/{train_sep_total} ({100*median(train_sep_vals)/max(train_sep_total,1):.0f}%)   {median(test_sep_vals):2d}/{test_sep_total} ({100*median(test_sep_vals)/max(test_sep_total,1):.0f}%)")
    print(f"  Detection (retrospective)       {median(train_det_vals):2d}/{train_total} ({100*median(train_det_vals)/max(train_total,1):.0f}%)   {median(test_det_vals):2d}/{test_total} ({100*median(test_det_vals)/max(test_total,1):.0f}%)")
    print(f"  FAs (retrospective)             {median(v['train_fas'] for v in per_seed.values()):3d}       {median(v['test_fas'] for v in per_seed.values()):3d}")
    print(f"  Detection (causal)              {median(train_causal_hit_vals):2d}/{train_total} ({100*median(train_causal_hit_vals)/max(train_total,1):.0f}%)   {median(test_causal_hit_vals):2d}/{test_total} ({100*median(test_causal_hit_vals)/max(test_total,1):.0f}%)")
    print(f"  FAs (causal)                    {median(train_causal_fa_vals):3d}       {median(test_causal_fa_vals):3d}")

    # Write analysis report
    analysis_dir = Path(__file__).resolve().parent.parent / "master/interation_2_latest/analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(analysis_dir.glob("analysis_v*.md"))
    version = len(existing) + 1
    report_path = analysis_dir / f"analysis_v{version}.md"

    with open(report_path, "w") as f:
        f.write(f"# Analysis v{version} - Iteration 2 multi-seed verification\n\n")
        f.write(f"Date: {datetime.now().isoformat()}\n")
        f.write(f"Author\n\n---\n\n")
        f.write("## Frozen parameters\n\n")
        f.write("Parameter | Value\n")
        f.write("---|---\n")
        for k, v in FROZEN_PARAMS.items():
            f.write(f"{k} | {v}\n")
        f.write(f"COOLDOWN | {Window.COOLDOWN}\n\n")

        f.write("## Per-seed corpus NAB Standard\n\n")
        f.write("Seed | Corpus NAB\n")
        f.write("---|---\n")
        for seed in SEEDS:
            f.write(f"{seed} | {per_seed[seed]['corpus_nab']:.2f}\n")
        f.write(f"\nIteration 2 median (5-seed): {nab_median}  IQR: {nab_iqr}\n")
        f.write(f"Iteration 1 median (5-seed): 51.61\n\n")

        f.write("## Per-seed pool metrics\n\n")
        f.write("Seed | Train Det | Train Retro FA | Test Det | Test Retro FA | Train Sep | Test Sep | Train Causal Det | Train Causal FA | Test Causal Det | Test Causal FA\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---\n")
        for seed in SEEDS:
            v = per_seed[seed]
            f.write(f"{seed} | {v['train_detected']}/{v['train_total']} | {v['train_fas']} | "
                    f"{v['test_detected']}/{v['test_total']} | {v['test_fas']} | "
                    f"{v['train_sep']}/{v['train_sep_total']} | {v['test_sep']}/{v['test_sep_total']} | "
                    f"{v['train_causal_hits']}/{v['train_causal_total']} | {v['train_causal_fas']} | "
                    f"{v['test_causal_hits']}/{v['test_causal_total']} | {v['test_causal_fas']}\n")

        f.write("\n## Summary (5-seed median)\n\n")
        f.write("Metric | Train | Test\n")
        f.write("---|---|---\n")
        f.write(f"Separability | {median(train_sep_vals)}/{train_sep_total} ({100*median(train_sep_vals)/max(train_sep_total,1):.0f}%) | {median(test_sep_vals)}/{test_sep_total} ({100*median(test_sep_vals)/max(test_sep_total,1):.0f}%)\n")
        f.write(f"Detection (retrospective) | {median(train_det_vals)}/{train_total} ({100*median(train_det_vals)/max(train_total,1):.0f}%) | {median(test_det_vals)}/{test_total} ({100*median(test_det_vals)/max(test_total,1):.0f}%)\n")
        f.write(f"FAs (retrospective) | {median(v['train_fas'] for v in per_seed.values())} | {median(v['test_fas'] for v in per_seed.values())}\n")
        f.write(f"Detection (causal) | {median(train_causal_hit_vals)}/{train_total} ({100*median(train_causal_hit_vals)/max(train_total,1):.0f}%) | {median(test_causal_hit_vals)}/{test_total} ({100*median(test_causal_hit_vals)/max(test_total,1):.0f}%)\n")
        f.write(f"FAs (causal) | {median(train_causal_fa_vals)} | {median(test_causal_fa_vals)}\n\n")

        f.write("## Corpus NAB comparison\n\n")
        f.write(f"Iteration 2 (5-seed median): {nab_median}  IQR={nab_iqr}\n")
        f.write(f"Iteration 1 (5-seed median): 51.61\n")

    print(f"\nAnalysis report written to: {report_path}")


if __name__ == "__main__":
    main()
