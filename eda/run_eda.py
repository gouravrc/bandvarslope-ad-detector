import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eda.loader import load_nab
from eda.stats import compute_stats, compute_category_stats
from eda.plots import (
    plot_inventory,
    plot_value_distributions,
    plot_boxplots,
    plot_skewness_heatmap,
    plot_anomaly_vs_normal,
    plot_time_series_gallery,
    plot_acf_grid,
    plot_stationarity_summary,
    plot_scale_comparison,
)


def main():
    print("Loading NAB dataset...")
    df, meta = load_nab(base_dir="dataset")
    print(f"  Loaded {len(df):,} rows from {len(meta)} files")

    print("Computing statistics...")
    stats_df = compute_stats(df)
    cat_stats = compute_category_stats(stats_df)
    print(f"  {len(stats_df)} files processed")

    print("Generating plots...")
    plots = [
        ("inventory_overview.png", plot_inventory(meta, stats_df)),
        ("value_distributions.png", plot_value_distributions(df)),
        ("category_boxplots.png", plot_boxplots(df)),
        ("skewness_heatmap.png", plot_skewness_heatmap(stats_df)),
        ("anomaly_vs_normal.png", plot_anomaly_vs_normal(df, stats_df)),
        ("time_series_gallery.png", plot_time_series_gallery(df)),
        ("acf_grid.png", plot_acf_grid(df)),
        ("stationarity_summary.png", plot_stationarity_summary(stats_df)),
        ("scale_comparison.png", plot_scale_comparison(stats_df)),
    ]
    for name, path in plots:
        print(f"  ✓ {name}")

    print("\n=== PER-CATEGORY SUMMARY ===")
    print(cat_stats.to_string())

    print("\n=== STATIONARITY ===")
    n_stationary = stats_df["is_stationary"].sum()
    print(f"{n_stationary}/{len(stats_df)} files stationary (ADF p<0.05)")

    print("\n=== SKEWNESS ===")
    print(stats_df[["category", "filename", "value_skewness", "value_kurtosis"]]
          .sort_values("value_skewness", ascending=False).head(10).to_string())

    print("\n=== GAPS ===")
    gaps = stats_df[stats_df["n_gaps"] > 0][["category", "filename", "n_gaps", "max_gap_seconds"]]
    if len(gaps) > 0:
        print(gaps.to_string())
    else:
        print("No gaps detected in any file")

    print("\nAll plots saved to eda/output/")


if __name__ == "__main__":
    main()
