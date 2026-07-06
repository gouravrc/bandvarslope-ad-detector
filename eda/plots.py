import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.enums import EDAPlotting, DataStats

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")

PALETTE        = EDAPlotting.PALETTE.value
FIG_DPI        = EDAPlotting.DPI.value
TITLE_FONTSIZE = EDAPlotting.TITLE_FONTSIZE.value
LABEL_FONTSIZE = EDAPlotting.LABEL_FONTSIZE.value

sns.set_style("whitegrid")


def _save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _get_category_files(df):
    return df.groupby("category")["filename"].unique()


# Plot 1
def plot_inventory(meta, stats_df):
    cat_order = sorted(set(m.split("/")[0] for m in meta))

    cat_rows = {}
    cat_anom_rows = {}
    cat_pct = {}
    for cat in cat_order:
        files_in_cat = [k for k in meta if k.startswith(cat + "/")]
        total = sum(meta[f]["n_rows"] for f in files_in_cat)
        anom = sum(meta[f]["n_anomaly_rows"] for f in files_in_cat)
        cat_rows[cat] = total
        cat_anom_rows[cat] = anom
        cat_pct[cat] = round(anom / total * 100, 1) if total > 0 else 0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    y_pos = range(len(cat_order))
    normal_vals = [cat_rows[c] - cat_anom_rows[c] for c in cat_order]
    anom_vals = [cat_anom_rows[c] for c in cat_order]

    ax1.barh(y_pos, normal_vals, label="Normal", color="#4C72B0")
    ax1.barh(y_pos, anom_vals, left=normal_vals, label="Anomaly", color="#DD8452")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(cat_order)
    ax1.set_xlabel("Row Count", fontsize=LABEL_FONTSIZE)
    ax1.set_title("Total Rows per Category", fontsize=TITLE_FONTSIZE)
    ax1.legend(fontsize=10)

    pcts = [cat_pct[c] for c in cat_order]
    bars = ax2.barh(y_pos, pcts, color=sns.color_palette(PALETTE, len(cat_order)))
    for bar, pct in zip(bars, pcts):
        ax2.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                 f"{pct}%", va="center", fontsize=9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cat_order)
    ax2.set_xlabel("Anomaly %", fontsize=LABEL_FONTSIZE)
    ax2.set_title("% Anomaly Rows per Category", fontsize=TITLE_FONTSIZE)

    fig.tight_layout()
    return _save(fig, "inventory_overview.png")


# Plot 2
def plot_value_distributions(df):
    categories = sorted(df["category"].unique())
    n_cat = len(categories)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    colors = sns.color_palette(PALETTE, n_cat)
    for i, cat in enumerate(categories):
        ax = axes[i]
        sub = df[df["category"] == cat]
        n_files = sub["filename"].nunique()
        sns.histplot(sub["value"].dropna(), kde=True, ax=ax, color=colors[i], bins=EDAPlotting.HIST_BINS.value)
        ax.set_xlabel("Value", fontsize=LABEL_FONTSIZE)
        ax.set_title(f"{cat}  (n={n_files})", fontsize=TITLE_FONTSIZE)
    for j in range(n_cat, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    return _save(fig, "value_distributions.png")


# Plot 3
def plot_boxplots(df):
    categories = sorted(df["category"].unique())
    fig, ax = plt.subplots(figsize=(12, 6))

    data = []
    labels = []
    for cat in categories:
        sub = df[df["category"] == cat]
        data.append(sub["value"].dropna().values)
        n_files = sub["filename"].nunique()
        labels.append(f"{cat}\n(n={n_files})")

    bp = ax.boxplot(data, labels=labels, patch_artist=True)

    palette = sns.color_palette(PALETTE, len(categories))
    for patch, color in zip(bp["boxes"], palette):
        patch.set_facecolor(color)

    ax.set_ylabel("Value", fontsize=LABEL_FONTSIZE)
    ax.set_title("Value Distribution by Category", fontsize=TITLE_FONTSIZE)
    plt.setp(ax.get_xticklabels(), fontsize=9)

    max_val = max(d.max() for d in data if len(d) > 0)
    min_val = min(d.min() for d in data if len(d) > 0)
    if max_val / min_val > EDAPlotting.BOXPLOT_LOG_RATIO_THRESHOLD.value if min_val > 0 else False:
        ax.set_yscale("log")

    fig.tight_layout()
    return _save(fig, "category_boxplots.png")


# Plot 4
def plot_skewness_heatmap(stats_df):
    plot_df = stats_df.copy()
    plot_df["row_label"] = plot_df["category"] + "/" + plot_df["filename"].str.replace(".csv", "")
    plot_df = plot_df.sort_values(["category", "value_skewness"])
    cols = ["value_skewness", "value_kurtosis", "normal_skewness",
            "anomaly_skewness", "pct_anomaly", "is_stationary"]
    plot_df["is_stationary"] = plot_df["is_stationary"].astype(int)
    data = plot_df[cols].values
    row_labels = plot_df["row_label"].tolist()

    fig, ax = plt.subplots(figsize=(14, max(6, len(row_labels) * 0.3)))
    cmap = sns.diverging_palette(250, 10, as_cmap=True)
    im = ax.imshow(data, aspect="auto", cmap=cmap,
                   vmin=EDAPlotting.HEATMAP_VMIN.value, vmax=EDAPlotting.HEATMAP_VMAX.value)

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=9, rotation=30, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if not np.isnan(val):
                color = "white" if abs(val) > EDAPlotting.ANNOTATION_CONTRAST_THRESHOLD.value else "black"
                ax.text(j, i, f"{val:.2f}" if isinstance(val, float) else str(int(val)),
                        ha="center", va="center", fontsize=5, color=color)

    fig.colorbar(im, ax=ax, shrink=0.5)
    ax.set_title("Skewness & Stationarity Heatmap", fontsize=TITLE_FONTSIZE)
    fig.tight_layout()
    return _save(fig, "skewness_heatmap.png")


# Plot 5
def plot_anomaly_vs_normal(df, stats_df):
    selections = {
        "artificialWithAnomaly": ["art_daily_jumpsup.csv"],
        "realAWSCloudwatch": ["ec2_cpu_utilization_5f5533.csv",
                              "ec2_cpu_utilization_fe7f93.csv"],
        "realKnownCause": ["machine_temperature_system_failure.csv"],
        "realTraffic": ["occupancy_t4013.csv"],
        "realTweets": ["Twitter_volume_AAPL.csv"],
    }
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    idx = 0
    for cat, fnames in selections.items():
        for fname in fnames:
            ax = axes[idx]
            sub = df[(df["category"] == cat) & (df["filename"] == fname)]
            normal = sub[~sub["is_anomaly"]]["value"].dropna()
            anomaly = sub[sub["is_anomaly"]]["value"].dropna()

            skew_val = stats_df.loc[(stats_df["category"] == cat) &
                                    (stats_df["filename"] == fname), "value_skewness"].values
            skew_str = f"skew={skew_val[0]:.2f}" if len(skew_val) > 0 else ""

            ax.hist(normal, bins=EDAPlotting.HIST_BINS.value, alpha=0.5, color="#4C72B0", label="Normal", density=True)
            ax.hist(anomaly, bins=EDAPlotting.HIST_BINS.value, alpha=0.5, color="#DD8452", label="Anomaly", density=True)
            ax.set_xlabel("Value", fontsize=LABEL_FONTSIZE)
            ax.set_ylabel("Density", fontsize=LABEL_FONTSIZE)
            ax.set_title(f"{fname}  {skew_str}", fontsize=10)
            ax.legend(fontsize=8)
            idx += 1

    for j in range(idx, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    return _save(fig, "anomaly_vs_normal.png")


# Plot 6
def plot_time_series_gallery(df):
    representatives = {
        "artificialNoAnomaly": "art_daily_no_noise.csv",
        "artificialWithAnomaly": "art_daily_jumpsup.csv",
        "realAdExchange": "exchange-2_cpc_results.csv",
        "realAWSCloudwatch": "ec2_cpu_utilization_5f5533.csv",
        "realKnownCause": "machine_temperature_system_failure.csv",
        "realTraffic": "occupancy_t4013.csv",
        "realTweets": "Twitter_volume_AAPL.csv",
    }

    fig, axes = plt.subplots(3, 3, figsize=(16, 10))
    axes = axes.flatten()

    # Load windows for shading
    import json
    windows_path = "dataset/labels/combined_windows.json"
    with open(windows_path) as f:
        all_windows = json.load(f)

    for i, (cat, fname) in enumerate(representatives.items()):
        ax = axes[i]
        sub = df[(df["category"] == cat) & (df["filename"] == fname)]
        sub = sub.sort_values("timestamp")

        ax.plot(sub["timestamp"], sub["value"], color="#4C72B0", linewidth=0.8)

        relpath = f"{cat}/{fname}"
        file_windows = all_windows.get(relpath, [])
        for start_str, end_str in file_windows:
            start = pd.Timestamp(start_str, tz="UTC")
            end = pd.Timestamp(end_str, tz="UTC")
            ax.axvspan(start, end, alpha=EDAPlotting.ANOMALY_SHADE_ALPHA.value, color="#DD8452")
            ax.axvline(start, color="#DD8452", linestyle="--", linewidth=0.5, alpha=0.5)
            ax.axvline(end, color="#DD8452", linestyle="--", linewidth=0.5, alpha=0.5)

        diffs = sub["timestamp"].diff().dropna().dt.total_seconds()
        cadence = int(diffs.median()) if len(diffs) > 0 else 0
        ax.set_title(f"{fname}  (cadence={cadence}s)", fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("Value", fontsize=9)

    for j in range(len(representatives), len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    return _save(fig, "time_series_gallery.png")


# Plot 7
def plot_acf_grid(df):
    representatives = {
        "artificialNoAnomaly": "art_daily_no_noise.csv",
        "artificialWithAnomaly": "art_daily_jumpsup.csv",
        "realAdExchange": "exchange-2_cpc_results.csv",
        "realAWSCloudwatch": "ec2_cpu_utilization_5f5533.csv",
        "realKnownCause": "machine_temperature_system_failure.csv",
        "realTraffic": "occupancy_t4013.csv",
        "realTweets": "Twitter_volume_AAPL.csv",
    }

    fig, axes = plt.subplots(3, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, (cat, fname) in enumerate(representatives.items()):
        ax = axes[i]
        sub = df[(df["category"] == cat) & (df["filename"] == fname)]
        sub = sub.sort_values("timestamp")
        vals = sub["value"].dropna().values

        plot_acf(vals, lags=EDAPlotting.ACF_LAGS.value, ax=ax)
        ax.set_title(fname, fontsize=10)

    for j in range(len(representatives), len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    return _save(fig, "acf_grid.png")


# Plot 8
def plot_stationarity_summary(stats_df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    cat_stats = stats_df.groupby("category")["is_stationary"].agg(["count", "sum"])
    cat_stats["pct_stationary"] = cat_stats["sum"] / cat_stats["count"] * 100
    cats = cat_stats.index.tolist()
    pcts = cat_stats["pct_stationary"].tolist()

    bars = ax1.bar(cats, pcts, color=sns.color_palette(PALETTE, len(cats)))
    for bar, pct in zip(bars, pcts):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{pct:.0f}%", ha="center", fontsize=9)
    ax1.set_ylabel("% Stationary", fontsize=LABEL_FONTSIZE)
    ax1.set_title("% Stationary Files per Category", fontsize=TITLE_FONTSIZE)
    plt.setp(ax1.get_xticklabels(), rotation=30, ha="right", fontsize=9)

    palette = sns.color_palette(PALETTE, len(stats_df["category"].unique()))
    cat_colors = {cat: palette[i] for i, cat in enumerate(sorted(stats_df["category"].unique()))}
    for _, row in stats_df.iterrows():
        ax2.scatter(row["value_skewness"], row["adf_pvalue"],
                    color=cat_colors[row["category"]], s=40, alpha=0.7, edgecolors="k", linewidth=0.5)
    ax2.axhline(DataStats.ADF_PVALUE_THRESHOLD.value, color="red", linestyle="--", linewidth=1,
                label=f"p={DataStats.ADF_PVALUE_THRESHOLD.value}")
    ax2.set_xlabel("Value Skewness", fontsize=LABEL_FONTSIZE)
    ax2.set_ylabel("ADF p-value", fontsize=LABEL_FONTSIZE)
    ax2.set_title("Skewness vs Stationarity", fontsize=TITLE_FONTSIZE)
    ax2.legend(fontsize=10)

    fig.tight_layout()
    return _save(fig, "stationarity_summary.png")


# Plot 9
def plot_scale_comparison(stats_df):
    fig, ax = plt.subplots(figsize=(10, 7))

    categories = sorted(stats_df["category"].unique())
    palette = sns.color_palette(PALETTE, len(categories))
    cat_to_color = {cat: palette[i] for i, cat in enumerate(categories)}

    for _, row in stats_df.iterrows():
        ax.scatter(row["value_mean"], row["value_std"], s=row["n_rows"] / EDAPlotting.SCATTER_SIZE_DIVISOR.value,
                   color=cat_to_color[row["category"]], alpha=0.7, edgecolors="k", linewidth=0.5)

    top5 = stats_df.nlargest(5, "value_std")
    for _, row in top5.iterrows():
        ax.annotate(row["filename"].replace(".csv", ""),
                    (row["value_mean"], row["value_std"]),
                    fontsize=7, alpha=0.8)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Value Mean", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel("Value Std", fontsize=LABEL_FONTSIZE)
    ax.set_title("Scale Comparison by Category", fontsize=TITLE_FONTSIZE)

    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker="o", color="w", markerfacecolor=cat_to_color[c],
                              markersize=8, label=c) for c in categories]
    ax.legend(handles=legend_elements, fontsize=9, title="Category", title_fontsize=10)

    fig.tight_layout()
    return _save(fig, "scale_comparison.png")
