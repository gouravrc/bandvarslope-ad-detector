import sys
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.enums import DataStats


def compute_stats(df):
    rows = []
    for (cat, fname), grp in df.groupby(["category", "filename"]):
        relpath = grp["filepath"].iloc[0]
        vals = grp["value"]
        anom = grp["is_anomaly"]

        n_rows = len(grp)
        n_anomaly_rows = anom.sum()
        pct_anomaly = round(n_anomaly_rows / n_rows * 100, 2) if n_rows > 0 else 0.0

        normal_vals = vals[~anom]
        anomaly_vals = vals[anom]

        diffs = grp["timestamp"].diff().dropna().dt.total_seconds()
        cadence = diffs.median()
        gap_threshold = DataStats.GAP_THRESHOLD_MULTIPLIER.value * cadence
        gaps = diffs[diffs > gap_threshold]
        n_gaps = len(gaps)
        max_gap_seconds = gaps.max() if n_gaps > 0 else 0

        try:
            adf_result = adfuller(vals.dropna(), maxlag=DataStats.ADF_MAXLAG.value, autolag="AIC")
            adf_stat = adf_result[0]
            adf_pval = adf_result[1]
        except ValueError:
            adf_stat = np.nan
            adf_pval = 1.0
        is_stationary = adf_pval < DataStats.ADF_PVALUE_THRESHOLD.value

        row = {
            "category": cat,
            "filename": fname,
            "n_rows": n_rows,
            "n_anomaly_rows": n_anomaly_rows,
            "pct_anomaly": pct_anomaly,
            "value_mean": vals.mean(),
            "value_median": vals.median(),
            "value_std": vals.std(),
            "value_min": vals.min(),
            "value_max": vals.max(),
            "value_q1": vals.quantile(0.25),
            "value_q3": vals.quantile(0.75),
            "value_iqr": vals.quantile(0.75) - vals.quantile(0.25),
            "value_skewness": vals.skew(),
            "value_kurtosis": vals.kurtosis(),
            "normal_mean": normal_vals.mean(),
            "normal_std": normal_vals.std(),
            "normal_skewness": normal_vals.skew(),
            "anomaly_mean": anomaly_vals.mean() if n_anomaly_rows > 0 else np.nan,
            "anomaly_std": anomaly_vals.std() if n_anomaly_rows > 0 else np.nan,
            "anomaly_skewness": anomaly_vals.skew() if n_anomaly_rows > 0 else np.nan,
            "adf_statistic": adf_stat,
            "adf_pvalue": adf_pval,
            "is_stationary": is_stationary,
            "n_gaps": n_gaps,
            "max_gap_seconds": max_gap_seconds,
        }
        rows.append(row)

    stats_df = pd.DataFrame(rows)
    return stats_df


def compute_category_stats(stats_df):
    groups = stats_df.groupby("category")
    agg = groups.agg(
        file_count=("filename", "count"),
        value_mean_mean=("value_mean", "mean"),
        value_mean_std=("value_mean", "std"),
        value_skewness_mean=("value_skewness", "mean"),
        value_skewness_std=("value_skewness", "std"),
        value_kurtosis_mean=("value_kurtosis", "mean"),
        value_kurtosis_std=("value_kurtosis", "std"),
        pct_anomaly_mean=("pct_anomaly", "mean"),
        pct_anomaly_std=("pct_anomaly", "std"),
    )
    return agg.reset_index()
