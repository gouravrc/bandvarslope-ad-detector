"""NAB CSV loading, label parsing, chronological splitting, scaling, windowing."""
import json
import numpy as np
import pandas as pd

from .enums import Split, Window


def load_series(csv_path):
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def load_label_windows(labels_path, key):
    with open(labels_path) as f:
        return [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in json.load(f)[key]]


def add_anomaly_labels(df, windows):
    df = df.copy()
    df["is_anomaly"] = 0
    for start, end in windows:
        df.loc[(df.timestamp >= start) & (df.timestamp <= end), "is_anomaly"] = 1
    return df


def chronological_split(df, windows, train_gap=Split.TRAIN_GAP):
    """Split so anomaly #1 lands in val and anomaly #2 lands in test."""
    first_start  = df.index[df.timestamp >= windows[0][0]][0]
    first_end    = df.index[df.timestamp <= windows[0][1]][-1]
    second_start = df.index[df.timestamp >= windows[1][0]][0]
    train_end = first_start - int(train_gap)
    val_end   = (first_end + second_start) // 2
    return (
        df.iloc[:train_end].copy(),
        df.iloc[train_end:val_end].copy(),
        df.iloc[val_end:].copy(),
        train_end,
        val_end,
    )


def scale_by_train(train_df, *others):
    """Standardise using train stats; adds a 'scaled' column to each frame in place."""
    mu, sigma = train_df.value.mean(), train_df.value.std()
    for d in (train_df, *others):
        d["scaled"] = (d.value - mu) / sigma
    return mu, sigma


def make_windows(series, window=Window.HISTORY):
    """Turn a 1-D series into (X, y) for next-step forecasting."""
    window = int(window)
    a = series.values
    X = np.stack([a[i:i + window] for i in range(len(a) - window)]).astype(np.float32)[:, :, None]
    y = a[window:].astype(np.float32)
    return X, y
