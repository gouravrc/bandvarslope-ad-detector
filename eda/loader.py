import os
import pandas as pd
import json

def load_nab(base_dir="dataset"):
    data_dir = os.path.join(base_dir, "data")
    labels_windows_path = os.path.join(base_dir, "labels", "combined_windows.json")
    labels_path = os.path.join(base_dir, "labels", "combined_labels.json")

    with open(labels_windows_path) as f:
        windows = json.load(f)
    with open(labels_path) as f:
        labels = json.load(f)

    all_rows = []
    meta = {}
    categories = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith(".")
    ])

    for cat in categories:
        cat_dir = os.path.join(data_dir, cat)
        files = sorted(f for f in os.listdir(cat_dir) if f.endswith(".csv"))
        for fname in files:
            fpath = os.path.join(cat_dir, fname)
            relpath = f"{cat}/{fname}"
            try:
                df_file = pd.read_csv(fpath)
                df_file["timestamp"] = pd.to_datetime(df_file["timestamp"], utc=True)
                df_file["category"] = cat
                df_file["filename"] = fname
                df_file["filepath"] = relpath

                file_windows = windows.get(relpath, [])
                is_anomaly = pd.Series(False, index=df_file.index)
                for start_str, end_str in file_windows:
                    start = pd.Timestamp(start_str, tz="UTC")
                    end = pd.Timestamp(end_str, tz="UTC")
                    is_anomaly |= (df_file["timestamp"] >= start) & (df_file["timestamp"] <= end)
                df_file["is_anomaly"] = is_anomaly

                all_rows.append(df_file[["category", "filename", "filepath", "timestamp", "value", "is_anomaly"]])

                n_rows = len(df_file)
                n_anomaly_rows = is_anomaly.sum()
                pct_anomaly = round(n_anomaly_rows / n_rows * 100, 2) if n_rows > 0 else 0.0
                start_ts = df_file["timestamp"].min()
                end_ts = df_file["timestamp"].max()
                diffs = df_file["timestamp"].diff().dropna().dt.total_seconds()
                cadence = int(diffs.median()) if len(diffs) > 0 else 0
                n_windows = len(file_windows)
                value_dtype = str(df_file["value"].dtype)

                meta[relpath] = {
                    "n_rows": n_rows,
                    "n_anomaly_rows": int(n_anomaly_rows),
                    "pct_anomaly": pct_anomaly,
                    "start": str(start_ts),
                    "end": str(end_ts),
                    "cadence_seconds": cadence,
                    "n_windows": n_windows,
                    "value_dtype": value_dtype,
                }
            except Exception as e:
                print(f"Warning: failed to parse {relpath}: {e}")
                continue

    df = pd.concat(all_rows, ignore_index=True)
    return df, meta
