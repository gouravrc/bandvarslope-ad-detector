"""
End-to-end LSTM anomaly detector with change-point decision layer.

Reusable building blocks live in `src/`; this file orchestrates them.
All tunable constants live in `src/enums.py` as Enum/IntEnum classes.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from src.enums import Paths, Training, Window
from src.data import (
    load_series, load_label_windows, add_anomaly_labels,
    chronological_split, scale_by_train, make_windows,
)
from src.model import LSTMForecaster
from src.training import train_forecaster, compute_residuals
from src.detector import (
    smooth, zscore_against_normal, apply_baseline,
    change_point_score, calibrate_threshold, debounce,
)
from src.evaluation import windows_hit
from src.plotting import plot_results

# Reproducibility
np.random.seed(Training.SEED.value)
torch.manual_seed(Training.SEED.value)

CSV_PATH    = os.path.join(HERE, Paths.DATASET_CSV)
LABELS_PATH = os.path.join(HERE, Paths.LABELS_JSON)

# 1. Load
df = load_series(CSV_PATH)
print(f"[1] Loaded {len(df)} rows. Range: {df.timestamp.min()} -> {df.timestamp.max()}")
label_windows = load_label_windows(LABELS_PATH, Paths.LABEL_KEY)
df = add_anomaly_labels(df, label_windows)
print(f"[1] Anomaly windows: {len(label_windows)}, "
      f"anomalous points: {df.is_anomaly.sum()} / {len(df)} "
      f"({100*df.is_anomaly.mean():.2f}%)")

# 2. Split + scale
train_df, val_df, test_df, train_end, val_end = chronological_split(df, label_windows)
print(f"[2] Split sizes  train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")
print(f"[2] Anomalies per split  train={train_df.is_anomaly.sum()}  "
      f"val={val_df.is_anomaly.sum()}  test={test_df.is_anomaly.sum()}")
scale_by_train(train_df, val_df, test_df)

# 3. Window
X_tr, y_tr = make_windows(train_df.scaled)
X_va, y_va = make_windows(val_df.scaled)
X_te, y_te = make_windows(test_df.scaled)
print(f"[3] Window shapes  X_tr={X_tr.shape}  X_va={X_va.shape}  X_te={X_te.shape}")

# 4. Train
model, device = train_forecaster(LSTMForecaster(), X_tr, y_tr)

# 5. Residuals
res_va = compute_residuals(model, X_va, y_va, device)
res_te = compute_residuals(model, X_te, y_te, device)
labels_va = val_df.is_anomaly.values[int(Window.HISTORY):]
labels_te = test_df.is_anomaly.values[int(Window.HISTORY):]
print(f"[5] Validation residuals: mean={res_va.mean():.3f}  max={res_va.max():.3f}")

# 6. Decision layer
res_va_s = smooth(res_va)
res_te_s = smooth(res_te)
z_va, base_mu, base_sig = zscore_against_normal(res_va_s, labels_va == 0)
z_te = apply_baseline(res_te_s, base_mu, base_sig)

cp_va = change_point_score(z_va)
cp_te = change_point_score(z_te)

strict_thr = calibrate_threshold(cp_va, labels_va == 1)
print(f"[6] STRICT threshold = {strict_thr:.2f}  (80% of peak in-window val score)")

alerts_va = debounce((cp_va > strict_thr).astype(int))
alerts_te = debounce((cp_te > strict_thr).astype(int))

# 7. Alert-level evaluation
va_hits, va_n, va_fa = windows_hit(alerts_va, labels_va)
te_hits, te_n, te_fa = windows_hit(alerts_te, labels_te)
print(f"[7] VAL  alerts: detected {va_hits}/{va_n} anomaly windows, "
      f"{va_fa} false alarms outside windows  (total alerts: {int(alerts_va.sum())})")
print(f"[7] TEST alerts: detected {te_hits}/{te_n} anomaly windows, "
      f"{te_fa} false alarms outside windows  (total alerts: {int(alerts_te.sum())})")

# 8. Plot
test_ts = test_df.timestamp.iloc[int(Window.HISTORY):].values
out = os.path.join(HERE, Paths.OUTPUT_PNG)
plot_results(df, train_end, val_end, label_windows,
             test_ts, cp_te, strict_thr, alerts_te,
             te_hits, te_n, te_fa, out)
print(f"[8] Saved plot -> {out}")
