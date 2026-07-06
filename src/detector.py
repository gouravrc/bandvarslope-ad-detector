"""Decision layer: smooth -> z-score -> change-point -> calibrate -> debounce."""
import numpy as np
import pandas as pd

from .enums import Detector, Window


def smooth(x, window=Window.SMOOTH):
    return (pd.Series(x)
              .rolling(int(window), min_periods=int(Window.ROLLING_MIN_PERIODS))
              .mean()
              .values)


def zscore_against_normal(values, normal_mask):
    """Standardise `values` using stats from only the normal-labelled subset."""
    base_mu = values[normal_mask].mean()
    base_sig = values[normal_mask].std() + Detector.ZSCORE_EPS.value
    return (values - base_mu) / base_sig, base_mu, base_sig


def apply_baseline(values, base_mu, base_sig):
    return (values - base_mu) / base_sig


def change_point_score(z, short_w=Window.SHORT, long_w=Window.LONG):
    """(short_mean - long_mean) / long_std — fires on transitions, not magnitude."""
    s = pd.Series(z)
    mp = int(Window.ROLLING_MIN_PERIODS)
    short_mean = s.rolling(int(short_w), min_periods=mp).mean()
    long_mean  = s.rolling(int(long_w),  min_periods=mp).mean()
    long_std   = (s.rolling(int(long_w), min_periods=mp).std()
                   .fillna(Detector.LONG_STD_FILLNA.value) + Detector.CHANGEPOINT_EPS.value)
    return ((short_mean - long_mean) / long_std).values


def calibrate_threshold(scores, anomaly_mask, fraction=Detector.THRESHOLD_FRACTION.value):
    """Threshold = `fraction` x peak score inside the labelled anomaly window."""
    return fraction * scores[anomaly_mask].max()


def debounce(flags, cooldown=Window.COOLDOWN):
    """Collapse consecutive flags; suppress further flags within `cooldown` steps."""
    cooldown = int(cooldown)
    alerts = np.zeros_like(flags)
    last = Detector.DEBOUNCE_INIT_LAST.value
    for i, f in enumerate(flags):
        if f and (i - last) > cooldown:
            alerts[i] = 1
            last = i
    return alerts
