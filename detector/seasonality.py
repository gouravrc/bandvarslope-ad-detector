"""Seasonality engine — detect periodicity in a time series via ACF."""
import sys
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.enums import Seasonality as SeasonalityConfig, PhaseDrift as PhaseDriftConfig


def detect_seasonality(values, cadence_minutes,
                       strength_threshold=SeasonalityConfig.STRENGTH_THRESHOLD.value):
    """Detect dominant period in `values` (normal portion).

    Returns
    -------
    dict with keys:
        seasonal (bool)
        period_steps (int | None)
        period_minutes (int | None)
        strength (float)
    """
    a = np.asarray(values, dtype=np.float64)
    n = len(a)
    if n < SeasonalityConfig.MIN_LENGTH.value:
        return {"seasonal": False, "period_steps": None,
                "period_minutes": None, "strength": 0.0}

    detrended = a - _running_median(
        a, max(SeasonalityConfig.DETREND_WINDOW_MIN.value,
               n // SeasonalityConfig.DETREND_WINDOW_FRAC.value))
    max_lag = min(n // 2, max(2, n // 2))
    if max_lag < 2:
        return {"seasonal": False, "period_steps": None,
                "period_minutes": None, "strength": 0.0}

    acf = _autocorrelation(detrended, max_lag)
    lags = np.arange(1, max_lag + 1)

    peaks, props = find_peaks(acf[1:],
                              height=SeasonalityConfig.ACF_PEAK_HEIGHT.value,
                              distance=SeasonalityConfig.ACF_PEAK_DISTANCE.value)
    if len(peaks) == 0:
        return {"seasonal": False, "period_steps": None,
                "period_minutes": None, "strength": 0.0}

    strength = float(props["peak_heights"][0])
    period_steps = int(lags[peaks[0]])

    cross_check = _fft_period(detrended)
    if cross_check is not None and abs(period_steps - cross_check) > max(
            SeasonalityConfig.FFT_CROSS_CHECK_MIN.value,
            SeasonalityConfig.FFT_CROSS_CHECK_FRAC.value * period_steps):
        period_steps = cross_check
        strength = max(strength, 0.0)

    return {
        "seasonal": strength >= strength_threshold,
        "period_steps": period_steps if strength >= strength_threshold else None,
        "period_minutes": period_steps * cadence_minutes if strength >= strength_threshold else None,
        "strength": strength,
    }


def _running_median(a, w):
    """Fast running median via pandas rolling median."""
    import pandas as pd
    s = pd.Series(a)
    return s.rolling(w, center=True, min_periods=1).median().values


def _autocorrelation(a, max_lag):
    a = a - np.mean(a)
    n = len(a)
    denom = np.sum(a ** 2)
    if denom == 0:
        return np.zeros(max_lag + 1)
    r = np.correlate(a, a, mode="full")[n - 1:] / denom
    return r[:max_lag + 1]


def _fft_period(a):
    n = len(a)
    fft = np.fft.rfft(a - np.mean(a))
    freqs = np.fft.rfftfreq(n)
    mag = np.abs(fft)
    mag[0] = 0
    peak_idx = np.argmax(mag[1:]) + 1
    if freqs[peak_idx] <= 0:
        return None
    period = int(round(1.0 / freqs[peak_idx]))
    if period < 2 or period > n // 2:
        return None
    return period


def compute_period_drift_signal(values, prefix_period, stride_frac=None):
    """Detect period drift via ACF at the reference lag.

    Returns per-row ``1 - ACF[prefix_period]``: near-zero when the dominant
    period matches the prefix, rising toward 1 when it drifts away.

    Uses a 2-period rolling window so the ACF estimate at lag=prefix_period
    has enough overlap; the FFT-based estimator required >2 full periods in
    the window to resolve period > n//2, making it unsuitable for one-period
    windows.  Strides every (prefix_period // stride_frac) rows and linearly
    interpolates between estimates.
    """
    if stride_frac is None:
        stride_frac = PhaseDriftConfig.STRIDE_FRAC.value
    n   = len(values)
    p   = int(prefix_period)
    w   = 2 * p  # two full periods so ACF at lag=p has p overlap pairs
    if p < PhaseDriftConfig.MIN_PERIOD.value or n < w:
        return np.zeros(n)

    stride    = max(1, p // stride_frac)
    positions = list(range(w, n, stride))
    if len(positions) < 2:
        return np.zeros(n)

    drop_vals = []
    for i in positions:
        seg  = values[i - w : i]
        seg  = seg - np.mean(seg)
        a    = seg[:-p]
        b    = seg[p:]
        denom = float(np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)))
        if denom < 1e-12:
            drop_vals.append(0.0)
        else:
            acf_val = float(np.dot(a, b) / denom)
            drop_vals.append(1.0 - acf_val)

    full = np.interp(np.arange(n), positions, drop_vals)
    return full