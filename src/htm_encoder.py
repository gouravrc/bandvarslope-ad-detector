"""HTM-style sparse encoder and temporal anomaly scorer.

Pure numpy — no external HTM library. Hand-rolled scalar→SDR encoder
with a rolling-buffer temporal novelty scorer. This replaces the LSTM
forecaster + residual pathway as the upstream signal generator.
"""
import numpy as np
import pandas as pd

from .enums import HTM, Window


class ScalarSDREncoder:
    """Encode a scalar into a sparse binary SDR via overlapping buckets.

    Parameters
    ----------
    min_val : float
        Minimum of the encoding range (train portion only — no leakage).
    max_val : float
        Maximum of the encoding range.
    n_bits : int
        Total SDR width.
    n_active : int
        Number of active (True) bits per encoding.

    Values outside [min_val, max_val] are clamped.
    """

    def __init__(self, min_val, max_val, n_bits=HTM.N_BITS, n_active=HTM.N_ACTIVE):
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.n_bits = int(n_bits)
        self.n_active = int(n_active)
        self.n_buckets = self.n_bits - self.n_active + 1
        self._range = self.max_val - self.min_val

    def encode(self, scalar):
        clamped = np.clip(scalar, self.min_val, self.max_val)
        if self._range == 0.0:
            bucket = 0
        else:
            normalized = (clamped - self.min_val) / self._range
            bucket = int(normalized * (self.n_buckets - 1))
            bucket = np.clip(bucket, 0, self.n_buckets - 1)
        sdr = np.zeros(self.n_bits, dtype=bool)
        sdr[bucket:bucket + self.n_active] = True
        return sdr


class TemporalAnomalyScorer:
    """Rolling-buffer temporal novelty scorer.

    Maintains a buffer of the most recent ``memory_len`` SDRs. At each
    timestep, anomaly = 1 − max(fractional overlap with any stored SDR).

    Parameters
    ----------
    memory_len : int
        How many past SDRs to retain.
    n_active : int
        Number of active bits per SDR (used for overlap normalisation).
    """

    def __init__(self, memory_len=HTM.MEMORY_LEN, n_active=HTM.N_ACTIVE):
        self.memory_len = int(memory_len)
        self.n_active = float(n_active)
        self._buffer = []

    def update(self, sdr):
        if not self._buffer:
            self._buffer.append(sdr.copy())
            return 1.0

        overlaps = [np.sum(sdr & mem) / self.n_active for mem in self._buffer]
        max_overlap = max(overlaps)
        anomaly = 1.0 - max_overlap

        self._buffer.append(sdr.copy())
        if len(self._buffer) > self.memory_len:
            self._buffer.pop(0)

        return anomaly


def htm_anomaly_score(series, train_range, smooth_window=Window.SMOOTH):
    """Run the full HTM anomaly pipeline on a 1-D series.

    Parameters
    ----------
    series : np.ndarray
        1-D array of scalar values.
    train_range : tuple (float, float)
        (min, max) computed from the training portion only.
    smooth_window : int
        Rolling-mean window (in steps) to smooth the raw anomaly scores.

    Returns
    -------
    np.ndarray
        Smoothed anomaly scores in [0, 1] for every timestep.
    """
    series = np.asarray(series, dtype=np.float64)
    encoder = ScalarSDREncoder(train_range[0], train_range[1])
    scorer = TemporalAnomalyScorer()

    raw = np.empty(len(series), dtype=np.float64)
    for i, v in enumerate(series):
        sdr = encoder.encode(v)
        raw[i] = scorer.update(sdr)

    smoothed = (
        pd.Series(raw)
        .rolling(int(smooth_window), min_periods=1)
        .mean()
        .values
    )
    return smoothed
