"""StreamingDetector — real-time anomaly detection over a live metric stream.

Inherits DetectorPipeline (detector/pipeline.py). All detection logic
delegated to base class methods; this class owns warm-up state, frozen
rolling windows, and alert debounce counters.

Scoring is fully incremental after fit: no BandwidthEngine re-fit on
anomalous data. Rolling deques seeded from the warm-up baseline are used
to score every new point, keeping var and slope channels sensitive.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from detector.pipeline import DetectorPipeline, COOLDOWN
from detector.seasonality import compute_period_drift_signal
from rca.engine.engine import rcas_for_file
from src.enums import Channels

BANKED_PARAMS = {
    "strength_threshold": 0.3,
    "k": 3.0,
    "w_local": 48,
    "persist_steps": 1,
}
ENABLED_CHANNELS   = list(Channels.STREAMING.value)
COMBINED_THRESHOLD = 0.01
MAX_BUFFER         = 500


class StreamingDetector(DetectorPipeline):
    """
    Usage:
        detector = StreamingDetector()
        for ts, cpu_pct in live_feed():
            alert = detector.ingest(ts, cpu_pct)
            if alert:
                print(alert)
    """

    def __init__(self, warmup_n: int = 200, params: dict | None = None):
        self.warmup_n = warmup_n
        self.params   = params or BANKED_PARAMS.copy()
        self.buffer:  deque[tuple[str, float]] = deque(maxlen=MAX_BUFFER)
        self.fitted:  bool = False

        # frozen after fit — never updated from anomalous data
        self._causal_normmax: dict[str, float] = {}
        self._thresholds:     dict[str, float] = {}

        # streaming alert counters
        self._consecutive_above: int = 0
        self._last_alert_row:    int = -(COOLDOWN + 1)
        self._total_rows:        int = 0
        self._alerts:            list[dict] = []

        # incremental scoring state (seeded at fit, never re-fitted)
        self._bw_use_log:       bool  = False
        self._band_window:      deque = deque()   # maxlen=w_local transformed vals
        self._var_window:       deque = deque()   # maxlen=6 transformed vals
        self._slope_window:     deque = deque()   # maxlen=6 absolute diffs
        self._last_transformed: float = 0.0
        self._warmup_rv_max:    float = 1e-6      # max rolling var in warm-up
        self._warmup_rv_spread: float = 1e-6      # MAD of rolling var in warm-up
        self._warmup_rs_max:    float = 1e-6      # max rolling slope in warm-up
        self._warmup_rs_spread: float = 1e-6      # MAD of rolling slope in warm-up
        self._prefix_period:    int | None = None  # prefix FFT period (steps)
        self._period_window:    deque = deque()    # maxlen=prefix_period transformed vals
        self._warmup_pd_med:    float = 0.0       # median period deviation in warm-up
        self._warmup_pd_spread: float = 1e-6      # MAD of period deviation in warm-up

    # ── Public API ────────────────────────────────────────────────────

    def ingest(self, timestamp: str, value: float) -> dict | None:
        """Accept one metric point. Returns alert dict if detector fires, else None."""
        self.buffer.append((timestamp, float(value)))
        self._total_rows += 1

        if not self.fitted and len(self.buffer) >= self.warmup_n:
            self._fit_on_buffer()

        if self.fitted:
            return self._score_latest()
        return None

    @property
    def status(self) -> dict:
        return {
            "buffer_size":      len(self.buffer),
            "warmup_n":         self.warmup_n,
            "warmup_pct":       round(min(len(self.buffer) / self.warmup_n * 100, 100), 1),
            "fitted":           self.fitted,
            "total_rows_seen":  self._total_rows,
            "total_alerts":     len(self._alerts),
        }

    @property
    def alerts(self) -> list[dict]:
        return list(self._alerts)

    @property
    def metrics(self) -> list[dict]:
        return [{"timestamp": ts, "value": val} for ts, val in self.buffer]

    # ── Fit phase (runs once at warm-up complete) ─────────────────────

    def _fit_on_buffer(self) -> None:
        """Fit on warm-up buffer. Freeze normmax, thresholds, and rolling windows."""
        df = self._to_df()
        entry, _ = self.cache_file(df, windows=[], params=self.params)
        (
            _hits, _nw, _fa,
            thresholds,
            _normmax,
            causal_normmax,
            _sep, _retro, _causal,
        ) = self.score_cache(
            entry,
            self.params["k"],
            self.params["persist_steps"],
            ENABLED_CHANNELS,
        )
        self._causal_normmax = {ch: causal_normmax[ch] for ch in ENABLED_CHANNELS if ch in causal_normmax}
        self._thresholds     = {ch: thresholds[ch]     for ch in ENABLED_CHANNELS if ch in thresholds}

        # seed incremental scoring windows from warm-up tail
        w_local = self.params.get("w_local", 48)
        var_w   = self.params.get("channel_var_window", 6)
        slope_w = self.params.get("channel_slope_window", 6)

        warm_vals = entry["a_transformed"]
        self._bw_use_log = bool(entry["bw_use_log"])

        self._band_window  = deque(warm_vals[-w_local:], maxlen=w_local)
        self._var_window   = deque(warm_vals[-var_w:],   maxlen=var_w)

        diffs = np.abs(np.diff(warm_vals, prepend=warm_vals[0]))
        self._slope_window = deque(diffs[-slope_w:], maxlen=slope_w)
        self._last_transformed = float(warm_vals[-1])

        # warm-up rolling variance stats for excursion reference
        rv_series = pd.Series(warm_vals).rolling(var_w, min_periods=1).var().fillna(0).values
        self._warmup_rv_max    = float(max(np.max(rv_series), 1e-6))
        rv_dev = np.abs(rv_series - np.median(rv_series))
        self._warmup_rv_spread = float(max(float(np.median(rv_dev)) * 1.4826, 1e-6))

        # warm-up rolling slope stats for excursion reference
        rs_series = pd.Series(diffs).rolling(slope_w, min_periods=1).mean().fillna(0).values
        self._warmup_rs_max    = float(max(np.max(rs_series), 1e-6))
        rs_dev = np.abs(rs_series - np.median(rs_series))
        self._warmup_rs_spread = float(max(float(np.median(rs_dev)) * 1.4826, 1e-6))

        # seed period-drift scoring state (needs 2 full periods for ACF)
        from src.enums import PhaseDrift as PhaseDriftConfig
        period_steps = entry["seas"].get("period_steps")
        if (period_steps
                and period_steps >= PhaseDriftConfig.MIN_PERIOD.value
                and len(warm_vals) >= 2 * period_steps):
            self._prefix_period = int(period_steps)
            self._period_window = deque(
                warm_vals[-2 * period_steps:], maxlen=2 * period_steps
            )
            pd_signal = compute_period_drift_signal(warm_vals, period_steps)
            self._warmup_pd_med    = float(np.median(pd_signal))
            pd_dev = np.abs(pd_signal - self._warmup_pd_med)
            self._warmup_pd_spread = float(
                max(float(np.median(pd_dev)) * 1.4826, 1e-6)
            )

        self.fitted = True

    # ── Score phase (incremental — no re-fit) ────────────────────────

    def _score_latest(self) -> dict | None:
        """Score the most recent point using frozen warm-up state. No re-fitting."""
        ts, val = self.buffer[-1]

        # transform
        new_val = self._transform(val)

        # update rolling windows
        diff = abs(new_val - self._last_transformed)
        self._band_window.append(new_val)
        self._var_window.append(new_val)
        self._slope_window.append(diff)
        self._last_transformed = new_val

        # update period window
        if self._prefix_period is not None:
            self._period_window.append(new_val)

        # channel scores (incremental, frozen warm-up baseline)
        band_s   = self._band_score_inc(new_val)
        var_s    = self._var_score_inc()
        slope_s  = self._slope_score_inc()
        period_s = self._period_score_inc()

        # renormalize using frozen causal_normmax
        ch = {
            "band":         np.array([band_s]),
            "var":          np.array([var_s]),
            "slope":        np.array([slope_s]),
            "period_drift": np.array([period_s]),
        }
        causal_arr = self.renormalize(ch, self._causal_normmax, 1)
        score = float(causal_arr[0])

        # persist counter
        if score >= COMBINED_THRESHOLD:
            self._consecutive_above += 1
        else:
            self._consecutive_above = 0

        # cooldown guard
        rows_since_last = self._total_rows - self._last_alert_row

        if (
            self._consecutive_above >= self.params["persist_steps"]
            and rows_since_last > COOLDOWN
        ):
            self._last_alert_row    = self._total_rows
            self._consecutive_above = 0
            alert = self._build_alert_inc(ts, val, score, band_s, var_s, slope_s, period_s)
            self._alerts.append(alert)
            return alert

        return None

    # ── Incremental channel scorers ───────────────────────────────────

    def _transform(self, value: float) -> float:
        if self._bw_use_log:
            return float(np.log1p(max(value, 0.0)))
        return float(value)

    def _band_score_inc(self, new_val: float) -> float:
        arr = np.array(self._band_window)
        if len(arr) < 3:
            return 0.0
        centre = float(np.median(arr))
        mad    = float(np.median(np.abs(arr - centre))) * 1.4826
        spread = max(mad, 1e-9)
        excursion = max(0.0, abs(new_val - centre) - self.params["k"] * spread) / spread
        return float(1 - np.exp(-excursion))

    def _var_score_inc(self) -> float:
        arr = np.array(self._var_window)
        if len(arr) < 2:
            return 0.0
        rv        = float(np.var(arr))
        excursion = max(0.0, rv - self._warmup_rv_max) / self._warmup_rv_spread
        return float(1 - np.exp(-excursion))

    def _slope_score_inc(self) -> float:
        arr = np.array(self._slope_window)
        if len(arr) < 1:
            return 0.0
        rs        = float(np.mean(arr))
        excursion = max(0.0, rs - self._warmup_rs_max) / self._warmup_rs_spread
        return float(1 - np.exp(-excursion))

    def _period_score_inc(self) -> float:
        p = self._prefix_period
        if p is None or len(self._period_window) < 2 * p:
            return 0.0
        arr  = np.array(self._period_window)
        arr  = arr - float(np.mean(arr))
        a    = arr[:-p]
        b    = arr[p:]
        denom = float(np.sqrt(np.sum(a ** 2) * np.sum(b ** 2)))
        if denom < 1e-12:
            return 0.0
        acf_val  = float(np.dot(a, b) / denom)
        drop     = 1.0 - acf_val        # 0 = matches prefix period, large = drifted
        k        = 3.0
        threshold = self._warmup_pd_med + k * self._warmup_pd_spread
        excursion = max(0.0, drop - threshold) / self._warmup_pd_spread
        return float(1 - np.exp(-excursion))

    # ── Alert builder ─────────────────────────────────────────────────

    def _build_alert_inc(
        self,
        ts: str,
        val: float,
        score: float,
        band_s: float,
        var_s: float,
        slope_s: float,
        period_s: float = 0.0,
    ) -> dict:
        # last 24 raw values for RCA direction / pct_change context
        recent    = list(self.buffer)[-24:]
        n         = len(recent)
        raw_vals  = np.array([v for _, v in recent], dtype=np.float64)
        ts_window = [t for t, _ in recent]
        alert_idx = n - 1  # scores live at the last element

        # all arrays must be the same length — scores only at alert_idx
        ch_scores = {
            "band":         np.zeros(n, dtype=np.float64),
            "var":          np.zeros(n, dtype=np.float64),
            "slope":        np.zeros(n, dtype=np.float64),
            "period_drift": np.zeros(n, dtype=np.float64),
        }
        ch_scores["band"][alert_idx]         = band_s
        ch_scores["var"][alert_idx]          = var_s
        ch_scores["slope"][alert_idx]        = slope_s
        ch_scores["period_drift"][alert_idx] = period_s

        combined = np.zeros(n, dtype=np.float64)
        combined[alert_idx] = score

        rca_results = rcas_for_file(
            channel_scores=ch_scores,
            normmax=self._causal_normmax,
            thresholds=self._thresholds,
            combined_score=combined,
            raw_values=raw_vals,
            timestamps=ts_window,
            alert_indices=[alert_idx],
            combined_threshold=COMBINED_THRESHOLD,
        )
        rca = rca_results[0] if rca_results else {}
        return {
            "row":           self._total_rows,
            "timestamp":     ts,
            "value":         round(val, 2),
            "causal_score":  round(score, 4),
            "channel_scores": {
                "band":         round(band_s, 4),
                "var":          round(var_s, 4),
                "slope":        round(slope_s, 4),
                "period_drift": round(period_s, 4),
            },
            "rca": rca,
        }

    # ── Utility ───────────────────────────────────────────────────────

    def _to_df(self) -> pd.DataFrame:
        timestamps, values = zip(*self.buffer)
        return pd.DataFrame({
            "timestamp": pd.to_datetime(list(timestamps)),
            "value":     list(values),
        })
