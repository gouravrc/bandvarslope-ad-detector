"""Data-agnostic root-cause analysis engine for band/var/slope detector.

No domain knowledge (no "CPU", "tweets", "AWS"). Every decision is
derived from per-channel scores, their normal maxima, and the shape of
the raw value around the alert point.

Rewritten from rca/engine.py with 4 corrections:
  1. margin_ratio capped at 10.0 (prevents KDE unbounded blow-up)
  2. rcas_for_file accepts alert_indices directly
  3. extract_alert includes duration_rows
  4. runner passes causal_normmax (no engine change needed)
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np


# ── Taxonomy ──────────────────────────────────────────────────────────
# Anomaly types keyed by (active_channels, direction).
# Direction: +1 = up, -1 = down, 0 = flat.
# "active" means channel_score[i] > normmax[channel].

ANOMALY_TYPES: dict[frozenset[str], dict[int, str]] = {
    frozenset({"band", "slope", "var"}): {
        +1: "SPIKE",
        -1: "DROP",
        0: "COMPOSITE",
    },
    frozenset({"band", "slope"}): {
        +1: "SPIKE",
        -1: "DROP",
        0: "COMPOSITE",
    },
    frozenset({"band", "var"}): {
        +1: "LEVEL_SHIFT_UP",
        -1: "LEVEL_SHIFT_DOWN",
        0: "LEVEL_SHIFT",
    },
    frozenset({"band"}): {
        +1: "LEVEL_SHIFT_UP",
        -1: "LEVEL_SHIFT_DOWN",
        0: "LEVEL_SHIFT",
    },
    frozenset({"var", "slope"}): {
        +1: "PATTERN_SHIFT_UP",
        -1: "PATTERN_SHIFT_DOWN",
        0: "PATTERN_SHIFT",
    },
    frozenset({"var"}): {
        +1: "VOLATILITY_BURST",
        -1: "FLATLINE",
        0: "VOLATILITY_BURST",
    },
    frozenset({"slope"}): {
        +1: "RAMP_UP",
        -1: "RAMP_DOWN",
        0: "RAMP",
    },
    frozenset(): {0: "UNKNOWN"},
    frozenset({"period_drift"}): {
        +1: "PERIOD_EXPANSION",
        -1: "PERIOD_COMPRESSION",
         0: "PERIOD_DRIFT",
    },
    frozenset({"band", "period_drift"}): {
        +1: "PHASE_SHIFT_UP",
        -1: "PHASE_SHIFT_DOWN",
         0: "PHASE_SHIFT",
    },
}


# ── Helpers ────────────────────────────────────────────────────────────


def _direction(raw_values: np.ndarray, i: int, lookback: int = 6) -> int:
    half = max(2, lookback // 2)
    start = max(0, i - half)
    mid = max(start + 1, i)
    end = min(len(raw_values), i + half + 1)
    before = raw_values[start:mid]
    after = raw_values[mid:end]
    if len(before) < 2 or len(after) < 2:
        return 0
    median_before = float(np.median(before))
    median_after = float(np.median(after))
    delta = median_after - median_before
    threshold = 0.05 * (median_before + 1.0)
    if delta > threshold:
        return +1
    if delta < -threshold:
        return -1
    return 0


def _pct_change(raw_values: np.ndarray, i: int, lookback: int = 6) -> float:
    half = max(2, lookback // 2)
    start = max(0, i - half)
    mid = max(start + 1, i)
    end = min(len(raw_values), i + half + 1)
    before = raw_values[start:mid]
    after = raw_values[mid:end]
    if len(before) == 0 or len(after) == 0:
        return 0.0
    median_before = float(np.median(before))
    median_after = float(np.median(after))
    denom = max(median_before, 1.0)
    return (median_after - median_before) / denom * 100


def _context_window(raw_values: np.ndarray, i: int, lookback: int = 12, lookahead: int = 6):
    start = max(0, i - lookback)
    end = min(len(raw_values), i + lookahead + 1)
    return raw_values[start:end].tolist()


def _find_alert_peaks(combined_score: np.ndarray, threshold: float = 0.01) -> list[int]:
    """Find peak indices of contiguous runs where score >= threshold."""
    n = len(combined_score)
    peaks: list[int] = []
    in_run = False
    peak_idx = -1
    peak_val = -1.0
    for i in range(n):
        if combined_score[i] >= threshold:
            if not in_run:
                in_run = True
                peak_idx = i
                peak_val = combined_score[i]
            elif combined_score[i] > peak_val:
                peak_idx = i
                peak_val = combined_score[i]
        else:
            if in_run:
                peaks.append(peak_idx)
                in_run = False
    if in_run:
        peaks.append(peak_idx)
    return peaks


# ── Public API ────────────────────────────────────────────────────────


def classify(
    channel_scores: dict[str, np.ndarray],
    normmax: dict[str, float],
    raw_values: np.ndarray,
    i: int,
    lookback: int = 12,
) -> tuple[str, float]:
    active: set[str] = set()
    max_margin_ratio = 0.0

    for name in channel_scores:
        score = float(channel_scores[name][i])
        nmax = float(normmax.get(name, 1e-9))
        if score > nmax:
            active.add(name)
            if round(nmax, 4) != 0.0:
                margin_ratio = min((score - nmax) / max(nmax, 1e-9), 10.0)
                if margin_ratio > max_margin_ratio:
                    max_margin_ratio = margin_ratio

    dir_ = _direction(raw_values, i, lookback)
    key = frozenset(active)
    anomaly_type = ANOMALY_TYPES.get(key, {0: "COMPOSITE"}).get(dir_, "COMPOSITE")

    return anomaly_type, round(max_margin_ratio, 4)


def extract_alert(
    raw_values: np.ndarray,
    channel_scores: dict[str, np.ndarray],
    normmax: dict[str, float],
    thresholds: dict[str, float],
    timestamps: list[str],
    i: int,
    lookback: int = 12,
    duration_rows: int = 1,
) -> dict[str, Any]:
    anomaly_type, severity = classify(channel_scores, normmax, raw_values, i, lookback)

    contributing = []
    for name in sorted(channel_scores):
        score = float(channel_scores[name][i])
        nmax = float(normmax.get(name, 1e-9))
        thr = float(thresholds.get(name, nmax * 1.001))
        is_uncalibrated = round(nmax, 4) == 0.0
        margin = max(0.0, score - nmax)
        if is_uncalibrated:
            margin_ratio = None
        else:
            margin_ratio = min(margin / max(nmax, 1e-9), 10.0)
        if margin > 0:
            contributing.append({
                "channel": name,
                "score": round(score, 4),
                "norm_max": round(nmax, 4),
                "threshold": round(thr, 4),
                "margin": round(margin, 4),
                "margin_ratio": margin_ratio,
                "calibrated": not is_uncalibrated,
            })

    contributing.sort(key=lambda c: c["margin_ratio"] if c["margin_ratio"] is not None else 0.0, reverse=True)

    has_uncalibrated = any(not c.get("calibrated", True) for c in contributing)

    ctx = _context_window(raw_values, i, lookback)
    dir_ = _direction(raw_values, i, lookback)
    direction_label = {+1: "up", -1: "down", 0: "flat"}[dir_]
    pct = _pct_change(raw_values, i, lookback)

    return {
        "timestamp": timestamps[i] if i < len(timestamps) else str(i),
        "index": int(i),
        "raw_value": float(raw_values[i]),
        "type": anomaly_type,
        "severity_ratio": severity,
        "has_uncalibrated_channels": has_uncalibrated,
        "direction": direction_label,
        "pct_change": round(pct, 1),
        "duration_rows": int(duration_rows),
        "context_before": ctx,
        "contributing_channels": contributing,
        "active_channels": sorted(c["channel"] for c in contributing),
        "explanation": _explain(anomaly_type, raw_values, i, contributing, direction_label, lookback),
    }


def _explain(
    anomaly_type: str,
    raw_values: np.ndarray,
    i: int,
    contributing: list[dict],
    direction: str,
    lookback: int,
) -> str:
    half = max(2, lookback // 2)
    start = max(0, i - half)
    mid = max(start + 1, i)
    before = raw_values[start:mid]
    median_before = float(np.median(before)) if len(before) > 0 else 0.0
    actual_value = float(raw_values[i])

    parts = [f"Value {direction} from {median_before:.1f} to {actual_value:.1f}"]
    for c in contributing:
        if not c.get("calibrated", True):
            parts.append(f"{c['channel']} fired (no normal baseline)")
        else:
            parts.append(f"{c['channel']} +{c['margin_ratio']:.2f}x above normal max")
    parts.insert(0, f"[{anomaly_type}]")
    return " | ".join(parts)


def rcas_for_file(
    channel_scores: dict[str, np.ndarray],
    normmax: dict[str, float],
    thresholds: dict[str, float],
    combined_score: np.ndarray,
    raw_values: np.ndarray,
    timestamps: list[str],
    alert_indices: list[int] | None = None,
    combined_threshold: float = 0.01,
) -> list[dict[str, Any]]:
    if alert_indices is not None:
        incidents = []
        for idx in alert_indices:
            run_start = idx
            while run_start > 0 and combined_score[run_start - 1] >= combined_threshold:
                run_start -= 1
            run_end = idx
            while run_end < len(combined_score) - 1 and combined_score[run_end + 1] >= combined_threshold:
                run_end += 1
            peak_idx = int(np.argmax(combined_score[run_start:run_end + 1])) + run_start

            if not incidents or incidents[-1] != peak_idx:
                incidents.append(peak_idx)
        alert_indices_clean = list(dict.fromkeys(incidents))
    else:
        alert_indices_clean = _find_alert_peaks(combined_score, combined_threshold)

    alerts = []
    for peak_idx in alert_indices_clean:
        run_start = peak_idx
        while run_start > 0 and combined_score[run_start - 1] >= combined_threshold:
            run_start -= 1
        run_end = peak_idx
        while run_end < len(combined_score) - 1 and combined_score[run_end + 1] >= combined_threshold:
            run_end += 1
        duration = run_end - run_start + 1

        alert = extract_alert(
            raw_values, channel_scores, normmax, thresholds, timestamps,
            peak_idx, duration_rows=duration,
        )
        alerts.append(alert)

    return alerts


def summarize_alerts(alerts: list[dict]) -> dict[str, Any]:
    if not alerts:
        return {"total_alerts": 0}
    return {
        "total_alerts": len(alerts),
        "by_type": dict(Counter(a["type"] for a in alerts).most_common()),
        "by_severity": {
            "critical": sum(1 for a in alerts if a["severity_ratio"] > 0.5),
            "high": sum(1 for a in alerts if 0.2 < a["severity_ratio"] <= 0.5),
            "medium": sum(1 for a in alerts if 0.05 < a["severity_ratio"] <= 0.2),
            "low": sum(1 for a in alerts if a["severity_ratio"] <= 0.05),
        },
        "top_channels": dict(
            Counter(
                a["active_channels"][0] if a["active_channels"] else "none"
                for a in alerts
            ).most_common()
        ),
    }
