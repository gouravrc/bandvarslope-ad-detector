"""Data-agnostic root-cause analysis engine for band/var/slope detector.

No domain knowledge (no "CPU", "tweets", "AWS").  Every decision is
derived from per-channel scores, their normal maxima, and the shape of
the raw value around the alert point.
"""

from __future__ import annotations

import sys
from pathlib import Path
from collections import Counter
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.enums import RCA as RCAConfig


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
}


# ── Helpers ────────────────────────────────────────────────────────────


def _direction(raw_values: np.ndarray, i: int, lookback: int = RCAConfig.LOOKBACK.value) -> int:
    """Direction of trend around *i*.

    Compares the median of immediately preceding values to the median of
    the next few values so that ramp onsets are captured before the
    current point has moved.
    """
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
    threshold = RCAConfig.DIRECTION_THRESHOLD.value * (median_before + 1.0)
    if delta > threshold:
        return +1
    if delta < -threshold:
        return -1
    return 0


def _pct_change(raw_values: np.ndarray, i: int, lookback: int = RCAConfig.LOOKBACK.value) -> float:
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


def _context_window(raw_values: np.ndarray, i: int,
                    lookback: int = RCAConfig.CONTEXT_LOOKBACK.value,
                    lookahead: int = RCAConfig.CONTEXT_LOOKAHEAD.value):
    start = max(0, i - lookback)
    end = min(len(raw_values), i + lookahead + 1)
    return raw_values[start:end].tolist()


# ── Public API ────────────────────────────────────────────────────────


def classify(
    channel_scores: dict[str, np.ndarray],
    normmax: dict[str, float],
    raw_values: np.ndarray,
    i: int,
    lookback: int = 12,
) -> tuple[str, float]:
    """Return (anomaly_type, severity_ratio) for timestep *i*.

    *severity_ratio* = max margin / normmax across active channels.
    A value of 1.0 means the most-contributing channel scored 2× its
    normal maximum.  0.0 = at threshold.
    """
    active: set[str] = set()
    max_margin_ratio = 0.0

    for name in channel_scores:
        score = float(channel_scores[name][i])
        nmax = float(normmax.get(name, 1e-9))
        if score > nmax:
            active.add(name)
            margin_ratio = (score - nmax) / max(nmax, 1e-9)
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
) -> dict[str, Any]:
    """Build a structured RCA dict for the alert at timestep *i*."""
    anomaly_type, severity = classify(channel_scores, normmax, raw_values, i, lookback)

    contributing = []
    for name in sorted(channel_scores):
        score = float(channel_scores[name][i])
        nmax = float(normmax.get(name, 1e-9))
        thr = float(thresholds.get(name, nmax * 1.001))
        margin = max(0.0, score - nmax)
        margin_ratio = margin / max(nmax, 1e-9) if nmax > 0 else margin
        if margin > 0:
            contributing.append({
                "channel": name,
                "score": round(score, 4),
                "norm_max": round(nmax, 4),
                "threshold": round(thr, 4),
                "margin": round(margin, 4),
                "margin_ratio": round(margin_ratio, 4),
            })

    contributing.sort(key=lambda c: c["margin_ratio"], reverse=True)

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
        "direction": direction_label,
        "pct_change": round(pct, 1),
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
    end = min(len(raw_values), i + half + 1)
    before = raw_values[start:mid]
    after = raw_values[mid:end]
    median_before = float(np.median(before)) if len(before) > 0 else 0.0
    median_after = float(np.median(after)) if len(after) > 0 else median_before

    parts = [f"Value {direction} from {median_before:.1f} to {median_after:.0f}"]
    for c in contributing:
        parts.append(f"{c['channel']} +{c['margin_ratio']:.2f}x above normal max")
    parts.insert(0, f"[{anomaly_type}]")
    return " | ".join(parts)


def rcas_for_file(
    channel_scores: dict[str, np.ndarray],
    normmax: dict[str, float],
    thresholds: dict[str, float],
    combined_score: np.ndarray,
    combined_threshold: float,
    raw_values: np.ndarray,
    timestamps: list[str],
) -> list[dict[str, Any]]:
    """Run RCA on every alert point in a file.

    An *alert point* is any timestep where *combined_score* exceeds
    *combined_threshold*.  Consecutive alert points are grouped into
    a single incident (only the peak timestep is analysed).
    """
    n = len(combined_score)
    alerts = np.zeros(n, dtype=bool)
    for i in range(n):
        if combined_score[i] >= combined_threshold:
            alerts[i] = True

    # Collapse consecutive into incidents: pick the peak within each run.
    incidents: list[int] = []
    in_run = False
    peak_idx = -1
    peak_val = -1.0
    for i in range(n):
        if alerts[i]:
            if not in_run:
                in_run = True
                peak_idx = i
                peak_val = combined_score[i]
            elif combined_score[i] > peak_val:
                peak_idx = i
                peak_val = combined_score[i]
        else:
            if in_run:
                incidents.append(peak_idx)
                in_run = False
    if in_run:
        incidents.append(peak_idx)

    return [
        extract_alert(raw_values, channel_scores, normmax, thresholds, timestamps, idx)
        for idx in incidents
    ]


def summarize_alerts(alerts: list[dict]) -> dict[str, Any]:
    """Roll up per-file or per-corpus alert summaries."""
    if not alerts:
        return {"total_alerts": 0}
    return {
        "total_alerts": len(alerts),
        "by_type": dict(Counter(a["type"] for a in alerts).most_common()),
        "by_severity": {
            "critical": sum(1 for a in alerts if a["severity_ratio"] > RCAConfig.SEVERITY_CRITICAL.value),
            "high": sum(1 for a in alerts if RCAConfig.SEVERITY_HIGH.value < a["severity_ratio"] <= RCAConfig.SEVERITY_CRITICAL.value),
            "medium": sum(1 for a in alerts if RCAConfig.SEVERITY_MEDIUM.value < a["severity_ratio"] <= RCAConfig.SEVERITY_HIGH.value),
            "low": sum(1 for a in alerts if a["severity_ratio"] <= RCAConfig.SEVERITY_MEDIUM.value),
        },
        "top_channels": dict(
            Counter(
                a["active_channels"][0] if a["active_channels"] else "none"
                for a in alerts
            ).most_common()
        ),
    }
