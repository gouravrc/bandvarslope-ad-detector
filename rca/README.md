# Root Cause Analysis Engine

Post-hoc RCA for the band/var/slope detector. No domain knowledge — all
decisions derived from per-channel scores and raw-value shape.

## Usage

```python
import numpy as np
from rca.engine import rcas_for_file, summarize_alerts

# ── Inputs (already available in pipeline.py cache) ──
channel_scores = {
    "band":  np.array([...]),   # band-excursion scores
    "var":   np.array([...]),   # rolling-variance excursion scores
    "slope": np.array([...]),   # rolling-slope excursion scores
}
normmax = {"band": 0.65, "var": 0.42, "slope": 0.38}
thresholds = {"band": 0.651, "var": 0.421, "slope": 0.381}
combined_score = np.array([...])   # causal_score from pipeline
combined_threshold = 0.01
raw_values = df["value"].values
timestamps = df["timestamp"].astype(str).tolist()

# ── Run RCA ──
alerts = rcas_for_file(
    channel_scores, normmax, thresholds,
    combined_score, combined_threshold,
    raw_values, timestamps,
)
summary = summarize_alerts(alerts)

print(summary["by_type"])       # e.g. {"SPIKE": 3, "RAMP_UP": 1}
print(summary["by_severity"])   # e.g. {"critical": 2, "high": 1, ...}
print(alerts[0]["explanation"]) # e.g. "[SPIKE] Value up from 48 to 8795 | ..."
```

## Output per alert

```python
{
    "timestamp": "2015-03-15 10:27:53",
    "index": 13552,
    "raw_value": 8795.0,
    "type": "SPIKE",                      # anomaly type
    "severity_ratio": 2.10,               # (score - normmax) / normmax
    "direction": "up",                    # up / down / flat
    "pct_change": 172.3,                  # % vs median of prior window
    "context_before": [493, 2137, ...],   # raw values [-12, +6]
    "active_channels": ["band", "slope", "var"],
    "contributing_channels": [
        {"channel": "band",  "score": 0.97, "norm_max": 0.65,
         "margin": 0.32, "margin_ratio": 2.10},
        ...
    ],
    "explanation": "[SPIKE] Value up from 48.0 to 8795 | "
                   "band +2.10x above normal max | ...",
}
```

## Anomaly Types

| Type | Meaning |
|---|---|
| SPIKE | Value + rate-of-change both abnormal, direction up |
| DROP | Value + rate-of-change both abnormal, direction down |
| LEVEL_SHIFT_UP | Value outside normal band, sustained upward |
| LEVEL_SHIFT_DOWN | Value outside normal band, sustained downward |
| RAMP_UP | Rate-of-change abnormal, value in band, upward |
| RAMP_DOWN | Rate-of-change abnormal, value in band, downward |
| VOLATILITY_BURST | Variance elevated, value may be in band |
| FLATLINE | Variance collapsed |
| PATTERN_SHIFT | Variance + rate both changed, value in band |
| COMPOSITE | Multiple channels firing in mixed pattern |
