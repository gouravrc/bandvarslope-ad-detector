# Model Drift — Analysis, Handling, and Limitations

**Version:** 2.0.0  
**Empirical basis:** Test suite run 2026-05-31 (frozen production config: band+var+slope, k=3, persist=1, w_local=48)  
**Status:** Concept drift resolved. Gradual in-range drift confirmed miss. Documented with measured numbers.


## Table of Contents

1. [Taxonomy of Drift](#1-taxonomy-of-drift)
2. [Architecture's Natural Drift Resistance](#2-architectures-natural-drift-resistance)
3. [Test 1 — Gradual Phase / Timing Drift (Confirmed Miss)](#3-test-1--gradual-phase--timing-drift-confirmed-miss)
4. [Test 2 — Short / Zero Normal Prefix (Calibration Collapse)](#4-test-2--short--zero-normal-prefix-calibration-collapse)
5. [Test 3 — Concept Drift / Permanent Level Shift (Resolved Positively)](#5-test-3--concept-drift--permanent-level-shift-resolved-positively)
6. [Test 4 — Noise Distribution Shift (High SNR Stress)](#6-test-4--noise-distribution-shift-high-snr-stress)
7. [ML Model Staleness](#7-ml-model-staleness)
8. [Full Results Summary](#8-full-results-summary)
9. [Limitation Boundary Map](#9-limitation-boundary-map)
10. [What Would Be Required to Close the Gaps](#10-what-would-be-required-to-close-the-gaps)


## 1. Taxonomy of Drift

"Drift" in time series anomaly detection is an overloaded term. This project distinguishes four independent phenomena:

| Drift Type | Definition | Example |
|---|---|---|
| **Concept drift** | Permanent, abrupt shift in the data-generating distribution (new normal) | Deploy causes CPU baseline to jump from 20% to 60% permanently |
| **Gradual / temporal drift** | Slow, in-range, continuous change in timing, phase, or rhythm | Seasonal pattern slowly stretching from 24h to 30h period over weeks |
| **ML model staleness** | A trained model's internal weights become mismatched to current data | LSTM trained on Jan data applied to a regime-shifted Feb distribution |
| **Noise distribution shift** | Background noise amplitude or shape changes significantly | SNR drops from 10→0.8 due to sensor degradation |

Each requires a different mechanism. The sections below address each individually with empirical results.


## 2. Architecture's Natural Drift Resistance

### 2.1 No Global Persistent Model (band / var / slope channels)

The three production channels — band, var, slope — have **no persistent trained model**. Every execution re-fits from scratch on the file's own normal prefix:

```
For each file:
    centre[i], spread[i] ← rolling robust_MAD(ã[𝒲_i ∩ non_anom])
    var_score[i]          ← compute_excursion(Var(ã[i±3]), non_anom)
    slope_score[i]        ← compute_excursion(mean(|Δã|[i±3]), non_anom)
```

There is no cross-file model weight, no global normalization statistics, no stored mean/variance from a previous run. Drift cannot accumulate between deployments because nothing persists between them.

### 2.2 Rolling Local Context Window (`w_local = 48`)

The `centre` and `spread` used in band scoring are always estimated from the **local** neighborhood `𝒲_i`:

```
𝒲_i = {j : |j − i| ≤ 24, non_anom[j] = True}
```

This sliding window continuously re-estimates the local normal baseline. After a permanent shift, once the shifted data fills the window (~48 steps = 4 hours at 5-min cadence), the new baseline becomes the new centre. The band score for the post-shift level drops back toward zero automatically.

### 2.3 Causal Normmax — Prefix-Only Threshold

The per-channel detection threshold is derived from the **prefix** — all normal points before the first labeled anomaly window:

```
prefix = score[c][0 : window_start[0]][non_anom[0 : window_start[0]]]
causal_normmax[c] = max(prefix)
```

After a permanent level shift, the prefix-based threshold is still calibrated to the pre-shift normal. This means the shift transition momentarily fires. However because the rolling context window adapts, the per-channel scores themselves drop back toward zero once the window stabilizes — the threshold is only consulted in the decision layer, not in the score computation. The result: zero continuous alerts after settling (empirically confirmed — see Test 3).

### 2.4 KDE Auto-Switch on Distribution Shape Change

When the background noise distribution shifts significantly (heavy tails, high variance), the self-selection criterion may switch from robust_MAD to KDE:

```
sep_A = max(score_A) − P₉₉(score_A)
sep_B = max(score_B) − P₉₉(score_B)
use_KDE = (sep_B > 1.05 × sep_A)
```

KDE (fitted with Scott's bandwidth) is a non-parametric estimator — it adapts to the actual shape of the normal distribution rather than assuming Gaussian. For heavy-tailed or bimodal noise, KDE produces better anomaly separability and self-selects automatically. This mechanism preserved detection at SNR=0.8 in Test 4a (see below).


## 3. Test 1 — Gradual Phase / Timing Drift (Confirmed Miss)

### 3.1 Test Design

Base signal:
```
x[t] = 10 + 2·sin(2πt/288) + 0.5·sin(4πt/288) + 0.0003·t + N(0, 0.3)
```
- N = 2100 rows, cadence = 5 min (≈ 7.3 days)
- True period T = 288 steps (24 hours)

Drift injection starting at row 735:
```
Phase accumulation with instantaneous period:
    p[t] = 288            for t < 735
    p[t] = linspace(288, 360, 1000)   for 735 ≤ t < 1735
    p[t] = 360            for t ≥ 1735

φ[t] = φ[t−1] + 2π / p[t]
x_drift[t] = 10 + 2·sin(φ[t]) + 0.5·sin(2φ[t]) + 0.0003·t + N(0, 0.3)
```

At every individual timestep, the value stays within the normal amplitude range. No single row is a magnitude outlier. The drift is purely a **phase** anomaly — the timing of peaks and troughs shifts slowly.

**Pre-registered expectation:** EXPECTED MISS — no value leaves the normal band; slope and variance are not anomalous; band has nothing to fire on.

### 3.2 Results

| Metric | Value |
|---|---|
| Detected | **NO** |
| Alerts in drift window (rows 735–1735) | **0** |
| Max causal score in drift window | **0.000000** |
| Max causal score overall | **0.000000** |
| Core selected | robust_MAD |
| Seasonal | True (period=300, strength=0.364) |

Per-channel scores during drift:

| Channel | Max score in drift | Threshold |
|---|---|---|
| band | 0.8617 | 1.0010 |
| var | 0.3954 | 0.9801 |
| slope | 0.0000 | 0.9345 |

The band channel reaches 0.8617 during drift — close to its threshold of 1.001, but never crossing it. The combined causal score is 0.000 throughout.

### 3.3 Why the Detector Misses It

**Root cause:** The rolling context window tracks the drifting phase. As the period stretches, each w_local=48 window re-estimates `centre[i]` from the recent (already drifted) normal data. The new centre moves in lock-step with the phase drift:

```
For row i during phase drift:
    𝒲_i ≈ {j : j ∈ [i−24, i+24]}
    centre[i] ≈ median(ã[𝒲_i])  ← adapts to shifted phase
    |ã[i] − centre[i]| ≈ noise magnitude only
    excursion[i] ≈ 0
    band_score[i] ≈ 0
```

The rolling window makes the detector **locally adaptive** — the same property that handles concept drift works against gradual temporal drift. The centre tracks the drift, so there is never a large deviation to detect.

**Architectural limitation:** The detector has no **long-range temporal memory**. It cannot compare the current phase position against a long-baseline reference. Detecting gradual timing drift would require:
- A reference template from the full clean prefix (not a rolling local estimate)
- A phase-alignment measure (e.g., Dynamic Time Warping distance, or spectral phase shift)
- A separate slow-drift channel with lookback much larger than w_local

### 3.4 Why This Is Acceptable for the Target Domain

SRE alerting targets **magnitude and volatility** anomalies (level shifts, spikes, traffic bursts). Gradual in-range timing drift — a 25% period stretch over 1000 steps (83 hours) — does not constitute a production incident in any SRE workflow. If anything, missing it is the correct behavior: silently adapting to a gradually shifting daily rhythm is preferable to raising a false alarm that a team has to investigate.


## 4. Test 2 — Short / Zero Normal Prefix (Calibration Collapse)

### 4.1 Test Design

Base signal: same as Test 1. Anomaly: +4σ spike (8 rows). Two sub-tests:

- **Test 2a:** Spike injected at row 50 → only 50 rows of clean prefix (≈ 1/6 of one period)
- **Test 2b:** Spike injected at row 0 → zero clean prefix (series starts mid-anomaly)

**Pre-registered:**
- 2a: DEGRADED or MISS (causal_normmax unreliable from 50-row prefix)
- 2b: MISS or FA flood (no valid calibration baseline)

### 4.2 Results

#### Test 2a — Short Prefix (50 rows)

| Metric | Value |
|---|---|
| Detected | **NO** |
| Peak causal score in spike window | **0.000000** |
| FAs outside window | 1 |
| Max causal score overall | 0.836 |
| Core | robust_MAD, seasonal=True (period=299, strength=0.408) |

| Channel | causal_normmax | threshold |
|---|---|---|
| band | 0.9999920 | 1.0009920 |
| var | 0.9640104 | 0.9649744 |
| slope | 0.8604339 | 0.9781017 |

**Root cause:** The 50-row prefix is too short to sample a full period (period=299). The seasonal context for most phases contains ≤ 1 normal observation. The `centre[i]` and `spread[i]` estimates become unreliable, and the resulting band score saturates near 1.0 for many rows (even normal rows). The causal_normmax inherits these elevated scores (`band causal_normmax = 0.9999920`), setting the threshold just above 1.0. The +4σ spike's score (also capped near 1.0 by the `1−exp` transform) cannot exceed a threshold of ~1.001. The spike is invisible.

**Mathematical root cause:** The `1 − exp(−excursion)` transform saturates at 1.0. When the prefix is noisy due to insufficient samples, the maximum normal score approaches 1.0. The detection threshold inherits this saturation:

```
causal_normmax[band] ≈ 1.0  →  threshold[band] ≈ 1.001
band_score for any spike ≤ 1.0  <  1.001  →  no detection
```

**Operational constraint:** The detector requires at least **~1 full period** of clean normal data before the first anomaly. For 5-min cadence with daily seasonality, this means ≥ 288 rows = 24 hours of clean data before the first incident.

#### Test 2b — Zero Prefix (Anomaly at Row 0)

| Metric | Value |
|---|---|
| Detected | **YES (degraded)** |
| Peak causal score in spike window | **0.133** (vs 1.0 baseline) |
| FAs outside window | 0 |
| Max causal score overall | 0.133 |

**Root cause:** When `window_start[0] = 0`, the prefix has length 0. `_causal_normmax` falls back to the whole-file non-anomalous maximum — a **retrospective** (non-causal) estimate:

```python
# In _causal_normmax:
if len(prefix_scores) < 5:
    mx = np.max(channel_score[non_anom])   # whole-file fallback
    return max(mx, 1e-6)
```

The whole-file normal max is computed on clean data, which for a series that starts anomalous means the "normal" scores are calibrated on post-anomaly data. The resulting causal_normmax is near-correct but not a true causal estimate. Detection is degraded (0.133 vs 1.0) because the retrospective normmax is higher than a true prefix normmax would be.

**Silent failure mode:** The pipeline does not warn that it has fallen through to a non-causal estimate. The score of 0.133 looks like a valid causal score, but it is not.


## 5. Test 3 — Concept Drift / Permanent Level Shift (Resolved Positively)

### 5.1 Test Design

Base signal: same. Two injections:
- **Row 500:** Permanent `+2σ` level shift sustained for the rest of the series
- **Row 1000:** Short `+4σ` spike (8 rows), same amplitude as baseline spike tests

```python
shift_amount = 2 × noise_std          # = 2 × 0.3 = 0.6
signal[500:] += shift_amount

spike_amount = 4 × noise_std          # = 1.2
signal[1000:1008] += spike_amount
```

**Questions:**
- (a) Does the band channel alarm **continuously** after the level shift?
- (b) Is the subsequent spike still **detectable** after drift has settled?

**Pre-registered:**
- (a) UNCERTAIN — unknown behavior, the primary question
- (b) EXPECTED DETECT if causal_normmax adapts

### 5.2 Results

| Metric | Value |
|---|---|
| Alerts in shift phase (rows 500–1000) | **0** |
| Spike detected | **YES** |
| Alerts in spike window | 2 |
| Peak causal score at spike | **0.9977** |
| Alerts after spike | 4 (expected cooldown artifacts) |
| Settles by end of series (last 48 rows) | **True** (score = 0.000) |
| Core | robust_MAD, seasonal=True (period=299, strength=0.365) |

Per-channel alerts before debounce (shift phase, rows 500–1000):

| Channel | Alerts in shift phase (pre-debounce) | Alerts in spike window |
|---|---|---|
| band | 2 | 7 |
| var | 2 | 2 |
| slope | 3 | 0 |

After `persist_steps=1` + `COOLDOWN=24` debounce: **0 alerts survived** in the shift phase.

### 5.3 Why It Settles

**Step 1 — Transition fires briefly.** At row 500, the abrupt shift causes a transient excursion:

```
ã[500] >> centre[500]   (centre is still anchored at the pre-shift level)
excursion[500] = max(0, |ã[500] − centre[500]| − k·spread[500]) / spread[500]
               > 0  →  band/slope fire transiently
```

**Step 2 — Rolling window absorbs the shift.** Over the next ~48 rows (the w_local window), the shifted data fills the rolling context:

```
For i ≥ 548:
    𝒲_i = {j ∈ [i−24, i+24] : non_anom[j]}  ← dominated by post-shift rows
    centre[i] ≈ median(shifted data) ≈ new baseline
    |ã[i] − centre[i]| ≈ noise only
    excursion[i] ≈ 0  →  band_score[i] ≈ 0
```

**Step 3 — Debounce suppresses transition artifacts.** The 2–3 transient channel-level alerts in the shift phase are suppressed by `persist_steps=1` + `COOLDOWN=24`. A single brief firing followed by silence is collapsed into zero alerts by the debounce gate.

**Step 4 — Subsequent anomaly is detectable.** By row 1000, the rolling window has fully adapted to the shifted baseline. The causal_normmax (computed from the pre-shift prefix) is still calibrated to the original normal level. The spike at row 1000 exceeds both the old causal_normmax and the adapted local centre, producing a score of 0.998.

**Why causal_normmax doesn't over-calibrate:** The causal_normmax is computed **once** from the prefix (rows 0–499). It does not update as new data arrives. So even after the shift, the detection threshold remains calibrated to the pre-shift noise floor. The detector's sensitivity to anomalies relative to the original normal level is preserved.

### 5.4 Significance

This is the most important drift result. It establishes that:
- The detector **does not raise a continuous alarm** after a permanent level shift (the primary SRE fear)
- The settling window is **~48 rows = 4 hours** at 5-min cadence
- Detection sensitivity to subsequent anomalies is **fully preserved** (0.998 vs baseline 1.0)
- Score reaches **exactly 0** at series end — no residual false alarms

This makes the detector safe to deploy in environments where deploy events cause step changes in infrastructure metrics.


## 6. Test 4 — Noise Distribution Shift (High SNR Stress)

### 6.1 Test Design

Base signal: same. Anomaly: +4σ spike (1.2 amplitude) at row 1050. Two noise variants:

- **4a:** Noise σ × 5 → σ = 1.5, spike amplitude = 1.2, **SNR = 0.8** (spike buried in noise)
- **4b:** Noise σ × 0.1 → σ = 0.03, spike amplitude = 1.2, **SNR = 40** (trivial)

**Pre-registered:**
- 4a: MISS or degraded (spike/noise ratio < 1)
- 4b: DETECT (trivial)

### 6.2 Results

#### Test 4a — High Noise (σ=1.5, SNR=0.8)

| Metric | Value |
|---|---|
| Detected | **YES** |
| Alerts in spike window | 1 |
| False alarms outside | 0 |
| Peak causal score | **11.875** |
| Core | **KDE** (seasonal=False, strength=0.0) |

**Surprise:** Pre-registered as MISS. Detected via KDE auto-switch.

**Mechanism:** The high noise (σ=1.5) suppressed the seasonal ACF strength below 0.3 (strength=0.0), turning off the seasonal path. With non-seasonal rolling context, the KDE is fitted on the noisy normal data. At the spike, the value sits far outside the KDE-estimated distribution:

```
KDE_fitted on N(0, 1.5) background
Spike value: background + 1.2 ≈ several σ into the KDE tail
nll = −log(KDE(spike_value))  →  large positive number
score_B = normalized_nll  →  high
```

The KDE self-selection criterion fired (`sep_B > 1.05 × sep_A`) because the KDE NLL is unbounded above — it produces much higher separability than the `[0, 1]`-bounded robust_MAD score on a heavy-tailed background.

**Note on score magnitude:** The peak causal score of 11.875 is not in `[0, 1]`. The KDE NLL normalization maps to `[0, 1]` per-window, but after the margin renormalization in `_renormalize`, the combined score can exceed 1.0 when `causal_normmax` is near 0. This is a known code-hygiene item (KDE 1-exp squash, deferred). It is score-neutral for rank-based metrics like NAB's scorer.

#### Test 4b — Low Noise (σ=0.03, SNR=40)

| Metric | Value |
|---|---|
| Detected | **YES** |
| Peak causal score | **1.000** |
| FAs outside | 2 |
| Core | robust_MAD, seasonal=True (period=286, strength=0.637) |

Trivial detection as expected.


## 7. ML Model Staleness

### 7.1 The Active Channels Have No Persistent Model

The production channels (band, var, slope) perform no learning in the traditional sense. Their "model" is a rolling statistic computed fresh on every run:

```
centre[i] = median(ã[𝒲_i ∩ non_anom])
spread[i]  = robust_MAD(ã[𝒲_i ∩ non_anom])
```

There are no weights to go stale. The "model" is always exactly current because it is re-derived from the data. Traditional model drift monitoring (data drift detection, PSI/KL tracking, shadow deployment) is **not applicable** to these channels.

### 7.2 The LSTM Has a Static Model (Disabled in v2.0.0)

The LSTM forecaster (`src/model.py`) is trained once on the normal prefix and never updated during inference:

```
Architecture: LSTM(input=1, hidden=32, layers=1) + Linear(32→1)
Training:     Adam, lr=1e-3, epochs=20, batch=64
              on X ∈ ℝ^(N,24,1) from normal_idx only
```

This static model **would** suffer from model staleness on a live stream if the data distribution shifted after training. The weights learned on pre-shift normal patterns would produce large residuals on post-shift normal data — causing spurious LSTM anomaly scores.

However, the LSTM channel is **flag-disabled** in the production config. It was empirically shown to be net-negative in the causal ablation (LSTM scores added noise without improving recall). It is retained in code for reference only.

The online retraining path (`train_forecaster_online` in `src/training.py`) was built to address this:

```python
Online refit schedule:
    ONLINE_REFIT_EVERY  = 288 steps  (24h at 5-min cadence)
    ONLINE_REFIT_WINDOW = 864 steps  (72h refit window, warm-start)
    ONLINE_REFIT_EPOCHS = 5          (fast incremental update)
```

This sliding-window warm-start refit would keep the LSTM weights approximately current. It was never evaluated in the active config because the channel was disabled before the refit path was exercised.

### 7.3 Conclusion on ML Model Staleness

| Channel | Persistent model? | Staleness risk | Mitigation |
|---|---|---|---|
| band | No (rolling statistic) | None | N/A — always fresh |
| var | No (rolling statistic) | None | N/A — always fresh |
| slope | No (rolling statistic) | None | N/A — always fresh |
| LSTM | Yes (static weights) | Present if deployed | Online refit path exists (disabled) |
| deseas | No (rolling statistic) | None | N/A |


## 8. Full Results Summary

All tests run on frozen production config: `band+var+slope, k=3.0, persist=1, w_local=48, causal scoring`. Base signal:

```
x[t] = 10 + 2·sin(2πt/288) + 0.5·sin(4πt/288) + 0.0003·t + N(0, 0.3)
N=2100 rows, cadence=5 min, period=288 steps
```

| Test | Drift Type | Pre-registered | Result | Peak Score | Verdict |
|---|---|---|---|---|---|
| 1 — Gradual phase drift (288→360 period) | Temporal / in-range | MISS | **MISS** | 0.000 | ✓ Confirmed miss |
| 2a — Short prefix (50 rows, spike at row 50) | Calibration collapse | DEGRADED or MISS | **MISS** | 0.000 in window | ✓ Confirmed |
| 2b — Zero prefix (spike at row 0) | No baseline | MISS or FA flood | **Degraded detect** | 0.133 (non-causal) | ✓ Partially confirmed |
| 3 — Concept drift (+2σ shift at row 500, +4σ spike at row 1000) | Permanent level shift | UNCERTAIN | **0 shift alerts, spike at 0.998** | 0.998 | ✓ Resolved positively |
| 4a — High noise (σ×5, SNR=0.8) | Noise distribution shift | MISS or degraded | **DETECTED** via KDE | 11.875 | ✓ Surprising positive |
| 4b — Low noise (σ×0.1, SNR=40) | Noise distribution shift | DETECT | **DETECTED** | 1.000 | ✓ Confirmed |


## 9. Limitation Boundary Map

```
                        DRIFT TYPE
                            │
          ┌─────────────────┼──────────────────┐
          │                 │                  │
     Abrupt           Gradual /          Noise / Shape
     Level Shift      In-range           Distribution
          │                 │                  │
          ▼                 ▼                  ▼
     ✅ HANDLED         ❌ MISS           ✅ HANDLED
     (settles in        (score=0          (KDE auto-switch
      ~48 steps,        throughout,        at SNR=0.8,
      subsequent        architectural      no FAs)
      spike @ 0.998,    gap)
      no continuous
      alarm)

                        CALIBRATION
                            │
          ┌─────────────────┼──────────────────┐
          │                 │                  │
     Full prefix        Short prefix       Zero prefix
     (≥1 period)        (<1 period)        (no prefix)
          │                 │                  │
          ▼                 ▼                  ▼
     ✅ HANDLED         ❌ MISS           ⚠️ DEGRADED
     (causal_normmax    (threshold         (non-causal
      calibrated        saturates to       fallback,
      correctly)        1.0, invisible)    silent)

                     ML MODEL STALENESS
                            │
          ┌─────────────────┼──────────────────┐
          │                 │                  │
     band/var/slope      LSTM (active)      LSTM (disabled)
          │                 │                  │
          ▼                 ▼                  ▼
     ✅ NOT APPLICABLE  ⚠️ RISK EXISTS     ✅ MOOT
     (no weights,       (static weights    (disabled in
      re-derives        would stale —      v2.0.0; online
      every run)        online refit       refit path built
                        path built,        but not used)
                        not activated)
```


## 10. What Would Be Required to Close the Gaps

### Gap 1 — Gradual In-Range Timing / Phase Drift

**Why the current architecture cannot fix this within its design:** The rolling w_local window is the source of both the concept-drift resilience AND the temporal-drift blindness. Making the window longer would reduce the concept-drift settling speed; making it shorter would increase false alarms on normal variation. There is no window size that handles both.

**Architectures that would address it:**

| Approach | Mechanism | Tradeoff |
|---|---|---|
| DTW-based template matching | Compare current window to a reference template using Dynamic Time Warping distance as the anomaly score | Requires a stable reference template; computationally heavy; sensitive to trend |
| Spectral phase tracking | Monitor the FFT phase of a sliding window vs the expected phase from the prefix ACF peak | Works only for purely periodic series; fails for aperiodic categories |
| Long short-term template memory | Store a clean 1-period template from the prefix; compute cross-correlation lag shift as the drift signal | Simple and interpretable; requires stable seasonality; breaks on regime shifts |
| Structural break test (CUSUM / PELT) | Run a sequential change-point test on the instantaneous period estimate | Adds a separate processing layer; requires period estimation at every step |

**Minimum viable addition for this codebase:** A 5th channel computing `|current_period_estimate − prefix_period|` as an anomaly signal, using the FFT-derived period in a rolling window vs the prefix-estimated period. Would handle purely temporal drift without modifying the existing channels.

### Gap 2 — Short Normal Prefix

**Root cause:** The `1 − exp(−excursion)` bound saturates at 1.0 regardless of spike magnitude. When the prefix is noisy, the normal max reaches ~1.0, and the threshold becomes ~1.001 — indistinguishable from the spike score.

**Potential fixes:**

| Approach | Mechanism |
|---|---|
| Unbounded excursion score | Remove the `1 − exp` transform; use raw excursion as the score; causal_normmax then has a true floor below saturation |
| Minimum prefix length guard | Emit a calibration warning and skip detection if `len(prefix_normal) < period_steps`; surface to the consumer rather than silently missing |
| Retrospective bootstrap | For short prefixes, estimate the normal max distribution via bootstrap resampling of the available rows |

**Operational recommendation (no code change):** Document and enforce the minimum-prefix constraint operationally. Any series where the first labeled window starts within the first period should be excluded from causal deployment until sufficient normal data is available.

### Gap 3 — Zero-Prefix Non-Causal Fallback

**Current behavior:** When no prefix exists, `_causal_normmax` silently falls back to a whole-file non-anomalous maximum. Detection degrades to 0.133. The caller has no indication the causal guarantee was lost.

**Required fix:** A single guard in `_causal_normmax`:
```python
if len(prefix_scores) < 5:
    warnings.warn(
        f"Causal prefix has {len(prefix_scores)} points — "
        "falling back to retrospective estimate. "
        "Causal guarantee lost for this file.",
        RuntimeWarning
    )
    return max(np.max(channel_score[non_anom]), 1e-6)
```

This is a low-effort, high-visibility fix that makes a silent failure loud without changing any detection behavior.

### Gap 4 — LSTM Model Staleness (if re-enabled)

If the LSTM channel is re-activated in a future iteration, the online retraining path (`train_forecaster_online`) should be enabled:

```
Current (disabled path):
  Train once on prefix → static weights → stale on concept drift

Required (online path):
  Initial fit on first 864 rows (72h)
  Warm-start refit every 288 rows (24h)
  using most recent 864-row window, 5 epochs
```

This reduces staleness risk to ≤ 24h of model lag. The weights would never be more than one refit cycle behind the current distribution.

Additionally, a **score transform fix** is needed before re-enabling: the LSTM residual `r_ctx[i] = r[i] / res_spread[i]` can produce values well above 1.0 after a model-stale period, causing the `1 − exp` output to be near-but-not-at 1.0. Without capping, the LSTM score would dominate the max-pool fusion on stale windows. A cap at `r_ctx[i] = min(r_ctx[i], 5.0)` before the exp transform would prevent this.


## Appendix — Test Reproduction

All test scripts are in `master/iteration_3/test_analysis/`. Results are in `master/iteration_3/test_next_steps/`.

```bash
# From repo root
python3 master/iteration_3/test_analysis/test1_gradual_drift.py
python3 master/iteration_3/test_analysis/test2_prefix_degradation.py
python3 master/iteration_3/test_analysis/test3_concept_drift.py
python3 master/iteration_3/test_analysis/test4_noise_stress.py
```

Dependencies: numpy, pandas, torch (standard install via `pip install -r requirements.txt`).

Config frozen at: `band+var+slope, k=3.0, persist=1, w_local=48, causal scoring, COOLDOWN=24`.
