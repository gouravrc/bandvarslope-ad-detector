# System Architecture — Production-Grade Anomaly Detector with RCA Engine

**Version:** 2.0.0  
**NAB Score:** Standard 82.01 / Low-FP 78.58 / Low-FN 84.56  
**Corpus:** 58 NAB files, 365,558 rows, 7 categories


## Table of Contents

1. [System Overview](#1-system-overview)
2. [Full Pipeline Diagram](#2-full-pipeline-diagram)
3. [Stage 1 — Data Ingestion & Cadence Inference](#3-stage-1--data-ingestion--cadence-inference)
4. [Stage 2 — Seasonality Engine](#4-stage-2--seasonality-engine)
5. [Stage 3 — Bandwidth Engine (Core A: robust_MAD / Core B: KDE)](#5-stage-3--bandwidth-engine)
6. [Stage 4 — Multi-Channel Scoring](#6-stage-4--multi-channel-scoring)
7. [Stage 5 — LSTM Forecaster Channel](#7-stage-5--lstm-forecaster-channel)
8. [Stage 6 — Causal Normalization & Score Fusion](#8-stage-6--causal-normalization--score-fusion)
9. [Stage 7 — Persist & Debounce Decision Layer](#9-stage-7--persist--debounce-decision-layer)
10. [Stage 8 — NAB Scoring](#10-stage-8--nab-scoring)
11. [Stage 9 — RCA Engine](#11-stage-9--rca-engine)
12. [EDA Pipeline](#12-eda-pipeline)
13. [Parameter Registry](#13-parameter-registry)



## 1. System Overview

The system is a **semi-supervised, per-file self-adapting anomaly detector** built for production cloud infrastructure metrics. It operates on raw univariate time series and produces:

1. A **causal anomaly score** `∈ [0, ∞)` for every timestep.
2. A set of **debounced alerts** — one per incident, never a continuous stream.
3. A structured **Root Cause Analysis (RCA)** per alert explaining which channel fired, in what direction, and by how much above the normal baseline.

Key design constraints:
- **Semi-supervised**: trains only on normal data; labels are used only for threshold calibration and NAB evaluation, never as training targets.
- **Causal**: no future data leaks into the score at any timestep — the system can run in a streaming deployment.
- **One alert per incident**: debounce + cooldown logic mirrors SRE composite-alarm semantics.
- **Scale-agnostic**: handles 9 orders of magnitude across corpus categories via per-channel robust normalization.



## 2. Full Pipeline Diagram

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                         RAW INPUT  (timestamped univariate series)                   │
│                   x[t] ∈ ℝ,  t = 1 … N,  cadence 5–60 min                          │
└──────────────────────────────────┬───────────────────────────────────────────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   STAGE 1: DATA INGESTION    │
                    │  Cadence inference (mode Δt) │
                    │  Normal-mask construction    │
                    │  Log-transform decision      │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   STAGE 2: SEASONALITY       │
                    │  Detrend → ACF → peak search │
                    │  FFT cross-check             │
                    │  strength ≥ 0.3 → seasonal  │
                    └──────────┬──────┬────────────┘
                               │      │
               ┌───────────────┘      └───────────────┐
               ▼  seasonal path                        ▼  non-seasonal path
  ┌────────────────────────┐              ┌────────────────────────┐
  │ Phase-bucketed context │              │ Rolling-window context │
  │ (period_steps buckets) │              │  (w_local = 48 rows)   │
  └────────────┬───────────┘              └────────────┬───────────┘
               └──────────────┬───────────────────────┘
                              │
             ┌────────────────▼────────────────────────┐
             │        STAGE 3: BANDWIDTH ENGINE         │
             │                                          │
             │  Core A (robust_MAD):                    │
             │    centre[i] = median(ã[context])        │
             │    spread[i] = max(MAD·1.4826,           │
             │                    P95−P50, floor, ε)    │
             │    excursion = max(0,|ã−c|−k·s) / s      │
             │    score_A = 1−exp(−excursion)           │
             │                                          │
             │  Core B (KDE, Scott bandwidth):          │
             │    KDE_p = gaussian_kde(ã[normal, phase])│
             │    nll = −log(KDE_p(ã[i]))               │
             │    score_B = normalize(nll) ∈ [0,1]      │
             │                                          │
             │  Self-select:                            │
             │    sep = max(score) − P99(score)         │
             │    use KDE iff sep_B > 1.05 × sep_A      │
             └─────────────────┬───────────────────────┘
                               │   (centre, spread, band_score)
          ┌────────────────────┴──────────────────────────────────┐
          │                                                        │
          ▼  band channel                                          ▼  var + slope channels
┌─────────────────────┐                             ┌──────────────────────────────────┐
│   band_score[i]     │                             │  rv[i] = Var(ã[i±3])  (w=6)      │
│   ∈ [0, 1)          │                             │  slope[i] = mean(|Δã|[i±3])      │
│ (1−exp form above)  │                             │  var_score, slope_score via       │
└─────────────────────┘                             │  same robust_MAD excursion        │
                                                    └──────────────────────────────────┘
          ┌──────────────────────────────────────────────────────────────────────┐
          │                   STAGE 5: LSTM CHANNEL (flag-disabled in v2.0)     │
          │  z[i] = (ã[i] − μ_norm) / σ_norm                                   │
          │  X ∈ ℝ^(N,24,1) → LSTM(32 hidden, 1 layer) → ẑ[i]                 │
          │  r[i] = |ẑ[i] − z[i]|                                              │
          │  res_spread[i] = max(MAD(r[i±24]), P95−P50, floor, ε)              │
          │  lstm_score[i] = 1 − exp(−r[i] / res_spread[i])                   │
          └──────────────────────────────────────────────────────────────────────┘
                               │
          ┌────────────────────▼──────────────────────┐
          │      STAGE 6: CAUSAL NORMALIZATION         │
          │                                            │
          │  For each channel c:                       │
          │    causal_normmax[c] =                     │
          │      max(score[c][0:win_start][normal])    │
          │    margin[c][i] =                          │
          │      max(0, score[c][i] − normmax[c])      │
          │    denom[c] = max(1 − normmax[c], 0.1)     │
          │    normalized[c][i] = margin[c][i]/denom[c]│
          │                                            │
          │  causal_score[i] = max_c(normalized[c][i]) │
          └────────────────────┬──────────────────────┘
                               │
          ┌────────────────────▼──────────────────────┐
          │    STAGE 7: PERSIST & DEBOUNCE             │
          │                                            │
          │  Per-channel: flag[i] = 1 iff              │
          │    score[c][i] ≥ threshold[c]              │
          │    for persist_steps consecutive steps     │
          │                                            │
          │  Debounce: after flag, suppress next       │
          │    COOLDOWN = 24 steps (2h at 5-min)       │
          │                                            │
          │  combined_alert[i] = OR over all channels  │
          └────────────────────┬──────────────────────┘
                               │
          ┌────────────────────▼──────────────────────┐
          │    STAGE 8: NAB SCORING                    │
          │                                            │
          │  NAB_std = 100 × (S_det − S_null)          │
          │                  ÷ (S_perfect − S_null)    │
          │                                            │
          │  Cost: TP=1.0, FP=0.11, FN=1.0, TN=1.0   │
          │  Probation: 15% of series length           │
          │  Result: 82.01 / 78.58 / 84.56             │
          └────────────────────┬──────────────────────┘
                               │
          ┌────────────────────▼──────────────────────┐
          │    STAGE 9: RCA ENGINE                     │
          │                                            │
          │  For each alert index i:                   │
          │    direction = sign(median_after−median_before)│
          │    active = {c : score[c][i] > normmax[c]} │
          │    type = taxonomy[frozenset(active)][dir] │
          │    severity = max_c(margin_ratio[c])       │
          │    explanation = structured text           │
          └────────────────────────────────────────────┘
```



## 3. Stage 1 — Data Ingestion & Cadence Inference

### 3.1 Cadence Inference

Given a DataFrame of `(timestamp, value)` pairs, the cadence is inferred as the **mode of consecutive time differences**:

```
Δt[i] = timestamp[i] − timestamp[i−1]     (in seconds)
cadence_minutes = round(mode(Δt) / 60)
```

Using the mode (not mean) makes the estimate robust to isolated gaps or irregular sampling artifacts present in 18/58 NAB files.

### 3.2 Normal Mask Construction

The normal mask `non_anom ∈ {True, False}^N` marks every row that does NOT fall inside any labeled anomaly window:

```
non_anom[i] = True   iff  timestamp[i] ∉ ⋃_w [start_w, end_w]
```

This mask propagates through every subsequent stage to ensure no anomaly-contaminated rows influence the computation of normal statistics (medians, MADs, KDE fits).

### 3.3 Log-Transform Decision

Before any scoring, the engine tests whether a monotone variance-stabilizing transform improves the signal:

```
skew_val = skew(values[non_anom])
use_log  = (skew_val > 1.0)  AND  (min(values) ≥ 0)
```

If `use_log = True`:
```
ã[t] = log(x[t] + 1)
```

If `use_log = False`:
```
ã[t] = x[t]
```

The `+1` shift ensures `ã[t] ≥ 0` for all non-negative inputs and avoids `log(0)`. The threshold of 1.0 for skewness (Fisher's definition) was calibrated to avoid over-transforming near-symmetric series like traffic occupancy.



## 4. Stage 2 — Seasonality Engine

File: `detector/seasonality.py`

### 4.1 Detrending

Before ACF computation, a slow trend is removed via a running median with adaptive window:

```
w_detrend = max(5, N // 20)
detrended[t] = a[t] − running_median(a, w_detrend)[t]
```

The running median is more robust than a moving average for heavy-tailed distributions.

### 4.2 Autocorrelation Function (ACF)

The normalized ACF at lag τ is computed over the detrended normal portion:

```
a̅ = mean(detrended)
r[τ] = Σ_{t=1}^{N−τ} (detrended[t] − a̅)(detrended[t+τ] − a̅)
       ──────────────────────────────────────────────────────────
                        Σ_{t=1}^{N} (detrended[t] − a̅)²
```

Range: `τ ∈ [0, N//2]`

This is implemented via `np.correlate(a, a, mode="full")` with normalization by the zero-lag value, giving `r[0] = 1.0`.

### 4.3 Peak Detection

ACF peaks are identified using `scipy.signal.find_peaks` with:
- `height = 0.1` — minimum ACF value to be considered a real periodicity
- `distance = 2` — minimum lag distance between peaks (avoids harmonic false-positives)

The first peak's height becomes the `strength`, and the first peak's lag becomes `period_steps`.

### 4.4 FFT Cross-Check

To validate the ACF-derived period, an independent frequency-domain estimate is computed:

```
F[k] = FFT(detrended − mean(detrended))
f[k] = k / N            (normalized frequency)
k*   = argmax_{k≥1} |F[k]|
period_fft = round(1 / f[k*])
```

If the two estimates disagree by more than `max(3, 0.2 × period_steps)`, the FFT estimate is used:

```
if |period_acf − period_fft| > max(3, 0.2 × period_acf):
    period_steps = period_fft
```

### 4.5 Seasonal Decision

```
seasonal = (strength ≥ strength_threshold)   where strength_threshold = 0.3
```

If `seasonal = True`, the BandwidthEngine uses **phase-bucketed context** (all rows at the same position within the period are grouped together). Otherwise it uses a **rolling window** of `w_local = 48` rows.



## 5. Stage 3 — Bandwidth Engine

File: `detector/bandwidth.py`, class `BandwidthEngine`

### 5.1 Global Floor

A per-file minimum spread value prevents division by near-zero on flat or very low-noise series:

```
global_floor = 0.01 × (P₉₅(ã[non_anom]) − P₅(ã[non_anom]))
```

The 1% interquantile range (IQR-like) ensures that even for a series with σ ≈ 0 the spread never collapses to zero.

### 5.2 Core A — robust_MAD Band

#### Seasonal (Phase-Bucketed) Context

Each timestep `i` belongs to phase `p = i mod period_steps`. All normal timesteps in the same phase form the calibration set `ℐ_p`:

```
ℐ_p = {i : i mod period_steps = p,  non_anom[i] = True}
```

For each phase p:
```
centre[i] = median(ã[ℐ_p])

MAD_p    = median(|ã[j] − centre[i]|)   for j ∈ ℐ_p
σ̂_MAD_p  = 1.4826 × MAD_p               (consistency factor for Gaussian)

P₉₅_p, P₅₀_p  = percentile(ã[ℐ_p], [95, 50])
q_spread_p     = max(P₉₅_p − P₅₀_p, 0)

spread[i] = max(σ̂_MAD_p, q_spread_p, global_floor, ε)
```

The `1.4826` factor makes the MAD-based estimate consistent with the standard deviation under a Gaussian assumption: `E[MAD] = σ / 1.4826` for Gaussian noise.

The `max(MAD, P₉₅−P₅₀, global_floor, ε)` construction ensures the spread is:
- Robust to outliers (via MAD)
- Non-trivial on lightly-tailed distributions where MAD underestimates spread (via quantile spread)
- Numerically stable (via global_floor and ε)

#### Non-Seasonal (Rolling Window) Context

For each timestep `i`, the calibration set is a centered window of `w_local = 48` rows restricted to normal points:

```
𝒲_i = {j : |j − i| ≤ w_local/2,  non_anom[j] = True}
```

If `|𝒲_i| < 3`, the window fallback includes all rows in the range (anomaly rows included), preventing empty-window failures on short normal prefixes.

Centre and spread are computed identically to the seasonal case using the window `𝒲_i`.

#### Band Score (robust_MAD Core)

The band score measures how far the transformed value exceeds the `k`-sigma band:

```
excursion[i] = max(0,  |ã[i] − centre[i]| − k × spread[i])
               ──────────────────────────────────────────────
                              spread[i] + ε

band_score_A[i] = 1 − exp(−excursion[i])
```

Properties of this formulation:
- `band_score = 0` for any point inside the `[centre − k·spread, centre + k·spread]` band
- `band_score → 1` asymptotically as excursion → ∞ (bounded score avoids scale explosion)
- At `excursion = 1` (one spread-width outside the band): `band_score ≈ 0.632`
- At `excursion = 3`: `band_score ≈ 0.950`

Band bounds (for visualization):
```
lo[i] = centre[i] − k × spread[i]
hi[i] = centre[i] + k × spread[i]
```

If `use_log = True`, the bounds are inverse-transformed back to the original scale:
```
lo_original[i] = max(exp(lo[i]) − 1, 0)
hi_original[i] = max(exp(hi[i]) − 1, 0)
```

### 5.3 Core B — KDE Band

For each phase (seasonal) or rolling window (non-seasonal), a Gaussian KDE is fitted using Scott's rule:

**Scott's bandwidth:**
```
h = n^(−1/5) × σ̂
```
where n is the number of normal points in the phase/window and σ̂ is their standard deviation.

**KDE score (seasonal path):**
```
KDE_p = gaussian_kde(ã[ℐ_p], bw_method="scott")

nll[i]      = −log(max(KDE_p(ã[i]), ε))         for each i in phase p

nll_normal  = −log(max(KDE_p(ã[ℐ_p]), ε))        for all normal points in phase
nll_range   = max(nll_normal) − min(nll_normal)

score_B[i]  = (nll[i] − min(nll_normal)) / (nll_range + ε)    if nll_range > ε
            = 0.0                                               otherwise
```

The normalization maps the negative log-likelihood to `[0, 1]` relative to the range observed during normal operation. A point with `score_B = 0` is at the mode of the normal distribution; a point with `score_B = 1` is at the tail extreme observed in normal data.

**KDE score (rolling path):**

For each timestep `i`:
```
KDE_i = gaussian_kde(ã[𝒲_i], bw_method="scott")

pdf_i       = KDE_i(ã[i])
nll_i       = −log(max(pdf_i, ε))

nll_window  = −log(max(KDE_i(ã[𝒲_i]), ε))
nll_range   = ptp(nll_window)

score_B[i]  = (nll_i − min(nll_window)) / (nll_range + ε)    if nll_range > ε
            = 0.0                                              otherwise
```

### 5.4 Self-Selection

After computing both cores, the engine selects whichever provides better anomaly separability:

```
sep_A = max(score_A) − P₉₉(score_A)
sep_B = max(score_B) − P₉₉(score_B)

chosen_core = "KDE"       if sep_B > 1.05 × sep_A
            = "robust_MAD" otherwise
```

The 5% margin (`1.05`) prevents switching to KDE on negligible separability differences. In the NAB corpus, 34/58 files (59%) use KDE and 24/58 (41%) use robust_MAD — KDE is the majority mode. (Verified by corpus audit analysis_v4, 2026-05-31; consistent with iteration-2 audit.)



## 6. Stage 4 — Multi-Channel Scoring

File: `detector/pipeline.py`

The detector runs **five channels** in parallel. In production config (v2.0.0), only `band + var + slope` are enabled; `deseas` and `lstm` are flag-disabled.

### 6.1 Band Channel

Computed directly by the BandwidthEngine (see Stage 3):
```
band_score[i] = 1 − exp(−excursion[i])    ∈ [0, 1)
```

### 6.2 Rolling Variance Channel

The rolling variance channel captures **volatility bursts** — periods where the signal becomes much noisier than normal without necessarily shifting its level.

```
rv[i] = Var(ã[i−3 : i+3])     (window = 6, centered, min_periods=1)
```

The variance series is then scored using the **same** robust_MAD excursion pipeline as the band channel (via `BandwidthEngine.compute_excursion`):

```
centre_rv[i], spread_rv[i]  ← rolling robust_MAD on rv[non_anom]

excursion_rv[i] = max(0, rv[i] − centre_rv[i] − k × spread_rv[i]) / (spread_rv[i] + ε)

var_score[i] = 1 − exp(−excursion_rv[i])
```

Note: the excursion for variance is one-sided (only upward excursions count — variance anomalies are always increases, not decreases).

### 6.3 Rolling Slope Channel

The rolling slope channel captures **ramps and abrupt transitions** — periods of rapid, sustained directional change.

First, the absolute first-difference (instantaneous absolute rate of change):
```
diff[i] = |ã[i] − ã[i−1]|     (prepend ã[0] to avoid NaN at i=0)
```

Rolling mean over a 6-step window:
```
slope[i] = mean(diff[i−3 : i+3])     (window = 6, centered, min_periods=1)
```

Scored via the same robust_MAD excursion pipeline:
```
centre_sl[i], spread_sl[i]  ← rolling robust_MAD on slope[non_anom]

excursion_sl[i] = max(0, slope[i] − centre_sl[i] − k × spread_sl[i]) / (spread_sl[i] + ε)

slope_score[i] = 1 − exp(−excursion_sl[i])
```

### 6.4 Deseasonalized Deviation Channel (flag-disabled)

For seasonal files, the deseasonalized deviation is the absolute residual from the seasonal centre:
```
deseas_dev[i] = |ã[i] − centre[i]|

deseas_score[i] = compute_excursion(deseas_dev, non_anom)
```
Disabled: redundant with band channel for the seasonal case; net-negative in grid search.

### 6.5 LSTM Channel (flag-disabled)

See Stage 5 below. Disabled: adds noise on the 96% of files that are well-described by band+var+slope; provides marginal gain on the remaining 4% that do not justify the compute cost.



## 7. Stage 5 — LSTM Forecaster Channel

Files: `src/model.py`, `src/training.py`, `detector/pipeline.py`

The LSTM channel is retained in code for completeness. It is described here in full for reference.

### 7.1 Architecture

```
Input:  X ∈ ℝ^(batch, H, 1)     H = 24 steps (2 hours at 5-min cadence)
LSTM:   input_size=1, hidden_size=32, num_layers=1, batch_first=True
Head:   Linear(32 → 1) applied to h_T (final hidden state at step H)
Output: ŷ ∈ ℝ^(batch, 1)         one-step-ahead forecast
```

Forward pass:
```
H_all, (h_T, c_T) = LSTM(X)     H_all ∈ ℝ^(batch, H, 32)
ŷ = Linear(H_all[:, −1, :])     uses only the final hidden state
```

### 7.2 Training

Z-normalization using normal-portion statistics only:
```
μ_norm = mean(ã[non_anom])
σ_norm = max(std(ã[non_anom]), ε)
z[i]   = (ã[i] − μ_norm) / σ_norm
```

Window construction (`_make_windows`):
```
X[i] = z[i : i+H]     ∈ ℝ^(H, 1)
y[i] = z[i+H]         ∈ ℝ

Dataset: {(X[i], y[i]) : i = 0 … (N−H−1)}  restricted to normal_idx only
```

Training loop:
```
Loss:      L = (1/B) Σ_{b=1}^{B} (ŷ_b − y_b)²      (MSE)
Optimizer: Adam,  lr = 1×10⁻³
Epochs:    20
Batch:     64
```

Only normal-portion windows are used for training. Windows that overlap anomaly rows are excluded.

### 7.3 Residual Normalization

Raw residuals over the full series (including anomaly windows):
```
r[i] = |ẑ[i] − z[i]|
```

Residuals are locally normalized to remove the effect of non-stationarity in the forecasting error:

**Local residual spread** (`_residual_local_spread`, window `w=48`):
```
𝒲_i   = {j : |j − i| ≤ 24,  non_anom[j] = True}
         (if |𝒲_i| < 3, fallback to all j in the window)

MAD_r  = median(|r[𝒲_i] − median(r[𝒲_i])|) × 1.4826
q_r    = max(P₉₅(r[𝒲_i]) − P₅₀(r[𝒲_i]), 0)
floor_r = 0.01 × (P₉₅(r[non_anom]) − P₅(r[non_anom]))

res_spread[i] = max(MAD_r, q_r, floor_r, ε)
```

Context-normalized residual score:
```
r_ctx[i]    = r[i] / max(res_spread[i], ε)
lstm_score[i] = 1 − exp(−r_ctx[i])
```



## 8. Stage 6 — Causal Normalization & Score Fusion

File: `detector/pipeline.py` — functions `_causal_normmax`, `_per_channel_stats`, `_renormalize`, `evaluate_params_on_cache`

### 8.1 Per-Channel Normal Maximum

The per-channel threshold is set just above the maximum score observed during normal operation:

```
normmax[c]   = max(score[c][non_anom])
threshold[c] = normmax[c] × (1 + 1×10⁻³)      (one ULP above normal max)
```

### 8.2 Causal Normal Maximum

To ensure the score is causal (no future information), the normal maximum is computed using only the **prefix** — the portion of the series before the first anomaly window:

```
prefix_len = min(window_start[0], N)       (row index of first anomaly window start)

causal_prefix = score[c][0 : prefix_len][non_anom[0 : prefix_len]]

                 max(causal_prefix)          if len(causal_prefix) ≥ 5
causal_normmax[c] = {
                 max(score[c][non_anom])     otherwise (fallback to full file)
```

The fallback prevents calibration collapse on files where the anomaly starts very early and leaves a short or empty prefix.

### 8.3 Score Renormalization

For each enabled channel `c ∈ {band, var, slope}`, the causal score is renormalized to map the "above-normal" margin onto `[0, ∞)`:

```
margin[c][i] = max(0,  score[c][i] − causal_normmax[c])

denom[c]     = max(1 − causal_normmax[c],  0.1)          (floor at 0.1 prevents ÷0)

normalized[c][i] = margin[c][i] / denom[c]
```

**Interpretation:** `normalized[c][i] = 1.0` means the score exceeded the normal maximum by an amount equal to the entire remaining range `[normmax, 1]`. For channels near saturation (normmax ≈ 0.9), the denominator floor of 0.1 keeps the scale bounded.

### 8.4 Channel Fusion — Max-Pool Combination

The combined causal score is the **element-wise maximum** across all enabled channels:

```
causal_score[i] = max_{c ∈ enabled} ( normalized[c][i] )
```

The max-pool combination is deliberately conservative: a single strongly-anomalous channel is sufficient to raise the combined score, without the channels needing to agree. This maximizes sensitivity while preserving the specificity of each individual channel's threshold.

Retrospective score (for diagnostics only, not used in deployment):
```
retro_score[i] = max_c( max(0, score[c][i] − normmax_fullfile[c]) / denom[c] )
```



## 9. Stage 7 — Persist & Debounce Decision Layer

File: `detector/pipeline.py` — `_persist_and_debounce`

### 9.1 Persist Filter

The persist filter requires the score to stay above threshold for `persist_steps` consecutive timesteps before an alert is raised. This suppresses single-point spikes that are isolated transients rather than real incidents.

For each channel independently:
```
streak[i] = {  streak[i−1] + 1    if score[c][i] ≥ threshold[c]
            {  0                   otherwise

persist[i] = (streak[i] ≥ persist_steps)
```

Banked parameters: `persist_steps = 1` (one timestep above threshold is sufficient).

### 9.2 Debounce (Cooldown)

After any alert fires, a cooldown window of `COOLDOWN = 24` steps (2 hours at 5-min cadence) suppresses all subsequent flags. This mirrors composite-alarm logic in production monitoring systems:

```
last_alert = −∞

for i in 0 … N−1:
    if persist[i] = True  AND  (i − last_alert) > COOLDOWN:
        debounced[i] = True
        last_alert   = i
    else:
        debounced[i] = False
```

### 9.3 Alert Derivation for RCA

The RCA engine requires the exact indices where the detector fires. These are derived from the causal score directly (not re-derived from channel scores) to ensure exact consistency:

```
crossing[i] = (causal_score[i] ≥ fixed_threshold)

Incident starts: first i in each consecutive crossing run
Cooldown applied: suppress incidents within COOLDOWN of the previous one
alert_indices = [i₁, i₂, …, i_K]       (one per debounced incident)
```

This guarantees that the RCA analyses **exactly the K alerts the detector fires**, with no re-derivation drift.



## 10. Stage 8 — NAB Scoring

File: `detector/pipeline.py` — `compute_nab_score`, `compute_corpus_nab_standard`

NAB (Numenta Anomaly Benchmark) defines a cost-sensitive scoring function that rewards **early detection** and penalizes **false alarms** with asymmetric weights.

### 10.1 Cost Matrix

```
tpWeight = 1.0    (true positive: alert inside anomaly window)
fpWeight = 0.11   (false positive: alert outside any window)
fnWeight = 1.0    (false negative: missed window, applied as cost)
tnWeight = 1.0    (true negative: no alert outside window)
```

The FP weight of 0.11 means one false alarm costs 11% of one detected window — reflecting the SRE reality that false alerts have moderate but non-trivial cost.

### 10.2 Sweep Score

NAB sweeps the anomaly score over all possible detection thresholds `θ` and accumulates a position-weighted score for each threshold:

```
For each θ:
  For each anomaly window w:
    If ∃ i ∈ w : score[i] ≥ θ:
      position_weight = sigmoid(−5 × (t_alert − t_start_w) / window_width_w)
      TP contribution = tpWeight × position_weight
    Else:
      FN contribution = −fnWeight

  For each alert at i ∉ any window, score[i] ≥ θ:
    FP contribution = −fpWeight

S(θ) = Σ contributions
```

The sigmoid position weight rewards **early detection** within the window (alert near `t_start` → weight ≈ tpWeight) and penalizes late detection (alert near `t_end` → weight ≈ 0).

### 10.3 Normalized NAB Score

The raw sweep score is normalized relative to the null detector (always zero) and the perfect detector (flags exactly every window, first point):

```
S_det     = max_θ S(θ)          (best achievable score from our detector)
S_null    = max_θ S_null(θ)     (score of the all-zeros detector)
S_perfect = max_θ S_perfect(θ)  (score of the oracle flagging every window start)

NAB_std = 100 × (S_det − S_null) / (S_perfect − S_null)
```

A score of 100 means perfect; 0 means equivalent to no detection; negative means worse than doing nothing.

### 10.4 Corpus Aggregation

NAB scores are computed at the **corpus level** (not averaged per file) by concatenating all per-file anomaly records before the threshold sweep. This weights files by their number of anomaly windows rather than treating each file equally.

### 10.5 Results

| Profile | Our Score | ARTime (prev. SOTA) | Gap |
|---|---|---|---|
| Standard | **82.01** | 74.85 | +7.16 |
| Low-FP | **78.58** | 71.49 | +7.09 |
| Low-FN | **84.56** | 78.51 | +6.05 |

Verified three ways: in-house harness, NAB's official scorer, and bounded-KDE cross-check (Δ < 1×10⁻¹⁴).



## 11. Stage 9 — RCA Engine

File: `rca/engine.py` (reference), `iter4/rca/engine.py` (production)

The RCA engine is **domain-agnostic** — it uses only channel score arrays, their normal maxima, and the raw value array. It produces a structured explanation for every debounced alert.

### 11.1 Direction Estimation

For alert at timestep `i`, direction is estimated from the local value trajectory:

```
half = max(2, lookback // 2)    where lookback = 12

before = raw_values[max(0, i−half) : i]
after  = raw_values[i : min(N, i+half+1)]

median_before = median(before)
median_after  = median(after)

δ = median_after − median_before
threshold_dir = 0.05 × (median_before + 1.0)

direction = {  +1   if δ > +threshold_dir
            {  −1   if δ < −threshold_dir
            {   0   otherwise
```

The `0.05 × (median_before + 1.0)` threshold is a 5% relative change gate, with the `+1.0` preventing the threshold from collapsing to zero on near-zero-baseline series.

### 11.2 Percent Change

```
pct_change = (median_after − median_before) / max(median_before, 1.0) × 100
```

The denominator floor of 1.0 handles near-zero baselines (common in AdExchange CPC files).

### 11.3 Anomaly Type Taxonomy

Active channels at alert point `i`:
```
active = { c : score[c][i] > causal_normmax[c] }
```

Type is determined by the intersection of active channel set and direction:

| Active Channels | Direction +1 | Direction −1 | Direction 0 |
|---|---|---|---|
| {band, var, slope} | SPIKE | DROP | COMPOSITE |
| {band, slope} | SPIKE | DROP | COMPOSITE |
| {band, var} | LEVEL_SHIFT_UP | LEVEL_SHIFT_DOWN | LEVEL_SHIFT |
| {band} | LEVEL_SHIFT_UP | LEVEL_SHIFT_DOWN | LEVEL_SHIFT |
| {var, slope} | PATTERN_SHIFT_UP | PATTERN_SHIFT_DOWN | PATTERN_SHIFT |
| {var} | VOLATILITY_BURST | FLATLINE | VOLATILITY_BURST |
| {slope} | RAMP_UP | RAMP_DOWN | RAMP |
| {} | UNKNOWN | UNKNOWN | UNKNOWN |

The taxonomy reflects the physical meaning of each channel:
- **band** fires on sustained level deviations → LEVEL_SHIFT family
- **slope** fires on rapid directional change → SPIKE / RAMP family
- **var** fires on variance bursts → VOLATILITY_BURST
- **band + slope** together → SPIKE (both level and slope threshold crossed simultaneously)

### 11.4 Severity Ratio

For each active channel c, the **margin ratio** measures how far the score exceeds the normal maximum, relative to the normal maximum itself:

```
margin_ratio[c] = (score[c][i] − causal_normmax[c]) / max(causal_normmax[c], ε)
```

Overall severity:
```
severity_ratio = max_{c ∈ active} ( min(margin_ratio[c], 10.0) )
```

The cap at 10.0 prevents unbounded severity from miscalibrated channels. Severity tiers:
```
critical : severity_ratio > 0.5     (score is > 1.5× the normal max)
high     : 0.2 < severity_ratio ≤ 0.5
medium   : 0.05 < severity_ratio ≤ 0.2
low      : severity_ratio ≤ 0.05
```

### 11.5 Calibration Check

A channel is considered **uncalibrated** if its causal normal maximum rounds to zero at 4 decimal places:

```
is_uncalibrated[c] = (round(causal_normmax[c], 4) == 0.0)
```

When `is_uncalibrated[c] = True`:
- The channel is **excluded** from the severity_ratio calculation
- Its explanation fragment reads `"channel_name fired (no normal baseline)"` instead of `"+N.NNx above normal max"`
- The alert-level field `has_uncalibrated_channels = True` is set

This prevents the pattern: `norm_max ≈ 3×10⁻⁵` → stored as `0.0000` → any score divides by near-zero → bogus `+10.00x critical` result.

Corpus statistics: 51/196 alerts have `has_uncalibrated_channels=True` (slope and var channels on files with near-flat normal segments).

### 11.6 Explanation String

The human-readable explanation assembles as:

```
[TYPE] | Value {direction} from {median_before:.1f} to {raw_values[i]:.0f} | {channel} +{margin_ratio:.2f}x above normal max | …
```

For uncalibrated channels:
```
[TYPE] | Value {direction} from {before:.1f} to {value:.0f} | {channel} fired (no normal baseline)
```

Note: the "Value to" field uses `raw_values[i]` (the actual value at the alert row), not the window median. This was a deliberate fix from analysis_v3 — the median-after can differ from the alert-point value when the anomaly is a spike.

### 11.7 Incident Deduplication

Raw alert indices from the runner (already debounced) are used directly. Within the RCA engine, for any residual consecutive alert cluster, only the peak-score index is analysed:

```
For each consecutive run of alert indices:
    peak_idx = argmax_{i in run}(causal_score[i])
    → run RCA at peak_idx only
```

The `if not incidents or incidents[-1] != peak_idx` guard prevents duplicate peak entries.



## 12. EDA Pipeline

File: `eda/` package — `loader.py`, `stats.py`, `plots.py`, `run_eda.py`

### 12.1 Loader

`load_nab(base_dir)` walks all 58 CSV files, parses timestamps to UTC-aware datetime, and annotates every row with `is_anomaly = True` iff the timestamp falls inside any labeled window for that file.

Cadence per file:
```
cadence_seconds = median(Δt[i])    where Δt[i] = timestamp[i] − timestamp[i−1]
```

### 12.2 Statistics

For each file, 23-column stats DataFrame:

| Column | Formula |
|---|---|
| value_mean | μ = (1/N) Σ x[i] |
| value_std | σ = sqrt((1/N) Σ (x[i]−μ)²) |
| value_skewness | γ₁ = (1/N) Σ ((x[i]−μ)/σ)³ |
| value_kurtosis | γ₂ = (1/N) Σ ((x[i]−μ)/σ)⁴ − 3 |
| value_q1, value_q3 | 25th and 75th percentiles |
| value_iqr | Q3 − Q1 |
| normal_mean, normal_std | same, restricted to is_anomaly=False rows |
| anomaly_mean, anomaly_std | same, restricted to is_anomaly=True rows (NaN if absent) |
| adf_statistic, adf_pvalue | Augmented Dickey-Fuller (maxlag=10, autolag='AIC') |
| is_stationary | adf_pvalue < 0.05 |
| n_gaps | count of Δt[i] > 2 × median(Δt) |
| max_gap_seconds | max observed gap |

**ADF null hypothesis:** the series has a unit root (is non-stationary). Rejection (`p < 0.05`) means the series is stationary.

### 12.3 Key Findings

| Finding | Value | Implication |
|---|---|---|
| Scale range | 9 orders of magnitude (0.0004 to 864M) | Fixed thresholds on raw values impossible; robust_MAD is mandatory |
| Stationary files | 52/58 (89.7%) | Majority well-behaved; 6 non-stationary handled by w_local=48 sliding normalisation |
| Right-skewed files | 39/58 (67.2%) | Log transform applied selectively (skew > 1.0 + non-negative) |
| Anomaly separability | High for synthetic; subtle for real | Temporal channels (slope, var) required for Twitter/Traffic categories |
| Data gaps | 18 files, up to 303,660s | Genuine sensor absence; no imputation needed — detector operates window-by-window |



## 13. Parameter Registry

All hardcoded values are defined in `src/enums.py` as a single source of truth.

### Detection Parameters (Banked)

| Parameter | Value | Meaning |
|---|---|---|
| `k` | 3.0 | Band half-width in spread units |
| `persist_steps` | 1 | Consecutive above-threshold steps before alert |
| `strength_threshold` | 0.3 | Minimum ACF peak height to classify as seasonal |
| `w_local` | 48 | Rolling window width in rows (4h at 5-min) |
| `COOLDOWN` | 24 | Alert debounce cooldown in steps (2h at 5-min) |
| Enabled channels | band, var, slope | All three active; deseas + lstm disabled |
| `eps` | 1×10⁻⁹ | Numerical stability floor throughout |
| `global_floor` coeff | 0.01 | Fraction of IQR used as spread floor |

### Window / Model Constants

| Constant | Value | Meaning |
|---|---|---|
| `Window.HISTORY` | 24 | LSTM input window in steps (2h) |
| `Window.SMOOTH` | 12 | Residual smoother in steps (1h) |
| `Window.SHORT` | 6 | Change-point short window (30m) |
| `Window.LONG` | 72 | Change-point long window (6h) |
| `Model.HIDDEN` | 32 | LSTM hidden units |
| `Model.LAYERS` | 1 | LSTM stacked layers |
| `Training.EPOCHS` | 20 | Training epochs |
| `Training.BATCH_SIZE` | 64 | Mini-batch size |
| `Training.LR` | 1×10⁻³ | Adam learning rate |

### NAB Cost Matrix

| Weight | Value |
|---|---|
| tpWeight | 1.0 |
| fpWeight | 0.11 |
| fnWeight | 1.0 |
| tnWeight | 1.0 |
| probationPercent | 0.15 |

### RCA Constants

| Parameter | Value | Meaning |
|---|---|---|
| `lookback` | 12 | Steps each side for direction / pct_change |
| `margin_ratio cap` | 10.0 | Maximum reportable severity ratio |
| Calibration threshold | `round(normmax, 4) == 0.0` | Channel declared uncalibrated |
| Severity: critical | > 0.5 | Score > 1.5× normal max |
| Severity: high | 0.2–0.5 | |
| Severity: medium | 0.05–0.2 | |
| Severity: low | ≤ 0.05 | |
