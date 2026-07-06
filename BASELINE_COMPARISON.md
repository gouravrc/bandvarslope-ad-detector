# Baseline Comparison: SpacecraftLSTME vs Our Detector

**Paper:** Attention-Based LSTM-VAE with Multi-Scale Residual Analysis (BuildSEC 2025, DOI 10.1109/BuildSEC68439.2025.00013)
**Paper score:** F1 0.81 / Recall 0.81 / Precision 0.80 / FPR 0.19 (NASA spacecraft, 5-fold CV)



## Table of Contents

1. [Principle Comparison](#1-principle-comparison)
2. [Architecture Flow](#2-architecture-flow)
3. [Model Architecture](#3-model-architecture)
4. [Loss Functions](#4-loss-functions)
5. [Anomaly Scoring and Thresholding](#5-anomaly-scoring-and-thresholding)
6. [ML Functions and Normalization](#6-ml-functions-and-normalization)
7. [Evaluation Protocol](#7-evaluation-protocol)
8. [Drift and Operational Robustness](#8-drift-and-operational-robustness)
9. [Results Comparison](#9-results-comparison)
10. [Head-to-Head Assessment](#10-head-to-head-assessment)
11. [Actionable Takeaways](#11-actionable-takeaways)



## 1. Principle Comparison

These two systems share the same surface goal — detect anomalies in time series using only normal training data — but make opposite foundational choices at every level. There are five principle dimensions.

### 1.1 Detection Paradigm — Reconstruction vs Excursion

| | SpacecraftLSTME | Our Detector |
|---|---|---|
| Core idea | Train a model to reconstruct normal windows. Anomaly = reconstruction failure. | Estimate the normal statistical envelope. Anomaly = value exceeds the envelope. |
| What fires | `‖x − x̂‖₁` is too large | `max(0, |ã − centre| − k·spread) / spread` is too large |
| Blind spot | Anything the model reconstructs well despite being anomalous (slow drift it adapts to) | Anything that stays inside the value band (timing drift — now patched by period_drift channel) |

The reconstruction paradigm requires the learned model to generalize to unseen anomalies by failing to reconstruct them. The excursion paradigm requires only that the anomaly value leaves the normal band — no generalization required.

### 1.2 Model Complexity — Deep Generative vs Statistical

| | SpacecraftLSTME | Our Detector |
|---|---|---|
| Core model | 2-layer LSTM encoder + attention + VAE latent space + 2-layer LSTM decoder | Rolling median, MAD, and KDE — no gradient training for active channels |
| Gradient training | Required. 150 epochs, Adam, L1+KL loss, 5-fold CV | Not required for production channels. LSTM code-complete but disabled. |
| Parameters | ~100k–500k (H=128, Z=16, attention weights, latent projections) | Zero learned parameters (band/var/slope/period_drift); 32-hidden LSTM if enabled |
| Failure mode | Model must not overfit normal noise or underfit signal structure | Statistics must have enough normal prefix to estimate centre and spread |

The paper's complexity is load-bearing: attention pooling and the VAE latent space are what allow detection of contextual anomalies. Our complexity is load-bearing differently: KDE self-selection and phase-bucketed context handle 9 orders of magnitude of scale range without any training.

### 1.3 Thresholding Strategy — Dual Fixed+Adaptive vs Causal Normalization

| | SpacecraftLSTME | Our Detector |
|---|---|---|
| Global threshold | `median + k · 1.4826 · MAD` on reconstruction errors | Not used — replaced by causal normalization |
| Local threshold | `μ[window] + z · σ[window]` on local error window | Rolling `w_local=48` centre and spread re-estimated per point |
| Decision logic | OR of two thresholds | Max-pool across channels, single causal threshold |
| Causality | Not addressed — thresholds can use future data | Strictly causal — `causal_normmax` uses prefix only; streaming re-derives incrementally |

The paper's dual threshold is a post-hoc correction on a non-causal score. Our causal normalization is baked into the detection architecture — the threshold cannot see future data by construction.

### 1.4 Evaluation Protocol — F1/FPR vs NAB Score

| | SpacecraftLSTME | Our Detector |
|---|---|---|
| Metric | Recall, Precision, F1, FPR | NAB Standard / Low-FP / Low-FN (position-weighted) |
| What it rewards | Binary correct/incorrect per timestep | Early detection within the anomaly window (sigmoid position weight) |
| False positive cost | Equal weight as false negatives in F1 | FP = 0.11, FN = 1.0 — asymmetric, reflects SRE cost |
| Threshold selection | Fixed operating point | Sweep over all thresholds; report best |
| Data split | 5-fold cross-validation on 82 signals | Fixed train/test file split (35 multi-window / 23 single-window files) |

These metrics are not directly comparable. F1=0.81 and NAB=82.01 measure different things. F1 penalizes every false positive equally; NAB rewards alerting early inside a window and charges only 0.11 per false alarm.

### 1.5 Deployment and Operational Model — Batch Offline vs Streaming Causal

| | SpacecraftLSTME | Our Detector |
|---|---|---|
| Inference mode | Batch — requires full window L=100 before scoring | Point-by-point streaming — scores every new point as it arrives |
| Latency | Minimum L=100 steps before first score | Scores at every timestep after warm-up |
| Ground truth dependency | Labels used for 5-fold CV threshold calibration | Labels used only for NAB scoring; never for threshold calibration |
| Drift handling | Not addressed in the paper | Empirically tested: concept drift, timing drift, noise shift, prefix collapse |
| Explainability | None — reconstruction error is a black-box scalar | Full RCA engine: anomaly type taxonomy, direction, severity, channel attribution |



## 2. Architecture Flow

### SpacecraftLSTME

```
Raw input (multivariate telemetry, L=100 windows)
  └─ MAD normalize: x̃(t) = (x(t) − median) / (1.4826 · MAD)
  └─ Overlapping windows: length L=100, stride=1
  └─ LSTM encoder × 2 (H=128)
       └─ Additive attention:
            eₜ = vᵀ tanh(W hₜ)
            αₜ = softmax(e)
            c  = Σ αₜ hₜ
  └─ Gaussian projection:
            μ = Wμ c,    log σ² = Wσ c
  └─ Reparameterize: z = μ + σ ⊙ ε,   ε ~ N(0, 1)
  └─ LSTM decoder × 2 (autoregressive):
            h₀ = Wz z + bz
            hₜ = LSTM(x̂ₜ₋₁, hₜ₋₁, cₜ₋₁)
            x̂ₖ = Wₒ hₖ + bₒ
  └─ Anomaly score: eᵥ = (1/L) Σ |xₜ − x̂ₜ|      (per-window MAE)
  └─ EWMA smooth:  yₜ = α · eₜ + (1 − α) · yₜ₋₁
  └─ Global threshold (MAD-based)  OR  Local adaptive threshold  →  alert
```

### Our Detector (Iteration 3)

```
Raw input (univariate time series, timestamped)
  └─ STAGE 1: infer_cadence (mode of Δt)
              normal mask from label windows
              log(x+1) if skew > 1.0 and x ≥ 0
  └─ STAGE 2: detect_seasonality
                detrend → ACF → find_peaks → FFT cross-check
                seasonal=True iff strength ≥ 0.3
  └─ STAGE 3: BandwidthEngine.fit
                Core A — robust_MAD (phase-bucketed if seasonal, rolling w=48 if not)
                Core B — Gaussian KDE (Scott bandwidth)
                self-select: use KDE iff sep_B > 1.05 × sep_A
  └─ STAGE 4: Multi-channel scoring
                band:          1 − exp(−max(0, |ã − centre| − k·spread) / spread)
                var:           excursion of rolling variance (window=6)
                slope:         excursion of rolling |Δã| (window=6)
                period_drift:  1 − ACF[prefix_period] in strided 2-period rolling window
                (deseas, lstm: code-complete, disabled)
  └─ STAGE 6: Causal normalization
                causal_normmax[c] = max(score[c][prefix][non_anom])
                margin[c][i]      = max(0, score[c][i] − causal_normmax[c])
                normalized[c][i]  = margin / max(1 − causal_normmax, 0.1)
                causal_score[i]   = max_c(normalized[c][i])
  └─ STAGE 7: persist_steps=1  +  COOLDOWN=24  →  one alert per incident
  └─ STAGE 8: NAB Sweeper (official scorer)  →  82.01 / 78.58 / 84.56
  └─ STAGE 9: RCA engine
                direction from 6-step median before/after
                active channels → taxonomy → severity ratio → explanation
```



## 3. Model Architecture

| Dimension | SpacecraftLSTME | Our Detector |
|---|---|---|
| Paradigm | Generative — LSTM-VAE, reconstruction-based | Discriminative — multi-channel excursion scoring |
| LSTM role | Primary anomaly scorer (reconstruction error = score) | One of 5 channels; disabled in production |
| Latent space | Gaussian (μ, σ²), reparameterization trick | None |
| Attention | Additive attention pooling over all hidden states | Final hidden state only — `out[:, -1]` |
| Decoder | Autoregressive LSTM reconstruction | None — next-step forecaster, not reconstructor |
| Seasonality | Not handled | FFT/ACF → period detection → phase-bucketed BandwidthEngine |
| Period drift | Not handled | ACF at reference lag, strided rolling window (iter6, new) |
| Per-file adaptation | No — single global model on full corpus | Yes — each file fits its own band/KDE statistics |
| Training split | 5-fold CV on full dataset, 150 epochs | Normal prefix only (semi-supervised); global params tuned on 35 train files |
| Score smoothing | EWMA: `yₜ = α·eₜ + (1-α)·yₜ₋₁` | Persist + debounce + cooldown (post-threshold) |
| Deployment mode | Retrospective MAD threshold on full test set | Causal prefix-only normmax — genuinely deployable at inference time |
| Benchmark | NASA spacecraft (SMAP + MSL), 82 signals, 2 satellites | NAB corpus, 58 files, 7 real-world domains |



## 4. Loss Functions

| | SpacecraftLSTME | Our Detector |
|---|---|---|
| Formula | `L = ‖x − x̂‖₁ + β · DKL(q(z\|x) ‖ p(z))` | `MSELoss()` — `(1/B) Σ (ŷ − y)²` |
| Reconstruction target | Full window sequence x̂ (autoregressive) | Next single step y (one-step-ahead forecast) |
| Regularization term | KL divergence: `−½ Σⱼ (1 + log σ²ⱼ − μ²ⱼ − σ²ⱼ)` | None |
| Norm | L1 — robust to outliers | L2 — sensitive to outliers |
| Latent objective | ELBO (Evidence Lower BOund) | N/A |
| Code location | N/A (paper) | `src/training.py` — `nn.MSELoss()` |

**Critical implication:** L1 penalizes large reconstruction errors linearly; MSE penalizes quadratically. On bursty series (Twitter volume, AWS CPU spikes), L1 training produces more stable reconstruction errors and reduces the LSTM channel's tendency to over-fit large normal training spikes. If the LSTM channel is re-enabled, swapping to L1 is the highest-leverage single change.

**KL term:** The KL regularization forces the VAE encoder toward a compact, smooth latent space. Unusual inputs that fall off the learned manifold produce large reconstruction error without any explicit threshold tuning. Our detector achieves calibration through `causal_normmax` instead — a purely statistical mechanism that requires no training.



## 5. Anomaly Scoring and Thresholding

### Anomaly Scoring

| | SpacecraftLSTME | Our Detector |
|---|---|---|
| Raw score | `eᵥ = (1/L) Σ |xₜ − x̂ₜ|` — per-window MAE | Per-channel: `1 − exp(−excursion)` ∈ [0, 1) |
| Score smoothing | EWMA at score level before threshold | None at score level — persist+debounce is post-threshold |
| Score normalization | None beyond threshold comparison | `margin / max(1 − causal_normmax, 0.1)` per channel |
| Multi-channel fusion | N/A — single reconstruction error | Element-wise max across active channels |
| Bound | Unbounded (MAE can exceed threshold by any amount) | Bounded in [0, 1) by `1 − exp` transform; after renorm can exceed 1 |

### Thresholding

| | SpacecraftLSTME | Our Detector |
|---|---|---|
| Global threshold | `median + k · 1.4826 · MAD` on anomaly scores | `max(channel_score[normal_prefix]) × (1 + 1e-3)` per channel |
| Local/adaptive threshold | `μ[window] + z · σ[window]` sliding window | Rolling `w_local=48` centre+spread re-estimated at each point |
| Decision logic | OR: flag if score > global OR score > local | OR across channels after per-channel causal threshold |
| FA guarantee | MAD-based — no hard guarantee | By construction: retrospective FA=0 at training threshold |
| Causal / deployable | No — global threshold uses full-series stats | Yes — `_causal_normmax` uses only prefix before first anomaly window |
| Streaming path | Not addressed | `StreamingDetector` — warm-up baseline, incremental scoring per point |



## 6. ML Functions and Normalization

### Normalization

| | SpacecraftLSTME | Our Detector |
|---|---|---|
| Method | Global MAD: `x̃(t) = (x(t) − median) / (1.4826 · MAD)` | Per-file z-score on normal prefix + conditional `log(x+1)` |
| Scope | Full series, single pass | Normal prefix only — semi-supervised, anomaly-contamination-free |
| Robustness to outliers | High — MAD is outlier-resistant | Moderate — σ inflated if normal prefix has noise |
| Log transform | None | Applied when skew > 1.0 and min(x) ≥ 0 |
| Scale handling | Single scale per channel | KDE self-selection handles multimodal and heteroscedastic series |

### Activation Functions

| Component | SpacecraftLSTME | Our Detector |
|---|---|---|
| LSTM gates | tanh (cell state), sigmoid (gates) — PyTorch defaults | tanh (cell state), sigmoid (gates) — same |
| Encoder attention | tanh in alignment score computation | N/A |
| Anomaly score | None — raw MAE | `1 − exp(−excursion)` — bounded, exactly zero inside normal band |
| NAB position weight | N/A | `sigmoid(−5 × Δt / window_width)` — early detection reward |

### Why `1 − exp(−x)` instead of linear or sigmoid

- **Exactly zero** inside the normal band: excursion=0 → score=0 (no false signal leakage)
- **Bounded at 1** asymptotically — prevents score explosion on extreme outliers
- **Monotone and smooth** — the NAB threshold sweep works correctly over the full range
- At excursion=1: score ≈ 0.632; at excursion=3: score ≈ 0.950

### Optimizer and Training

| Parameter | SpacecraftLSTME | Our Detector |
|---|---|---|
| Optimizer | Adam | Adam |
| Learning rate | 1×10⁻³ | 1×10⁻³ |
| Epochs | 150 (full); 5-fold CV | 20 (full); 5 (online refit, disabled) |
| Batch size | 64 | 64 |
| Dropout | 0.2 | None |
| Window length | L=100 (fixed) | H=24 (2h at 5-min cadence) |
| Latent dim | Z=16 | N/A |
| Hidden dim | H=128 | 32 |
| Cross-validation | 5-fold | 35/23 train/test file split |



## 7. Evaluation Protocol

### Dataset Scope

| | SpacecraftLSTME | Our Detector |
|---|---|---|
| Dataset | NASA SMAP + MSL spacecraft telemetry | NAB corpus: cloud, traffic, social, exchange, network, artificial |
| Files / signals | 82 univariate channels (2 satellites) | 58 time series (7 real-world domains) |
| Anomaly types | Point (abrupt spikes), contextual (gradual degradation) | Level shifts, spikes, drops, ramps, volatility bursts, timing drift |
| Cadence | Unspecified | 5 to 60 minutes per point, inferred per file |
| Domain homogeneity | High — all spacecraft sensors | Low — 9 orders of magnitude scale range |

### Metric Definitions

**SpacecraftLSTME:**
```
Recall    = TP / (TP + FN)
FPR       = FP / (FP + TN)
Precision = TP / (TP + FP)
F1        = 2 × Precision × Recall / (Precision + Recall)
```

**Our Detector — NAB:**
```
position_weight = sigmoid(−5 × (t_alert − t_start_w) / window_width_w)
TP contribution = tpWeight × position_weight    (rewards early detection)
FP contribution = −fpWeight = −0.11             (asymmetric: FP costs less than FN)
FN contribution = −fnWeight = −1.0

NAB_std = 100 × (S_det − S_null) / (S_perfect − S_null)
```

NAB's position weighting means an alert 10 minutes into a window scores higher than one 50 minutes in. F1 has no such concept — every correct detection is worth the same regardless of timing.



## 8. Drift and Operational Robustness

This is the most significant comparison dimension. The paper does not address drift at all. We have empirically tested four drift types.

| Drift Type | SpacecraftLSTME | Our Detector | Evidence |
|---|---|---|---|
| Concept drift (permanent level shift) | Not addressed | Handled — settles in ~48 steps, subsequent anomalies fully detectable at 0.998 | Test 3, MODEL_DRIFT.md |
| Gradual in-range timing / phase drift | Not addressed | Previously a confirmed miss (score=0.000); now detected via period_drift channel (score=1.0) | Test 1 + iter6 test_period_drift.py |
| Noise distribution shift (SNR=0.8) | Not addressed | Handled via KDE auto-switch — detected spike even below noise amplitude | Test 4a, MODEL_DRIFT.md |
| Prefix calibration collapse (short prefix) | Not addressed | Known limitation — requires ≥ 1 full period of clean normal data | Test 2, MODEL_DRIFT.md |
| ML model staleness | Static weights would stale over time (no mitigation described) | Not applicable for active channels (no weights); LSTM has online refit path (built, not activated) | Section 7, MODEL_DRIFT.md |

### The Gradual Timing Drift Gap — Closed in Iteration 3

The paper's model would likely miss gradual in-range timing drift for the same reason our original detector did: the reconstruction model adapts to the gradually shifting pattern if trained on sufficient data, just as our rolling window tracks the drifting phase. Neither a reconstruction error nor a value excursion fires when the pattern shape is preserved and only its timing shifts.

Our Iteration 3 period_drift channel addresses this directly:

```
compute_period_drift_signal(values, prefix_period):
    for each strided position i:
        seg  = values[i − 2p : i]           # two-period window
        ACF  = dot(seg[:-p], seg[p:]) / norm # ACF at lag = prefix_period
        drop = 1 − ACF                        # 0 when period matches, rising when drifted
    return interpolated drop signal
```

Validation (master/iteration_6/result.json):
- `max_pd_score_prefix  = 0.000` — channel is silent during normal operation
- `max_pd_score_drift   = 1.000` — channel fires cleanly during drift window
- `max_causal_drift_new = 1.000` — combined score 1.0 (was 0.872 from band/var/slope alone)
- All three assertions: PASS



## 9. Results Comparison

| Metric | SpacecraftLSTME Proposed | LSTM-VAE Baseline | Our Detector |
|---|---|---|---|
| Recall / detection rate | **0.81 ± 0.05** | 0.70 ± 0.07 | NAB Low-FN 84.56 (reward-TP profile) |
| Precision | **0.80 ± 0.03** | 0.68 ± 0.05 | NAB Low-FP 78.58 (reward-precision profile) |
| F1 | **0.81 ± 0.04** | 0.69 ± 0.08 | N/A — NAB uses position-weighted composite |
| FPR | **0.19 ± 0.04** | 0.28 ± 0.06 | ~0 retrospective; deployable causal FA minimal |
| Standard composite | N/A | N/A | **82.01** (tops NAB leaderboard all 3 profiles) |
| Dataset | 82 signals, 2 satellites | 82 signals, 2 satellites | 58 files, 7 domains |
| Evaluation | 5-fold CV | 5-fold CV | Official NAB scorer + 5-seed median |
| Verified by | Paper authors | Paper authors | Official scorer + in-house harness (Δ < 1e-14) |

**Direct numeric comparison is not meaningful across datasets.** NAB 82.01 is corpus-normalized and time-to-detect weighted; the paper's F1 is point-precision/recall on spacecraft telemetry. Both are strong results in their respective domains. The comparison is valid along structural and methodological axes, not as a global ranking.



## 10. Head-to-Head Assessment

### Where SpacecraftLSTME has structural advantages

| Advantage | Why it matters | Adoption path |
|---|---|---|
| L1 reconstruction loss | Penalizes outliers linearly not quadratically — more stable on bursty series | Swap `nn.MSELoss()` → `nn.L1Loss()` in `src/training.py` |
| Additive attention pooling | Captures mid-window anomaly context; final-state model misses it | Add attention layer to `src/model.py` over `out` instead of `out[:, -1]` |
| EWMA score smoothing | Denoises brief noise spikes before threshold | Apply EWMA to `causal_score` before the `>= COMBINED_THRESHOLD` check in `simulator/streaming.py` |
| VAE KL regularization | Implicit uncertainty calibration; no threshold tuning for latent space | Requires full model rewrite — high cost, lower priority than L1/attention |
| 5-fold CV with variance reporting | Honest evaluation — reports mean ± std, not just point estimate | Our 5-seed corpus median serves a similar purpose |
| L=100 window length | Captures longer temporal context than our H=24 | Increasing window length is a tunable parameter — tradeoff is training cost |

### Where Our Detector has structural advantages

| Advantage | Why it matters | SpacecraftLSTME gap |
|---|---|---|
| Multi-channel coverage | band catches level shifts, var catches volatility, slope catches ramps, period_drift catches timing drift — single reconstruction score misses all four independently | One reconstruction error score only |
| Seasonality engine | 18/58 NAB files are periodic; phase-aware band is essential for files like real AWS with daily cycles | No seasonality handling |
| BandwidthEngine KDE self-selection | Handles multimodal and heavy-tailed normal distributions per file | MAD normalization assumes unimodal |
| Causal threshold | Deployable at inference time — threshold set from prefix, never uses future data | Retrospective MAD threshold requires full-series statistics |
| Per-file adaptation | No cross-contamination across heterogeneous datasets | Single global model trained on all channels together |
| Period drift detection | Detects gradual in-range timing drift (iter6) — a category missed by reconstruction models | Not addressed |
| RCA engine | Structured anomaly taxonomy, direction, severity, channel attribution per alert | No explainability — black-box reconstruction error |
| Broad benchmark validation | 7 real-world domains, officially scored on NAB leaderboard | 2-satellite homogeneous dataset |
| Zero gradient training requirement | Active channels (band/var/slope/period_drift) require no training data beyond the normal prefix | Requires 150 epochs of gradient training |
| Streaming path | `StreamingDetector` scores each incoming point incrementally with frozen warm-up baseline | No streaming path described |



## 11. Actionable Takeaways

Three targeted upgrades from SpacecraftLSTME that map directly onto our architecture with high expected impact and low implementation cost, relevant if the LSTM channel is re-enabled in a future iteration.

### Priority 1 — L1 Loss in `train_forecaster`

**File:** `src/training.py`
**Change:** `nn.MSELoss()` → `nn.L1Loss()`
**Expected gain:** More robust LSTM channel scores on bursty series (Twitter volume, AWS spikes). Reduces the LSTM channel's tendency to over-fit large normal training spikes. The paper demonstrates this is the most impactful single change over the LSTM-AE baseline.
**Risk:** Low — L1 and MSE are interchangeable here; no architectural changes required.

### Priority 2 — Additive Attention in `LSTMForecaster`

**File:** `src/model.py`
**Change:** Replace `out[:, -1, :]` with attention aggregation over all hidden states:
```python
# current
out, _ = self.lstm(x)
return self.head(out[:, -1, :])

# proposed
out, _ = self.lstm(x)
e = torch.tanh(out @ self.W_att)    # alignment scores
alpha = torch.softmax(e, dim=1)      # attention weights
context = (alpha * out).sum(dim=1)   # weighted context
return self.head(context)
```
**Expected gain:** Richer LSTM channel representation — captures informative timesteps mid-window rather than being dominated by the final state. Most impactful for contextual anomalies (gradual drift, mid-window spikes).
**Risk:** Low — adds ~H parameters; backward compatible with existing training loop.

### Priority 3 — EWMA Smoothing on Combined Score

**File:** `simulator/streaming.py` — `StreamingDetector.update()`
**Change:** Apply exponential smoothing to `causal_score` before the threshold check:
```python
alpha = 0.3
self._smoothed_score = alpha * score + (1 - alpha) * self._smoothed_score
score_for_decision = self._smoothed_score
```
**Expected gain:** Eliminates single-row noise spikes that briefly cross the threshold without being genuine anomalies, reducing spurious alerts without modifying debounce logic.
**Risk:** Low — smoothing is only in the decision path; raw per-channel scores and RCA are unaffected.



*Our detector: Iteration 3, 2026-06-11. SpacecraftLSTME: BuildSEC 2025, DOI 10.1109/BuildSEC68439.2025.00013. Supersedes ARCHITECTURE_BASELINE_COMPARISON.md (2026-06-03, iter4).*
