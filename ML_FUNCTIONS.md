# ML Functions Reference — Anomaly Detector

**Version:** 2.0.0 | **NAB Score:** Standard 82.01 / Low-FP 78.58 / Low-FN 84.56


## Loss Functions

| Component | Loss | Formula | Location |
|---|---|---|---|
| **LSTM Forecaster** | MSE | `(1/B) Σ (ŷ_b − y_b)²` | `src/training.py:27` via `nn.MSELoss()` |

The LSTM is the only gradient-trained model in the system. All other components are statistical and have no learned loss.


## Activation Functions

These are not `nn.Activation` layers — they are mathematical transforms applied to intermediate scores.

| Component | Function | Formula | Range | Location |
|---|---|---|---|---|
| **Band score** | Exponential CDF | `1 − exp(−excursion)` | `[0, 1)` | `detector/bandwidth.py` |
| **Var score** | Exponential CDF | `1 − exp(−excursion)` | `[0, 1)` | `detector/pipeline.py` |
| **Slope score** | Exponential CDF | `1 − exp(−excursion)` | `[0, 1)` | `detector/pipeline.py` |
| **LSTM score** | Exponential CDF | `1 − exp(−r_ctx)` | `[0, 1)` | `detector/pipeline.py` |
| **NAB position weight** | Sigmoid | `sigmoid(−5 × Δt / w)` | `(0, 1)` | `detector/pipeline.py` |

### Why `1 − exp(−x)` instead of `tanh` / `sigmoid`

- **Exactly zero** inside the normal band: `excursion = 0 → score = 0` — no false signal leakage
- **Bounded at 1** asymptotically — prevents score explosion on extreme outliers
- **Monotone and smooth** — the NAB threshold sweep works correctly over the full range
- Behaviorally: `excursion = 1` → `score ≈ 0.632`; `excursion = 3` → `score ≈ 0.950`

### Internal LSTM Gate Activations (PyTorch built-in, not configured)

The `nn.LSTM` cell uses these internally:
- **`tanh`** — on the cell state update
- **`sigmoid`** — on the forget, input, and output gates

These are PyTorch defaults and are not exposed as configurable parameters in this project.


## Scoring / Statistical Functions

### Robust MAD (Core A)

```
centre[i]  = median(ã[context])
MAD        = median(|ã[j] − centre[i]|)
σ̂_MAD      = MAD × 1.4826              ← consistency factor for Gaussian
spread[i]  = max(σ̂_MAD, P₉₅−P₅₀, global_floor, ε)

excursion  = max(0, |ã[i] − centre[i]| − k × spread[i]) / (spread[i] + ε)
score_A    = 1 − exp(−excursion)
```

The `1.4826` factor makes MAD a consistent estimator of σ under a Gaussian assumption (`E[MAD] = σ / 1.4826`).

### Gaussian KDE (Core B)

```
Scott's bandwidth:  h = n^(−1/5) × σ̂

KDE_p = gaussian_kde(ã[normal_points], bw_method="scott")

nll[i]     = −log(max(KDE_p(ã[i]), ε))          ← negative log-likelihood
nll_normal = −log(max(KDE_p(ã[normal]), ε))

score_B[i] = (nll[i] − min(nll_normal)) / (nll_range + ε)   ∈ [0, 1]
```

`score_B = 0` → point is at the mode of the normal distribution.  
`score_B = 1` → point is at the tail extreme seen in normal data.

### Core Self-Selection

```
sep_A = max(score_A) − P₉₉(score_A)
sep_B = max(score_B) − P₉₉(score_B)

chosen = "KDE"        if sep_B > 1.05 × sep_A
       = "robust_MAD" otherwise
```

In the NAB corpus: 34/58 files (59%) use KDE and 24/58 (41%) use robust_MAD — KDE is the majority mode. (Verified by corpus audit analysis_v4, 2026-05-31.)

### Autocorrelation Function (ACF)

```
r[τ] = Σ (detrended[t] − ā)(detrended[t+τ] − ā)
       ──────────────────────────────────────────
              Σ (detrended[t] − ā)²
```

Implemented via `np.correlate(a, a, mode="full")` normalized at zero-lag so `r[0] = 1.0`.  
Used in the seasonality engine to detect period length.

### FFT Period Cross-Check

```
F[k]       = FFT(detrended − mean)
k*         = argmax_{k≥1} |F[k]|
period_fft = round(N / k*)
```

Overrides the ACF estimate when the two disagree by more than `max(3, 0.2 × period_acf)`.

### Max-Pool Score Fusion

```
causal_score[i] = max_{c ∈ {band, var, slope}} ( normalized[c][i] )
```

No learned weights — one strongly anomalous channel is sufficient to raise the combined score.

### Causal Normalization

```
causal_normmax[c] = max(score[c][normal_prefix])

margin[c][i]      = max(0, score[c][i] − causal_normmax[c])
denom[c]          = max(1 − causal_normmax[c], 0.1)

normalized[c][i]  = margin[c][i] / denom[c]
```

Uses only the **prefix before the first anomaly** — no future information leaks into the score.


## Optimizer

| Component | Optimizer | Learning Rate | Epochs | Batch Size |
|---|---|---|---|---|
| LSTM Forecaster | **Adam** | `1×10⁻³` | 20 (full) / 5 (online refit) | 64 |

Defined in `src/enums.py:Training` and `src/training.py:26`.


## LSTM Architecture (code-complete; flag-disabled in v2.0)

```
Input:  X ∈ ℝ^(batch, 24, 1)        H = 24 steps (2h at 5-min cadence)

LSTM:   input_size  = 1
        hidden_size = 32
        num_layers  = 1
        batch_first = True

Head:   Linear(32 → 1)              applied to h_T (final hidden state only)

Output: ŷ ∈ ℝ^(batch, 1)           one-step-ahead forecast
```

Defined in `src/model.py` and `src/enums.py:Model`.

### Training Data Construction

Only normal-portion windows are used — anomaly-overlapping windows are excluded:

```
z[i]  = (ã[i] − μ_norm) / σ_norm     (Z-normalization on normal rows only)
X[i]  = z[i : i+24]   ∈ ℝ^(24, 1)
y[i]  = z[i+24]        ∈ ℝ
```

### Residual Scoring

```
r[i]          = |ẑ[i] − z[i]|                 (absolute forecast error)
res_spread[i] = max(MAD_r, q_r, floor_r, ε)   (local robust spread, window=48)
r_ctx[i]      = r[i] / res_spread[i]
lstm_score[i] = 1 − exp(−r_ctx[i])
```


## NAB Scoring Function

### Position-Weighted TP Score

```
position_weight = sigmoid(−5 × (t_alert − t_start_w) / window_width_w)
```

Rewards **early** detection (alert near window start → weight ≈ 1.0); penalizes late detection (alert near window end → weight ≈ 0).

### Cost Matrix

| Label | Weight | Meaning |
|---|---|---|
| TP | 1.0 | Alert inside anomaly window |
| FP | 0.11 | Alert outside any window |
| FN | 1.0 | Missed window |
| TN | 1.0 | No alert, no anomaly |

### Normalized Score

```
NAB_std = 100 × (S_det − S_null) / (S_perfect − S_null)
```


## Parameter Registry (ML-Relevant)

| Parameter | Value | Meaning |
|---|---|---|
| `k` | 3.0 | Band half-width in spread units |
| `MAD_CONSTANT` | 1.4826 | Gaussian consistency factor for MAD |
| `GLOBAL_FLOOR_COEFF` | 0.01 | Fraction of IQR used as minimum spread floor |
| `KDE_PDF_FLOOR` | `1×10⁻¹²` | Minimum KDE pdf before `log()` (avoids `log(0)`) |
| `CORE_SEP_MULTIPLIER` | 1.05 | KDE must beat MAD separability by this factor |
| `DENOM_FLOOR` | 0.1 | Minimum renormalization denominator (avoids ÷0) |
| `eps` | `1×10⁻⁹` | Numerical stability floor throughout |
| `SKEW_THRESHOLD` | 1.0 | Skewness above which `log1p` transform is applied |
| `Training.LR` | `1×10⁻³` | Adam learning rate |
| `Training.EPOCHS` | 20 | Full training epochs |
| `Training.BATCH_SIZE` | 64 | Mini-batch size |
| `Model.HIDDEN` | 32 | LSTM hidden units |
| `Model.LAYERS` | 1 | LSTM stacked layers |
| `Window.HISTORY` | 24 | LSTM input window (2h at 5-min) |
