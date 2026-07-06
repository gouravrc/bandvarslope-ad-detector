# Anomaly Detection in Telemetry Data Using Attention-Based LSTM-VAE and Multi-Scale Residual Analysis

**Authors:** Abhishek Kumar Pandey, Somanath Pradhan (IIT Patna) · Priyanka V, Ravikumar Lagisetty (ISRO, UR Rao Satellite Centre)
**Venue:** 2025 Conference on Building a Secure & Empowered Cyberspace (BuildSEC)


## Overview

This paper proposes an improved deep learning framework for detecting anomalies in spacecraft telemetry signals. The key motivation is that existing LSTM-VAE models suffer from high false positive rates due to noise sensitivity and rigid fixed thresholds. The proposed model addresses both issues through two core contributions:

1. **Attention-based encoder** — richer latent representations via additive attention pooling
2. **Multi-scale thresholding** — combining a global MAD-based threshold with a local adaptive threshold


## Problem Statement

Spacecraft health monitoring relies on telemetry signals from hundreds of onboard sensors. Anomalies in these signals indicate hardware overuse or command execution errors. Key challenges include:

- **Class imbalance** — anomalies are rare events
- **Complex inter-component relationships** — signals are multivariate and heterogeneous
- **Noise sensitivity** — plain LSTM-VAE reconstruction errors are easily perturbed by noise
- **Fixed thresholds** — cannot adapt to small local fluctuations


## Dataset

- **Source:** NASA spacecraft benchmark telemetry dataset (publicly available)
- **Signals:** 82 total — 55 from SMAP (Soil Moisture Active Passive) and 27 from MSL (Mars Science Laboratory)
- **Anomaly types:**
  - *Point anomaly* — abrupt large deviation, sudden sensor glitch
  - *Contextual anomaly* — subtle deviation identifiable only in context, indicating hardware degradation


## Methodology

### 1. Preprocessing

| Step | Detail |
|------|--------|
| Normalisation | Median Absolute Deviation (MAD) — robust to outliers |
| Windowing | Overlapping windows, length L=100, stride s=1 |
| Training data | Normal (anomaly-free) signals only |

**MAD formula:**

```
x̃(t) = (x(t) − median(X)) / (1.4826 · MAD(X))
where MAD(X) = median(|X − median(X)|)
```

The factor 1.4826 scales MAD to be a consistent estimator of standard deviation under normality.


### 2. Model Architecture

#### Encoder with Attention Pooling

Two stacked LSTMs extract hidden representations at every timestep:

```
hₜ = LSTM(xₜ, hₜ₋₁, cₜ₋₁)
```

Instead of using only the final hidden state hL (as in plain LSTM-VAE), **additive attention pooling** aggregates all hidden states:

```
eₜ = vᵀ tanh(Whₜ)          # alignment score
αₜ = exp(eₜ) / Σ exp(eⱼ)   # normalised attention weight
c  = Σ αₜ hₜ                # context vector
```

This allows the encoder to focus on the most informative timesteps, improving detection of small spikes.

#### Latent Variable Representation

The context vector is projected to a Gaussian latent distribution:

```
μ = Wμ c,    log σ² = Wσ c
z = μ + σ ⊙ ε,   ε ~ N(0, 1)   # reparameterisation trick
```

#### Decoder

Two stacked LSTMs reconstruct the input sequence autoregressively:

```
h₀ = Wz z + bz                       # initialise from latent vector
hₜ, cₜ = LSTM(x̂ₜ₋₁, hₜ₋₁, cₜ₋₁)    # autoregressive decoding
x̂ₖ = Wₒ hₖ + bₒ                      # linear projection to output
```


### 3. Loss Function

```
L = ‖x − x̂‖₁ + β · DKL(q(z|x) ‖ p(z))
```

- **L1 reconstruction loss** — more robust to outliers than MSE
- **KL divergence** — regularises the latent space toward N(0,1)
- **β** — scalar weight controlling the KL term

```
DKL = -½ Σⱼ (1 + log σ²ⱼ − μ²ⱼ − σ²ⱼ)
```


### 4. Multi-Scale Anomaly Detection

After training, anomaly scores are derived from reconstruction errors:

```
eᵥ = (1/L) Σ |xₜ − x̂ₜ|         # per-window MAE
yₜ = α eₜ + (1 − α) yₜ₋₁         # EWMA smoothing
```

Two thresholds are then applied simultaneously:

| Threshold | Formula | Behaviour |
|-----------|---------|-----------|
| Global (θg) | `median + k · 1.4826 · MAD` | Stable, MAD-based, constant |
| Local adaptive (θₜ) | `μ[window] + z · σ[window]` | Dynamic, tracks local signal variation |

**Decision rule:**

```
Aₜ = 1  if sₜ > θg  OR  sₜ > θₜ
Aₜ = 0  otherwise
```

The OR logic preserves sensitivity to subtle local anomalies while the global threshold catches large deviations.


### 5. Hyperparameters

| Parameter | Value |
|-----------|-------|
| Window length (L) | 100 |
| Stride (s) | 1 |
| Batch size | 64 |
| Hidden dimension (H) | 128 |
| Latent dimension (Z) | 16 |
| Learning rate (η) | 1 × 10⁻³ |
| Optimizer | Adam |
| Dropout | 0.2 |
| Epochs | 150 |
| Cross-validation | 5-fold |


## Results

### Performance Comparison (Mean ± Std Dev, 5-fold CV)

| Model | Recall | FPR | Precision | F1 |
|-------|--------|-----|-----------|-----|
| LSTM-AE | 0.57 ± 0.07 | 0.39 ± 0.07 | 0.55 ± 0.06 | 0.56 ± 0.06 |
| GRU-VAE | 0.61 ± 0.06 | 0.35 ± 0.06 | 0.60 ± 0.05 | 0.59 ± 0.06 |
| TadGAN | 0.65 ± 0.05 | 0.30 ± 0.05 | 0.64 ± 0.05 | 0.65 ± 0.05 |
| LSTM-VAE (baseline) | 0.70 ± 0.07 | 0.28 ± 0.06 | 0.68 ± 0.05 | 0.69 ± 0.08 |
| **Proposed model** | **0.81 ± 0.05** | **0.19 ± 0.04** | **0.80 ± 0.03** | **0.81 ± 0.04** |

### Key Improvements Over Best SOTA

- **+11%** mean Recall
- **+12%** mean Precision
- **+12%** mean F1-score
- **−9%** False Positive Rate (vs. baseline LSTM-VAE)


## Evaluation Metrics

```
Recall    = TP / (TP + FN)
FPR       = FP / (FP + TN)
Precision = TP / (TP + FP)
F1        = 2 × Precision × Recall / (Precision + Recall)
```


## Limitations

- The model **misses sharp transient spike anomalies** — these are critical for spacecraft safety but often too brief to trigger reconstruction errors above threshold
- Trained on a **small public dataset** (two satellites only) — may not generalise to all spacecraft types
- Requires **expert validation** before real-time deployment
- Growing telemetry data volumes demand more adaptive and scalable frameworks


## Future Directions

| Direction | Potential Benefit |
|-----------|------------------|
| Density-estimation methods (normalising flows) | Better adaptive thresholding for sudden spikes |
| Extreme-value theory (EVT) for thresholding | Improved sensitivity to rare, extreme anomalies |
| Contrastive / self-supervised pretraining | Generalisation to unseen anomaly patterns |


## Conclusion

The proposed attention-based LSTM-VAE with multi-scale thresholding outperforms all SOTA baselines on the NASA telemetry benchmark. The attention mechanism enriches latent representations, and the dual-threshold strategy (global + local adaptive) reduces false alarms while maintaining high sensitivity. The framework represents a strong step toward reliable automated anomaly detection in safety-critical spacecraft monitoring systems.


*Paper presented at BuildSEC 2025 · DOI: 10.1109/BuildSEC68439.2025.00013*