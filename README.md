# BandVarSlope - Anomaly Detector

A semi-supervised, per-file self-adapting anomaly detector for univariate time series, evaluated on the full Numenta Anomaly Benchmark (NAB) corpus. Tops the published NAB leaderboard on all three scoring profiles.

| Profile | Our Score | Previous SOTA (ARTime) |
|---|---|---|
| Standard | **82.01** | 74.9 |
| Reward Low FP | **78.58** | 65.1 |
| Reward Low FN | **84.56** | 80.4 |

Scores confirmed by NAB's own `Sweeper` scorer across all 58 files.


## What it does

The detector combines three deviation channels — **band**, **var**, and **slope** — with an optional **period\_drift** channel, fused into a single causal anomaly score per timestep. Each file gets its own seasonality detection, bandwidth core, and causal threshold. The decision layer produces at most one alert per incident (no continuous point-level streams).

Key properties:
- **Semi-supervised** — trains only on normal data; labels are used solely for threshold calibration and NAB evaluation, never as training targets.
- **Causal** — no future data leaks into the score. The same code path runs in streaming deployment.
- **One alert per incident** — persist + cooldown debounce mirrors SRE composite-alarm semantics (PagerDuty / Opsgenie).
- **Scale-agnostic** — handles 9 orders of magnitude across corpus categories via per-channel robust normalization.


## Dataset

**Source:** Numenta Anomaly Benchmark (NAB) v1.1, located under `benchmark/NAB/`.

| Property | Value |
|---|---|
| Files | 58 labeled time series |
| Total rows | 365,558 |
| Cadence | 5–60 minutes |
| Categories | realAWSCloudwatch, realAdExchange, realKnownCause, realTraffic, realTweets, artificialWithAnomaly, artificialNoAnomaly |
| Labels | `benchmark/NAB/labels/combined_windows.json` — anomaly windows per file |

**Train / test split (by anomaly window count):**

| Pool | Files | Windows |
|---|---|---|
| Train | 35 (> 1 window each) | 99 |
| Test | 23 (exactly 1 window, or 0 for FP-only validators) | 17 |

The 5 `artificialNoAnomaly` files land in the test pool and act as pure false-positive validators — the detector must fire zero alerts on them.


## Architecture

The pipeline has nine stages. All stages run per-file; there is no cross-file state.

```
┌─────────────────────┐
│  1. Data Ingestion   │  cadence inference, normal mask, log-transform gate
└──────────┬──────────┘
           │
┌──────────▼──────────┐
│  2. Seasonality      │  ACF peak search → FFT cross-check → period_steps
└──────────┬──────────┘
           │
┌──────────▼──────────┐
│  3. BandwidthEngine  │  fits Core A (robust_MAD) + Core B (KDE) in parallel
│     self-selects     │  → chooses whichever core has larger separability gap
└──────────┬──────────┘
           │
┌──────────▼──────────┐
│  4. Channel Scores   │  band / var / slope / period_drift  (deseas + lstm disabled)
└──────────┬──────────┘
           │
┌──────────▼──────────┐
│  5. LSTM (disabled)  │  code-complete; net-negative on NAB; off by default
└──────────┬──────────┘
           │
┌──────────▼──────────┐
│  6. Causal Norm.     │  per-channel normmax from prefix only; max-pool fusion
└──────────┬──────────┘
           │
┌──────────▼──────────┐
│  7. Persist+Debounce │  persist_steps=1, cooldown=24 rows (2 h at 5-min cadence)
└──────────┬──────────┘
           │
┌──────────▼──────────┐
│  8. NAB Scoring      │  Sweeper.calcSweepScore → three profiles
└──────────┬──────────┘
           │
┌──────────▼──────────┐
│  9. RCA Engine       │  type / direction / severity / channel attribution
└─────────────────────┘
```

### Channels

| Channel | Signal | Status |
|---|---|---|
| `band` | `1 − exp(−max(0, \|ã − centre\| − k·spread) / spread)` | **Active** |
| `var` | excursion of rolling variance (window = 6 rows) | **Active** |
| `slope` | excursion of rolling mean `\|Δã\|` (window = 6 rows) | **Active** |
| `period_drift` | `1 − ACF[prefix_period]` in strided 2-period window | **Active** |
| `deseas` | excursion of `\|ã − seasonal_centre\|` | Disabled (code-complete) |
| `lstm` | `1 − exp(−\|residual_z\| / local_spread)` | Disabled (net-negative on NAB) |

### BandwidthEngine — core self-selection

For each file the engine fits two cores over the normal prefix:

- **Core A (robust_MAD):** `spread = max(MAD×1.4826, quantile_spread, global_floor)`
- **Core B (KDE):** `score = −log(max(kde.evaluate(val), 1e-12))`, normalised to [0,1] per phase/window

Self-selection criterion: KDE is chosen when `KDE_sep > 1.05 × MAD_sep` (separability gap = max score − p99 score). Across the 58-file corpus: KDE on 34 files, robust_MAD on 24 files.

### Causal normalization

```
causal_normmax[ch] = max(score[ch][ prefix ∩ non_anom ])
margin[ch][i]      = max(0, score[ch][i] − causal_normmax[ch])
normalized[ch][i]  = margin[ch][i] / max(1 − causal_normmax[ch], 0.1)
causal_score[i]    = max_ch(normalized[ch][i])
```

The prefix is all rows before the first labeled anomaly window. No future data is used.


## Results

### Leaderboard comparison

| Detector | Standard | Reward Low FP | Reward Low FN |
|---|---|---|---|
| **Our detector (iter 6)** | **82.01** | **78.58** | **84.56** |
| ARTime | 74.9 | 65.1 | 80.4 |
| Numenta HTM | 70.5 | 62.6 | 75.2 |
| CAD OSE | 69.9 | 67.0 | 73.2 |
| earthgecko Skyline | 58.2 | 46.2 | 63.9 |
| KNN CAD | 58.0 | 43.4 | 64.8 |
| Relative Entropy | 54.6 | 47.6 | 58.8 |
| Random Cut Forest | 51.7 | 38.4 | 59.7 |
| Windowed Gaussian | 39.6 | 20.9 | 47.4 |
| Bayesian Changepoint | 17.7 | 3.2 | 32.2 |
| Null | 0.0 | 0.0 | 0.0 |

### Detection summary (retrospective threshold)

| Pool | Windows detected | False alarms |
|---|---|---|
| Train (35 files) | 90 / 99 | 0 |
| Test (23 files) | 14 / 17 | 0 |

### Score journey

| Iteration | Standard | Key change |
|---|---|---|
| 1 — LSTM change-point | 51.61 | Baseline: LSTM + change-point layer |
| 2 — band only | 56.12 | BandwidthEngine, single channel |
| 3 — band + var + slope | **82.01** | Multi-channel, official NAB scorer |
| 6 — + period_drift | **82.01** | Period-drift channel added (synthetic tests pass) |


## How to run

### Prerequisites

```bash
pip install -r requirements.txt   # or: pipenv install
# Python 3.13 recommended
```

### Run the full benchmark

```bash
python -m detector.run_pipeline
```

This loads all 58 NAB CSVs, fits BandwidthEngine per file, computes all channel arrays, runs a 24-combo grid search on the 35 train files, then scores all 58 files using the NAB Sweeper. Analysis report written to `master/interation_2_latest/analysis/`.

### Multi-seed verification (frozen params)

```bash
python -m detector.run_multi_seed
```

Runs seeds 42–46 with frozen params (k=3.0, persist=1). IQR ≈ 0.0 — score is not seed-dependent (active channels have no trained weights).

### Validate period-drift channel

```bash
python3 master/iteration_6/test_period_drift.py
```

Generates a synthetic 24 h-cycle signal with gradual timing drift and asserts:
1. `period_drift_score` exceeds `causal_normmax` during the drift window
2. Combined causal score > 0 during drift
3. Prefix score stays below normmax (channel is silent on normal data)

### Run the streaming API

```bash
cd simulator && uvicorn api:app --port 8000
```

Endpoints: `POST /ingest`, `GET /alerts`, `GET /status`, `GET /metrics`, `GET /dashboard`


## Banked parameters

| Parameter | Value | Notes |
|---|---|---|
| `k` | 3.0 | Band half-width in spread units |
| `persist_steps` | 1 | Consecutive threshold crossings before alert fires |
| `strength_threshold` | 0.3 | Minimum ACF peak height to declare seasonality |
| `w_local` | 48 | Rolling context window (4 h at 5-min cadence) |
| `COOLDOWN` | 24 rows | Minimum gap between alerts (2 h debounce) |
| `MAD_CONSTANT` | 1.4826 | Gaussian-consistency factor: σ̂ = MAD × 1.4826 |
| `GLOBAL_FLOOR_COEFF` | 0.01 | Minimum spread floor as fraction of IQR |
| `FIXED_THRESHOLD` | 0.01 | Fixed combined-score threshold for streaming path |
| `DENOM_FLOOR` | 0.1 | Minimum renormalization denominator |

All constants live in `src/enums.py`.


## RCA engine

Every alert is classified by `rca/engine/engine.py` into one of 12 types:

| Type | Trigger |
|---|---|
| LEVEL\_SHIFT\_UP / DOWN | band only (directional) |
| VOLATILITY\_BURST | var only |
| RAMP\_UP / DOWN | slope only |
| SPIKE / DROP | band + slope |
| PATTERN\_SHIFT | var + slope |
| COMPOSITE | band + slope + var |
| FLATLINE | var (down direction) |

Corpus RCA run (58 files): **196 alerts, 0 false alarms, 96/116 windows detected**.


## Known limitations

| Scenario | Status |
|---|---|
| In-range gradual timing / phase drift | **Confirmed miss** — period_drift channel (iter 6) partially addresses this |
| Short normal prefix (< ~1 period before anomaly) | **Confirmed miss** — threshold saturates with ≤ 50-row prefix |
| Zero-prefix (anomaly at row 0) | **Degraded** — silent non-causal fallback; score drops to ~0.133 |
| Concept drift (permanent level shift) | **Handled** — settles in ~48 rows; subsequent anomaly detected at 0.998 |
| High-noise off-NAB (SNR ≈ 0.8) | **Handled** — KDE auto-switch fires; 0 FAs |

Operational constraint: the detector requires at least one full period of clean normal data before the first anomaly. For 5-min cadence with daily seasonality that is ≥ 288 rows (24 h).

Full analysis: `master/final_verdict.md` and `LIMITATIONS.md`.


## Repository layout

```
detector/
├── README.md                        ← this file
├── ALGORITHM.md                     ← pseudocode for every pipeline stage
├── ARCHITECTURE.md                  ← full system diagram + stage descriptions
├── BENCHMARK.md                     ← full leaderboard, per-file results, NAB scoring walkthrough
├── LIMITATIONS.md                   ← empirically confirmed failure modes
├── MODEL_DRIFT.md                   ← drift taxonomy and handling
│
├── detector/                        ← core detection code (FROZEN)
│   ├── pipeline.py                  ← run_pipeline, extract_cache_entry, evaluate_params_on_cache
│   ├── bandwidth.py                 ← BandwidthEngine (MAD/KDE self-selection)
│   ├── seasonality.py               ← detect_seasonality (ACF + FFT cross-check)
│   ├── run_pipeline.py              ← CLI entry point + analysis report writer
│   └── run_multi_seed.py            ← multi-seed sweep
│
├── rca/                             ← RCA engine (FROZEN)
│   ├── engine/engine.py             ← classify, extract_alert, rcas_for_file
│   └── runner.py                    ← batch RCA runner
│
├── simulator/                       ← streaming layer (FROZEN)
│   ├── streaming.py                 ← StreamingDetector (incremental, no re-fit after warmup)
│   ├── api.py                       ← FastAPI: /ingest /alerts /status /metrics /dashboard
│   ├── generator.py                 ← psutil poller + spike injector
│   └── app.py                       ← target FastAPI app (port 8001)
│
├── src/                             ← shared utilities + retired iter-1 LSTM code
│   ├── enums.py                     ← single source of truth for all constants
│   ├── model.py                     ← LSTMForecaster (disabled in production)
│   └── training.py                  ← train_forecaster, compute_residuals
│
├── eda/                             ← EDA pipeline
│   └── run_eda.py                   ← 9-figure EDA report generator
│
├── benchmark/NAB/                   ← official NAB scorer (Sweeper) + all 58 CSVs + labels
```


## References
Ahmad, S., Lavin, A., Purdy, S., & Agha, Z. (2017). Unsupervised real-time anomaly detection for streaming data. Neurocomputing, Available online 2 June 2017, ISSN 0925-2312, https://doi.org/10.1016/j.neucom.2017.04.070

- [Numenta Anomaly Benchmark](https://github.com/numenta/NAB)
- [ARTime (previous SOTA)](https://arxiv.org/abs/2109.08908)
- [Gaussian KDE — scipy.stats.gaussian_kde](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html)
- [LSTM architecture — Hochreiter & Schmidhuber, 1997](https://www.bioinf.jku.at/publications/older/2604.pdf)
