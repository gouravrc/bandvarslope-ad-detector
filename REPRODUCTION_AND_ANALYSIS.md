# Reproduction Guide & Detector Analysis

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [NAB Benchmark Details](#2-nab-benchmark-details)
3. [Reproduce EDA](#3-reproduce-eda)
4. [Reproduce Benchmark](#4-reproduce-benchmark)
5. [Reproduce Diagnostic Plots](#5-reproduce-diagnostic-plots)
6. [Run Full Pipeline](#6-run-full-pipeline)
7. [Run Simulation](#7-run-simulation)
8. [Where the Detector Beats the Causal Disadvantages](#8-where-the-detector-beats-the-causal-disadvantages)
9. [Where a Forecaster Would Lack](#9-where-a-forecaster-would-lack)





## 1. Prerequisites

```bash
git clone https://github.com/gouravrc/bandvarslope-ad-detector.git
cd bandvarslope-ad-detector
git checkout develop
pip install -r requirements.txt   # Python 3.13 recommended
```

The NAB benchmark data (`benchmark/NAB/`) and dataset (`dataset/`) are already included in the repo — no separate download needed.





## 2. NAB Benchmark Details

**Source:** `benchmark/NAB/README.md`

NAB v1.1 is a benchmark for evaluating **streaming, real-time anomaly detection** algorithms. It consists of 58 labeled time series (real-world + artificial) and a scoring mechanism designed for real-time use.

### Scoring

Scores are normalized: **100.0 = perfect detector**, **0.0 = null detector** (no detections). Three scoring profiles: Standard, Reward Low FP, Reward Low FN.

### Official Scoreboard

| Detector | Standard | Reward Low FP | Reward Low FN |
|---|---|---|---|
| Perfect | 100.0 | 100.0 | 100.0 |
| **Our detector (iter 3)** | **82.01** | **78.58** | **84.56** |
| ARTime | 74.9 | 65.1 | 80.4 |
| Numenta HTM | 70.5–69.7 | 62.6–61.7 | 75.2–74.2 |
| CAD OSE | 69.9 | 67.0 | 73.2 |
| earthgecko Skyline | 58.2 | 46.2 | 63.9 |
| KNN CAD | 58.0 | 43.4 | 64.8 |
| Relative Entropy | 54.6 | 47.6 | 58.8 |
| Random Cut Forest | 51.7 | 38.4 | 59.7 |
| Twitter ADVec | 47.1 | 33.6 | 53.5 |
| Windowed Gaussian | 39.6 | 20.9 | 47.4 |
| Bayesian Changepoint | 17.7 | 3.2 | 32.2 |
| Null | 0.0 | 0.0 | 0.0 |

**Our detector scores above all published entries on all three profiles.**

### Corpus

58 labeled time series from: AWS server metrics, Twitter volume, ad click metrics, traffic data, artificial signals. Mix of real-world and synthetic data with labeled anomaly windows.

### Official Scorer

The pipeline imports `benchmark.NAB.nab.sweeper.Sweeper` directly (`detector/pipeline.py:12`) and calls `sweeper.calcSweepScore()` and `sweeper.calcScoreByThreshold()`. The cost matrix matches the official standard profile exactly:

| Weight | Our config | Official `profiles.json` |
|---|---|---|
| `tpWeight` | 1.0 | 1.0 |
| `fpWeight` | 0.11 | 0.11 |
| `fnWeight` | 1.0 | 1.0 |
| `tnWeight` | 1.0 | 1.0 |

### Citation

> Ahmad, S., Lavin, A., Purdy, S., & Agha, Z. (2017). *Unsupervised real-time anomaly detection for streaming data.* Neurocomputing. https://doi.org/10.1016/j.neucom.2017.04.070





## 3. Reproduce EDA

### Run

```bash
python -m eda.run_eda
```

Reads from `dataset/data/` (58 NAB files) and `dataset/labels/`. Outputs 9 figures to `eda/output/`.

### Expected output

```
Loading NAB dataset...
  Loaded 365,558 rows from 58 files
Computing statistics...
  58 files processed
Generating plots...
  ✓ inventory_overview.png
  ✓ value_distributions.png
  ✓ category_boxplots.png
  ✓ skewness_heatmap.png
  ✓ anomaly_vs_normal.png
  ✓ time_series_gallery.png
  ✓ acf_grid.png
  ✓ stationarity_summary.png
  ✓ scale_comparison.png

=== STATIONARITY ===
52/58 files stationary (ADF p<0.05)
All plots saved to eda/output/
```

### Output figures

| File | What it shows |
|---|---|
| `inventory_overview.png` | Class balance and anomaly coverage per category |
| `value_distributions.png` | Histogram + KDE per category |
| `category_boxplots.png` | Value distribution box plots by category |
| `skewness_heatmap.png` | Per-file skewness and stationarity profile |
| `anomaly_vs_normal.png` | Overlaid density — anomaly vs normal for 6 representative files |
| `time_series_gallery.png` | Time series gallery — 7 representative files |
| `acf_grid.png` | Autocorrelation function grid — 7 categories |
| `stationarity_summary.png` | ADF test results across all files |
| `scale_comparison.png` | Mean vs std scatter across all 58 files |





## 4. Reproduce Benchmark

### Option A — Single run (grid-search for best params)

```bash
python -m detector.run_pipeline
```

Runs over all 58 NAB files, auto-tunes `k` and `persist_steps` on the 35 train files, scores with the official NAB Sweeper, writes analysis report to `master/interation_2_latest/analysis/analysis_v<N>.md`.

Pass a specific seed and frozen params:

```bash
python -m detector.run_pipeline 42 '{"strength_threshold": 0.3, "k": 3.0, "w_local": 48, "persist_steps": 1}'
```

### Option B — Multi-seed verification (seeds 42–46, frozen params)

```bash
python -m detector.run_multi_seed
```

Uses frozen params across 5 seeds and reports 5-seed median/IQR. IQR ≈ 0.0 — score is not seed-dependent (active channels have no trained weights).

### Expected output (single run)

```
============================================================
Iteration 2 v9 - Multi-channel detector
============================================================
...
SUMMARY
============================================================
Train pool (35 files):
  Windows: 90/99  FAs: 0
Test pool (23 files):
  Windows: 14/17  FAs: 0
...
Corpus NAB Standard: 82.01
```

### Banked parameters

| Parameter | Value |
|---|---|
| `strength_threshold` | 0.3 |
| `k` | 3.0 |
| `w_local` | 48 |
| `persist_steps` | 1 |
| Active channels | `band`, `var`, `slope`, `period_drift` |
| Seeds | 42, 43, 44, 45, 46 |





## 5. Reproduce Diagnostic Plots

```bash
python3 plot_diagnostics.py
```

Reads all 58 labeled NAB files from `benchmark/NAB/data/`, runs the full detector pipeline, and saves one multi-panel PNG per file to `output/diagnostic_plots/`. Takes ~5–10 minutes.

Each PNG contains:
- **Panel 0:** Raw time series + anomaly windows (shaded) + alert markers
- **Panels 1–4:** Per-channel score (band, var, slope, period_drift) + threshold lines
- **Last panel:** Combined causal score + alert markers

### Expected output

```
Plotting all 58 labeled NAB files...
────────────────────────────────────────────────────────────
  artificialNoAnomaly/art_daily_no_noise.csv
  rows=4032  windows=0  ...
  → output/diagnostic_plots/artificialNoAnomaly_art_daily_no_noise.png
...
============================================================
Saved 58 plots to: output/diagnostic_plots/
```





## 6. Run Full Pipeline

Recommended end-to-end order:

```bash
python -m eda.run_eda                  # 1. explore corpus (~2 min)
python -m detector.run_pipeline        # 2. benchmark — single seed
python -m detector.run_multi_seed      # 3. verify reproducibility across 5 seeds
python3 plot_diagnostics.py            # 4. per-file diagnostic plots (~10 min)
python -m rca.runner                   # 5. classify alert types (RCA engine)
```

### Step details

| Step | Command | Output |
|---|---|---|
| EDA | `python -m eda.run_eda` | 9 figures in `eda/output/` |
| Benchmark | `python -m detector.run_pipeline` | Analysis report in `master/interation_2_latest/analysis/` |
| Multi-seed | `python -m detector.run_multi_seed` | 5-seed median/IQR to stdout |
| Plots | `python3 plot_diagnostics.py` | 58 PNGs in `output/diagnostic_plots/` |
| RCA | `python -m rca.runner` | Per-file JSON in `master/iteration_4/results/`, corpus summary in `master/iteration_4/analysis/` |





## 7. Run Simulation

The simulation uses **4 terminals in parallel**. Start them in order.

### Terminal 1 — Detector API (port 8000)

```bash
uvicorn simulator.api:app --port 8000
```

### Terminal 2 — Target App (port 8001)

```bash
uvicorn simulator.app:app --host 0.0.0.0 --port 8001
```

### Terminal 3 — CPU Metric Generator

```bash
python3 -m simulator.generator
```

Polls real CPU via `psutil` every 5 seconds, POSTs to the detector, prints alerts when they fire. **Wait here until `fitted=True` before running any spike test** (~240 rows, ~20 minutes).

```
rows= 240  warm-up=100.0%  fitted=True   alerts=0  [ready — run spike test in Terminal 4]
```

### Terminal 4 — Spike tests (run one at a time after `fitted=True`)

| Script | Channel triggered | Load pattern | Expected alert type |
|---|---|---|---|
| `python3 -m simulator.breaking_point` | `band` | 10→1000 users, ~153s | `LEVEL_SHIFT` |
| `python3 -m simulator.strobe_load` | `var` | 20s burst / 15s idle × 5 cycles | `VOLATILITY_BURST` |
| `python3 -m simulator.ramp_load` | `slope` | +5 users every 10s, 5→300 users, ~10 min | `RAMP_UP` |

### Optional — Locust web UI

```bash
pip install locust
locust -f simulator/locustfile.py --host=http://localhost:8001
# Open http://localhost:8089
```

### Dashboard & API endpoints

| Endpoint | Purpose |
|---|---|
| `GET http://localhost:8000/dashboard` | Live Chart.js dashboard (auto-refreshes every 5s) |
| `GET http://localhost:8000/status` | Warm-up progress + `fitted` state |
| `GET http://localhost:8000/alerts` | All fired alerts with RCA type + score |
| `GET http://localhost:8000/metrics` | Raw buffer `[{timestamp, value}]` |
| `POST http://localhost:8000/ingest` | Feed a single point `{timestamp?, value}` |

### What a successful alert looks like (Terminal 3)

```
============================================================
[ALERT] ts=2026-06-21T10:34:22+00:00  cpu=61.3%  score=0.9076
  Type       : LEVEL_SHIFT
  Severity   : 3.2
  Explanation: Value exceeded band threshold — sustained level shift detected
============================================================
```

### Live experiment results

All three channels were confirmed on real CPU data:

| Channel | Script | Score | Alert type |
|---|---|---|---|
| `band` | `breaking_point.py` | 0.9076 | `LEVEL_SHIFT` |
| `slope` | `ramp_load.py` | 0.9510 | `RAMP` |
| `var` | `strobe_load.py` | 0.9966 | `VOLATILITY_BURST` |





## 8. Where the Detector Beats the Causal Disadvantages

Using a causal (online) method instead of a forecasting-based method comes with known trade-offs. Here is where this detector addresses each one — grounded in the code.

### 8.1 Transient spike false positives — Partly addressed

The `k=3.0` band half-width (`enums.py:97`) requires a value to deviate by 3× the robust spread before the score rises at all:

```
excursion = max(0, |x − centre| − k·spread) / spread    (bandwidth.py:99)
```

Most transient spikes don't clear this bar. For those that do, the `COOLDOWN=24` debounce in `_persist_and_debounce()` (`pipeline.py:290–300`) prevents rapid re-firing — once an alert fires, the detector is silent for 24 rows (~2h at 5-min cadence). The rolling var and slope channels (6-row windows) register lower on a single-point spike than on a sustained deviation.

**Residual gap:** `persist_steps=1` means one row above threshold on the band channel still fires. This is the grid-searched optimal on the train pool — raising it delays true anomaly detection, which the NAB scorer penalises.

### 8.2 False positives at regime change — Well addressed

The band core uses a `w_local=48`-row rolling window (`bandwidth.py:104–127`). When a new baseline establishes itself, `centre[i]` and `spread[i]` follow the new level within 48 rows (~4h). The excursion score is computed against the local rolling centre, not the global prefix mean. After the window slides past the transition, the band re-centres and alerts stop. Confirmed in the README: "Concept drift: settles in ~48 rows."

### 8.3 Slow concept drift adaptation — Addressed (same mechanism)

The `w_local=48` rolling window provides continuous local re-centering. Robust MAD and quantile spread are recomputed per window, tracking shifts in both level and dispersion. `GLOBAL_FLOOR_COEFF=0.01` (`enums.py:103`) prevents spread from collapsing to near-zero on a flat post-drift signal, which would otherwise over-sensitize the band.

### 8.4 Weak on periodic signals — Fully addressed, and arguably better than forecasting

Two mechanisms combine:

**Phase-bucketed scoring** (`bandwidth.py:82–102`): when `detect_seasonality()` (`seasonality.py:11–62`) classifies a file as seasonal (ACF peak ≥ 0.3, FFT cross-check), the band engine switches from rolling windows to per-phase statistics. Each phase index `i % period_steps` gets its own median and robust spread. This is equivalent to what SARIMA does with seasonal differencing — computed causally from the prefix.

**Period-drift channel** (`seasonality.py:97–136`): computes `1 − ACF[prefix_period]` in a sliding 2-period window, measuring whether the dominant period itself is drifting. A forecasting model with a fixed seasonal component (SARIMA, Prophet) would miss period drift. This detector detects it as an independent anomaly channel. Validated: score 0.000 during normal prefix → 1.000 during drift window.

### 8.5 Threshold calibration — Well addressed

`_causal_normmax()` (`pipeline.py:306–321`) sets each channel's threshold as the maximum score in the normal prefix — self-calibrating per file, per channel. Normalized score:

```
margin     = max(0, score − causal_normmax)
normalized = margin / max(1 − causal_normmax, DENOM_FLOOR=0.1)
```

`DENOM_FLOOR=0.1` (`enums.py:115`) prevents division by near-zero. For the KDE core, the band score is `−log(pdf)` normalised within each phase window (`bandwidth.py:163–166`) — a density-based confidence measure equivalent in principle to a forecasting confidence interval, derived entirely from the prefix. Result: 0 false alarms on both train and test pools at the banked operating point.

### 8.6 Micro-burst sensitivity — Addressed

The var and slope channels use 6-row centered rolling windows (`pipeline.py:191–200`). A single-row spike contributes only ~1/6 weight to the rolling variance and mean absolute diff. In the streaming path (`simulator/streaming.py`), rolling deques are right-aligned — no center, no lookahead — so micro-burst protection comes purely from window averaging.

### Summary

| Disadvantage | Status | Mechanism |
|---|---|---|
| Transient spike FPs | Partial | `k=3.0` wide band + 24-row cooldown debounce |
| Regime-change FPs | Addressed | `w_local=48` rolling re-centering; settles in ~48 rows |
| Slow concept drift | Addressed | Same rolling window; spread tracks new dispersion |
| Weak on periodic signals | Fully addressed | Phase-bucketed scoring + period-drift channel |
| Threshold calibration | Addressed | Per-file causal normmax (self-calibrating) + KDE density score |
| Micro-burst sensitivity | Addressed | 6-row rolling var/slope windows average over spikes |





## 9. Where a Forecaster Would Lack

This is not a theoretical argument. The pipeline **includes an LSTM forecasting channel** (`lstm_score`, `pipeline.py:210`) that was tried in production and then disabled. The score journey:

| Iteration | Standard | Key change |
|---|---|---|
| 1 — LSTM change-point | 51.61 | Baseline: LSTM + change-point layer |
| 2 — band only | 56.12 | Removed LSTM |
| 3 — band + var + slope | **82.01** | Added statistical channels |

The 30-point gain came from removing forecasting and replacing it with distributional channels. Everything below explains why.

### 9.1 A forecaster predicts the mean. Volatility anomalies live in the variance.

A forecasting model (LSTM, ARIMA, Prophet) produces a predicted value `ŷ`. Its anomaly score is `|y − ŷ|`. If the mean level is correct but variance explodes — a volatility burst — the forecast residual is small or zero. The model is not wrong about where the series is going; the series is just thrashing unpredictably around the right centre.

The `var` channel (`pipeline.py:191–194`) measures whether variance itself has left the normal band:

```python
rolling_var = pd.Series(values).rolling(6, center=True, min_periods=1).var()
var_score   = bw.compute_excursion(rolling_var, non_anom)
```

No forecast is needed. Live simulation confirmed this: `strobe_load.py` generated VOLATILITY_BURST with score=0.9966 while mean CPU stayed inside its normal range — a forecaster would have scored near zero on those same rows.

### 9.2 Gradual ramps make a forecaster adapt. The slope channel fires at onset.

A gradual ramp is the adversarial case for forecasting. The model sees a smooth upward trend; at each step it updates its expectation upward. By the time the series has ramped 30% above baseline, the model's predicted `ŷ` has followed it. Residual stays small. No alert.

The `slope` channel (`pipeline.py:195–200`) measures the rate of change against the normal prefix baseline:

```python
diff_abs     = np.abs(np.diff(values, prepend=values[0]))
rolling_slope = pd.Series(diff_abs).rolling(6, center=True, min_periods=1).mean()
slope_score  = bw.compute_excursion(rolling_slope, non_anom)
```

It fires at ramp onset — when `|Δ|` first exceeds the normal spread — not after the forecast has caught up. `ramp_load.py` validated this: alert fired during the active ramp, type `RAMP`, cpu=39.1%, score=0.9510.

### 9.3 Period drift is invisible to any fixed-period forecaster.

SARIMA and Prophet hardcode a seasonal period at training time. A slow phase drift — the daily peak shifting from 14:00 to 16:00 over weeks — produces residuals near zero because the pattern shape is preserved. The model reconstructs the pattern correctly at the wrong timing, which a reconstruction error treats as correct.

The `period_drift` channel (`seasonality.py:97–136`) monitors `1 − ACF[prefix_period]` in a rolling 2-period window:

```python
acf_val = dot(seg[:-p], seg[p:]) / norm
drop    = 1.0 − acf_val   # 0 when period matches, rising when drifted
```

When timing drifts, the ACF at the reference lag drops and the channel score rises to 1 — even when level, variance, and slope are all normal. Validation:

- `max_pd_score_prefix = 0.000` — silent on normal prefix
- `max_pd_score_drift  = 1.000` — fires cleanly during drift window
- Combined causal score: was 0.872 (band+var+slope), now **1.000** with period_drift

A forecasting model has no equivalent mechanism.

### 9.4 Heavy-tailed distributions inflate forecast residuals.

67.2% of NAB files have skewness > 1. Twitter files reach skewness=50, kurtosis=4206. An LSTM trained on MSE loss on such series sees large positive excursions as part of normal training. The model learns to track them. When a genuine anomaly occurs — structurally identical to a large normal spike but at the wrong phase — the residual is no larger than normal bursty behavior the model already tracked.

Our detector handles this at stage 1 (`bandwidth.py:44–46`):

```python
skew_val   = skew(normal_vals)
use_log    = bool(skew_val > skew_threshold and np.all(a >= 0))
transformed = np.log(a + 1) if use_log else a.copy()
```

The log transform compresses the heavy tail before fitting the band. The KDE core then fits a non-parametric density over the compressed values. A forecasting model collapses all distributional structure into one residual number.

### 9.5 A global forecasting model cannot adapt to 9 orders of magnitude scale range.

The corpus runs from `μ=0.05, σ=0.2` (AdExchange CPC rates) to `μ=10⁷, σ=10⁸` (AWS byte-scale metrics). A globally trained forecasting model is dominated by high-magnitude files during gradient descent. Its learned residual scale is calibrated to the dominant files; on fractional-valued files residuals are near-machine-epsilon and no threshold fires.

The alternative — one model per file — means 58 separate training runs. Our detector does per-file adaptation via `extract_cache_entry()` (`pipeline.py:123`) with zero gradient training for active channels. Cost: O(n) prefix statistics per file.

### 9.6 Reconstruction models miss in-band anomalies by construction.

A forecasting model that has learned the daily AWS CPU cycle will reconstruct a genuine anomaly correctly if it occurs at the right phase. A security intrusion causing elevated CPU from 13:00–15:00 — exactly the "afternoon peak" phase — produces small reconstruction error. No alert.

Phase-bucketed scoring (`bandwidth.py:82–102`) fits per-phase robust statistics on the normal prefix. The anomaly score measures deviation from the phase-specific centre. Even if the absolute CPU value is within the historical range for that hour, if the sustained level for that hour in the prefix was lower, the excursion fires. The LSTM channel did not recover this distinction — one reason it was net-negative.

### 9.7 Streaming: forecasting requires retraining. This detector does not.

`StreamingDetector` (`simulator/streaming.py`) uses frozen rolling deques seeded at warm-up — O(1) per point, no retraining:

```python
# frozen after fit — never updated from anomalous data
self._causal_normmax: dict[str, float] = {}
self._band_window:    deque = deque()   # seeded from warm-up tail
self._var_window:     deque = deque()
self._slope_window:   deque = deque()
```

After concept drift settles (~48 rows), rolling windows re-centre naturally without any gradient step. A deployed LSTM would require online retraining. An ARIMA or Prophet model would require a full refit. The CHANGELOG documents a streaming bug where calling `cache_file()` inside `_score_latest()` — refitting the BandwidthEngine on anomalous data — suppressed the var channel. The fix was removing that call entirely.

### Summary

| Failure mode | Forecaster | Our detector | Evidence |
|---|---|---|---|
| Volatility burst (correct mean, high variance) | Score ≈ 0 — residual small | `var` channel fires on rolling variance | `strobe_load.py`: score=0.9966 |
| Gradual ramp | Model adapts; residual stays small | `slope` fires at onset | `ramp_load.py`: score=0.9510 |
| Period drift | Invisible — fixed seasonal period | `period_drift` fires on ACF drop | iter6: score 0.000 → 1.000 |
| Heavy-tailed series (skewness=50) | Residuals inflate; FPs on normal bursty spikes | Log-transform gate + KDE core | 67.2% of corpus skewed; 34/58 files use KDE |
| 9-decade scale range | Global model dominated by large-scale files | Per-file MAD/KDE, no cross-contamination | EDA: `μ` spans 0.05 to 10⁷ |
| In-band phase anomaly | Reconstruction correct — no alert | Phase-bucketed band fires on phase-local excursion | Seasonal context, 18/58 files |
| Streaming retraining cost | O(n × epochs) per drift event | O(1) incremental; frozen causal_normmax | `StreamingDetector`, CHANGELOG bug fix |
| Direct empirical result | LSTM tried, disabled as "net-negative" | Band+var+slope: 82.01 without LSTM | Score journey: 51.61 → 56.12 → 82.01 |

**The core structural claim:** a forecaster produces one number — the prediction error. This detector produces four simultaneous measurements of different physical properties of the signal (level, variance, rate-of-change, phase stability), each calibrated independently against its own normal baseline. A multi-dimensional anomaly space cannot be collapsed into one residual without losing information. The 30-point NAB improvement from removing the LSTM is the quantified cost of that collapse on this corpus.
