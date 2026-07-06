# Exploratory Data Analysis — Numenta Anomaly Benchmark (NAB)

**Corpus:** 58 files, 365,558 rows, 7 categories, 116 anomaly windows
**Tool:** `eda/` package — `loader.py`, `stats.py`, `plots.py`, `run_eda.py`
**Output directory:** `eda/output/` (9 figures)


## How to Reproduce

```bash
# From the repo root:
python -m eda.run_eda
```

This loads all 58 NAB files from `dataset/data/`, computes per-file and per-category statistics, and generates 9 diagnostic figures in `eda/output/`.


## Corpus Overview

| Category | Files | Rows | Anomaly % | Stationary |
|---|---|---|---|---|
| artificialNoAnomaly | 5 | 20,352 | 0.0% | 80% |
| artificialWithAnomaly | 6 | 22,176 | 10.0% | 100% |
| realAWSCloudwatch | 17 | 93,657 | 9.3% | 71% |
| realAdExchange | 6 | 9,610 | 10.0% | 100% |
| realKnownCause | 7 | 37,182 | 9.6% | 100% |
| realTraffic | 7 | 24,150 | 10.0% | 100% |
| realTweets | 10 | 158,631 | 9.9% | 100% |
| **Total** | **58** | **365,558** | **~9.6%** | **89.7%** |

### Volume Heterogeneity

The corpus is heavily imbalanced: `realTweets` (10 files) contributes 43.4% of all rows, while `realAdExchange` (6 files) contributes only 2.6%. This volume disparity reflects differing temporal extents of each data source, not anomaly prevalence.

### Uniform Anomaly Coverage

Every non-noAnomaly category maintains anomaly prevalence tightly within 9.3–10.0% — a deliberate design property of NAB that ensures performance metrics are not biased by anomaly density differences.


## Scale Range — 9 Orders of Magnitude

The corpus spans from `μ=0.05, σ=0.2` (AdExchange CPC rates) to `μ=10⁷, σ=10⁸` (AWS byte-scale metrics). Files follow a power-law mean–variance relationship (Taylor's Law: σ ∝ μ), which validates the use of relative (ratio-based) scoring over fixed thresholds.

Key implications:
- **No global threshold is meaningful** — a fixed alert threshold fires exclusively on byte-scale metrics while being blind to fractional CPC rates.
- **Per-file robust normalisation is mandatory** — the detector's robust MAD normalisation achieves scale-invariant relative scoring.
- **Log transform is optional** — the marginal benefit does not justify the complication (negative infinity for zero-valued observations in 16 files).


## Distributional Shapes

### Skewness

67.2% of files (39/58) are right-skewed (skewness > 1.0). Extreme skewness is domain-specific:

| Category | Skewness (mean) | Kurtosis (mean) |
|---|---|---|
| realTweets | 16.73 | 808.16 |
| realAWSCloudwatch | 6.49 | 172.80 |
| realAdExchange | 6.69 | 102.32 |
| realKnownCause | 6.36 | 265.38 |
| artificialWithAnomaly | 2.38 | 10.29 |
| realTraffic | 0.83 | 21.66 |
| artificialNoAnomaly | 0.32 | −1.25 |

The most skewed file is `Twitter_volume_KO.csv` (skewness = 50.74, kurtosis = 4206).

### Separability Regimes

Anomaly vs normal distributions fall into three regimes:

1. **Clearly separable** (e.g., `art_daily_jumpsup`, `occupancy_t4013`) — a value threshold suffices.
2. **Partially overlapping** (e.g., `ec2_cpu_utilization_5f5533`, `machine_temperature_system_failure`) — temporal context required to resolve ambiguity.
3. **Indistinguishable by value alone** (e.g., `Twitter_volume_AAPL`, skewness = 24.06) — detection must rely on temporal pattern (slope, variance, change-point).

The band+var+slope three-channel architecture addresses all three regimes simultaneously.


## Stationarity

52/58 files (89.7%) are stationary (ADF p < 0.05). The 6 non-stationary files are:
- `art_flatline.csv` (degenerate constant signal)
- 5 `realAWSCloudwatch` files with visible trends or regime shifts

Non-stationary files cluster at low skewness (≤ 1.0), while the most skewed files (social media volumes, network throughput) are all stationary — they are mean-reverting heavy-tailed processes, not trending ones.

Implication: the `w_local=48` sliding window normalisation provides effective local detrending for the 6 non-stationary files, functionally equivalent to weak-stationarity enforcement.


## Temporal Dependence (ACF)

| File Category | ACF Regime | Memory Length | Detection Strategy |
|---|---|---|---|
| artificial, machine_temperature | Long-memory periodic | >50 lags | Phase-bucketed context |
| traffic occupancy, AWS CPU | Short-memory AR(1)-like | ~5–10 lags | Rolling window |
| Twitter social media | Near-white-noise | <5 lags | Threshold + slope channels |

The `w_local=48` parameter (4 hours at 5-minute cadence) represents a deliberate compromise across all three regimes.

### Seasonality Detection

Seasonality is detected via ACF peak search (height ≥ 0.3, distance ≥ 2) with FFT cross-check. 18/58 files are classified as seasonal, with periods ranging from ~24 lags (daily) to ~288 lags (1 day at 5-min cadence).


## Data Gaps

18 files contain gaps (intervals exceeding 2× median cadence). The most affected categories:

| Category | Files with gaps | Max gap |
|---|---|---|
| realTraffic | 7/7 | ~303,660s (~3.5 days) |
| realKnownCause | 4/7 | ~626,400s (~7.25 days) |
| realAdExchange | 4/6 | ~75,600s (~21 hours) |
| realAWSCloudwatch | 3/17 | ~3,840s (~1 hour) |

Gaps are genuine sensor absence, not measurement error. The detector does not impute gaps — it operates window-by-window, so missing data naturally reduces the effective context.


## Figures

| Figure | File | Description |
|---|---|---|
| 1 | `inventory_overview.png` | Dataset inventory — class balance and anomaly coverage |
| 2 | `value_distributions.png` | Value distributions per category — histogram and KDE |
| 3 | `category_boxplots.png` | Box plots — value distribution by category |
| 4 | `skewness_heatmap.png` | Skewness and stationarity heatmap — per-file profile |
| 5 | `anomaly_vs_normal.png` | Overlaid density comparison — 6 representative files |
| 6 | `time_series_gallery.png` | Time series gallery — 7 representative files |
| 7 | `acf_grid.png` | Autocorrelation function grid — 7 categories |
| 8 | `stationarity_summary.png` | Stationarity summary — ADF test results |
| 9 | `scale_comparison.png` | Scale comparison — mean vs std across all files |


## Key Findings (Summary)

1. **Scale span of 9 orders of magnitude** forces per-file relative scoring.
2. **89.7% stationarity** makes prefix-based causal calibration valid for most files; `w_local=48` handles the 6 non-stationary exceptions.
3. **Three distinct ACF regimes** (long-memory periodic, short-memory AR, near-white-noise) motivate multi-channel detection with both distributional and temporal channels.
4. **Anomalies span three separability regimes** — from clear value separation to distributional indistinguishability — requiring a detector that combines level, variance, and slope information.
5. **Skewness is domain-specific, not file-specific** — social media files are all extremely skewed, CPU files are near-symmetric — motivating domain-adaptive log-transform gating (skewness > 1.0).
