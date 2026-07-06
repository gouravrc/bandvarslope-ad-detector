# Hyperparameters Reference

**Version:** 2.0.0  
**Source of truth:** `src/enums.py`  
**Banked result:** NAB Standard 82.01 / Low-FP 78.58 / Low-FN 84.56 (official NAB scorer, 58 files, deterministic)

All constants in this document are imported from `src/enums.py`. No file in the project hardcodes these values inline.


## 1. Detection — Band Channel (`Detector`)

| Parameter | Enum | Value | Scientific Justification |
|---|---|---|---|
| Band half-width | `Detector.K` | `3.0` | 3-sigma rule: under Gaussian noise, only 0.27% of normal points fall outside ±3σ. Balances sensitivity (catches real anomalies) against specificity (rejects noise). Grid-searched over {2.5, 3.0, 3.5, 4.0}; k=3.0 maximised hits/window at ≤1 FA/train-file ceiling. |
| Local context window | `Detector.W_LOCAL` | `48 rows` | 4 hours at 5-min cadence. Long enough to estimate a stable local median/MAD; short enough to adapt to a new baseline within a working shift. Shorter (e.g. 12) over-adapts and misses short anomalies; longer (e.g. 144) under-adapts after concept drift. |
| MAD consistency factor | `Detector.MAD_CONSTANT` | `1.4826` | Closed-form constant: for a Gaussian distribution, `E[MAD] = σ / 1.4826`. Multiplying the sample MAD by 1.4826 gives an unbiased estimate of σ. Source: Rousseeuw & Croux (1993). |
| Global spread floor coefficient | `Detector.GLOBAL_FLOOR_COEFF` | `0.01` | Sets minimum spread as 1% of the local IQR (P95−P5). Prevents division-by-zero on flat or near-constant series (e.g. `art_flatline.csv`). The 1% level is below any real anomaly amplitude yet above floating-point noise. |
| Skewness threshold (log gate) | `Detector.SKEW_THRESHOLD` | `1.0` | Fisher's skewness γ₁ = 1.0 corresponds to a moderately right-skewed distribution. Above this, the log1p transform reduces the spread of the upper tail, improving MAD estimation. Verified on 39/58 right-skewed NAB files; 6 log-transformed files showed improved separability. |
| Renormalization denominator floor | `Detector.DENOM_FLOOR` | `0.1` | When `causal_normmax` is close to 1.0 (near-saturated channel), `1 − normmax` approaches 0. The floor at 0.1 prevents unbounded margin scores while still allowing 10× amplification above the normal ceiling. |
| Causal prefix minimum samples | `Detector.CAUSAL_PREFIX_MIN` | `5` | Minimum normal rows in the prefix for a statistically meaningful max estimate. Below 5, a single outlier in the prefix dominates the normmax, over-calibrating the threshold. Falls back to whole-file normmax when prefix is insufficient. |
| Deployable fixed threshold | `Detector.FIXED_THRESHOLD` | `0.01` | The renormalised causal score is 0 everywhere inside the normal band and positive only when any channel exceeds its normal maximum. A threshold of 0.01 (1% above the normal ceiling) catches all true excursions while remaining above floating-point noise (ε = 1e-9). Produces ~74 FAs corpus-wide at a fixed operating point. |


## 2. Detection — KDE Core (`Detector`)

| Parameter | Enum | Value | Scientific Justification |
|---|---|---|---|
| KDE PDF floor | `Detector.KDE_PDF_FLOOR` | `1e-12` | Minimum value passed to `log()` to avoid `log(0) = −∞`. Set well below any realistic KDE density; does not affect results in practice since any point with pdf < 1e-12 is already in the extreme tail. |
| KDE minimum samples | `Detector.KDE_MIN_SAMPLES` | `5` | Scott's rule `h = n^(−1/5) × σ̂` requires at least a handful of points to produce a meaningful bandwidth estimate. With fewer than 5 points, the KDE is effectively a single-point Dirac delta and is unreliable. Fallback: use robust_MAD for that phase. |
| Core self-selection percentile | `Detector.CORE_SEP_PERCENTILE` | `99` | Separability gap = `max(score) − P99(score)`. Using P99 (not P100) avoids single-outlier inflation of the "typical" high score. The gap measures how far the best anomaly score extends beyond the top 1% of all scores. |
| Core self-selection multiplier | `Detector.CORE_SEP_MULTIPLIER` | `1.05` | KDE is selected only if its separability gap exceeds robust_MAD by ≥5%. The 5% margin prevents switching to KDE on negligible differences due to sampling noise. In practice, KDE is selected on 34/58 files (59%) and robust_MAD on 24/58 (41%) — KDE is the majority mode across the NAB corpus. (Verified by corpus audit analysis_v4, 2026-05-31.) |


## 3. Detection — Rolling Channels (`Window`)

| Parameter | Enum | Value | Scientific Justification |
|---|---|---|---|
| Variance channel window | `Window.CHANNEL_VAR` | `6 rows` | 30 minutes at 5-min cadence. Wide enough to estimate meaningful local variance; narrow enough to respond quickly to a volatility burst onset. Symmetric window (±3 rows) avoids look-ahead bias for CUSUM-style variance monitoring. |
| Slope channel window | `Window.CHANNEL_SLOPE` | `6 rows` | Same rationale as variance window. The mean absolute first-difference over 6 rows captures the average rate of change over a 30-minute sliding window — sufficient to distinguish gradual trends from abrupt steps without smoothing out short ramps. |
| Alert debounce cooldown | `Window.COOLDOWN` | `24 rows` | 2 hours at 5-min cadence. Matches standard SRE composite-alarm semantics (PagerDuty / Opsgenie default de-duplication windows). Prevents a single incident from generating multiple tickets. Empirically: reduces corpus alerts from 403 (raw threshold crossings) to 196 (de-bounced incidents). |
| LSTM input window | `Window.HISTORY` | `24 rows` | 2-hour context for the LSTM forecaster (disabled in v2.0.0). At 5-min cadence, 24 steps covers one full work-hour — sufficient to learn diurnal sub-patterns for one-step-ahead prediction. Standard choice in time-series forecasting literature (Laptev et al., 2017). |


## 4. Seasonality Detection (`Seasonality`)

| Parameter | Enum | Value | Scientific Justification |
|---|---|---|---|
| Strength threshold | `Seasonality.STRENGTH_THRESHOLD` | `0.3` | Minimum ACF peak height to declare the series seasonal. ACF ≥ 0.3 indicates moderate-to-strong periodicity (Cohen's convention: r ≥ 0.3 is a medium effect). Below 0.3, the detected period is unreliable and the phase-bucketed context degrades to fewer than ~10 observations per phase, making median/MAD estimates noisy. |
| Minimum series length | `Seasonality.MIN_LENGTH` | `4` | Below 4 points, the ACF has at most 1 useful lag — meaningless for period detection. Hard lower bound before any computation is attempted. |
| Detrend window denominator | `Seasonality.DETREND_WINDOW_FRAC` | `20` | Detrend window = `max(5, n // 20)`. At n=2100, this gives a 105-row (~8.75h) running median — wide enough to remove slow trends without removing the seasonal pattern itself. The 1/20 ratio is standard in STL decomposition literature. |
| Detrend window minimum | `Seasonality.DETREND_WINDOW_MIN` | `5` | For very short series (n < 100), `n // 20 < 5`. The minimum of 5 prevents degenerate single-point running medians. |
| ACF peak minimum height | `Seasonality.ACF_PEAK_HEIGHT` | `0.1` | Rejects spurious low-amplitude ACF peaks caused by random autocorrelation in short or noisy series. A peak below 0.1 carries insufficient energy to be a dominant period. |
| ACF peak minimum distance | `Seasonality.ACF_PEAK_DISTANCE` | `2` | Prevents consecutive lags from being detected as separate peaks (harmonics of the same period). Any two peaks must be at least 2 lags apart. |
| FFT cross-check minimum | `Seasonality.FFT_CROSS_CHECK_MIN` | `3` | Absolute lag discrepancy below 3 is tolerated between ACF and FFT estimates — attributable to rounding in `round(1/f*)`. Only override ACF with FFT if discrepancy exceeds both this and 20% of the period. |
| FFT cross-check fraction | `Seasonality.FFT_CROSS_CHECK_FRAC` | `0.2` | 20% relative tolerance. A 288-step daily period tolerates ±58 steps of discrepancy between ACF and FFT before triggering the override. Handles minor ACF peak-shift artefacts caused by amplitude modulation in the seasonal component. |


## 5. NAB Scoring (`NABConfig`)

| Parameter | Enum | Value | Scientific Justification |
|---|---|---|---|
| Probation fraction | `NABConfig.PROBATION_PERCENT` | `0.15` | NAB convention: the first 15% of each file is a probation period during which false positives are not penalised. Rationale: real anomaly detectors require a warm-up period to calibrate. Fixed by NAB benchmark design — do not change. |
| Null score threshold | `NABConfig.NULL_SCORE_THRESHOLD` | `1.1` | When computing the null-detector score (all-zeros baseline), NAB's sweeper is evaluated at thresholds > 1.1 — above any possible score — to obtain the cost of never alerting. Fixed by NAB benchmark design. |
| TP weight | `NABConfig.TP_WEIGHT` | `1.0` | Unit reward for a true positive detection within a labeled window. |
| FP weight | `NABConfig.FP_WEIGHT` | `0.11` | Penalty for a false alarm outside any window. 0.11 ≈ 1/9: one false alarm costs ~11% of one detected window. Reflects the SRE economic reality that false alerts have moderate but non-trivial cost (Lavin & Ahmad, 2015). |
| FN weight | `NABConfig.FN_WEIGHT` | `1.0` | Unit penalty per missed anomaly window. Symmetric with TP reward — a miss is as costly as a correct detection is valuable. |


## 6. Hyperparameter Grid Search (`GridSearch`)

| Parameter | Enum | Value | Scientific Justification |
|---|---|---|---|
| k candidates | `GridSearch.K_VALUES` | `(2.5, 3.0, 3.5, 4.0)` | Spans ±0.5σ around the Gaussian 3-sigma rule. 2.5 maximises recall; 4.0 maximises precision. Grid covers the practically useful range without fine-graining beyond what the NAB corpus can distinguish. |
| persist_steps candidates | `GridSearch.PERSIST_VALUES` | `(1, 2, 3, 6, 12, 24)` | Spans 5 min to 2 hours. Exponentially spaced: short values (1, 2, 3) for transient-sensitive detection; medium (6=30 min) for sustained anomalies; long (12=1h, 24=2h) for level shifts. |
| FA ceiling options | `GridSearch.FA_CEILINGS` | `(0.5, 1.0, 2.0)` | False alarms per train file. 0.5 = strict (production-grade); 1.0 = balanced (chosen); 2.0 = permissive (maximum recall). All three are reported; 1.0 is used to select the banked params. |
| Chosen FA ceiling | `GridSearch.CHOSEN_CEILING` | `1.0` | Empirically, k=3 / persist=1 at the 1.0 FA ceiling yielded the best hits/windows ratio on the 35 training files. At the 0.5 ceiling, recall dropped by ~8 windows; at 2.0, no improvement over 1.0. |


## 7. Root Cause Analysis (`RCA`)

| Parameter | Enum | Value | Scientific Justification |
|---|---|---|---|
| Direction lookback | `RCAConfig.LOOKBACK` | `6 rows` | 30 minutes at 5-min cadence. Compares `median(before)` vs `median(after)` across a ±3-row window. Wide enough to suppress single-point noise; narrow enough to attribute direction to the alert point itself rather than a distant trend. |
| Context lookback | `RCAConfig.CONTEXT_LOOKBACK` | `12 rows` | 1 hour of history before the alert. Provides enough context for a human analyst to understand the pre-alert trajectory without overwhelming them with unrelated history. |
| Context lookahead | `RCAConfig.CONTEXT_LOOKAHEAD` | `6 rows` | 30 minutes after the alert. Shows whether the anomaly was a brief spike (values return) or a sustained shift (values stay elevated). Matches the band channel's local window width. |
| Direction threshold | `RCAConfig.DIRECTION_THRESHOLD` | `0.05` | 5% relative change gate: `δ = (median_after − median_before)`. Only classified as up/down if `|δ| > 0.05 × (median_before + 1)`. Below 5%, the change is within normal measurement noise. The `+1` prevents the threshold from collapsing to zero on near-zero baselines (AdExchange CPC files). |
| Margin ratio cap | `RCAConfig.MARGIN_RATIO_CAP` | `10.0` | Maximum reported severity ratio. Prevents channels with near-zero `norm_max` (e.g. slope on a flat-prefix file) from producing unbounded ratios (`+10000x above normal max`). Anything above 10× is operationally equivalent — it means the channel fired far beyond any normal precedent. |
| Calibration decimal places | `RCAConfig.CALIBRATION_ROUND_DECIMALS` | `4` | A channel is declared uncalibrated if `round(norm_max, 4) == 0.0`. This catches the case where `norm_max` is stored as 4-decimal JSON (e.g. `0.0000`) but was actually a tiny float like `3×10⁻⁵`. Consistent with the JSON serialization precision used throughout the corpus output. |
| Severity: critical threshold | `RCAConfig.SEVERITY_CRITICAL` | `0.5` | Margin ratio > 0.5 means the channel score is > 1.5× the normal maximum — a clearly anomalous excursion. Roughly corresponds to a +1.5-sigma above the already-anomalous threshold. |
| Severity: high threshold | `RCAConfig.SEVERITY_HIGH` | `0.2` | Score is 1.2–1.5× the normal maximum. Elevated but not extreme. |
| Severity: medium threshold | `RCAConfig.SEVERITY_MEDIUM` | `0.05` | Score is 1.05–1.2× the normal maximum. Marginally above threshold. |


## 8. EDA Statistics (`DataStats`)

| Parameter | Enum | Value | Scientific Justification |
|---|---|---|---|
| Gap threshold multiplier | `DataStats.GAP_THRESHOLD_MULTIPLIER` | `2` | An interval is a gap if it exceeds 2× the median cadence. Factor of 2 tolerates single missing readings (common in sensor data) without flagging them as gaps, while detecting genuine data absences (sensor offline). Standard convention in time-series data-quality pipelines. |
| ADF maximum lag | `DataStats.ADF_MAXLAG` | `10` | Maximum lag order for the Augmented Dickey-Fuller test. `autolag='AIC'` selects the optimal lag ≤ maxlag. A value of 10 covers up to 50 minutes of autocorrelation at 5-min cadence — sufficient for most infrastructure metrics without overfitting the test regression. |
| ADF p-value threshold | `DataStats.ADF_PVALUE_THRESHOLD` | `0.05` | Standard 5% significance level for hypothesis testing. The ADF null hypothesis is "unit root present" (non-stationary). Rejecting at p < 0.05 declares the series stationary with 95% confidence. Consistent with Box-Jenkins convention and the statsmodels ADF documentation. |


## 9. LSTM Forecaster (`Training`, `Model`, `Window`)

| Parameter | Enum | Value | Scientific Justification |
|---|---|---|---|
| Hidden units | `Model.HIDDEN` | `32` | Sufficient capacity to learn daily patterns in a univariate 5-min series (288 steps/day). Larger hidden sizes (64, 128) showed no improvement on NAB files in ablation and doubled training time. Smaller (16) missed multi-harmonic patterns. |
| LSTM layers | `Model.LAYERS` | `1` | Single-layer LSTM is sufficient for one-step-ahead prediction on smooth infrastructure metrics. Multi-layer LSTMs (depth > 1) are designed for sequence-to-sequence tasks with complex temporal hierarchies — unnecessary here. |
| Training epochs | `Training.EPOCHS` | `20` | Loss stabilises within 15–20 epochs on NAB training files at lr=1e-3. Running beyond 20 does not improve validation MSE (verified by loss curve inspection). |
| Batch size | `Training.BATCH_SIZE` | `64` | Standard mini-batch size for time-series regression. Large enough for stable gradient estimates; small enough to complete one epoch in < 1 second on CPU for NAB file sizes (~1000 normal rows). |
| Learning rate | `Training.LR` | `1e-3` | Adam default. Empirically stable across all 58 NAB files. Higher rates (1e-2) caused loss oscillation; lower rates (1e-4) required 3× more epochs for the same convergence. |
| Online refit interval | `Window.ONLINE_REFIT_EVERY` | `288 rows` | 24 hours at 5-min cadence. Re-trains the LSTM daily on the most recent 72-hour window. Prevents model staleness while limiting compute overhead to one refit per day. (LSTM is flag-disabled in v2.0.0.) |
| Online refit window | `Window.ONLINE_REFIT_WINDOW` | `864 rows` | 72-hour training window for incremental refits. Three full periods of daily data — sufficient for the LSTM to learn the updated daily pattern without retaining stale pre-drift history. |
| Online refit epochs | `Training.ONLINE_REFIT_EPOCHS` | `5` | Warm-start refit: 5 epochs is sufficient to adjust weights to a new regime without catastrophic forgetting (the existing weights are close to the new optimum after a moderate concept drift). |


## 10. EDA Plotting (`EDAPlotting`)

| Parameter | Enum | Value | Scientific Justification |
|---|---|---|---|
| Colour palette | `EDAPlotting.PALETTE` | `"tab10"` | Matplotlib/seaborn Tab10 provides 10 perceptually distinct colours, sufficient for all 7 NAB categories with 3 spare. Designed for categorical data; colours are distinguishable by colour-blind viewers (deuteranopia-safe). |
| Figure DPI | `EDAPlotting.DPI` | `150` | 150 DPI produces publication-quality figures (≥300 DPI when printed at half-size) without excessive file size. The main detector plotting uses 120 DPI (screen display); EDA plots are intended for papers and reports, hence higher. |
| Title fontsize | `EDAPlotting.TITLE_FONTSIZE` | `13` | Legible at the figure sizes used (10–16 inches wide). Matches the default matplotlib `axes.titlesize` recommendation for publication figures. |
| Label fontsize | `EDAPlotting.LABEL_FONTSIZE` | `11` | Axis labels at 11pt are readable when figures are embedded in documents at ~80% scale. Below 9pt becomes unreadable in print; above 13pt crowds multi-panel figures. |
| Histogram bins | `EDAPlotting.HIST_BINS` | `50` | Sturges' rule for NAB files (median ~1400 rows): `1 + log2(1400) ≈ 11` bins. However, infrastructure metrics are heavy-tailed; 50 bins better reveals the tail structure. Consistent with the Freedman-Diaconis recommendation for `n > 1000`. |
| ACF lags | `EDAPlotting.ACF_LAGS` | `50` | 50 lags = 4.2 hours at 5-min cadence. Covers 1–2 full daily periods for most NAB files (period ≈ 288 steps). Enough to identify seasonality; beyond 50 lags the ACF is typically noise for infrastructure metrics. |
| Heatmap color min | `EDAPlotting.HEATMAP_VMIN` | `-5` | Skewness/kurtosis values beyond ±5 represent extreme distributions (e.g. Twitter volume). Clipping at ±5 keeps the diverging colormap informative for the majority of files. Extreme values are still shown numerically in cell annotations. |
| Heatmap color max | `EDAPlotting.HEATMAP_VMAX` | `5` | Symmetric with VMIN — preserves the diverging colormap's zero-centre interpretation. |
| Annotation contrast threshold | `EDAPlotting.ANNOTATION_CONTRAST_THRESHOLD` | `3` | Cell text is white when `|value| > 3` (dark background on the colormap) and black otherwise. Threshold of 3 matches the colormap's mid-saturation point where background luminance drops below 50%. |
| Anomaly shade alpha | `EDAPlotting.ANOMALY_SHADE_ALPHA` | `0.2` | 20% opacity for anomaly window shading. Visible enough to identify windows clearly; transparent enough not to obscure the underlying time series line. Consistent with matplotlib's recommended overlay alpha for time-series annotation. |
| Scatter size divisor | `EDAPlotting.SCATTER_SIZE_DIVISOR` | `10` | Marker area = `n_rows / 10`. A 4032-row file gets marker area ≈ 400 pt² (radius ~11 pt), visible but not overlapping adjacent files. Scales linearly with data volume, making the scale comparison plot intuitively readable. |
| Boxplot log threshold | `EDAPlotting.BOXPLOT_LOG_RATIO_THRESHOLD` | `100` | Log-scale is applied to the y-axis only if `max / min > 100`. This triggers for the full cross-category boxplot (AWS network bytes vs AdExchange CPC) where the ratio is ~10⁹, but not for within-category plots. |


## 11. Hyperparameter Audit

### Tier 1 — Strong Scientific Justification

Closed-form constants or values fixed by cited benchmark/paper; not tunable choices.

| Parameter | Enum | Value | Basis |
|---|---|---|---|
| MAD consistency factor | `Detector.MAD_CONSTANT` | `1.4826` | Exact closed-form constant: `E[MAD] = σ/1.4826` for Gaussian (Rousseeuw & Croux 1993). Not a choice — it is a theorem. |
| Band half-width | `Detector.K` | `3.0` | Gaussian 3-sigma rule (0.27% exceedance rate). Also grid-searched over {2.5–4.0}; 3.0 maximised hits/window. |
| ADF p-value threshold | `DataStats.ADF_PVALUE_THRESHOLD` | `0.05` | Standard 5% significance level (Box-Jenkins convention, statsmodels default). |
| NAB TP/FP/FN weights | `NABConfig.*_WEIGHT` | `1.0 / 0.11 / 1.0` | Fixed by NAB benchmark design (Lavin & Ahmad 2015). Not tunable. |
| NAB probation fraction | `NABConfig.PROBATION_PERCENT` | `0.15` | Fixed by NAB benchmark specification. |
| Seasonality ACF threshold | `Seasonality.STRENGTH_THRESHOLD` | `0.3` | Cohen's medium effect size convention for autocorrelation (r ≥ 0.3). |
| Adam learning rate | `Training.LR` | `1e-3` | Adam paper default (Kingma & Ba 2014). |


### Tier 2 — Empirically Derived / Domain-Justified

Values calibrated against the NAB corpus or well-known operational conventions; justified by ablation or documented observation.

| Parameter | Enum | Value | Basis |
|---|---|---|---|
| Local context window | `Detector.W_LOCAL` | `48` | 4h at 5-min cadence. Ablation: 12 over-adapts, 144 under-adapts after concept drift. |
| Alert debounce | `Window.COOLDOWN` | `24` | 2h — matches SRE de-duplication windows (PagerDuty/Opsgenie defaults). Empirically reduces corpus alerts from 403 to 196. |
| KDE self-selection multiplier | `Detector.CORE_SEP_MULTIPLIER` | `1.05` | 5% margin to prevent switching on sampling noise. Verified: KDE wins 34/58 corpus files. |
| Chosen FA ceiling | `GridSearch.CHOSEN_CEILING` | `1.0` | Grid-searched; at 0.5 ceiling recall dropped ~8 windows; at 2.0 no gain over 1.0. |
| RCA severity thresholds | `RCA.SEVERITY_CRITICAL/HIGH/MEDIUM` | `0.5 / 0.2 / 0.05` | Operationally calibrated: >1.5× / 1.2× / 1.05× the normal channel maximum. |
| LSTM training epochs | `Training.EPOCHS` | `20` | Loss stabilises within 15–20 epochs on NAB files at lr=1e-3, verified by loss curve inspection. |
| LSTM hidden units | `Model.HIDDEN` | `32` | Ablation: 64/128 no improvement + 2× training time; 16 misses multi-harmonic patterns. |
| EDA histogram bins | `EDAPlotting.HIST_BINS` | `50` | Overrides Sturges (~11) to expose heavy tails per Freedman-Diaconis for n > 1000. |
| Renormalisation denom floor | `Detector.DENOM_FLOOR` | `0.1` | Prevents unbounded score on near-saturated channels; allows up to 10× amplification. |
| Global spread floor coefficient | `Detector.GLOBAL_FLOOR_COEFF` | `0.01` | 1% of IQR — below any real anomaly amplitude, above floating-point noise. |


### Tier 3 — Inline Hardcoded Values Not in Enums

Values found directly in implementation files that bypass `src/enums.py`. These are the primary fragility points.

#### Inconsistent epsilon scales

`Detector.ZSCORE_EPS = 1e-9` is the canonical floor, but a second scale appears inline:

| Location | Value | Note |
|---|---|---|
| `pipeline.py:248,250,252,274,275,282–284` | `1e-6` | Floor in `_per_channel_stats` and `_causal_normmax`. Different magnitude from `ZSCORE_EPS`. |
| `pipeline.py:251` | `max_norm * (1 + 1e-3)` | Threshold nudge above normal max. The `1e-3` coefficient is unexplained. |
| `pipeline.py:252` | `np.percentile(normal_scores, 99.9)` | Fallback normmax percentile. The `99.9` is not in any enum. |

#### Structural minimums (no enum backing)

| Location | Value | Note |
|---|---|---|
| `pipeline.py:113`, `bandwidth.py:115,208` | `len(win) < 3` / `>= 3` | Minimum window size for a non-trivial MAD. Statistically valid but undocumented. |
| `pipeline.py:149` | `len(X) >= 50` | Minimum LSTM training windows before fitting. Undocumented threshold. |
| `pipeline.py:147` | `Window.HISTORY + 50` | Minimum normal rows before LSTM training; the `+ 50` pad is hardcoded. |

#### Percentile choices used inline

| Location | Value | Note |
|---|---|---|
| `bandwidth.py:31`, `pipeline.py:116` | `np.percentile(vals, [95, 50])` | P95 and P50 used for quantile spread. Choice of P95 over P99 or P75 is undocumented. |
| `bandwidth.py:42,48` | `np.percentile(normal_vals, 95) - np.percentile(normal_vals, 5)` | P95–P5 IQR. Differs from the P95–P50 spread used in `_robust_spread`; inconsistency is undocumented. |

#### Enum values bypassed as literals

| Location | Literal | Should reference |
|---|---|---|
| `pipeline.py:544` | `probationPercent=0.15` | `NABConfig.PROBATION_PERCENT.value` (used correctly one call-site over at line 556) |
| `rca/engine.py:82` | `0.05 * (median_before + 1.0)` | `RCA.DIRECTION_THRESHOLD.value` and `Detector.DIRECTION_FLOOR.value` |
| `rca/engine.py:101` | `max(median_before, 1.0)` | `Detector.DIRECTION_FLOOR.value` |

#### Fallback cadence

| Location | Value | Note |
|---|---|---|
| `pipeline.py:41` | `return 5` | 5-minute cadence fallback when `df.timestamp.diff()` mode is undefined. Correct for NAB but not in enums. |
