# Algorithm — Hybrid Anomaly Detector Pipeline

## Overview

Five-channel per-file self-adapting hybrid detector. Each file gets its own
seasonality, bandwidth core, and causal normalisation. Detection is a MAX-combination
of channel scores; the decision layer uses persist + cooldown debounce. A separate
streaming path (StreamingDetector) scores incrementally using a frozen warm-up baseline.

## 1. Batch Pipeline Entry Point

```
python -m detector.run_pipeline [seed] [tuned_params_json]
```

```
run_pipeline(seed, tuned_params)
│
├── IF seed is not None
│     np.random.seed(seed)
│     torch.manual_seed(seed)
│
├── Load combined_windows.json
│
├── split_by_window_count(labels_dict)
│     FOR each file:
│       IF len(windows) > 1  →  train_files   (35 files)
│       ELSE                 →  test_files    (23 files)
│
├── FOR each file in (train + test):
│     IF csv_path not found
│        → skip_files.append(key); CONTINUE
│
│     load_series(csv_path)     → df
│     parse label windows       → windows[]
│
│     TRY  extract_cache_entry(df, windows, base_params)
│     EXCEPT                    → skip_files; CONTINUE
│
├── IF tuned_params is None
│     → GRID SEARCH  (section 4)
│   ELSE
│     → use frozen tuned_params, skip grid
│
├── FOR each file: evaluate_params_on_cache(entry, k, persist)
│
├── compute_corpus_nab_standard()   → normalised NAB score [0–100]
├── compute_causal_results()        → fixed_threshold=0.01 forward-only
│
└── RETURN results dict
      (per-file: hits / windows / FAs / NAB / channel_sep / config)
```



## 2. Per-File Cache Build — `extract_cache_entry`

Runs once per file. Builds all channel score arrays and freezes them.

```
extract_cache_entry(df, windows, base_params)
│
├── Step 1 — Infer cadence
│     diffs = timestamp.diff().dt.total_seconds()
│     IF no diffs  → cadence = 5 min
│     ELSE         → cadence = mode(diffs) / 60
│
├── Step 2 — Normal mask
│     label_arr = False everywhere
│     FOR each (start, end) in windows:
│         mark rows in [start, end] as True (anomaly)
│     non_anom = ~label_arr
│
├── Step 3 — Seasonality detection  (section 3)
│     seas = detect_seasonality(values[non_anom], cadence)
│
├── Step 4 — Bandwidth engine fit  (section 5)
│     bw = BandwidthEngine(k, w_local)
│     bw.fit(values, seas["seasonal"], seas["period_steps"], non_anom)
│
├── Step 5 — Z-normalise transformed values
│     mu  = mean(bw.a_transformed[non_anom])
│     sd  = std(bw.a_transformed[non_anom])  (floor 1e-9)
│     z_vals = (a_transformed - mu) / sd
│
├── Step 6 — LSTM training on normal windows
│     normal_idx = np.where(non_anom)[0]
│     IF len(normal_idx) > HISTORY(24) + 50
│        AND make_windows(z_vals[normal_idx]) yields >= 50 samples
│        → train_forecaster(model, X, y, epochs=20, lr=1e-3)
│     ELSE
│        model stays untrained (zero outputs)
│
├── Step 7 — LSTM residuals on all windows
│     X_all, y_all = make_windows(z_vals)   (all rows, not just normal)
│     IF X_all is empty
│        residuals_z = zeros(n)
│     ELSE
│        residuals_z = |pred - actual|
│        pad NaN at head with zeros
│
├── Step 8 — Context-normalised LSTM score
│     _residual_local_spread(residuals_z, non_anom):
│       FOR each i in [0..n]:
│         win = residuals in [i-12 .. i+12]
│         IF normal points in window < 3
│            → use all points in window (no mask)
│         mad      = median(|win - median(win)|) × 1.4826
│         q_spread = max(p95(win) - p50(win), 0)
│         IF non_anom.sum() > 10
│            global_floor = 0.01 × (p95 - p5) of all residuals
│         ELSE
│            global_floor = 1e-9
│         spread[i] = max(mad, q_spread, global_floor, 1e-9)
│     r_ctx[i]   = residuals_z[i] / spread[i]
│     lstm_score = 1 - exp(-r_ctx)
│
├── Step 9 — Five channel score arrays
│
│   band_score:
│     IF chosen_core == "KDE"
│        → kde_band_score  (pre-computed in BandwidthEngine)
│     ELSE  (robust_MAD)
│        excursion = max(0, |a_transformed - centre| - k×spread) / spread
│        band_score = 1 - exp(-excursion)
│
│   var_score:
│     rolling_var  = series(a_transformed).rolling(6).var()
│     var_score    = bw.compute_excursion(rolling_var, non_anom)
│       IF context == "seasonal"  → phase-aligned MAD excursion
│       ELSE                      → rolling-window MAD excursion
│
│   slope_score:
│     diff_abs     = |diff(a_transformed)|
│     rolling_slope = series(diff_abs).rolling(6).mean()
│     slope_score  = bw.compute_excursion(rolling_slope, non_anom)
│
│   deseas_score:
│     IF seas["seasonal"]
│        deseas_dev   = |a_transformed - centre|
│        deseas_score = bw.compute_excursion(deseas_dev, non_anom)
│     ELSE
│        deseas_score = zeros(n)
│
│   lstm_score = r_ctx_score  (step 8)
│
└── RETURN cache entry dict + trained model
```


## 3. Seasonality Detection — `detect_seasonality`

```
detect_seasonality(values, cadence_minutes, strength_threshold=0.3)
│
├── IF n < 4
│     → {seasonal: False, period_steps: None, strength: 0.0}
│
├── detrended = values - running_median(values, max(5, n//20))
├── max_lag   = n // 2
│
├── acf = autocorrelation(detrended, max_lag)
├── peaks, props = find_peaks(acf[1:], height=0.1, distance=2)
│
├── IF no peaks found
│     → {seasonal: False, ...}
│
├── strength     = props["peak_heights"][0]
│   period_steps = lags[peaks[0]]
│
├── FFT cross-check:
│     fft_period = dominant FFT frequency → period in steps
│     IF fft_period is not None AND
│        |period_steps - fft_period| > max(3, 0.2 × period_steps)
│        → period_steps = fft_period   (FFT overrides ACF)
│
├── IF strength >= 0.3
│     → {seasonal: True,  period_steps: period_steps, ...}
│   ELSE
│     → {seasonal: False, period_steps: None, ...}
│
└── period_minutes = period_steps × cadence_minutes  (if seasonal)
```


## 4. Grid Search — Train-Only Hyperparameter Selection

Runs only when `tuned_params` is not provided.

```
Grid:
  k       ∈ {2.5, 3.0, 3.5, 4.0}       (band half-width in spread units)
  persist ∈ {1, 2, 3, 6, 12, 24}        (consecutive steps before alert)
  Total combos = 24

FOR each (k, persist) combo:
  FOR each train_file (not in skip_files):
    h, w, fa = evaluate_params_on_cache(entry, k, persist)
    total_hits += h
    total_fas  += fa

FA-ceiling frontier:
  FOR ceil in {0.5, 1.0, 2.0}:
    max_fas    = ceil × n_train_files
    candidates = [s | s.fas ≤ max_fas]
    IF candidates exist
       best = argmax(hits), tie-break: min(fas)
    ELSE
       best = argmin(fas) across all combos

chosen = frontier[1.0]   ← 1.0 FA/file ceiling
tuned_params = {k: chosen.k, persist_steps: chosen.persist, ...}
```


## 5. Bandwidth Engine — `BandwidthEngine.fit`

Builds the context-aware normal band. Runs inside `extract_cache_entry`.

```
BandwidthEngine.fit(values, seasonal, period_steps, normal_mask)
│
├── normal_vals  = values[normal_mask]
│   global_floor = 0.01 × (p95 - p5) of normal_vals   (if len > 10)
│
├── Log-transform gate:
│     skew_val = skew(normal_vals)
│     IF skew_val > 1.0 AND all(values >= 0)
│        use_log    = True
│        transformed = log(values + 1)
│     ELSE
│        use_log    = False
│        transformed = values
│
├── Context branch:
│     IF seasonal AND period_steps > 1
│        context = "seasonal"
│        phase_map[i % period_steps] = [i, ...]    (group by phase)
│        core_a  = _core_a_phase(transformed, phase_map)   ← robust MAD
│        core_b  = _core_b_phase(transformed, phase_map)   ← KDE
│     ELSE
│        context = "non_seasonal_rolling"
│        core_a  = _core_a_rolling(transformed, w=48)      ← robust MAD
│        core_b  = _core_b_rolling(transformed, w=48)      ← KDE
│
├── Core A — robust MAD (per-phase or rolling):
│     FOR each phase bucket / rolling window:
│       normal points only (fallback to all if < 2)
│       centre = median(normal_points)
│       mad    = median(|points - median|) × 1.4826
│       spread = max(mad, q_spread, global_floor, 1e-9)
│     excursion = max(0, |a - centre| - k×spread) / spread
│     score     = 1 - exp(-excursion)
│
├── Core B — KDE (per-phase or rolling):
│     IF phase has >= 5 normal points
│        kde = gaussian_kde(normal_points, bw="scott")
│        neg_log = -log(max(kde.evaluate(val), 1e-12))
│        normalise neg_log to [0, 1] over phase range
│        score[i] = neg_log_normalised
│     ELSE
│        score[i] = 0.0  (fallback to MAD centre/spread)
│
├── Self-selection:
│     a_sep = max(core_a.score) - p99(core_a.score)
│     b_sep = max(core_b.score) - p99(core_b.score)
│     IF b_sep > a_sep × 1.05
│        chosen_core = "KDE"
│     ELSE
│        chosen_core = "robust_MAD"
│
└── IF use_log:
      lo = exp(lo) - 1  (clip to ≥ 0)
      hi = exp(hi) - 1  (clip to ≥ 0)
```


## 6. Evaluation — `evaluate_params_on_cache`

Runs for every file at every (k, persist) combo during grid search,
and once per file with final tuned params.

```
evaluate_params_on_cache(entry, k, persist, enabled_channels)
│
├── Recompute band_score with chosen k
│
├── Filter to enabled_channels
│     default: ["band", "var", "slope", "deseas", "lstm"]
│
├── FOR each channel:
│     _per_channel_stats(score, non_anom):
│       max_norm = max(score[non_anom])
│       IF max_norm > 1e-6
│          normmax   = max_norm
│          threshold = max_norm × 1.001
│       ELSE
│          normmax   = max_norm
│          threshold = p99.9(score[non_anom]) + 1e-6
│
│     _causal_normmax(score, non_anom, window_ranges):
│       IF first_window_start > 0 AND prefix_normal_pts >= 5
│          → max(score) in [0 .. first_window_start] ∩ non_anom
│       ELSE
│          → max(score[non_anom])
│
├── Retrospective score (oracle — whole-file normmax):
│     _renormalize(channel_scores, normmax, n):
│       FOR each channel:
│         denom      = max(1 - normmax_ch, 0.1)   (floor prevents ÷ near-zero)
│         margin     = max(0, score_ch - normmax_ch)
│         normalised = margin / denom
│       combined[i] = MAX across all channels
│
├── Causal score (deployable — prefix-only normmax):
│     same _renormalize but with causal_normmax
│
├── _persist_and_debounce(channel_score, threshold, persist):
│     streak = 0
│     FOR each i:
│       IF score[i] >= threshold
│          streak += 1
│       ELSE
│          streak  = 0
│       persist_flag[i] = (streak >= persist)
│     debounce(persist_flags, cooldown=24):
│       FOR each i:
│         IF flag[i] AND (i - last_alert) > 24
│            alert[i]   = 1
│            last_alert = i
│
├── any_alert = OR across all channel debounced alerts
│
├── hits         = count(anomaly windows with ≥ 1 alert inside)
│   false_alarms = count(alerts that fall outside all windows)
│
└── RETURN hits, n_windows, false_alarms, thresholds,
           normmax, causal_normmax, channel_sep,
           retro_score, causal_score
```


## 7. NAB Scoring — `compute_nab_score` / `compute_corpus_nab_standard`

```
Per-file normalised NAB score:
  sweeper = Sweeper(probation=0.15, costs={TP:1.0, FP:0.11, FN:1.0})
  anom    = sweeper.calcSweepScore(timestamps, causal_score, limits)
  best    = max(score for all thresholds)

  null_score    = score of all-zero detector
  perfect_score = score of detector that covers every window exactly

  normalised = 100 × (best - null) / (perfect - null + 1e-9)

Corpus-level NAB (standard profile):
  Aggregate all per-file sweep scores into one list
  → single threshold sweep across the full corpus
  → same null / perfect normalisation
```


## 8. Streaming Path — `StreamingDetector`

Real-time scoring using a frozen warm-up baseline.
No BandwidthEngine re-fit ever occurs after fit.

```
StreamingDetector.ingest(timestamp, value)
│
├── buffer.append((ts, val))
│   _total_rows += 1
│
├── IF fitted == False AND len(buffer) >= warmup_n
│     _fit_on_buffer()
│       ├── _to_df()  → DataFrame from buffer
│       ├── cache_file(df, windows=[], params)
│       │     → full extract_cache_entry() with no label windows
│       ├── score_cache(entry, k, persist, ENABLED_CHANNELS)
│       │     → thresholds, causal_normmax
│       │
│       ├── FREEZE causal_normmax and thresholds
│       │     (never updated from anomalous data)
│       │
│       ├── Seed rolling windows from warm-up tail:
│       │     _band_window   = deque(last 48 transformed vals)
│       │     _var_window    = deque(last 6  transformed vals)
│       │     _slope_window  = deque(last 6  |diffs|)
│       │     _last_transformed = last transformed value
│       │
│       ├── Frozen warm-up stats:
│       │     rv_series       = rolling(6).var() over warm-up
│       │     _warmup_rv_max    = max(rv_series)
│       │     _warmup_rv_spread = MAD(rv_series) × 1.4826
│       │     rs_series       = rolling(6).mean(|diffs|) over warm-up
│       │     _warmup_rs_max    = max(rs_series)
│       │     _warmup_rs_spread = MAD(rs_series) × 1.4826
│       │
│       └── fitted = True
│
├── IF fitted
│     → _score_latest()   (section 8.1)
│   ELSE
│     → return None
```

### 8.1 `_score_latest` — Incremental Scoring

```
_score_latest()
│
├── (ts, val) = buffer[-1]
│
├── _transform(val):
│     IF _bw_use_log
│        → log1p(max(val, 0))
│     ELSE
│        → val
│
├── Update rolling windows:
│     diff = |new_val - _last_transformed|
│     _band_window.append(new_val)   (maxlen=48)
│     _var_window.append(new_val)    (maxlen=6)
│     _slope_window.append(diff)     (maxlen=6)
│     _last_transformed = new_val
│
├── band_s = _band_score_inc(new_val):
│     IF len(_band_window) < 3  → 0.0
│     centre    = median(_band_window)
│     mad       = median(|win - centre|) × 1.4826
│     spread    = max(mad, 1e-9)
│     excursion = max(0, |new_val - centre| - k×spread) / spread
│     → 1 - exp(-excursion)
│
├── var_s = _var_score_inc():
│     IF len(_var_window) < 2  → 0.0
│     rv        = var(_var_window)
│     excursion = max(0, rv - _warmup_rv_max) / _warmup_rv_spread
│     → 1 - exp(-excursion)
│
├── slope_s = _slope_score_inc():
│     IF len(_slope_window) < 1  → 0.0
│     rs        = mean(_slope_window)
│     excursion = max(0, rs - _warmup_rs_max) / _warmup_rs_spread
│     → 1 - exp(-excursion)
│
├── Renormalise with frozen causal_normmax:
│     FOR each channel ch in {band, var, slope}:
│       denom      = max(1 - causal_normmax[ch], 0.1)
│       margin     = max(0, score_ch - causal_normmax[ch])
│       normalised = margin / denom
│     score = MAX(normalised_band, normalised_var, normalised_slope)
│
├── Persist counter:
│     IF score >= 0.01
│        _consecutive_above += 1
│     ELSE
│        _consecutive_above  = 0
│
├── rows_since_last = _total_rows - _last_alert_row
│
├── IF _consecutive_above >= persist_steps
│      AND rows_since_last > 24  (cooldown)
│     _last_alert_row    = _total_rows
│     _consecutive_above = 0
│     → _build_alert_inc(ts, val, score, band_s, var_s, slope_s)
│       → append to _alerts
│       → return alert dict
│   ELSE
│     → return None
```


## 9. RCA Layer — `rcas_for_file`

Fires inside `_build_alert_inc` and the batch evaluation reports.

```
rcas_for_file(ch_scores, normmax, thresholds, combined, raw_vals, timestamps,
              alert_indices, combined_threshold=0.01)
│
├── IF alert_indices provided
│     FOR each idx:
│       walk backwards  while combined[i-1] >= threshold  → run_start
│       walk forwards   while combined[i+1] >= threshold  → run_end
│       peak_idx = argmax(combined[run_start:run_end])
│   ELSE
│     _find_alert_peaks(combined, threshold):
│       FOR each contiguous above-threshold run:
│         → peak index of run
│
├── FOR each peak_idx:
│     duration = run_end - run_start + 1
│
│     classify(ch_scores, normmax, raw_vals, peak_idx):
│       active = {}
│       FOR each channel:
│         IF score[i] > normmax[ch]
│            active.add(ch)
│            margin_ratio = min((score-normmax)/normmax, 10.0)
│
│       _direction(raw_vals, i):
│         before = raw_vals[i-3 : i]
│         after  = raw_vals[i   : i+3]
│         delta  = median(after) - median(before)
│         threshold_dir = 0.05 × (median_before + 1.0)
│         IF delta >  threshold_dir  →  +1  (up)
│         IF delta < -threshold_dir  →  -1  (down)
│         ELSE                       →   0  (flat)
│
│       ANOMALY_TYPES[frozenset(active)][direction]:
│         {band, slope, var} + up     → SPIKE
│         {band, slope, var} + down   → DROP
│         {band, slope}      + up     → SPIKE
│         {band, slope}      + down   → DROP
│         {band, var}        + up     → LEVEL_SHIFT_UP
│         {band, var}        + down   → LEVEL_SHIFT_DOWN
│         {band}             + up     → LEVEL_SHIFT_UP
│         {band}             + down   → LEVEL_SHIFT_DOWN
│         {var, slope}       + up     → PATTERN_SHIFT_UP
│         {var, slope}       + down   → PATTERN_SHIFT_DOWN
│         {var}              + down   → FLATLINE
│         {var}              + up/0   → VOLATILITY_BURST
│         {slope}            + up     → RAMP_UP
│         {slope}            + down   → RAMP_DOWN
│         {}                          → UNKNOWN
│
└── RETURN list of alert dicts:
      {timestamp, index, raw_value, type, severity_ratio,
       direction, pct_change, duration_rows,
       contributing_channels, active_channels, explanation}
```


## 10. Key Constants

| Constant | Value | Role |
|---|---|---|
| `k` | 3.0 | Band half-width in spread units |
| `persist_steps` | 1 | Consecutive above-threshold steps before alert fires |
| `COOLDOWN` | 24 rows (2h at 5-min) | Minimum gap between alerts |
| `w_local` | 48 rows (4h) | Rolling context window |
| `CHANNEL_VAR_WINDOW` | 6 rows (30 min) | Rolling variance window |
| `CHANNEL_SLOPE_WINDOW` | 6 rows (30 min) | Rolling slope window |
| `HISTORY` | 24 rows | LSTM input sequence length |
| `strength_threshold` | 0.3 | Minimum ACF peak height to declare seasonal |
| `FIXED_THRESHOLD` | 0.01 | Fixed operating point for streaming |
| `MAD_CONSTANT` | 1.4826 | Gaussian consistency factor: σ̂ = MAD × 1.4826 |
| `GLOBAL_FLOOR_COEFF` | 0.01 | Fraction of IQR used as minimum spread floor |
| `SKEW_THRESHOLD` | 1.0 | Skewness above which log1p transform is applied |
| `DENOM_FLOOR` | 0.1 | Minimum renormalisation denominator |
| `CAUSAL_PREFIX_MIN` | 5 | Minimum prefix normal points for causal normmax |
| `KDE_MIN_SAMPLES` | 5 | Minimum normal points to fit a KDE per phase |
| `CORE_SEP_MULTIPLIER` | 1.05 | KDE must beat MAD separability by this factor |
| `MARGIN_RATIO_CAP` | 10.0 | Maximum reportable margin ratio in RCA |
| `PROBATION_PERCENT` | 0.15 | Fraction of series excluded from NAB scoring |
| `FA_CHOSEN_CEILING` | 1.0 | FA per train file ceiling used to select params |


## 11. Decision Branch Summary

| Decision | Condition | Branch A | Branch B |
|---|---|---|---|
| Seed | `seed is not None` | set numpy + torch seed | no-op |
| File split | `len(windows) > 1` | train pool | test pool |
| Data transform | `skew > 1.0` AND `all(vals ≥ 0)` | log1p | identity |
| Bandwidth context | `seasonal AND period_steps > 1` | phase-aligned (per bucket) | rolling window (w=48) |
| Core selection | `KDE_sep > MAD_sep × 1.05` | KDE | robust MAD |
| LSTM training | `normal > 74 pts` AND `windows ≥ 50` | train 20 epochs | skip, zero residuals |
| Residual spread | `normal pts in window < 3` | use all pts in window | normal pts only |
| Deseas channel | `seasonal == True` | `\|val - centre\|` excursion | zeros |
| Global floor | `non_anom.sum() > 10` | 0.01 × (p95 − p5) | 1e-9 |
| Grid search | `tuned_params is None` | 24-combo search on train files | use frozen params |
| FA frontier | `candidates with fas ≤ max_fas exist` | best hit rate | fallback: min(fas) |
| Causal normmax | `prefix normal pts ≥ 5` | max of prefix scores | max of all normal scores |
| Persist counter | `score ≥ 0.01` | `consecutive += 1` | reset to 0 |
| Alert fire | `consecutive ≥ persist` AND `since_last > 24` | fire + cooldown reset | suppress |
| KDE phase fit | `normal pts in phase ≥ 5` | fit `gaussian_kde` | fallback to MAD score = 0 |
| RCA direction | `delta > 0.05 × (before + 1)` | +1 up | −1 down / 0 flat |
| RCA alert source | `alert_indices provided` | walk run boundaries | `_find_alert_peaks` |


## 12. Model Drift Handling

Model drift is the degradation in detection performance that occurs when the statistical
properties of the data change after the model has been calibrated. The system distinguishes
four independent drift phenomena and handles each through structural mechanisms rather than
explicit drift detection.


### 12.1 Taxonomy

| Type | Definition | Example |
|---|---|---|
| Concept drift | Permanent, abrupt shift in the data-generating distribution | CPU baseline steps from 20% to 60% after a deploy |
| Gradual / temporal drift | Slow, in-range, continuous change in timing or seasonal phase | Daily period stretches from 24h to 30h over weeks |
| Noise distribution shift | Background noise amplitude or shape changes significantly | SNR drops from 10 to 0.8 due to sensor degradation |
| ML model staleness | Trained weights become mismatched to current distribution | LSTM trained on pre-shift data applied to post-shift stream |


### 12.2 Type 1 — Concept Drift (Permanent Level Shift)

**Status: Handled**

The most operationally important type. A permanent baseline step fires transient alerts
for ~2–3 rows, then fully settles. The mechanism is structural:

```
Mechanism 1 — Rolling local context window (w_local = 48)

  centre[i] = median(a_transformed[ W_i ∩ non_anom ])
  where W_i = {j : |j − i| ≤ 24}

  After a level shift at row S:
    rows S to S+24  → window is mixed (pre- and post-shift data)
                       band score elevated but brief
    rows S+48+      → window dominated by post-shift data
                       centre[i] ≈ new baseline
                       |a[i] − centre[i]| ≈ noise only
                       band_score[i] ≈ 0
```

```
Mechanism 2 — Frozen causal_normmax (prefix-only threshold)

  causal_normmax[ch] = max(score[ch][0 : first_window_start] ∩ non_anom)

  Computed once. Never updated. After the shift:
    - The rolling window adapts centre → scores drop toward 0
    - The threshold stays calibrated to the pre-shift noise floor
    - Subsequent anomalies are still evaluated against the original
      normal level → sensitivity fully preserved
```

```
Mechanism 3 — Persist + debounce absorbs transition

  persist_steps = 1, COOLDOWN = 24

  Transient alerts from 2–3 transition rows are collapsed to zero
  by the debounce gate. A brief firing followed by silence produces
  no corpus-level alert.
```

**Empirical result (Test 3, 2026-05-31):**
- +2σ permanent level shift at row 500 (series of 2100 rows)
- Subsequent +4σ spike injected at row 1000
- Alerts in shift phase (rows 500–1000): **0**
- Subsequent spike detected at causal score: **0.998** (vs 1.000 unshifted baseline)
- Score at series end (last 48 rows): **0.000** — no residual false alarms


### 12.3 Type 2 — Gradual In-Range Timing / Phase Drift

**Status: Confirmed architectural miss**

A slow seasonal period stretch where no individual value leaves the normal amplitude
range at any timestep. The detector produces causal score = 0.000 throughout.

```
Root cause — rolling window tracks the drifting phase:

  For row i during phase drift:
    W_i = {j : j ∈ [i−24, i+24]}
    centre[i] ≈ median(a[W_i])        ← adapts to shifted phase
    |a[i] − centre[i]| ≈ noise only   ← excursion ≈ 0
    band_score[i] ≈ 0

  The same local-adaptive property that handles concept drift
  works against gradual temporal drift. The centre tracks the
  drift in lock-step, so there is never a detectable deviation.
```

The detector has no long-range temporal memory. It cannot compare the current
phase position against a long-baseline reference.

**Empirical result (Test 1, 2026-05-31):**
- Period stretched 288 → 360 steps over 1000 rows (83 hours)
- Band channel max in drift window: 0.8617 (threshold = 1.001 — never crossed)
- Max causal score throughout: **0.000**

**Why this is an accepted limitation, not a bug:**
SRE alerting targets magnitude and volatility anomalies. Gradual in-range timing drift
without any amplitude change does not constitute an actionable operational incident.
Silently adapting to a gradually shifting daily rhythm is preferable to raising a false
alarm that requires human investigation.

**What would be required to close this gap:**

| Approach | Mechanism |
|---|---|
| DTW template matching | Compare current window against clean prefix template using Dynamic Time Warping distance |
| Spectral phase tracker | Monitor FFT phase of a rolling window vs prefix ACF-estimated phase |
| Long-baseline template memory | Store 1 clean period from prefix; compute cross-correlation lag shift as anomaly signal |
| 5th "period-drift" channel | `|rolling_fft_period − prefix_period|` as an excursion score |

The fundamental constraint is that fixing this requires a window much larger than `w_local`,
which conflicts with the concept-drift settling requirement. No single window size handles both.


### 12.4 Type 3 — Noise Distribution Shift

**Status: Handled**

When background noise becomes heavy-tailed, bimodal, or high-variance, the KDE
auto-switch fires during `BandwidthEngine._self_select()`:

```
Self-selection criterion:

  sep_A = max(MAD_score)  − p99(MAD_score)    ← robust_MAD separability gap
  sep_B = max(KDE_score)  − p99(KDE_score)    ← KDE separability gap

  IF sep_B > 1.05 × sep_A
     chosen_core = "KDE"
  ELSE
     chosen_core = "robust_MAD"
```

```
Why KDE handles distribution shift:

  robust_MAD assumes near-Gaussian structure.
  KDE (Scott bandwidth) fits the empirical shape of the distribution.
  For heavy-tailed or bimodal noise:
    - KDE assigns lower pdf to the anomaly → higher −log(pdf)
    - KDE NLL is unbounded above → larger separability gap
    - sep_B > 1.05 × sep_A fires → auto-switch to KDE
    - Detection is preserved even when MAD would saturate
```

```
Score path under KDE:

  neg_log[i] = −log(max(KDE.evaluate(a[i]), 1e-12))
  normalised  = (neg_log − min) / range    → [0, 1] per phase/window
  kde_band_score[i] = normalised

  After _renormalize with near-zero causal_normmax:
    denom = max(1 − causal_normmax, 0.1)
    combined score can exceed 1.0
    → known code-hygiene item; score-neutral for rank-based NAB scoring
```

**Empirical result (Test 4a, 2026-05-31):**
- Noise σ × 5 (σ = 1.5), spike amplitude = 1.2, SNR = **0.8**
- Pre-registered expectation: MISS or degraded
- Actual: **Detected** via KDE auto-switch (peak causal score 11.875, 0 FAs)
- High noise suppressed seasonal strength below 0.3 → non-seasonal path → rolling KDE
- KDE's unbounded NLL produced high separability on the heavy-noise background


### 12.5 Type 4 — ML Model Staleness

**Status: Not applicable for active channels. Risk exists for LSTM (currently disabled).**

```
Active channels (band, var, slope, deseas):

  centre[i] = median(a_transformed[ W_i ∩ non_anom ])
  spread[i]  = robust_MAD(a_transformed[ W_i ∩ non_anom ])

  No weights. No cross-file accumulation. No stored statistics
  from previous runs. The "model" is always exactly current
  because it is re-derived from scratch on each execution.

  Traditional drift monitoring (PSI, KL divergence, shadow
  deployment, data drift detection) is not applicable.
```

```
LSTM channel (src/model.py — disabled in production):

  Architecture: LSTM(input=1, hidden=32, layers=1) + Linear(32→1)
  Training:     Adam, lr=1e-3, epochs=20
                on normal prefix windows only

  Risk: static weights trained on pre-shift data would produce
  large residuals on post-shift normal data → spurious LSTM scores.

  Mitigation built (not activated):
    train_forecaster_online() in src/training.py
      ONLINE_REFIT_EVERY  = 288 steps  (24h at 5-min cadence)
      ONLINE_REFIT_WINDOW = 864 steps  (72h window, warm-start)
      ONLINE_REFIT_EPOCHS = 5          (fast incremental update)
    Keeps weights ≤ 24h behind current distribution.
    Not exercised because LSTM was excluded from production config
    before the refit path was evaluated.
```

**Channel staleness matrix:**

| Channel | Persistent model | Staleness risk | Mitigation |
|---|---|---|---|
| band | No (rolling statistic) | None | Always fresh — re-derived every run |
| var | No (rolling statistic) | None | Always fresh |
| slope | No (rolling statistic) | None | Always fresh |
| deseas | No (rolling statistic) | None | Always fresh |
| LSTM | Yes (static weights) | Present if deployed | Online refit path built; not activated |


### 12.6 Calibration Collapse (Prefix-Length Constraint)

Not a drift type per se, but a related failure mode worth documenting.

```
Root cause:

  causal_normmax is estimated from the prefix (rows before first anomaly window).
  The 1 − exp(−excursion) transform saturates at 1.0 regardless of spike magnitude.

  Short prefix (< ~1 full period):
    Phase buckets have ≤ 1 normal observation.
    centre[i] and spread[i] estimates become unreliable.
    Band score saturates near 1.0 for normal rows.
    causal_normmax[band] → ~1.0
    threshold[band]      → ~1.001
    Spike score (also ≤ 1.0) < 1.001  →  invisible

  Zero prefix (anomaly at row 0):
    _causal_normmax has no prefix to estimate from.
    Falls back to max(score[non_anom]) over the whole file.
    This is retrospective (non-causal) — no warning is emitted.
    Detection degrades to ~0.133 vs 1.000 baseline.
```

**Empirical results:**
- Test 2a (50-row prefix, +4σ spike): peak causal score in window = **0.000** (complete miss)
- Test 2b (zero prefix, spike at row 0): peak causal score = **0.133** (non-causal fallback, no warning)

**Operational constraint:** The detector requires at least **one full period** of clean normal
data before the first anomaly. For 5-min cadence with daily seasonality, that is ≥ 288 rows
= 24 hours of clean baseline before the first incident.

**Pending fix (low-effort, high-visibility):** Add a `RuntimeWarning` in `_causal_normmax`
when the prefix fallback fires, so the non-causal estimate is surfaced to the caller rather
than silently degrading.

### 12.7 Drift Handling Summary

```
                          DRIFT TYPE
                              │
        ┌─────────────────────┼──────────────────────┐
        │                     │                      │
   Abrupt Level         Gradual / In-range      Noise / Shape
   Shift (Concept)      Timing Drift            Distribution
        │                     │                      │
        ▼                     ▼                      ▼
   HANDLED               MISS                  HANDLED
   Settles in ~48        score = 0.000          KDE auto-switch
   steps via             throughout.            fires at SNR=0.8.
   rolling window.       Architectural          No FAs.
   Subsequent spike      gap — requires
   @ 0.998, 0 FAs.       long-range memory.

                        CALIBRATION
                              │
        ┌─────────────────────┼──────────────────────┐
        │                     │                      │
   Full prefix          Short prefix           Zero prefix
   (≥ 1 period)         (< 1 period)           (no baseline)
        │                     │                      │
        ▼                     ▼                      ▼
   HANDLED               MISS                  DEGRADED
   causal_normmax         Threshold             Non-causal
   calibrated             saturates to          fallback.
   correctly.             ~1.001.               Silent.
                          Spike invisible.

                       ML STALENESS
                              │
        ┌─────────────────────┼──────────────────────┐
        │                     │                      │
   band/var/slope         LSTM (disabled)         LSTM (if enabled)
        │                     │                      │
        ▼                     ▼                      ▼
   NOT APPLICABLE         MOOT                  RISK EXISTS
   No weights.            Disabled in           Online refit
   Re-derives             v2.0.0.               path built
   every run.                                   (not activated).
```


## 13. File Map

```
detector/
  pipeline.py       — run_pipeline, extract_cache_entry, evaluate_params_on_cache,
                       compute_corpus_nab_standard, compute_causal_results,
                       DetectorPipeline (base class for streaming)
  bandwidth.py      — BandwidthEngine (MAD/KDE, self-select, log-gate)
  seasonality.py    — detect_seasonality (ACF + FFT cross-check)
  run_pipeline.py   — CLI entry point, summary printing, analysis report writer
  run_multi_seed.py — multi-seed sweep runner

src/
  enums.py          — single source of truth for all constants
  model.py          — LSTMForecaster (1-layer LSTM + linear head)
  training.py       — train_forecaster, compute_residuals, train_forecaster_online
  detector.py       — legacy: smooth, zscore_against_normal, debounce
  data.py           — load_series, add_anomaly_labels, chronological_split
  evaluation.py     — windows_hit helper
  plotting.py       — visualisation utilities

rca/
  engine/engine.py  — classify, extract_alert, rcas_for_file, summarize_alerts
  runner.py         — batch RCA runner over all files

simulator/
  streaming.py      — StreamingDetector (incremental scoring, no re-fit after fit)
  api.py            — FastAPI: /ingest /alerts /status /metrics /dashboard
  generator.py      — psutil poller, inject_spike via subprocess
  app.py            — target FastAPI app (port 8001, takes HTTP load)
  breaking_point.py — band channel load test (level-shift)
  strobe_load.py    — var channel load test  (volatility burst)
  ramp_load.py      — slope channel load test (gradual ramp)
  locustfile.py     — optional Locust web UI
```
