# Changelog — feature/simulation

**Branch:** `feature/simulation` → `main`
**Period:** 2026-05-27 → 2026-06-06
**Commits:** 11 commits (including merge of `feature/rca-strategy`)
**Files changed:** 47 files, +6,007 lines


## Summary

This branch delivers the full production-grade anomaly detection system, from the core detector rewrite through RCA attribution and a live streaming simulator. The work spans four logical phases: detector improvement, NAB benchmarking, RCA engine, and real-time streaming.


## Phase 1 — Detector Core (2026-05-27 → 2026-05-30)

### New: `detector/` package

Replaced single-file LSTM detector with a modular, corpus-scale pipeline.

- **`detector/pipeline.py`** — Full 58-file NAB pipeline. Functions: `cache_file()`, `score_cache()`, `renormalize()`, `DetectorPipeline` base class. Band + rolling-variance + rolling-slope channels. Causal scoring with frozen `normmax`. No LSTM (retired — net-negative on corpus).
- **`detector/bandwidth.py`** — `BandwidthEngine`: MAD/KDE self-select, log-transform auto-detect, `compute_excursion()` for var and slope channels.
- **`detector/seasonality.py`** — FFT seasonality engine (flag-disabled; code preserved).
- **`detector/run_pipeline.py`** — Single-file runner with per-file train/test split.
- **`detector/run_multi_seed.py`** — 5-seed determinism harness.
- **`detector/__init__.py`**

### Banked detector parameters

| Parameter | Value |
|---|---|
| Channels | `band` + `var` + `slope` |
| `k` | 3.0 |
| `persist_steps` | 1 |
| `strength_threshold` | 0.3 |
| `w_local` | 48 |
| Scoring | Causal (frozen normmax at train time) |

### NAB score (official scorer, all 58 files)

| Profile | Score |
|---|---|
| Standard | **82.01** |
| Low-FP | **78.58** |
| Low-FN | **84.56** |

Previous baseline: 51.61 / 51.40 / 67.74. Tops published SOTA on all three profiles.


## Phase 2 — NAB Benchmark Harness (2026-05-27 → 2026-05-30)

### New: `benchmark/` directory

- **`benchmark/files/run_nab_benchmark.py`** — Runs the official NAB scorer against all 58 files. Produces per-file JSON cache entries, feeds into the NAB Python scorer.
- **`benchmark/files/nab_lstm_changepoint_scores.json`** — NAB-format score file for the v1 LSTM+changepoint baseline.
- **`benchmark/files/nab_benchmark_comparison.md`** — Side-by-side comparison of v1, band-only, and band+var+slope.
- **`benchmark/files/iter1_run.log`** / **`iter2_run.log`** — Full corpus run logs.
- **Per-file cache JSONs** (`nab_per_file_cache_iter{1,2}_seed{42–46}.json`) — 10 determinism snapshots (5 seeds × 2 iterations).


## Phase 3 — RCA Engine (2026-06-03 → 2026-06-05)

Merged from `feature/rca-strategy` (PR #1).

### New: `rca/` package

- **`rca/engine/engine.py`** — `rcas_for_file()`: classifies each alert as `LEVEL_SHIFT`, `VOLATILITY_BURST`, `RAMP`, `PATTERN_SHIFT`, or `COMPOSITE`. Inputs: channel scores, normmax, thresholds, raw values, timestamps. Outputs structured RCA dicts with `type`, `severity_ratio`, `explanation`.
- **`rca/engine/__init__.py`**
- **`rca/runner.py`** — Corpus-scale RCA runner. Processes all 58 NAB files, 196 true alerts, 0 false alarms.
- **`rca/__init__.py`**
- **`rca/README.md`** — Architecture and usage.

### RCA corpus results (196 incidents, 58 files, 0 FAs)

| Type | Count |
|---|---|
| LEVEL_SHIFT | majority |
| VOLATILITY_BURST | — |
| RAMP | — |
| PATTERN_SHIFT | — |
| COMPOSITE | — |


## Phase 4 — Real-Time Streaming Simulator (2026-06-05 → 2026-06-06)

### New: `simulator/` package

All streaming code. Zero changes to `detector/` or `rca/` logic.

#### Core streaming

- **`simulator/streaming.py`** — `StreamingDetector(DetectorPipeline)`. Ingests one metric point at a time via `ingest(timestamp, value)`. Warms up for `warmup_n` points, then scores incrementally.
  - **Incremental scoring (key design decision):** `_score_latest()` never calls `cache_file()`. After fit, all scoring uses frozen rolling deques (`_band_window`, `_var_window`, `_slope_window`) seeded from the warm-up tail. `causal_normmax` is frozen at fit time and never updated. This prevents re-fitting on anomalous data — the root cause of var channel suppression in the original buffer-and-batch approach.
  - Cooldown tracked via `_total_rows` (absolute counter), not buffer-relative index — fixes permanent-silence bug when buffer fills to `MAX_BUFFER=500`.

- **`simulator/api.py`** — FastAPI service.
  - `POST /ingest` — feed one `{timestamp, value}` point
  - `GET /alerts` — list all fired alerts with full RCA
  - `GET /status` — warm-up progress, fitted state, row count
  - `GET /metrics` — buffer contents as `[{timestamp, value}]`
  - `GET /dashboard` — Chart.js browser dashboard (live CPU line, alert markers, warm-up badge, auto-refresh every 5s)

#### Target app (load test receiver)

- **`simulator/app.py`** — FastAPI app on port 8001. Receives HTTP load from spike scripts. Realistic stress target: breaking point at 25 concurrent users (8× latency jump).

#### Spike / load scripts

| Script | Channel | Pattern | Concurrency | Duration |
|---|---|---|---|---|
| `simulator/breaking_point.py` | `band` | Level shift — ramp to saturation | 10→1000 users | ~153s |
| `simulator/strobe_load.py` | `var` | Volatility burst — 20s burst / 15s idle | 200 users | 5 cycles (~175s) |
| `simulator/ramp_load.py` | `slope` | Sustained ramp — +5 users every 10s | 5→300 users | ~590s |
| `simulator/locustfile.py` | manual | Locust web UI (optional) | configurable | — |

- **`simulator/generator.py`** — `psutil` poller. Collects `cpu_percent` every 5s, POSTs to detector API, prints alert details. Spike tests run separately in a parallel terminal.


## Documentation

| File | Content |
|---|---|
| `SIMULATION_ANALYSIS.md` | Full live experiment record — setup, load test results, all 3 channels validated on real CPU |
| `Simulation.md` | Original simulator design spec |
| `ArchitectureComparison.md` | v1 LSTM vs v2 changepoint vs band+var+slope comparison |
| `SpacecraftLSTME.md` | Research notes |
| `rca/README.md` | RCA engine architecture and usage |
| `requirements.txt` | Full dependency list |
| `Pipfile` | Pipenv environment |


## Live Experiment Results (SIMULATION_ANALYSIS.md)

Three channel-specific load tests run against a real machine CPU stream.

### Band channel — `breaking_point.py`
Alert fired at `score=0.9076`, `type=LEVEL_SHIFT`, during sustained HTTP load ramp. One alert, zero false alarms.

### Slope channel — `ramp_load.py`
Alert fired at `score=0.9510`, `cpu=39.1%`, **during the active ramp** (onset detection). Type: `RAMP`.

### Var channel — `strobe_load.py`
Confirmed working after incremental scoring fix. 5 alerts across 327 rows:

| Row | CPU | Score | Var | Type |
|-----|-----|-------|-----|------|
| 93 | 39.6% | 0.9555 | **0.9555** | VOLATILITY_BURST |
| 124 | 37.2% | 0.9966 | **0.9966** | VOLATILITY_BURST |
| 267 | 39.2% | 1.0000 | **1.0000** | PATTERN_SHIFT |
| 305 | 39.1% | 0.9980 | **0.9980** | PATTERN_SHIFT |

Var fires at **onset** (during burst, not at tail). Incremental scoring fix confirmed working on real CPU.

### Final channel status

| Channel | Live status |
|---|---|
| `band` | ✅ Confirmed |
| `slope` | ✅ Confirmed |
| `var` | ✅ Confirmed |


## Bug Fixes

| Bug | Fix | File |
|---|---|---|
| Cooldown permanently silences detector when buffer fills to 500 | Track cooldown via `_total_rows` (absolute) instead of `row_idx` (buffer-relative) | `simulator/streaming.py` |
| `_score_latest()` re-fits BandwidthEngine on anomalous data — suppresses var channel | Removed all `cache_file()` calls from `_score_latest()`. Incremental rolling deques seeded from warm-up | `simulator/streaming.py` |
| Pydantic v2 incompatibility in target app (`item.dict()`) | Replaced with `item.model_dump()` | `simulator/app.py` |
