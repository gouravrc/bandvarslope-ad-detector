# LSTM Channel Analysis — Why It's Disabled and When It Would Work

**Status:** Flag-disabled in v2.0.0 | Code retained in `src/model.py`, `src/training.py`


## 1. Why the LSTM Was Disabled

### Core reason: the residual is not anomaly-specific

The LSTM fails because it **conflates "anomalous" with "normally-hard-to-forecast."** This was measured corpus-wide across all 58 NAB files in the iteration-1 RCA:

> Of windows the LSTM still misses, **97% have in-window residuals ABOVE the file median** — the anomaly did produce signal, but the LSTM lost to normally-volatile regions that produce even larger residuals. Only 3% are genuine LSTM over-predictions of the anomaly.

The LSTM is a general-purpose next-step predictor. When it sees a hard-to-forecast region — whether a real anomaly or a natural burst — it produces a large residual either way. On NAB-style cloud metrics (EC2 CPU, network I/O, Twitter volume), normal data is intrinsically noisy and bursty, so the residual has no discriminative power.

### Context-normalizing the residual did not fix the ceiling

The iteration-2 architecture added local MAD normalization (`res_spread[i]`, window=48) to suppress noisy normal regions. The RCA conclusion was:

> Context-normalizing the residual by a local expected spread is mainly a **false-alarm / precision lever** — it does not break the 53% recall ceiling. It doesn't fix the fundamental discriminability problem.

### Net-negative in the causal channel ablation

When included alongside band+var+slope, the LSTM channel **lowered** the overall NAB score. From `master/final_verdict.md`:

> "Retired (flag-disabled, code kept): the LSTM forecast-error channel — net-negative in the causal ablation. The LSTM was the original iteration-2 thesis; the evidence retired it. This says 'the LSTM as wired did not earn its place,' not 'forecasters cannot work' — its **score transform saturation was never fixed**."

### Score transform saturation (unfixed architectural issue)

The current transform `1 − exp(−r_ctx)` saturates early. When `res_spread[i]` is large (from volatile normal data), the normalized residual `r_ctx` is compressed even for genuine anomalies, producing near-zero scores. This was identified but not fixed before the channel was retired.


## 2. Is It Completely Useless?

**No.** The failure is situational, not fundamental. The verdict is precise:

> "This says 'the LSTM as wired did not earn its place,' **not** 'forecasters cannot work.'"

The LSTM is useless specifically for NAB-style volatile cloud metrics. There are real data types and anomaly classes where it would be the correct tool.


## 3. When the LSTM Would Work

The LSTM works when the core conflation disappears — i.e., when **normal data is easy to forecast and anomalies are not**.

### Required Condition 1: Low natural residual variance during normal operation

The LSTM needs consistently small residuals on healthy data. That requires the series to be genuinely predictable when normal:

| Data type | Normal predictability | LSTM fit |
|---|---|---|
| Factory machine temperature (stable setpoint) | High | Good |
| Regular heartbeat / periodic IoT sensor | High | Good |
| Smoothly periodic with stable amplitude | High | Good |
| Server CPU on a cron-driven workload | High | Good |
| Power consumption with day-of-week pattern | High | Good |
| Twitter volume / ad exchange CPC | Low (bursty by nature) | Bad — NAB failure case |
| EC2 network I/O (spiky normal) | Low | Bad |

The 97% figure from the RCA is the quantitative statement: on NAB, normal regions already produce larger residuals than anomaly windows. If the data inverts this — normal is smooth, anomaly is the spike — the LSTM is the right tool.

### Required Condition 2: Anomaly is "wrong in sequence context," not just "out of range in value"

This is the LSTM's structural advantage over band+var+slope. It sees a **24-step history window** — it knows what *should* come next. It catches anomalies that:

- Stay inside the normal value band (so band misses) but violate the learned sequence pattern
- Are subtle level shifts that are in-range but contextually wrong
- Are pattern inversions — e.g., a dip where the learned pattern predicts a peak

From `master/ROADBLOCKS.md`:
> "Catching these requires a signal that is not value-magnitude. Roadblock 2 is the reason 'just turn the LSTM back on' will not work; any second channel has to be a new signal, not the current residual."

On NAB, in-range anomalies happen to live in the bursty categories (Twitter, AWS) where normal is also unpredictable — so both condition 1 and condition 2 fail simultaneously.

### Required Condition 3: Sufficient normal prefix to learn the pattern

The LSTM trains on a 24-step sliding window over the normal prefix only. If the normal prefix is short (under ~1 full period of the dominant cycle), the LSTM never learns what normal looks like and residuals are meaningless noise. This is a harder constraint than for band channels — band only needs statistics (median, MAD), while LSTM needs to learn a function over sequences.

### Required Condition 4: Fix the score transform saturation

The current `1 − exp(−r_ctx)` is insufficient. A percentile-based normalization — analogous to how the KDE core normalizes NLL against the range observed during normal operation — would be more robust:

```
score_B[i] = (nll[i] - min(nll_normal)) / (nll_range + ε)
```

The equivalent for LSTM residuals would normalize against the P95-P5 range of residuals on normal data rather than the MAD spread, giving a score bounded at 1 for the worst residual seen in normal operation.


## 4. Concrete Profile Where LSTM Is the Right Choice

| Property | Required value |
|---|---|
| Series type | Strongly periodic, low-noise (factory sensor, server CPU on scheduled workload, power consumption) |
| Normal predictability | LSTM residual stays near zero for long stretches of normal data |
| Anomaly type | In-range — value doesn't leave the normal band, but sequence context is violated |
| Prefix length | At least one full period of clean normal data before the first anomaly |
| band+var+slope status | Already misses the anomaly (value in-range, no volatility burst, no ramp) |

In that profile, the LSTM provides signal the other three channels structurally cannot produce. It is the only channel with a temporal context window — the others are all computed pointwise or over very short windows (6 steps for var/slope, phase-buckets for band).


## 5. Summary Table

| Question | Answer |
|---|---|
| Why disabled? | Net-negative on NAB; residual not anomaly-specific on volatile data; score transform unsaturated |
| Completely useless? | No — failure is situational, not fundamental |
| Works when? | Low-noise, predictable normal data + in-range anomalies + sufficient prefix |
| Fails when? | Bursty/volatile normal data where LSTM can't distinguish anomaly from natural noise |
| What needs fixing to reactivate? | Score transform saturation + a data type where the conditions above hold |
| Code location | `src/model.py` (architecture), `src/training.py` (training loop + residual) |


## 6. Evidence Pointers

| Document | Finding |
|---|---|
| `master/final_verdict.md §1` | Official retirement decision with rationale |
| `master/ROADBLOCKS.md §2` | "Any second channel has to be a new signal, not the current residual" |
| Memory: `project_iteration1_rca` | 97% of missed windows have above-median residuals in normal regions |
| `ARCHITECTURE.md §6.5` | Adds noise on 96% of files; marginal gain on 4% doesn't justify compute |
| `ARCHITECTURE.md §7` | Full LSTM architecture and residual normalization specification |
