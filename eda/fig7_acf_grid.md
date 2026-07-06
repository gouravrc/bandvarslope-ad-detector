# Figure 7: Autocorrelation Function Grid — Temporal Dependence Structure by Category

**Source figure:** `eda/output/acf_grid.png`
**Dataset:** NAB, one representative file per category (7 panels), ACF at lags 0–50


## Description

This seven-panel grid presents the sample Autocorrelation Function (ACF) for one representative file from each NAB category, computed over the first 50 lags. Each panel displays the ACF coefficient (y-axis, range −1 to +1) as a function of lag number (x-axis), with individual lag values marked as filled circles connected to the zero baseline by vertical stems. The shaded blue band represents the 95% confidence interval for the null hypothesis of zero autocorrelation at each lag, computed as ±1.96/√N where N is the number of observations. ACF values outside this band are statistically significant.


## Methodology

The ACF was computed using `statsmodels.graphics.tsaplots.plot_acf` with `lags=50` on the raw `value` column (no differencing, no detrending) of each representative file. The confidence interval is the standard ±1.96/√N Bartlett bound. No prewhitening was applied, so the ACF reflects the full dependence structure including any trend or seasonal components.


## Observations

**`art_daily_no_noise.csv` — Persistent high autocorrelation (long-memory synthetic pattern).** The ACF decays extremely slowly from 1.0 at lag 0, remaining above 0.75 at lag 50. This is the characteristic ACF of a periodic square wave sampled at regular intervals: adjacent observations at the same phase of the cycle are highly similar regardless of how many periods apart they are. The slow geometric decay rather than a sharp cutoff indicates that the signal's autocorrelation structure is dominated by the periodic component rather than an autoregressive (AR) process of finite order. The practical implication is that a sliding window of any length shorter than the full period (288 steps ≈ one day) will see a biased estimate of the local mean.

**`art_daily_jumpsup.csv` — Nearly identical ACF to art_daily_no_noise.csv.** The slow decay from 1.0 at lag 0 persists through all 50 lags, confirming that the injected upward level shift does not materially alter the autocorrelation structure of the underlying periodic signal. The anomaly window represents a small fraction of the total series, so its contribution to the global ACF is diluted.

**`exchange-2_cpc_results.csv` — Oscillating ACF with seasonal period ≈ 24 lags.** The ACF for the hourly CPC series shows a distinctive U-shaped oscillation: it decays from 1.0 to a minimum around lag 12, then rises back to a local maximum around lag 24, then decays again. Given the 3600-second (1-hour) cadence, 24 lags corresponds to exactly 24 hours — one full day. This oscillation in the ACF is the statistical signature of a diurnal (daily) seasonal component in advertising spend: CPC rates systematically differ between business hours and overnight hours. The fact that the ACF recovers near lag 24 rather than decaying monotonically confirms the presence of a daily periodic component superimposed on the overall trend.

**`ec2_cpu_utilization_5f5533.csv` — Irregular ACF with moderate amplitude.** The ACF alternates between positive and negative values across lags 1–50, with amplitudes roughly in the range 0.3–0.75. No clean seasonal pattern is apparent. This reflects the bursty, regime-switching character of the CPU utilisation signal: the process is autocorrelated within each regime (high or low CPU periods persist for tens of minutes to hours), but the transitions between regimes introduce irregular sign alternations in the ACF. The absence of a clear seasonal period at the 5-minute cadence is consistent with cloud workload patterns that lack strict daily periodicity.

**`machine_temperature_system_failure.csv` — Near-unity autocorrelation throughout all 50 lags.** The ACF for the machine temperature series is approximately 0.98–1.00 at all lags from 1 to 50, remaining within a thin band near the top of the plot. This is the most persistent autocorrelation structure in the corpus. Physically, this reflects the high thermal inertia of the machine: temperature changes slowly, so any reading is an excellent predictor of the next reading regardless of lag. The near-constant ACF indicates a process with very long correlation length — the effective memory of the signal extends far beyond 50 steps (250 minutes). This has a direct implication for detection: standard threshold exceedance on raw values is uninformative for this file; change-point or derivative-based detection is required to capture thermal anomalies.

**`occupancy_t4013.csv` — Smooth monotonic ACF decay.** The ACF decays smoothly from 1.0 at lag 0 to approximately 0 by lag 50. This smooth, monotonically decreasing shape is the ACF signature of an AR(1)-like process — high observations tend to persist but return toward the mean without oscillation. Traffic occupancy is indeed well-modelled by a first-order autoregression: occupancy at time t is strongly predicted by occupancy at time t-1 (high car density begets continued high density), but the prediction degrades smoothly with increasing lag distance.

**`Twitter_volume_AAPL.csv` — Rapid decay to near-zero.** The ACF for the AAPL tweet volume drops sharply from 1.0 at lag 0 to near 0 by lag 5–8, and remains within the confidence band for all subsequent lags. This short memory — the autocorrelation is essentially zero beyond 40 minutes (8 lags × 5-minute cadence) — is characteristic of social media signals driven by external, episodic events. The next spike in tweet volume is essentially unpredictable from the current or recent volume. The absence of autocorrelation structure confirms that temporal context shorter than a few observations is insufficient for detection; window-based methods that capture the overall level or rate of change over hours are more appropriate.


## Implications

The ACF analysis reveals three fundamentally different temporal dependence regimes within the NAB corpus: (1) long-memory periodic (artificial files, machine temperature) — detectors must use windows much longer than the period to establish stable baselines; (2) short-memory autoregressive (occupancy, some AWS CPU) — local context of a few lags is sufficient; and (3) near-white-noise (Twitter) — the signal provides minimal forward-predictability and detection must rely on threshold exceedance rather than forecasting error. The w_local=48 parameter in the detector represents a deliberate compromise: 48 steps (4 hours at 5-minute cadence) captures roughly one diurnal cycle segment for the seasonal series while remaining responsive enough for the short-memory regime. The ACF evidence supports this choice but also suggests that domain-adaptive window sizing could improve performance on the extremes (very long-memory temperature series and very short-memory social media series).
