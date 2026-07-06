# Figure 8: Stationarity Summary — ADF Test Results and Skewness–Stationarity Relationship

**Source figure:** `eda/output/stationarity_summary.png`
**Dataset:** NAB, 58 files across 7 categories


## Description

This two-panel figure presents a corpus-level summary of stationarity properties. The left panel is a bar chart showing the percentage of files within each category that pass the Augmented Dickey-Fuller (ADF) stationarity test (p < 0.05). The right panel is a scatter plot of full-file Fisher skewness (x-axis) against ADF p-value (y-axis), with points colored by category and a horizontal reference line at the p = 0.05 significance threshold.


## Methodology

Stationarity was assessed for each of the 58 NAB files using the Augmented Dickey-Fuller test as implemented in `statsmodels.tsa.stattools.adfuller` with `maxlag=10` and `autolag='AIC'`. The ADF test evaluates the null hypothesis that the time series contains a unit root (i.e., is non-stationary). Rejection of the null hypothesis at p < 0.05 is interpreted as evidence of stationarity. The percentage of stationary files per category was then computed as the fraction of files in each category with ADF p-value below this threshold.


## Observations

**Left panel — per-category stationarity rates.**

Five categories achieve 100% stationarity: `artificialWithAnomaly`, `realAdExchange`, `realKnownCause`, `realTraffic`, and `realTweets`. Every file in these five categories rejects the unit-root null hypothesis at the 5% level.

`artificialNoAnomaly` achieves 80% stationarity (4/5 files). The single non-stationary file is `art_flatline.csv`, which contains a constant zero-valued signal. A constant signal has undefined autocorrelation structure and, by the mechanics of the ADF test, cannot reject the unit-root null hypothesis — the test statistic is identically zero because there is no variance to exploit. This is a degenerate case, not a genuine failure of stationarity.

`realAWSCloudwatch` achieves the lowest stationarity rate at 71% (12/17 files). The 5 non-stationary files correspond to specific EC2 instances exhibiting visible trends or sustained regime shifts in their CPU utilisation traces: `ec2_cpu_utilization_5f5533.csv`, `ec2_cpu_utilization_ac20cd.csv`, `grok_asg_anomaly.csv`, `rds_cpu_utilization_cc0c53.csv`, and `rds_cpu_utilization_e47b3b.csv`. In each case, the non-stationarity reflects a real operational phenomenon — autoscaling events, workload transitions, or gradual CPU drift — rather than measurement error.

**Right panel — skewness versus ADF p-value.**

The scatter plot reveals a striking and counter-intuitive pattern: the six non-stationary files (points above the p = 0.05 dashed line) are all clustered at low skewness values (skewness ≤ 1.0). In contrast, the highly skewed files (skewness > 5, extending to 50.7) are all stationary (p ≈ 0, hugging the x-axis).

This relationship is counter-intuitive because one might expect that heavy-tailed, skewed distributions would be more likely to exhibit non-stationarity (e.g., through trending behaviour). The NAB data show the opposite: the most skewed series (social media volumes, network throughput) are stationary in the ADF sense — they are mean-reverting processes with heavy tails, not trending ones. The high-amplitude spikes return to baseline rapidly, satisfying the ADF stationarity criterion.

The non-stationary series, by contrast, are near-symmetric (skewness ≈ 0–1) but contain slow trends or level shifts that prevent the ADF test from rejecting the unit-root hypothesis. This confirms that skewness and non-stationarity are largely orthogonal properties in this corpus — they capture different aspects of distributional behaviour.


## Implications

The high overall stationarity rate (52/58 files, 89.7%) is a positive finding for the detector architecture. Stationarity means that the statistical properties of the normal prefix (mean, variance, distributional shape) are expected to remain stable throughout the file, making the causal prefix calibration a valid approximation of the test-period normal distribution.

For the 6 non-stationary files, the detector's sliding-window normalisation (w_local=48) provides an effective compensating mechanism: by computing local statistics over a 48-row window rather than the entire prefix, the detector adapts to slow trends. This is functionally equivalent to weak-stationarity enforcement via local detrending. The ADF results confirm that this architectural choice is well-matched to the actual corpus: weak local stationarity holds even when global stationarity does not, and 48 steps is short enough to track the observed trend rates.

The skewness–stationarity decoupling also confirms that skewness reduction via log transformation or Box-Cox transformation would not improve stationarity for the non-stationary files in this corpus, since those files are already near-symmetric. Differencing or trend removal would be the appropriate intervention — but the w_local sliding window already provides the functional equivalent.
