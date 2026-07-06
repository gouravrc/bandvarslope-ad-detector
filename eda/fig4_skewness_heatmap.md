# Figure 4: Skewness and Stationarity Heatmap — Per-File Distributional Profile

**Source figure:** `eda/output/skewness_heatmap.png`
**Dataset:** NAB, 58 files across 7 categories


## Description

This heatmap encodes six statistical dimensions for each of the 58 NAB files along a common diverging colormap (RdBu_r, centered at zero). Files are sorted first by category and then by ascending value skewness within each category. The six columns are: `value_skewness` (full-file Fisher skewness), `value_kurtosis` (excess kurtosis), `normal_skewness` (skewness computed on non-anomaly rows only), `anomaly_skewness` (skewness computed on anomaly rows only), `pct_anomaly` (percentage of rows labeled as anomaly), and `is_stationary` (binary: 1 if ADF test p < 0.05). Cell values are annotated with rounded numerical values where legible.


## Methodology

Skewness was computed using Fisher's definition (third standardised moment), implemented via `scipy.stats.skew`. Excess kurtosis (Fisher, not Pearson) was computed via `scipy.stats.kurtosis`. Normal and anomaly partition statistics were computed on subsets of each file's rows defined by the `is_anomaly` flag. Stationarity was assessed using the Augmented Dickey-Fuller (ADF) test (`statsmodels.tsa.stattools.adfuller`, maxlag=10, autolag='AIC'). A file is classified as stationary if the ADF test p-value falls below the conventional 0.05 significance threshold. The diverging colormap maps positive values (right-skew, high kurtosis) to red and negative values (left-skew, negative kurtosis) to blue, with white at zero.


## Observations

**`realTweets` — uniformly extreme positive skewness.** The lower rows of the heatmap (realTweets files) are uniformly deep red across the `value_skewness`, `normal_skewness`, and `anomaly_skewness` columns, with annotated values in the range 6–51. Twitter_volume_KO.csv registers the corpus maximum at skewness = 50.7. This uniformity across all 10 files in the category confirms that extreme right-skewness is a structural property of social media volume time series, not an artefact of individual files. The underlying mechanism is consistent: long quiescent periods of near-zero volume punctuated by brief high-intensity events (viral trending, breaking news).

**`realAWSCloudwatch` — bimodal distributional character.** The AWS CloudWatch rows show a split personality: CPU metric files (ec2_cpu_utilization_*) appear in lighter reds or near-white (skewness 0.5–2.5), reflecting approximately symmetric bounded distributions. Network and disk byte files (ec2_network_in_*, ec2_disk_write_bytes_*) are deep red (skewness 14–44), reflecting the power-law character of network traffic. The `value_kurtosis` column amplifies this split: CPU files show moderate kurtosis (~5–20) while byte-scale files register values exceeding 100.

**`artificialNoAnomaly` — near-symmetric, near-zero skewness.** These five files occupy the top rows and appear in light blue or white across both skewness columns, consistent with the symmetric synthetic patterns (square waves, sinusoids) from which they are generated. The slight blue tint in some cells reflects mild negative skewness from the periodic patterns' descent phases.

**Anomaly skewness diverges from normal skewness.** The `anomaly_skewness` column frequently differs in magnitude and sign from `normal_skewness` for the same file. In art_daily_jumpsup.csv, the normal region is approximately symmetric but the anomaly region is right-skewed (the injected upward jump events pull the anomaly distribution's tail rightward). In machine_temperature_system_failure.csv, the anomaly region shows left-skew while the normal region is approximately symmetric — the anomaly here corresponds to a temperature drop event. This asymmetry between normal and anomaly skewness confirms that distributional shape shift, not merely mean shift, is a feature of many anomaly events in this corpus.

**`pct_anomaly` column — uniform light tint.** The anomaly percentage column is uniformly light across all non-NoAnomaly files, annotated at ~9.3–10.0%. The visual uniformity across 52 files confirms the NAB design constraint noted in Figure 1. The `artificialNoAnomaly` rows are blank (0.0%), as expected.

**`is_stationary` — predominantly stationary corpus.** The binary stationarity column is white (stationary = 1) for 52/58 files and orange (non-stationary = 0) for 6 files. The 6 non-stationary files are identifiable by their orange cells: art_flatline.csv (constant signal — the ADF test cannot reject non-stationarity on a flat line), and five `realAWSCloudwatch` files with visible trends or regime shifts in their time series.


## Implications

The skewness heatmap reveals that distributional asymmetry is strongly domain-specific rather than file-specific within each domain. This has a concrete implication for anomaly detection: a detector calibrated on the normal prefix will encounter a test distribution that may differ in higher moments (skewness, kurtosis) even in the absence of true anomalies, simply due to natural non-stationarity in social media or network traffic. The detector's rolling-window local normalisation (w_local=48) partially mitigates this by tracking local statistics rather than global ones.
