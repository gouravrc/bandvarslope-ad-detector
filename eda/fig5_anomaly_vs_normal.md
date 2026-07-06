# Figure 5: Anomaly vs Normal Value Distributions — Overlaid Density Comparison for Six Representative Files

**Source figure:** `eda/output/anomaly_vs_normal.png`
**Dataset:** NAB, 6 representative files selected to span category and skewness diversity


## Description

This 2×3 panel figure presents overlaid density histograms comparing the distribution of values in normal time windows (blue, α=0.5) against the distribution of values in anomaly-labeled windows (orange/red, α=0.5) for six representative NAB files. Each panel title includes the file name and its full-file Fisher skewness. Files were selected to represent the range of categories (artificialWithAnomaly, realAWSCloudwatch, realKnownCause, realTraffic, realTweets) and skewness magnitudes (from −1.83 to 24.06).


## Methodology

For each file, the `value` column was partitioned into normal and anomaly subsets using the `is_anomaly` boolean flag derived from `combined_windows.json`. Density-normalised histograms were computed independently for each subset using a common bin width chosen to resolve both distributions, then overlaid with partial transparency to reveal regions of overlap and divergence. The y-axis is expressed as density rather than count to enable visual comparison across subsets of unequal size (anomaly rows constitute ~10% of each file).


## Observations

**`art_daily_jumpsup.csv` (skew = 1.07): Clear distributional separation.** This is the most visually clean example of anomaly separability in the corpus. The normal distribution (blue) is concentrated in the 10–50 range, consistent with the synthetic periodic baseline. The anomaly distribution (orange) is entirely displaced to the 80–160 range, reflecting the engineered upward level shift injected into this file. The two distributions have negligible overlap, making this an ideally separable case. The slight positive skew of the full-file distribution is explained by the rightward displacement of the anomaly cluster pulling the aggregate tail.

**`ec2_cpu_utilization_5f5533.csv` (skew = 0.52): Partial overlap with modal shift.** The normal distribution is centered around 35–50% CPU, while the anomaly distribution shows a broader spread centered around 45–60%. The overlap region is substantial — both distributions share the 40–55% range — but the modal shift is clearly detectable. This represents the more realistic scenario for operational anomaly detection: the anomaly is a statistical departure, not a categorical separation. A threshold on raw value would produce high false alarm rates in the overlap region.

**`ec2_cpu_utilization_fe7f93.csv` (skew = 4.19): Sparse anomaly distribution with right tail.** The normal distribution is tightly concentrated near 0–10% CPU (a nearly idle machine), while the anomaly distribution extends from 0 to 100% with a pronounced right tail. The high full-file skewness (4.19) is driven by the anomaly events, which inject high-CPU readings into an otherwise flat, low-value baseline. This is a case where the anomaly manifests as increased variance and right-tail extension rather than a mean shift.

**`machine_temperature_system_failure.csv` (skew = −1.83): Multimodal anomaly with left-skew.** This is the only left-skewed file in the representative set. The normal distribution spans 60–100 (machine operating temperature) with a left skew suggesting periodic cooling cycles. The anomaly distribution is notably multimodal — it exhibits peaks at multiple temperature values — corresponding to the system failure's oscillatory signature (the machine temperature fluctuates abnormally during the failure event). The negative skew of the overall distribution confirms that anomaly events pull the left tail of the distribution, not the right.

**`occupancy_t4013.csv` (skew = 1.38): Strong separation with a gap.** The normal distribution is concentrated in the 0–5 occupancy range (typical off-peak road occupancy), while the anomaly distribution is shifted entirely to the 10–25 range. The visible gap between the two modes makes this file highly separable. The right skew of the full-file distribution reflects the rightward anomaly cluster's upward pull on the mean.

**`Twitter_volume_AAPL.csv` (skew = 24.06): Severe skewness — distributions indistinguishable at this scale.** Both the normal and anomaly distributions are overwhelmingly concentrated in the lowest bin (< 500 volume units), with long tails extending to 14,000. At the chosen axis scale, the two distributions are visually nearly identical. This is a case where mean-shift or distributional-shape separation fails entirely — the anomaly events (high-volume tweet surges) are themselves in the tail of the normal distribution's support, and distinguishing anomalous from merely high-volume normal periods requires temporal context rather than value-level analysis. This motivates the use of temporal detection methods (change-point, slope) over distributional tests for this category.


## Implications

This figure empirically classifies the separability landscape of the NAB corpus. Files fall into three regimes: (1) clearly separable (art_daily_jumpsup, occupancy_t4013) — a value threshold would suffice; (2) partially overlapping (ec2_cpu_utilization_5f5533, machine_temperature) — temporal context is required to resolve ambiguity; (3) indistinguishable by value alone (Twitter_volume_AAPL) — detection must rely entirely on temporal pattern (slope, variance, change-point). The band+var+slope detector is architecturally suited to all three regimes, as it combines a value-level bandwidth signal with temporal derivative channels, making it robust to cases where the static value distribution does not separate.
