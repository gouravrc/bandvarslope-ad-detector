# Figure 1: Dataset Inventory — Class Balance and Anomaly Coverage Across Categories

**Source figure:** `eda/output/inventory_overview.png`
**Dataset:** Numenta Anomaly Benchmark (NAB), 58 time series files, 7 categories, 365,558 total observations


## Description

This two-panel figure provides a corpus-level inventory of the NAB dataset. The left panel presents a horizontally stacked bar chart in which each bar encodes the total row count for one category, partitioned into normal observations (blue) and anomaly-labeled observations (orange). The right panel presents the anomaly prevalence — expressed as a percentage of total rows — per category, with exact values annotated at the right margin.


## Methodology

All 58 CSV files were loaded and their row counts accumulated per category. Anomaly labels were derived from the official NAB `combined_windows.json` label file: any timestamp falling within a declared anomaly window was classified as anomaly-positive (`is_anomaly = True`). Row counts were then summed independently for the normal and anomaly partitions. Anomaly percentage was computed as:

$$\text{Anomaly\%} = \frac{\text{anomaly rows}}{\text{total rows}} \times 100$$


## Observations

**Volume heterogeneity across categories.** The corpus exhibits strong imbalance in raw volume. The `realTweets` category (10 files) contributes 158,631 rows — accounting for 43.4% of all corpus observations — primarily because its files span multi-month windows at 5-minute cadence. By contrast, `realAdExchange` (6 files) contributes only 9,610 rows (2.6% of corpus). This volume disparity is not an anomaly prevalence artefact; it reflects the differing temporal extents of each data source.

**Uniform anomaly coverage by design.** The right panel reveals a striking uniformity: every real-world and artificial-with-anomaly category maintains anomaly prevalence tightly within the 9.3%–10.0% band (realAWSCloudwatch 9.3%, realKnownCause 9.5%, realTweets 9.9%, realTraffic 10.0%, realAdExchange 10.0%, artificialWithAnomaly 10.0%). This uniformity is a deliberate design property of NAB — each labeled time series is constructed such that approximately 10% of observations fall within anomaly windows. It ensures that performance metrics (detection rate, false alarm rate) are not biased by anomaly density differences across categories.

**Negative control is clean.** The `artificialNoAnomaly` category registers 0.0% anomaly rows, providing a rigorous negative control. This is confirmed across all 5 files in that category — no label contamination is present in the corpus.


## Implications

The 10% anomaly prevalence ceiling has important consequences for model evaluation. A naïve classifier that predicts "normal" on every point would achieve 90%+ accuracy but zero detection. This confirms that accuracy is an inappropriate metric for this corpus — alert-level recall (windows detected) and false alarm rate are the correct evaluation axes. Furthermore, the volume imbalance between categories means that corpus-wide statistics are heavily weighted toward `realTweets`; category-stratified reporting is necessary for unbiased characterisation.
