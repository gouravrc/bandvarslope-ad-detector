# Figure 2: Value Distributions per Category — Histogram and Kernel Density Estimation

**Source figure:** `eda/output/value_distributions.png`
**Dataset:** NAB, 58 files, 365,558 observations across 7 categories


## Description

This seven-panel figure presents the empirical value distribution for each of the seven NAB categories. Each panel overlays individual per-file histograms with kernel density estimates (KDE), enabling simultaneous inspection of the within-category distributional spread across files and the aggregate shape of the category distribution. File count annotations (n=N) are included in each panel title.


## Methodology

For each category, all `value` column observations across constituent files were extracted. A KDE was computed using Scott's bandwidth rule to estimate the underlying probability density. Histograms use a common bin width within each panel to facilitate visual comparison across files in the same category. Axes are not shared across panels, as the value ranges differ by several orders of magnitude between categories.


## Observations

**`artificialNoAnomaly` (n=5): Discrete multimodal structure.** The distribution exhibits multiple sharp, well-separated peaks across the range 10–90. This is the signature of the synthetic generation process — these files contain engineered periodic patterns (square waves, sinusoids) that produce a finite set of recurring values, not a continuous distribution. The near-zero count between peaks confirms this discreteness.

**`artificialWithAnomaly` (n=6): Overlapping modes with right-tail contamination.** The base distribution shares the synthetic multimodal character of the NoAnomaly category, but an additional right-side bump is visible around values 100–160, reflecting the injected anomaly events (level shifts and spikes). This contamination of the global distribution by anomaly events is expected and confirms that the anomaly signal is distributional, not merely temporal.

**`realAWSCloudwatch` (n=17): Extreme right-skew driven by heterogeneous metrics.** The aggregate mass is concentrated near zero (CPU percentages of 0–10%), with a long, sparse tail extending toward 1.5×10⁸ (network bytes). This bi-character distribution arises from the mixing of fundamentally different metric types — CPU utilisation (bounded 0–100, low values), network throughput (bytes, unbounded, high values), and disk writes — into a single category. Treating the category as a single distributional unit is statistically inappropriate; metric-specific analysis is required.

**`realAdExchange` (n=6): Near-zero mass with sparse high-value tail.** The distribution is heavily concentrated below 0.5 (CPC/CPM rates), with a sparse tail extending to ~15. The extreme concentration reflects the typical economic distribution of advertising cost metrics: the vast majority of impressions are low-value, with rare high-value outliers.

**`realKnownCause` (n=7): Heavy right-skew spanning four decades.** Values are concentrated near zero with a tail reaching ~30,000 (rogue key agent files measuring key hold durations in milliseconds). The distribution is strongly leptokurtic — the narrow central peak and broad tail indicate a process that is quiescent most of the time but generates extreme events.

**`realTraffic` (n=7): Bounded, approximately unimodal.** Traffic occupancy, speed, and travel time values form a more regular distribution spanning 0–5,000, with most mass below 1,000. The physical boundedness of these quantities (speed cannot exceed posted limits; occupancy is a fraction) produces a naturally constrained distribution with less extreme skewness than the other real categories.

**`realTweets` (n=10): Most extreme right-skew in corpus.** The distribution is almost entirely concentrated in the lowest bin (< 100 volume units) with a heavy tail extending to ~12,500. This is characteristic of social media volume time series — activity follows a near-power-law distribution driven by viral events. The long periods of near-zero activity punctuated by brief high-volume spikes produce the most extreme kurtosis in the corpus (mean kurtosis = 808.16).


## Implications

The diversity of distributional shapes across categories — from bounded synthetic waves to power-law social media volumes — confirms that no single preprocessing transformation (e.g., log transform, z-score normalisation) is universally applicable across the full corpus. The detector's per-channel robust Median Absolute Deviation (MAD) normalisation is specifically suited to this heterogeneity: it adapts to the local scale and spread of each individual file rather than imposing a global distributional assumption.
