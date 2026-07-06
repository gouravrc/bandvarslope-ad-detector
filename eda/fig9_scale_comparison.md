# Figure 9: Scale Comparison — Value Mean vs Standard Deviation Across All 58 Files

**Source figure:** `eda/output/scale_comparison.png`
**Dataset:** NAB, 58 files across 7 categories


## Description

This log-log scatter plot positions each of the 58 NAB files in a two-dimensional space defined by the full-file value mean (x-axis) and full-file value standard deviation (y-axis). Points are colored by category and sized proportionally to the number of rows in each file (bubble area ∝ row count). The five files with the highest standard deviation are labeled by name. Both axes are expressed on base-10 logarithmic scales.


## Methodology

The value mean and standard deviation were computed on the complete `value` column of each file using standard estimators. The logarithmic axes were applied because the range of both statistics spans multiple orders of magnitude across the corpus. Bubble sizes were computed as proportional to file row counts, scaled so the largest file (Twitter_volume_AAPL, 15,902 rows) is visually prominent. Labels were placed programmatically for the five files with the highest standard deviation values to avoid clutter.


## Observations

**Power-law mean–variance relationship.** The most salient feature of this figure is that the 58 files follow an approximately linear trend on the log-log axes — equivalent to a power-law relationship σ ∝ μᵅ for some exponent α ≈ 1. This Taylor's Law behaviour (variance scales with the mean) is a ubiquitous empirical regularity in count data and measurement time series, and its presence here confirms that it is not an artefact of any single category but a structural property of the corpus as a whole. Files with higher means also tend to have proportionally higher standard deviations, spanning from approximately (μ=0.05, σ=0.2) to (μ=10⁷, σ=10⁸).

**`realAWSCloudwatch` (green) — corpus extremes.** Four of the five labeled high-variance files are from `realAWSCloudwatch`: `ec2_disk_write_bytes_c0d644` and `ec2_disk_write_bytes_1ef3de` occupy the upper right corner at (μ ≈ 7×10⁶, σ ≈ 10⁸), and `ec2_network_in_257a54` and `iio_us-east-1_i-a2eb1cd9_NetworkIn` sit in the (μ ≈ 5×10⁵–10⁶, σ ≈ 10⁶) region. These are byte-scale network and disk I/O metrics, which inherently operate at this magnitude. Their extreme position in this scatter plot quantifies the observation from Figure 3 (category boxplots) and confirms that these four files are the primary drivers of the 9-order-of-magnitude scale heterogeneity claim.

**`realKnownCause` (purple) — isolated high-variance outlier.** One `realKnownCause` file appears as a labeled point at approximately (μ = 10⁴, σ = 10⁴), well separated from the main cluster. This is the `rogue_agent_key_hold.csv` or `rogue_agent_key_updown.csv` file, which measures keyboard key hold durations in milliseconds — values that can range from near-zero (brief key presses) to tens of thousands (sustained key holds). The equal mean and standard deviation (σ ≈ μ) indicates a coefficient of variation of approximately 1, consistent with an exponential or heavy-tailed distribution.

**`realAdExchange` (red) — lowest-scale cluster.** The six AdExchange files form a compact cluster in the lower-left region (μ ≈ 0.05–0.5, σ ≈ 0.1–0.7). These CPC/CPM rates are inherently bounded to small positive numbers (fractional dollar values per impression), placing them at the opposite end of the scale spectrum from the byte-scale AWS metrics.

**`realTweets` (pink) — large bubbles, mid-scale.** The Twitter files form a prominent cluster of large bubbles at (μ ≈ 10–100, σ ≈ 10–200). The bubble size reflects the high row count of these files (~15,000 rows each), and their vertical spread on the plot reflects the diversity in tweet volume scales across different stock tickers (AAPL, GOOG vs KO, PFE).

**`artificialNoAnomaly` and `artificialWithAnomaly` (blue and orange) — controlled mid-scale.** Both synthetic categories cluster around (μ ≈ 10–50, σ ≈ 10–80), consistent with the engineered value ranges of the synthetic generators. Their tight clustering within each category reflects the controlled nature of the generation process.


## Implications

The nine-order-of-magnitude spread along both axes in this figure is the single most important quantitative finding for preprocessing decisions. It establishes beyond visual doubt that:

1. **No global threshold is meaningful.** A fixed alert threshold on raw values would fire exclusively on high-scale metrics (byte counts) while being completely insensitive to low-scale metrics (AdExchange CPC rates). Detectors must normalise internally.

2. **Z-score normalisation is scale-invariant by construction** but requires a stable mean and variance estimate — which the non-stationary AWS files (Figure 8) cannot provide globally. Per-file, rolling-window normalisation is required.

3. **Log transformation would compress the inter-file scale range** (from 9 decades to ~9 units on a log₁₀ axis) but would not affect intra-file detection sensitivity, and would introduce negative infinity for zero-valued observations (present in 16 integer-valued files). The marginal benefit does not justify the complication.

4. **The power-law mean–variance relationship validates the use of relative (ratio-based) scoring.** When σ ∝ μ, a relative excursion score (raw value / local μ) is scale-invariant across the corpus — a 2× elevation above baseline has the same relative magnitude at μ=0.1 and μ=10⁷. The detector's robust MAD normalisation achieves exactly this relative scaling.
