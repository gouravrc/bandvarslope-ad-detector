# Figure 3: Value Distribution by Category — Box Plot with Outlier Projection

**Source figure:** `eda/output/category_boxplots.png`
**Dataset:** NAB, 58 files, 365,558 observations across 7 categories


## Description

This figure presents a side-by-side box plot of the value distribution for each of the seven NAB categories. Each box encodes the interquartile range (IQR: Q1 to Q3), the median (horizontal line within the box), and whiskers extending to 1.5× IQR. Individual observations beyond the whisker bounds are rendered as open circles (outliers). File count per category is annotated below each category label.


## Methodology

Box statistics (Q1, median, Q3, IQR, whiskers) were computed on the full pooled value column for each category across all constituent files. Individual outlier points are plotted as open circles to avoid overplotting. The y-axis is expressed in units of 10⁸ to accommodate the extreme upper range of the `realAWSCloudwatch` category, which contains network and disk byte metrics reaching 8.64×10⁸.


## Observations

**Absolute dominance of `realAWSCloudwatch` scale.** The most striking feature of this figure is the total visual compression of all categories except `realAWSCloudwatch`. Six of seven categories occupy a narrow band indistinguishable from zero on the shared linear axis, while `realAWSCloudwatch` extends to 8.64×10⁸. This single observation encapsulates the core scale heterogeneity finding of the EDA: the corpus spans nine orders of magnitude in raw value, and a shared linear axis cannot simultaneously represent both the structure of the low-scale categories and the range of the high-scale ones.

**`realAWSCloudwatch` outlier cloud.** The `realAWSCloudwatch` column displays a dense vertical scatter of outlier points extending from approximately 1.5×10⁸ to 8.64×10⁸. These are not anomalous readings in the detection sense — they correspond to network and disk transfer byte counts during normal high-throughput periods. The box itself (IQR) is compressed near the origin, confirming that the bulk of the CPU percentage values in this category fall in the 0–100 range; only the byte-scale metrics elevate the tail.

**Low-scale categories are not visible at this axis.** The categories `artificialNoAnomaly`, `artificialWithAnomaly`, `realAdExchange`, `realKnownCause`, `realTraffic`, and `realTweets` all appear as flat orange median lines at y ≈ 0 on the 10⁸ axis. This is a scale-induced visual artefact, not evidence that these distributions are trivial. Per-category inspection (Figure 2) is required to characterise these distributions.

**Implication of the IQR structure.** For each category, the IQR is a small fraction of the whisker extent, and the whisker extent is itself a small fraction of the maximum outlier reach. This indicates uniformly heavy-tailed distributions across the corpus — the spread cannot be adequately summarised by mean ± standard deviation. Robust statistics (median, IQR, MAD) are the appropriate summary measures.


## Implications

The visual evidence here directly motivates the use of per-file robust normalisation in the detector. A global or cross-category normalisation strategy would require the detector to treat a CPU reading of 50% and a network throughput of 5×10⁷ bytes in the same numerical framework — which is statistically incoherent. The detector's causal prefix scoring independently calibrates each file's expected range, making it invariant to the absolute scale of the input signal. This figure provides the most compact empirical argument for that architectural choice.
