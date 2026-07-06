# Figure 6: Time Series Gallery — Representative Files with Anomaly Window Annotation

**Source figure:** `eda/output/time_series_gallery.png`
**Dataset:** NAB, one representative file per category (7 panels), with anomaly windows marked


## Description

This seven-panel figure presents the complete time series for one representative file from each NAB category, plotted in chronological order. Anomaly-labeled windows are highlighted as orange-shaded vertical bands. Anomaly window boundaries are marked with vertical dashed lines. Each panel title includes the file name and median sampling cadence. The figure enables visual inspection of the temporal structure, regularity, signal-to-noise characteristics, and anomaly placement within each category.


## Methodology

For each category, a representative file was selected to illustrate the typical temporal character of that domain. The full time series (all rows, chronological order) is plotted as a continuous blue line. Anomaly window shading was applied by marking all timestamps with `is_anomaly = True` and rendering contiguous anomaly blocks as filled orange rectangles. Anomaly window boundary timestamps were extracted from `combined_windows.json`. The sampling cadence shown in each title is the median inter-observation interval in seconds.


## Observations

**`art_daily_no_noise.csv` (cadence = 300s): Ideal periodic synthetic baseline.** The signal is a perfectly regular square wave alternating between two discrete levels (approximately 20 and 70) with a fixed period of approximately 288 steps (~1 day at 5-minute cadence). No noise is present — the signal is piecewise constant. This file serves as the canonical negative control for the corpus: a maximally regular, anomaly-free signal against which a detector should produce zero alerts.

**`art_daily_jumpsup.csv` (cadence = 300s): Periodic baseline with injected level shift.** The baseline follows the same daily square wave pattern as `art_daily_no_noise.csv`. The anomaly window (orange shading, visible in the middle third of the series) corresponds to an upward level shift — the entire periodic wave is displaced vertically by approximately 80–100 units during the anomaly window. The shift is abrupt at onset and abrupt at recovery, producing a clear step-function anomaly profile. The shading confirms that the labeled window captures the full duration of the elevated period.

**`exchange-2_cpc_results.csv` (cadence = 3600s): Noisy financial metric with gradual trend.** The CPC (cost per click) series exhibits a noisy, slowly varying trend over a multi-month window (2011 July to 2011 September). The signal mean drifts across the observation window, and multiple anomaly windows (orange bands) are interspersed throughout the series. This is one of the most challenging files in the corpus: the anomalies correspond to sudden CPC drops or spikes superimposed on a non-stationary trend, and the anomaly windows are multiple and non-contiguous. The hourly cadence (3600s) means that 50 lags = ~2 days.

**`ec2_cpu_utilization_5f5533.csv` (cadence = 300s): CPU regime change.** The EC2 CPU time series runs from February 14 to March 1, 2014 (~14 days, ~4,032 observations). A clear level shift is visible approximately midway through the series — the CPU utilisation drops from a stable regime of ~50% to a new stable regime of ~35%. This is the canonical concept drift scenario: a permanent baseline shift caused by a workload change or autoscaling event. The anomaly windows (orange) mark the periods around both the initial shift and a subsequent anomalous spike. The band channel's causal prefix scoring is specifically designed to detect these transitions.

**`machine_temperature_system_failure.csv` (cadence = 300s): Thermal oscillation with failure signature.** The machine temperature signal exhibits characteristic diurnal oscillation (the machine temperature rises and falls with a ~24-hour period reflecting ambient temperature cycling). The anomaly window (orange shading) captures a prominent temperature spike — a rapid elevation above the normal oscillatory range followed by an irregular recovery pattern. Notably, the anomaly is visually distinct from the normal oscillation: the spike amplitude exceeds the daily range by approximately 20–30%, and the post-spike recovery is oscillatory rather than smooth. This is a physically interpretable anomaly — a hardware fault causing thermal runaway.

**`occupancy_t4013.csv` (cadence = 300s): Traffic occupancy with cyclical daily pattern.** The road occupancy signal shows a regular daily cycle reflecting traffic rush-hour peaks and overnight troughs, with period approximately 288 steps (1 day at 5-minute intervals). The anomaly window (orange band) appears during a period of elevated occupancy — a sustained traffic disruption event. The anomaly is most visible as an extension of the elevated-occupancy duration beyond the normal rush-hour window.

**`Twitter_volume_AAPL.csv` (cadence = 300s): Heavy-tailed social media volume with episodic spikes.** The AAPL tweet volume series spans approximately five months (January–May 2015), with 15,902 observations. The signal is predominantly near-zero, with discrete spikes of varying amplitude (up to ~14,000 volume units) corresponding to corporate events, earnings announcements, and market news. The anomaly windows (orange) are placed around the highest-amplitude spikes, though the signal contains many smaller spikes that are not labeled — consistent with NAB's design philosophy that only the most contextually anomalous events are labeled.


## Implications

The gallery confirms that the NAB corpus encompasses qualitatively distinct anomaly archetypes: (1) abrupt level shift (art_daily_jumpsup, ec2 CPU), (2) gradual trend with superimposed events (exchange CPC), (3) physical failure signature (machine temperature), (4) sustained anomalous state (traffic occupancy), and (5) sparse high-amplitude spikes (Twitter). A detector that relies solely on a single channel (e.g., raw bandwidth excursion) will be optimised for some archetypes and blind to others. The three-channel band+var+slope architecture addresses this by providing coverage across level, volatility, and temporal rate-of-change axes simultaneously.
