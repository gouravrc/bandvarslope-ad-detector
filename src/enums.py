"""
Single source of truth for every hardcoded value in the project.

- Pure-int groups use `IntEnum` — members are also `int` instances and work
  directly in arithmetic, as slice indices, and as function arguments without
  needing `.value`.
- `Paths` uses a `str + Enum` mixin so members are real `str` instances.
- Mixed-type groups (`Training`, `Detector`, etc.) use plain `Enum` —
  access the underlying value via `.value`.

Aliasing note: where two members share a numeric value (e.g. Window.HISTORY
and Window.COOLDOWN both = 24), Python treats the second declaration as an
alias of the first. The value still resolves correctly; only introspection
(`.name`) reports the canonical member.
"""
from enum import Enum, IntEnum


class StrEnum(str, Enum):
    """Mixin: members are real `str` instances usable without `.value`."""


class Paths(StrEnum):
    DATASET_CSV = "dataset/data/realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv"
    LABELS_JSON = "dataset/labels/combined_windows.json"
    LABEL_KEY   = "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv"
    OUTPUT_PNG  = "output/lstm_anomaly_detector_v2_changepoint.png"


class BenchmarkPaths(StrEnum):
    NAB_ROOT        = "benchmark/NAB"
    NAB_LABELS_JSON = "benchmark/NAB/labels/combined_windows.json"
    NAB_DATA_DIR    = "benchmark/NAB/data"
    CACHE_FILE      = "benchmark/files/nab_per_file_cache.json"
    OUTPUT_JSON     = "benchmark/files/nab_lstm_changepoint_scores.json"
    COMPARISON_MD   = "benchmark/files/nab_benchmark_comparison.md"


class BenchmarkConfig(Enum):
    TRAIN_FRACTION   = 0.50
    MIN_TRAIN_ROWS   = 50
    SEEDS            = (42, 43, 44, 45, 46)
    DATALOADER_BATCH = 128


class Window(IntEnum):
    """Rolling-window sizes in 5-minute steps."""
    HISTORY              = 24    # 2h LSTM input
    SMOOTH               = 12    # 1h residual smoother
    SHORT                = 6     # 30m change-point short window
    LONG                 = 72    # 6h change-point long window
    COOLDOWN             = 24    # 2h alert debounce (aliases HISTORY by value)
    ROLLING_MIN_PERIODS  = 1
    ONLINE_REFIT_EVERY   = 288   # 24h between refits
    ONLINE_REFIT_WINDOW  = 864   # 72h refit window
    CHANNEL_VAR          = 6     # rolling variance window (30 min)
    CHANNEL_SLOPE        = 6     # rolling slope window (30 min, aliases SHORT)


class HTM(IntEnum):
    """HTM-style sparse encoder parameters."""
    N_BITS      = 400
    N_ACTIVE    = 21
    MEMORY_LEN  = 100


class Split(IntEnum):
    TRAIN_GAP = 50


class Model(IntEnum):
    HIDDEN      = 32
    LAYERS      = 1
    INPUT_SIZE  = 1   # aliases LAYERS
    OUTPUT_SIZE = 1   # aliases LAYERS


class Training(Enum):
    """Mixed int/float — use `.value` at call sites."""
    SEED                = 42
    EPOCHS              = 20
    BATCH_SIZE          = 64
    LR                  = 1e-3
    ONLINE_REFIT_EPOCHS = 5


class Detector(Enum):
    """All detector-level constants — use `.value` at call sites."""
    # Legacy change-point constants (kept for v1/v2 compatibility)
    THRESHOLD_FRACTION  = 0.8
    ZSCORE_EPS          = 1e-9
    CHANGEPOINT_EPS     = 1e-3
    LONG_STD_FILLNA     = 1.0
    DEBOUNCE_INIT_LAST  = -(10 ** 9)

    # Banked detection params (band+var+slope, NAB 82.01)
    K                   = 3.0    # band half-width in spread units
    W_LOCAL             = 48     # local context window in rows (4h at 5-min)

    # Robust spread / MAD
    MAD_CONSTANT        = 1.4826  # consistency factor: σ̂ = MAD × 1.4826 (Gaussian)
    GLOBAL_FLOOR_COEFF  = 0.01    # fraction of IQR used as minimum spread floor

    # KDE core
    KDE_PDF_FLOOR       = 1e-12   # minimum KDE pdf value before log (avoids log(0))
    KDE_MIN_SAMPLES     = 5       # minimum normal points to fit a KDE per phase/window
    CORE_SEP_PERCENTILE = 99      # percentile for separability gap in self-selection
    CORE_SEP_MULTIPLIER = 1.05    # KDE must beat MAD sep by this factor to self-select

    # Log-transform gate
    SKEW_THRESHOLD      = 1.0    # skewness above which log1p transform is applied

    # Causal normalisation
    CAUSAL_PREFIX_MIN   = 5      # minimum prefix normal points for causal_normmax
    DENOM_FLOOR         = 0.1    # minimum renormalisation denominator (avoids ÷ near-zero)

    # Deployable operating point
    FIXED_THRESHOLD     = 0.01   # fixed combined-score threshold for streaming deployment

    # RCA direction helper
    DIRECTION_FLOOR     = 1.0    # denominator floor in relative direction threshold


class Seasonality(Enum):
    """ACF/FFT seasonality detection constants — use `.value` at call sites."""
    STRENGTH_THRESHOLD      = 0.3   # minimum ACF peak height to declare series seasonal
    MIN_LENGTH              = 4     # minimum series length to attempt detection
    DETREND_WINDOW_MIN      = 5     # minimum detrending running-median window
    DETREND_WINDOW_FRAC     = 20    # denominator: window = max(MIN, n // FRAC)
    ACF_PEAK_HEIGHT         = 0.1   # scipy find_peaks minimum height
    ACF_PEAK_DISTANCE       = 2     # scipy find_peaks minimum lag distance
    FFT_CROSS_CHECK_MIN     = 3     # minimum absolute lag discrepancy to override ACF
    FFT_CROSS_CHECK_FRAC    = 0.2   # fractional tolerance: max(MIN, FRAC × period)


class PhaseDrift(Enum):
    """Period-drift channel constants — use `.value` at call sites."""
    STRIDE_FRAC  = 4    # stride = prefix_period // STRIDE_FRAC
    MIN_PERIOD   = 10   # minimum prefix_period (steps) to activate channel
    MIN_PREFIX   = 2    # minimum full periods required in prefix
    DETREND_FRAC = 20   # detrend window = max(5, seg_len // DETREND_FRAC)


class NABConfig(Enum):
    """NAB Sweeper configuration — use `.value` at call sites."""
    PROBATION_PERCENT    = 0.15   # fraction of series excluded from scoring (probation)
    NULL_SCORE_THRESHOLD = 1.1    # threshold above which null-detector score is counted
    TP_WEIGHT            = 1.0    # true positive reward weight
    FP_WEIGHT            = 0.11   # false positive penalty weight
    FN_WEIGHT            = 1.0    # false negative penalty weight
    TN_WEIGHT            = 1.0    # true negative weight (unused by Sweeper directly)


class GridSearch(Enum):
    """Hyperparameter grid used during training to select banked params."""
    K_VALUES        = (2.5, 3.0, 3.5, 4.0)        # bandwidth multiplier candidates
    PERSIST_VALUES  = (1, 2, 3, 6, 12, 24)         # persist_steps candidates
    FA_CEILINGS     = (0.5, 1.0, 2.0)              # max false alarms per train file
    CHOSEN_CEILING  = 1.0                           # ceiling used to select final params


class Channels(Enum):
    """Single source of truth for channel names across pipeline and streaming.

    PIPELINE  — channels evaluated in offline batch scoring (detector/pipeline.py).
                Includes deseas and lstm, which require a full-series fit.
    STREAMING — channels used in real-time incremental scoring (simulator/streaming.py,
                plot_diagnostics.py). Excludes deseas/lstm (need full refit) and
                adds period_drift (computable incrementally from a rolling window).
    """
    PIPELINE  = ("band", "var", "slope", "deseas", "lstm")
    STREAMING = ("band", "var", "slope", "period_drift")


class RCA(Enum):
    """Root Cause Analysis engine constants — use `.value` at call sites."""
    LOOKBACK                    = 6     # steps each side for direction / pct_change
    CONTEXT_LOOKBACK            = 12    # steps before alert for context window
    CONTEXT_LOOKAHEAD           = 6     # steps after alert for context window
    DIRECTION_THRESHOLD         = 0.05  # relative Δ threshold for up/down classification
    MARGIN_RATIO_CAP            = 10.0  # maximum reportable margin_ratio (iter4 engine)
    CALIBRATION_ROUND_DECIMALS  = 4     # decimal places for uncalibrated-channel check
    SEVERITY_CRITICAL           = 0.5   # margin_ratio above which alert is critical
    SEVERITY_HIGH               = 0.2   # margin_ratio for high severity
    SEVERITY_MEDIUM             = 0.05  # margin_ratio for medium severity


class DataStats(Enum):
    """EDA statistics constants — use `.value` at call sites."""
    GAP_THRESHOLD_MULTIPLIER = 2      # gap = interval > MULTIPLIER × median cadence
    ADF_MAXLAG               = 10     # ADF test maximum lag
    ADF_PVALUE_THRESHOLD     = 0.05   # p-value below which series is declared stationary


class EDAPlotting(Enum):
    """EDA-specific plotting constants — use `.value` at call sites."""
    PALETTE                      = "tab10"
    DPI                          = 150
    TITLE_FONTSIZE               = 13
    LABEL_FONTSIZE               = 11
    HIST_BINS                    = 50
    ACF_LAGS                     = 50
    HEATMAP_VMIN                 = -5
    HEATMAP_VMAX                 = 5
    ANNOTATION_CONTRAST_THRESHOLD = 3    # |val| above this → white text on heatmap
    ANOMALY_SHADE_ALPHA          = 0.2
    SCATTER_SIZE_DIVISOR         = 10    # n_rows / DIVISOR = scatter marker size
    BOXPLOT_LOG_RATIO_THRESHOLD  = 100   # max/min ratio above which y-axis is log-scaled


class Plotting(Enum):
    """Mixed tuple/int/float/str — use `.value` at call sites."""
    FIG_SIZE   = (14, 7)
    DPI        = 120
    LEGEND_LOC = "upper left"

    SERIES_COLOR = "#2563eb"
    SERIES_LW    = 0.7

    ANOMALY_COLOR        = "red"
    ANOMALY_ALPHA_TOP    = 0.25
    ANOMALY_ALPHA_BOTTOM = 0.2

    SPLIT_COLOR       = "gray"
    SPLIT_LW          = 1
    SPLIT_LS          = "--"
    SPLIT_TEXT_Y_FRAC = 0.95

    CP_COLOR = "#0f766e"
    CP_LW    = 0.8

    THR_COLOR = "orange"
    THR_LW    = 1.2
    THR_LS    = "--"

    ZERO_LINE_COLOR = "gray"   # aliases SPLIT_COLOR
    ZERO_LINE_LW    = 0.5

    FLAGGED_COLOR  = "red"     # aliases ANOMALY_COLOR
    FLAGGED_SIZE   = 15
    FLAGGED_ZORDER = 5
