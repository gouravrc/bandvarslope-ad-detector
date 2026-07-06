"""Two-panel diagnostic plot for the detector."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .enums import Plotting as P


def _dedupe_legend(ax, loc=P.LEGEND_LOC.value):
    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    uniq = [(h, l) for h, l in zip(handles, labels)
            if not (l in seen or seen.update({l: 1}))]
    if uniq:
        ax.legend(*zip(*uniq), loc=loc)


def plot_results(df, train_end, val_end, label_windows,
                 test_ts, cp_te, threshold, alerts_te,
                 te_hits, te_n, te_fa, out_path):
    n = len(df)
    fig, axes = plt.subplots(2, 1, figsize=P.FIG_SIZE.value, sharex=False)

    # Top: full series + splits + ground-truth anomaly windows
    ax = axes[0]
    ax.plot(df.timestamp, df.value, lw=P.SERIES_LW.value, color=P.SERIES_COLOR.value, label="CPU %")
    for s, e in label_windows:
        ax.axvspan(s, e, color=P.ANOMALY_COLOR.value, alpha=P.ANOMALY_ALPHA_TOP.value,
                   label="labeled anomaly")
    ax.axvline(df.timestamp.iloc[train_end], color=P.SPLIT_COLOR.value,
               ls=P.SPLIT_LS.value, lw=P.SPLIT_LW.value)
    ax.axvline(df.timestamp.iloc[val_end],   color=P.SPLIT_COLOR.value,
               ls=P.SPLIT_LS.value, lw=P.SPLIT_LW.value)
    text_y = df.value.max() * P.SPLIT_TEXT_Y_FRAC.value
    ax.text(df.timestamp.iloc[train_end // 2],            text_y, "TRAIN", ha="center")
    ax.text(df.timestamp.iloc[(train_end + val_end) // 2], text_y, "VAL",   ha="center")
    ax.text(df.timestamp.iloc[(val_end + n) // 2],         text_y, "TEST",  ha="center")
    ax.set_title("Real NAB AWS CloudWatch EC2 CPU: data, splits, ground-truth anomalies")
    ax.set_ylabel("CPU %")
    _dedupe_legend(ax)

    # Bottom: change-point score + threshold + detections + true windows
    ax = axes[1]
    ax.plot(test_ts, cp_te, lw=P.CP_LW.value, color=P.CP_COLOR.value, label="change-point score")
    ax.axhline(threshold, color=P.THR_COLOR.value, ls=P.THR_LS.value, lw=P.THR_LW.value,
               label=f"threshold={threshold:.2f}")
    ax.axhline(0, color=P.ZERO_LINE_COLOR.value, lw=P.ZERO_LINE_LW.value)
    test_start = df.timestamp.iloc[val_end]
    for s, e in label_windows:
        if e >= test_start:
            ax.axvspan(max(s, test_start), e,
                       color=P.ANOMALY_COLOR.value, alpha=P.ANOMALY_ALPHA_BOTTOM.value,
                       label="labeled anomaly")
    flagged_ts = test_ts[alerts_te == 1]
    ax.scatter(flagged_ts, cp_te[alerts_te == 1],
               color=P.FLAGGED_COLOR.value, s=P.FLAGGED_SIZE.value,
               zorder=P.FLAGGED_ZORDER.value, label="LSTM flagged")
    ax.set_title(f"Test set: change-point detector + debounce  |  "
                 f"detected {te_hits}/{te_n} windows, {te_fa} false alarms  "
                 f"({int(alerts_te.sum())} total alerts)")
    ax.set_ylabel("(short_mean - long_mean) / long_std")
    _dedupe_legend(ax)

    plt.tight_layout()
    plt.savefig(out_path, dpi=P.DPI.value)
    return out_path
