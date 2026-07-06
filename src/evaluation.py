"""Alert-level evaluation: did each labelled window get at least one alert?"""
import numpy as np


def windows_hit(alerts, labels):
    """Return (hits, n_windows, false_alarms) where false alarms fire outside any window."""
    in_window = labels == 1
    boundaries = np.diff(np.concatenate([[0], in_window.astype(int), [0]]))
    starts = np.where(boundaries == 1)[0]
    ends   = np.where(boundaries == -1)[0]
    hits = sum(alerts[s:e].sum() > 0 for s, e in zip(starts, ends))
    false_alarms = int(alerts[~in_window].sum())
    return hits, len(starts), false_alarms
