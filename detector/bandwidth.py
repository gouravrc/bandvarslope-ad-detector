"""Bandwidth engine — builds context-aware normal band and local spread."""
import numpy as np
from scipy.stats import gaussian_kde, skew
from collections import defaultdict

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.enums import Detector


class BandwidthEngine:
    def __init__(self, k=Detector.K.value, w_local=Detector.W_LOCAL.value,
                 skew_threshold=Detector.SKEW_THRESHOLD.value, eps=Detector.ZSCORE_EPS.value):
        self.k = k
        self.w_local = w_local
        self.skew_threshold = skew_threshold
        self.eps = eps

        self.config = {}
        self.lo = None
        self.hi = None
        self.s_local = None
        self.band_excursion_score = None
        self.use_log = False
        self.chosen_core = None
        self._phase_map = None

    def _robust_spread(self, vals, global_floor):
        mad = np.median(np.abs(vals - np.median(vals))) * Detector.MAD_CONSTANT.value
        p95, p50 = np.percentile(vals, [95, 50])
        quantile_spread = max(p95 - p50, 0)
        return max(mad, quantile_spread, global_floor, self.eps)

    def fit(self, values, seasonal, period_steps=None, normal_mask=None):
        a = np.asarray(values, dtype=np.float64)
        n = len(a)
        if normal_mask is None:
            normal_mask = np.ones(n, dtype=bool)

        normal_vals = a[normal_mask]
        global_floor = Detector.GLOBAL_FLOOR_COEFF.value * (np.percentile(normal_vals, 95) - np.percentile(normal_vals, 5)) if len(normal_vals) > 10 else self.eps

        skew_val = skew(normal_vals) if len(normal_vals) > 1 else 0.0
        self.use_log = bool(skew_val > self.skew_threshold and np.all(a >= 0))
        transformed = np.log(a + 1) if self.use_log else a.copy()
        norm_transformed = transformed[normal_mask]
        global_floor_t = Detector.GLOBAL_FLOOR_COEFF.value * (np.percentile(norm_transformed, 95) - np.percentile(norm_transformed, 5)) if len(norm_transformed) > 10 else self.eps
        self.global_floor_t = global_floor_t
        self.a_transformed = transformed

        if seasonal and period_steps is not None and period_steps > 1:
            context = "seasonal"
            phase_indices = [i % period_steps for i in range(n)]
            phase_map = defaultdict(list)
            for i, p in enumerate(phase_indices):
                phase_map[p].append(i)
            self._phase_map = phase_map
            core_a_out = self._core_a_phase(transformed, phase_map, normal_mask, global_floor_t)
            core_b_out = self._core_b_phase(transformed, phase_map, normal_mask, global_floor_t)
        else:
            context = "non_seasonal_rolling"
            self._phase_map = None
            core_a_out = self._core_a_rolling(transformed, self.w_local, normal_mask, global_floor_t)
            core_b_out = self._core_b_rolling(transformed, self.w_local, normal_mask, global_floor_t)

        self.config["context"] = context
        self._self_select(core_a_out, core_b_out, values)
        return self

    def compute_excursion(self, signal, normal_mask):
        a = np.asarray(signal, dtype=np.float64)
        norm_vals = a[normal_mask]
        global_floor = Detector.GLOBAL_FLOOR_COEFF.value * (np.percentile(norm_vals, 95) - np.percentile(norm_vals, 5)) if len(norm_vals) > 10 else self.eps
        context_type = self.config.get("context", "non_seasonal_rolling")
        if context_type == "seasonal" and self._phase_map is not None:
            result = self._core_a_phase(a, self._phase_map, normal_mask, global_floor)
        else:
            result = self._core_a_rolling(a, self.w_local, normal_mask, global_floor)
        return result["score"]

    def _core_a_phase(self, a, phase_map, normal_mask, global_floor):
        n = len(a)
        centre = np.empty(n)
        spread = np.empty(n)
        for p, idxs in phase_map.items():
            norm_idxs = [i for i in idxs if normal_mask[i]]
            if len(norm_idxs) < 2:
                norm_idxs = idxs
            vals = a[norm_idxs]
            med = np.median(vals)
            s = self._robust_spread(vals, global_floor)
            for i in idxs:
                centre[i] = med
                spread[i] = s

        lo = centre - self.k * spread
        hi = centre + self.k * spread
        excursion = np.maximum(0, np.abs(a - centre) - self.k * spread) / (spread + self.eps)
        score = 1 - np.exp(-excursion)
        return {"centre": centre, "spread": spread, "lo": lo, "hi": hi,
                "score": score, "core": "robust_MAD"}

    def _core_a_rolling(self, a, w, normal_mask, global_floor):
        n = len(a)
        centre = np.empty(n)
        spread = np.empty(n)
        half = w // 2
        for i in range(n):
            start = max(0, i - half)
            end = min(n, i + half + 1)
            win_mask = normal_mask[start:end]
            win = a[start:end]
            norm_win = win[win_mask]
            if len(norm_win) < 3:
                norm_win = win
            med = np.median(norm_win)
            s = self._robust_spread(norm_win, global_floor)
            centre[i] = med
            spread[i] = s

        lo = centre - self.k * spread
        hi = centre + self.k * spread
        excursion = np.maximum(0, np.abs(a - centre) - self.k * spread) / (spread + self.eps)
        score = 1 - np.exp(-excursion)
        return {"centre": centre, "spread": spread, "lo": lo, "hi": hi,
                "score": score, "core": "robust_MAD"}

    def _core_b_phase(self, a, phase_map, normal_mask, global_floor):
        n = len(a)
        centre = np.empty(n)
        spread = np.empty(n)
        lo = np.empty(n)
        hi = np.empty(n)
        score = np.empty(n)
        kdes = {}
        for p, idxs in phase_map.items():
            norm_idxs = [i for i in idxs if normal_mask[i]]
            if len(norm_idxs) < Detector.KDE_MIN_SAMPLES.value:
                kdes[p] = None
                continue
            vals = a[norm_idxs]
            try:
                kde = gaussian_kde(vals, bw_method="scott")
                kdes[p] = kde
            except Exception:
                kdes[p] = None
        for p, idxs in phase_map.items():
            kde = kdes[p]
            vals_all = a[idxs]
            if kde is None:
                norm_idxs = [i for i in idxs if normal_mask[i]]
                fit_vals = a[norm_idxs] if len(norm_idxs) >= 2 else vals_all
                med = np.median(fit_vals)
                s = self._robust_spread(fit_vals, global_floor)
                for i in idxs:
                    centre[i] = med
                    spread[i] = s
                    lo[i] = med - self.k * s
                    hi[i] = med + self.k * s
                    score[i] = 0.0
            else:
                neg_logs = -np.log(np.maximum(kde.evaluate(vals_all), Detector.KDE_PDF_FLOOR.value))
                if np.ptp(neg_logs) > self.eps:
                    neg_logs = (neg_logs - neg_logs.min()) / np.ptp(neg_logs)
                else:
                    neg_logs[:] = 0.0
                norm_idxs = [i for i in idxs if normal_mask[i]]
                fit_vals = a[norm_idxs] if len(norm_idxs) >= 2 else vals_all
                med = np.median(fit_vals)
                s = self._robust_spread(fit_vals, global_floor)
                for j, i in enumerate(idxs):
                    centre[i] = med
                    spread[i] = s
                    lo[i] = med - self.k * s
                    hi[i] = med + self.k * s
                    score[i] = neg_logs[j]
        return {"centre": centre, "spread": spread, "lo": lo, "hi": hi,
                "score": score, "core": "KDE"}

    def _core_b_rolling(self, a, w, normal_mask, global_floor):
        n = len(a)
        centre = np.empty(n)
        spread = np.empty(n)
        lo = np.empty(n)
        hi = np.empty(n)
        score = np.empty(n)
        half = w // 2
        for i in range(n):
            start = max(0, i - half)
            end = min(n, i + half + 1)
            win_mask = normal_mask[start:end]
            win = a[start:end]
            norm_win = win[win_mask]
            try:
                kde = gaussian_kde(norm_win, bw_method="scott")
                pdf = kde.evaluate([a[i]])
                neg_log = -np.log(max(pdf[0], Detector.KDE_PDF_FLOOR.value))
                pdf_all = kde.evaluate(norm_win)
                nll_all = -np.log(np.maximum(pdf_all, Detector.KDE_PDF_FLOOR.value))
                if np.ptp(nll_all) > self.eps:
                    neg_log = (neg_log - nll_all.min()) / np.ptp(nll_all)
                else:
                    neg_log = 0.0
                score[i] = neg_log
            except Exception:
                score[i] = 0.0
            fit_win = norm_win if len(norm_win) >= 3 else win
            s = self._robust_spread(fit_win, global_floor)
            centre[i] = np.median(fit_win)
            spread[i] = s
            lo[i] = centre[i] - self.k * s
            hi[i] = centre[i] + self.k * s
        return {"centre": centre, "spread": spread, "lo": lo, "hi": hi,
                "score": score, "core": "KDE"}

    def _self_select(self, core_a, core_b):
        pct = Detector.CORE_SEP_PERCENTILE.value
        a_sep = core_a["score"].max() - np.percentile(core_a["score"], pct)
        b_sep = core_b["score"].max() - np.percentile(core_b["score"], pct)

        if b_sep > a_sep * Detector.CORE_SEP_MULTIPLIER.value:
            best = core_b
            self.chosen_core = "KDE"
        else:
            best = core_a
            self.chosen_core = "robust_MAD"

        self.lo = best["lo"]
        self.hi = best["hi"]
        self.s_local = best["spread"]
        self.centre_transformed = best["centre"].copy()
        self.band_excursion_score = best["score"]
        self.config["core"] = self.chosen_core

        if self.use_log:
            self.lo = np.exp(self.lo) - 1
            self.hi = np.exp(self.hi) - 1
            self.lo = np.maximum(self.lo, 0)
            self.hi = np.maximum(self.hi, 0)

    def predict(self, values):
        return self.lo, self.hi, self.s_local, self.band_excursion_score
