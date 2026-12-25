"""
TopoCardio Lab — Classical Cardiology & Heart Rate Variability (HRV) Metrics.

Provides adaptive R-peak detection and standard time-domain HRV metrics
for comparison with topological data analysis (TDA) invariants.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, find_peaks, sosfiltfilt


def detect_r_peaks(
    signal: NDArray,
    fs: float = 250.0,
    refractory_ms: float = 220.0,
) -> NDArray[np.intp]:
    """Detect R-peaks in a 1-D ECG signal (positive or negative QRS polarity).

    Uses a zero-phase 5–20 Hz bandpass filter followed by a Pan-Tompkins-style
    squared-derivative energy envelope and moving-window integration to isolate
    sharp QRS complexes regardless of lead polarity while suppressing broad ST
    domes and T waves. Each candidate is then refined to the exact local
    extremum within ±40 ms on the original signal with dominant-polarity
    consistency.

    Parameters
    ----------
    signal : NDArray
        1-D ECG signal (baseline-centered or raw).
    fs : float
        Sampling frequency in Hz (samples per second).
    refractory_ms : float
        Physiological refractory period in milliseconds (default 220 ms).

    Returns
    -------
    NDArray[np.intp]
        1-D integer array of detected R-peak sample indices.
    """
    sig = np.asarray(signal, dtype=np.float64).ravel()
    if len(sig) < 10 or fs <= 0.0 or float(np.std(sig)) < 1e-12:
        return np.array([], dtype=int)

    s = sig - float(np.median(sig))

    # Zero-phase 5–20 Hz bandpass filter (suppresses baseline wander, ST domes, T waves)
    nyq = 0.5 * float(fs)
    if nyq > 6.0 and len(s) >= 24:
        low = min(5.0, 0.3 * nyq) / nyq
        high = min(20.0, 0.85 * nyq) / nyq
        sos = butter(2, [low, high], btype="bandpass", output="sos")
        filtered = sosfiltfilt(sos, s)
    else:
        filtered = s

    # Polarity-invariant Pan-Tompkins energy envelope (zero phase shift)
    diff = np.gradient(filtered)
    energy = diff ** 2
    win = max(3, int(round(0.080 * float(fs))))
    if win % 2 == 0:
        win += 1
    kernel = np.ones(win, dtype=np.float64) / float(win)
    envelope = np.convolve(energy, kernel, mode="same")

    emax = float(np.max(envelope))
    if emax <= 1e-18:
        return np.array([], dtype=int)

    # Adaptive thresholding (handles multi-beat ECGs, extrasystoles/AFib, and sparse impulses)
    p99 = float(np.percentile(envelope, 99.0))
    ref = emax if p99 < 0.05 * emax else p99
    base_env = float(np.median(envelope))
    dyn = max(ref - base_env, 1e-18)
    mean_env = float(np.mean(envelope))
    height_thr = base_env + 0.15 * dyn
    if ref > 3.0 * mean_env:
        height_thr = max(height_thr, 2.0 * mean_env)
    prom_thr = 0.10 * dyn

    min_distance = max(1, int(round((refractory_ms / 1000.0) * float(fs))))
    cand_peaks, _ = find_peaks(
        envelope,
        distance=min_distance,
        height=height_thr,
        prominence=prom_thr,
    )
    if len(cand_peaks) == 0:
        return np.array([], dtype=int)

    # Refine each candidate to the local extremum within ±40 ms on the original signal
    half_win = max(1, int(round(0.040 * float(fs))))
    base_half = max(half_win * 3, int(round(0.120 * float(fs))))

    cand_info = []
    pos_vals = []
    neg_vals = []
    for c in cand_peaks:
        c_idx = int(c)
        b_lo = max(0, c_idx - base_half)
        b_hi = min(len(s), c_idx + base_half + 1)
        loc_base = float(np.median(s[b_lo:b_hi]))

        lo = max(0, c_idx - half_win)
        hi = min(len(s), c_idx + half_win + 1)
        seg = s[lo:hi] - loc_base
        pos_amp = float(np.max(seg))
        neg_amp = float(-np.min(seg))
        cand_info.append((lo, seg, pos_amp, neg_amp))
        pos_vals.append(pos_amp)
        neg_vals.append(neg_amp)

    dom_pos = float(np.median(pos_vals)) >= float(np.median(neg_vals))

    refined = []
    for lo, seg, pos_amp, neg_amp in cand_info:
        if dom_pos:
            rel_idx = int(np.argmin(seg)) if neg_amp > 1.3 * max(pos_amp, 1e-12) else int(np.argmax(seg))
        else:
            rel_idx = int(np.argmax(seg)) if pos_amp > 1.3 * max(neg_amp, 1e-12) else int(np.argmin(seg))
        idx = lo + rel_idx
        score = abs(float(seg[rel_idx]))
        refined.append((idx, score))

    # Enforce refractory distance after refinement
    refined.sort(key=lambda item: item[0])
    kept: list[int] = []
    kept_scores: list[float] = []
    for idx, score in refined:
        if not kept or (idx - kept[-1]) >= min_distance:
            kept.append(idx)
            kept_scores.append(score)
        elif score > kept_scores[-1]:
            kept[-1] = idx
            kept_scores[-1] = score

    return np.asarray(kept, dtype=int)


def compute_hrv_metrics(
    signal_z: NDArray,
    fs: float = 250.0,
    signal_mv: Optional[NDArray] = None,
    refractory_ms: float = 220.0,
) -> Dict[str, Any]:
    """Compute classical time-domain HRV metrics and mean R-wave amplitude.

    Parameters
    ----------
    signal_z : NDArray
        1-D normalized ECG signal.
    fs : float
        Sampling rate in Hz.
    signal_mv : NDArray, optional
        Calibrated signal in millivolts (used for peak detection and R amplitude).
    refractory_ms : float
        Refractory period in milliseconds.

    Returns
    -------
    dict
        Contains ``r_peaks``, ``rr_intervals_ms``, ``R_peaks_count``,
        ``HR_mean``, ``HR_min``, ``HR_max``, ``Mean_RR``, ``SDNN``,
        ``RMSSD``, ``pNN50``, ``CV_RR``, ``R_amp_mV``.
    """
    sig_z = np.asarray(signal_z, dtype=np.float64).ravel()
    use_mv = (
        signal_mv is not None
        and len(np.asarray(signal_mv).ravel()) == len(sig_z)
        and len(sig_z) > 0
    )
    sig_mv_arr = np.asarray(signal_mv, dtype=np.float64).ravel() if use_mv else None
    detect_src = sig_mv_arr if sig_mv_arr is not None else sig_z

    peaks = detect_r_peaks(detect_src, fs=fs, refractory_ms=refractory_ms)
    r_count = int(len(peaks))

    result: Dict[str, Any] = {
        "r_peaks": peaks,
        "rr_intervals_ms": np.array([], dtype=np.float64),
        "R_peaks_count": r_count,
        "HR_mean": float("nan"),
        "HR_min": float("nan"),
        "HR_max": float("nan"),
        "Mean_RR": float("nan"),
        "SDNN": float("nan"),
        "RMSSD": float("nan"),
        "pNN50": float("nan"),
        "CV_RR": float("nan"),
        "R_amp_mV": float("nan"),
    }

    if r_count >= 1 and sig_mv_arr is not None:
        baseline = float(np.median(sig_mv_arr))
        result["R_amp_mV"] = float(np.mean(sig_mv_arr[peaks] - baseline))

    if r_count >= 2 and fs > 0.0:
        rr_ms = np.diff(peaks).astype(np.float64) / float(fs) * 1000.0
        rr_ms = rr_ms[rr_ms > 0.0]
        if len(rr_ms) >= 1:
            mean_rr = float(np.mean(rr_ms))
            inst_hr = 60000.0 / rr_ms
            result["rr_intervals_ms"] = rr_ms
            result["Mean_RR"] = mean_rr
            result["HR_mean"] = float(60000.0 / mean_rr) if mean_rr > 0.0 else float("nan")
            result["HR_min"] = float(np.min(inst_hr))
            result["HR_max"] = float(np.max(inst_hr))

        if len(rr_ms) >= 2:
            sdnn = float(np.std(rr_ms, ddof=1))
            diff_rr = np.diff(rr_ms)
            rmssd = float(np.sqrt(np.mean(diff_rr ** 2)))
            pnn50 = float(np.mean(np.abs(diff_rr) > 50.0) * 100.0)
            cv_rr = float((sdnn / result["Mean_RR"]) * 100.0) if result["Mean_RR"] > 0.0 else float("nan")
            result["SDNN"] = sdnn
            result["RMSSD"] = rmssd
            result["pNN50"] = pnn50
            result["CV_RR"] = cv_rr

    return result
