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


def _bandpass_qrs(s: NDArray, fs: float) -> NDArray:
    """Zero-phase 5–20 Hz Butterworth bandpass filter safe for low fs and short signals."""
    nyq = 0.5 * float(fs)
    high_hz = min(20.0, 0.45 * float(fs))
    low_hz = min(5.0, 0.40 * high_hz)
    if nyq <= 0.0 or high_hz <= low_hz or low_hz <= 0.0 or high_hz >= nyq:
        return s

    sos = butter(2, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    min_len = 3 * (2 * sos.shape[0] + 1) + 1
    if len(s) < min_len:
        return s
    try:
        return sosfiltfilt(sos, s)
    except ValueError:
        return s


def _local_baseline(s: NDArray, idx: int, fs: float) -> float:
    """Robust local isoelectric baseline estimated as the median around *idx*."""
    base_half = max(5, int(round(0.200 * float(fs)))) if fs > 0.0 else max(5, len(s) // 10)
    b_lo = max(0, idx - base_half)
    b_hi = min(len(s), idx + base_half + 1)
    return float(np.median(s[b_lo:b_hi]))


def detect_r_peaks(
    signal: NDArray,
    fs: float = 250.0,
    refractory_ms: float = 260.0,
) -> NDArray[np.intp]:
    """Detect R-peaks in a 1-D ECG signal (polarity-independent Pan-Tompkins).

    Pipeline:
      1. Zero-phase 5–20 Hz bandpass filter (safe for low ``fs`` and short signals).
      2. First derivative and squaring (highlights steep QRS slopes regardless of sign).
      3. Moving-window integration (~135 ms, merges RS/rSr' complexes into one pulse).
      4. Adaptive energy threshold with physiological refractory period (~260 ms).
      5. Exact local extremum refinement within ±40 ms on the original signal via
         ``argmax(|x - local_baseline|)`` (with dominant-polarity tie-breaker for
         symmetric biphasic complexes).

    Parameters
    ----------
    signal : NDArray
        1-D ECG signal (baseline-centered or raw).
    fs : float
        Sampling frequency in Hz (samples per second).
    refractory_ms : float
        Physiological refractory period in milliseconds (default 260 ms).

    Returns
    -------
    NDArray[np.intp]
        1-D integer array of detected R-peak sample indices.
    """
    sig = np.asarray(signal, dtype=np.float64).ravel()
    if len(sig) < 10 or not np.isfinite(fs) or fs <= 0.0 or not np.all(np.isfinite(sig)):
        return np.array([], dtype=int)
    if float(np.std(sig)) < 1e-12:
        return np.array([], dtype=int)

    fs_f = float(fs)
    s = sig - float(np.median(sig))

    # 1. Zero-phase 5–20 Hz bandpass filter
    filtered = _bandpass_qrs(s, fs_f)

    # 2. Derivative + squaring (polarity-independent QRS energy)
    diff = np.gradient(filtered)
    energy = diff ** 2

    # 3. Moving-window integration (~135 ms, odd kernel for zero phase shift)
    win = max(3, int(round(0.135 * fs_f)))
    if win % 2 == 0:
        win += 1
    max_odd = len(energy) if len(energy) % 2 == 1 else max(1, len(energy) - 1)
    win = min(win, max_odd)
    if win < 1:
        return np.array([], dtype=int)
    kernel = np.ones(win, dtype=np.float64) / float(win)
    envelope = np.convolve(energy, kernel, mode="same")

    # 4. Outlier-robust adaptive threshold + physiological refractory period
    # Never scale from global np.max(envelope), so a single 4x–5x edge artifact
    # cannot suppress normal QRS complexes in the same window.
    base_env = float(np.median(envelope))
    above_base = envelope[envelope > base_env]
    if len(above_base) == 0 or float(np.percentile(above_base, 95.0)) <= 1e-18:
        return np.array([], dtype=int)

    min_distance = max(1, int(round((float(refractory_ms) / 1000.0) * fs_f)))
    mad_env = float(np.median(np.abs(envelope - base_env)))
    p95 = float(np.percentile(envelope, 95.0))
    if p95 > base_env + 1e-18:
        soft_scale = p95 - base_env
    else:
        soft_scale = float(np.median(above_base)) - base_env

    soft_thr = base_env + max(3.0 * mad_env, 0.01 * soft_scale, 1e-18)
    raw_peaks, _ = find_peaks(envelope, distance=min_distance, height=soft_thr)
    if len(raw_peaks) == 0:
        return np.array([], dtype=int)

    peak_energies = np.sort(envelope[raw_peaks])[::-1]
    duration_s = len(s) / fs_f
    if len(peak_energies) == 1:
        ref = float(peak_energies[0])
    elif len(peak_energies) == 2:
        ref = (
            float(peak_energies[1])
            if peak_energies[0] > 6.0 * max(peak_energies[1], 1e-18)
            else float(np.median(peak_energies))
        )
    else:
        k = max(3, min(len(peak_energies), int(round(duration_s * 0.8))))
        ref = float(np.median(peak_energies[:k]))

    dyn = max(ref - base_env, 1e-18)
    clipped_env = np.minimum(envelope, base_env + 2.0 * dyn)
    robust_mean = float(np.mean(clipped_env))
    height_thr = base_env + 0.18 * dyn
    if ref > 3.0 * robust_mean:
        height_thr = max(height_thr, 1.5 * robust_mean)
    prom_thr = 0.12 * dyn

    cand_peaks, _ = find_peaks(
        envelope,
        distance=min_distance,
        height=height_thr,
        prominence=prom_thr,
    )
    if len(cand_peaks) == 0:
        return np.array([], dtype=int)

    # 5. Refine each candidate within ±40 ms on original signal via argmax(|x - baseline|)
    half_win = max(1, int(round(0.040 * fs_f)))

    cand_info = []
    pos_vals = []
    neg_vals = []
    for c in cand_peaks:
        c_idx = int(c)
        loc_base = _local_baseline(s, c_idx, fs_f)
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
        if max(pos_amp, neg_amp) > 1.18 * max(min(pos_amp, neg_amp), 1e-12):
            rel_idx = int(np.argmax(np.abs(seg)))
        else:
            # Tie-breaker for nearly symmetric biphasic RS complexes
            rel_idx = int(np.argmax(seg)) if dom_pos else int(np.argmin(seg))
        idx = lo + rel_idx
        score = abs(float(seg[rel_idx]))
        refined.append((idx, score))

    # Enforce refractory period after refinement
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
    refractory_ms: float = 260.0,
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
        Refractory period in milliseconds (default 260 ms).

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

    if r_count >= 1 and sig_mv_arr is not None and np.all(np.isfinite(sig_mv_arr)):
        amps = np.array(
            [
                float(sig_mv_arr[int(p)] - _local_baseline(sig_mv_arr, int(p), float(fs)))
                for p in peaks
            ],
            dtype=np.float64,
        )
        mean_abs = float(np.mean(np.abs(amps)))
        neg_frac = float(np.mean(amps < 0.0))
        result["R_amp_mV"] = -mean_abs if neg_frac >= 0.75 else mean_abs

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
