"""
TopoCardio Lab — Classical Cardiology & Heart Rate Variability (HRV) Metrics.

Provides adaptive R-peak detection and standard time-domain HRV metrics
for comparison with topological data analysis (TDA) invariants.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks


def detect_r_peaks(
    signal: NDArray,
    fs: float = 250.0,
    refractory_ms: float = 220.0,
) -> NDArray[np.intp]:
    """Detect R-peaks in a 1-D ECG signal using adaptive amplitude & prominence thresholds.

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
    std = float(np.std(s))
    p995 = float(np.percentile(s, 99.5))
    if p995 <= 0.0:
        return np.array([], dtype=int)

    min_distance = max(1, int(round((refractory_ms / 1000.0) * float(fs))))
    height_thr = max(0.45 * p995, 1.5 * std)
    prom_thr = max(0.35 * p995, 1.2 * std)

    peaks, _ = find_peaks(
        s,
        distance=min_distance,
        height=height_thr,
        prominence=prom_thr,
    )
    return peaks.astype(int)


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
