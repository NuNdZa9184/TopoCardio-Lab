"""
TopoCardio Lab — Asynchronous Background Workers for UI.
"""

from __future__ import annotations

import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThread, Signal, Slot

from core.digitizer import (
    CalibrationParams,
    extract_signal_columnwise,
    extract_signal_viterbi,
)
from core.embedding import compute_ami, compute_fnn, takens_embedding
from core.hrv_metrics import compute_hrv_metrics
from core.tda_engine import (
    aaft_surrogate_test,
    compute_metric,
    compute_persistence,
    get_all_metrics,
)


class WorkerSignals(QObject):
    """Signals for background workers carrying request_id."""
    started = Signal(int)
    progress = Signal(int, int, str)  # request_id, percentage, status message
    finished = Signal(int, object)    # request_id, result object
    error = Signal(int, str)          # request_id, error message traceback


def _safe_emit_error(signals: WorkerSignals, request_id: int, err_msg: str) -> None:
    try:
        signals.error.emit(request_id, err_msg)
    except Exception:
        pass


class DigitizationWorker(QRunnable):
    """Background worker for ECG trace extraction."""

    def __init__(
        self,
        image_or_path: Any,
        y_start: float,
        y_end: float,
        x_start: float,
        x_end: float,
        method: str = "viterbi",
        brightness_threshold: float = 50.0,
        smoothing_window: int = 11,
        continuity_weight: float = 0.01,
        remove_baseline: bool = True,
        calibration: Optional[CalibrationParams] = None,
        request_id: int = 0,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.request_id = int(request_id)
        self.signals = WorkerSignals()
        self.image_or_path = image_or_path
        self.y_start = y_start
        self.y_end = y_end
        self.x_start = x_start
        self.x_end = x_end
        self.method = method
        self.brightness_threshold = brightness_threshold
        self.smoothing_window = smoothing_window
        self.continuity_weight = continuity_weight
        self.remove_baseline = remove_baseline
        if calibration is not None:
            self.calibration = CalibrationParams(
                px_per_mm=calibration.px_per_mm,
                paper_speed_mm_per_s=calibration.paper_speed_mm_per_s,
                amplitude_mm_per_mv=calibration.amplitude_mm_per_mv,
            )
        else:
            self.calibration = None

    @Slot()
    def run(self) -> None:
        try:
            self.signals.started.emit(self.request_id)
            cal = self.calibration if self.calibration is not None else CalibrationParams()
            if self.method == "columnwise":
                sig_z, sig_mv = extract_signal_columnwise(
                    self.image_or_path,
                    y_start=self.y_start,
                    y_end=self.y_end,
                    x_start=self.x_start,
                    x_end=self.x_end,
                    brightness_threshold=self.brightness_threshold,
                    smoothing_window=self.smoothing_window,
                    remove_baseline=self.remove_baseline,
                    calibration=cal,
                    return_calibrated=True,
                )
            else:
                sig_z, sig_mv = extract_signal_viterbi(
                    self.image_or_path,
                    y_start=self.y_start,
                    y_end=self.y_end,
                    x_start=self.x_start,
                    x_end=self.x_end,
                    continuity_weight=self.continuity_weight,
                    brightness_threshold=self.brightness_threshold,
                    smoothing_window=self.smoothing_window,
                    remove_baseline=self.remove_baseline,
                    calibration=cal,
                    return_calibrated=True,
                )
            self.signals.finished.emit(
                self.request_id,
                {
                    "signal": sig_z,
                    "signal_mv": sig_mv,
                    "fs": cal.fs,
                },
            )
        except Exception:
            _safe_emit_error(self.signals, self.request_id, traceback.format_exc())


class AnalysisWorker(QRunnable):
    """Background worker for Takens embedding and TDA persistence calculation."""

    def __init__(
        self,
        signal: np.ndarray,
        delay: int = 6,
        dimension: int = 3,
        reference_dgms: Optional[List[np.ndarray]] = None,
        signal_mv: Optional[np.ndarray] = None,
        fs: float = 250.0,
        request_id: int = 0,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.request_id = int(request_id)
        self.signals = WorkerSignals()
        self.signal = signal
        self.delay = delay
        self.dimension = dimension
        self.reference_dgms = reference_dgms
        self.signal_mv = signal_mv
        self.fs = fs

    @Slot()
    def run(self) -> None:
        try:
            self.signals.started.emit(self.request_id)
            # 1. Takens embedding
            cloud = takens_embedding(self.signal, delay=self.delay, dimension=self.dimension)

            # 2. Ripser persistence
            res = compute_persistence(cloud, maxdim=1)
            dgms = res["dgms"]

            # 3. Compute all registered TDA metrics
            metrics_dict = {}
            for name, meta in get_all_metrics().items():
                try:
                    val = compute_metric(
                        name, dgms=dgms, reference_dgms=self.reference_dgms, dim=1
                    )
                    metrics_dict[name] = val
                except Exception:
                    metrics_dict[name] = float("nan")

            # 4. Compute classical HRV metrics & R-peaks
            hrv_dict = compute_hrv_metrics(
                self.signal,
                fs=self.fs,
                signal_mv=self.signal_mv,
            )

            result = {
                "cloud": cloud,
                "dgms": dgms,
                "metrics": metrics_dict,
                "hrv": hrv_dict,
                "delay": self.delay,
                "dimension": self.dimension,
            }
            self.signals.finished.emit(self.request_id, result)
        except Exception:
            _safe_emit_error(self.signals, self.request_id, traceback.format_exc())


class ParameterEstimationWorker(QRunnable):
    """Background worker for AMI and FNN computation."""

    def __init__(
        self,
        signal: np.ndarray,
        max_lag: int = 40,
        max_dim: int = 6,
        request_id: int = 0,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.request_id = int(request_id)
        self.signals = WorkerSignals()
        self.signal = signal
        self.max_lag = max_lag
        self.max_dim = max_dim

    @Slot()
    def run(self) -> None:
        try:
            self.signals.started.emit(self.request_id)
            n = len(self.signal)
            eff_max_lag = min(self.max_lag, max(5, n // 4))
            # AMI
            ami_vals, optimal_tau = compute_ami(self.signal, max_lag=eff_max_lag)
            # Ensure FNN has enough samples for at least dim=2 and up to max_dim
            eff_max_dim = min(self.max_dim, max(1, (n - 2) // max(optimal_tau, 1)))
            if eff_max_dim < 2:
                # Fallback tau if optimal_tau is too large for the ROI length
                fnn_tau = max(1, (n - 2) // 3)
                eff_max_dim = min(self.max_dim, max(1, (n - 2) // fnn_tau))
            else:
                fnn_tau = optimal_tau

            fnn_vals, optimal_d = compute_fnn(self.signal, delay=fnn_tau, max_dim=eff_max_dim)

            result = {
                "ami_vals": ami_vals,
                "optimal_tau": optimal_tau,
                "fnn_vals": fnn_vals,
                "optimal_d": optimal_d,
            }
            self.signals.finished.emit(self.request_id, result)
        except Exception:
            _safe_emit_error(self.signals, self.request_id, traceback.format_exc())


class SurrogateWorker(QRunnable):
    """Background worker for AAFT surrogate test."""

    def __init__(
        self,
        signal: np.ndarray,
        delay: int,
        dimension: int,
        n_surrogates: int = 20,
        metric_name: str = "max_h1_persistence",
        request_id: int = 0,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.request_id = int(request_id)
        self.signals = WorkerSignals()
        self.signal = signal
        self.delay = delay
        self.dimension = dimension
        self.n_surrogates = n_surrogates
        self.metric_name = metric_name

    @Slot()
    def run(self) -> None:
        try:
            self.signals.started.emit(self.request_id)
            res = aaft_surrogate_test(
                signal=self.signal,
                delay=self.delay,
                dimension=self.dimension,
                n_surrogates=self.n_surrogates,
                metric_name=self.metric_name,
            )
            self.signals.finished.emit(self.request_id, res)
        except Exception:
            _safe_emit_error(self.signals, self.request_id, traceback.format_exc())
