"""
TopoCardio Lab — Test Suite for Core Engine Modules.
"""

import os
import tempfile
import time
import numpy as np
import pytest
from PIL import Image
from ripser import ripser

from core.digitizer import (
    CalibrationParams,
    extract_signal_columnwise,
    extract_signal_viterbi,
    generate_synthetic_ecg,
    evaluate_digitization,
    remove_baseline_wander,
)
from core.embedding import takens_embedding, compute_ami, compute_fnn
from core.hrv_metrics import detect_r_peaks, compute_hrv_metrics
from core.tda_engine import (
    compute_persistence,
    compute_persistence_landscapes,
    compute_betti_curves,
    get_diagram,
    persistent_entropy,
    get_all_metrics,
    compute_metric,
    generate_aaft_surrogate,
    aaft_surrogate_test,
)
from core.datasets import (
    load_ecg_image,
    ROIPreset,
    save_roi_presets,
    load_roi_presets,
    get_default_ecg_configs,
    get_demo_presets,
    discover_sample_scans,
    load_user_presets,
    save_user_preset,
    resource_path,
    user_data_path,
)


# ---------------------------------------------------------------------------
# 1. Synthetic ECG & Digitizer Tests
# ---------------------------------------------------------------------------

def test_synthetic_ecg_generation():
    """Verify synthetic ECG generation returns proper arrays and shapes."""
    for ecg_type in ["normal_sinus", "extrasystole", "afib"]:
        img, signal, t = generate_synthetic_ecg(
            ecg_type=ecg_type, duration_s=2.0, fs=250, noise_level=0.01, add_grid=True
        )
        assert isinstance(img, np.ndarray)
        assert img.ndim == 3 and img.shape[2] == 3
        assert len(signal) == len(t)
        assert len(signal) == int(2.0 * 250)
        assert np.isfinite(signal).all()


def test_digitization_accuracy_on_synthetic():
    """Verify extraction accuracy on synthetic ECG with grid."""
    img, gt, t = generate_synthetic_ecg(
        ecg_type="normal_sinus", duration_s=2.0, fs=250, noise_level=0.0, add_grid=True
    )
    
    # Extract using both methods
    sig_v = extract_signal_viterbi(img, 0.0, 1.0, 0.05, 0.95)
    sig_c = extract_signal_columnwise(img, 0.0, 1.0, 0.05, 0.95)
    
    # Crop ground truth to matching region
    start_idx = int(len(gt) * 0.05)
    end_idx = int(len(gt) * 0.95)
    gt_crop = gt[start_idx:end_idx]
    
    eval_v = evaluate_digitization(gt_crop, sig_v)
    eval_c = evaluate_digitization(gt_crop, sig_c)
    
    # Pearson r should be positive and high
    assert eval_v["pearson_r"] > 0.70, f"Viterbi Pearson r {eval_v['pearson_r']} too low"
    assert eval_c["pearson_r"] > 0.70, f"Column-wise Pearson r {eval_c['pearson_r']} too low"
    assert eval_v["rmse"] < 1.0
    assert eval_c["rmse"] < 1.0


def test_viterbi_wide_and_tall_roi_performance():
    """Verify vectorized banded Viterbi path on a tall/wide synthetic ECG image (400×2000 px)."""
    img, gt, _ = generate_synthetic_ecg(
        ecg_type="normal_sinus", duration_s=8.0, fs=250, noise_level=0.0, add_grid=True
    )
    assert img.shape == (400, 2000, 3)

    t0 = time.perf_counter()
    sig_banded = extract_signal_viterbi(img, 0.0, 1.0, 0.05, 0.95, remove_baseline=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[viterbi 400x2000] elapsed={elapsed_ms:.1f} ms")

    sig_exact = extract_signal_viterbi(img, 50, 350, 0.05, 0.95, remove_baseline=True)
    gt_crop = gt[int(len(gt) * 0.05) : int(len(gt) * 0.95)]
    gt_bl = remove_baseline_wander(gt_crop, fs=250.0, cutoff_hz=0.5)

    assert np.isfinite(sig_banded).all()
    assert evaluate_digitization(gt_bl, sig_banded)["pearson_r"] > 0.90
    assert evaluate_digitization(sig_exact, sig_banded)["pearson_r"] > 0.999


def test_calibration_params():
    """Test px to ms and px to mV conversions."""
    cal = CalibrationParams(px_per_mm=10.0, paper_speed_mm_per_s=25.0, amplitude_mm_per_mv=10.0)
    # 250 px = 25 mm = 1.0 second = 1000 ms
    assert np.isclose(cal.px_to_ms(250.0), 1000.0)
    # 100 px = 10 mm = 1.0 mV
    assert np.isclose(cal.px_to_mv(100.0), 1.0)
    assert np.isclose(cal.fs, 250.0)


def test_baseline_wander_removal():
    """Verify baseline wander removal restores correlation with clean ECG."""
    _, clean_sig, t = generate_synthetic_ecg(
        ecg_type="normal_sinus", duration_s=6.0, fs=250, noise_level=0.0, add_grid=False
    )
    drift = 0.8 * np.sin(2.0 * np.pi * 0.2 * t) + 0.15 * t - 0.3
    drifted = clean_sig + drift

    corrected = remove_baseline_wander(drifted, fs=250.0, cutoff_hz=0.5)
    ev = evaluate_digitization(clean_sig, corrected)
    assert ev["pearson_r"] > 0.90


def test_digitizer_calibrated_output():
    """Verify calibrated mV signal tuple is returned when requested."""
    img, _, _ = generate_synthetic_ecg(
        ecg_type="normal_sinus", duration_s=3.0, fs=250, noise_level=0.0, add_grid=True
    )
    cal = CalibrationParams(px_per_mm=10.0, paper_speed_mm_per_s=25.0, amplitude_mm_per_mv=10.0)
    sig_z, sig_mv = extract_signal_viterbi(
        img, 0.0, 1.0, 0.05, 0.95, remove_baseline=True, calibration=cal, return_calibrated=True
    )
    assert len(sig_z) == len(sig_mv)
    assert np.isclose(np.mean(sig_z), 0.0, atol=1e-6)
    assert np.isclose(np.std(sig_z), 1.0, atol=1e-4)
    assert 0.5 < float(np.max(sig_mv)) < 1.5


def test_hrv_metrics_on_synthetic_sinus():
    """Verify R-peak detection and HRV metrics on regular 75 bpm synthetic ECG."""
    _, sig_mv, _ = generate_synthetic_ecg(
        ecg_type="normal_sinus", duration_s=8.0, fs=250, noise_level=0.01, add_grid=False
    )
    sig_z = (sig_mv - np.mean(sig_mv)) / (np.std(sig_mv) + 1e-8)
    hrv = compute_hrv_metrics(sig_z, fs=250.0, signal_mv=sig_mv)

    assert hrv["R_peaks_count"] >= 8
    assert np.isclose(hrv["HR_mean"], 75.0, atol=3.0)
    assert np.isclose(hrv["Mean_RR"], 800.0, atol=25.0)
    assert hrv["SDNN"] < 20.0
    assert hrv["RMSSD"] < 20.0
    assert hrv["pNN50"] == 0.0
    assert hrv["CV_RR"] < 3.0
    assert 0.6 < hrv["R_amp_mV"] < 1.3


def test_hrv_metrics_on_afib_variability():
    """Verify irregular rhythm yields elevated SDNN and CV_RR."""
    _, sig_mv, _ = generate_synthetic_ecg(
        ecg_type="afib", duration_s=10.0, fs=250, noise_level=0.01, add_grid=False
    )
    sig_z = (sig_mv - np.mean(sig_mv)) / (np.std(sig_mv) + 1e-8)
    hrv = compute_hrv_metrics(sig_z, fs=250.0, signal_mv=sig_mv)

    assert hrv["R_peaks_count"] >= 6
    assert hrv["SDNN"] > 15.0
    assert hrv["CV_RR"] > 2.0


def test_hrv_edge_cases():
    """Verify graceful NaN handling for flat signals and <3 R-peaks."""
    flat = np.zeros(300, dtype=np.float64)
    hrv_flat = compute_hrv_metrics(flat, fs=250.0)
    assert hrv_flat["R_peaks_count"] == 0
    assert np.isnan(hrv_flat["HR_mean"])
    assert np.isnan(hrv_flat["SDNN"])

    # Single peak
    one_peak = np.zeros(500, dtype=np.float64)
    one_peak[200] = 5.0
    hrv_one = compute_hrv_metrics(one_peak, fs=250.0, signal_mv=one_peak)
    assert hrv_one["R_peaks_count"] == 1
    assert np.isnan(hrv_one["Mean_RR"])
    assert np.isnan(hrv_one["SDNN"])
    assert np.isfinite(hrv_one["R_amp_mV"])

    # Two peaks (Mean_RR & HR defined, SDNN/RMSSD/pNN50 NaN)
    two_peaks = np.zeros(500, dtype=np.float64)
    two_peaks[100] = 5.0
    two_peaks[300] = 5.0
    hrv_two = compute_hrv_metrics(two_peaks, fs=250.0, signal_mv=two_peaks)
    assert hrv_two["R_peaks_count"] == 2
    assert np.isclose(hrv_two["Mean_RR"], 800.0, atol=1e-6)
    assert np.isclose(hrv_two["HR_mean"], 75.0, atol=1e-6)
    assert np.isnan(hrv_two["SDNN"])
    assert np.isnan(hrv_two["RMSSD"])
    assert np.isnan(hrv_two["pNN50"])


def test_hrv_reference_rhythm_accuracy():
    """Verify exact peak count, HR_mean (±2 bpm), SDNN (~0), and R_amp_mV on clean 75 bpm sinus ECG."""
    _, sig_mv, _ = generate_synthetic_ecg(
        ecg_type="normal_sinus", duration_s=8.0, fs=250, noise_level=0.0, add_grid=False
    )
    sig_z = (sig_mv - np.mean(sig_mv)) / (np.std(sig_mv) + 1e-8)
    hrv = compute_hrv_metrics(sig_z, fs=250.0, signal_mv=sig_mv)

    assert hrv["R_peaks_count"] == 10
    assert np.isclose(hrv["HR_mean"], 75.0, atol=2.0)
    assert hrv["SDNN"] < 2.0
    assert 0.8 < hrv["R_amp_mV"] < 1.2


def test_hrv_metrics_on_inverted_ecg():
    """Verify polarity invariance: inverted QRS matches count, HR_mean, amplitude magnitude, and peak time (±20 ms)."""
    fs = 250.0
    _, sig_mv, _ = generate_synthetic_ecg(
        ecg_type="normal_sinus", duration_s=8.0, fs=int(fs), noise_level=0.01, add_grid=False
    )
    sig_z = (sig_mv - np.mean(sig_mv)) / (np.std(sig_mv) + 1e-8)
    hrv_pos = compute_hrv_metrics(sig_z, fs=fs, signal_mv=sig_mv)

    inv_mv = -sig_mv
    inv_z = (inv_mv - np.mean(inv_mv)) / (np.std(inv_mv) + 1e-8)
    hrv_neg = compute_hrv_metrics(inv_z, fs=fs, signal_mv=inv_mv)

    assert hrv_neg["R_peaks_count"] == hrv_pos["R_peaks_count"] == 10
    assert np.isclose(hrv_neg["HR_mean"], hrv_pos["HR_mean"], atol=1.0)
    assert np.isclose(hrv_neg["HR_mean"], 75.0, atol=2.0)
    max_diff_ms = float(np.max(np.abs(hrv_neg["r_peaks"] - hrv_pos["r_peaks"]))) / fs * 1000.0
    assert max_diff_ms <= 20.0, f"Peak mismatch {max_diff_ms:.1f} ms > 20 ms"
    assert hrv_neg["R_amp_mV"] < -0.6
    assert np.isclose(abs(hrv_neg["R_amp_mV"]), abs(hrv_pos["R_amp_mV"]), rtol=0.10)


def test_hrv_st_elevation_dome_and_tall_t_rejection():
    """Verify broad 65–75% ST domes, tall T waves, and biphasic RS complexes cause zero false peaks."""
    fs = 250.0
    _, sig_mv, t = generate_synthetic_ecg(
        ecg_type="normal_sinus", duration_s=8.0, fs=int(fs), noise_level=0.0, add_grid=False
    )
    sig_z = (sig_mv - np.mean(sig_mv)) / (np.std(sig_mv) + 1e-8)
    hrv_ref = compute_hrv_metrics(sig_z, fs=fs, signal_mv=sig_mv)
    ref_peaks = hrv_ref["r_peaks"]
    assert len(ref_peaks) == 10

    # Case A: positive QRS + pronounced 75% ST-elevation dome
    st_dome = np.zeros_like(sig_mv)
    for p_idx in ref_peaks:
        peak_t = t[p_idx]
        st_dome += 0.75 * np.exp(-0.5 * ((t - (peak_t + 0.16)) / 0.065) ** 2)
    pos_st = sig_mv + st_dome
    pos_st_z = (pos_st - np.mean(pos_st)) / (np.std(pos_st) + 1e-8)
    hrv_pos_st = compute_hrv_metrics(pos_st_z, fs=fs, signal_mv=pos_st)
    assert hrv_pos_st["R_peaks_count"] == 10
    assert np.isclose(hrv_pos_st["HR_mean"], 75.0, atol=2.0)
    assert float(np.max(np.abs(hrv_pos_st["r_peaks"] - ref_peaks))) / fs * 1000.0 <= 20.0

    # Case B: negative QRS + pronounced 75% positive ST-elevation dome
    inv_st = -sig_mv + st_dome
    inv_st_z = (inv_st - np.mean(inv_st)) / (np.std(inv_st) + 1e-8)
    hrv_inv_st = compute_hrv_metrics(inv_st_z, fs=fs, signal_mv=inv_st)
    assert hrv_inv_st["R_peaks_count"] == 10
    assert np.isclose(hrv_inv_st["HR_mean"], 75.0, atol=2.0)
    assert float(np.max(np.abs(hrv_inv_st["r_peaks"] - ref_peaks))) / fs * 1000.0 <= 20.0
    assert hrv_inv_st["R_amp_mV"] < -0.6

    # Case C: biphasic RS / rSr'-like complex + tall 65% broad T wave
    biphasic = np.zeros_like(t)
    beat_times = np.arange(0.4, 8.0, 0.8)
    for bt in beat_times:
        biphasic += 0.90 * np.exp(-0.5 * ((t - bt) / 0.010) ** 2)
        biphasic -= 0.75 * np.exp(-0.5 * ((t - (bt + 0.028)) / 0.011) ** 2)
        biphasic += 0.65 * np.exp(-0.5 * ((t - (bt + 0.24)) / 0.065) ** 2)
    biphasic_z = (biphasic - np.mean(biphasic)) / (np.std(biphasic) + 1e-8)
    hrv_bi = compute_hrv_metrics(biphasic_z, fs=fs, signal_mv=biphasic)
    assert hrv_bi["R_peaks_count"] == 10
    assert np.isclose(hrv_bi["HR_mean"], 75.0, atol=2.0)
    print(
        f"\n[HRV] pos_st={hrv_pos_st['R_peaks_count']} ({hrv_pos_st['HR_mean']:.1f} bpm), "
        f"inv_st={hrv_inv_st['R_peaks_count']} ({hrv_inv_st['HR_mean']:.1f} bpm, "
        f"R_amp={hrv_inv_st['R_amp_mV']:.2f} mV), "
        f"biphasic+T={hrv_bi['R_peaks_count']} ({hrv_bi['HR_mean']:.1f} bpm)"
    )


def test_hrv_low_fs_and_short_flat_signals():
    """Verify safe handling at low sampling rates (20/50/100 Hz) and short/flat/invalid inputs."""
    for fs in (50.0, 100.0):
        _, sig_mv, _ = generate_synthetic_ecg(
            ecg_type="normal_sinus", duration_s=8.0, fs=int(fs), noise_level=0.0, add_grid=False
        )
        for polarity in (1.0, -1.0):
            s = polarity * sig_mv
            sz = (s - np.mean(s)) / (np.std(s) + 1e-8)
            hrv = compute_hrv_metrics(sz, fs=fs, signal_mv=s)
            assert hrv["R_peaks_count"] == 10, f"fs={fs}, polarity={polarity}: {hrv['R_peaks_count']}"
            assert np.isclose(hrv["HR_mean"], 75.0, atol=3.0)

    # Very low fs = 20 Hz (verifies min(20.0, 0.45 * fs) cutoff clamp does not raise)
    _, sig_20, _ = generate_synthetic_ecg(
        ecg_type="normal_sinus", duration_s=8.0, fs=20, noise_level=0.0, add_grid=False
    )
    res_20 = compute_hrv_metrics(sig_20, fs=20.0, signal_mv=sig_20)
    assert isinstance(res_20["R_peaks_count"], int)

    # Short signals (below padlen), flat non-zero signal, and invalid fs
    for n in (0, 5, 10, 14, 15, 16, 20):
        arr = np.linspace(-1.0, 1.0, n, dtype=np.float64)
        hrv_short = compute_hrv_metrics(arr, fs=250.0, signal_mv=arr)
        assert isinstance(hrv_short["R_peaks_count"], int)

    flat_nonzero = np.full(300, 2.5, dtype=np.float64)
    hrv_flat = compute_hrv_metrics(flat_nonzero, fs=250.0, signal_mv=flat_nonzero)
    assert hrv_flat["R_peaks_count"] == 0
    assert np.isnan(hrv_flat["HR_mean"])
    assert np.isnan(hrv_flat["SDNN"])

    hrv_bad_fs = compute_hrv_metrics(np.sin(np.linspace(0, 10, 200)), fs=0.0)
    assert hrv_bad_fs["R_peaks_count"] == 0
    assert np.isnan(hrv_bad_fs["HR_mean"])


def test_hrv_single_outlier_artifact_robustness():
    """Verify a single sharp 5x edge artifact spike does not suppress normal QRS detection."""
    fs = 250.0
    _, sig_mv, t = generate_synthetic_ecg(
        ecg_type="normal_sinus", duration_s=8.0, fs=int(fs), noise_level=0.01, add_grid=False
    )
    sig_z = (sig_mv - np.mean(sig_mv)) / (np.std(sig_mv) + 1e-8)
    hrv_ref = compute_hrv_metrics(sig_z, fs=fs, signal_mv=sig_mv)
    ref_peaks = hrv_ref["r_peaks"]
    assert len(ref_peaks) == 10

    # Inject a single sharp 5.0 mV artifact spike near the left edge (5x normal R wave)
    artifact = 5.0 * np.exp(-0.5 * ((t - 0.06) / 0.008) ** 2)
    sig_art = sig_mv + artifact
    sig_art_z = (sig_art - np.mean(sig_art)) / (np.std(sig_art) + 1e-8)
    hrv_art = compute_hrv_metrics(sig_art_z, fs=fs, signal_mv=sig_art)
    det_peaks = hrv_art["r_peaks"]

    matched = 0
    for rp in ref_peaks:
        min_diff_ms = float(np.min(np.abs(det_peaks - rp))) / fs * 1000.0
        assert min_diff_ms <= 20.0, f"Missed QRS peak at {rp} (nearest={min_diff_ms:.1f} ms)"
        matched += 1

    print(
        f"\n[HRV outlier 5x] matched={matched}/{len(ref_peaks)}, "
        f"total_detected={len(det_peaks)}, HR_mean={hrv_art['HR_mean']:.1f} bpm"
    )


def test_hrv_mixed_polarity_r_amplitude():
    """Verify alternating positive/negative QRS complexes are all detected and R_amp_mV does not cancel."""
    fs = 250.0
    duration_s = 8.0
    t = np.linspace(0.0, duration_s, int(duration_s * fs), endpoint=False)
    sig_mv = np.zeros_like(t)

    beat_times = np.arange(0.4, duration_s, 0.8)  # 10 beats at 75 bpm
    for i, bt in enumerate(beat_times):
        sign = 1.0 if i % 2 == 0 else -1.0
        sig_mv += sign * 1.0 * np.exp(-0.5 * ((t - bt) / 0.008) ** 2)
        sig_mv += sign * 0.25 * np.exp(-0.5 * ((t - (bt + 0.22)) / 0.055) ** 2)

    sig_z = (sig_mv - np.mean(sig_mv)) / (np.std(sig_mv) + 1e-8)
    hrv = compute_hrv_metrics(sig_z, fs=fs, signal_mv=sig_mv)

    assert hrv["R_peaks_count"] == 10
    assert np.isclose(hrv["HR_mean"], 75.0, atol=2.0)
    assert hrv["R_amp_mV"] >= 0.7, f"Mixed-polarity R_amp_mV cancelled: {hrv['R_amp_mV']}"

    # Two-beat mixed case: 1 positive (+1.0 mV) and 1 negative (-1.0 mV)
    t2 = np.linspace(0.0, 2.0, int(2.0 * fs), endpoint=False)
    two_mixed = (
        1.0 * np.exp(-0.5 * ((t2 - 0.5) / 0.008) ** 2)
        - 1.0 * np.exp(-0.5 * ((t2 - 1.3) / 0.008) ** 2)
    )
    two_z = (two_mixed - np.mean(two_mixed)) / (np.std(two_mixed) + 1e-8)
    hrv_two = compute_hrv_metrics(two_z, fs=fs, signal_mv=two_mixed)
    assert hrv_two["R_peaks_count"] == 2
    assert hrv_two["R_amp_mV"] >= 0.7, f"2-beat mixed R_amp_mV cancelled: {hrv_two['R_amp_mV']}"

    print(
        f"\n[HRV mixed polarity] 10-beat count={hrv['R_peaks_count']}, R_amp={hrv['R_amp_mV']:.3f} mV; "
        f"2-beat count={hrv_two['R_peaks_count']}, R_amp={hrv_two['R_amp_mV']:.3f} mV"
    )


# ---------------------------------------------------------------------------
# 2. Embedding Tests (Takens, AMI, FNN)
# ---------------------------------------------------------------------------

def test_takens_embedding_shape():
    """Verify Takens embedding produces correct array shape."""
    signal = np.sin(np.linspace(0, 10, 200))
    delay = 5
    dimension = 3
    embedded = takens_embedding(signal, delay=delay, dimension=dimension)
    expected_rows = len(signal) - (dimension - 1) * delay
    assert embedded.shape == (expected_rows, dimension)


def test_takens_embedding_values():
    """Verify exact values of Takens embedding for a simple sequence."""
    signal = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    embedded = takens_embedding(signal, delay=1, dimension=2)
    expected = np.array([
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5]
    ], dtype=float)
    assert np.allclose(embedded, expected)


def test_ami_deterministic():
    """Verify AMI computation is strictly deterministic for fixed inputs."""
    rng = np.random.default_rng(42)
    sig = rng.standard_normal(300)
    ami1, tau1 = compute_ami(sig, max_lag=20)
    ami2, tau2 = compute_ami(sig, max_lag=20)
    assert np.allclose(ami1, ami2)
    assert tau1 == tau2


def test_ami_finds_minimum():
    """Verify AMI finds a sensible minimum for a periodic sine signal."""
    # Sine wave with 40 samples per period: first minimum is around period/4 = 10
    t = np.linspace(0, 8 * np.pi, 160)
    sig = np.sin(t)
    ami, tau = compute_ami(sig, max_lag=30)
    assert 5 <= tau <= 15


def test_fnn_deterministic():
    """Verify FNN computation is deterministic."""
    t = np.linspace(0, 10 * np.pi, 400)
    sig = np.sin(t)
    fnn1, dim1 = compute_fnn(sig, delay=10, max_dim=5)
    fnn2, dim2 = compute_fnn(sig, delay=10, max_dim=5)
    assert np.allclose(fnn1, fnn2)
    assert dim1 == dim2


def test_fnn_low_dimension_for_simple_signal():
    """A pure 1D sine wave should embed in low dimension (d=2 or d=3)."""
    t = np.linspace(0, 20 * np.pi, 600)
    sig = np.sin(t)
    fnn, opt_dim = compute_fnn(sig, delay=15, max_dim=5)
    # By dimension 2 or 3, FNN fraction should drop sharply
    assert fnn[1] < 0.10 or fnn[2] < 0.10
    assert opt_dim <= 4


# ---------------------------------------------------------------------------
# 3. TDA Engine Tests
# ---------------------------------------------------------------------------

def test_persistence_computation():
    """Circle point cloud must have an evident persistent H1 feature."""
    theta = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    res = compute_persistence(circle, maxdim=1)
    assert "dgms" in res
    h1 = res["dgms"][1]
    assert len(h1) > 0
    lifetimes = h1[:, 1] - h1[:, 0]
    assert np.max(lifetimes) > 0.5


def test_ripser_landmark_speedup_2000_points():
    """Verify greedy landmark subsampling speeds up ripser below 250 ms on a 2000-point ECG cloud."""
    _, sig_mv, _ = generate_synthetic_ecg(
        ecg_type="normal_sinus", duration_s=8.1, fs=250, noise_level=0.01, add_grid=False
    )
    sig_z = (sig_mv - np.mean(sig_mv)) / (np.std(sig_mv) + 1e-8)
    cloud = takens_embedding(sig_z, delay=6, dimension=3)[:2000]
    assert cloud.shape == (2000, 3)

    t0 = time.perf_counter()
    res_raw = ripser(cloud, maxdim=1)
    t_raw_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res = compute_persistence(cloud, maxdim=1)
    t_opt_ms = (time.perf_counter() - t1) * 1000.0

    raw_h1 = compute_metric("max_h1_persistence", dgms=res_raw["dgms"])
    opt_h1 = compute_metric("max_h1_persistence", dgms=res["dgms"])

    print(
        f"\n[ripser 2000 pts] raw={t_raw_ms:.1f} ms, opt={t_opt_ms:.1f} ms, "
        f"speedup={t_raw_ms - t_opt_ms:.1f} ms, max_h1 raw={raw_h1:.4f} opt={opt_h1:.4f}"
    )
    assert t_opt_ms < 250.0
    assert t_opt_ms < t_raw_ms
    assert len(res["idx_perm"]) == 350
    assert len(res["dgms"][0]) == 350
    assert opt_h1 > 0.5
    assert np.isclose(opt_h1, raw_h1, rtol=0.15)

    # Also verify a 2500-point ECG cloud finishes below 250 ms
    _, sig_2500, _ = generate_synthetic_ecg(
        ecg_type="normal_sinus", duration_s=10.1, fs=250, noise_level=0.01, add_grid=False
    )
    sig_2500_z = (sig_2500 - np.mean(sig_2500)) / (np.std(sig_2500) + 1e-8)
    cloud_2500 = takens_embedding(sig_2500_z, delay=6, dimension=3)[:2500]
    assert cloud_2500.shape == (2500, 3)

    t2 = time.perf_counter()
    res_2500 = compute_persistence(cloud_2500, maxdim=1)
    t_2500_ms = (time.perf_counter() - t2) * 1000.0
    print(f"[ripser 2500 pts] opt={t_2500_ms:.1f} ms")
    assert t_2500_ms < 250.0
    assert len(res_2500["idx_perm"]) == 350
    assert len(res_2500["dgms"][0]) == 350
    assert compute_metric("max_h1_persistence", dgms=res_2500["dgms"]) > 0.5


def test_metric_registry():
    """Verify all required metrics are registered."""
    metrics = get_all_metrics()
    expected_metrics = [
        "max_h1_persistence",
        "mean_h1_persistence",
        "significant_h1_count",
        "total_h1_persistence",
        "persistent_entropy_h0",
        "persistent_entropy_h1",
        "h1_l2_norm",
        "wasserstein_distance",
        "bottleneck_distance",
    ]
    for m in expected_metrics:
        assert m in metrics, f"Metric '{m}' not found in registry"


def test_new_tda_metrics_landscapes_betti():
    """Verify significant_h1_count, total_h1_persistence, landscapes, and Betti curves."""
    theta = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    res = compute_persistence(circle, maxdim=1)
    dgms = res["dgms"]

    sig_cnt = compute_metric("significant_h1_count", dgms=dgms)
    tot_h1 = compute_metric("total_h1_persistence", dgms=dgms)
    max_h1 = compute_metric("max_h1_persistence", dgms=dgms)
    assert sig_cnt >= 1.0
    assert tot_h1 >= max_h1 > 0.5

    # Landscapes on H1
    t_grid, landscapes = compute_persistence_landscapes(dgms[1], num_landscapes=4, resolution=120)
    assert t_grid.shape == (120,)
    assert landscapes.shape == (4, 120)
    assert np.all(landscapes >= 0.0)
    assert np.max(landscapes[0]) > 0.0

    # Empty diagram edge case
    t_empty, l_empty = compute_persistence_landscapes(np.empty((0, 2)), num_landscapes=3, resolution=50)
    assert t_empty.shape == (50,)
    assert l_empty.shape == (3, 50)
    assert np.all(l_empty == 0.0)

    # Betti curves
    eps_grid, b0, b1 = compute_betti_curves(dgms, resolution=150)
    assert eps_grid.shape == (150,)
    assert b0.shape == (150,)
    assert b1.shape == (150,)
    assert b0[0] >= 1
    assert np.max(b1) >= 1


def test_persistent_entropy_nonnegative():
    """Entropy must be non-negative."""
    theta = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    res = compute_persistence(circle, maxdim=1)
    e0 = compute_metric("persistent_entropy_h0", dgms=res["dgms"])
    e1 = compute_metric("persistent_entropy_h1", dgms=res["dgms"])
    assert e0 >= 0.0
    assert e1 >= 0.0


def test_tda_scale_invariance_and_proportionality():
    """Scaling point cloud by factor alpha scales persistence by alpha."""
    theta = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    
    alpha = 2.5
    res1 = compute_persistence(circle, maxdim=1)
    res2 = compute_persistence(circle * alpha, maxdim=1)
    
    max_h1_1 = compute_metric("max_h1_persistence", dgms=res1["dgms"])
    max_h1_2 = compute_metric("max_h1_persistence", dgms=res2["dgms"])
    
    assert np.isclose(max_h1_2, max_h1_1 * alpha, rtol=1e-3)
    
    # Entropy is scale-invariant because probabilities p_i = l_i / sum(l) cancel out alpha!
    ent1 = compute_metric("persistent_entropy_h1", dgms=res1["dgms"])
    ent2 = compute_metric("persistent_entropy_h1", dgms=res2["dgms"])
    assert np.isclose(ent1, ent2, rtol=1e-3)


def test_aaft_surrogate_shape():
    """AAFT surrogate preserves signal length and finite properties."""
    t = np.linspace(0, 4 * np.pi, 200)
    sig = np.sin(t) + 0.1 * np.cos(3 * t)
    surr = generate_aaft_surrogate(sig)
    assert len(surr) == len(sig)
    assert np.isfinite(surr).all()
    # Preserves amplitude distribution exactly (sorted values are identical)
    assert np.allclose(np.sort(surr), np.sort(sig))


# ---------------------------------------------------------------------------
# 4. Datasets Tests
# ---------------------------------------------------------------------------

def test_roi_preset_save_load(tmp_path):
    """Test saving and loading ROI presets."""
    preset_file = str(tmp_path / "presets.json")
    presets = [
        ROIPreset(
            name="Test Normal",
            filepath="ЭКГ(1).png",
            x_start=100,
            y_start=200,
            x_end=500,
            y_end=600,
            method="viterbi",
            delay=8,
            dimension=3,
        )
    ]
    save_roi_presets(presets, preset_file)
    loaded = load_roi_presets(preset_file)
    assert len(loaded) == 1
    assert loaded[0].name == "Test Normal"
    assert loaded[0].x_start == 100
    assert loaded[0].method == "viterbi"
    assert loaded[0].delay == 8
    assert loaded[0].dimension == 3


def test_default_ecg_configs():
    """Verify default configurations list."""
    configs = get_default_ecg_configs()
    assert len(configs) >= 3
    for c in configs:
        assert "filename" in c
        assert "label" in c
        assert "y_start_ratio" in c
        assert "x_start_ratio" in c


def test_demo_presets():
    """Verify built-in demo presets."""
    demos = get_demo_presets()
    assert len(demos) == 3
    ids = [d["id"] for d in demos]
    assert "synth_normal" in ids
    assert "synth_extra" in ids
    assert "synth_afib" in ids


def test_user_presets_persistence(tmp_path):
    """Verify user preset saving and loading."""
    custom_file = str(tmp_path / "test_user_presets.json")
    preset_data = {
        "id": "user_test",
        "label": "My Custom ECG",
        "type": "user",
        "filename": "synthetic:normal_sinus",
        "x_start_ratio": 0.1,
        "x_end_ratio": 0.9,
        "y_start_ratio": 0.2,
        "y_end_ratio": 0.5,
        "method": "viterbi",
        "tau": 5,
        "dim": 3,
    }
    save_user_preset(preset_data, filepath=custom_file)
    loaded = load_user_presets(filepath=custom_file)
    assert len(loaded) == 1
    assert loaded[0]["label"] == "My Custom ECG"
    assert loaded[0]["tau"] == 5


def test_discover_sample_scans(tmp_path):
    """Verify discovery of sample scans."""
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    # Create a small dummy png
    test_img = Image.fromarray(np.full((100, 200), 200, dtype=np.uint8))
    test_img.save(str(samples_dir / "sample_test.png"))

    found = discover_sample_scans(str(samples_dir))
    assert len(found) == 1
    assert found[0]["label"] == "Скан: sample_test.png"
    assert os.path.isfile(found[0]["filename"])


def test_resource_path():
    """Verify resource_path returns valid path."""
    p = resource_path("README.md")
    assert os.path.isabs(p)
    assert os.path.isfile(p)


def test_frozen_resource_and_user_data_paths(monkeypatch, tmp_path):
    """Verify PyInstaller 6+ frozen-mode path separation (_internal vs exe dir / APPDATA)."""
    import sys
    import core.datasets as ds

    app_dir = tmp_path / "app"
    internal_dir = app_dir / "_internal"
    assets_dir = internal_dir / "assets"
    assets_dir.mkdir(parents=True)
    icon_file = assets_dir / "icon.ico"
    icon_file.write_bytes(b"ico")
    fake_exe = app_dir / "TopoCardioLab.exe"
    fake_exe.write_bytes(b"exe")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(internal_dir), raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    # Read-only bundled resource resolves into _internal (_MEIPASS)
    assert os.path.normpath(resource_path("assets/icon.ico")) == os.path.normpath(str(icon_file))

    # Writable user data resolves next to TopoCardioLab.exe, never inside _internal
    presets_path = user_data_path("user_presets.json")
    assert os.path.normpath(presets_path) == os.path.normpath(str(app_dir / "user_presets.json"))
    assert "_internal" not in os.path.relpath(presets_path, app_dir)

    save_user_preset({"label": "FrozenPreset", "tau": 6})
    assert (app_dir / "user_presets.json").is_file()
    assert not (internal_dir / "user_presets.json").exists()
    loaded = load_user_presets()
    assert len(loaded) == 1 and loaded[0]["label"] == "FrozenPreset"

    # When exe dir is write-protected, fall back to %APPDATA%/TopoCardioLab on Windows
    roaming = tmp_path / "roaming"
    monkeypatch.setattr(ds, "_is_dir_writable", lambda _d: False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(roaming))
    fallback_path = user_data_path("user_presets.json")
    assert os.path.normpath(fallback_path) == os.path.normpath(
        str(roaming / "TopoCardioLab" / "user_presets.json")
    )


def test_main_ensure_stdio_redirects_none(monkeypatch):
    """Verify main._ensure_stdio safely replaces None stdout/stderr in windowed builds."""
    import sys
    import main as app_main

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    app_main._ensure_stdio()
    assert sys.stdout is not None and sys.stderr is not None
    out_stream = sys.stdout
    err_stream = sys.stderr
    try:
        out_stream.write("windowed stdout ok\n")
        err_stream.write("windowed stderr ok\n")
        out_stream.flush()
        err_stream.flush()
    finally:
        out_stream.close()
        err_stream.close()
