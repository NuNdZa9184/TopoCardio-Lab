"""
TopoCardio Lab — Publication-grade Export Utilities.
Exports scientific figures (300 DPI PNG and vector SVG) with Russian typography
and summary tables (CSV / two-sheet Excel with experiment passport).
"""

from __future__ import annotations

import csv
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for export
import matplotlib.pyplot as plt
from persim import plot_diagrams
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from core.tda_engine import compute_betti_curves, compute_persistence_landscapes


def _format_scalar(val: Any, decimals: int = 4) -> str:
    if val is None:
        return "—"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        return f"{float(val):.{decimals}f}" if np.isfinite(val) else "—"
    return str(val)


def export_figure_publication(
    signal: np.ndarray,
    point_cloud: np.ndarray,
    dgms: List[np.ndarray],
    metrics: Dict[str, float],
    filepath_base: str,
    title: str = "Топологический анализ ЭКГ",
    delay: int = 6,
    dimension: int = 3,
    dpi: int = 300,
    hrv_metrics: Optional[Dict[str, Any]] = None,
    reference_cloud: Optional[np.ndarray] = None,
    overlay_reference: bool = False,
    fs: Optional[float] = None,
) -> Dict[str, str]:
    """Generate and save publication-ready 2x3 scientific figures in .png (300 DPI) and .svg.

    Panels:
      1. Digitized ECG signal with detected R-peaks (if available).
      2. Takens attractor (or Reference vs Current ROI comparison overlay).
      3. Persistence diagram (H0, H1) with key scalar metrics.
      4. H1 Persistence landscapes (layers lambda_1 .. lambda_5).
      5. Betti curves beta_0(eps), beta_1(eps).
      6. Summary card of TDA and HRV metrics.
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })

    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    fig.suptitle(title, fontweight="bold", fontsize=14)

    # 1. Signal plot (+ R-peaks)
    ax1 = fig.add_subplot(2, 3, 1)
    if fs is not None and fs > 0.0:
        time_x = np.arange(len(signal), dtype=np.float64) / float(fs) * 1000.0
        xlabel_sig = "Время (мс)"
    else:
        time_x = np.arange(len(signal), dtype=np.float64)
        xlabel_sig = "Индекс отсчёта t"

    ax1.plot(time_x, signal, color="#1f77b4", lw=1.1, label=r"$x(t)$")
    if hrv_metrics and len(hrv_metrics.get("r_peaks", [])) > 0:
        peaks = np.asarray(hrv_metrics["r_peaks"], dtype=int)
        peaks = peaks[(peaks >= 0) & (peaks < len(signal))]
        if len(peaks) > 0:
            ax1.scatter(
                time_x[peaks],
                signal[peaks],
                color="#d62728",
                marker="^",
                s=36,
                zorder=5,
                label=f"R-пики ({len(peaks)})",
            )
    ax1.set_title("Оцифрованный сигнал ЭКГ", pad=8)
    ax1.set_xlabel(xlabel_sig)
    ax1.set_ylabel("Нормированная амплитуда (Z-score)")
    ax1.legend(loc="upper right", framealpha=0.85)

    # 2. Takens attractor (single or Reference vs Current ROI overlay)
    ax2 = fig.add_subplot(2, 3, 2)
    if overlay_reference and reference_cloud is not None and len(reference_cloud) > 0:
        ax2.plot(
            reference_cloud[:, 0],
            reference_cloud[:, 1],
            color="#60a5fa",
            alpha=0.45,
            lw=0.8,
            label="Эталон (Норма)",
        )
        ax2.scatter(
            reference_cloud[:, 0],
            reference_cloud[:, 1],
            color="#60a5fa",
            s=8,
            alpha=0.35,
            edgecolors="none",
        )
        ax2.plot(
            point_cloud[:, 0],
            point_cloud[:, 1],
            color="#ef4444",
            alpha=0.7,
            lw=0.9,
            label="Текущий ROI",
        )
        ax2.scatter(
            point_cloud[:, 0],
            point_cloud[:, 1],
            color="#dc2626",
            s=10,
            alpha=0.85,
            edgecolors="none",
        )
        ax2.set_title(f"Аттрактор: Норма vs Текущий ROI (τ={delay}, d={dimension})", pad=8)
        ax2.legend(loc="upper right", framealpha=0.85)
    else:
        t_idx = np.arange(len(point_cloud))
        ax2.plot(point_cloud[:, 0], point_cloud[:, 1], color="gray", alpha=0.35, lw=0.6)
        scatter = ax2.scatter(
            point_cloud[:, 0],
            point_cloud[:, 1],
            c=t_idx,
            cmap="viridis",
            s=12,
            alpha=0.85,
            edgecolors="none",
        )
        cbar = fig.colorbar(scatter, ax=ax2, pad=0.02, fraction=0.046)
        cbar.set_label("Время t", fontsize=9)
        ax2.set_title(f"Вложение Такенса (τ={delay}, d={dimension})", pad=8)

    ax2.set_xlabel(r"$x(t)$")
    ax2.set_ylabel(rf"$x(t + {delay})$")

    # 3. Persistence diagram
    ax3 = fig.add_subplot(2, 3, 3)
    plot_diagrams(dgms, ax=ax3, show=False, legend=True)

    max_h1 = metrics.get("max_h1_persistence", np.nan)
    sig_h1 = metrics.get("significant_h1_count", np.nan)
    tot_h1 = metrics.get("total_h1_persistence", np.nan)
    entropy_h1 = metrics.get("persistent_entropy_h1", np.nan)
    l2_norm = metrics.get("h1_l2_norm", np.nan)

    metrics_text = (
        f"Max $H_1$: {_format_scalar(max_h1, 3)}\n"
        f"Значимых $H_1$: {_format_scalar(int(round(sig_h1)) if np.isfinite(sig_h1) else None)}\n"
        f"Сумма $H_1$: {_format_scalar(tot_h1, 3)}\n"
        f"Энтропия $H_1$: {_format_scalar(entropy_h1, 3)}\n"
        f"$L_2$-норма $H_1$: {_format_scalar(l2_norm, 3)}"
    )
    ax3.text(
        0.05, 0.95, metrics_text,
        transform=ax3.transAxes,
        fontsize=8.5,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.88, edgecolor="#cccccc"),
    )
    ax3.set_title("Диаграмма персистентности ($H_0, H_1$)", pad=8)
    ax3.set_xlabel("Время рождения (Birth)")
    ax3.set_ylabel("Время смерти (Death)")

    # 4. Persistence Landscapes (H1)
    ax4 = fig.add_subplot(2, 3, 4)
    h1_dgm = dgms[1] if len(dgms) > 1 else np.empty((0, 2))
    t_grid, landscapes = compute_persistence_landscapes(h1_dgm, num_landscapes=5, resolution=200)
    landscape_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for layer_idx in range(landscapes.shape[0]):
        ax4.plot(
            t_grid,
            landscapes[layer_idx],
            color=landscape_colors[layer_idx % len(landscape_colors)],
            lw=1.4,
            label=rf"$\lambda_{{{layer_idx + 1}}}(t)$",
        )
    ax4.set_title("Персистентные ландшафты ($H_1$)", pad=8)
    ax4.set_xlabel("Параметр фильтрации t")
    ax4.set_ylabel("Значение ландшафта λ_k(t)")
    ax4.legend(loc="upper right", framealpha=0.85, ncol=2)

    # 5. Betti Curves (beta_0, beta_1)
    ax5 = fig.add_subplot(2, 3, 5)
    eps_grid, betti_0, betti_1 = compute_betti_curves(dgms, resolution=200)
    l0 = ax5.plot(eps_grid, betti_0, color="#1f77b4", lw=1.6, label=r"$\beta_0(\varepsilon)$ (компоненты)")
    ax5.set_title("Кривые Бетти ($\\beta_0, \\beta_1$)", pad=8)
    ax5.set_xlabel("Радиус фильтрации ε")
    ax5.set_ylabel(r"Число Бетти $\beta_0(\varepsilon)$", color="#1f77b4")
    ax5.tick_params(axis="y", labelcolor="#1f77b4")

    ax5_r = ax5.twinx()
    ax5_r.grid(False)
    l1 = ax5_r.plot(eps_grid, betti_1, color="#d62728", lw=1.6, linestyle="-", label=r"$\beta_1(\varepsilon)$ (циклы)")
    ax5_r.set_ylabel(r"Число Бетти $\beta_1(\varepsilon)$", color="#d62728")
    ax5_r.tick_params(axis="y", labelcolor="#d62728")

    lines = l0 + l1
    labels = [ln.get_label() for ln in lines]
    ax5.legend(lines, labels, loc="upper right", framealpha=0.85)

    # 6. Summary Card (TDA + HRV)
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis("off")
    ax6.set_title("Сводка показателей (TDA и ВСР / HRV)", pad=8)

    hrv = hrv_metrics or {}
    summary_lines = [
        "Топологический анализ (TDA):",
        f"  • Max H1: {_format_scalar(metrics.get('max_h1_persistence'), 4)}",
        f"  • Mean H1: {_format_scalar(metrics.get('mean_h1_persistence'), 4)}",
        f"  • Значимых циклов H1: {_format_scalar(int(round(sig_h1)) if np.isfinite(sig_h1) else None)}",
        f"  • Сумма персистентности H1: {_format_scalar(metrics.get('total_h1_persistence'), 4)}",
        f"  • Энтропия H0 / H1: {_format_scalar(metrics.get('persistent_entropy_h0'), 3)} / {_format_scalar(metrics.get('persistent_entropy_h1'), 3)}",
        f"  • L2-норма H1: {_format_scalar(metrics.get('h1_l2_norm'), 4)}",
        f"  • Вассерштейн / Боттлнек: {_format_scalar(metrics.get('wasserstein_distance'), 4)} / {_format_scalar(metrics.get('bottleneck_distance'), 4)}",
        "",
        "Вариабельность сердечного ритма (ВСР / HRV):",
        f"  • Обнаружено R-пиков: {_format_scalar(hrv.get('R_peaks_count'))}",
        f"  • ЧСС (ср / мин–макс): {_format_scalar(hrv.get('HR_mean'), 1)} ({_format_scalar(hrv.get('HR_min'), 1)}–{_format_scalar(hrv.get('HR_max'), 1)}) уд/мин",
        f"  • Mean RR: {_format_scalar(hrv.get('Mean_RR'), 1)} мс",
        f"  • SDNN: {_format_scalar(hrv.get('SDNN'), 2)} мс",
        f"  • RMSSD: {_format_scalar(hrv.get('RMSSD'), 2)} мс",
        f"  • pNN50 / CV_RR: {_format_scalar(hrv.get('pNN50'), 1)} % / {_format_scalar(hrv.get('CV_RR'), 2)} %",
        f"  • Ср. амплитуда R: {_format_scalar(hrv.get('R_amp_mV'), 3)} мВ",
    ]
    ax6.text(
        0.03, 0.96, "\n".join(summary_lines),
        transform=ax6.transAxes,
        fontsize=9.2,
        verticalalignment="top",
        family="sans-serif",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    os.makedirs(os.path.dirname(os.path.abspath(filepath_base)) or ".", exist_ok=True)
    png_path = f"{filepath_base}.png"
    svg_path = f"{filepath_base}.svg"

    fig.savefig(png_path, dpi=dpi)
    fig.savefig(svg_path, format="svg")
    plt.close(fig)

    return {"png": png_path, "svg": svg_path}


def export_table_csv(data_rows: List[Dict[str, Any]], filepath: str) -> str:
    """Export summary metrics table to CSV file."""
    if not data_rows:
        return filepath

    os.makedirs(os.path.dirname(os.path.abspath(filepath)) or ".", exist_ok=True)
    fieldnames = list(data_rows[0].keys())

    with open(filepath, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter=";")
        writer.writeheader()
        for row in data_rows:
            formatted_row = {}
            for k in fieldnames:
                v = row.get(k)
                if v is None:
                    formatted_row[k] = ""
                elif isinstance(v, (int, np.integer)):
                    formatted_row[k] = str(int(v))
                elif isinstance(v, (float, np.floating)):
                    formatted_row[k] = f"{float(v):.4f}" if np.isfinite(v) else ""
                else:
                    formatted_row[k] = str(v)
            writer.writerow(formatted_row)

    return filepath


def _style_worksheet_table(ws: openpyxl.worksheet.worksheet.Worksheet, n_cols: int, n_rows: int) -> None:
    """Apply consistent scientific header, borders, alignment, and column auto-width."""
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
    header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    thin_border = Border(
        left=Side(style="thin", color="D3D3D3"),
        right=Side(style="thin", color="D3D3D3"),
        top=Side(style="thin", color="D3D3D3"),
        bottom=Side(style="thin", color="D3D3D3"),
    )

    for col_idx in range(1, n_cols + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
        cell.border = thin_border

    for row_idx in range(2, n_rows + 1):
        fill_color = "F2F5F9" if row_idx % 2 == 0 else "FFFFFF"
        row_fill = PatternFill(start_color=fill_color, end_color=fill_color, fill_type="solid")
        for col_idx in range(1, n_cols + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.fill = row_fill
            cell.border = thin_border
            cell.font = Font(name="Calibri", size=10)
            if isinstance(cell.value, (int, float)):
                cell.alignment = Alignment(horizontal="right")
            else:
                cell.alignment = Alignment(horizontal="left")

    for col in ws.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        col_letter = openpyxl.utils.get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 48)


def export_table_xlsx(
    data_rows: List[Dict[str, Any]],
    filepath: str,
    experiment_passport: Optional[Dict[str, Any]] = None,
) -> str:
    """Export summary metrics table to styled two-sheet Excel (.xlsx) workbook.

    Sheets:
      1. ``Результаты`` — numeric TDA + HRV metrics for statistical / correlation analysis.
      2. ``Паспорт эксперимента`` — timestamp, embedding/calibration parameters, and AAFT test summary.
    """
    if not data_rows:
        return filepath

    os.makedirs(os.path.dirname(os.path.abspath(filepath)) or ".", exist_ok=True)
    wb = openpyxl.Workbook()

    # Sheet 1: Results
    ws = wb.active
    ws.title = "Результаты"

    headers = list(data_rows[0].keys())
    ws.append(headers)

    for row_idx, row in enumerate(data_rows, start=2):
        row_values = []
        for h in headers:
            v = row.get(h, None)
            if v is None:
                row_values.append(None)
            elif isinstance(v, (int, np.integer)):
                row_values.append(int(v))
            elif isinstance(v, (float, np.floating)):
                row_values.append(round(float(v), 4) if np.isfinite(v) else None)
            else:
                row_values.append(str(v))
        ws.append(row_values)

        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            if isinstance(cell.value, int):
                cell.number_format = "0"
            elif isinstance(cell.value, float):
                cell.number_format = "0.0000"

    _style_worksheet_table(ws, n_cols=len(headers), n_rows=len(data_rows) + 1)

    # Sheet 2: Experiment Passport
    ws_pass = wb.create_sheet("Паспорт эксперимента")
    ws_pass.append(["Параметр", "Значение"])

    passport = experiment_passport or {}
    aaft_executed = bool(passport.get("aaft_executed", False))
    aaft_z = passport.get("aaft_z_score")
    aaft_p = passport.get("aaft_p_value")

    passport_rows = [
        ("Дата и время экспорта", passport.get("exported_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))),
        ("Задержка вложения Такенса (τ)", passport.get("tau", "Не указано")),
        ("Размерность вложения Такенса (d)", passport.get("dimension", "Не указано")),
        ("Калибровка: пикселей на мм (px_per_mm)", passport.get("px_per_mm", "Не указано")),
        ("Калибровка: скорость ленты (мм/с)", passport.get("paper_speed_mm_per_s", "Не указано")),
        ("Калибровка: усиление (мм/мВ)", passport.get("amplitude_mm_per_mv", "Не указано")),
        ("Метод оцифровки", passport.get("method", "Не указано")),
        ("Фильтр дрейфа изолинии", passport.get("remove_baseline", "Не указано")),
        ("Порог яркости", passport.get("brightness_threshold", "Не указано")),
        ("Окно сглаживания (Savitzky-Golay)", passport.get("smoothing_window", "Не указано")),
        ("Выбранный эталон (Норма)", passport.get("reference_label", "Не задан")),
        ("Тест суррогатов AAFT", "Выполнен" if aaft_executed else "Не выполнялся"),
        ("Метрика AAFT", passport.get("aaft_metric", "—") if aaft_executed else "—"),
        ("Число суррогатов AAFT", passport.get("aaft_n_surrogates", "—") if aaft_executed else "—"),
        ("AAFT z-score", round(float(aaft_z), 4) if aaft_executed and aaft_z is not None and np.isfinite(aaft_z) else "—"),
        ("AAFT p-value", float(f"{float(aaft_p):.6g}") if aaft_executed and aaft_p is not None and np.isfinite(aaft_p) else "—"),
    ]
    for param, val in passport_rows:
        ws_pass.append([param, val])

    _style_worksheet_table(ws_pass, n_cols=2, n_rows=len(passport_rows) + 1)

    wb.save(filepath)
    return filepath
