"""Generic 3D evaluation metrics, tri-planar visualization, and cohort report helpers."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .io import atomic_json
from .metrics import image_quality, image_quality_frame_max

REPRESENTATIVE_VIS_FRAMES_1BASED = (4, 8, 13)


def error_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    error = pred.astype(np.float64) - target.astype(np.float64)
    truth_l1 = float(np.abs(target).sum())
    truth_l2 = float(np.square(target.astype(np.float64)).sum())
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "relative_l1": float(np.abs(error).sum() / truth_l1) if truth_l1 else None,
        "nrmse_l2": float(np.sqrt(np.square(error).sum() / truth_l2)) if truth_l2 else None,
        "prediction_mean": float(np.mean(pred)),
        "target_mean": float(np.mean(target)),
        "activity_ratio": float(np.sum(pred) / np.sum(target)) if np.sum(target) else None,
        **image_quality(pred, target),
    }


def parse_input_frames(spec: str, n_frames: int) -> list[int]:
    """Parse 1-based input frame spec ('4,8,13', 'all', '1-18') into sorted 0-based indices."""
    text = spec.strip().lower()
    if text == "all":
        return list(range(n_frames))
    indices: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if not (1 <= lo <= hi <= n_frames):
                raise ValueError(f"Frame range {part} out of bounds [1, {n_frames}].")
            indices.update(range(lo - 1, hi))
        else:
            val = int(part)
            if not (1 <= val <= n_frames):
                raise ValueError(f"Frame {val} out of bounds [1, {n_frames}].")
            indices.add(val - 1)
    if not indices:
        raise ValueError("No valid input frames selected.")
    return sorted(indices)


def pearson_r_safe(a: np.ndarray, b: np.ndarray) -> float | None:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    da = a - a.mean()
    db = b - b.mean()
    denom = float(np.sqrt(np.square(da).sum() * np.square(db).sum()))
    if denom <= 1e-12:
        return None
    return float(np.clip((da * db).sum() / denom, -1.0, 1.0))


def compute_volume_metrics(
    pred_tzyx: np.ndarray,
    gt_tzyx: np.ndarray,
    durations: list[float],
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Compute unified 3D + TAC + AUC evaluation metrics on full (T, Z, Y, X) volumes."""
    pred_f = pred_tzyx.astype(np.float64, copy=False)
    gt_f = gt_tzyx.astype(np.float64, copy=False)

    base_metrics = error_metrics(pred_tzyx, gt_tzyx)
    fmax = image_quality_frame_max(pred_tzyx, gt_tzyx)

    mean_gt_zyx = gt_f.mean(axis=0)
    pos_mask = mean_gt_zyx > 0.0
    if pos_mask.any():
        thresh_top5 = float(np.percentile(mean_gt_zyx[pos_mask], 95.0))
        high_mask = mean_gt_zyx >= thresh_top5
    else:
        pos_mask = np.ones_like(mean_gt_zyx, dtype=bool)
        high_mask = pos_mask

    fg_gt = gt_f[:, pos_mask].mean(axis=1)
    fg_pr = pred_f[:, pos_mask].mean(axis=1)
    hi_gt = gt_f[:, high_mask].mean(axis=1)
    hi_pr = pred_f[:, high_mask].mean(axis=1)

    durs = np.asarray(durations, dtype=np.float64) / 60.0
    fg_auc_gt = float((fg_gt * durs).sum())
    fg_auc_pr = float((fg_pr * durs).sum())
    hi_auc_gt = float((hi_gt * durs).sum())
    hi_auc_pr = float((hi_pr * durs).sum())

    metrics = {
        **base_metrics,
        "psnr_frame_max": float(fmax["psnr"]),
        "ssim_frame_max": float(fmax["ssim"]),
        "mse_frame_max": float(fmax["mse"]),
        "foreground_tac_r": pearson_r_safe(fg_gt, fg_pr),
        "foreground_auc_err_pct": float(100.0 * abs(fg_auc_pr - fg_auc_gt) / fg_auc_gt) if fg_auc_gt > 0 else None,
        "high_uptake_tac_r": pearson_r_safe(hi_gt, hi_pr),
        "high_uptake_auc_err_pct": float(100.0 * abs(hi_auc_pr - hi_auc_gt) / hi_auc_gt) if hi_auc_gt > 0 else None,
    }
    curves = {
        "foreground_gt": [float(v) for v in fg_gt],
        "foreground_pred": [float(v) for v in fg_pr],
        "high_uptake_gt": [float(v) for v in hi_gt],
        "high_uptake_pred": [float(v) for v in hi_pr],
    }
    return metrics, curves


def select_triplane_center(gt_tzyx: np.ndarray) -> tuple[int, int, int]:
    """Choose representative (cx, cy, cz) inside the late-frame foreground."""
    late = gt_tzyx[-4:].mean(axis=0)
    z, y, x = late.shape
    pos = late[late > 0]
    if pos.size == 0:
        return x // 2, y // 2, z // 2
    thr = float(np.percentile(pos, 90.0))
    mask = late >= thr
    zz, yy, xx = np.nonzero(mask)
    if zz.size == 0:
        return x // 2, y // 2, z // 2
    weights = late[zz, yy, xx]
    wsum = float(weights.sum())
    cz = int(np.clip(round(float((zz * weights).sum() / wsum)), 0, z - 1))
    cy = int(np.clip(round(float((yy * weights).sum() / wsum)), 0, y - 1))
    cx = int(np.clip(round(float((xx * weights).sum() / wsum)), 0, x - 1))
    return cx, cy, cz


def save_triplane_visualization(
    out_png: Path,
    gt_tzyx: np.ndarray,
    pred_tzyx: np.ndarray,
    curves: dict[str, list[float]],
    metrics: dict[str, Any],
    durations: list[float],
    input_frame_1based: int,
    voxel_mm_xyz: list[float] | None,
    title_prefix: str,
    logger: Any,
) -> bool:
    """Save Axial/Coronal/Sagittal + TAC comparison figure."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
    except Exception as exc:
        logger.warning("Skipping visualization (%s): matplotlib unavailable (%s)", out_png.name, exc)
        return False

    cx, cy, cz = select_triplane_center(gt_tzyx)
    if voxel_mm_xyz and len(voxel_mm_xyz) == 3:
        dx, dy, dz = [float(v) for v in voxel_mm_xyz]
    else:
        dx, dy, dz = 1.0, 1.0, 1.0

    vis_frames = [f - 1 for f in REPRESENTATIVE_VIS_FRAMES_1BASED if 1 <= f <= gt_tzyx.shape[0]]
    if len(vis_frames) < 3:
        vis_frames = [0, gt_tzyx.shape[0] // 2, gt_tzyx.shape[0] - 1]
    late_idx = vis_frames[-1]

    gt_pos = gt_tzyx[gt_tzyx > 0]
    vmax = float(np.percentile(gt_pos, 99.5)) if gt_pos.size else float(max(gt_tzyx.max(), 1e-6))
    vmax = max(vmax, 1e-6)
    err_vol = np.abs(pred_tzyx[late_idx] - gt_tzyx[late_idx])
    err_vmax = max(vmax * 0.5, 1e-6)

    fig = plt.figure(figsize=(18, 12.5), dpi=140)
    gs = GridSpec(4, 7, figure=fig, height_ratios=[1.0, 1.0, 1.0, 0.95], hspace=0.28, wspace=0.14)

    col_specs = [
        ("GT", gt_tzyx, vis_frames[0], False),
        ("Pred", pred_tzyx, vis_frames[0], False),
        ("GT", gt_tzyx, vis_frames[1], False),
        ("Pred", pred_tzyx, vis_frames[1], False),
        ("GT", gt_tzyx, vis_frames[2], False),
        ("Pred", pred_tzyx, vis_frames[2], False),
        ("|Err|", None, late_idx, True),
    ]
    planes = [
        (f"Axial (z={cz})", lambda v: v[cz, :, :], dy / dx),
        (f"Coronal (y={cy})", lambda v: v[:, cy, :], dz / dx),
        (f"Sagittal (x={cx})", lambda v: v[:, :, cx], dz / dy),
    ]

    for row_i, (plane_name, slicer, aspect) in enumerate(planes):
        for col_i, (tag, vol, f_idx, is_err) in enumerate(col_specs):
            ax = fig.add_subplot(gs[row_i, col_i])
            img = slicer(err_vol) if is_err else slicer(vol[f_idx])
            ax.imshow(
                img,
                cmap="magma" if is_err else "inferno",
                vmin=0.0,
                vmax=err_vmax if is_err else vmax,
                origin="lower",
                aspect=aspect,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if row_i == 0:
                ax.set_title(f"{tag} F{f_idx + 1}", fontsize=10, fontweight="bold")
            if col_i == 0:
                ax.set_ylabel(plane_name, fontsize=10, fontweight="bold")

    t_mid_min = (np.cumsum(durations) - 0.5 * np.asarray(durations)) / 60.0
    t_obs_min = float(t_mid_min[input_frame_1based - 1])

    ax_fg = fig.add_subplot(gs[3, 0:3])
    ax_fg.plot(t_mid_min, curves["foreground_gt"], "o-", label="GT Foreground", lw=1.8, ms=4)
    ax_fg.plot(t_mid_min, curves["foreground_pred"], "s--", label="Pred Foreground", lw=1.6, ms=4)
    ax_fg.axvline(t_obs_min, color="gray", ls=":", lw=1.3, label=f"Observed F{input_frame_1based}")
    ax_fg.set_title(f"Foreground TAC (r={metrics.get('foreground_tac_r') or 0:.3f})", fontsize=10)
    ax_fg.set_xlabel("Time (min)", fontsize=9)
    ax_fg.grid(alpha=0.25)
    ax_fg.legend(fontsize=8, loc="best")

    ax_hi = fig.add_subplot(gs[3, 3:6])
    ax_hi.plot(t_mid_min, curves["high_uptake_gt"], "o-", label="GT Top-5% Uptake", lw=1.8, ms=4)
    ax_hi.plot(t_mid_min, curves["high_uptake_pred"], "s--", label="Pred Top-5% Uptake", lw=1.6, ms=4)
    ax_hi.axvline(t_obs_min, color="gray", ls=":", lw=1.3, label=f"Observed F{input_frame_1based}")
    ax_hi.set_title(f"High-Uptake TAC (r={metrics.get('high_uptake_tac_r') or 0:.3f})", fontsize=10)
    ax_hi.set_xlabel("Time (min)", fontsize=9)
    ax_hi.grid(alpha=0.25)
    ax_hi.legend(fontsize=8, loc="best")

    ax_txt = fig.add_subplot(gs[3, 6])
    ax_txt.axis("off")
    act_ratio = metrics.get("activity_ratio")
    txt = (
        f"Input: F{input_frame_1based}\n"
        f"PSNR: {metrics['psnr']:.2f} dB\n"
        f"SSIM: {metrics['ssim']:.4f}\n"
        f"PSNR(frame-max): {metrics['psnr_frame_max']:.2f}\n"
        f"SSIM(frame-max): {metrics['ssim_frame_max']:.4f}\n"
        f"NRMSE: {metrics['nrmse_l2']:.4f}\n"
        f"Rel L1: {metrics['relative_l1']:.4f}\n"
        f"Act Ratio: {act_ratio:.3f}\n"
        f"FG AUC Err: {metrics.get('foreground_auc_err_pct') or 0:.1f}%\n"
        f"Hi AUC Err: {metrics.get('high_uptake_auc_err_pct') or 0:.1f}%"
    )
    ax_txt.text(0.05, 0.95, txt, va="top", ha="left", fontsize=9, family="monospace")

    fig.suptitle(f"{title_prefix} | Input Frame {input_frame_1based}", fontsize=12, fontweight="bold", y=0.985)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = out_png.with_suffix(".tmp.png")
    fig.savefig(tmp_png, bbox_inches="tight")
    plt.close(fig)
    tmp_png.replace(out_png)
    return True


def summarize_and_save_reports(
    out_root: Path,
    records: list[dict[str, Any]],
    input_frames_0based: list[int],
    extra_summary: dict[str, Any],
) -> None:
    """Write metrics.csv, metrics_by_cohort.csv, and metrics_summary.json."""
    if not records:
        return
    out_root.mkdir(parents=True, exist_ok=True)
    metric_keys = [
        "mae",
        "rmse",
        "relative_l1",
        "nrmse_l2",
        "activity_ratio",
        "psnr",
        "ssim",
        "mse",
        "psnr_frame_max",
        "ssim_frame_max",
        "foreground_tac_r",
        "foreground_auc_err_pct",
        "high_uptake_tac_r",
        "high_uptake_auc_err_pct",
    ]
    csv_fields = [
        "cohort",
        "tracer",
        "protocol",
        "scan_id",
        "input_frame_1based",
        "shape_z",
        "calibration_alpha",
        "raw_obs_p995",
        *metric_keys,
        "quality_flags",
    ]

    csv_path = out_root / "metrics.csv"
    tmp_csv = csv_path.with_name(csv_path.name + ".tmp")
    with tmp_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k) for k in csv_fields})
    tmp_csv.replace(csv_path)

    def aggregate(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        agg: dict[str, Any] = {
            "row_count": len(sub_rows),
            "scan_count": len({(r["cohort"], r["scan_id"]) for r in sub_rows}),
        }
        for mk in metric_keys:
            vals = [float(r[mk]) for r in sub_rows if r.get(mk) is not None and np.isfinite(float(r[mk]))]
            agg[f"{mk}_mean"] = float(np.mean(vals)) if vals else None
            agg[f"{mk}_std"] = float(np.std(vals)) if vals else None
        return agg

    groups: list[tuple[str, list[dict[str, Any]]]] = []
    for cohort in sorted({str(r["cohort"]) for r in records}):
        sub = [r for r in records if str(r["cohort"]) == cohort]
        groups.append((cohort, sub))
    groups.append(("overall", records))

    cohort_rows = []
    cohort_summary: dict[str, Any] = {}
    for gname, grows in groups:
        agg = aggregate(grows)
        cohort_summary[gname] = agg
        cohort_rows.append({"group": gname, **agg})

    by_cohort_fields = ["group", "row_count", "scan_count"] + [
        f"{mk}_{stat}" for mk in metric_keys for stat in ("mean", "std")
    ]
    cohort_csv = out_root / "metrics_by_cohort.csv"
    tmp_cohort = cohort_csv.with_name(cohort_csv.name + ".tmp")
    with tmp_cohort.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=by_cohort_fields)
        w.writeheader()
        for row in cohort_rows:
            w.writerow(row)
    tmp_cohort.replace(cohort_csv)

    by_frame_summary = {}
    for f0 in input_frames_0based:
        f1 = f0 + 1
        frows = [r for r in records if r["input_frame_1based"] == f1]
        if frows:
            by_frame_summary[str(f1)] = aggregate(frows)

    summary_payload = {
        **extra_summary,
        "input_frames_1based": [f + 1 for f in input_frames_0based],
        "by_group": cohort_summary,
        "by_input_frame": by_frame_summary,
    }
    atomic_json(out_root / "metrics_summary.json", summary_payload)
