#!/usr/bin/env python3
"""Sliding-window Hann inference and evaluation for EvoPET 3D (full model: world123)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from evopet_3d.data import (
    build_condition_vocab,
    build_splits,
    np_to_torch_f32,
    read_pt_tensor_safe,
    torch_to_np_f32,
)
from evopet_3d.eval_utils import (
    compute_volume_metrics,
    parse_input_frames,
    save_triplane_visualization,
    summarize_and_save_reports,
)
from evopet_3d.inference import predict_volume_3d
from evopet_3d.io import atomic_json
from evopet_3d.model import EvoPET3D
from evopet_3d.runtime import atomic_torch_save, seed_all, setup_logger


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate EvoPET 3D (world123) on 4D dynamic PET volumes.")
    parser.add_argument("-opt", default="configs/evopet_3d.yml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--split", choices=["test", "val", "train", "all"], default="test")
    parser.add_argument("--cohorts", default=None, help="Optional comma-separated cohort filter.")
    parser.add_argument("--scan-ids", default=None, help="Optional comma-separated scan_id filter.")
    parser.add_argument("--input-frames", default="4,8,13", help="1-based input frames, e.g. '4,8,13' or 'all'.")
    parser.add_argument("--slab-depth", type=int, default=None)
    parser.add_argument("--slab-stride", type=int, default=None)
    parser.add_argument("--blend-mode", choices=["hann", "linear", "uniform"], default=None)
    parser.add_argument("--inference-same-frame-update-steps", type=int, default=None)
    parser.add_argument("--cond-id", type=int, default=None, help="Optional explicit condition index override.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-vis", action="store_true")
    parser.add_argument("--no-save-pred", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    opt = yaml.safe_load(Path(args.opt).read_text(encoding="utf-8"))
    if opt.get("world", {}).get("variant", "world123") != "world123":
        raise ValueError("This release supports only the full EvoPET model (world.variant: 'world123').")
    device = torch.device(args.device or opt.get("device", "cuda:0"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; pass --device cpu for CPU verification.")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    seed_all(int(opt.get("manual_seed", 0)))

    ckpt_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else Path(opt["path"]["experiments_root"]) / opt["name"] / "models" / "net_g_best.pth"
    )
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    param_key = opt["path"].get("param_key_g", "params")

    data_cfg = opt["data"]
    data_root = Path(args.data_root or data_cfg["root"])
    cohorts = [c.strip() for c in args.cohorts.split(",") if c.strip()] if args.cohorts else data_cfg.get("cohorts")
    splits = build_splits(
        data_root,
        cohorts=cohorts,
        exclude_flags=data_cfg.get("exclude_flags"),
        val_subjects_per_cohort=int(data_cfg.get("val_subjects_per_cohort", 1)),
        test_fraction=float(data_cfg.get("test_fraction", 0.20)),
        use_official_split=bool(data_cfg.get("use_official_split", True)),
        volume_filename=str(data_cfg.get("volume_filename", "pet.pt")),
        default_durations_s=data_cfg.get("default_frame_durations_s"),
        default_offset_s=float(data_cfg.get("default_frame_start_offset_s", 0.0)),
    )
    all_clean = splits["train"] + splits["val"] + splits["test"]
    if isinstance(saved, dict) and "conditions" in saved:
        conditions = saved["conditions"]
        cond_vocab = {f"{c['tracer']}|{c['protocol']}": i for i, c in enumerate(conditions)}
    else:
        conditions, cond_vocab = build_condition_vocab(opt, all_clean)

    model = EvoPET3D(opt, conditions=conditions).to(device)
    model.load_state_dict(saved[param_key] if param_key in saved else saved, strict=True)
    if args.inference_same_frame_update_steps is not None:
        if args.inference_same_frame_update_steps < 0:
            raise ValueError("--inference-same-frame-update-steps must be nonnegative.")
        model.same_frame_update_steps = int(args.inference_same_frame_update_steps)
    model.eval()

    val_cfg = opt.get("val", {})
    slab_depth = int(args.slab_depth or val_cfg.get("slab_depth", 64))
    slab_stride = int(args.slab_stride or val_cfg.get("slab_stride", 32))
    blend_mode = str(args.blend_mode or val_cfg.get("blend_mode", "hann"))

    scans = all_clean if args.split == "all" else splits[args.split]
    if args.scan_ids:
        wanted_ids = {s.strip() for s in args.scan_ids.split(",") if s.strip()}
        scans = [r for r in scans if r["scan_id"] in wanted_ids]
    if not scans:
        raise ValueError(f"No scans selected for split={args.split}.")

    out_root = (
        Path(args.output_dir)
        if args.output_dir
        else Path(opt["path"].get("results_root", "results_3d"))
        / f"evopet_3d_{opt['name']}_{args.split}_{ckpt_path.stem}"
    )
    logger = setup_logger(out_root, "test_3d")

    shape_cfg = [int(v) for v in opt["prepare"]["image_shape_xyzt"]]
    expected_x, expected_y, n_frames = shape_cfg[0], shape_cfg[1], shape_cfg[3]
    input_frames = parse_input_frames(args.input_frames, n_frames)

    logger.info(
        "EvoPET 3D Test: split=%s scans=%d conditions=%d input_frames=%s slab=(D=%d,S=%d,%s) rsi_steps=%d ckpt=%s",
        args.split,
        len(scans),
        len(conditions),
        [f + 1 for f in input_frames],
        slab_depth,
        slab_stride,
        blend_mode,
        model.same_frame_update_steps,
        ckpt_path,
    )

    records: list[dict[str, Any]] = []
    for s_idx, scan in enumerate(scans, start=1):
        cohort = scan["cohort"]
        scan_id = scan["scan_id"]
        durations = [float(v) for v in scan["frame_durations_s"]]
        if args.cond_id is not None:
            cid = int(args.cond_id)
        elif scan["cond_key"] in cond_vocab:
            cid = cond_vocab[scan["cond_key"]]
        elif len(conditions) == 1:
            cid = 0
            logger.warning(
                "Scan cond_key=%s not in vocab; using sole model condition 0 (%s).",
                scan["cond_key"],
                conditions[0],
            )
        else:
            raise KeyError(f"Unknown cond_key={scan['cond_key']}; pass --cond-id from {cond_vocab}")

        vol_xyzt = read_pt_tensor_safe(scan["pt_path"]).float()
        x_dim, y_dim, z_dim, t_dim = tuple(vol_xyzt.shape)
        if (x_dim, y_dim, t_dim) != (expected_x, expected_y, n_frames):
            raise ValueError(
                f"{scan['pt_path']}: expected ({expected_x}, {expected_y}, Z, {n_frames}), got {tuple(vol_xyzt.shape)}"
            )
        gt_tzyx = torch_to_np_f32(vol_xyzt.permute(3, 2, 1, 0))
        del vol_xyzt

        for f_idx in input_frames:
            t0 = time.time()
            out_dir = out_root / cohort / scan_id / f"input_frame_{f_idx + 1:02d}"
            meta_file = out_dir / "metadata.json"
            if not args.overwrite and meta_file.is_file():
                cached_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                records.append(
                    {
                        "cohort": cohort,
                        "tracer": scan["tracer"],
                        "protocol": scan["protocol"],
                        "scan_id": scan_id,
                        "input_frame_1based": f_idx + 1,
                        "shape_z": z_dim,
                        "calibration_alpha": cached_meta["calibration_alpha"],
                        "raw_obs_p995": cached_meta["raw_obs_p995"],
                        **cached_meta["metrics_full_sequence"],
                        "quality_flags": ";".join(scan["quality_flags"]),
                    }
                )
                logger.info("[%d/%d] Reused %s/%s F%02d", s_idx, len(scans), cohort, scan_id, f_idx + 1)
                continue

            pred_native_tzyx, kmap_xyzc, amp_xyz, vol_scale = predict_volume_3d(
                model=model,
                obs_zyx=gt_tzyx[f_idx],
                frame_idx=f_idx,
                scan=scan,
                cond_id=cid,
                opt=opt,
                device=device,
                slab_depth=slab_depth,
                slab_stride=slab_stride,
                blend_mode=blend_mode,
            )
            metrics, curves = compute_volume_metrics(pred_native_tzyx, gt_tzyx, durations)

            out_dir.mkdir(parents=True, exist_ok=True)
            if not args.no_save_pred:
                atomic_torch_save(np_to_torch_f32(pred_native_tzyx.transpose(3, 2, 1, 0)), out_dir / "pet_pred.pt")
                atomic_torch_save(np_to_torch_f32(kmap_xyzc), out_dir / "pred_k_map.pt")
                atomic_torch_save(np_to_torch_f32(amp_xyz), out_dir / "pred_amplitude.pt")
            if not args.no_vis:
                save_triplane_visualization(
                    out_dir / f"triplane_in{f_idx + 1:02d}.png",
                    gt_tzyx=gt_tzyx,
                    pred_tzyx=pred_native_tzyx,
                    curves=curves,
                    metrics=metrics,
                    durations=durations,
                    input_frame_1based=f_idx + 1,
                    voxel_mm_xyz=scan["voxel_mm_xyz"],
                    title_prefix=f"EvoPET 3D | {cohort}/{scan_id} ({scan['tracer']})",
                    logger=logger,
                )

            scan_meta = {
                "scheme": "evopet_3d_world123",
                "split": args.split,
                "cohort": cohort,
                "tracer": scan["tracer"],
                "protocol": scan["protocol"],
                "cond_id": cid,
                "scan_id": scan_id,
                "input_frame_1based": f_idx + 1,
                "shape_xyzt": [expected_x, expected_y, z_dim, n_frames],
                "calibration_alpha": 1.0 / max(vol_scale, 1e-12),
                "raw_obs_p995": vol_scale,
                "checkpoint": str(ckpt_path.resolve()),
                "quality_flags": scan["quality_flags"],
                "metrics_full_sequence": metrics,
                "tac_curves": curves,
            }
            atomic_json(out_dir / "metadata.json", scan_meta)

            records.append(
                {
                    "cohort": cohort,
                    "tracer": scan["tracer"],
                    "protocol": scan["protocol"],
                    "scan_id": scan_id,
                    "input_frame_1based": f_idx + 1,
                    "shape_z": z_dim,
                    "calibration_alpha": 1.0 / max(vol_scale, 1e-12),
                    "raw_obs_p995": vol_scale,
                    **metrics,
                    "quality_flags": ";".join(scan["quality_flags"]),
                }
            )
            logger.info(
                "[%d/%d] %s/%s (%s) F%02d | PSNR=%.2f SSIM=%.4f PSNR_fmax=%.2f SSIM_fmax=%.4f NRMSE=%.4f FG_r=%s (%.1fs)",
                s_idx,
                len(scans),
                cohort,
                scan_id,
                scan["tracer"],
                f_idx + 1,
                metrics["psnr"],
                metrics["ssim"],
                metrics["psnr_frame_max"],
                metrics["ssim_frame_max"],
                metrics["nrmse_l2"],
                f"{metrics['foreground_tac_r']:.3f}" if metrics["foreground_tac_r"] is not None else "None",
                time.time() - t0,
            )

    summarize_and_save_reports(
        out_root,
        records,
        input_frames,
        extra_summary={
            "scheme": "evopet_3d_world123",
            "split": args.split,
            "checkpoint": str(ckpt_path.resolve()),
            "data_root": str(data_root),
            "conditions": conditions,
            "same_frame_update_steps": model.same_frame_update_steps,
        },
    )
    logger.info("3D test finished. Reports saved under %s", out_root)


if __name__ == "__main__":
    main()
