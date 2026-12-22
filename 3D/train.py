#!/usr/bin/env python3
"""Train EvoPET 3D (full model: world123) on single- or multi-cohort 4D dynamic PET volumes."""
from __future__ import annotations

import argparse
import gc
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader, get_worker_info

from evopet_3d.data import (
    Volume3DPatchDataset,
    build_condition_vocab,
    build_splits,
    prepare_training_batch_gpu,
    read_pt_tensor_safe,
    torch_to_np_f32,
)
from evopet_3d.eval_utils import compute_volume_metrics, save_triplane_visualization
from evopet_3d.io import atomic_json
from evopet_3d.model import EvoPET3D
from evopet_3d.runtime import (
    atomic_torch_save,
    grad_3d_loss,
    save_options,
    seed_all,
    select_amp_dtype,
    setup_logger,
    ssim_3d_loss,
    sync_ema_from_model,
    update_ema,
)
from evopet_3d.inference import predict_volume_3d


def worker_seed_fn(worker_id: int) -> None:
    info = get_worker_info()
    seed_base = torch.initial_seed() % (2**32)
    np.random.seed(seed_base)
    if info is not None and hasattr(info.dataset, "rng"):
        info.dataset.rng = np.random.default_rng(seed_base + worker_id)


def collate_single_patch(items: list[dict[str, Any]]) -> dict[str, Any]:
    if len(items) != 1:
        raise ValueError("Volume3DPatchDataset expects batch_size=1.")
    return items[0]


def compute_training_objective(
    model: EvoPET3D,
    result: dict[str, Any],
    target: torch.Tensor,
    query_times_phys: torch.Tensor,
    f_idx: int,
    opt: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    cfg = opt["train"]["loss"]
    state = result["state"]
    cond_id = result["cond_id"]

    prediction = model.render(state, query_times_phys, cond_id=cond_id)
    pred_log = torch.log1p(prediction.clamp_min(0.0))
    tgt_log = torch.log1p(target.clamp_min(0.0))
    t_peak = target.amax(dim=0, keepdim=True)

    parts: dict[str, torch.Tensor] = {}
    parts["future_l1"] = F.l1_loss(prediction, target)
    parts["log_l1"] = F.l1_loss(pred_log, tgt_log)

    fg_mask = (t_peak > 0.05).to(prediction.dtype)
    fg_denom = (fg_mask.sum() * prediction.shape[0]).clamp_min(1.0)
    parts["foreground_l1"] = ((prediction - target).abs() * fg_mask).sum() / fg_denom

    hi_mask = (t_peak > 0.25).to(prediction.dtype)
    if float(hi_mask.sum().detach()) < 1.0:
        hi_mask = fg_mask
    hi_denom = (hi_mask.sum() * prediction.shape[0]).clamp_min(1.0)
    parts["high_intensity_l1"] = ((prediction - target).abs() * hi_mask).sum() / hi_denom

    parts["grad_3d"] = grad_3d_loss(pred_log, tgt_log)
    parts["temporal"] = F.l1_loss(torch.diff(pred_log, dim=0), torch.diff(tgt_log, dim=0))

    if float(cfg.get("ssim_3d_weight", 0.35)) > 0.0:
        parts["ssim_3d"] = ssim_3d_loss(pred_log, tgt_log)

    pool_pred = F.adaptive_avg_pool3d(prediction[None], (4, 8, 8))[0]
    pool_tgt = F.adaptive_avg_pool3d(target[None], (4, 8, 8))[0]
    parts["tac_curve"] = F.l1_loss(torch.log1p(pool_pred.clamp_min(0.0)), torch.log1p(pool_tgt.clamp_min(0.0)))

    if float(cfg.get("tac_corr_weight", 0.25)) > 0.0:
        p_flat = pool_pred.float().reshape(prediction.shape[0], -1)
        g_flat = pool_tgt.float().reshape(target.shape[0], -1)
        active = g_flat.amax(dim=0) > 0.05
        if active.any():
            pa = p_flat[:, active] - p_flat[:, active].mean(dim=0, keepdim=True)
            ga = g_flat[:, active] - g_flat[:, active].mean(dim=0, keepdim=True)
            denom = (pa.square().sum(dim=0) * ga.square().sum(dim=0)).sqrt().clamp_min(1e-8)
            r = (pa * ga).sum(dim=0) / denom
            parts["tac_corr"] = (1.0 - r).mean()
        else:
            parts["tac_corr"] = prediction.new_zeros(())

    parts["observed"] = F.l1_loss(pred_log[f_idx], tgt_log[f_idx]) + 0.25 * F.l1_loss(prediction[f_idx], target[f_idx])

    tv_w = float(cfg.get("kinetic_tv_weight", 0.005))
    if tv_w > 0.0:
        k_map, _ = model.physical(state)
        k_norm = k_map / model.upper
        tv = torch.diff(k_norm, dim=2).abs().mean() + torch.diff(k_norm, dim=3).abs().mean()
        if k_norm.shape[0] > 1:
            tv = (tv + torch.diff(k_norm, dim=0).abs().mean()) / 3.0
        else:
            tv = tv / 2.0
        parts["kinetic_tv"] = tv

    total = (
        float(cfg.get("future_l1_weight", 1.0)) * parts["future_l1"]
        + float(cfg.get("log_l1_weight", 1.0)) * parts["log_l1"]
        + float(cfg.get("foreground_l1_weight", 1.0)) * parts["foreground_l1"]
        + float(cfg.get("high_intensity_l1_weight", 0.8)) * parts["high_intensity_l1"]
        + float(cfg.get("grad_3d_weight", 0.25)) * parts["grad_3d"]
        + float(cfg.get("temporal_weight", 0.20)) * parts["temporal"]
        + float(cfg.get("tac_weight", 0.35)) * parts["tac_curve"]
        + float(cfg.get("observed_weight", 0.35)) * parts["observed"]
    )
    if "ssim_3d" in parts:
        total = total + float(cfg.get("ssim_3d_weight", 0.35)) * parts["ssim_3d"]
    if "tac_corr" in parts:
        total = total + float(cfg.get("tac_corr_weight", 0.25)) * parts["tac_corr"]
    if "kinetic_tv" in parts:
        total = total + tv_w * parts["kinetic_tv"]

    if result["sino"] is not None:
        obs_sino = model.projector(prediction[f_idx])
        parts["sino_consistency"] = ((obs_sino - result["sino"]) / result["sino_scale"]).abs().mean()
        total = total + float(cfg.get("sino_consistency_weight", 0.1)) * parts["sino_consistency"]

    if result["prior_sino_losses"]:
        parts["prior_sino"] = torch.stack(result["prior_sino_losses"]).mean()
        total = total + float(cfg.get("prior_sino_weight", 0.05)) * parts["prior_sino"]

    traj_w = float(cfg.get("trajectory_sequence_weight", 0.25))
    traj_frames = int(cfg.get("trajectory_frame_samples", 6))
    candidates = result.get("candidate_states", [])
    prefixes = [result["prefix_states"][0], *candidates[:-1]] if candidates else []
    if traj_w > 0.0 and prefixes:
        if 0 < traj_frames < query_times_phys.shape[0]:
            others = [i for i in range(query_times_phys.shape[0]) if i != f_idx]
            perm = torch.randperm(len(others))[: traj_frames - 1].tolist()
            sub_idx = torch.tensor(
                sorted([f_idx, *(others[j] for j in perm)]), device=query_times_phys.device, dtype=torch.long
            )
            sub_qt, sub_tgt, sub_log = query_times_phys[sub_idx], target[sub_idx], tgt_log[sub_idx]
        else:
            sub_qt, sub_tgt, sub_log = query_times_phys, target, tgt_log
        traj_losses = []
        for p_state in prefixes:
            p_pred = model.render(p_state, sub_qt, cond_id=cond_id)
            p_log = torch.log1p(p_pred.clamp_min(0.0))
            traj_losses.append(0.5 * F.l1_loss(p_pred, sub_tgt) + 0.5 * F.l1_loss(p_log, sub_log))
        parts["trajectory_seq"] = torch.stack(traj_losses).mean()
        total = total + traj_w * parts["trajectory_seq"]

    return total, parts


@torch.no_grad()
def validate_volumes(
    eval_model: EvoPET3D,
    val_records: list[dict[str, Any]],
    cond_vocab: dict[str, int],
    opt: dict[str, Any],
    device: torch.device,
    out_vis_dir: Path | None,
    step: int,
    logger: Any,
    val_cache: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    was_training = eval_model.training
    eval_model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    val_frames = [int(f) - 1 for f in opt["datasets"]["val"].get("input_frames_1based", [4, 8, 13])]
    val_cfg = opt.get("val", {})
    slab_depth = int(val_cfg.get("slab_depth", 64))
    slab_stride = int(val_cfg.get("slab_stride", 32))
    blend_mode = str(val_cfg.get("blend_mode", "hann"))

    rows: list[dict[str, Any]] = []
    by_cohort: dict[str, list[dict[str, float]]] = {}
    for r_i, scan in enumerate(val_records):
        durations = [float(v) for v in scan["frame_durations_s"]]
        cid = cond_vocab[scan["cond_key"]]
        if val_cache is not None and scan["key"] in val_cache:
            gt_tzyx = torch_to_np_f32(val_cache[scan["key"]])
        else:
            vol_xyzt = read_pt_tensor_safe(scan["pt_path"]).float()
            gt_tzyx = torch_to_np_f32(vol_xyzt.permute(3, 2, 1, 0))
            del vol_xyzt
        for f_idx in val_frames:
            pred_native, _, _, vol_scale = predict_volume_3d(
                model=eval_model,
                obs_zyx=gt_tzyx[f_idx],
                frame_idx=f_idx,
                scan=scan,
                cond_id=cid,
                opt=opt,
                device=device,
                slab_depth=slab_depth,
                slab_stride=slab_stride,
                blend_mode=blend_mode,
                return_kmap=False,
            )
            m, curves = compute_volume_metrics(pred_native, gt_tzyx, durations)
            inv_scale = np.float32(1.0 / max(float(vol_scale), 1e-8))
            log_l1_sum = 0.0
            for t_i in range(gt_tzyx.shape[0]):
                p_t = np.log1p(np.maximum(pred_native[t_i], 0.0) * inv_scale)
                g_t = np.log1p(np.maximum(gt_tzyx[t_i], 0.0) * inv_scale)
                log_l1_sum += float(np.abs(p_t - g_t).mean())
            log_l1 = log_l1_sum / float(gt_tzyx.shape[0])
            row = {
                "log_l1": log_l1,
                "nrmse_l2": float(m["nrmse_l2"]) if m["nrmse_l2"] is not None else 0.0,
                "psnr": float(m["psnr"]),
                "ssim": float(m["ssim"]),
                "psnr_frame_max": float(m["psnr_frame_max"]),
                "ssim_frame_max": float(m["ssim_frame_max"]),
                "fg_tac_r": float(m["foreground_tac_r"]) if m["foreground_tac_r"] is not None else 0.0,
                "hi_tac_r": float(m["high_uptake_tac_r"]) if m["high_uptake_tac_r"] is not None else 0.0,
                "act_ratio": float(m["activity_ratio"]) if m["activity_ratio"] is not None else 1.0,
            }
            rows.append(row)
            by_cohort.setdefault(scan["cohort"], []).append(row)
            if out_vis_dir is not None and r_i < 5 and f_idx == val_frames[1 % len(val_frames)]:
                save_triplane_visualization(
                    out_vis_dir / f"step_{step:06d}_{scan['cohort']}_{scan['scan_id']}_in{f_idx + 1:02d}.png",
                    gt_tzyx=gt_tzyx,
                    pred_tzyx=pred_native,
                    curves=curves,
                    metrics=m,
                    durations=durations,
                    input_frame_1based=f_idx + 1,
                    voxel_mm_xyz=scan["voxel_mm_xyz"],
                    title_prefix=f"EvoPET 3D Val step={step} | {scan['cohort']}/{scan['scan_id']} ({scan['tracer']})",
                    logger=logger,
                )
            del pred_native
        del gt_tzyx
        gc.collect()

    metric_keys = list(rows[0].keys())
    summary: dict[str, Any] = {k: float(np.mean([r[k] for r in rows])) for k in metric_keys}
    cohort_scores = []
    per_cohort_summary: dict[str, dict[str, float]] = {}
    for c_name, c_rows in sorted(by_cohort.items()):
        c_mean = {k: round(float(np.mean([r[k] for r in c_rows])), 4) for k in ("psnr", "ssim", "nrmse_l2", "fg_tac_r", "log_l1")}
        per_cohort_summary[c_name] = c_mean
        cohort_scores.append(c_mean["log_l1"] + 0.5 * c_mean["nrmse_l2"])
    summary["score"] = float(np.mean(cohort_scores))
    summary["per_cohort"] = per_cohort_summary

    eval_model.train(was_training)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EvoPET 3D (world123) on 4D dynamic PET volumes.")
    parser.add_argument("-opt", default="configs/evopet_3d.yml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--cohorts", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--smoke-iters", type=int, default=None)
    parser.add_argument("--no-pretrain", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    opt = yaml.safe_load(Path(args.opt).read_text(encoding="utf-8"))
    if opt.get("world", {}).get("variant", "world123") != "world123":
        raise ValueError("This release supports only the full EvoPET model (world.variant: 'world123').")
    if args.smoke_iters is not None:
        opt["train"]["total_iter"] = int(args.smoke_iters)

    device = torch.device(args.device or opt.get("device", "cuda:0"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; pass --device cpu for CPU verification.")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = bool(opt.get("cudnn_benchmark", True))
    seed = int(opt.get("manual_seed", 0))
    seed_all(seed)

    exp_dir = Path(opt["path"]["experiments_root"]) / opt["name"]
    models_dir = exp_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(exp_dir, "train_3d")
    save_options(exp_dir, opt)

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
    conditions, cond_vocab = build_condition_vocab(opt, all_clean)

    atomic_json(
        exp_dir / "split_manifest.json",
        {
            k: [
                {
                    "cohort": r["cohort"],
                    "tracer": r["tracer"],
                    "protocol": r["protocol"],
                    "scan_id": r["scan_id"],
                    "subject_key": r["subject_key"],
                }
                for r in v
            ]
            for k, v in splits.items()
        },
    )
    atomic_json(exp_dir / "condition_vocab.json", {"conditions": conditions, "vocab": cond_vocab})
    logger.info(
        "Splits: train=%d val=%d test=%d excluded=%d | conditions=%s",
        len(splits["train"]),
        len(splits["val"]),
        len(splits["test"]),
        len(splits["excluded"]),
        conditions,
    )

    t_load = time.time()
    train_set = Volume3DPatchDataset(
        splits["train"],
        cond_vocab=cond_vocab,
        opt=opt,
        epoch_samples=int(opt["datasets"]["train"].get("epoch_samples", 1000)),
        seed=seed,
    )
    val_cache: dict[str, torch.Tensor] = {}
    for scan in splits["val"]:
        vol_xyzt = read_pt_tensor_safe(scan["pt_path"]).float()
        val_cache[scan["key"]] = vol_xyzt.permute(3, 2, 1, 0).contiguous().to(torch.bfloat16)
        del vol_xyzt
    logger.info(
        "Loaded %d train + %d val scans into bf16 RAM cache in %.1fs",
        len(splits["train"]),
        len(val_cache),
        time.time() - t_load,
    )

    workers = int(opt["datasets"]["train"].get("num_workers", 0))
    dl_kwargs: dict[str, Any] = {}
    if workers > 0:
        dl_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(
        train_set,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_single_patch,
        worker_init_fn=worker_seed_fn,
        persistent_workers=(workers > 0),
        **dl_kwargs,
    )

    model = EvoPET3D(opt, conditions=conditions).to(device)
    ema_decay = float(opt["train"].get("ema_decay", 0.995))
    if ema_decay > 0.0:
        ema_model = EvoPET3D(opt, conditions=conditions).to(device).eval()
        ema_model.requires_grad_(False)
        sync_ema_from_model(ema_model, model)
    else:
        ema_model = None

    optim_cfg = opt["train"]["optim_g"]
    base_lr = float(optim_cfg["lr"])
    dec_mult = float(optim_cfg.get("decoder_lr_mult", 3.0))
    decoder_params = list(model.decoder.parameters())
    decoder_ids = {id(p) for p in decoder_params}
    main_params = [p for p in model.parameters() if id(p) not in decoder_ids]
    adam_groups = [{"params": main_params, "lr": base_lr}, {"params": decoder_params, "lr": base_lr * dec_mult}]
    adam_wd = float(optim_cfg.get("weight_decay", 1e-5))
    adam_betas = tuple(float(b) for b in optim_cfg.get("betas", (0.9, 0.999)))
    try:
        optimizer = torch.optim.AdamW(adam_groups, weight_decay=adam_wd, betas=adam_betas, fused=(device.type == "cuda"))
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(adam_groups, weight_decay=adam_wd, betas=adam_betas)

    total_iters = int(opt["train"]["total_iter"])
    warmup_iters = min(int(opt["train"].get("warmup_iters", 500)), max(total_iters // 10, 1))
    eta_min = float(opt["train"].get("eta_min", 1e-6))

    def lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_iters:
            return float(cur_step + 1) / float(max(1, warmup_iters))
        prog = float(cur_step - warmup_iters) / float(max(1, total_iters - warmup_iters))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        return (eta_min / base_lr) + (1.0 - eta_min / base_lr) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    use_amp, amp_dtype, need_scaler = select_amp_dtype(device, bool(opt["train"].get("amp", True)) and not args.no_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=need_scaler) if need_scaler else None
    logger.info("AMP=%s dtype=%s scaler=%s ema_decay=%.4f", use_amp, amp_dtype, need_scaler, ema_decay)

    start_iter = 0
    best_score = float("inf")
    resume_state = opt["path"].get("resume_state")
    latest_state_file = models_dir / "training_state_latest.pth"
    if not resume_state and opt["path"].get("auto_resume", True) and latest_state_file.is_file():
        resume_state = str(latest_state_file)

    param_key = opt["path"].get("param_key_g", "params")
    if resume_state and Path(resume_state).is_file():
        ckpt = torch.load(resume_state, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt[param_key], strict=True)
        if ema_model is not None and "ema" in ckpt:
            ema_model.load_state_dict(ckpt["ema"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_iter = int(ckpt["iteration"])
        best_score = float(ckpt.get("best_score", float("inf")))
        logger.info("Resumed 3D training from %s at iter=%d (best_score=%.5f)", resume_state, start_iter, best_score)
    elif not args.no_pretrain and opt["path"].get("pretrain_3d_world"):
        pre_path = Path(opt["path"]["pretrain_3d_world"])
        if pre_path.is_file():
            info = model.load_pretrained_3d_backbone(pre_path, param_key=param_key)
            if ema_model is not None:
                sync_ema_from_model(ema_model, model)
            logger.info("Warm-started 3D backbone from %s: %s", pre_path, info)
        else:
            logger.warning("Pretrained 3D ckpt not found (%s); training 3D from scratch.", pre_path)

    grad_clip = float(opt["train"].get("grad_clip", 1.0))
    print_freq = int(opt["logger"].get("print_freq", 50))
    val_freq = int(opt["val"].get("val_freq", 2500))
    save_freq = int(opt["logger"].get("save_checkpoint_freq", 2500))
    vis_dir = (exp_dir / "val_previews") if opt["val"].get("save_triplane_previews", True) else None

    def active_eval_model() -> EvoPET3D:
        return ema_model if ema_model is not None else model

    def save_ckpt(filename: str, iteration: int) -> None:
        src = active_eval_model()
        atomic_torch_save(
            {
                param_key: src.state_dict(),
                "iteration": iteration,
                "conditions": conditions,
                "opt": opt,
            },
            models_dir / filename,
        )

    def save_full_state(iteration: int) -> None:
        payload: dict[str, Any] = {
            param_key: model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "iteration": iteration,
            "best_score": best_score,
            "conditions": conditions,
        }
        if ema_model is not None:
            payload["ema"] = ema_model.state_dict()
        if scaler is not None:
            payload["scaler"] = scaler.state_dict()
        atomic_torch_save(payload, latest_state_file)

    geo_augs = bool(opt["datasets"]["train"].get("geometric_augs", True))
    allow_z_flip = bool(opt["datasets"]["train"].get("allow_z_flip", False))
    allow_rot90 = bool(opt["datasets"]["train"].get("allow_rot90", False))
    amp_jitter = float(opt["train"].get("amplitude_jitter", 0.15))

    step = start_iter
    loader_iter = iter(train_loader)
    t_log = time.time()
    running_losses: dict[str, list[float]] = {}

    model.train()
    while step < total_iters:
        try:
            cpu_batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            cpu_batch = next(loader_iter)

        step += 1
        batch, target_gpu, query_phys_gpu, f_idx = prepare_training_batch_gpu(
            cpu_batch,
            device=device,
            geometric_augs=geo_augs,
            allow_z_flip=allow_z_flip,
            allow_rot90=allow_rot90,
            amp_jitter=amp_jitter,
        )

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            result = model(batch)
            loss, parts = compute_training_objective(model, result, target_gpu, query_phys_gpu, f_idx, opt)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at iter={step}.")

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        scheduler.step()
        if ema_model is not None:
            update_ema(ema_model, model, ema_decay)

        running_losses.setdefault("total", []).append(float(loss.detach()))
        for k, v in parts.items():
            running_losses.setdefault(k, []).append(float(v.detach()))

        if step == 1 or step % print_freq == 0 or step == total_iters:
            means = {k: round(float(np.mean(vs)), 4) for k, vs in running_losses.items()}
            running_losses.clear()
            lr_now = optimizer.param_groups[0]["lr"]
            logger.info(
                "iter=%d/%d lr=%.2e (%.1fs) losses=%s",
                step,
                total_iters,
                lr_now,
                time.time() - t_log,
                means,
            )
            t_log = time.time()

        if splits["val"] and (step % val_freq == 0 or step == total_iters):
            val_metrics = validate_volumes(
                eval_model=active_eval_model(),
                val_records=splits["val"],
                cond_vocab=cond_vocab,
                opt=opt,
                device=device,
                out_vis_dir=vis_dir,
                step=step,
                logger=logger,
                val_cache=val_cache,
            )
            flat_log = {k: round(v, 4) for k, v in val_metrics.items() if isinstance(v, (int, float))}
            logger.info("VALIDATION iter=%d %s", step, flat_log)
            if "per_cohort" in val_metrics:
                logger.info("VALIDATION per_cohort iter=%d %s", step, val_metrics["per_cohort"])
            atomic_json(exp_dir / "validation_latest.json", {"iteration": step, **val_metrics})
            if math.isfinite(val_metrics["score"]) and val_metrics["score"] < best_score:
                best_score = float(val_metrics["score"])
                save_ckpt("net_g_best.pth", step)
                logger.info("Updated net_g_best.pth at iter=%d (score=%.5f)", step, best_score)

        if step % save_freq == 0 or step == total_iters:
            save_ckpt(f"net_g_{step}.pth", step)
            save_full_state(step)

    logger.info("3D training finished cleanly at iter=%d -> %s", step, models_dir)


if __name__ == "__main__":
    main()
