"""Overlapping 3D Z-slab Hann inference helper for EvoPET 3D."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .data import (
    build_slab_weights,
    compute_slab_starts,
    frame_times_from_meta,
    np_to_torch_f32,
    torch_to_np_f32,
)
from .io import observed_scale
from .model import EvoPET3D


@torch.no_grad()
def predict_volume_3d(
    model: EvoPET3D,
    obs_zyx: np.ndarray,
    frame_idx: int,
    scan: dict[str, Any],
    cond_id: int,
    opt: dict[str, Any],
    device: torch.device,
    slab_depth: int = 64,
    slab_stride: int = 32,
    blend_mode: str = "hann",
    return_kmap: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, float]:
    """Run overlapping 3D Z-slab inference with Hann blending, axial Z-bounds, and condition embedding."""
    z_dim, h_dim, w_dim = obs_zyx.shape
    durations = [float(v) for v in scan["frame_durations_s"]]
    n_frames = len(durations)
    percentile = float(opt["cache"]["percentile"])

    t_norm_np, t_phys_np = frame_times_from_meta(float(scan["frame_start_offset_s"]), durations)
    times_norm_gpu = np_to_torch_f32(t_norm_np).to(device)
    times_phys_gpu = np_to_torch_f32(t_phys_np).to(device)
    t_obs_norm = times_norm_gpu[frame_idx : frame_idx + 1]
    t_obs_phys = times_phys_gpu[frame_idx : frame_idx + 1]
    cid_t = torch.tensor(int(cond_id), dtype=torch.long, device=device)

    vol_scale = observed_scale(obs_zyx, percentile)
    obs_norm = np.ascontiguousarray(obs_zyx.astype(np.float32) / float(vol_scale))

    if z_dim < slab_depth:
        pad_z = slab_depth - z_dim
        obs_work = np.pad(obs_norm, ((0, pad_z), (0, 0), (0, 0)), mode="constant")
        z_work = slab_depth
    else:
        obs_work = obs_norm
        z_work = z_dim

    slab_starts = compute_slab_starts(z_work, slab_depth=slab_depth, stride=slab_stride)
    pred_accum = np.zeros((n_frames, z_work, h_dim, w_dim), dtype=np.float32)
    kmap_accum = np.zeros((z_work, 5, h_dim, w_dim), dtype=np.float32) if return_kmap else None
    amp_accum = np.zeros((z_work, h_dim, w_dim), dtype=np.float32) if return_kmap else None
    w_sum = np.zeros(z_work, dtype=np.float32)

    scale_t = torch.tensor(vol_scale, dtype=torch.float32, device=device)
    use_amp = device.type == "cuda" and bool(opt.get("train", {}).get("amp", True))
    amp_dtype = (
        torch.bfloat16
        if (use_amp and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    for s_i, z0 in enumerate(slab_starts):
        z1 = z0 + slab_depth
        w = build_slab_weights(
            slab_depth,
            is_first=(s_i == 0),
            is_last=(s_i == len(slab_starts) - 1),
            mode=blend_mode,
        ).astype(np.float32, copy=False)
        slab_np = np.ascontiguousarray(obs_work[z0:z1])
        w_sum[z0:z1] += w
        if float(slab_np.max()) <= 1e-8:
            continue

        z_bounds = torch.tensor(
            [z0 / float(max(z_dim, 1)), min(z1, z_dim) / float(max(z_dim, 1))],
            dtype=torch.float32,
            device=device,
        )
        batch = {
            "obs": np_to_torch_f32(slab_np)[None].to(device),
            "scale": scale_t,
            "cond_id": cid_t,
            "z_bounds": z_bounds,
            "observed_times": t_obs_norm,
            "observed_times_phys": t_obs_phys,
        }
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            result = model(batch)
            state = result["state"]
            pred_slab = torch_to_np_f32(model.render(state, times_phys_gpu, cond_id=cid_t))
        pred_accum[:, z0:z1] += w[None, :, None, None] * pred_slab

        if return_kmap and kmap_accum is not None and amp_accum is not None:
            params_slab, amp_slab = model.physical(state)
            kmap_accum[z0:z1] += w[:, None, None, None] * torch_to_np_f32(params_slab)
            amp_accum[z0:z1] += w[:, None, None] * torch_to_np_f32(amp_slab[:, 0])

    pred_accum /= w_sum[None, :, None, None]
    pred_accum *= np.float32(vol_scale)
    np.maximum(pred_accum, 0.0, out=pred_accum)
    pred_native_tzyx = np.ascontiguousarray(pred_accum[:, :z_dim], dtype=np.float32)
    del pred_accum

    if return_kmap and kmap_accum is not None and amp_accum is not None:
        kmap_zcyx = kmap_accum[:z_dim] / w_sum[:z_dim, None, None, None]
        amp_zyx = amp_accum[:z_dim] / w_sum[:z_dim, None, None]
        kmap_xyzc: np.ndarray | None = np.ascontiguousarray(kmap_zcyx.transpose(3, 2, 0, 1).astype(np.float32))
        amp_xyz: np.ndarray | None = np.ascontiguousarray(amp_zyx.transpose(2, 1, 0).astype(np.float32))
    else:
        kmap_xyzc, amp_xyz = None, None
    return pred_native_tzyx, kmap_xyzc, amp_xyz, float(vol_scale)
