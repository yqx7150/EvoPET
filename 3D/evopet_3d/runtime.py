"""Shared seeding, logging, atomic saving, EMA, AMP, and 3D loss helpers for EvoPET 3D."""
from __future__ import annotations

import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logger(folder: Path, name: str) -> logging.Logger:
    folder.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("evopet_3d")
    logger.setLevel(logging.INFO)
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(message)s")
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(folder / f"{name}.log", encoding="utf-8"),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def save_options(folder: Path, opt: dict) -> None:
    with (folder / "options.yml").open("w", encoding="utf-8") as stream:
        stream.write("# Resolved configuration; command: " + " ".join(sys.argv) + "\n")
        yaml.safe_dump(opt, stream, sort_keys=False, allow_unicode=True)


def atomic_torch_save(value, filename: str | Path) -> None:
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    temporary = filename.with_name(filename.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(filename)


def select_amp_dtype(device: torch.device, enabled: bool) -> tuple[bool, torch.dtype | None, bool]:
    if not enabled or device.type != "cuda":
        return False, None, False
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    ema_params = [p.data for p in ema_model.parameters()]
    cur_params = [p.data for p in model.parameters()]
    try:
        torch._foreach_lerp_(ema_params, cur_params, 1.0 - decay)
    except Exception:
        for p_ema, p_cur in zip(ema_params, cur_params):
            p_ema.mul_(decay).add_(p_cur, alpha=1.0 - decay)


@torch.no_grad()
def sync_ema_from_model(ema_model: torch.nn.Module, model: torch.nn.Module) -> None:
    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.copy_(p_cur.data)


def grad_3d_loss(pred_log: torch.Tensor, tgt_log: torch.Tensor) -> torch.Tensor:
    dz = F.l1_loss(torch.diff(pred_log, dim=1), torch.diff(tgt_log, dim=1))
    dy = F.l1_loss(torch.diff(pred_log, dim=2), torch.diff(tgt_log, dim=2))
    dx = F.l1_loss(torch.diff(pred_log, dim=3), torch.diff(tgt_log, dim=3))
    return (dz + dy + dx) / 3.0


def ssim_3d_loss(pred_log: torch.Tensor, tgt_log: torch.Tensor) -> torch.Tensor:
    """Vectorized slice-wise 7x7 local SSIM loss on log1p [T, D, H, W] volumes."""
    t, d, h, w = pred_log.shape
    scale = tgt_log.detach().amax().clamp_min(1.0)
    x = (pred_log.float() / scale).reshape(t * d, 1, h, w)
    y = (tgt_log.float() / scale).reshape(t * d, 1, h, w)
    moments = F.avg_pool2d(torch.cat((x, y, x * x, y * y, x * y), dim=1), 7, stride=1)
    mx, my, ex2, ey2, exy = moments.chunk(5, dim=1)
    vx = (ex2 - mx * mx).clamp_min(0.0)
    vy = (ey2 - my * my).clamp_min(0.0)
    cxy = exy - mx * my
    c1, c2 = 0.01**2, 0.03**2
    score = ((2.0 * mx * my + c1) * (2.0 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return (1.0 - score.clamp(-1.0, 1.0)).mean()
