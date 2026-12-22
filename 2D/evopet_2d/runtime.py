"""Shared CLI parsing, seeding, logging, and atomic checkpoint helpers for EvoPET."""
from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from .io import frame_times

ROOT = Path(__file__).resolve().parents[1]


def options_from_cli(training: bool):
    parser = argparse.ArgumentParser(
        description='EvoPET: Self-evolving physics-grounded 4D dynamic PET reconstruction'
    )
    parser.add_argument('-opt', required=True)
    parser.add_argument('--device', default=None)
    parser.add_argument('--launcher', choices=['none', 'pytorch'], default='none')
    if not training:
        parser.add_argument('--without-targets', action='store_true')
        parser.add_argument('--checkpoint', default=None)
        parser.add_argument(
            '--inference-same-frame-update-steps',
            type=int,
            default=None,
            help='Override same-frame recursive update steps K for inference only; '
                 'does not change checkpoint compatibility.',
        )
    args = parser.parse_args()
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('This entry point supports one process/GPU. Set --nproc_per_node=1.')
    with open(args.opt, encoding='utf-8') as stream:
        opt = yaml.safe_load(stream)
    if opt.get('world', {}).get('variant', 'world123') != 'world123':
        raise ValueError("This release supports only the full EvoPET model (world.variant: 'world123').")
    metric_cfg = opt.setdefault('metrics', {})
    protocol = metric_cfg.get('protocol', 'single_input_full_sequence_prediction')
    single_frame_protocol = (
        protocol == 'single_input_full_sequence_prediction'
        and opt.get('world', {}).get('random_single_frame', False)
        and int(opt['frame']['known_frames']) == 1
    )
    if not single_frame_protocol:
        raise ValueError('EvoPET requires single_input_full_sequence_prediction with known_frames: 1.')
    metric_cfg.pop('data_range', None)
    metric_cfg['protocol'] = protocol
    k = int(opt['frame']['known_frames'])
    times = frame_times(opt['frame']['durations'])
    if k <= 0 or k >= len(times):
        raise ValueError('known_frames must be between 1 and frame_count-1.')
    if opt['cache'].get('percentile', 0) <= 0 or opt['cache']['percentile'] > 100:
        raise ValueError('cache.percentile must be in (0,100].')
    for ds in opt['datasets'].values():
        if int(ds.get('query_count', 1)) < 1 or int(ds.get('batch_size', 1)) < 1:
            raise ValueError('query_count and batch_size must be positive.')
    device = torch.device(args.device or opt.get('device', 'cuda:0'))
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Pass --device cpu for CPU verification only.')
    return args, opt, device


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def setup_logger(folder: Path, name: str) -> logging.Logger:
    folder.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger('evopet_2d')
    logger.setLevel(logging.INFO)
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()
    formatter = logging.Formatter('%(asctime)s %(message)s')
    for handler in [logging.StreamHandler(sys.stdout), logging.FileHandler(folder / f'{name}.log', encoding='utf-8')]:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def save_options(folder: Path, opt: dict) -> None:
    with (folder / 'options.yml').open('w', encoding='utf-8') as stream:
        stream.write('# Resolved configuration; command: ' + ' '.join(sys.argv) + '\n')
        yaml.safe_dump(opt, stream, sort_keys=False, allow_unicode=True)


def atomic_torch_save(value, filename: str | Path) -> None:
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    temporary = filename.with_name(filename.name + '.tmp')
    torch.save(value, temporary)
    temporary.replace(filename)


def batch_on_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
