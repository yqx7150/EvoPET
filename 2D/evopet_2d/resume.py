"""Explicit continuation of a completed subset-bank run in a new experiment."""
from pathlib import Path

import torch

from .outer_runtime import outer_settings


def select_resume(opt, states_dir):
    path = opt['path']
    resume = path.get('resume_state')
    # In extension mode the explicit source is the first-run fallback only.
    # Subsequent launches resume the new experiment, including interrupted banks.
    if path.get('auto_resume', True) and (not resume or path.get('resume_extension')):
        candidates = [p for p in states_dir.glob('*.state') if p.stem.isdigit()]
        if candidates:
            resume = max(candidates, key=lambda p: int(p.stem))
    return resume


def check_resume_settings(saved, opt, resume, folder):
    """Return True only for the explicitly authorized first extension transition."""
    cfg = opt['path'].get('resume_extension')
    if cfg and (cfg.get('lr_policy') != 'keep_current' or int(cfg['source_iteration']) < 1):
        raise ValueError('resume_extension requires source_iteration and lr_policy: keep_current.')
    same_train = saved['train_options'] == opt['train']
    same_outer = saved.get('outer_settings') == outer_settings(opt)
    if same_train and same_outer:
        return False
    if not cfg:
        raise ValueError('Resume train/outer settings differ; use an explicit resume_extension in a new experiment.')
    previous, current = dict(saved['train_options']), dict(opt['train'])
    old_total, new_total = int(previous.pop('total_iter')), int(current.pop('total_iter'))
    if (previous != current or int(saved['iteration']) != int(cfg['source_iteration'])
            or int(saved['iteration']) != old_total or new_total <= old_total):
        raise ValueError('Extension may only increase total_iter from the completed source iteration.')
    old_outer = dict(saved.get('outer_settings') or {})
    if (old_outer.pop('slices_per_subject', None) != 4
            or old_outer.pop('subset_policy', None) != 'subject_stratified_rotation_v1'):
        raise ValueError('Extension requires the original four-slice-per-subject bank.')
    old_outer.pop('reuse_matching', None)
    if (opt['rsi']['outer'].get('slices_per_subject') is not None
            or not old_outer.get('enabled') or old_outer != outer_settings(opt)):
        raise ValueError('Extension may only change the subset bank to a full bank.')
    if Path(resume).resolve().parent.parent == folder.resolve():
        raise ValueError('Extension must use a new experiment directory.')
    if int(saved['iteration']) % int(old_outer['generation_interval']):
        raise ValueError('Extension must start at an outer-generation boundary.')
    return True


def restore_scheduler(optimizer, scheduler, saved, opt, extending):
    extension = opt['path'].get('resume_extension') or {}
    saved_policy = saved.get('scheduler_policy')
    if not extension and saved_policy != 'keep_current':
        scheduler.load_state_dict(saved['scheduler'])
        return scheduler
    # Keep Adam's restored moments AND current LR. Do not run cosine beyond its
    # original endpoint (which would raise LR again), or restart at initial_lr.
    for group in optimizer.param_groups:
        group['initial_lr'] = group['lr']
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    if not extending and saved_policy == 'keep_current':
        scheduler.load_state_dict(saved['scheduler'])
    elif not extending:
        scheduler.load_state_dict(saved['scheduler'])
    return scheduler
