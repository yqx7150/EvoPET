"""Opt-in full-RSI execution settings and fixed subject-stratified validation."""
import numpy as np
import torch
from torch.nn import functional as F


def performance_options(opt):
    return opt.get('performance', {}) if opt['world']['variant'] == 'world123' else {}


def spatial_gradient_loss(prediction, target):
    """Match signed spatial differences in normalized GT units, not smoothness."""
    return .5 * (F.l1_loss(torch.diff(prediction, dim=-1), torch.diff(target, dim=-1))
                 + F.l1_loss(torch.diff(prediction, dim=-2), torch.diff(target, dim=-2)))


def foreground_sequence_loss(prediction, target, parameters):
    """Extra tissue MAE; background remains supervised by the main whole-image L1."""
    # Parameter GT defines tissue, not a noisy intensity threshold or model output.
    mask = parameters.detach().gt(0).any(dim=1, keepdim=True).to(prediction.dtype)
    error = (prediction-target).abs() * mask
    return error.sum() / (mask.sum()*prediction.shape[0]).clamp_min(1)


def two_scale_ssim_loss(prediction, target):
    """Mean local SSIM loss at native/half resolution, not product-form MS-SSIM.

    Both images use the SAME detached per-frame GT maximum. Predictions are
    neither clipped nor independently normalized, so amplitude errors remain.
    Uniform valid windows and population moments are used for the training loss;
    this is distinct from the legacy evaluation metric's normalization.
    """
    scale = target.detach().abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    x, y = prediction / scale, target / scale
    losses = []
    for level in range(2):
        if level:
            x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
        window = min(7, x.shape[-2], x.shape[-1])
        window -= 1-window % 2
        if window < 3:
            break
        # One pooled tensor for five local moments, no extra model evaluation.
        moments = F.avg_pool2d(torch.cat((x, y, x*x, y*y, x*y), dim=1), window, stride=1)
        mx, my, ex2, ey2, exy = moments.chunk(5, dim=1)
        vx, vy = (ex2-mx.square()).clamp_min(0), (ey2-my.square()).clamp_min(0)
        covariance = exy-mx*my
        c1, c2 = .01**2, .03**2
        score = ((2*mx*my+c1)*(2*covariance+c2)
                 / ((mx.square()+my.square()+c1)*(vx+vy+c2)))
        losses.append((1-score.clamp(-1, 1)).mean())
    return torch.stack(losses).mean() if losses else prediction.sum()*0


def quality_auxiliary_losses(prediction, batch, opt, iteration=None):
    """Full world123 only. GT-derived tensors are loss targets, never inputs/HCV."""
    zero = prediction.new_zeros(())
    if opt['world']['variant'] != 'world123':
        return zero, {}
    cfg = opt['train'].get('loss', {})
    weights = {key: float(cfg.get(key, 0.0)) for key in
               ('foreground_weight', 'ssim_weight', 'temporal_weight')}
    ramp = int(cfg.get('quality_ramp_iters', 0))
    if any(v < 0 or not np.isfinite(v) for v in weights.values()) or ramp < 0:
        raise ValueError('Quality auxiliary weights must be finite/nonnegative, ramp >= 0.')
    if not any(weights.values()):
        return zero, {}
    factor = min(1., max(0., float(iteration)/ramp)) if ramp and iteration is not None else 1.
    target = batch['target']
    parts = {'quality_factor': prediction.new_tensor(factor)}
    total = zero
    if weights['foreground_weight']:
        parts['foreground_sequence'] = foreground_sequence_loss(prediction, target, batch['parameters'])
        total = total + weights['foreground_weight']*parts['foreground_sequence']
    if weights['ssim_weight']:
        parts['structure_ssim'] = two_scale_ssim_loss(prediction, target)
        total = total + weights['ssim_weight']*parts['structure_ssim']
    if weights['temporal_weight']:
        # Match GT frame-to-frame changes, not zero differences (smoothing).
        # Frame averages are compared directly, without claiming a time derivative.
        parts['temporal_difference'] = (F.l1_loss(torch.diff(prediction, dim=0), torch.diff(target, dim=0))
                                        if len(prediction) > 1 else prediction.sum()*0)
        total = total + weights['temporal_weight']*parts['temporal_difference']
    return factor*total, parts


def validation_indices(dataset, full=False):
    count = dataset.opt.get('val', {}).get('slices_per_subject')
    if full or count is None:
        return list(range(len(dataset)))
    count = int(count)
    if count < 1:
        raise ValueError('val.slices_per_subject must be positive or null.')
    groups = {}
    for i, meta in enumerate(dataset.metadata):
        # Missing provenance must not accidentally collapse all subjects into one.
        subject = meta.get('source_subject')
        if not subject:
            raise ValueError('Stratified validation requires cache source_subject metadata.')
        groups.setdefault((meta.get('region', 'single'), subject), []).append(i)
    selected = []
    for key in sorted(groups):
        indices = sorted(groups[key], key=lambda i: dataset.sample_keys[i])
        # Midpoints of equal bins cover the interior rather than just end slices.
        positions = ((np.arange(min(count, len(indices))) + .5)
                     * len(indices) / min(count, len(indices))).astype(int)
        selected.extend(indices[p] for p in positions)
    return selected


def validation_protocol(dataset):
    return dict(sample_keys=[dataset.sample_keys[i] for i in validation_indices(dataset)],
                input_frame_indices=dataset.opt['val'].get('input_frame_indices',
                                                           list(range(len(dataset.times)))))
