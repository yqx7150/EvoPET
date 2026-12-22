"""Image quality metrics used by EvoPET 2D validation and testing."""
from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def image_quality(prediction, target):
    """Slice-maximum-normalized PSNR/SSIM/MSE averaged across frames and slices."""
    prediction, target = np.asarray(prediction), np.asarray(target)
    if prediction.shape != target.shape or prediction.ndim < 2:
        raise ValueError('Metrics require matching arrays with final axes [Y,X].')
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError('Metrics require finite prediction and target values.')
    if np.min(prediction) < 0 or np.min(target) < 0:
        raise ValueError('Slice-max-normalized metrics require nonnegative PET images.')
    height, width = target.shape[-2:]
    win = min(7, height, width)
    win -= 1 - win % 2
    if win < 3:
        raise ValueError('SSIM requires slices at least 3x3.')
    psnr, ssim, mses = [], [], []
    for pred, truth in zip(prediction.reshape(-1, height, width), target.reshape(-1, height, width)):
        pred, truth = pred.astype(np.float64), truth.astype(np.float64)
        pred_max, truth_max = float(pred.max()), float(truth.max())
        pred = pred / pred_max if pred_max > 0 else pred
        truth = truth / truth_max if truth_max > 0 else truth
        mse = float(np.square(pred - truth).mean())
        mses.append(mse)
        psnr.append(float('inf') if mse == 0 else float(peak_signal_noise_ratio(truth, pred, data_range=1)))
        ssim.append(float(structural_similarity(truth, pred, data_range=1, win_size=win)))
    return {'psnr': float(np.mean(psnr)), 'ssim': float(np.mean(ssim)), 'mse': float(np.mean(mses))}
