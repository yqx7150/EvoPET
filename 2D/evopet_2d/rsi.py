"""RSI measurement splitting and verification utilities."""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F


def ray_partition(shape, holdout_fraction, seed, device):
    """Deterministic ARP-bin partition, independent of measured values and GT."""
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be in (0, 1).")
    n = math.prod(shape)
    count = int(round(n * holdout_fraction))
    if not 0 < count < n:
        raise ValueError("Both update and verification masks must contain rays.")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    heldout = torch.zeros(n, dtype=torch.bool)
    heldout[torch.randperm(n, generator=generator)[:count]] = True
    heldout = heldout.reshape(shape).to(device)
    return ~heldout, heldout


def verification_score(predicted, measured, scale, mask, beta):
    """Normalized Smooth-L1 proxy, NOT a Poisson or calibrated likelihood."""
    if predicted.shape != measured.shape or (mask is not None and mask.shape != measured.shape):
        raise ValueError("Verifier requires matching ARP shapes.")
    scale = torch.as_tensor(scale, device=predicted.device, dtype=predicted.dtype).clamp_min(1e-8)
    residual = (predicted - measured) / scale
    if mask is not None:
        residual = residual[mask]
    return F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=float(beta)).item()


def poisson_binomial_thin(counts, update_fraction, generator=None):
    """Randomly split integer Poisson counts into update and held-out counts.

    Under the Poisson-splitting theorem, if Y~Poisson(lambda) and
    A|Y~Binomial(Y, p), then A and B=Y-A are independent Poisson variables
    with means p*lambda and (1-p)*lambda. The input must be raw counts, not
    normalized data or a Poisson-plus-Gaussian mixture.
    """
    p = float(update_fraction)
    if not 0.0 < p < 1.0:
        raise ValueError("update_fraction must be in (0, 1).")
    if not torch.isfinite(counts).all() or torch.any(counts < 0):
        raise ValueError("Poisson thinning requires finite, nonnegative counts.")
    rounded = counts.round()
    if torch.any((counts - rounded).abs() > 1e-5):
        raise ValueError("Poisson thinning requires raw integer-valued counts; do not round mixed-noise Sino.")
    parent = rounded.to(dtype=torch.float32)
    prob = torch.full_like(parent, p)
    update = torch.binomial(parent, prob, generator=generator)
    heldout = parent - update
    return update, heldout


def poisson_deviance_score(expected, observed):
    """Mean Poisson deviance per bin; lower is better.

    ``expected`` must already include exposure and the held-out split fraction.
    The factor of two is omitted because it does not affect candidate ranking.
    """
    if expected.shape != observed.shape:
        raise ValueError("Poisson verifier requires matching expected/observed shapes.")
    if not torch.isfinite(expected).all() or not torch.isfinite(observed).all():
        return float("inf")
    if torch.any(expected < 0) or torch.any(observed < 0):
        raise ValueError("Poisson deviance requires nonnegative values.")
    mu = expected.to(torch.float64).clamp_min(1e-12)
    y = observed.to(torch.float64)
    term = mu - y
    positive = y > 0
    term[positive] += y[positive] * (y[positive].log() - mu[positive].log())
    return float(term.mean().item())


def accept_candidate(old_score, new_score, min_relative_improvement, min_absolute_improvement):
    if not math.isfinite(old_score) or not math.isfinite(new_score):
        return False
    threshold = max(float(min_absolute_improvement),
                    abs(old_score) * float(min_relative_improvement))
    return old_score - new_score > threshold


def validate_rsi_config(cfg, causal, single_frame):
    if not cfg:
        return
    if not causal or not single_frame:
        raise ValueError("RSI configuration requires world123 random-single-frame mode.")
    mode = cfg.get("verifier", {}).get("mode", "off")
    if mode not in ("off", "heuristic_split", "independent", "poisson_thinning"):
        raise ValueError("verifier.mode must be off, heuristic_split, independent, or poisson_thinning.")
    verifier = cfg.get("verifier", {})
    for key in ("min_relative_improvement", "min_absolute_improvement"):
        if not math.isfinite(float(verifier.get(key, 0))) or float(verifier.get(key, 0)) < 0:
            raise ValueError(f"{key} must be finite and nonnegative.")
    if float(verifier.get("smooth_l1_beta", 0.1)) <= 0:
        raise ValueError("smooth_l1_beta must be positive.")
    if mode == "heuristic_split" and not 0 < float(verifier.get("holdout_fraction", 0.2)) < 1:
        raise ValueError("holdout_fraction must be in (0, 1).")
    if mode == "poisson_thinning":
        p = float(verifier.get("update_fraction", 0.5))
        if not math.isfinite(p) or not 0.0 < p < 1.0:
            raise ValueError("verifier.update_fraction must be finite and in (0, 1).")
        exposure_scale = float(verifier.get("count_scale", 20.0))
        if not math.isfinite(exposure_scale) or exposure_scale <= 0:
            raise ValueError("verifier.count_scale must be finite and positive.")
        if float(verifier.get("min_relative_improvement", 0.0)) < 0 or float(verifier.get("min_absolute_improvement", 0.0)) < 0:
            raise ValueError("Poisson HCV improvement thresholds must be nonnegative.")
    if mode == "independent" and not verifier.get("independent_sino_root"):
        raise ValueError("Independent HCV needs separate noisy measurements and provenance; no fallback.")
    if mode == "independent" and not verifier.get("independent_sino_filename"):
        raise ValueError("Independent HCV requires verifier.independent_sino_filename.")
    if mode == "independent" and not str(verifier.get("independent_sino_provenance", "")).strip():
        raise ValueError("Record how the independent noise realization was generated before calling this HCV.")
    if float(cfg.get("feedback_clip", 5.)) <= 0:
        raise ValueError("feedback_clip must be positive.")
    if int(cfg.get("sequence_query_chunk", 1)) < 1:
        raise ValueError("sequence_query_chunk must be positive.")
    weight = float(cfg.get("initial_supervision_weight", 0.25))
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("initial_supervision_weight must be finite and positive.")
    zstar_weight = float(cfg.get("zstar_aux_weight", 0.0))
    if not math.isfinite(zstar_weight) or zstar_weight < 0:
        raise ValueError("zstar_aux_weight must be finite and nonnegative.")
