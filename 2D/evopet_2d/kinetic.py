"""Differentiable analytical reversible 2TCM decoder with tri-exponential plasma input."""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn


def plasma_input(t):
    # t in minutes; analytical tri-exponential plasma input function.
    return ((851.1225 * t - 21.8798 - 20.8113) * torch.exp(-4.1339 * t)
            + 21.8798 * torch.exp(-0.1191 * t) + 20.8113 * torch.exp(-0.0104 * t)).clamp_min(0)


def exp_convolution(rate, t, decay, optimized=False, linear=True):
    """Convolution of exp(-rate*t) with exp(-decay*t) and t*exp(-decay*t)."""
    d = rate - decay
    x = d * t
    near = x.abs() < 0.05
    safe_d = torch.where(near, torch.ones_like(d), d)
    ea, eb = torch.exp(-rate * t), torch.exp(-decay * t)
    # Taylor branch avoids cancellation at equal exponents, including gradients.
    if optimized:
        # Same degree-eight Taylor polynomials, evaluated without repeated powers.
        s0 = 1.0 / math.factorial(9)
        for j in range(7, -1, -1):
            s0 = s0 * x + 1.0 / math.factorial(j + 1)
    else:
        s0 = sum(x.pow(j) / math.factorial(j + 1) for j in range(9))
    f0 = torch.where(near, ea * t * s0, (eb - ea) / safe_d)
    if not linear:
        return f0, None
    if optimized:
        s1 = 1.0 / (math.factorial(8) * 10)
        for j in range(7, -1, -1):
            s1 = s1 * x + 1.0 / (math.factorial(j) * (j + 2))
    else:
        s1 = sum(x.pow(j) / (math.factorial(j) * (j + 2)) for j in range(9))
    f1 = torch.where(near, ea * t.square() * s1, (eb * (x - 1) + ea) / safe_d.square())
    return f0, f1


def input_convolution(rate, t, optimized=False):
    fast, fast_linear = exp_convolution(rate, t, 4.1339, optimized)
    slow, _ = exp_convolution(rate, t, 0.1191, optimized, linear=not optimized)
    tail, _ = exp_convolution(rate, t, 0.0104, optimized, linear=not optimized)
    return 851.1225 * fast_linear - (21.8798 + 20.8113) * fast + 21.8798 * slow + 20.8113 * tail


class Analytical2TCMDecoder(nn.Module):
    def __init__(self, durations, quadrature_points=16, decay_half_life_min=109.8, optimized=False):
        super().__init__()
        if quadrature_points < 4 or decay_half_life_min <= 0:
            raise ValueError('Kinetic quadrature points >=4 and positive half-life required.')
        self.total_seconds = float(sum(durations))
        nodes, weights = np.polynomial.legendre.leggauss(quadrature_points)
        self.register_buffer('nodes', torch.tensor(nodes, dtype=torch.float32))
        self.register_buffer('weights', torch.tensor(weights / 2, dtype=torch.float32))
        self.decay = math.log(2) / decay_half_life_min
        self.optimized = optimized

    def forward(self, params, density, query_times):
        # params [B,5,H,W], query normalized [B,Q,midpoint,duration].
        # Use float64 internally for differences of exponentials.
        p = params.double()[:, None]
        k1, k2, k3, k4, vb = [p[:, :, i:i + 1] for i in range(5)]
        total = k2 + k3 + k4
        root = (total.square() - 4 * k2 * k4).clamp_min(1e-16).sqrt()
        a1, a2 = (total - root) / 2, (total + root) / 2
        mid = query_times[..., 0].double() * self.total_seconds / 60
        duration = query_times[..., 1].double() * self.total_seconds / 60
        t = (mid[..., None] + duration[..., None] * self.nodes.double() / 2)[..., None, None]
        ce = (k1 / root) * ((k3 + k4 - a1) * input_convolution(a1, t, self.optimized)
                            + (a2 - k3 - k4) * input_convolution(a2, t, self.optimized))
        cpet = density.double()[:, None] * ((1 - vb) * ce + vb * plasma_input(t))
        values = cpet * torch.exp(-self.decay * t)
        return (values * self.weights.double()[None, None, :, None, None]).sum(2, keepdim=True).clamp_min(0).to(params.dtype)
