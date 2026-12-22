"""Differentiable frame-averaged reversible 2TCM decoder from an external blood/plasma table."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import cumulative_trapezoid
from scipy.signal import lfilter
from torch import nn


class Tabulated2TCMDecoder(nn.Module):
    """Tabulates exponential convolutions from a multi-column text input-function table (.bld).

    Config fields under ``kinetic``:
      - ``input_table``: path to whitespace-delimited text file (1 header row; col 0 = time in min).
      - ``input_sha256``: optional SHA-256 checksum for integrity verification.
      - ``decay_half_life_min``: radionuclide half-life in minutes.
      - ``input_columns``: optional 1-based plasma column indices (default: ``[1, 3]``).
      - ``blood_column``: optional 1-based whole-blood column index (default: ``4``).
      - ``time_offset_min``: optional start offset in minutes into the table (default: ``1.0``).
      - ``region_input_column``: optional mapping from region name to 0-based index in ``input_columns``.
    """

    def __init__(self, durations, kinetic):
        super().__init__()
        path = Path(kinetic['input_table'])
        expected_sha = kinetic.get('input_sha256')
        if expected_sha and hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError(f'{path}: input table SHA-256 checksum mismatch')
        source = np.loadtxt(path, skiprows=1)
        ends = np.r_[0, np.cumsum(durations)].astype(int)
        dt = 1.0 / 60.0  # One-second integration grid in minutes.
        t = np.arange(ends[-1] + 1) * dt
        time_offset = float(kinetic.get('time_offset_min', 1.0))
        if ends[-1] / 60.0 + time_offset > source[-1, 0]:
            raise ValueError('Acquisition duration exceeds the reference input table')
        decay = np.exp(-np.log(2) * t / float(kinetic['decay_half_life_min']))

        def frame_average(curves):
            area = cumulative_trapezoid(curves * decay, dx=dt, initial=0, axis=-1)
            return np.diff(area[..., ends], axis=-1) / (np.diff(ends) * dt)

        input_cols = tuple(int(c) for c in kinetic.get('input_columns', (1, 3)))
        blood_col = int(kinetic.get('blood_column', 4))
        self.region_input_column = {
            str(k): int(v) for k, v in (kinetic.get('region_input_column') or {}).items()
        }
        if any(idx < 0 or idx >= len(input_cols) for idx in self.region_input_column.values()):
            raise ValueError('region_input_column indices must lie within input_columns.')

        drives = np.stack([np.interp(t + time_offset, source[:, 0], source[:, j]) for j in input_cols])
        rates = np.linspace(0, sum(kinetic['parameter_upper'][1:4]), 4097)
        responses = []
        for rate in rates:
            if rate == 0:
                conv = cumulative_trapezoid(drives, dx=dt, initial=0, axis=-1)
            else:
                area = -np.expm1(-rate * dt) / rate
                b = (dt - area) / (rate * dt)
                conv = lfilter([b, area - b], [1, -np.exp(-rate * dt)], drives, axis=-1)
            responses.append(frame_average(conv))
        self.rate_step = rates[1]
        self.register_buffer('responses', torch.from_numpy(np.stack(responses, axis=-1)))
        self.register_buffer(
            'blood',
            torch.from_numpy(frame_average(np.interp(t + time_offset, source[:, 0], source[:, blood_col]))),
        )
        self.register_buffer('frame_ends', torch.tensor(ends[1:] / ends[-1], dtype=torch.float32))

    def forward(self, params, density, times, region=None):
        drive = self.region_input_column.get(str(region), 0)
        frames = torch.searchsorted(self.frame_ends, times[0, :, 0].contiguous())
        response = self.responses[drive]
        k1, k2, k3, k4, vb = params[0].double().unbind()
        total = k2 + k3 + k4
        gap = ((k2 - k4).square() + k3 * (2 * (k2 + k4) + k3)).clamp_min(1e-20).sqrt()
        fast = (total + gap) / 2
        slow = k2 * k4 / fast
        slow_weight = ((k3 + k4 - slow) / gap).clamp(0, 1)

        def lookup(rate):
            position = rate / self.rate_step
            lo = position.long().clamp(0, response.shape[-1] - 2)
            a = response[frames[:, None, None], lo]
            b = response[frames[:, None, None], lo + 1]
            return torch.lerp(a, b, position - lo)

        tissue = k1 * torch.lerp(lookup(fast), lookup(slow), slow_weight)
        result = density[0] * ((1 - vb) * tissue + vb * self.blood[frames, None, None])
        return result.clamp_min(0).to(params.dtype)[None, :, None]
