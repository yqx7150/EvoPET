from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def read_pt_tensor(path):
    """Read a complete dense 4D tensor without guessing keys or axis order."""
    import torch
    path = Path(path)
    if path.suffix.lower() != '.pt':
        raise ValueError(f'{path}: expected a complete .pt tensor file; update prepare filenames.')
    if not path.is_file():
        raise FileNotFoundError(f'Missing complete .pt tensor: {path}; check roots, split and matching sample id.')
    try:
        data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    except RuntimeError as exc:
        # Older torch.save serialization does not support memory mapping.
        if 'mmap can only be used' not in str(exc):
            raise
        data = torch.load(path, map_location='cpu', weights_only=True)
    if not torch.is_tensor(data) or data.ndim != 4:
        raise ValueError(f'{path}: expected a directly saved 4D torch.Tensor, got {type(data).__name__}; do not guess dictionary keys or axes.')
    if data.layout != torch.strided or data.is_complex() or data.dtype == torch.bool:
        raise ValueError(f'{path}: expected a dense real numeric tensor, got {data.layout}/{data.dtype}.')
    return data.detach()


def read_volume(path, shape):
    result = read_pt_tensor(path)
    if tuple(result.shape) != tuple(shape):
        raise ValueError(f'{path}: expected XYZT {shape}, got {result.shape}.')
    return result.float().numpy()


def read_parameter_map(path, shape, fmt='raw_float32_f'):
    path = Path(path)
    if fmt == 'pt':
        result = read_pt_tensor(path).float().numpy()
    elif fmt == 'raw_float32_f':
        expected = int(np.prod(shape)) * 4
        if path.stat().st_size != expected:
            raise ValueError(f'{path}: raw parameter map needs {expected} bytes; verify k_map_info or select standard_mat format.')
        result = np.memmap(path, dtype='<f4', mode='r', shape=tuple(shape), order='F')
    elif fmt == 'standard_mat':
        from scipy.io import loadmat
        result = loadmat(path, variable_names=['k_map'])['k_map']
    else:
        raise ValueError('k_map_format must be raw_float32_f, standard_mat or pt.')
    if tuple(result.shape) != tuple(shape) or not np.isfinite(result).all() or np.min(result) < 0:
        raise ValueError(f'{path}: expected finite nonnegative parameter map {shape}, got {result.shape}.')
    return result


def observed_scale(array, percentile):
    if not np.isfinite(array).all() or np.min(array) < 0:
        raise ValueError('Inputs must be finite and nonnegative; check source data/units.')
    positive = array[array > 0]
    return max(float(np.percentile(positive, percentile)), 1e-8) if positive.size else 1.0


def frame_times(durations):
    durations = np.asarray(durations, dtype=np.float32)
    if durations.ndim != 1 or not np.isfinite(durations).all() or np.any(durations <= 0):
        raise ValueError('frame_durations must be a finite positive sequence in seconds.')
    end = durations.cumsum()
    return np.stack([end - durations / 2, durations], axis=1) / end[-1]


def read_metadata(folder):
    with (Path(folder) / 'metadata.json').open(encoding='utf-8') as stream:
        return json.load(stream)


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def atomic_npy(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as stream:
        np.save(stream, np.asarray(value, dtype=np.float32), allow_pickle=False)
    tmp.replace(path)
