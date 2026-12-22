"""Generate reproducible raw Poisson Sino counts from clean expected Sino rates.

The input is interpreted as a nonnegative expected activity/rate per unit time.
Counts are sampled as Poisson(clean_rate * frame_duration * count_scale).
No Gaussian noise, normalization, rounding, or other transform is applied.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', required=True, help='Split root containing sample_*/pet_clean_sino.pt')
    parser.add_argument('--output-root', required=True, help='Output split root for pet_poisson_counts.pt')
    parser.add_argument('--input-name', default='pet_clean_sino.pt')
    parser.add_argument('--output-name', default='pet_poisson_counts.pt')
    parser.add_argument('--durations', type=float, nargs='+', required=True,
                        help='Per-frame durations in the same order as the final Sino axis.')
    parser.add_argument('--count-scale', type=float, required=True,
                        help='Calibrated count exposure multiplier; must be chosen from data units.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--overwrite', action='store_true',
                        help='Regenerate outputs even when an existing count tensor validates.')
    args = parser.parse_args()
    if args.count_scale <= 0 or any(t <= 0 for t in args.durations):
        raise ValueError('count-scale and all frame durations must be positive.')

    source_root, output_root = Path(args.input_root), Path(args.output_root)
    samples = sorted(p for p in source_root.glob('sample_*') if p.is_dir())
    if not samples:
        raise FileNotFoundError(f'No sample_* folders under {source_root}')
    for sample_idx, folder in enumerate(samples):
        src = folder / args.input_name
        if not src.is_file():
            raise FileNotFoundError(src)
        clean = torch.load(src, map_location='cpu', weights_only=True).float()
        if clean.ndim != 4 or clean.shape[-1] != len(args.durations):
            raise ValueError(f'{src}: expected [A,R,P,T={len(args.durations)}], got {tuple(clean.shape)}')
        if not torch.isfinite(clean).all() or torch.any(clean < 0):
            raise ValueError(f'{src}: expected Sino rates must be finite and nonnegative.')
        target = output_root / folder.name / args.output_name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and not args.overwrite:
            try:
                existing = torch.load(target, map_location='cpu', weights_only=True)
                valid = (
                    torch.is_tensor(existing)
                    and tuple(existing.shape) == tuple(clean.shape)
                    and existing.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
                    and not torch.any(existing < 0)
                )
                if valid:
                    print(f'{folder.name}: skipped complete count tensor {target}; '
                          f'shape={tuple(existing.shape)} dtype={existing.dtype}', flush=True)
                    del existing, clean
                    continue
                reason = (f'shape/dtype/value mismatch: shape={getattr(existing, "shape", None)}, '
                          f'dtype={getattr(existing, "dtype", None)}')
                print(f'{folder.name}: existing output is invalid ({reason}); regenerating.', flush=True)
                del existing
                target.unlink()
            except Exception as exc:
                print(f'{folder.name}: existing output is unreadable ({type(exc).__name__}: {exc}); '
                      'regenerating.', flush=True)
                target.unlink(missing_ok=True)
        counts = torch.empty_like(clean, dtype=torch.int64)
        for frame, duration in enumerate(args.durations):
            generator = torch.Generator(device='cpu').manual_seed(
                int(args.seed) + sample_idx * 1000003 + frame * 9176)
            expected_counts = clean[..., frame] * (duration * args.count_scale)
            counts[..., frame] = torch.poisson(expected_counts, generator=generator).to(torch.int64)
        # Write beside the destination and rename only after serialization
        # succeeds. A killed/full-disk write therefore cannot masquerade as a
        # completed target on the next run.
        temporary = target.with_name(f'.{target.name}.tmp-{os.getpid()}')
        try:
            torch.save(counts, temporary)
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()
        print(f'{folder.name}: wrote {target}; shape={tuple(counts.shape)} total={int(counts.sum())}', flush=True)


if __name__ == '__main__':
    main()
