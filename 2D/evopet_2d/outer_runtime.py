"""Bind a rolling experience bank to its data, teacher and training protocol."""
import hashlib
import json
import pickle
from pathlib import Path
import torch


def dataset_signature(dataset):
    names = getattr(dataset, 'sample_keys', [p.name for p in dataset.folders])
    records = [(name, meta.get('signature'), meta['geometry_hash'])
               for name, meta in zip(names, dataset.metadata)]
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def outer_settings(opt):
    cfg = opt.get('rsi', {}).get('outer', {})
    result = {k: cfg.get(k, default) for k, default in (
        ('enabled', False), ('generation_interval', 1000), ('generation_seed', 42),
        ('input_frame_index', -1), ('teacher_source', 'current'), ('bootstrap_from_pretrain', False))}
    # Keep old full-bank checkpoint contracts unchanged when this mode is absent.
    if cfg.get('slices_per_subject') is not None:
        result.update(slices_per_subject=int(cfg['slices_per_subject']),
                      reuse_matching=bool(cfg.get('reuse_matching', True)),
                      subset_policy='subject_stratified_rotation_v1')
    return result


def outer_indices(dataset, opt, iteration):
    cfg = opt['rsi']['outer']
    count = cfg.get('slices_per_subject')
    if count is None:
        return list(range(len(dataset)))
    count = int(count)
    if opt['world']['variant'] != 'world123' or count < 1:
        raise ValueError('Rotating outer subsets require world123 and slices_per_subject >= 1.')
    interval = int(cfg['generation_interval'])
    if interval < 1:
        raise ValueError('generation_interval must be positive.')
    # First scheduled bank is round 0. Bootstrap, if explicitly enabled, also uses round 0.
    round_index = max(0, int(iteration)//interval - 1)
    groups = {}
    for index, meta in enumerate(dataset.metadata):
        subject = meta.get('source_subject')
        if not subject:
            raise ValueError('Rotating outer subsets require source_subject in the cache.')
        groups.setdefault((meta.get('region', 'single'), subject), []).append(index)
    selected = []
    for group in sorted(groups):
        indices = sorted(groups[group], key=lambda i: dataset.sample_keys[i])
        n, k = len(indices), min(count, len(indices))
        # One slice from each spatial band. Rotating within each band covers all slices.
        for band in range(k):
            lo, hi = band*n//k, (band+1)*n//k
            offset = ((hi-lo)//2 + round_index) % (hi-lo)
            selected.append(indices[lo+offset])
    return selected


def model_fingerprint(model):
    """Hash actual teacher weights, including buffers, rather than iteration alone."""
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((value.dtype, tuple(value.shape))).encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def experience_identity(opt, model_contract, teacher_hash, dataset, index, frame):
    record = dict(version='rotating_zstar_v1', experiment=opt['name'],
                  teacher_sha256=teacher_hash, contract=model_contract,
                  verifier=opt['rsi']['verifier'], performance=opt.get('performance', {}),
                  sample=dataset.sample_keys[index], sample_signature=dataset.metadata[index].get('signature'),
                  geometry=dataset.metadata[index]['geometry_hash'], input_frame=int(frame))
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def reusable_experience(destination, identity, expected_shape):
    """Verify a complete per-sample result, including interrupted-refresh leftovers."""
    try:
        meta = json.loads((destination/'metadata.json').read_text(encoding='utf-8'))
        if meta.get('experience_identity') != identity:
            return None
        z = torch.load(destination/'zstar.pt', map_location='cpu', weights_only=True)
        if not torch.is_tensor(z) or tuple(z.shape) != tuple(expected_shape) or not torch.isfinite(z).all():
            return None
        if not isinstance(meta.get('hcv', {}).get('accepted_steps'), int):
            return None
        return meta
    except (OSError, ValueError, RuntimeError, EOFError, KeyError, IndexError, pickle.UnpicklingError):
        return None


def activate_outer_subset(dataset, opt):
    """Install only the published generation's members before loader workers start."""
    if opt['rsi']['outer'].get('slices_per_subject') is None:
        return
    root = Path(opt['rsi']['outer']['zstar_root'])
    record = json.loads((root/'_generation_manifest.json').read_text(encoding='utf-8'))
    if record.get('status') != 'complete' or record.get('experiment_name') != opt['name']:
        raise ValueError('No complete rotating bank for this experiment.')
    active = record['active_experiences']
    dataset.set_outer_members(active)


def selection_score(metrics, opt):
    key = opt.get('val', {}).get('selection_metric', 'normalized_mae')
    if key not in ('mae', 'normalized_mae', 'relative_l1', 'nrmse_l2'):
        raise ValueError('val.selection_metric must be a supported lower-is-better error.')
    score = float(metrics[key])
    if not __import__('math').isfinite(score):
        raise ValueError(f'Nonfinite validation selection metric: {key}')
    return score
