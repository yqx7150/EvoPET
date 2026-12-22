"""EvoPET 2D full model (world123) training, outer-loop consolidation, and evaluation."""
from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .runtime import (ROOT, options_from_cli, seed_all, seed_worker, setup_logger,
                      save_options, atomic_torch_save, batch_on_device)
from .io import atomic_json
from .metrics import image_quality
from .data import PETVolumeDataset, single_subject
from .geometry import (PETForwardProjector, geometry_signature, configured_geometry,
                       configured_geometries, geometry_contract, sample_projector)
from .model import PETWorldModel
from .outer_runtime import (dataset_signature, outer_settings, selection_score, outer_indices,
                            model_fingerprint, experience_identity, reusable_experience, activate_outer_subset)
from .training_utils import (performance_options, spatial_gradient_loss,
                             validation_indices, validation_protocol, quality_auxiliary_losses)
from .resume import select_resume, check_resume_settings, restore_scheduler
from .test_metrics import (FamilyROIAccumulator, build_summary,
                           write_csv_atomic, write_per_input_frame_csv)


def contract(opt):
    # The verifier is an inference-time controller; allow same-checkpoint
    # ablations and switching to a separately sourced HCV measurement.
    rsi_model = {key: value for key, value in opt.get('rsi', {}).items()
                 if key not in ('verifier', 'outer')}
    plans = opt['world'].get('nnunet_plans')
    plans_contents = json.loads(Path(plans).read_text(encoding='utf-8')) if plans else None
    return {key: opt[key] for key in ('frame', 'network_g', 'kinetic', 'world', 'projection') if key in opt} | {
        'normalization': 'A_only_osem_positive_percentile_2d', 'percentile': opt['cache']['percentile'],
        'image_shape_xyzt': opt['prepare']['image_shape_xyzt'], 'value_representation': 'as_stored',
        'rsi': rsi_model, 'input_protocol': 'saved_A_and_A_osem', 'nnunet_plans_contents': plans_contents,
        'poisson_acquisition': {k: opt['rsi']['verifier'][k] for k in ('count_scale', 'update_fraction')},
        'osem': {k: opt['prepare'].get(k) for k in ('osem_iterations', 'osem_subsets')},
        'region_geometries': {name: g.metadata() for name, g in configured_geometries(opt).items()}}


def check_saved(saved, opt, geometry_hash):
    if saved.get('contract') != contract(opt) or saved.get('geometry_hash') != geometry_hash:
        raise ValueError('Checkpoint variant/timing/physics/normalization/geometry differs. Use the matching world config.')


def restore_best_checkpoint(saved, resume, folder, opt, geometry_hash):
    source_models = Path(resume).parent.parent / 'models'
    alias = source_models / 'net_g_best.pth'
    destination = folder / 'models' / alias.name
    allow_missing = opt['path'].get('allow_missing_best_on_resume')
    if allow_missing and alias.is_file():
        record = torch.load(alias, map_location='cpu', weights_only=True)
        # A rollback must not use a teacher from after the resumed training step.
        if int(record['iteration']) <= saved['iteration']:
            check_saved(record, opt, geometry_hash)
            if alias.resolve() != destination.resolve():
                atomic_torch_save(record, destination)
            return record

    iteration = saved.get('best_iteration')
    if iteration is None:
        return None
    source = source_models / f'net_g_{iteration}.pth'
    if allow_missing and not source.is_file():
        if iteration != saved['iteration']:
            return None
        record = {key: saved[key] for key in ('params', 'iteration', 'contract', 'geometry_hash')}
    else:
        record = torch.load(source, map_location='cpu', weights_only=True)
    check_saved(record, opt, geometry_hash)
    if int(record['iteration']) != int(iteration):
        raise ValueError('Saved best teacher iteration does not match its checkpoint.')
    if not allow_missing and source_models.resolve() != destination.parent.resolve():
        atomic_torch_save(record, destination.with_name(source.name))
    atomic_torch_save(record, destination)
    return record


def initialize_backbone(model, saved, opt, geometry_hash):
    """Explicit transfer of image backbone only, never optimizer or auxiliary weights."""
    old, new = saved.get('contract', {}), contract(opt)
    if saved.get('geometry_hash') != geometry_hash:
        raise ValueError('Backbone transfer geometry mismatch.')
    for key in ('frame', 'network_g', 'normalization', 'percentile',
                'image_shape_xyzt', 'value_representation'):
        if old.get(key) != new.get(key):
            raise ValueError(f'Backbone transfer contract mismatch: {key}')
    for key, default in (('parameter_upper', None), ('density_bounds', [0.8, 1.0]),
                         ('quadrature_points', 16), ('decay_half_life_min', 109.8)):
        if old.get('kinetic', {}).get(key, default) != new['kinetic'].get(key, default):
            raise ValueError(f'Backbone transfer physical mismatch: {key}')
    old_projection = {k: v for k, v in old.get('projection', {}).items()
                      if k not in ('device', 'n_splits')}
    new_projection = {k: v for k, v in new['projection'].items()
                      if k not in ('device', 'n_splits')}
    if old_projection != new_projection:
        raise ValueError('Backbone transfer projection/scaling mismatch.')
    weights = {k[len('backbone.'):]: v for k, v in saved['params'].items()
               if k.startswith('backbone.')}
    model.backbone.load_state_dict(weights, strict=True)


def initialize_rsi(model, saved, opt, geometry_hash):
    """Warm-start K-step RSI from the earlier one-step checkpoint.

    If A^T r adds one input channel, its new weights are zeroed while the old
    channels are copied exactly. Optimizer/scheduler state is intentionally fresh.
    """
    old, new = saved.get('contract', {}), contract(opt)
    if saved.get('geometry_hash') != geometry_hash:
        raise ValueError('RSI warm-start geometry mismatch.')
    for key in ('frame', 'network_g', 'kinetic', 'normalization', 'percentile',
                'image_shape_xyzt', 'value_representation', 'projection'):
        if old.get(key) != new.get(key):
            raise ValueError(f'RSI warm-start contract mismatch: {key}')
    old_world, new_world = dict(old.get('world', {})), dict(new.get('world', {}))
    old_world.pop('same_frame_update_steps', None)
    new_world.pop('same_frame_update_steps', None)
    if old_world != new_world:
        raise ValueError('RSI warm-start changes model/geometry settings beyond the trained unroll depth.')
    source = saved.get('params', {})
    target = model.state_dict()
    if set(source) != set(target):
        missing, extra = sorted(set(target)-set(source)), sorted(set(source)-set(target))
        raise ValueError(f'RSI warm-start state keys differ; missing={missing[:5]} extra={extra[:5]}')
    mapped = {}
    first_key = 'update.0.weight'
    for key, value in source.items():
        if value.shape == target[key].shape:
            mapped[key] = value
        elif key == first_key and value.ndim == 4 and value.shape[0] == target[key].shape[0] \
                and value.shape[2:] == target[key].shape[2:] and value.shape[1] < target[key].shape[1]:
            expanded = torch.zeros_like(target[key], device='cpu')
            expanded[:, :value.shape[1]] = value
            mapped[key] = expanded
        else:
            raise ValueError(f'RSI warm-start shape mismatch for {key}: {tuple(value.shape)} vs {tuple(target[key].shape)}')
    model.load_state_dict(mapped, strict=True)


def loader(dataset, device, training, persistent_workers=None):
    workers = int(dataset.ds.get('num_workers', 0))
    if persistent_workers is None:
        persistent_workers = workers > 0
    return DataLoader(dataset, batch_size=1, shuffle=training, num_workers=workers,
        pin_memory=device.type == 'cuda', collate_fn=single_subject,
        worker_init_fn=seed_worker, persistent_workers=bool(persistent_workers and workers > 0))


def build_projector(opt, metadata):
    geometries = {geometry_signature(g): g for g in configured_geometries(opt).values()}
    if any(m['geometry_hash'] not in geometries for m in metadata):
        raise ValueError('2D data and runtime projection geometry differ.')
    if opt['world'].get('variant') != 'world123':
        raise ValueError("This release supports only the full EvoPET model (world.variant: 'world123').")
    pool = {key: PETForwardProjector(g).to(opt.get('device', 'cuda:0')) for key, g in geometries.items()}
    return pool if opt['prepare'].get('sources') else next(iter(pool.values()))


def parameter_components(model, state, batch, opt):
    params, _ = model.physical(state)
    components = {}
    parameter_error = (params / model.upper - batch['parameters'] / model.upper).abs().mean(dim=1)
    if opt['kinetic'].get('parameter_region_balance', False):
        foreground = batch['parameters'].gt(0).any(dim=1)
        regions = [parameter_error[region].mean()
                   for region in (foreground, ~foreground) if region.any()]
        components['parameters'] = torch.stack(regions).mean()
    else:
        components['parameters'] = parameter_error.mean()
    total = float(opt['kinetic'].get('parameter_loss_weight', 1)) * components['parameters']
    logit_weight = float(opt['kinetic'].get('parameter_logit_weight', 0.0))
    if logit_weight > 0:
        labels = batch['parameters'] / model.upper
        # Share the tissue mask across channels, including genuine zero k3 labels.
        foreground = batch['parameters'].gt(0).any(dim=1)
        voxel_loss = F.binary_cross_entropy_with_logits(
            state[:, :5], labels, reduction='none').mean(dim=1)
        if opt['kinetic'].get('parameter_region_balance', False):
            logit_regions = [voxel_loss[region].mean()
                             for region in (foreground, ~foreground) if region.any()]
            components['parameter_logits'] = torch.stack(logit_regions).mean()
        else:
            components['parameter_logits'] = voxel_loss.mean()
        total = total + logit_weight * components['parameter_logits']
    if 'density' in batch:
        _, density = model.physical(state)
        foreground = batch['parameters'].gt(0).any(dim=1, keepdim=True)
        if foreground.any():
            components['density'] = (density-batch['density']).abs()[foreground].mean()
            total = total + float(opt['kinetic'].get('density_loss_weight', 0.1))*components['density']
    return total, components


def physics_weight(opt, iteration):
    warmup = int(opt['train'].get('parameter_warmup_iters', 0))
    ramp = int(opt['train'].get('physics_ramp_iters', 0))
    if warmup < 0 or ramp < 0:
        raise ValueError('Warmup and ramp iterations must be nonnegative.')
    if iteration is None:
        return 1.0
    if iteration <= warmup:
        return 0.0
    return min(1.0, (iteration - warmup) / ramp) if ramp else 1.0


def objective(model, result, batch, opt, projector, iteration=None):
    projector = sample_projector(projector, batch)
    state = result['state']
    total, components = parameter_components(model, state, batch, opt)
    prefix_weight = float(opt['world'].get('prefix_parameter_weight', 0.0))
    supervised_states = [result['prefix_states'][0]] + result.get('candidate_states', [])
    # Static kinetic labels supervise each observed prefix; future images never
    # enter estimation. Exclude the final state, already supervised above.
    if prefix_weight > 0 and len(supervised_states) > 1:
        prefixes = [parameter_components(model, s, batch, opt)[0]
                    for s in supervised_states if s is not state]
        components['prefix_parameters'] = torch.stack(prefixes).mean()
        total = total + prefix_weight * components['prefix_parameters']
    # z* is the last HCV-accepted RSI state. GT remains the optimization
    # target; this detached auxiliary only teaches the single-frame proposal
    # to start nearer the state that the trained RSI trajectory reaches.
    zstar_weight = float(opt.get('rsi', {}).get('zstar_aux_weight', 0.0))
    if model.training and zstar_weight > 0:
        z0 = result['prefix_states'][0]
        if opt.get('rsi', {}).get('outer', {}).get('enabled', False):
            # Cross-generation target generated by frozen M_(g-1), already
            # accepted by HCV and loaded as a constant tensor for this batch.
            zstar = batch.get('rsi_zstar')
            if zstar is not None and not batch.get('rsi_zstar_valid', False):
                zstar = None
        elif len(result['prefix_states']) > 1:
            # Optional within-trajectory auxiliary; distinct from the outer loop.
            zstar = result['state'].detach()
        else:
            zstar = None
        if zstar is not None:
            components['zstar_aux'] = F.smooth_l1_loss(z0, zstar.detach())
            total = total + zstar_weight * components['zstar_aux']
    strength = physics_weight(opt, iteration)
    if opt['train'].get('objective_mode') == 'parameter_only' or strength == 0:
        return total, components
    scale = batch['scale']
    render_kw = {'region': batch['region']} if getattr(model, 'uses_region_input', False) else {}
    prediction = model.render(state, batch['query_times'], **render_kw) / scale
    components['future'] = F.l1_loss(prediction, batch['target'])
    total = total + strength * float(opt['kinetic'].get('future_loss_weight', 1.0)) * components['future']
    edge_weight = float(opt['train'].get('loss', {}).get('gradient_weight', 0.0)) if model.causal else 0.0
    if edge_weight > 0:
        components['spatial_gradient'] = spatial_gradient_loss(prediction, batch['target'])
        total = total + strength * edge_weight * components['spatial_gradient']
    quality_loss, quality_parts = quality_auxiliary_losses(prediction, batch, opt, iteration)
    if quality_parts:
        components.update(quality_parts)
        total = total + strength * quality_loss
    trajectory_weight = float(opt.get('rsi', {}).get('trajectory_sequence_weight', 0.0))
    if model.causal and model.random_single_frame and trajectory_weight > 0 and len(supervised_states) > 1:
        # Final state already has the main sequence loss; also teach z0...z(K-1)
        # to explain the complete sequence. Average over states so K does not
        # silently multiply the objective scale.
        prefixes = [s for s in supervised_states if s is not state]
        query_chunk = model.query_chunk
        losses = []
        for prefix in prefixes:
            chunks = [model.render(prefix, batch['query_times'][i:i+query_chunk], **render_kw) / scale
                      for i in range(0, len(batch['query_times']), query_chunk)]
            losses.append(F.l1_loss(torch.cat(chunks), batch['target']))
        components['trajectory_sequence'] = torch.stack(losses).mean()
        total = total + strength * trajectory_weight * components['trajectory_sequence']
    observed = []
    # Observed-frame activity is regenerated from estimated kinetic parameters,
    # never copied from the input image. Held-out Poisson split B never enters training losses.
    for i, timing in enumerate(batch['observed_times']):
        if performance_options(opt).get('reuse_observed_prediction', False):
            # Single-frame datasets query all frames in chronological order.
            volume = prediction[int(batch['input_frame_index'])] * scale
        else:
            volume = model.render(state, timing[None], **render_kw)[0]
        observed.append(F.l1_loss(volume / scale, batch['target'][int(batch['input_frame_index'])]))
    components['observed'] = torch.stack(observed).mean()
    total = total + strength * float(opt['kinetic'].get('observed_loss_weight', 0.1)) * components['observed']
    if result['prior_sino_losses']:
        components['prior_sino'] = torch.stack(result['prior_sino_losses']).mean()
        total = total + strength * float(opt['world'].get('prior_sino_loss_weight', 0.05)) * components['prior_sino']
    return total, components


def predict_frames(model, state, times, chunk, region=None):
    if chunk < 1:
        raise ValueError('query_chunk must be positive.')
    render_kw = {'region': region} if getattr(model, 'uses_region_input', False) else {}
    return torch.cat([model.render(state, times[start:start+chunk], **render_kw)
                      for start in range(0, len(times), chunk)])


def error_metrics(pred, target):
    error = pred.astype(np.float64) - target.astype(np.float64)
    truth_l1 = float(np.abs(target).sum())
    truth_l2 = float(np.square(target.astype(np.float64)).sum())
    return {'mae': float(np.abs(error).mean()), 'rmse': float(np.sqrt(np.square(error).mean())),
            'relative_l1': float(np.abs(error).sum()/truth_l1) if truth_l1 else None,
            'nrmse_l2': float(np.sqrt(np.square(error).sum()/truth_l2)) if truth_l2 else None,
            'prediction_mean': float(np.mean(pred)), 'target_mean': float(np.mean(target)),
            'activity_ratio': float(np.sum(pred)/np.sum(target)) if np.sum(target) else None,
            **image_quality(pred, target)}


def summarize_rsi(statuses):
    if not statuses:
        return None
    attempts = sum(int(item['attempted_steps']) for item in statuses)
    accepted = sum(int(item['accepted_steps']) for item in statuses)
    trace_rows = [row for item in statuses for row in item.get('trace', [])
                  if 'candidate_score' in row]
    reasons = {}
    for item in statuses:
        reason = item['stop_reason']
        reasons[reason] = reasons.get(reason, 0) + 1
    return {'subjects_or_inputs': len(statuses), 'attempted_steps': attempts,
            'accepted_steps': accepted, 'acceptance_rate': accepted / attempts if attempts else None,
            'mean_previous_score': float(np.mean([r['previous_score'] for r in trace_rows])) if trace_rows else None,
            'mean_candidate_score': float(np.mean([r['candidate_score'] for r in trace_rows])) if trace_rows else None,
            'stop_reasons': reasons, 'mode': statuses[0]['mode'],
            'independent_observation': statuses[0]['independent_observation']}


@torch.no_grad()
def validate(model, data_loader, device, projector, chunk, full=False):
    started = time.monotonic()
    model.eval()
    records = []
    rsi_statuses = []
    dataset = data_loader.dataset
    if dataset.single_frame:
        frame_indices = dataset.opt['val'].get('input_frame_indices', list(range(len(dataset.times))))
        indices = validation_indices(dataset, full=full)
        for sample_index in indices:
            for frame_index in frame_indices:
                batch = batch_on_device(dataset.__getitem__(sample_index, int(frame_index)), device)
                result = model(batch, projector)
                if result.get('rsi') is not None:
                    rsi_statuses.append(result['rsi'])
                prediction = predict_frames(model, result['state'], batch['query_times'], chunk, batch.get('region'))
                normalized = prediction / batch['scale']
                pred = prediction.cpu().numpy()
                truth = (batch['target'] * batch['scale']).cpu().numpy()
                records.append({'input_frame_index': int(frame_index), 'region': batch.get('region', 'single'),
                    'normalized_mae': F.l1_loss(normalized, batch['target']).item(),
                    **error_metrics(pred, truth)})
        if not records:
            raise ValueError('Empty validation split.')
        model.train()
        metrics = {key: float(np.mean([r[key] for r in records]))
                   for key in records[0] if key not in ('input_frame_index', 'region')}
        metrics['input_frame_indices'] = sorted(set(r['input_frame_index'] for r in records))
        metrics['per_input_frame'] = {
            str(frame + 1): {
                key: float(np.mean([r[key] for r in records if r['input_frame_index'] == frame]))
                for key in records[0] if key not in ('input_frame_index', 'region')}
            for frame in metrics['input_frame_indices']}
        metrics['per_region'] = {
            region: {key: float(np.mean([r[key] for r in records if r['region'] == region]))
                     for key in records[0] if key not in ('input_frame_index', 'region')}
            for region in sorted({r['region'] for r in records})}
        rsi_summary = summarize_rsi(rsi_statuses)
        if rsi_summary is not None:
            metrics['rsi_verifier'] = rsi_summary
        if dataset.opt['val'].get('slices_per_subject') is not None:
            metrics['validation_scope'] = 'full' if full else 'fixed_subject_subset'
            metrics['validation_slices'] = len(indices)
            metrics['validation_seconds'] = time.monotonic() - started
        return metrics
    for cpu_batch in data_loader:
        batch = batch_on_device(cpu_batch, device)
        result = model(batch, projector)
        if data_loader.dataset.opt['train'].get('objective_mode') == 'parameter_only':
            params, _ = model.physical(result['state'])
            error = (params / model.upper - batch['parameters'] / model.upper).abs().mean(dim=1)
            mask = batch['parameters'].gt(0).any(dim=1)
            records.append({'parameter_l1_foreground': error[mask].mean().item() if mask.any() else None,
                            'parameter_l1_background': error[~mask].mean().item() if (~mask).any() else None})
            continue
        prediction = predict_frames(model, result['state'], batch['query_times'], chunk, batch.get('region'))
        normalized = prediction / batch['scale']
        pred = prediction.cpu().numpy()
        truth = (batch['target'] * batch['scale']).cpu().numpy()
        records.append({'normalized_mae': F.l1_loss(normalized, batch['target']).item(),
                        **error_metrics(pred, truth)})
    if not records:
        raise ValueError('Empty validation split.')
    model.train()
    return {key: float(np.mean([r[key] for r in records if r[key] is not None]))
            for key in records[0] if any(r[key] is not None for r in records)}


@torch.no_grad()
def refresh_outer_zstar_bank(model, opt, device, projector, logger, iteration, teacher_checkpoint=None):
    """Refresh the single on-disk z* bank from the current frozen model snapshot.

    The model is switched to eval mode for the complete bank pass, so every
    subject's target comes from the same generation. Per-subject files are
    atomically replaced; a manifest is published only after the whole pass
    succeeds. If interrupted, resume from the boundary checkpoint and rerun.
    """
    started = time.monotonic()
    outer = opt.get('rsi', {}).get('outer', {})
    root_value = outer.get('zstar_root')
    if not root_value:
        raise ValueError('Automatic RSI outer refresh requires rsi.outer.zstar_root.')
    root = Path(root_value)
    manifest_path = root / '_generation_manifest.json'
    split = opt['datasets']['train'].get('split', 'train')
    seed = int(outer.get('generation_seed', opt.get('manual_seed', 0)))
    frame_index = int(outer.get('input_frame_index', -1))
    dataset = PETVolumeDataset(opt, 'train', training=False,
                               require_target=False, require_parameters=False)
    if frame_index >= len(dataset.times):
        raise ValueError('rsi.outer.input_frame_index is outside the configured sequence.')
    data_signature = dataset_signature(dataset)
    subset_mode = outer.get('slices_per_subject') is not None
    selected_indices = outer_indices(dataset, opt, iteration)
    generation = int(outer.get('initial_generation', 1)) + int(iteration) // int(outer['generation_interval'])
    was_training = model.training
    restore = None
    teacher_iteration = int(iteration)
    if teacher_checkpoint is not None:
        teacher = torch.load(teacher_checkpoint, map_location='cpu', weights_only=True)
        check_saved(teacher, opt, geometry_contract(opt))
        teacher_iteration = int(teacher['iteration'])
        restore = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(teacher['params'], strict=True)
    model.eval()
    teacher_hash = model_fingerprint(model) if subset_mode else None
    model_contract = contract(opt)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path.unlink(missing_ok=True)
    logger.info('RSI outer generation %s: refreshing z* bank at iteration %s (%s/%s training slices).',
                generation, iteration, len(selected_indices), len(dataset))
    completed = 0
    generated, reused, accepted_samples = 0, 0, 0
    active_experiences = {}
    region_counts = {}
    try:
        for index in selected_indices:
            rng = random.Random(seed + index * 1000003)
            frame = frame_index if frame_index >= 0 else rng.randrange(len(dataset.times))
            destination = root / dataset.bank_paths[index]
            identity = experience_identity(opt, model_contract, teacher_hash, dataset, index, frame) if subset_mode else None
            expected_shape = (1, 6, opt['prepare']['image_shape_xyzt'][1], opt['prepare']['image_shape_xyzt'][0])
            meta = (reusable_experience(destination, identity, expected_shape)
                    if subset_mode and outer.get('reuse_matching', True) else None)
            if meta is not None:
                reused += 1
            else:
                batch = batch_on_device(dataset.__getitem__(index, frame), device)
                result = model(batch, projector)
                zstar = result['state'].detach().float().cpu().contiguous()
                destination.mkdir(parents=True, exist_ok=True)
                # Remove the old completion record before overwriting its tensor.
                (destination/'metadata.json').unlink(missing_ok=True)
                atomic_torch_save(zstar, destination / 'zstar.pt')
                meta = {
                    'sample': dataset.sample_keys[index],
                    'generation': generation,
                    'source_model_iteration': teacher_iteration,
                    'input_protocol': model_contract['normalization'],
                    'input_frame_index_zero_based': int(frame),
                    'state_shape_bcyx': list(zstar.shape),
                    'state_representation': 'six kinetic/density logits [1,6,Y,X]',
                    'hcv': result.get('rsi'),
                    'target_semantics': 'final state after HCV-accepted RSI updates; may equal z0 if none accepted',
                }
                if subset_mode:
                    meta.update(experience_identity=identity, teacher_sha256=teacher_hash)
                atomic_json(destination / 'metadata.json', meta)
                generated += 1
                del result, batch, zstar
            if subset_mode:
                active_experiences[dataset.sample_keys[index]] = identity
            region = dataset.metadata[index].get('region', 'single')
            region_counts[region] = region_counts.get(region, 0) + 1
            rsi_status = meta.get('hcv') or {}
            accepted_samples += int(rsi_status.get('accepted_steps', 0) > 0)
            completed += 1
            if completed == 1 or completed % (100 if subset_mode else 10) == 0 or completed == len(selected_indices):
                logger.info('RSI outer generation %s: %s/%s samples; latest accepted=%s stopped=%s',
                    generation, completed, len(selected_indices), rsi_status.get('accepted_steps'),
                    rsi_status.get('stop_reason'))
        atomic_json(manifest_path, {
            'status': 'complete',
            'generation': generation,
            'source_model_iteration': teacher_iteration,
            'refresh_iteration': int(iteration),
            'dataset_signature': data_signature, 'outer_settings': outer_settings(opt),
            'sample_count': completed,
            'contract': contract(opt),
            'experiment_name': opt['name'],
            'seed': seed,
            'input_frame_index': frame_index,
            **({'active_experiences': active_experiences, 'teacher_sha256': teacher_hash,
                'verifier_settings': opt['rsi']['verifier'], 'performance_settings': opt.get('performance', {}),
                'dataset_count': len(dataset), 'generated_count': generated, 'reused_count': reused,
                'accepted_sample_count': accepted_samples, 'per_region_selected': region_counts}
               if subset_mode else {}),
        })
        if subset_mode:
            logger.info('RSI subset: generated=%s reused=%s valid_zstar=%s/%s per_region=%s',
                        generated, reused, accepted_samples, completed, region_counts)
        logger.info('RSI outer generation %s: z* bank refresh complete at %s; bank_seconds=%.2f.',
                    generation, root, time.monotonic()-started)
    finally:
        if restore is not None:
            model.load_state_dict(restore, strict=True)
        if was_training:
            model.train()


def outer_bank_ready_for_iteration(opt, iteration, dataset=None, teacher_iteration=None):
    """Return whether a boundary bank already matches the resumed checkpoint."""
    root = opt.get('rsi', {}).get('outer', {}).get('zstar_root')
    if not root:
        return False
    manifest = Path(root) / '_generation_manifest.json'
    try:
        record = json.loads(manifest.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return False
    if dataset is None:
        dataset = PETVolumeDataset(opt, 'train', training=False, require_target=False, require_parameters=False)
    indices = outer_indices(dataset, opt, iteration)
    subset_mode = opt['rsi']['outer'].get('slices_per_subject') is not None
    if subset_mode:
        if (record.get('verifier_settings') != opt['rsi']['verifier']
                or record.get('performance_settings') != opt.get('performance', {})):
            return False
        active = record.get('active_experiences', {})
        if set(active) != {dataset.sample_keys[i] for i in indices}:
            return False
        # Missing/stale selected entries force regeneration; unselected old files do not count.
        for i in indices:
            destination = Path(root)/dataset.bank_paths[i]
            shape = (1, 6, opt['prepare']['image_shape_xyzt'][1], opt['prepare']['image_shape_xyzt'][0])
            if reusable_experience(destination, active[dataset.sample_keys[i]], shape) is None:
                return False
    return (record.get('status') == 'complete'
            and record.get('experiment_name') == opt['name']
            and record.get('contract') == contract(opt)
            and record.get('outer_settings') == outer_settings(opt)
            and record.get('dataset_signature') == dataset_signature(dataset)
            and record.get('sample_count') == len(indices)
            and (teacher_iteration is None or record.get('source_model_iteration') == int(teacher_iteration))
            and int(record.get('refresh_iteration', -1)) == int(iteration))


def train_main():
    _, opt, device = options_from_cli(True)
    opt['device'] = str(device)
    if opt['train'].get('amp', False):
        raise ValueError('Initial physics implementation uses float32 projection/float64 kinetics; set amp: false.')
    seed_all(int(opt.get('manual_seed', 0)))
    perf = performance_options(opt)
    if device.type == 'cuda' and perf.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True
    folder = Path(opt['path'].get('experiments_root', ROOT / 'experiments_world')) / opt['name']
    logger = setup_logger(folder, 'train')
    dataset = PETVolumeDataset(opt, 'train', training=True)
    parameter_only = opt['train'].get('objective_mode') == 'parameter_only'
    valset = None if parameter_only else PETVolumeDataset(opt, 'val')
    metadata = dataset.metadata + ([] if valset is None else valset.metadata)
    geometry_hash = geometry_contract(opt)
    projector = build_projector(opt, metadata)
    logger.info('Runtime: torch=%s CUDA=%s model_device=%s GPU=%s',
        torch.__version__, torch.version.cuda, device,
        torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU')
    logger.info('Projection: matched 2D sparse chord-length P/P^T, device=%s', device)
    outer_cfg = opt.get('rsi', {}).get('outer', {})
    outer_enabled = bool(outer_cfg.get('enabled', False))
    outer_interval = int(outer_cfg.get('generation_interval', 0)) if outer_enabled else 0
    if outer_enabled and outer_interval < 1:
        raise ValueError('Enabled RSI outer training requires rsi.outer.generation_interval >= 1.')
    if outer_enabled and not outer_cfg.get('zstar_root'):
        raise ValueError('Enabled RSI outer training requires rsi.outer.zstar_root.')
    if outer_enabled and outer_cfg.get('teacher_source', 'current') not in ('current', 'validation_best'):
        raise ValueError('outer.teacher_source must be current or validation_best.')
    if outer_enabled and outer_cfg.get('teacher_source') == 'validation_best' and parameter_only:
        raise ValueError('validation_best teacher requires image validation.')
    # At each generation boundary, restart loader workers so queued batches
    # cannot carry z* tensors from the previous bank generation.
    train_loader = loader(dataset, device, True,
                          persistent_workers=not (outer_enabled and outer_interval > 0))
    val_loader = None if valset is None else loader(valset, device, False)
    val_protocol = None if valset is None else validation_protocol(valset)
    if val_protocol is not None:
        logger.info('Validation: %s/%s slices, %s input frames per slice.',
                    len(val_protocol['sample_keys']), len(valset), len(val_protocol['input_frame_indices']))
    model = PETWorldModel(opt).to(device)
    logger.info('Backbone implementation: %s.%s', type(model.backbone.network).__module__,
                type(model.backbone.network).__name__)
    optim_cfg = opt['train']['optim_g']
    optimizer = torch.optim.Adam(model.parameters(), lr=float(optim_cfg['lr']),
        betas=tuple(optim_cfg.get('betas', [0.9, 0.999])), weight_decay=float(optim_cfg.get('weight_decay', 0)))
    iterations = int(opt['train']['total_iter'])
    if iterations < 1:
        raise ValueError('total_iter must be positive.')
    if opt['train'].get('scheduler', 'cosine') == 'constant':
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations,
                                            eta_min=float(opt['train'].get('eta_min', 1e-6)))
    step, epoch, best = 0, 0, float('inf')
    best_iteration = None
    states_dir = folder / 'training_states'
    resume = select_resume(opt, states_dir)
    missing_best = False
    resume_best_iteration = None
    extending = False
    if opt['path'].get('resume_extension') and not resume:
        raise ValueError('resume_extension requires a source training state.')
    if not resume and any((folder / 'models').glob('*.pth')):
        raise FileExistsError('Models already exist; select a resume state or a new experiment name.')
    if opt['path'].get('pretrain_backbone') and opt['path'].get('pretrain_network_g'):
        raise ValueError('Select either pretrain_backbone or pretrain_network_g, not both.')
    if sum(bool(opt['path'].get(key)) for key in ('pretrain_backbone', 'pretrain_network_g', 'pretrain_rsi')) > 1:
        raise ValueError('Select only one pretraining source.')
    if resume:
        saved = torch.load(resume, map_location='cpu', weights_only=False)
        check_saved(saved, opt, geometry_hash)
        extending = check_resume_settings(saved, opt, resume, folder)
        if saved.get('selection_metric') != opt['val'].get('selection_metric', 'normalized_mae'):
            raise ValueError('Resume selection metric differs.')
        if (saved.get('validation_protocol') is not None and saved['validation_protocol'] != val_protocol
                or saved.get('validation_protocol') is None and opt['val'].get('slices_per_subject') is not None):
            raise ValueError('Resume validation sample/frame protocol differs; use a new experiment '
                             'with pretrain_network_g to retain weights and re-evaluate best.')
        step, epoch, best = saved['iteration'], saved['epoch'], saved['best']
        best_iteration = saved.get('best_iteration')
        resume_best_iteration = best_iteration
        if best_iteration is not None or (opt['path'].get('allow_missing_best_on_resume')
                                         and outer_cfg.get('teacher_source') == 'validation_best'):
            best_record = restore_best_checkpoint(saved, resume, folder, opt, geometry_hash)
            missing_best = best_record is None
            if best_record is not None and best_record['iteration'] != best_iteration:
                # The score in the state belongs to a different set of weights.
                model.load_state_dict(best_record['params'], strict=True)
                metrics = validate(model, val_loader, device, projector, int(opt['val'].get('query_chunk', 2)))
                best, best_iteration = selection_score(metrics, opt), best_record['iteration']
                logger.info('Validated net_g_best.pth at iteration %s on resume: %s', best_iteration, metrics)
            del best_record
        model.load_state_dict(saved['params'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler = restore_scheduler(optimizer, scheduler, saved, opt, extending)
        torch.set_rng_state(saved['torch_rng'])
        np.random.set_state(saved['numpy_rng'])
        random.setstate(saved['python_rng'])
        if device.type == 'cuda' and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        logger.info('Resumed %s at iteration %s; resumes at next loader traversal.', resume, step)
        if opt['path'].get('resume_extension'):
            logger.info('Extended training to %s: preserving Adam state; holding restored LR=%s. '
                        'Full training bank; validation-best teacher iteration=%s.',
                        iterations, scheduler.get_last_lr(), best_iteration)
    elif opt['path'].get('pretrain_backbone'):
        saved = torch.load(opt['path']['pretrain_backbone'], map_location='cpu', weights_only=True)
        initialize_backbone(model, saved, opt, geometry_hash)
        logger.info('Transferred image backbone from %s; fresh auxiliary branches and optimizer. '
                    'Random-single-frame experiments initialize from the sampled input frame.',
                    opt['path']['pretrain_backbone'])
    elif opt['path'].get('pretrain_network_g'):
        saved = torch.load(opt['path']['pretrain_network_g'], map_location='cpu', weights_only=True)
        check_saved(saved, opt, geometry_hash)
        model.load_state_dict(saved[opt['path'].get('param_key_g', 'params')], strict=True)
    elif opt['path'].get('pretrain_rsi'):
        saved = torch.load(opt['path']['pretrain_rsi'], map_location='cpu', weights_only=True)
        initialize_rsi(model, saved, opt, geometry_hash)
        logger.info('Warm-started recursive RSI from %s; optimizer/scheduler start fresh.',
                    opt['path']['pretrain_rsi'])
    elif (folder / 'models' / 'net_g_latest.pth').exists():
        raise FileExistsError('Model exists without a selected resume state; choose a new experiment name.')
    save_options(folder, opt)
    if val_protocol is not None:
        atomic_json(folder/'validation_subset.json', val_protocol)
    logger.info('Full-RSI performance settings: %s', perf)
    logger.info('variant=%s K=%s device=%s train=%s val=%s parameters=%s', model.variant,
        opt['frame']['known_frames'], device, len(dataset),
        0 if valset is None else len(valset), sum(p.numel() for p in model.parameters()))

    def network_record():
        return {'params': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'contract': contract(opt), 'geometry_hash': geometry_hash, 'iteration': step}

    def save_checkpoint():
        record = network_record()
        atomic_torch_save(record, folder / 'models' / f'net_g_{step}.pth')
        atomic_torch_save(record, folder / 'models' / 'net_g_latest.pth')
        state = dict(record, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
            epoch=epoch, best=best, best_iteration=best_iteration, train_options=opt['train'], torch_rng=torch.get_rng_state(),
            scheduler_policy=('keep_current' if (opt['path'].get('resume_extension') or {}).get('lr_policy') == 'keep_current' else 'configured'),
            outer_settings=outer_settings(opt), selection_metric=opt['val'].get('selection_metric', 'normalized_mae'),
            validation_protocol=val_protocol,
            numpy_rng=np.random.get_state(), python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None)
        atomic_torch_save(state, states_dir / f'{step}.state')

    def ensure_bank(boundary, generation_best):
        # Persist the chosen teacher ID, so interrupted refresh and older-state
        # resume reproduce the same generation even when net_g_best has changed.
        marker = folder/'models'/f'generation_{boundary}.json'
        if boundary == step:
            teacher_step = generation_best if outer_cfg.get('teacher_source') == 'validation_best' else boundary
        else:
            generation_record = json.loads(marker.read_text(encoding='utf-8'))
            if generation_record['contract'] != contract(opt):
                raise ValueError('Generation teacher contract mismatch.')
            teacher_step = generation_record['teacher_iteration']
        if teacher_step is None:
            raise ValueError('No validated teacher checkpoint is available.')
        original_teacher = teacher_step
        ready = outer_bank_ready_for_iteration(opt, boundary, dataset, teacher_step)
        teacher_path = folder/'models'/f'net_g_{teacher_step}.pth'
        if (opt['path'].get('allow_missing_best_on_resume') and outer_cfg.get('teacher_source') == 'validation_best'):
            if not ready and teacher_step != best_iteration and not teacher_path.is_file():
                logger.warning('Generation %s teacher %s is missing; using validated iteration %s.',
                               boundary, teacher_step, best_iteration)
                teacher_step = best_iteration
                ready = outer_bank_ready_for_iteration(opt, boundary, dataset, teacher_step)
            if teacher_step == best_iteration:
                teacher_path = folder/'models/net_g_best.pth'
        if boundary == step or teacher_step != original_teacher:
            atomic_json(marker, {'teacher_iteration': teacher_step, 'contract': contract(opt)})
        if not ready:
            refresh_outer_zstar_bank(model, opt, device, projector, logger, boundary, teacher_path)
        activate_outer_subset(dataset, opt)

    started = time.monotonic()
    model.train()
    if extending:
        # Publish the new schedule/state before the long full-bank refresh.
        # Restarting the same command can now recover this boundary locally.
        save_checkpoint()
    if missing_best:
        metrics = validate(model, val_loader, device, projector, int(opt['val'].get('query_chunk', 2)))
        best, best_iteration = selection_score(metrics, opt), step
        record = network_record()
        atomic_torch_save(record, folder/'models'/f'net_g_{step}.pth')
        atomic_torch_save(record, folder/'models/net_g_best.pth')
        logger.warning('Best checkpoint %s unavailable. Validated resumed model at %s as the new baseline: %s',
                       resume_best_iteration, step, metrics)
    if not resume:
        if not parameter_only and (opt['val'].get('validate_initial', False) or outer_cfg.get('teacher_source') == 'validation_best'):
            metrics = validate(model, val_loader, device, projector, int(opt['val'].get('query_chunk', 2)))
            best = selection_score(metrics, opt)
            best_iteration = step
            logger.info('Initial model validation BEFORE optimizer updates: %s', metrics)
            atomic_json(folder/'validation_initial.json', {'iteration': 0, **metrics})
            atomic_torch_save(network_record(), folder/'models/net_g_best.pth')
        save_checkpoint()
    warm_bootstrap = bool(outer_cfg.get('bootstrap_from_pretrain', False) and
                          (opt['path'].get('pretrain_rsi') or opt['path'].get('pretrain_network_g')))
    dataset.outer_active = outer_enabled and (warm_bootstrap or step >= outer_interval)
    if dataset.outer_active and step < iterations:
        # An intact bank can still serve this generation after its teacher file was removed.
        generation_best = resume_best_iteration if missing_best and resume_best_iteration is not None else best_iteration
        ensure_bank((step // outer_interval) * outer_interval, generation_best)
    while step < iterations:
        epoch += 1
        for cpu_batch in train_loader:
            if step >= iterations:
                break
            profile_step = bool(perf.get('log_step_timing', False) and
                                (step == 0 or (step+1) % int(opt['logger']['print_freq']) == 0))
            if profile_step and device.type == 'cuda':
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            step_started = time.monotonic()
            batch = batch_on_device(cpu_batch, device)
            optimizer.zero_grad(set_to_none=True)
            result = model(batch, projector)
            loss, components = objective(model, result, batch, opt, projector, iteration=step+1)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss at iteration {step+1}.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt['train'].get('grad_clip', 1)),
                                          error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            if step == 1 or step % int(opt['logger']['print_freq']) == 0:
                if profile_step:
                    if device.type == 'cuda':
                        torch.cuda.synchronize(device)
                    logger.info('step_compute_seconds=%.4f peak_allocated_GiB=%.3f '
                                '(includes transfer/forward/loss/backward/optimizer; excludes loader/validation/bank)',
                                time.monotonic()-step_started,
                                torch.cuda.max_memory_allocated(device)/2**30 if device.type == 'cuda' else 0.)
                logger.info('iter=%s/%s loss=%.6f lr=%.3g elapsed=%.1fs components=%s', step, iterations,
                    loss.item(), scheduler.get_last_lr()[0], time.monotonic()-started,
                    {k: round(v.item(), 6) for k, v in components.items()})
                logger.info('physics_weight=%.4f', physics_weight(opt, step))
                if result.get('rsi') is not None:
                    rsi_status = result['rsi']
                    logger.info('training_rsi_hcv mode=%s active=%s attempted=%s accepted=%s stop=%s',
                        rsi_status['mode'], rsi_status['active'], rsi_status['attempted_steps'],
                        rsi_status['accepted_steps'], rsi_status['stop_reason'])
                if opt['logger'].get('parameter_diagnostics', False):
                    with torch.no_grad():
                        branch_grads = {}
                        for name in ('backbone', 'sino_encoder', 'attention', 'sino_head', 'residual_encoder', 'update'):
                            module = getattr(model, name, None)
                            if module is not None:
                                grads = [p.grad.detach().float().square().sum()
                                         for p in module.parameters() if p.grad is not None]
                                branch_grads[name] = torch.stack(grads).sum().sqrt().item() if grads else None
                        logger.info('branch_gradient_norms_after_clip=%s', branch_grads)
                        mask = batch['parameters'].gt(0).any(dim=1)
                        params, _ = model.physical(result['state'])
                        error = ((params-batch['parameters'])/model.upper).abs().mean(1)
                        logger.info('normalized_parameter_L1 foreground=%s background=%s',
                            error[mask].mean().item() if mask.any() else None,
                            error[~mask].mean().item() if (~mask).any() else None)
                        if mask.any():
                            logits = result['state'][:, :5].permute(1, 0, 2, 3)[:, mask]
                            fractions = logits.sigmoid()
                            logger.info('parameter_diagnostics channels=K1,k2,k3,k4,Vb '
                                'foreground_mean=%s logit_mean=%s fraction_below_minus15=%s',
                                (fractions.mean(1) * model.upper.flatten()).tolist(),
                                logits.mean(1).tolist(), (logits < -15).float().mean(1).tolist())
            # Avoid retaining prefix graphs and full raw Sino volumes through validation.
            del result, loss, components, batch
            if not parameter_only and (step % int(opt['val']['val_freq']) == 0 or step == iterations
                    or (outer_enabled and step % outer_interval == 0 and outer_cfg.get('teacher_source') == 'validation_best')):
                metrics = validate(model, val_loader, device, projector, int(opt['val'].get('query_chunk', 2)))
                logger.info('validation iter=%s %s', step, metrics)
                atomic_json(folder / 'validation_latest.json', {'iteration': step, **metrics})
                score = selection_score(metrics, opt)
                if score < best:
                    best = score
                    best_iteration = step
                    record = network_record()
                    atomic_torch_save(record, folder / 'models' / 'net_g_best.pth')
                    atomic_torch_save(record, folder / 'models' / f'net_g_{step}.pth')
            full_freq = int(opt['val'].get('full_val_freq', 0))
            if (not parameter_only and opt['val'].get('slices_per_subject') is not None
                    and ((full_freq > 0 and step % full_freq == 0)
                         or (step == iterations and opt['val'].get('full_at_end', False)))):
                full_metrics = validate(model, val_loader, device, projector,
                                        int(opt['val'].get('query_chunk', 2)), full=True)
                logger.info('full_validation iter=%s %s', step, full_metrics)
                atomic_json(folder/f'validation_full_{step}.json', {'iteration': step, **full_metrics})
                # Full audit metrics never compete against subset scores for best.
            if step % int(opt['logger']['save_checkpoint_freq']) == 0 or step == iterations:
                save_checkpoint()
            if (outer_enabled and step < iterations and step % outer_interval == 0):
                # Save a recoverable optimizer boundary, then refresh z* with
                # the selected teacher before the next generation.
                if step % int(opt['logger']['save_checkpoint_freq']) != 0:
                    save_checkpoint()
                ensure_bank(step, best_iteration)
                model.train()
                dataset.outer_active = True
                # Discard any prefetched old-generation samples and begin a
                # fresh loader traversal with the newly written z* bank.
                break
    logger.info('Training finished: %s', folder / 'models')


@torch.no_grad()
def test_main():
    args, opt, device = options_from_cli(False)
    opt['device'] = str(device)
    seed_all(int(opt.get('manual_seed', 0)))
    dataset = PETVolumeDataset(opt, 'test', require_target=not args.without_targets,
                               enable_verifier=True)
    checkpoint_path = args.checkpoint or opt['path'].get('pretrain_network_g')
    if not checkpoint_path:
        checkpoint_path = Path(opt['path']['experiments_root']) / opt['name'] / 'models' / 'net_g_best.pth'
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    check_saved(saved, opt, geometry_contract(opt))
    model = PETWorldModel(opt).to(device)
    model.load_state_dict(saved[opt['path'].get('param_key_g', 'params')], strict=True)
    if args.inference_same_frame_update_steps is not None:
        if args.inference_same_frame_update_steps < 0:
            raise ValueError('--inference-same-frame-update-steps must be nonnegative.')
        model.same_frame_update_steps = args.inference_same_frame_update_steps
    model.eval()
    projector = build_projector(opt, dataset.metadata)
    root = Path(opt['path'].get('results_root', ROOT / 'results_world')) / opt['name']
    logger = setup_logger(root, 'test')
    if args.inference_same_frame_update_steps is not None:
        logger.info('Inference-only same_frame_update_steps override: %s (checkpoint contract remains unchanged)',
                    model.same_frame_update_steps)
    save_options(root, opt)
    records = []
    records_by_pair = {}
    reused = 0
    inferred = 0
    if dataset.single_frame:
        frame_indices = [int(f) for f in opt.get('test', {}).get('input_frame_indices', list(range(len(dataset.times))))]
        cfg_save_frames = opt.get('test', {}).get('save_frames_1based')
        if cfg_save_frames is None:
            save_frames_1based = [f + 1 for f in frame_indices]
        else:
            save_frames_1based = sorted({int(f) for f in cfg_save_frames})
            if any(not 1 <= f <= len(dataset.times) for f in save_frames_1based):
                raise ValueError(f'test.save_frames_1based must be in [1, {len(dataset.times)}].')
        save_frames_set = set(save_frames_1based)
        reuse_existing = bool(opt.get('test', {}).get('reuse_existing', True))
        roi_acc = (None if args.without_targets
                   else FamilyROIAccumulator(opt, frame_indices, split=dataset.split))
        total_pairs = len(dataset) * len(frame_indices)
        logger.info('Test settings: samples=%s frames=%s save_frames_1based=%s reuse_existing=%s',
                    len(dataset), len(frame_indices), save_frames_1based, reuse_existing)
        for sample_index in range(len(dataset)):
            sample_meta = dataset.metadata[sample_index]
            family_id = str(sample_meta.get('source_subject') or '')
            for frame_index in frame_indices:
                cpu_batch = dataset.__getitem__(sample_index, int(frame_index))
                out = root / cpu_batch['sample_name'] / f"input_frame_{int(frame_index) + 1:02d}"
                pred_file = out / 'pet_pred.pt'
                meta_file = out / 'metadata.json'
                if reuse_existing and not args.without_targets and pred_file.is_file() and meta_file.is_file():
                    loaded = torch.load(pred_file, map_location='cpu', weights_only=True)
                    if not torch.is_tensor(loaded) or loaded.ndim != 3:
                        raise ValueError(f'Invalid saved prediction tensor at {pred_file}.')
                    pred_xyt = loaded.detach().cpu().numpy().astype(np.float32, copy=False)
                    if not np.isfinite(pred_xyt).all() or float(pred_xyt.min()) < 0:
                        raise ValueError(f'Nonfinite or negative saved prediction at {pred_file}.')
                    pred = pred_xyt.transpose(2, 1, 0)[:, None]
                    target = (cpu_batch['target'] * cpu_batch['scale']).numpy()
                    target_xyt = target[:, 0].transpose(2, 1, 0)
                    row = {'sample': cpu_batch['sample_name'], 'region': cpu_batch.get('region', 'single'),
                           'input_frame_1based': int(frame_index) + 1,
                           **error_metrics(pred, target)}
                    records.append(row)
                    records_by_pair[(sample_index, int(frame_index))] = row
                    roi_acc.add(sample_index, cpu_batch['sample_name'], cpu_batch.get('region', 'single'),
                                family_id, int(frame_index), pred_xyt, target_xyt)
                    reused += 1
                    done = reused + inferred
                    if done == 1 or done % 100 == 0 or done == total_pairs:
                        logger.info('Progress %s/%s (reused=%s inferred=%s) latest=%s frame=%s',
                                    done, total_pairs, reused, inferred, cpu_batch['sample_name'], int(frame_index) + 1)
                    continue

                batch = batch_on_device(cpu_batch, device)
                result = model(batch, projector)
                state = result['state']
                future = predict_frames(model, state, batch['query_times'], int(opt['val'].get('query_chunk', 2)), batch.get('region'))
                volume = future
                pred = future.cpu().numpy()
                pred_xyt = pred[:, 0].transpose(2, 1, 0)
                should_save = (int(frame_index) + 1) in save_frames_set
                full_metrics = None
                if not args.without_targets:
                    target = (batch['target'] * batch['scale']).cpu().numpy()
                    target_xyt = target[:, 0].transpose(2, 1, 0)
                    full_metrics = error_metrics(pred, target)
                    row = {'sample': batch['sample_name'], 'region': batch.get('region', 'single'),
                           'input_frame_1based': int(frame_index) + 1,
                           **full_metrics}
                    records.append(row)
                    records_by_pair[(sample_index, int(frame_index))] = row
                    roi_acc.add(sample_index, batch['sample_name'], batch.get('region', 'single'),
                                family_id, int(frame_index), pred_xyt, target_xyt)
                if should_save:
                    observed = predict_frames(model, state, batch['observed_times'], 1, batch.get('region'))
                    params, density = model.physical(state)
                    out.mkdir(parents=True, exist_ok=True)
                    atomic_torch_save(volume[:, 0].permute(2, 1, 0).cpu().contiguous(), out / 'pet_pred.pt')
                    atomic_torch_save(observed[:, 0].permute(2, 1, 0).cpu().contiguous(), out / 'observed_regenerated.pt')
                    atomic_torch_save(params[0].permute(2, 1, 0).cpu().contiguous(), out / 'pred_k_map.pt')
                    atomic_torch_save(density[0, 0].T.cpu().contiguous(), out / 'pred_density.pt')
                    if opt.get('test', {}).get('save_npy', False):
                        np.save(out / 'pet_pred_xyt.npy', volume[:, 0].permute(2, 1, 0).cpu().numpy(), allow_pickle=False)
                    record = {'sample': batch['sample_name'], 'region': batch.get('region', 'single'), 'variant': model.variant,
                        'known_frames': 1,
                        'input_frame_index': batch.get('input_frame_index'),
                        'shape_xyt': list(volume[:, 0].permute(2, 1, 0).shape),
                        'frame_durations': opt['frame']['durations'], 'value_representation': 'as_stored',
                        'known_frames_copied': False,
                        'consistency_uses_regenerated_observations': True,
                        'parameter_axes': 'XYC', 'parameter_channels': ['K1', 'k2', 'k3', 'k4', 'Vb'],
                        'rate_units': 'per_minute', 'density_axes': 'XY',
                        'checkpoint': str(Path(checkpoint_path).resolve()), 'geometry_hash': batch['geometry_hash'],
                        'prior_sino_losses': [v.item() for v in result['prior_sino_losses']],
                        'future_observation_updates': 0,
                        'same_frame_residual_updates': int((result.get('rsi') or {}).get('accepted_steps', 0)),
                        'same_frame_update_limit': model.same_frame_update_steps}
                    if result.get('rsi') is not None:
                        record['rsi'] = result['rsi']
                    if result['prefix_states']:
                        traces = torch.stack([model.physical(s)[0] for s in result['prefix_states']])
                        atomic_torch_save(traces[:, 0].permute(3, 2, 0, 1).cpu().contiguous(), out / 'observed_prefix_k_maps.pt')
                        record['prefix_parameter_axes'] = 'XYKC'
                    if not args.without_targets:
                        record['metrics_full_sequence'] = full_metrics
                        record['per_frame'] = [{'frame_1based': 1 + i, **error_metrics(pred[i:i+1], target[i:i+1])}
                                               for i in range(len(pred))]
                        record['quality_protocol'] = 'single_input_full_sequence_prediction'
                    atomic_json(out / 'metadata.json', record)
                inferred += 1
                done = reused + inferred
                if done == 1 or done % 100 == 0 or done == total_pairs:
                    logger.info('Progress %s/%s (reused=%s inferred=%s) Exported %s input_frame=%s metrics=%s',
                                done, total_pairs, reused, inferred, batch['sample_name'],
                                int(frame_index) + 1, full_metrics)
        if records:
            medical = roi_acc.finalize(records_by_pair) if roi_acc is not None else None
            if medical is None and not args.without_targets:
                logger.warning('ROI label maps (roi.pt) were not found; skipped ROI TAC/AUC medical metrics.')
            write_csv_atomic(root / 'metrics.csv', records)
            summary_payload = build_summary(records, frame_indices, medical, save_frames_1based, reused, inferred)
            write_per_input_frame_csv(root / 'metrics_by_input_frame.csv', summary_payload, records)
            atomic_json(root / 'metrics_summary.json', summary_payload)
    else:
        for cpu_batch in iter(loader(dataset, device, False)):
            batch = batch_on_device(cpu_batch, device)
            result = model(batch, projector)
            state = result['state']
            future = predict_frames(model, state, batch['query_times'], int(opt['val'].get('query_chunk', 2)), batch.get('region'))
            observed = predict_frames(model, state, batch['observed_times'], 1, batch.get('region'))
            volume = torch.cat([batch['image'] * batch['scale'], future])
            params, density = model.physical(state)
            out = root / batch['sample_name']
            out.mkdir(parents=True, exist_ok=True)
            atomic_torch_save(volume[:, 0].permute(2, 1, 0).cpu().contiguous(), out / 'pet_pred.pt')
            atomic_torch_save(observed[:, 0].permute(2, 1, 0).cpu().contiguous(), out / 'observed_regenerated.pt')
            atomic_torch_save(params[0].permute(2, 1, 0).cpu().contiguous(), out / 'pred_k_map.pt')
            atomic_torch_save(density[0, 0].T.cpu().contiguous(), out / 'pred_density.pt')
            if opt.get('test', {}).get('save_npy', False):
                np.save(out / 'pet_pred_xyt.npy', volume[:, 0].permute(2, 1, 0).cpu().numpy(), allow_pickle=False)
            record = {'sample': batch['sample_name'], 'region': batch.get('region', 'single'), 'variant': model.variant,
                'known_frames': dataset.k,
                'input_frame_index': batch.get('input_frame_index'),
                'shape_xyt': list(volume[:, 0].permute(2, 1, 0).shape),
                'frame_durations': opt['frame']['durations'], 'value_representation': 'as_stored',
                'known_frames_copied': True,
                'consistency_uses_regenerated_observations': True,
                'parameter_axes': 'XYC', 'parameter_channels': ['K1', 'k2', 'k3', 'k4', 'Vb'],
                'rate_units': 'per_minute', 'density_axes': 'XY',
                'checkpoint': str(Path(checkpoint_path).resolve()), 'geometry_hash': batch['geometry_hash'],
                'prior_sino_losses': [v.item() for v in result['prior_sino_losses']],
                'future_observation_updates': 0,
                'same_frame_residual_updates': int((result.get('rsi') or {}).get('accepted_steps', 0)),
                'same_frame_update_limit': 0}
            if result.get('rsi') is not None:
                record['rsi'] = result['rsi']
            if result['prefix_states']:
                traces = torch.stack([model.physical(s)[0] for s in result['prefix_states']])
                atomic_torch_save(traces[:, 0].permute(3, 2, 0, 1).cpu().contiguous(), out / 'observed_prefix_k_maps.pt')
                record['prefix_parameter_axes'] = 'XYKC'
            if not args.without_targets:
                pred, target = future.cpu().numpy(), (batch['target']*batch['scale']).cpu().numpy()
                record['metrics_future_only'] = error_metrics(pred, target)
                record['quality_protocol'] = 'single_input_full_sequence_prediction'
                first_frame = dataset.k + 1
                record['per_future_frame'] = [{'frame_1based': first_frame+i,
                                               **error_metrics(pred[i:i+1], target[i:i+1])}
                                              for i in range(len(pred))]
                records.append({'sample': batch['sample_name'], **record['metrics_future_only']})
            atomic_json(out / 'metadata.json', record)
            logger.info('Exported %s metrics=%s', batch['sample_name'], record.get('metrics_future_only'))
        if records:
            write_csv_atomic(root / 'metrics.csv', records)
            summary = {key: float(np.mean([r[key] for r in records if r[key] is not None]))
                       for key in records[0] if key not in ('sample', 'region', 'input_frame_1based')
                       and any(r[key] is not None for r in records)}
            per_region = {region: {key: float(np.mean([r[key] for r in records
                            if r.get('region', 'single') == region and r[key] is not None])) for key in summary}
                          for region in sorted({r.get('region', 'single') for r in records})}
            atomic_json(root / 'metrics_summary.json', {'sample_count': len(records), 'sample_mean': summary,
                                                      'per_region': per_region})
    logger.info('Inference complete: %s', root)
