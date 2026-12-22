"""Unified test metrics (image quality, ROI TAC/AUC, and sample std) for 2D PET world testing."""
from __future__ import annotations

import collections
import csv
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

IDENTITY_FIELDS = {'sample', 'region', 'input_frame_1based', 'family_id'}
ROI_FIELDS = {'roi_tac_pearson_r', 'roi_auc_relative_error_percent'}


def _read_roi_labels(path: Path) -> np.ndarray:
    value = torch.load(path, map_location='cpu', weights_only=True)
    if not torch.is_tensor(value):
        raise ValueError(f'Expected a tensor at {path}.')
    labels = value.detach().cpu().numpy()
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f'{path}: ROI labels must be a 2D integer array.')
    if labels.size == 0 or int(labels.min()) < 0 or int(labels.max()) > 255:
        raise ValueError(f'{path}: ROI labels must be integer values in [0, 255].')
    return labels.astype(np.int64, copy=False)


def resolve_roi_path(opt: dict, region: str, sample_name: str, split: str = 'test') -> Path | None:
    """Resolve `<dataset_root>/img/<split>/<sample_id>/roi.pt` from prepare config or metrics.roi_data_root."""
    sample = str(sample_name).replace('\\', '/').rsplit('/', 1)[-1]
    prepare = opt.get('prepare', {})
    sources = prepare.get('sources') or []
    if sources:
        for src in sources:
            if src.get('name') == region and src.get('dataset_root'):
                return Path(src['dataset_root']) / 'img' / split / sample / 'roi.pt'
    if prepare.get('dataset_root'):
        return Path(prepare['dataset_root']) / 'img' / split / sample / 'roi.pt'
    roi_root = opt.get('metrics', {}).get('roi_data_root')
    if roi_root:
        return Path(roi_root) / region / 'img' / split / sample / 'roi.pt'
    return None


def roi_frame_sums(image_xyt: np.ndarray, labels: np.ndarray, n_frames: int) -> np.ndarray:
    if image_xyt.ndim != 3 or image_xyt.shape[:2] != labels.shape or image_xyt.shape[2] != n_frames:
        raise ValueError(f'Unexpected PET/ROI shapes: {image_xyt.shape}, {labels.shape}, n_frames={n_frames}.')
    result = np.zeros((256, n_frames), dtype=np.float64)
    np.add.at(result, labels.ravel(), image_xyt.reshape(-1, n_frames))
    return result


def curve_metrics(reference: np.ndarray, predicted: np.ndarray, durations: np.ndarray):
    """Exact match to tools/roi_tac_auc_summary.py:curve_metrics."""
    centered_reference = reference - reference.mean(axis=-1, keepdims=True)
    centered_predicted = predicted - predicted.mean(axis=-1, keepdims=True)
    denominator = (np.linalg.norm(centered_reference, axis=-1)
                   * np.linalg.norm(centered_predicted, axis=-1))
    correlation = np.full(denominator.shape, np.nan, dtype=np.float64)
    np.divide((centered_reference * centered_predicted).sum(axis=-1), denominator,
              out=correlation,
              where=(denominator > 0)
              & (np.ptp(reference, axis=-1) > 0)
              & (np.ptp(predicted, axis=-1) > 0))
    correlation = np.clip(correlation, -1, 1)
    reference_auc = reference @ durations
    predicted_auc = predicted @ durations
    auc_error = np.full(predicted_auc.shape, np.nan, dtype=np.float64)
    auc_denominator = np.broadcast_to(reference_auc, predicted_auc.shape)
    np.divide(100.0 * np.abs(predicted_auc - reference_auc), auc_denominator,
              out=auc_error, where=auc_denominator > 0)
    return correlation, auc_error


def _finite_values(rows, key):
    values = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        fval = float(value)
        if np.isfinite(fval):
            values.append(fval)
    return values


def _mean(rows, keys):
    return {key: (float(np.mean(vals)) if (vals := _finite_values(rows, key)) else None)
            for key in keys}


def _std(rows, keys):
    result = {}
    for key in keys:
        vals = _finite_values(rows, key)
        result[key] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    return result


class FamilyROIAccumulator:
    """Pools ROI voxel activity across slices sharing (region, source_subject) during testing."""

    def __init__(self, opt: dict, frame_indices: list[int], split: str = 'test'):
        self.opt = opt
        self.split = split
        self.durations = np.asarray(opt['frame']['durations'], dtype=np.float64)
        self.n_frames = int(self.durations.shape[0])
        if self.n_frames < 2 or not np.isfinite(self.durations).all() or np.any(self.durations <= 0):
            raise ValueError('ROI metrics require finite positive frame durations.')
        self.frame_indices = [int(f) for f in frame_indices]
        self.frame_pos = {f: i for i, f in enumerate(self.frame_indices)}
        self.require_roi = bool(opt.get('metrics', {}).get('require_roi', False))
        self.enabled: bool | None = None
        self.states: dict[tuple[str, str], dict] = {}
        self._labels_cache: dict[int, np.ndarray] = {}
        self._truth_added: set[int] = set()

    def _new_state(self, region: str, family: str) -> dict:
        return dict(
            region=region,
            family=family,
            sample_indices=[],
            voxel_counts=np.zeros(256, dtype=np.int64),
            truth_sum=np.zeros((256, self.n_frames), dtype=np.float64),
            prediction_sum=np.zeros((len(self.frame_indices), 256, self.n_frames), dtype=np.float64),
        )

    def add(self, sample_index: int, sample_name: str, region: str, family: str,
            frame_index: int, pred_xyt: np.ndarray, target_xyt: np.ndarray) -> None:
        if sample_index not in self._labels_cache:
            roi_path = resolve_roi_path(self.opt, region, sample_name, split=self.split)
            exists = roi_path is not None and roi_path.is_file()
            if self.enabled is None:
                if exists:
                    self.enabled = True
                elif self.require_roi:
                    raise FileNotFoundError(f'Missing required ROI label map: {roi_path}')
                else:
                    self.enabled = False
                    return
            elif not self.enabled:
                if exists:
                    raise ValueError(f'Inconsistent ROI availability: found {roi_path} after earlier samples lacked roi.pt.')
                return
            elif not exists:
                raise FileNotFoundError(f'Missing ROI label map: {roi_path}')

            if not family:
                raise ValueError(f'{sample_name}: source_subject metadata is required for ROI family aggregation.')
            labels = _read_roi_labels(roi_path)
            self._labels_cache[sample_index] = labels
            state = self.states.setdefault((region, family), self._new_state(region, family))
            state['sample_indices'].append(sample_index)
            state['voxel_counts'] += np.bincount(labels.ravel(), minlength=256)

        if not self.enabled:
            return

        labels = self._labels_cache[sample_index]
        state = self.states[(region, family)]
        if sample_index not in self._truth_added:
            state['truth_sum'] += roi_frame_sums(target_xyt, labels, self.n_frames)
            self._truth_added.add(sample_index)
        pos = self.frame_pos[int(frame_index)]
        state['prediction_sum'][pos] += roi_frame_sums(pred_xyt, labels, self.n_frames)

    def finalize(self, records_by_pair: dict[tuple[int, int], dict]) -> dict | None:
        if not self.enabled or not self.states:
            return None

        region_families = collections.defaultdict(list)
        n_eval = len(self.frame_indices)

        for state in self.states.values():
            counts = state['voxel_counts']
            present = np.flatnonzero(counts > 0)
            if len(present) <= 1 or present[0] != 0:
                raise ValueError(
                    f"{state['region']}/{state['family']}: ROI labels need background 0 and tissue labels."
                )
            truth = state['truth_sum'][present] / counts[present, None]
            predicted = state['prediction_sum'][:, present] / counts[present][None, :, None]
            # Exclude label 0 background, matching tools/roi_tac_auc_summary.py.
            correlation, auc_error = curve_metrics(truth[1:], predicted[:, 1:], self.durations)

            frame_r, frame_auc = [], []
            for pos in range(n_eval):
                r = correlation[pos]
                auc = auc_error[pos]
                frame_r.append(float(np.mean(r[np.isfinite(r)])) if np.isfinite(r).any() else None)
                frame_auc.append(float(np.mean(auc[np.isfinite(auc)])) if np.isfinite(auc).any() else None)

            for sample_index in state['sample_indices']:
                for pos, frame in enumerate(self.frame_indices):
                    row = records_by_pair[(sample_index, frame)]
                    row['family_id'] = state['family']
                    row['roi_tac_pearson_r'] = frame_r[pos]
                    row['roi_auc_relative_error_percent'] = frame_auc[pos]

            # Average over evaluated input frames within each ROI first, then equal weight across ROIs.
            roi_r = [float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else None
                     for v in correlation.T]
            roi_auc = [float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else None
                       for v in auc_error.T]
            overall_r = (float(np.mean([v for v in roi_r if v is not None]))
                         if any(v is not None for v in roi_r) else None)
            overall_auc = (float(np.mean([v for v in roi_auc if v is not None]))
                           if any(v is not None for v in roi_auc) else None)
            region_families[state['region']].append(dict(
                family=state['family'],
                overall_r=overall_r,
                overall_auc=overall_auc,
                frame_r=frame_r,
                frame_auc=frame_auc,
                valid_r=int(np.isfinite(correlation).sum()),
                valid_auc=int(np.isfinite(auc_error).sum()),
                possible=int(correlation.size),
            ))

        per_region = {}
        for region in sorted(region_families):
            families = region_families[region]
            r_values = [f['overall_r'] for f in families if f['overall_r'] is not None]
            auc_values = [f['overall_auc'] for f in families if f['overall_auc'] is not None]
            per_region[region] = dict(
                family_count=len(families),
                roi_tac_pearson_r_mean=float(np.mean(r_values)) if r_values else None,
                roi_tac_pearson_r_std=float(np.std(r_values, ddof=1)) if len(r_values) > 1 else None,
                roi_auc_relative_error_percent_mean=float(np.mean(auc_values)) if auc_values else None,
                roi_auc_relative_error_percent_std=float(np.std(auc_values, ddof=1)) if len(auc_values) > 1 else None,
                roi_tac_valid_curves=sum(f['valid_r'] for f in families),
                roi_auc_valid_curves=sum(f['valid_auc'] for f in families),
                roi_tac_possible_curves=sum(f['possible'] for f in families),
            )

        all_r = [f['overall_r'] for families in region_families.values() for f in families
                 if f['overall_r'] is not None]
        all_auc = [f['overall_auc'] for families in region_families.values() for f in families
                   if f['overall_auc'] is not None]
        region_r_means = [v['roi_tac_pearson_r_mean'] for v in per_region.values()
                          if v['roi_tac_pearson_r_mean'] is not None]
        region_auc_means = [v['roi_auc_relative_error_percent_mean'] for v in per_region.values()
                            if v['roi_auc_relative_error_percent_mean'] is not None]
        overall = dict(
            roi_tac_pearson_r_mean=float(np.mean(region_r_means)) if region_r_means else None,
            roi_tac_pearson_r_std=float(np.std(all_r, ddof=1)) if len(all_r) > 1 else None,
            roi_auc_relative_error_percent_mean=float(np.mean(region_auc_means)) if region_auc_means else None,
            roi_auc_relative_error_percent_std=float(np.std(all_auc, ddof=1)) if len(all_auc) > 1 else None,
        )

        per_input_frame = {}
        for pos, frame in enumerate(self.frame_indices):
            r_by_region, auc_by_region, r_values, auc_values = {}, {}, [], []
            for region, families in region_families.items():
                values_r = [f['frame_r'][pos] for f in families if f['frame_r'][pos] is not None]
                values_auc = [f['frame_auc'][pos] for f in families if f['frame_auc'][pos] is not None]
                r_by_region[region] = float(np.mean(values_r)) if values_r else None
                auc_by_region[region] = float(np.mean(values_auc)) if values_auc else None
                r_values.extend(values_r)
                auc_values.extend(values_auc)
            r_means = [v for v in r_by_region.values() if v is not None]
            auc_means = [v for v in auc_by_region.values() if v is not None]
            per_input_frame[str(frame + 1)] = dict(
                roi_tac_pearson_r_mean=float(np.mean(r_means)) if r_means else None,
                roi_tac_pearson_r_std=float(np.std(r_values, ddof=1)) if len(r_values) > 1 else None,
                roi_auc_relative_error_percent_mean=float(np.mean(auc_means)) if auc_means else None,
                roi_auc_relative_error_percent_std=float(np.std(auc_values, ddof=1)) if len(auc_values) > 1 else None,
            )

        return dict(
            overall=overall,
            per_region=per_region,
            per_input_frame=per_input_frame,
            protocol=dict(
                roi_tac_pearson_r='Pearson correlation between the 18-frame ROI TACs.',
                roi_auc_relative_error_percent=(
                    '100 * abs(predicted AUC - reference AUC) / reference AUC; '
                    'AUC is sum(frame-average activity * frame duration in seconds).'
                ),
                roi_selection='All nonzero integer labels in roi.pt; label 0 background is excluded.',
                family_pooling='Within each family and ROI, pool mean activity over ROI voxels from all evaluated test slices.',
                aggregation=(
                    'Equal weight over valid ROIs within family, families within region, and regions overall; '
                    'sample standard deviation uses ddof=1.'
                ),
                frame_durations_seconds=self.durations.tolist(),
            ),
        )


def build_summary(records: list[dict], frame_indices: list[int], medical: dict | None,
                  saved_frames_1based: list[int], reused: int, inferred: int) -> dict:
    image_keys = [key for key in records[0]
                  if key not in IDENTITY_FIELDS and key not in ROI_FIELDS]
    sample_mean = _mean(records, image_keys)
    sample_std = _std(records, image_keys)
    per_region = {
        region: _mean([r for r in records if r.get('region', 'single') == region], image_keys)
        for region in sorted({r.get('region', 'single') for r in records})
    }
    per_region_std = {
        region: _std([r for r in records if r.get('region', 'single') == region], image_keys)
        for region in sorted({r.get('region', 'single') for r in records})
    }
    per_input_frame = {}
    per_input_frame_std = {}
    for frame in frame_indices:
        fkey = str(frame + 1)
        frows = [r for r in records if r.get('input_frame_1based') == frame + 1]
        per_input_frame[fkey] = _mean(frows, image_keys)
        per_input_frame_std[fkey] = _std(frows, image_keys)

    if medical is not None:
        sample_mean.update(
            roi_tac_pearson_r=medical['overall']['roi_tac_pearson_r_mean'],
            roi_auc_relative_error_percent=medical['overall']['roi_auc_relative_error_percent_mean'],
        )
        sample_std.update(
            roi_tac_pearson_r=medical['overall']['roi_tac_pearson_r_std'],
            roi_auc_relative_error_percent=medical['overall']['roi_auc_relative_error_percent_std'],
        )
        for region, roi_vals in medical['per_region'].items():
            if region in per_region:
                per_region[region].update(
                    roi_tac_pearson_r=roi_vals['roi_tac_pearson_r_mean'],
                    roi_auc_relative_error_percent=roi_vals['roi_auc_relative_error_percent_mean'],
                )
                per_region_std[region].update(
                    roi_tac_pearson_r=roi_vals['roi_tac_pearson_r_std'],
                    roi_auc_relative_error_percent=roi_vals['roi_auc_relative_error_percent_std'],
                )
        for fkey, roi_vals in medical['per_input_frame'].items():
            if fkey in per_input_frame:
                per_input_frame[fkey].update(
                    roi_tac_pearson_r=roi_vals['roi_tac_pearson_r_mean'],
                    roi_auc_relative_error_percent=roi_vals['roi_auc_relative_error_percent_mean'],
                )
                per_input_frame_std[fkey].update(
                    roi_tac_pearson_r=roi_vals['roi_tac_pearson_r_std'],
                    roi_auc_relative_error_percent=roi_vals['roi_auc_relative_error_percent_std'],
                )

    summary = dict(
        sample_count=len(records),
        sample_mean=sample_mean,
        sample_std=sample_std,
        per_region=per_region,
        per_region_std=per_region_std,
        per_input_frame=per_input_frame,
        per_input_frame_std=per_input_frame_std,
        input_frame_indices=list(frame_indices),
        prediction_output_frames_1based=sorted(int(f) for f in saved_frames_1based),
        prediction_reuse=dict(
            existing_predictions_reused=int(reused),
            missing_predictions_inferred=int(inferred),
        ),
        metric_variability_protocol=dict(
            standard_deviation='Sample standard deviation (ddof=1).',
            overall_sampling_unit='One test slice and one input-frame prediction.',
            per_input_frame_sampling_unit='One test slice prediction at that input frame.',
            per_region_sampling_unit='One test slice/input-frame prediction within that anatomical region.',
        ),
    )
    if medical is not None:
        summary['medical_metrics'] = medical
        summary['roi_metrics_protocol'] = medical['protocol']
    return summary


def write_csv_atomic(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp',
                                     dir=path.parent, text=True)
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write_per_input_frame_csv(path: Path, summary: dict, records: list[dict]) -> None:
    per_frame = summary.get('per_input_frame') or {}
    per_frame_std = summary.get('per_input_frame_std') or {}
    if not per_frame:
        return
    has_roi = 'medical_metrics' in summary
    rows = []
    for frame_idx in summary.get('input_frame_indices', []):
        fkey = str(int(frame_idx) + 1)
        mean_d = per_frame.get(fkey, {})
        std_d = per_frame_std.get(fkey, {})
        count = sum(1 for r in records if r.get('input_frame_1based') == int(frame_idx) + 1)
        row = dict(
            input_frame_1based=int(frame_idx) + 1,
            sample_count=count,
            psnr_mean=mean_d.get('psnr'),
            psnr_std=std_d.get('psnr'),
            ssim_mean=mean_d.get('ssim'),
            ssim_std=std_d.get('ssim'),
            rmse_mean=mean_d.get('rmse'),
            rmse_std=std_d.get('rmse'),
            mae_mean=mean_d.get('mae'),
            mae_std=std_d.get('mae'),
        )
        if has_roi:
            row.update(
                roi_tac_pearson_r_mean=mean_d.get('roi_tac_pearson_r'),
                roi_tac_pearson_r_std=std_d.get('roi_tac_pearson_r'),
                roi_auc_relative_error_percent_mean=mean_d.get('roi_auc_relative_error_percent'),
                roi_auc_relative_error_percent_std=std_d.get('roi_auc_relative_error_percent'),
            )
        rows.append(row)
    write_csv_atomic(path, rows)
