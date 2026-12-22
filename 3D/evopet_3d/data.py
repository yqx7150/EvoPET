"""Generic subject-stratified 3D Z-slab dataset, sliding-window helpers, and condition vocabulary."""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_CONDITIONS: list[dict[str, str]] = [
    {"tracer": "default", "protocol": "bolus"},
]


def np_to_torch_f32(arr: np.ndarray, copy: bool = True) -> torch.Tensor:
    """Convert NumPy array to float32 CPU Tensor with ctypes fallback for ABI mismatches."""
    arr_c = np.ascontiguousarray(arr, dtype=np.float32)
    try:
        t = torch.from_numpy(arr_c)
        return t.clone() if copy else t
    except RuntimeError:
        t = torch.empty(arr_c.shape, dtype=torch.float32)
        if arr_c.nbytes > 0:
            ctypes.memmove(t.data_ptr(), arr_c.ctypes.data, arr_c.nbytes)
        return t


def torch_to_np_f32(tensor: torch.Tensor) -> np.ndarray:
    """Convert Tensor to float32 NumPy array with ctypes fallback for ABI mismatches."""
    tc = tensor.detach().cpu().contiguous().to(torch.float32)
    try:
        return tc.numpy().copy()
    except RuntimeError:
        arr = np.empty(tuple(tc.shape), dtype=np.float32)
        if tc.numel() > 0:
            ctypes.memmove(arr.ctypes.data, tc.data_ptr(), arr.nbytes)
        return arr


def read_pt_tensor_safe(path: str | Path) -> torch.Tensor:
    """Load a .pt file storing a Tensor or dict wrapping a Tensor."""
    loaded = torch.load(Path(path), map_location="cpu", weights_only=True)
    if torch.is_tensor(loaded):
        return loaded
    if isinstance(loaded, dict):
        for key in ("tensor", "data", "image", "pet"):
            if key in loaded and torch.is_tensor(loaded[key]):
                return loaded[key]
        for val in loaded.values():
            if torch.is_tensor(val):
                return val
    raise ValueError(f"Unsupported .pt payload in {path}: {type(loaded)}")


def compute_slab_starts(z_total: int, slab_depth: int = 64, stride: int = 32) -> list[int]:
    """Compute sorted overlapping Z slab start indices covering [0, z_total)."""
    if z_total <= 0 or slab_depth <= 0 or stride <= 0:
        raise ValueError("z_total, slab_depth, and stride must be positive.")
    if z_total <= slab_depth:
        return [0]
    starts = list(range(0, z_total - slab_depth, stride))
    last = z_total - slab_depth
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def build_slab_weights(
    slab_depth: int,
    is_first: bool,
    is_last: bool,
    mode: str = "hann",
) -> np.ndarray:
    """Create 1D Z-blending weights (>= 1e-3) preserving outer Z volume boundaries."""
    if mode == "uniform" or slab_depth < 4:
        return np.ones(slab_depth, dtype=np.float64)
    half = slab_depth // 2
    u_left = np.linspace(0.0, 1.0, half, endpoint=False, dtype=np.float64)
    u_right = np.linspace(1.0, 0.0, slab_depth - half, endpoint=False, dtype=np.float64)
    if mode == "hann":
        left = 0.5 * (1.0 - np.cos(np.pi * u_left))
        right = 0.5 * (1.0 - np.cos(np.pi * u_right))
    elif mode == "linear":
        left = u_left
        right = u_right
    else:
        raise ValueError(f"Unknown blend mode: {mode}")
    if is_first:
        left = np.ones_like(left)
    if is_last:
        right = np.ones_like(right)
    return np.clip(np.concatenate([left, right]), 1e-3, 1.0)


def condition_key(tracer: str, protocol: str) -> str:
    return f"{str(tracer).strip()}|{str(protocol).strip()}"


def build_condition_vocab(
    opt: dict[str, Any],
    records: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Build deterministic (tracer, protocol) -> cond_id mapping from config and/or discovered scans."""
    cfg_conds = opt.get("data", {}).get("conditions")
    entries: list[dict[str, str]] = []
    seen: set[str] = set()
    if cfg_conds:
        for item in cfg_conds:
            trc = str(item["tracer"]).strip()
            proto = str(item.get("protocol", "bolus")).strip()
            k = condition_key(trc, proto)
            if k not in seen:
                seen.add(k)
                entries.append({"tracer": trc, "protocol": proto})
    if records:
        for r in records:
            trc = str(r.get("tracer", "default")).strip()
            proto = str(r.get("protocol", "bolus")).strip()
            k = condition_key(trc, proto)
            if k not in seen:
                seen.add(k)
                entries.append({"tracer": trc, "protocol": proto})
    if not entries:
        entries = list(DEFAULT_CONDITIONS)
    mapping = {condition_key(e["tracer"], e["protocol"]): idx for idx, e in enumerate(entries)}
    return entries, mapping


def frame_times_from_meta(
    offset_s: float,
    durations_s: list[float] | tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (times_norm [T, 2], times_phys_min [T, 2]) from start offset and frame durations (s)."""
    durs = np.asarray(durations_s, dtype=np.float32)
    starts = float(offset_s) + np.cumsum(np.concatenate(([0.0], durs[:-1]))).astype(np.float32)
    mids = starts + 0.5 * durs
    end_s = float(starts[-1] + durs[-1])
    norm = np.stack([mids / max(end_s, 1.0), durs / max(end_s, 1.0)], axis=-1).astype(np.float32)
    phys_min = np.stack([mids / 60.0, durs / 60.0], axis=-1).astype(np.float32)
    return norm, phys_min


def _has_excluded_flag(flags: list[str], blocked_flags: set[str]) -> bool:
    return bool(blocked_flags) and any(fl in blocked_flags for fl in flags)


def _parse_shape_xyzt(raw: Any) -> list[int]:
    if isinstance(raw, (list, tuple)):
        return [int(v) for v in raw]
    if isinstance(raw, str) and "x" in raw.lower():
        return [int(v) for v in raw.lower().split("x") if v.strip()]
    return []


def discover_scans(
    data_root: Path,
    cohorts: list[str] | None = None,
    volume_filename: str = "pet.pt",
    default_durations_s: list[float] | None = None,
    default_offset_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Discover standardized (X, Y, Z, T) .pt volumes via manifest.json or directory scan."""
    data_root = Path(data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")

    records: list[dict[str, Any]] = []
    manifest_path = data_root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        m_durs = manifest.get("frame_durations_s") or manifest.get("target_durations_s") or default_durations_s or []
        m_off = manifest.get("frame_start_offset_s", manifest.get("t0_shift_s", default_offset_s))
        for entry in manifest.get("scans", []):
            pt_path = data_root / entry["pt_relpath"]
            meta_path = pt_path.with_name("metadata.json")
            meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else entry
            cohort = str(entry.get("cohort", meta.get("cohort", "default")))
            scan_id = str(entry["scan_id"])
            tracer = str(entry.get("tracer", meta.get("tracer", "default"))).strip()
            protocol = str(entry.get("protocol", meta.get("protocol", "bolus"))).strip()
            durs = (
                entry.get("frame_durations_s")
                or meta.get("frame_durations_s")
                or entry.get("target_durations_s")
                or meta.get("target_durations_s")
                or m_durs
            )
            if not durs:
                raise ValueError(f"{scan_id}: missing frame_durations_s in manifest/metadata or config.")
            off_s = entry.get("frame_start_offset_s", meta.get("frame_start_offset_s", meta.get("t0_shift_s", m_off)))
            records.append(
                {
                    "cohort": cohort,
                    "split_hint": str(entry.get("split_hint", meta.get("split_hint", ""))).strip().lower(),
                    "tracer": tracer,
                    "protocol": protocol,
                    "cond_key": condition_key(tracer, protocol),
                    "scan_id": scan_id,
                    "key": f"{cohort}/{scan_id}",
                    "subject_id": str(entry.get("subject_id", meta.get("subject_id", scan_id))),
                    "subject_key": str(entry.get("subject_key", meta.get("subject_key", f"{cohort}/{scan_id}"))),
                    "pt_path": pt_path,
                    "shape_xyzt": _parse_shape_xyzt(entry.get("shape_xyzt", meta.get("shape_xyzt", []))),
                    "voxel_mm_xyz": meta.get("voxel_mm_xyz", entry.get("voxel_mm_xyz")),
                    "frame_start_offset_s": float(off_s),
                    "frame_durations_s": [float(v) for v in durs],
                    "quality_flags": list(meta.get("quality_flags", entry.get("quality_flags", []))),
                }
            )
    else:
        for meta_path in sorted(data_root.rglob("metadata.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            pt_name = str(meta.get("pt_filename", volume_filename))
            pt_path = meta_path.with_name(pt_name)
            if not pt_path.is_file():
                continue
            rel = pt_path.relative_to(data_root).parts
            cohort = str(meta.get("cohort", rel[0] if len(rel) >= 3 else "default"))
            scan_id = str(meta.get("scan_id", pt_path.parent.name))
            tracer = str(meta.get("tracer", "default")).strip()
            protocol = str(meta.get("protocol", "bolus")).strip()
            durs = meta.get("frame_durations_s") or meta.get("target_durations_s") or default_durations_s or []
            if not durs:
                raise ValueError(f"{scan_id}: missing frame_durations_s in metadata or config.")
            off_s = meta.get("frame_start_offset_s", meta.get("t0_shift_s", default_offset_s))
            records.append(
                {
                    "cohort": cohort,
                    "split_hint": str(meta.get("split_hint", "")).strip().lower(),
                    "tracer": tracer,
                    "protocol": protocol,
                    "cond_key": condition_key(tracer, protocol),
                    "scan_id": scan_id,
                    "key": f"{cohort}/{scan_id}",
                    "subject_id": str(meta.get("subject_id", scan_id)),
                    "subject_key": str(meta.get("subject_key", f"{cohort}/{scan_id}")),
                    "pt_path": pt_path,
                    "shape_xyzt": _parse_shape_xyzt(meta.get("shape_xyzt", [])),
                    "voxel_mm_xyz": meta.get("voxel_mm_xyz"),
                    "frame_start_offset_s": float(off_s),
                    "frame_durations_s": [float(v) for v in durs],
                    "quality_flags": list(meta.get("quality_flags", [])),
                }
            )

    if cohorts:
        wanted = set(cohorts)
        records = [r for r in records if r["cohort"] in wanted]
    if not records:
        raise ValueError(f"No matching 3D .pt scans found under {data_root}")
    return records


def _pick_evenly_spaced(items: list[str], k: int) -> list[str]:
    if k <= 0 or not items:
        return []
    if k >= len(items):
        return list(items)
    idx = np.linspace(0, len(items) - 1, num=k + 2, dtype=int)[1:-1]
    chosen: list[str] = []
    for i in idx:
        if items[int(i)] not in chosen:
            chosen.append(items[int(i)])
    for item in items:
        if len(chosen) >= k:
            break
        if item not in chosen:
            chosen.append(item)
    return chosen


def build_splits(
    data_root: Path,
    cohorts: list[str] | None = None,
    exclude_flags: list[str] | None = None,
    val_subjects_per_cohort: int = 1,
    test_fraction: float = 0.20,
    use_official_split: bool = True,
    volume_filename: str = "pet.pt",
    default_durations_s: list[float] | None = None,
    default_offset_s: float = 0.0,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministic subject-level train/val/test split with zero cross-split subject leakage.

    - If manifest/metadata provides `split_hint` (`train`/`val`/`test`), those assignments are respected
      (and `val_subjects_per_cohort` clean subjects are carved from `train` if no `val` hints exist).
    - Otherwise, subjects are split deterministically within each cohort by unique `subject_key`.
    """
    all_records = discover_scans(
        data_root,
        cohorts=cohorts,
        volume_filename=volume_filename,
        default_durations_s=default_durations_s,
        default_offset_s=default_offset_s,
    )
    blocked_flags = set(exclude_flags or [])
    clean_records: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for rec in all_records:
        if _has_excluded_flag(rec["quality_flags"], blocked_flags):
            excluded.append(rec)
        else:
            clean_records.append(rec)

    hints = {r["split_hint"] for r in clean_records if r["split_hint"]}
    if use_official_split and ("train" in hints and "test" in hints):
        test = [r for r in clean_records if r["split_hint"] == "test"]
        if "val" in hints:
            val = [r for r in clean_records if r["split_hint"] == "val"]
            train = [r for r in clean_records if r["split_hint"] not in ("val", "test")]
        else:
            train_pool = [r for r in clean_records if r["split_hint"] != "test"]
            by_cohort: dict[str, list[dict[str, Any]]] = {}
            for r in train_pool:
                by_cohort.setdefault(r["cohort"], []).append(r)
            val_subjs: set[str] = set()
            for _, items in sorted(by_cohort.items()):
                pool = sorted({r["subject_key"] for r in items if not r["quality_flags"]})
                if len(pool) < val_subjects_per_cohort:
                    pool = sorted({r["subject_key"] for r in items})
                for s in _pick_evenly_spaced(pool, int(val_subjects_per_cohort)):
                    val_subjs.add(s)
            val = [r for r in train_pool if r["subject_key"] in val_subjs]
            train = [r for r in train_pool if r["subject_key"] not in val_subjs]
        return {"train": train, "val": val, "test": test, "excluded": excluded}

    by_cohort = {}
    for r in clean_records:
        by_cohort.setdefault(r["cohort"], []).append(r)

    val_subjs = set()
    test_subjs: set[str] = set()
    for _, items in sorted(by_cohort.items()):
        subjs_all = sorted({r["subject_key"] for r in items})
        subjs_spotless = sorted({r["subject_key"] for r in items if not r["quality_flags"]})
        n_s = len(subjs_all)
        if n_s <= 1:
            continue
        n_test = max(1, int(round(n_s * float(test_fraction))))
        n_val = int(val_subjects_per_cohort) if n_s >= n_test + 2 else 0
        pool_eval = subjs_spotless if len(subjs_spotless) >= (n_test + n_val) else subjs_all
        picked_eval = _pick_evenly_spaced(pool_eval, n_test + n_val)
        for s in picked_eval[:n_val]:
            val_subjs.add(s)
        for s in picked_eval[n_val:]:
            test_subjs.add(s)

    train = [r for r in clean_records if r["subject_key"] not in val_subjs and r["subject_key"] not in test_subjs]
    val = [r for r in clean_records if r["subject_key"] in val_subjs]
    test = [r for r in clean_records if r["subject_key"] in test_subjs]
    return {"train": train, "val": val, "test": test, "excluded": excluded}


class Volume3DPatchDataset(Dataset):
    """In-memory bfloat16 3D Z-slab dataset for single- or multi-cohort dynamic PET volumes."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        cond_vocab: dict[str, int],
        opt: dict[str, Any],
        epoch_samples: int = 1000,
        seed: int = 0,
    ):
        self.records = list(records)
        if not self.records:
            raise ValueError("Empty 3D training scan list.")
        self.cond_vocab = dict(cond_vocab)
        self.opt = opt
        shape_xyzt = [int(v) for v in opt["prepare"]["image_shape_xyzt"]]
        self.expected_x, self.expected_y, _, self.n_frames = shape_xyzt
        self.percentile = float(opt["cache"]["percentile"])
        self.patch_z = int(opt["train"].get("patch_z", 64))
        self.epoch_samples = int(epoch_samples)
        self.fg_sample_prob = float(opt["train"].get("foreground_slab_prob", 0.90))
        self.cohort_alpha = float(opt["datasets"]["train"].get("cohort_sampling_alpha", 0.5))
        self.rng = np.random.default_rng(int(seed))

        self.volumes: list[torch.Tensor] = []
        self.vol_scales: list[list[float]] = []
        self.fg_starts: list[np.ndarray] = []
        self.all_starts: list[np.ndarray] = []
        self.z_totals: list[int] = []
        self.cond_ids: list[int] = []
        self.times_norm_list: list[torch.Tensor] = []
        self.times_phys_list: list[torch.Tensor] = []
        self.cohort_indices: dict[str, list[int]] = {}

        for idx, rec in enumerate(self.records):
            vol_xyzt = read_pt_tensor_safe(rec["pt_path"]).float()
            x_d, y_d, z_d, t_d = tuple(vol_xyzt.shape)
            if (x_d, y_d, t_d) != (self.expected_x, self.expected_y, self.n_frames) or z_d < self.patch_z:
                raise ValueError(
                    f"{rec['pt_path']}: invalid shape {tuple(vol_xyzt.shape)}; "
                    f"expected ({self.expected_x}, {self.expected_y}, Z>={self.patch_z}, {self.n_frames})."
                )
            vol_tzyx = vol_xyzt.permute(3, 2, 1, 0).contiguous()
            del vol_xyzt

            scales_f: list[float] = []
            for f in range(self.n_frames):
                flat = vol_tzyx[f].reshape(-1)
                pos = flat[flat > 0.0]
                n_pos = int(pos.numel())
                if n_pos == 0:
                    scales_f.append(1.0)
                else:
                    k = max(1, min(n_pos, int(round((self.percentile / 100.0) * (n_pos - 1))) + 1))
                    scales_f.append(max(float(torch.kthvalue(pos, k).values.item()), 1e-4))

            e_z = torch_to_np_f32(vol_tzyx.mean(dim=(0, 2, 3)))
            max_start = z_d - self.patch_z
            starts = np.arange(0, max_start + 1, dtype=np.int64)
            slab_means = np.array([e_z[s : s + self.patch_z].mean() for s in starts], dtype=np.float64)
            pos_m = slab_means[slab_means > 0]
            thr = 0.05 * float(np.median(pos_m)) if pos_m.size else 0.0
            fg = starts[slab_means > thr]
            if fg.size == 0:
                fg = starts

            t_norm_np, t_phys_np = frame_times_from_meta(
                rec["frame_start_offset_s"], rec["frame_durations_s"]
            )
            cid = self.cond_vocab[rec["cond_key"]]

            self.volumes.append(vol_tzyx.to(torch.bfloat16))
            del vol_tzyx
            self.vol_scales.append(scales_f)
            self.fg_starts.append(fg)
            self.all_starts.append(starts)
            self.z_totals.append(z_d)
            self.cond_ids.append(cid)
            self.times_norm_list.append(np_to_torch_f32(t_norm_np))
            self.times_phys_list.append(np_to_torch_f32(t_phys_np))
            self.cohort_indices.setdefault(rec["cohort"], []).append(idx)

        self.cohorts = sorted(self.cohort_indices.keys())
        weights = np.array([len(self.cohort_indices[c]) ** self.cohort_alpha for c in self.cohorts], dtype=np.float64)
        self.cohort_probs = weights / weights.sum()

    def __len__(self) -> int:
        return self.epoch_samples

    def __getitem__(self, index: int) -> dict[str, Any]:
        c_idx = int(self.rng.choice(len(self.cohorts), p=self.cohort_probs))
        cohort = self.cohorts[c_idx]
        pool = self.cohort_indices[cohort]
        scan_idx = pool[int(self.rng.integers(len(pool)))]

        f_idx = int(self.rng.integers(self.n_frames))
        vol_scale = float(self.vol_scales[scan_idx][f_idx])

        use_fg = float(self.rng.random()) < self.fg_sample_prob
        start_pool = self.fg_starts[scan_idx] if use_fg else self.all_starts[scan_idx]
        z0 = int(start_pool[int(self.rng.integers(len(start_pool)))])
        z_tot = float(self.z_totals[scan_idx])
        z_bounds = torch.tensor([z0 / z_tot, (z0 + self.patch_z) / z_tot], dtype=torch.float32)

        patch_bf16 = self.volumes[scan_idx][:, z0 : z0 + self.patch_z].contiguous()
        t_norm = self.times_norm_list[scan_idx]
        t_phys = self.times_phys_list[scan_idx]
        return {
            "sample_name": self.records[scan_idx]["key"],
            "cohort": cohort,
            "cond_id": int(self.cond_ids[scan_idx]),
            "input_frame_index": f_idx,
            "raw_patch": patch_bf16,
            "vol_scale": vol_scale,
            "z_bounds": z_bounds,
            "observed_times": t_norm[f_idx : f_idx + 1],
            "query_times": t_norm,
            "observed_times_phys": t_phys[f_idx : f_idx + 1],
            "query_times_phys": t_phys,
        }


def prepare_training_batch_gpu(
    cpu_batch: dict[str, Any],
    device: torch.device,
    geometric_augs: bool = True,
    allow_z_flip: bool = False,
    allow_rot90: bool = False,
    amp_jitter: float = 0.15,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, int]:
    """Transfer bfloat16 slab to GPU once and normalize/augment in-device."""
    f_idx = int(cpu_batch["input_frame_index"])
    vol_scale = float(cpu_batch["vol_scale"])
    target = cpu_batch["raw_patch"].to(device, dtype=torch.float32, non_blocking=True)
    target.mul_(1.0 / max(vol_scale, 1e-6))

    z_bounds = cpu_batch["z_bounds"].to(device, non_blocking=True)

    if geometric_augs:
        if allow_rot90:
            k_rot = int(torch.randint(0, 4, (1,)).item())
            if k_rot:
                target = torch.rot90(target, k=k_rot, dims=(-2, -1))
        flip_dims: list[int] = []
        if torch.rand(()) < 0.5:
            flip_dims.append(-1)
        if allow_rot90 and torch.rand(()) < 0.5:
            flip_dims.append(-2)
        if allow_z_flip and torch.rand(()) < 0.5:
            flip_dims.append(-3)
            z_bounds = torch.stack([1.0 - z_bounds[1], 1.0 - z_bounds[0]])
        if flip_dims:
            target = torch.flip(target, dims=flip_dims)

    if amp_jitter > 0.0:
        jitter = 1.0 + float((torch.rand(()) * 2.0 - 1.0).item()) * amp_jitter
        target.mul_(jitter)
        eff_scale = vol_scale * jitter
    else:
        eff_scale = vol_scale

    batch = {
        "obs": target[f_idx : f_idx + 1].contiguous(),
        "scale": torch.tensor(eff_scale, dtype=torch.float32, device=device),
        "cond_id": torch.tensor(int(cpu_batch["cond_id"]), dtype=torch.long, device=device),
        "z_bounds": z_bounds,
        "observed_times": cpu_batch["observed_times"].to(device, non_blocking=True),
        "observed_times_phys": cpu_batch["observed_times_phys"].to(device, non_blocking=True),
    }
    query_phys_gpu = cpu_batch["query_times_phys"].to(device, non_blocking=True)
    return batch, target.contiguous(), query_phys_gpu, f_idx


__all__ = [
    "DEFAULT_CONDITIONS",
    "Volume3DPatchDataset",
    "build_condition_vocab",
    "build_slab_weights",
    "build_splits",
    "compute_slab_starts",
    "condition_key",
    "discover_scans",
    "frame_times_from_meta",
    "np_to_torch_f32",
    "prepare_training_batch_gpu",
    "read_pt_tensor_safe",
    "torch_to_np_f32",
]
