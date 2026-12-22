# EvoPET

Official PyTorch implementation of **EvoPET**, a self-evolving physics-grounded framework for reconstructing full 4D dynamic PET sequences from any single static PET frame.

This repository provides **only the complete full EvoPET model** organized cleanly into two standalone, dataset-agnostic pipelines:

- **`2D/`** — Self-contained 2D dynamic PET framework (dual-domain sinogram conditioning + differentiable 2TCM decoder + outer-loop cross-generation `z*` consolidation + Poisson-thinning HCV-gated inner-loop recursive refinement). Supports single- or multi-region datasets and both analytical and tabulated arterial input functions.
- **`3D/`** — Self-contained 3D volumetric dynamic PET framework (3D `PlainConvUNet` + axial-Z/condition-aware FiLM state refiner + 3D sinogram ray attention + learnable multi-condition 2TCM decoder + adjoint-feedback recursive refinement). Supports single- or multi-cohort, single- or multi-tracer/protocol datasets, arbitrary scan lengths/timings, and zero-shot cross-center evaluation.

---

## Repository Structure

```text
EvoPET/
├── LICENSE
├── NOTICE
├── README.md
├── requirements.txt
├── 2D/
│   ├── prepare.py                      # Build self-contained 2D caches (split-A OSEM + Poisson A/B counts)
│   ├── train.py                        # Train EvoPET 2D
│   ├── test.py                         # Evaluate EvoPET 2D across single input frames
│   ├── configs/
│   │   └── evopet_2d.yml               # Generic 2D configuration
│   ├── evopet_2d/                      # Core 2D modules (analytical & tabulated 2TCM decoders)
│   └── tools/
│       └── generate_poisson_sino_counts.py
└── 3D/
    ├── train.py                        # Train EvoPET 3D
    ├── test.py                         # Evaluate EvoPET 3D (overlapping Hann Z-slab inference)
    ├── configs/
    │   └── evopet_3d.yml               # Generic 3D configuration
    └── evopet_3d/                      # Core 3D modules
```

---

## Installation

1. Install a CUDA-enabled PyTorch build matching your GPU environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

> `nnunetv2>=2.5` provides the official `PlainConvUNet` architecture builder used by both `2D/` and `3D/`.

---

## 2D Pipeline (`2D/`)

### Expected Dataset Layout

For each dataset root (single region via `prepare.dataset_root`, or multiple regions with different pixel spacings via `prepare.sources`):

```text
<dataset_root>/
├── manifests/{train,val,test}.json
├── img/{train,val,test}/<sample_id>/
│   ├── pet_clean.pt          # [X, Y, T] frame-average activity
│   ├── parameters.pt         # [X, Y, 5] kinetic maps (K1, k2, k3, k4, Vb)
│   ├── density.pt            # [X, Y] optional tissue density map
│   ├── roi.pt                # [X, Y] integer ROI labels (0 = background) for ROI TAC/AUC
│   └── metadata.json
├── sino/{train,val,test}/<sample_id>/
│   ├── pet_poisson_counts.pt # [angles, bins, T] integer Poisson counts
│   ├── pet_counts_A.pt       # [angles, bins, T] thinned update split A
│   └── metadata.json
└── recon/{train,val,test}/<sample_id>/
    ├── pet_A_osem.pt         # [X, Y, T] OSEM reconstructed from split A only
    └── metadata.json
```

Raw integer Poisson counts can be sampled from clean sinogram rates with:

```bash
cd 2D
python tools/generate_poisson_sino_counts.py \
  --input-root /path/to/clean_sino/train \
  --output-root /path/to/poisson_sino/train \
  --durations 30 30 30 30 120 120 120 120 300 300 300 300 300 300 300 300 300 300 \
  --count-scale 20.0
```

### Prepare, Train, and Test

Edit `/path/to/...` paths (and optionally switch `kinetic.tracer` between `analytical` and `table`, or switch `prepare.dataset_root` to multi-region `prepare.sources`) in `2D/configs/evopet_2d.yml`:

```bash
cd 2D

# 1. Build cache
python prepare.py -opt configs/evopet_2d.yml

# 2. Train full EvoPET 2D
python train.py -opt configs/evopet_2d.yml

# 3. Evaluate across all configured single input frames
python test.py -opt configs/evopet_2d.yml --checkpoint /path/to/net_g_best.pth
```

---

## 3D Pipeline (`3D/`)

### Expected Dataset Layout

Each 3D scan stores a `(X, Y, Z, T)` `.pt` tensor alongside `metadata.json` (and optionally a dataset-level `manifest.json`):

```text
<data_root>/
├── manifest.json             # Optional; lists scans and default frame timings
└── <cohort>/<scan_id>/
    ├── <volume_filename>.pt  # Default: pet.pt ([X, Y, Z, T])
    └── metadata.json         # frame_durations_s, frame_start_offset_s, voxel_mm_xyz,
                              # optional: tracer, protocol, subject_key, split_hint, quality_flags
```

- If `manifest.json` / `metadata.json` provides `split_hint` (`train`, `val`, `test`), those splits are respected (carving `val_subjects_per_cohort` clean subjects from `train` when `val` is omitted). Otherwise, subjects are partitioned deterministically per cohort by `subject_key`.
- Single-tracer datasets use a single default condition automatically; multi-tracer or multi-protocol datasets simply list additional `{tracer, protocol}` entries in `data.conditions` or per-scan `metadata.json`.

### Train, Test, and Zero-Shot Evaluation

Edit `/path/to/...` paths, image shape, frame timings, projection spacing, and conditions in `3D/configs/evopet_3d.yml`:

```bash
cd 3D

# 1. Train full EvoPET 3D
python train.py -opt configs/evopet_3d.yml

# 2. Evaluate on held-out test split
python test.py -opt configs/evopet_3d.yml \
  --checkpoint /path/to/net_g_best.pth \
  --split test \
  --input-frames all

# 3. Zero-shot evaluation on an external dataset (no fine-tuning)
python test.py -opt configs/evopet_3d.yml \
  --data-root /path/to/external_dataset \
  --checkpoint /path/to/net_g_best.pth \
  --split all \
  --input-frames all
```

Evaluation outputs per-scan `metrics.csv`, cohort-grouped `metrics_by_cohort.csv`, `metrics_summary.json`, predicted volumes/kinetic maps, and optional tri-planar previews. Both slice-max-normalized (`psnr`, `ssim`, `mse`) and frame-max-normalized (`psnr_frame_max`, `ssim_frame_max`) metrics are reported.

---

## Citation

Citation details will be added upon publication.

## License

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party acknowledgements.
