"""Self-contained 2D caches from img/, sino/, recon/ completion manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
import yaml
from .io import atomic_json, frame_times, observed_scale
from .geometry import configured_geometry, geometry_signature, geometry_tokens
from .config import region_options


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_tensor(path, shape, counts=False):
    x = torch.load(path, map_location='cpu', weights_only=True)
    if not torch.is_tensor(x) or tuple(x.shape) != tuple(shape):
        raise ValueError(f'{path}: expected tensor {shape}.')
    if not torch.isfinite(x).all() or (x < 0).any():
        raise ValueError(f'{path}: nonfinite/negative data.')
    if counts and x.dtype not in (torch.int32, torch.int64):
        raise ValueError(f'{path}: expected exact integer counts.')
    return x.numpy()


def save_array(path, array):
    path = Path(path)
    temporary = path.with_suffix('.npy.tmp')
    with temporary.open('wb') as f:
        np.save(f, np.ascontiguousarray(array), allow_pickle=False)
    temporary.replace(path)


def cache_contract(opt):
    g = configured_geometry(opt)
    return dict(version='pet_2d_v1', geometry=g.metadata(), frames=opt['frame'],
                token_grid=opt['world']['token_grid'], coordinate_scale=opt['world']['coordinate_scale_mm'],
                percentile=opt['cache']['percentile'],
                parameter_upper=opt['kinetic']['parameter_upper'], density_bounds=opt['kinetic']['density_bounds'],
                a_fraction=opt['rsi']['verifier']['update_fraction'],
                count_scale=opt['rsi']['verifier']['count_scale'])


def prepare_world(opt, args):
    if opt['prepare'].get('sources'):
        for name, child in region_options(opt):
            print(f'[region] {name}', flush=True)
            prepare_world(child, args)
        return
    cfg = opt['prepare']
    root = Path(cfg['dataset_root'])
    version = cfg.get('projection_version', '')
    g = configured_geometry(opt)
    durations = opt['frame']['durations']
    shape = (g.size, g.size, len(durations))
    if cfg['image_shape_xyzt'] != [g.size, g.size, 1, len(durations)]:
        raise ValueError('2D configuration must have a singleton compatibility depth.')
    contract = cache_contract(opt)
    descriptor = geometry_tokens(g, opt['world']['token_grid'], opt['world']['coordinate_scale_mm'])
    for split_key in args.splits.split(','):
        split = opt['datasets'][split_key].get('split', split_key)
        manifest = read_json(root/'manifests'/f'{split}.json')
        if manifest.get('complete') is False or manifest.get('limited_run') is True:
            raise ValueError(f'{split}: incomplete image manifest.')
        rows = manifest['samples']
        if len(rows) != manifest['slice_count'] or len({r['sample_id'] for r in rows}) != len(rows):
            raise ValueError('Image manifest has missing/duplicate samples.')
        chosen = rows[:args.max_samples] if args.max_samples else rows
        cache = Path(opt['cache']['root'])/split
        cache.mkdir(parents=True, exist_ok=True)
        index_path = cache/'index.json'
        index_path.unlink(missing_ok=True)
        entries = []
        for row in chosen:
            name = row['sample_id']
            if Path(name).name != name or name in ('', '.', '..'):
                raise ValueError('Invalid sample id.')
            img, sino, recon = root/'img'/split/name, root/'sino'/version/split/name, root/'recon'/version/split/name
            im, sm, rm = (read_json(p/'metadata.json') for p in (img, sino, recon))
            acq, rec = sm['provenance']['acquisition'], rm['provenance']
            if (acq['geometry'] != g.metadata() or acq['frame_durations_sec'] != durations or
                acq['count_scale'] != contract['count_scale'] or acq['a_fraction'] != contract['a_fraction'] or
                rec['acquisition'] != acq or im['frame_durations_sec'] != durations or
                im['pixel_mm'] != [g.pixel_mm, g.pixel_mm] or im['value_representation'] != 'frame_average_activity'):
                raise ValueError(f'{name}: geometry, exposure, frames or pixel spacing mismatch.')
            if (rec.get('heldout_B_used') is not False or rec.get('ground_truth_used') is not False or
                rec['input_A_sha256'] != sm['sha256']['pet_counts_A.pt']):
                raise ValueError(f'{name}: reconstruction is not certified to use this saved A only.')
            if cfg.get('osem_iterations') is not None and rec['iterations'] != cfg['osem_iterations']:
                raise ValueError(f'{name}: OSEM iteration setting differs.')
            if cfg.get('osem_subsets') is not None and rec['subsets'] != cfg['osem_subsets']:
                raise ValueError(f'{name}: OSEM subset setting differs.')
            sources = [sino/'pet_poisson_counts.pt', sino/'pet_counts_A.pt', recon/'pet_A_osem.pt']
            required = ['full_counts.npy', 'A_counts.npy', 'image.npy']
            if not args.without_targets:
                sources += [img/'pet_clean.pt', img/'parameters.pt']
                required += ['target.npy', 'parameters.npy']
                if (img/'density.pt').exists():
                    sources += [img/'density.pt']
                    required += ['density.npy']
            signature = hashlib.sha256(json.dumps(dict(contract=contract, metadata=[im, sm, rm],
                files=[(str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns) for p in sources]),
                sort_keys=True).encode()).hexdigest()
            out = cache/name
            marker = out/'metadata.json'
            if marker.exists() and not args.overwrite:
                old = read_json(marker)
                if old.get('signature') != signature or not all((out/f).is_file() for f in required):
                    raise ValueError(f'{out}: stale/incomplete cache; rerun with --overwrite.')
                print(f'[skip 2d] {split}/{name}', flush=True)
                entries.append(name)
                continue
            for directory, names, meta in ((sino, ['pet_poisson_counts.pt','pet_counts_A.pt'], sm),
                                            (recon, ['pet_A_osem.pt'], rm)):
                for filename in names:
                    if digest(directory/filename) != meta['sha256'][filename]:
                        raise ValueError(f'{directory/filename}: checksum mismatch; regenerate data.')
            full = load_tensor(sources[0], (g.angles, g.bins, len(durations)), True)
            a = load_tensor(sources[1], full.shape, True)
            if np.any(a > full):
                raise ValueError(f'{name}: A exceeds full counts.')
            image = load_tensor(sources[2], shape).astype(np.float32)
            arrays = dict(full_counts=full.transpose(2,0,1), A_counts=a.transpose(2,0,1),
                          image=image.transpose(2,1,0)[:,None])
            if not args.without_targets:
                if digest(img/'pet_clean.pt') != sm['provenance']['source_clean_sha256']:
                    raise ValueError(f'{name}: clean target differs from projection source.')
                clean = load_tensor(img/'pet_clean.pt', shape)
                params = load_tensor(img/'parameters.pt', (*shape[:2], 5))
                if np.any(params > np.asarray(opt['kinetic']['parameter_upper'])+1e-6):
                    raise ValueError(f'{name}: parameter labels exceed configured bounds.')
                arrays.update(target=clean.transpose(2,1,0)[:,None], parameters=params.transpose(2,1,0)[None])
                if (img/'density.pt').exists():
                    density = load_tensor(img/'density.pt', shape[:2])
                    tissue = params.any(-1)
                    lo, hi = opt['kinetic']['density_bounds']
                    if tissue.any() and ((density[tissue] < lo).any() or (density[tissue] > hi).any()):
                        raise ValueError(f'{name}: tissue density exceeds configured bounds.')
                    arrays['density'] = density.T[None,None]
            out.mkdir(parents=True, exist_ok=True)
            marker.unlink(missing_ok=True)
            for key, array in arrays.items():
                save_array(out/(key+'.npy'), array)
            atomic_json(marker, dict(version='pet_2d_v1', signature=signature, cache_contract=contract,
                sample_name=name, source_subject=row['source_subject'], geometry_hash=geometry_signature(g),
                has_target=not args.without_targets, has_parameters=not args.without_targets,
                has_density='density' in arrays, recon_provenance=rec))
            entries.append(name)
            print(f'[prepare 2d] {split}/{name}', flush=True)
        atomic_json(index_path, dict(samples=entries, complete=len(entries)==len(rows), cache_contract=contract))
    print('2D self-contained caches ready: A-only OSEM inputs, exact counts and clean GT.', flush=True)


class SingleRegionDataset(Dataset):
    """Compatibility name; each item is one independent 2D plane, never a volume."""
    def __init__(self, opt, split_key, training=False, require_target=True, require_parameters=None, enable_verifier=True):
        self.opt, self.training, self.require_target = opt, training, require_target
        self.require_parameters = training if require_parameters is None else require_parameters
        self.ds = opt['datasets'][split_key]
        if int(self.ds.get('batch_size', 1)) != 1:
            raise ValueError('Current per-sample HCV controller uses batch_size: 1.')
        if self.ds.get('geometric_augs', False) or self.ds.get('patch_size'):
            raise ValueError('Do not crop/flip cached images without transforming Sino geometry.')
        self.split = self.ds.get('split', split_key)
        cache = Path(opt['cache']['root'])/self.split
        index = read_json(cache/'index.json')
        if not index['complete'] and not self.ds.get('allow_partial_cache', False):
            raise ValueError('Partial cache; complete prepare or explicitly enable allow_partial_cache for smoke runs.')
        if index['cache_contract'] != cache_contract(opt):
            raise ValueError('2D cache configuration mismatch.')
        names = index['samples'][:self.ds.get('max_samples')]
        self.folders = [cache/name for name in names]
        self.sample_keys = names
        self.bank_paths = [str(Path(self.split)/name) for name in names]
        if not self.folders:
            raise ValueError('Empty 2D dataset.')
        self.metadata = [read_json(f/'metadata.json') for f in self.folders]
        for meta in self.metadata:
            if meta['cache_contract'] != cache_contract(opt):
                raise ValueError('Sample cache contract mismatch.')
            if (require_target and not meta['has_target']) or (self.require_parameters and not meta['has_parameters']):
                raise ValueError('Required GT absent from cache.')
        self.times = torch.from_numpy(frame_times(opt['frame']['durations']))
        self.single_frame, self.k = True, 1
        self.geometry = torch.from_numpy(geometry_tokens(configured_geometry(opt), opt['world']['token_grid'], opt['world']['coordinate_scale_mm']))
        self.outer_active = training and opt['rsi'].get('outer', {}).get('enabled', False)
        self.outer_members = None

    def set_outer_members(self, members):
        self.outer_members = dict(members)

    def __len__(self):
        return len(self.folders)

    def __getitem__(self, index, frame_index=None):
        folder, meta = self.folders[index], self.metadata[index]
        def read(name, select=None):
            array = np.load(folder/(name+'.npy'), mmap_mode='r', allow_pickle=False)
            return np.array(array if select is None else array[select], copy=True)
        frame = (int(torch.randint(len(self.times), ()).item()) if self.training else 0) if frame_index is None else int(frame_index)
        if not 0 <= frame < len(self.times):
            raise IndexError('Input frame out of bounds.')
        a, full = read('A_counts', frame).astype(np.int64), read('full_counts', frame).astype(np.int64)
        image = read('image', frame)
        exposure = self.opt['frame']['durations'][frame]*self.opt['rsi']['verifier']['count_scale']
        rate = (a/(exposure*self.opt['rsi']['verifier']['update_fraction'])).astype(np.float32)
        scale = observed_scale(image, self.opt['cache']['percentile'])
        sino_scale = observed_scale(rate, self.opt['cache']['percentile'])
        result = dict(sample_index=index, sample_name=folder.name, geometry_hash=meta['geometry_hash'],
            region=self.opt['prepare'].get('region', 'single'), pixel_mm=float(self.opt['projection']['pixel_mm']),
            input_frame_index=frame, image=torch.from_numpy(image[None]/scale), scale=torch.tensor(scale),
            sino=torch.from_numpy(rate[None]), sino_scale=torch.tensor(sino_scale), geometry=self.geometry,
            heldout_counts=torch.from_numpy((full-a).astype(np.float64)), poisson_exposure=torch.tensor(float(exposure)),
            observed_times=self.times[frame:frame+1], query_times=self.times,
            query_indices=torch.arange(len(self.times)))
        if self.require_target:
            result['target'] = torch.from_numpy(read('target')/scale).float()
        if self.require_parameters:
            result['parameters'] = torch.from_numpy(read('parameters')).float()
            if meta['has_density']:
                result['density'] = torch.from_numpy(read('density')).float()
        selected = self.outer_active
        subset_mode = self.opt['rsi'].get('outer', {}).get('slices_per_subject') is not None
        if selected and subset_mode:
            if self.outer_members is None:
                raise ValueError('Activate the complete rotating bank before loading training samples.')
            selected = folder.name in self.outer_members
        if selected:
            root = Path(self.opt['rsi']['outer']['zstar_root'])/self.split/folder.name
            zstar = torch.load(root/'zstar.pt', map_location='cpu', weights_only=True)
            if not torch.is_tensor(zstar) or tuple(zstar.shape) != (1,6,*image.shape[-2:]) or not torch.isfinite(zstar).all():
                raise ValueError(f'{root}: invalid z* state.')
            zmeta = read_json(root/'metadata.json')
            if subset_mode and zmeta.get('experience_identity') != self.outer_members[folder.name]:
                raise ValueError(f'{root}: stale z* identity; restore the selected generation.')
            if zmeta.get('input_protocol') != 'A_only_osem_positive_percentile_2d':
                raise ValueError(f'{root}: incompatible z* input protocol; regenerate the bank.')
            result['rsi_zstar'] = zstar.float()
            # No accepted correction means no verified improvement to distill.
            result['rsi_zstar_valid'] = bool(zmeta['hcv']['accepted_steps'] > 0)
        return result


class MixedRegionDataset(Dataset):
    """One shuffled training pool; source splits stay intact and IDs are namespaced."""
    def __init__(self, opt, split_key, **kwargs):
        self.opt, self.ds = opt, opt['datasets'][split_key]
        self.split = self.ds.get('split', split_key)
        self.regions = region_options(opt)
        self.children = [SingleRegionDataset(child, split_key, **kwargs) for _, child in self.regions]
        self.single_frame, self.k, self.times = True, 1, self.children[0].times
        # Interleave before max_samples so a small smoke run covers multiple regions.
        self.items = [(r, i) for i in range(max(map(len, self.children)))
                      for r, child in enumerate(self.children) if i < len(child)]
        self.items = self.items[:self.ds.get('max_samples')]
        if not self.items:
            raise ValueError('Empty mixed 2D dataset.')
        self.folders = [self.children[r].folders[i] for r, i in self.items]
        self.metadata = [dict(self.children[r].metadata[i], region=self.regions[r][0]) for r, i in self.items]
        self.sample_keys = [f'{self.regions[r][0]}/{self.children[r].sample_keys[i]}' for r, i in self.items]
        self.bank_paths = [str(Path(self.regions[r][0])/self.split/self.children[r].sample_keys[i]) for r, i in self.items]

    @property
    def outer_active(self):
        return self.children[0].outer_active

    @outer_active.setter
    def outer_active(self, value):
        for child in self.children:
            child.outer_active = value

    def set_outer_members(self, members):
        for (region, _), child in zip(self.regions, self.children):
            prefix = region+'/'
            child.set_outer_members({key[len(prefix):]: value for key, value in members.items()
                                     if key.startswith(prefix)})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index, frame_index=None):
        r, i = self.items[index]
        batch = self.children[r].__getitem__(i, frame_index)
        batch.update(sample_index=index, sample_name=self.sample_keys[index])
        return batch


def PETVolumeDataset(opt, split_key, **kwargs):
    cls = MixedRegionDataset if opt['prepare'].get('sources') else SingleRegionDataset
    return cls(opt, split_key, **kwargs)


def single_subject(items):
    if len(items) != 1:
        raise ValueError('Expected one 2D sample.')
    return items[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('-opt', required=True)
    p.add_argument('--splits', default='train,val,test')
    p.add_argument('--max-samples', type=int)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--without-targets', action='store_true')
    args = p.parse_args()
    with open(args.opt, encoding='utf-8') as f:
        prepare_world(yaml.safe_load(f), args)
