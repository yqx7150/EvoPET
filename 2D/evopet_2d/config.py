"""Resolve named anatomical sources without changing their saved split or geometry."""
from copy import deepcopy
from pathlib import Path


def region_options(opt):
    sources = opt['prepare'].get('sources')
    if not sources:
        return [(opt['prepare'].get('region', 'single'), opt)]
    resolved, seen = [], set()
    for source in sources:
        name = source['name']
        if not name or name in ('.', '..') or '/' in name or '\\' in name or ':' in name or name in seen:
            raise ValueError('Source names must be unique directory names.')
        seen.add(name)
        child = deepcopy(opt)
        child['prepare'].pop('sources')
        child['prepare'].update(region=name, dataset_root=source['dataset_root'])
        child['prepare']['projection_version'] = source.get('projection_version', opt['prepare'].get('projection_version', ''))
        child['projection'].update(source['projection'])
        child['cache']['root'] = str(Path(opt['cache']['root']) / name)
        if child['rsi'].get('outer', {}).get('zstar_root'):
            child['rsi']['outer']['zstar_root'] = str(Path(child['rsi']['outer']['zstar_root']) / name)
        for ds in child['datasets'].values():
            ds['max_samples'] = None
        resolved.append((name, child))
    return resolved
