"""2D matched chord-length projection and its exact transpose, in PyTorch."""
import hashlib
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .projector import Geometry2D, build_system_matrix
from .config import region_options


def configured_geometry(opt):
    p = opt['projection']
    return Geometry2D(size=opt['prepare']['image_shape_xyzt'][0],
                      pixel_mm=float(p['pixel_mm']), angles=int(p['angles']),
                      bins=int(p['bins']), detector_mm=p.get('detector_mm'))


def geometry_signature(g):
    return hashlib.sha256(json.dumps(g.metadata(), sort_keys=True).encode()).hexdigest()


def configured_geometries(opt):
    return {name: configured_geometry(child) for name, child in region_options(opt)}


def geometry_contract(opt):
    hashes = {name: geometry_signature(g) for name, g in configured_geometries(opt).items()}
    return hashes if opt['prepare'].get('sources') else next(iter(hashes.values()))


def sample_projector(projector, batch):
    return projector[batch['geometry_hash']] if isinstance(projector, dict) else projector


def geometry_tokens(g, grid, coordinate_scale_mm):
    if len(grid) != 2 or any(v < 1 or v > n for v, n in zip(grid, (g.angles, g.bins))):
        raise ValueError('2D token grid must fit angle/radial axes.')
    theta = torch.arange(g.angles) * (np.pi / g.angles)
    radial = (torch.arange(g.bins) - (g.bins - 1) / 2) * g.detector_mm
    theta, radial = torch.meshgrid(theta, radial, indexing='ij')
    c, s = theta.cos(), theta.sin()
    desc = torch.stack([radial*c/coordinate_scale_mm, radial*s/coordinate_scale_mm,
                        s*s, c*c, -s*c])
    return F.adaptive_avg_pool2d(desc[None], grid)[0].flatten(1).T.numpy()


class PETForwardProjector(nn.Module):
    def __init__(self, geometry):
        super().__init__()
        self.geometry = geometry
        matrix = build_system_matrix(geometry)
        for name, m in [('matrix', matrix), ('transpose', matrix.T.tocsr())]:
            self.register_buffer(name, torch.sparse_csr_tensor(
                torch.from_numpy(m.indptr.astype(np.int64)),
                torch.from_numpy(m.indices.astype(np.int64)),
                torch.from_numpy(m.data), size=m.shape))

    def forward(self, image):
        g = self.geometry
        if tuple(image.shape) != (1, g.size, g.size):
            raise ValueError('Projector expects one YX plane [1,Y,X].')
        xy = image[0].T.contiguous().reshape(-1, 1).float()
        return torch.sparse.mm(self.matrix, xy).reshape(g.angles, g.bins)

    def adjoint(self, sino):
        g = self.geometry
        if tuple(sino.shape) != (g.angles, g.bins):
            raise ValueError('Adjoint expects [angle,radial_bin].')
        xy = torch.sparse.mm(self.transpose, sino.reshape(-1, 1).float())
        return xy.reshape(g.size, g.size).T.contiguous()[None]


class RawSinoEncoder(nn.Module):
    def __init__(self, width, grid):
        super().__init__()
        self.grid = tuple(grid)
        self.net = nn.Sequential(nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, sino, geometry, times, scale):
        if sino.ndim == 2:
            sino = sino[None]
        measured = F.adaptive_avg_pool2d((sino/scale)[:, None], self.grid).flatten(2).transpose(1, 2)
        k, n, _ = measured.shape
        return self.net(torch.cat([measured, geometry[None].expand(k, n, 5),
                                   times[:, None].expand(k, n, 2)], -1))
