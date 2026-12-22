"""Matched 2D parallel-ray projector/adjoint and emission OSEM.

XYZ convention: image [X,Y,(T)], sinogram [angle,radial_bin,(T)].
P stores exact chord lengths (mm) through piecewise-constant square pixels.
This is an idealized non-TOF emission geometry, without attenuation/scatter/PSF.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class Geometry2D:
    size: int = 128
    pixel_mm: float = 2.
    angles: int = 180
    bins: int = 185
    detector_mm: float | None = None

    def __post_init__(self):
        if self.detector_mm is None:
            object.__setattr__(self, 'detector_mm', self.pixel_mm)
        if (min(self.size,self.angles,self.bins)<1 or
            not all(math.isfinite(x) and x>0 for x in (self.pixel_mm,self.detector_mm))):
            raise ValueError('Positive dimensions/spacings required.')
        if self.bins*self.detector_mm < math.sqrt(2)*self.size*self.pixel_mm:
            raise ValueError('Detector coverage must span the image diagonal.')

    def metadata(self):
        return dict(**asdict(self),type='parallel_ray_chord_2d_v1',image_axes='XYT',
                    sino_axes='ART',angle_start_rad=0.,angle_stop_exclusive_rad=math.pi,
                    radial_origin_mm=-(self.bins-1)*self.detector_mm/2,
                    image_center_mm=[0.,0.],coefficient_unit='mm',
                    attenuation=False,scatter=False,randoms=False,tof=False,psf=False)


def build_system_matrix(g):
    """Trace intersections with grid planes; rows are angle-major/radial-minor."""
    n=g.size
    edges=(np.arange(n+1)-n/2)*g.pixel_mm
    columns=[]
    values=[]
    indptr=[0]
    for angle in np.arange(g.angles)*np.pi/g.angles:
        normal=np.array([np.cos(angle),np.sin(angle)])
        direction=np.array([-np.sin(angle),np.cos(angle)])
        for radial in (np.arange(g.bins)-(g.bins-1)/2)*g.detector_mm:
            origin=radial*normal
            enter,leave=-np.inf,np.inf
            for axis in range(2):
                if abs(direction[axis])<1e-12:
                    if origin[axis]<edges[0] or origin[axis]>=edges[-1]:
                        enter,leave=1.,0.
                        break
                else:
                    bounds=(edges[[0,-1]]-origin[axis])/direction[axis]
                    enter=max(enter,float(bounds.min()))
                    leave=min(leave,float(bounds.max()))
            if leave>enter:
                cuts=[np.array([enter,leave])]
                for axis in range(2):
                    if abs(direction[axis])>1e-12:
                        ts=(edges-origin[axis])/direction[axis]
                        cuts.append(ts[(ts>enter)&(ts<leave)])
                ts=np.unique(np.concatenate(cuts))
                lengths=np.diff(ts)
                keep=lengths>g.pixel_mm*1e-10
                mids=(ts[:-1]+ts[1:])/2
                positions=origin[None,:]+mids[:,None]*direction
                indices=np.floor((positions-edges[0])/g.pixel_mm).astype(np.int64)
                valid=keep & ((indices>=0)&(indices<n)).all(axis=1)
                columns.extend((indices[valid,0]*n+indices[valid,1]).tolist())
                values.extend(lengths[valid].tolist())
            indptr.append(len(values))
    matrix=csr_matrix((np.array(values,dtype=np.float32),np.array(columns,dtype=np.int32),
                       np.array(indptr,dtype=np.int32)),shape=(g.angles*g.bins,n*n))
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


class Projector2D:
    """SciPy reference backend, with frame-batched forward/backproject/OSEM."""
    def __init__(self,geometry,subsets=6):
        if not 1<=subsets<=geometry.angles:
            raise ValueError('Subsets must lie between 1 and number of angles.')
        self.geometry=geometry
        self.matrix=build_system_matrix(geometry)
        self.adjoint=self.matrix.T.tocsr()
        all_rows=np.arange(geometry.angles*geometry.bins).reshape(geometry.angles,geometry.bins)
        self.rows=[all_rows[s::subsets].reshape(-1) for s in range(subsets)]
        self.parts=[self.matrix[rows].tocsr() for rows in self.rows]
        self.transposes=[p.T.tocsr() for p in self.parts]
        self.sensitivities=[np.asarray(p.sum(axis=0)).reshape(-1,1) for p in self.parts]

    def forward(self,image):
        x=np.asarray(image,dtype=np.float32)
        g=self.geometry
        if x.ndim not in (2,3) or x.shape[:2]!=(g.size,g.size):
            raise ValueError('Image must have shape [X,Y] or [X,Y,T].')
        result=(self.matrix@x.reshape(g.size*g.size,-1)).reshape(g.angles,g.bins,-1)
        return result[:,:,0] if x.ndim==2 else result

    def backproject(self,sino):
        y=np.asarray(sino,dtype=np.float32)
        g=self.geometry
        if y.ndim not in (2,3) or y.shape[:2]!=(g.angles,g.bins):
            raise ValueError('Sinogram must have shape [angles,bins] or [angles,bins,T].')
        result=(self.adjoint@y.reshape(g.angles*g.bins,-1)).reshape(g.size,g.size,-1)
        return result[:,:,0] if y.ndim==2 else result

    def osem(self,counts,exposure,iterations=4):
        y,e,squeeze=validate_osem_inputs(counts,exposure,self.geometry,iterations)
        # A-only initialization; no clean image, full counts, B or ROI mask.
        activity=y/e
        initial=activity.sum(axis=0)/max(float(self.matrix.sum()),1e-12)
        x=np.broadcast_to(initial,(self.geometry.size**2,len(initial))).copy()
        for _ in range(iterations):
            for rows,p,pt,sensitivity in zip(self.rows,self.parts,self.transposes,self.sensitivities):
                prediction=p@x
                correction=pt@(activity[rows]/np.maximum(prediction,1e-12))
                x*=np.divide(correction,sensitivity,out=np.zeros_like(correction),where=sensitivity>0)
        result=x.reshape(self.geometry.size,self.geometry.size,-1)
        return result[:,:,0] if squeeze else result


def validate_osem_inputs(counts,exposure,g,iterations):
    y=np.asarray(counts)
    if y.ndim not in (2,3) or y.shape[:2]!=(g.angles,g.bins):
        raise ValueError('Invalid count shape.')
    if not np.isfinite(y).all() or (y<0).any() or iterations<1:
        raise ValueError('Finite nonnegative data and positive iterations required.')
    squeeze=y.ndim==2
    y=y.reshape(g.angles*g.bins,-1).astype(np.float32)
    e=np.broadcast_to(np.asarray(exposure,dtype=np.float32),(y.shape[1],))
    if not np.isfinite(e).all() or (e<=0).any():
        raise ValueError('Positive finite exposure per frame required.')
    return y,e,squeeze


class TorchProjector2D:
    """PyTorch CSR operations; tensors stay on device for full OSEM loop.

    forward/backproject accept device float32 tensors and retain autograd.
    Sparse matrices are constant. Geometry and OSEM agree with SciPy backend.
    """
    def __init__(self,reference,device='cuda'):
        import torch
        self.torch=torch
        self.geometry=reference.geometry
        self.device=torch.device(device)
        def convert(m):
            return torch.sparse_csr_tensor(
                torch.from_numpy(m.indptr.astype(np.int64)).to(self.device),
                torch.from_numpy(m.indices.astype(np.int64)).to(self.device),
                torch.from_numpy(m.data).to(self.device),size=m.shape,device=self.device)
        self.matrix=convert(reference.matrix)
        self.adjoint=convert(reference.adjoint)
        self.rows=[torch.as_tensor(r,device=self.device) for r in reference.rows]
        self.parts=[convert(m) for m in reference.parts]
        self.transposes=[convert(m) for m in reference.transposes]
        self.sensitivities=[torch.as_tensor(s,device=self.device) for s in reference.sensitivities]
        self.matrix_sum=float(reference.matrix.sum())

    def forward(self,image):
        g=self.geometry
        if image.ndim not in (2,3) or tuple(image.shape[:2])!=(g.size,g.size):
            raise ValueError('Image must be [X,Y] or [X,Y,T].')
        result=self.torch.sparse.mm(self.matrix,image.reshape(g.size*g.size,-1)).reshape(g.angles,g.bins,-1)
        return result[:,:,0] if image.ndim==2 else result

    def backproject(self,sino):
        g=self.geometry
        if sino.ndim not in (2,3) or tuple(sino.shape[:2])!=(g.angles,g.bins):
            raise ValueError('Sinogram must be [angles,bins] or [angles,bins,T].')
        result=self.torch.sparse.mm(self.adjoint,sino.reshape(g.angles*g.bins,-1)).reshape(g.size,g.size,-1)
        return result[:,:,0] if sino.ndim==2 else result

    def osem(self,counts,exposure,iterations=4):
        t=self.torch
        data,e,squeeze=validate_osem_inputs(counts,exposure,self.geometry,iterations)
        with t.no_grad():
            activity=t.as_tensor(data,device=self.device)/t.as_tensor(e,device=self.device)
            x=(activity.sum(0)/max(self.matrix_sum,1e-12)).expand(self.geometry.size**2,-1).clone()
            for _ in range(iterations):
                for rows,p,pt,s in zip(self.rows,self.parts,self.transposes,self.sensitivities):
                    prediction=t.sparse.mm(p,x)
                    correction=t.sparse.mm(pt,activity[rows]/prediction.clamp_min(1e-12))
                    x*=t.where(s>0,correction/s.clamp_min(1e-12),0.)
            result=x.reshape(self.geometry.size,self.geometry.size,-1).cpu().numpy()
        return result[:,:,0] if squeeze else result


def poisson_split(expected_activity,durations,count_scale,fraction,seed):
    """Sample full integer counts, then binomial-thin. No image-domain noise."""
    if not math.isfinite(count_scale) or count_scale<=0 or not 0<fraction<1:
        raise ValueError('Positive count_scale and 0<fraction<1 required.')
    sino=np.asarray(expected_activity,dtype=np.float64)
    durations=np.asarray(durations,dtype=np.float64)
    if (sino.ndim!=3 or durations.shape!=(sino.shape[-1],) or
        not np.isfinite(sino).all() or (sino<0).any() or
        not np.isfinite(durations).all() or (durations<=0).any()):
        raise ValueError('Invalid activity or durations.')
    rng=np.random.default_rng(seed)
    full=rng.poisson(sino*(count_scale*durations)).astype(np.int64)
    a=rng.binomial(full,fraction).astype(np.int64)
    return full,a
