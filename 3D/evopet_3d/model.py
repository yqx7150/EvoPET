"""EvoPET 3D: Full world123 volumetric architecture with condition & axial-Z conditioning."""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .data import np_to_torch_f32
from .projector import Geometry2D, build_system_matrix

_LOGGER = logging.getLogger(__name__)
_FACT = tuple(float(math.factorial(i)) for i in range(12))


def _safe_gn(channels: int) -> nn.GroupNorm:
    groups = min(8, max(1, channels))
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def _gpu_observed_scale(tensor: torch.Tensor, percentile: float = 99.5) -> torch.Tensor:
    """Compute positive-voxel percentile entirely on-device without CPU sync."""
    flat = tensor.float().reshape(-1)
    pos = flat[flat > 0.0]
    n = int(pos.numel())
    if n == 0:
        return tensor.new_tensor(1.0, dtype=torch.float32)
    k = max(1, min(n, int(round((percentile / 100.0) * (n - 1))) + 1))
    return torch.kthvalue(pos, k).values.clamp_min(1e-4)


class BatchSliceProjector3D(nn.Module):
    """Exact differentiable slice-batched forward/adjoint projector via sparse CSR matrix."""

    def __init__(self, geometry: Geometry2D):
        super().__init__()
        self.geometry = geometry
        matrix = build_system_matrix(geometry)
        transpose = matrix.T.tocsr()
        for name, m in (("matrix", matrix), ("transpose", transpose)):
            self.register_buffer(
                name,
                torch.sparse_csr_tensor(
                    torch.tensor(m.indptr.astype(np.int64).tolist(), dtype=torch.int64),
                    torch.tensor(m.indices.astype(np.int64).tolist(), dtype=torch.int64),
                    np_to_torch_f32(m.data),
                    size=m.shape,
                ),
                persistent=False,
            )
        ones = torch.ones((1, geometry.angles, geometry.bins), dtype=torch.float32)
        sens = self.adjoint(ones).clamp_min(1e-8)
        self.register_buffer("sensitivity", sens)

    def forward(self, vol_zyx: torch.Tensor) -> torch.Tensor:
        """Project [D, Y, X] -> [D, angles, bins]."""
        g = self.geometry
        if vol_zyx.ndim != 3 or vol_zyx.shape[1:] != (g.size, g.size):
            raise ValueError(f"Expected [D, {g.size}, {g.size}], got {tuple(vol_zyx.shape)}")
        d = vol_zyx.shape[0]
        with torch.amp.autocast(device_type=vol_zyx.device.type, enabled=False):
            mat_xy_d = vol_zyx.float().permute(2, 1, 0).contiguous().reshape(g.size * g.size, d)
            sino = torch.sparse.mm(self.matrix, mat_xy_d).transpose(0, 1).contiguous()
        return sino.reshape(d, g.angles, g.bins)

    def adjoint(self, sino_dab: torch.Tensor) -> torch.Tensor:
        """Exact transpose backprojection [D, angles, bins] -> [D, Y, X]."""
        g = self.geometry
        if sino_dab.ndim != 3 or sino_dab.shape[1:] != (g.angles, g.bins):
            raise ValueError(f"Expected [D, {g.angles}, {g.bins}], got {tuple(sino_dab.shape)}")
        d = sino_dab.shape[0]
        with torch.amp.autocast(device_type=sino_dab.device.type, enabled=False):
            mat_ab_d = sino_dab.float().reshape(d, g.angles * g.bins).transpose(0, 1).contiguous()
            bp = torch.sparse.mm(self.transpose, mat_ab_d).reshape(g.size, g.size, d).permute(2, 1, 0).contiguous()
        return bp


class _FallbackPlainConvUNet3D(nn.Module):
    """Pure PyTorch 3D U-Net fallback when nnunetv2 is absent."""

    def __init__(self, in_ch: int, out_ch: int, widths: list[int]):
        super().__init__()
        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()

        def block(ci: int, co: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv3d(ci, co, 3, padding=1, bias=True),
                nn.InstanceNorm3d(co, eps=1e-5, affine=True),
                nn.LeakyReLU(inplace=True),
                nn.Conv3d(co, co, 3, padding=1, bias=True),
                nn.InstanceNorm3d(co, eps=1e-5, affine=True),
                nn.LeakyReLU(inplace=True),
            )

        prev = in_ch
        for idx, w in enumerate(widths):
            self.enc_blocks.append(block(prev, w))
            if idx < len(widths) - 1:
                self.downs.append(nn.Conv3d(w, w, 2, stride=2, bias=True))
            prev = w
        for idx in range(len(widths) - 1, 0, -1):
            hi, lo = widths[idx], widths[idx - 1]
            self.ups.append(nn.ConvTranspose3d(hi, lo, 2, stride=2, bias=True))
            self.dec_blocks.append(block(lo * 2, lo))
        self.head = nn.Conv3d(widths[0], out_ch, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for idx, blk in enumerate(self.enc_blocks):
            x = blk(x)
            if idx < len(self.downs):
                skips.append(x)
                x = self.downs[idx](x)
        for idx, (up, blk) in enumerate(zip(self.ups, self.dec_blocks)):
            x = up(x)
            skip = skips[-1 - idx]
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = blk(torch.cat([skip, x], dim=1))
        return self.head(x)


class NNUNetPETStateEncoder3D(nn.Module):
    """3D PlainConvUNet taking [1, 1, D, Y, X] + 2 time channels -> [1, 6, D, Y, X]."""

    def __init__(self, widths: list[int], bias_init: list[float] | None = None):
        super().__init__()
        widths = [int(w) for w in widths]
        n = len(widths)
        if n < 3 or min(widths) < 8:
            raise ValueError("Use at least three 3D nnU-Net stages of width >= 8.")

        self.using_official_nnunet = False
        self.divisors = [2 ** (n - 1)] * 3
        try:
            from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

            architecture = {
                "network_class_name": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
                "arch_kwargs": {
                    "n_stages": n,
                    "features_per_stage": widths,
                    "conv_op": "torch.nn.Conv3d",
                    "kernel_sizes": [[3, 3, 3]] * n,
                    "strides": [[1, 1, 1]] + [[2, 2, 2]] * (n - 1),
                    "n_conv_per_stage": [2] * n,
                    "n_conv_per_stage_decoder": [2] * (n - 1),
                    "conv_bias": True,
                    "norm_op": "torch.nn.InstanceNorm3d",
                    "norm_op_kwargs": {"eps": 1e-5, "affine": True},
                    "dropout_op": None,
                    "dropout_op_kwargs": None,
                    "nonlin": "torch.nn.LeakyReLU",
                    "nonlin_kwargs": {"inplace": True},
                },
                "_kw_requires_import": ["conv_op", "norm_op", "dropout_op", "nonlin"],
            }
            kwargs = architecture["arch_kwargs"]
            self.divisors = [math.prod(s[i] for s in kwargs["strides"]) for i in range(3)]
            self.network = get_network_from_plans(
                architecture["network_class_name"],
                kwargs,
                architecture["_kw_requires_import"],
                input_channels=3,
                output_channels=6,
                allow_init=True,
                deep_supervision=False,
            )
            self.using_official_nnunet = True
            if bias_init is not None:
                with torch.no_grad():
                    for head in self.network.decoder.seg_layers:
                        head.bias.copy_(torch.tensor(bias_init, dtype=head.bias.dtype))
        except ImportError:
            _LOGGER.warning("nnunetv2 unavailable; using pure-PyTorch FallbackPlainConvUNet3D.")
            self.network = _FallbackPlainConvUNet3D(3, 6, widths)
            if bias_init is not None:
                with torch.no_grad():
                    self.network.head.bias.copy_(torch.tensor(bias_init, dtype=self.network.head.bias.dtype))

    def forward(self, volume: torch.Tensor, time_2: torch.Tensor) -> torch.Tensor:
        if volume.ndim != 4 or volume.shape[0] != 1 or time_2.shape != (2,):
            raise ValueError(f"Expected volume [1,D,Y,X] and time [2], got {tuple(volume.shape)}, {tuple(time_2.shape)}.")
        if any(n % d for n, d in zip(volume.shape[-3:], self.divisors)):
            raise ValueError(f"Volume shape {tuple(volume.shape[-3:])} must be divisible by {self.divisors}.")
        timing = time_2.to(volume).view(1, 2, 1, 1, 1).expand(1, 2, *volume.shape[-3:])
        return self.network(torch.cat([volume[None], timing], dim=1))


class MultiCondition2TCMDecoder3D(nn.Module):
    """Exact analytical closed-form FP32 frame-integrated 2TCM with per-(tracer, protocol) learnable AIF.

    Accepts physical frame times in minutes (`query_times_phys: [Q, 2] = (mid_min, dur_min)`),
    supporting arbitrary scan start offsets and both bolus & continuous-infusion protocols.
    """

    def __init__(self, conditions: list[dict[str, str]], init_decay_rate: float = 0.001):
        super().__init__()
        if not conditions:
            raise ValueError("At least one (tracer, protocol) condition is required.")
        self.conditions = list(conditions)
        self.num_conds = len(self.conditions)

        nodes, weights = np.polynomial.legendre.leggauss(16)
        self.register_buffer("_nodes16", torch.tensor(nodes.tolist(), dtype=torch.float64), persistent=False)
        self.register_buffer("_weights16", torch.tensor((weights / 2.0).tolist(), dtype=torch.float64), persistent=False)

        l3_init: list[float] = []
        dl2_init: list[float] = []
        dl1_init: list[float] = []
        amps_init: list[list[float]] = []
        decay_init: list[float] = []

        raw_d_default = math.log(math.expm1(max(float(init_decay_rate), 1e-4)))
        for cond in self.conditions:
            proto = str(cond.get("protocol", "bolus")).lower()
            if "infusion" in proto:
                l3_init.append(math.log(0.002))
                dl2_init.append(math.log(0.04))
                dl1_init.append(math.log(0.15))
                amps_init.append([math.log(0.005), math.log(0.01), math.log(1.2)])
                decay_init.append(raw_d_default)
            else:
                l3_init.append(math.log(0.015))
                dl2_init.append(math.log(0.25))
                dl1_init.append(math.log(3.8))
                amps_init.append([math.log(6.0), math.log(0.35), math.log(0.20)])
                decay_init.append(raw_d_default)

        self.raw_l3 = nn.Parameter(torch.tensor(l3_init, dtype=torch.float32))
        self.raw_dl2 = nn.Parameter(torch.tensor(dl2_init, dtype=torch.float32))
        self.raw_dl1 = nn.Parameter(torch.tensor(dl1_init, dtype=torch.float32))
        self.raw_amps = nn.Parameter(torch.tensor(amps_init, dtype=torch.float32))
        self.raw_decay = nn.Parameter(torch.tensor(decay_init, dtype=torch.float32))

    def _plasma_params(self, cond_id: int | torch.Tensor) -> tuple[torch.Tensor, ...]:
        idx = int(cond_id.item()) if torch.is_tensor(cond_id) else int(cond_id)
        l3 = torch.exp(self.raw_l3[idx].double().clamp(-7.5, 2.0))
        l2 = l3 + torch.exp(self.raw_dl2[idx].double().clamp(-7.0, 3.5))
        l1 = l2 + torch.exp(self.raw_dl1[idx].double().clamp(-6.0, 4.0))
        amps = torch.exp(self.raw_amps[idx].double().clamp(-7.0, 6.0))
        decay = F.softplus(self.raw_decay[idx].double())
        return amps[0], amps[1], amps[2], l1, l2, l3, decay

    def _scalar_moments(self, beta: torch.Tensor, t_q: torch.Tensor, max_n: int) -> list[torch.Tensor]:
        eb = torch.exp(-beta * t_q) * self._weights16[None, :]
        res: list[torch.Tensor] = []
        tp = torch.ones_like(t_q)
        for n in range(max_n + 1):
            res.append((eb * tp).sum(dim=1))
            if n < max_n:
                tp = tp * t_q
        return res

    def forward(
        self,
        params: torch.Tensor,
        amplitude: torch.Tensor,
        query_times_phys: torch.Tensor,
        cond_id: int | torch.Tensor = 0,
    ) -> torch.Tensor:
        """params: [D, 5, H, W], amplitude: [D, 1, H, W], query_times_phys: [Q, 2] -> [D, Q, 1, H, W]."""
        with torch.amp.autocast(device_type=params.device.type, enabled=False):
            qt = query_times_phys[0] if query_times_phys.ndim == 3 else query_times_phys
            a1, a2, a3, l1, l2, l3, decay = self._plasma_params(cond_id)

            mid = qt[:, 0].double()
            dur = qt[:, 1].double().clamp_min(1e-4)
            ta = (mid - 0.5 * dur).clamp_min(0.0)
            tb = (mid + 0.5 * dur).clamp_min(1e-6)
            t_q = mid[:, None] + dur[:, None] * (self._nodes16[None, :] / 2.0)

            m1 = self._scalar_moments(l1 + decay, t_q, 8)
            m2 = self._scalar_moments(l2 + decay, t_q, 7)
            m3 = self._scalar_moments(l3 + decay, t_q, 7)
            cp_bar = (a1 * m1[1] - (a2 + a3) * m1[0] + a2 * m2[0] + a3 * m3[0]).clamp_min(0.0).float()

            def to_q32(x64: torch.Tensor) -> torch.Tensor:
                return x64.float()[None, :, None, None]

            tb_p = [tb.pow(k) for k in range(9)]
            c0_1 = [to_q32(m1[n + 1] / (_FACT[n + 1] * tb_p[n + 1])) for n in range(7)]
            c1_1 = [to_q32(m1[n + 2] / (_FACT[n + 2] * tb_p[n + 2])) for n in range(7)]
            c0_2 = [to_q32(m2[n + 1] / (_FACT[n + 1] * tb_p[n + 1])) for n in range(7)]
            c0_3 = [to_q32(m3[n + 1] / (_FACT[n + 1] * tb_p[n + 1])) for n in range(7)]

            m1_0, m1_1 = to_q32(m1[0]), to_q32(m1[1])
            m2_0 = to_q32(m2[0])
            m3_0 = to_q32(m3[0])

            ta32, tb32, dt32 = to_q32(ta), to_q32(tb), to_q32(dur)
            tb2_32 = to_q32(tb * tb)
            dec32 = decay.float()
            a1_32, a2_32, a3_32 = a1.float(), a2.float(), a3.float()
            l1_32, l2_32, l3_32 = l1.float(), l2.float(), l3.float()

            p = params.float()
            k1, k2, k3, k4, vb = p[:, 0:1], p[:, 1:2], p[:, 2:3], p[:, 3:4], p[:, 4:5]
            total = k2 + k3 + k4
            disc = (k2 - k4).square() + k3 * (k3 + 2.0 * (k2 + k4))
            root = disc.clamp_min(1e-10).sqrt()
            e1 = 0.5 * (total - root)
            e2 = 0.5 * (total + root)
            w1 = (k3 + k4 - e1) / root
            w2 = 1.0 - w1

            def j0_frame(alpha: torch.Tensor) -> torch.Tensor:
                u = -alpha * dt32
                near_u = u.abs() < 0.05
                safe_u = torch.where(near_u, torch.ones_like(u), u)
                phi1_t = 1.0 + u * (0.5 + u * ((1.0 / 6.0) + u * ((1.0 / 24.0) + u * (1.0 / 120.0))))
                phi1 = torch.where(near_u, phi1_t, torch.expm1(u) / safe_u)
                return torch.exp(-alpha * ta32) * phi1

            def f0_bar(
                rate: torch.Tensor,
                lam: torch.Tensor,
                m0: torch.Tensor,
                c0: list[torch.Tensor],
                j0_r: torch.Tensor,
            ) -> torch.Tensor:
                d = rate - lam
                x = d * tb32
                near = x.abs() < 0.40
                safe_d = torch.where(near, torch.ones_like(x), d)
                nx = -x
                t_val = c0[6]
                for n in range(5, -1, -1):
                    t_val = t_val * nx + c0[n]
                return torch.where(near, tb32 * t_val, (m0 - j0_r) / safe_d)

            def f0_f1_bar(
                rate: torch.Tensor,
                lam: torch.Tensor,
                m0: torch.Tensor,
                m1q: torch.Tensor,
                c0: list[torch.Tensor],
                c1: list[torch.Tensor],
                j0_r: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                d = rate - lam
                x = d * tb32
                near = x.abs() < 0.40
                safe_d = torch.where(near, torch.ones_like(x), d)
                nx = -x
                t0 = c0[6]
                for n in range(5, -1, -1):
                    t0 = t0 * nx + c0[n]
                f0 = torch.where(near, tb32 * t0, (m0 - j0_r) / safe_d)

                t1 = c1[6]
                for n in range(5, -1, -1):
                    t1 = t1 * nx + c1[n]
                f1 = torch.where(near, tb2_32 * t1, (d * m1q - m0 + j0_r) / (safe_d * safe_d))
                return f0, f1

            def conv_bar(rate: torch.Tensor) -> torch.Tensor:
                j0_r = j0_frame(rate + dec32)
                fast, fast_lin = f0_f1_bar(rate, l1_32, m1_0, m1_1, c0_1, c1_1, j0_r)
                slow = f0_bar(rate, l2_32, m2_0, c0_2, j0_r)
                tail = f0_bar(rate, l3_32, m3_0, c0_3, j0_r)
                return a1_32 * fast_lin - (a2_32 + a3_32) * fast + a2_32 * slow + a3_32 * tail

            ce = k1 * (w1 * conv_bar(e1) + w2 * conv_bar(e2))
            cpet = amplitude.float() * ((1.0 - vb) * ce + vb * cp_bar[None, :, None, None])
            return cpet.clamp_min(0.0)[:, :, None, :, :]


class RawSinoEncoder3D(nn.Module):
    """3D pooled sinogram + ray geometry + axial Z + time + condition token encoder."""

    def __init__(
        self,
        width: int,
        grid_3d: tuple[int, int, int],
        geometry: Geometry2D,
        coordinate_scale_mm: float,
        cond_dim: int,
    ):
        super().__init__()
        self.grid_3d = tuple(int(x) for x in grid_3d)
        self.cond_dim = int(cond_dim)
        theta = torch.arange(geometry.angles, dtype=torch.float32) * (math.pi / geometry.angles)
        radial = (torch.arange(geometry.bins, dtype=torch.float32) - (geometry.bins - 1) / 2.0) * geometry.detector_mm
        theta, radial = torch.meshgrid(theta, radial, indexing="ij")
        c, s = theta.cos(), theta.sin()
        desc = torch.stack(
            [
                radial * c / coordinate_scale_mm,
                radial * s / coordinate_scale_mm,
                s * s,
                c * c,
                -s * c,
            ],
            dim=0,
        )
        pooled_2d = F.adaptive_avg_pool2d(desc[None], self.grid_3d[1:])[0]
        self.register_buffer("ray_desc_2d", pooled_2d)
        in_dim = 9 + self.cond_dim
        self.net = nn.Sequential(nn.Linear(in_dim, width), nn.SiLU(), nn.Linear(width, width))

    def forward(
        self,
        sino_dab: torch.Tensor,
        time_2: torch.Tensor,
        scale: torch.Tensor | float,
        z_bounds: torch.Tensor,
        cond_emb: torch.Tensor,
    ) -> torch.Tensor:
        gz, ga, gb = self.grid_3d
        s_norm = (sino_dab / scale)[None, None]
        pooled = F.adaptive_avg_pool3d(s_norm, (gz, ga, gb))[0, 0]
        z0 = float(z_bounds[0].item()) * 2.0 - 1.0
        z1 = float(z_bounds[1].item()) * 2.0 - 1.0
        z_coord = torch.linspace(z0, z1, gz, device=sino_dab.device, dtype=pooled.dtype)[:, None, None].expand(gz, ga, gb)
        ray = self.ray_desc_2d[:, None].expand(5, gz, ga, gb).to(pooled.dtype).permute(1, 2, 3, 0)
        timing = time_2.to(pooled.dtype).view(1, 1, 1, 2).expand(gz, ga, gb, 2)
        c_feat = cond_emb.to(pooled.dtype).view(1, 1, 1, self.cond_dim).expand(gz, ga, gb, self.cond_dim)
        feat = torch.cat([pooled[..., None], z_coord[..., None], ray, timing, c_feat], dim=-1).reshape(-1, 9 + self.cond_dim)
        return self.net(feat)


class RayToVolumeAttention3D(nn.Module):
    """Cross-attention from an axial-Z & condition-encoded 3D query grid to sinogram tokens."""

    def __init__(self, width: int, query_grid_3d: tuple[int, int, int], cond_dim: int):
        super().__init__()
        self.grid_3d = tuple(int(x) for x in query_grid_3d)
        self.cond_dim = int(cond_dim)
        self.query = nn.Sequential(nn.Linear(5 + self.cond_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)

    def forward(
        self,
        tokens: torch.Tensor,
        shape_zyx: tuple[int, int, int],
        pixel_mm: float,
        coordinate_scale_mm: float,
        time_2: torch.Tensor,
        z_bounds: torch.Tensor,
        cond_emb: torch.Tensor,
    ) -> torch.Tensor:
        d, h, w = shape_zyx
        gz, gy, gx = self.grid_3d
        dtype, device = tokens.dtype, tokens.device
        z0 = float(z_bounds[0].item()) * 2.0 - 1.0
        z1 = float(z_bounds[1].item()) * 2.0 - 1.0
        zz = torch.linspace(z0, z1, gz, device=device, dtype=dtype)
        yy = torch.linspace(0, h - 1, gy, device=device, dtype=dtype)
        xx = torch.linspace(0, w - 1, gx, device=device, dtype=dtype)
        mz, my, mx = torch.meshgrid(zz, yy, xx, indexing="ij")
        pos_x = (mx - (w - 1) / 2.0) * pixel_mm / coordinate_scale_mm
        pos_y = (my - (h - 1) / 2.0) * pixel_mm / coordinate_scale_mm
        timing = time_2.to(dtype).view(1, 1, 1, 2).expand(gz, gy, gx, 2)
        c_feat = cond_emb.to(dtype).view(1, 1, 1, self.cond_dim).expand(gz, gy, gx, self.cond_dim)
        desc = torch.cat([torch.stack([pos_x, pos_y, mz], dim=-1), timing, c_feat], dim=-1).reshape(-1, 5 + self.cond_dim)
        q = self.query(desc)
        k = self.key(tokens)
        v = self.value(tokens)
        attended = F.scaled_dot_product_attention(q[None, None], k[None, None], v[None, None])[0, 0]
        coarse = attended.transpose(0, 1).reshape(1, -1, gz, gy, gx)
        return F.interpolate(coarse, size=(d, h, w), mode="trilinear", align_corners=False)


class GlobalContextStateRefiner3D(nn.Module):
    """FiLM-conditioned 3D state refiner with (tracer, protocol) embedding & axial-Z coordinate."""

    def __init__(self, width: int = 32, cond_dim: int = 16):
        super().__init__()
        self.width = int(width)
        self.cond_dim = int(cond_dim)
        ctx_in = 8 + self.cond_dim
        self.ctx_mlp = nn.Sequential(
            nn.Linear(ctx_in, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width * 2),
        )
        self.conv_in = nn.Sequential(
            nn.Conv3d(10, width, 3, padding=1, bias=False),
            _safe_gn(width),
            nn.SiLU(),
        )
        self.conv_out = nn.Sequential(
            nn.Conv3d(width, width, 3, padding=1, bias=False),
            _safe_gn(width),
            nn.SiLU(),
            nn.Conv3d(width, 6, 1),
        )
        nn.init.zeros_(self.conv_out[-1].weight)
        nn.init.zeros_(self.conv_out[-1].bias)

    def forward(
        self,
        state: torch.Tensor,
        obs_comp: torch.Tensor,
        time_2: torch.Tensor,
        vol_scale_log: torch.Tensor,
        z_bounds: torch.Tensor,
        z_plane: torch.Tensor,
        cond_emb: torch.Tensor,
    ) -> torch.Tensor:
        _, _, d, h, w = state.shape
        obs_m = obs_comp.float().mean()
        obs_s = obs_comp.float().std(unbiased=False).clamp_min(1e-5)
        obs_mx = obs_comp.float().amax()
        base_ctx = torch.stack(
            [
                vol_scale_log.to(state.dtype),
                obs_m.to(state.dtype),
                obs_s.to(state.dtype),
                obs_mx.to(state.dtype),
                time_2[0].to(state.dtype),
                time_2[1].to(state.dtype),
                z_bounds[0].to(state.dtype),
                z_bounds[1].to(state.dtype),
            ]
        )
        ctx = torch.cat([base_ctx, cond_emb.to(state.dtype)], dim=0).reshape(1, -1)
        gamma, beta = self.ctx_mlp(ctx).chunk(2, dim=1)
        gamma = (1.0 + 0.1 * torch.tanh(gamma)).view(1, self.width, 1, 1, 1)
        beta = (0.1 * beta).view(1, self.width, 1, 1, 1)

        t_plane = time_2.to(state.dtype).view(1, 2, 1, 1, 1).expand(1, 2, d, h, w)
        x = torch.cat([state, obs_comp[None].to(state.dtype), t_plane, z_plane.to(state.dtype)], dim=1)
        feat = self.conv_in(x) * gamma + beta
        return state + self.conv_out(feat)


class EvoPET3D(nn.Module):
    """Unified full 3D EvoPET model (world123) for single- or multi-condition dynamic PET."""

    def __init__(self, opt: dict[str, Any], conditions: list[dict[str, str]]):
        super().__init__()
        cfg, kin = opt["world"], opt["kinetic"]
        self.conditions = list(conditions)
        self.num_conds = len(self.conditions)
        self.cond_dim = int(cfg.get("cond_embed_dim", 16))

        self.variant = cfg.get("variant", "world123")
        if self.variant != "world123":
            raise ValueError("This release supports only the full EvoPET model (world.variant: 'world123').")
        self.use_sino = True
        self.causal = True
        self.same_frame_update_steps = int(cfg.get("same_frame_update_steps", 2))
        self.update_step = float(cfg.get("update_logit_step", 0.5))
        self.slice_chunk = int(cfg.get("slice_chunk", 64))
        self.query_chunk = int(cfg.get("query_chunk", 18))
        self.checkpoint_slices = bool(cfg.get("checkpoint_slices", False))

        self.cond_embed = nn.Embedding(self.num_conds, self.cond_dim)
        nn.init.normal_(self.cond_embed.weight, std=0.02)
        self.cond_state_bias = nn.Embedding(self.num_conds, 6)
        nn.init.zeros_(self.cond_state_bias.weight)

        self.backbone = NNUNetPETStateEncoder3D(
            cfg["nnunet_widths"],
            bias_init=kin.get("parameter_logit_bias_init"),
        )
        bounds = kin["parameter_upper"]
        if len(bounds) != 5 or min(bounds) <= 0:
            raise ValueError("Five positive kinetic parameter upper bounds required.")
        self.register_buffer("upper", torch.tensor([float(x) for x in bounds], dtype=torch.float32)[None, :, None, None])

        self.amp_log_min = float(kin.get("amplitude_log_min", -12.0))
        self.amp_log_max = float(kin.get("amplitude_log_max", 6.0))
        self.decoder = MultiCondition2TCMDecoder3D(
            conditions=self.conditions,
            init_decay_rate=float(kin.get("init_decay_rate", 0.001)),
        )

        proj_cfg = opt["projection"]
        self.geometry = Geometry2D(
            size=int(opt["prepare"]["image_shape_xyzt"][0]),
            pixel_mm=float(proj_cfg["pixel_mm"]),
            angles=int(proj_cfg["angles"]),
            bins=int(proj_cfg["bins"]),
            detector_mm=proj_cfg.get("detector_mm"),
        )
        self.coordinate_scale = float(cfg["coordinate_scale_mm"])
        self.scale_condition = nn.Linear(2, 6)
        nn.init.zeros_(self.scale_condition.weight)
        nn.init.zeros_(self.scale_condition.bias)

        self.use_refiner = bool(cfg.get("use_state_refiner", True))
        self.refiner = (
            GlobalContextStateRefiner3D(width=int(cfg.get("refiner_width", 32)), cond_dim=self.cond_dim)
            if self.use_refiner
            else None
        )

        width = int(cfg["sino_width"])
        token_grid_3d = tuple(int(v) for v in cfg["token_grid_3d"])
        query_grid_3d = tuple(int(v) for v in cfg["query_grid_3d"])
        self.projector = BatchSliceProjector3D(self.geometry)
        self.sino_encoder = RawSinoEncoder3D(
            width, token_grid_3d, self.geometry, self.coordinate_scale, self.cond_dim
        )
        self.attention = RayToVolumeAttention3D(width, query_grid_3d, self.cond_dim)
        self.sino_head = nn.Sequential(
            nn.Conv3d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(width, 6, 1),
        )
        nn.init.normal_(self.sino_head[-1].weight, std=float(cfg.get("sino_head_init_std", 0.001)))
        nn.init.zeros_(self.sino_head[-1].bias)
        self.residual_encoder = RawSinoEncoder3D(
            width, token_grid_3d, self.geometry, self.coordinate_scale, self.cond_dim
        )
        self.use_adjoint_feedback = bool(opt.get("rsi", {}).get("adjoint_feedback", True))
        self.feedback_clip = float(opt.get("rsi", {}).get("feedback_clip", 5.0))
        channels = 6 + 1 + 1 + 2 * width + 2 + 1 + int(self.use_adjoint_feedback)
        self.update_in = nn.Sequential(nn.Conv3d(channels, width, 3, padding=1), nn.SiLU())
        self.update_film = nn.Linear(self.cond_dim, width * 2)
        nn.init.zeros_(self.update_film.weight)
        nn.init.zeros_(self.update_film.bias)
        self.update_out = nn.Sequential(
            nn.Conv3d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(width, 6, 1),
        )
        nn.init.normal_(self.update_out[-1].weight, std=0.001)
        nn.init.zeros_(self.update_out[-1].bias)

    def _run_ckpt(self, fn: Any, *args: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled() and self.checkpoint_slices:
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def physical(self, state_3d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s_dyx = state_3d[0].permute(1, 0, 2, 3).contiguous()
        params = s_dyx[:, :5].sigmoid() * self.upper
        log_amp = s_dyx[:, 5:6].clamp(self.amp_log_min, self.amp_log_max)
        amplitude = (torch.exp(log_amp) - math.exp(self.amp_log_min)).clamp_min(0.0)
        return params, amplitude

    def render(
        self,
        state_3d: torch.Tensor,
        query_times_phys: torch.Tensor,
        cond_id: int | torch.Tensor = 0,
    ) -> torch.Tensor:
        """Render [Q, D, H, W] normalized PET sequence using physical frame times (minutes) and cond_id."""
        d = state_3d.shape[2]
        q_total = query_times_phys.shape[0]

        def decode_block(s_blk: torch.Tensor, qt: torch.Tensor) -> torch.Tensor:
            p_b, a_b = self.physical(s_blk)
            if qt.shape[0] <= self.query_chunk:
                return self.decoder(p_b, a_b, qt, cond_id=cond_id)[:, :, 0].permute(1, 0, 2, 3).contiguous()
            q_parts = [
                self.decoder(p_b, a_b, qt[q0 : q0 + self.query_chunk], cond_id=cond_id)[:, :, 0]
                for q0 in range(0, qt.shape[0], self.query_chunk)
            ]
            return torch.cat(q_parts, dim=1).permute(1, 0, 2, 3).contiguous()

        if d <= self.slice_chunk and q_total <= self.query_chunk and not (
            self.training and torch.is_grad_enabled() and self.checkpoint_slices
        ):
            return decode_block(state_3d, query_times_phys)

        chunks_z = []
        for z0 in range(0, d, self.slice_chunk):
            sub_state = state_3d[:, :, z0 : min(z0 + self.slice_chunk, d)]
            if q_total <= self.query_chunk:
                chunks_z.append(self._run_ckpt(decode_block, sub_state, query_times_phys))
            else:
                q_blocks = [
                    self._run_ckpt(decode_block, sub_state, query_times_phys[q0 : q0 + self.query_chunk])
                    for q0 in range(0, q_total, self.query_chunk)
                ]
                chunks_z.append(torch.cat(q_blocks, dim=0))
        return torch.cat(chunks_z, dim=1)

    def load_pretrained_3d_backbone(self, ckpt_path: str | Path, param_key: str = "params") -> dict[str, Any]:
        """Warm-start 3D nnU-Net backbone tensors matching shapes from a pretrained 3D checkpoint."""
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = saved[param_key] if isinstance(saved, dict) and param_key in saved else saved
        own = self.backbone.state_dict()
        matched_sd = {}
        skipped = []
        for k, v in sd.items():
            if not k.startswith("backbone."):
                continue
            sub_k = k[len("backbone.") :]
            if sub_k in own and own[sub_k].shape == v.shape:
                matched_sd[sub_k] = v
            else:
                skipped.append(sub_k)
        self.backbone.load_state_dict(matched_sd, strict=False)
        return {"backbone_matched": len(matched_sd), "backbone_skipped": len(skipped)}

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        obs = batch["obs"]
        times_norm = batch["observed_times"]
        times_phys = batch["observed_times_phys"]
        cond_id = batch["cond_id"]
        z_bounds = batch["z_bounds"]

        if obs.ndim != 4 or obs.shape[0] != 1:
            raise ValueError(f"Expected obs [1, D, H, W], got {tuple(obs.shape)}")
        _, d, h, w = obs.shape
        shape_zyx = (d, h, w)
        time_2 = times_norm[0]
        obs_comp = torch.log1p(obs.clamp_min(0.0))

        cid_t = cond_id if torch.is_tensor(cond_id) else torch.tensor(int(cond_id), dtype=torch.long, device=obs.device)
        cond_emb = self.cond_embed(cid_t)
        cond_bias = self.cond_state_bias(cid_t).view(1, 6, 1, 1, 1)

        z_lin = torch.linspace(
            float(z_bounds[0].item()), float(z_bounds[1].item()), d, device=obs.device, dtype=obs.dtype
        )
        z_plane = z_lin.view(1, 1, d, 1, 1).expand(1, 1, d, h, w)

        vol_scale_log = batch["scale"].reshape(()).clamp_min(1e-8).log()
        with torch.no_grad():
            sino = self.projector(obs[0]).clamp_min(0.0)
            sino_scale = _gpu_observed_scale(sino, 99.5)
        scales = torch.stack([vol_scale_log, sino_scale.log()]).reshape(1, 2)

        state = self._run_ckpt(self.backbone, obs_comp, time_2)
        state = state + self.scale_condition(scales).view(1, 6, 1, 1, 1) + cond_bias.to(state.dtype)
        if self.refiner is not None:
            state = self.refiner(state, obs_comp, time_2, vol_scale_log, z_bounds, z_plane, cond_emb)

        tokens = self.sino_encoder(sino, time_2, sino_scale, z_bounds, cond_emb)
        obs_att = self.attention(
            tokens, shape_zyx, float(self.geometry.pixel_mm), self.coordinate_scale, time_2, z_bounds, cond_emb
        )
        state = state + self.sino_head(obs_att)

        history, candidates, prior_losses = [state], [], []
        if self.same_frame_update_steps == 0:
            return {
                "state": state,
                "prefix_states": history,
                "candidate_states": candidates,
                "prior_sino_losses": prior_losses,
                "sino": sino,
                "sino_scale": sino_scale,
                "cond_id": cid_t,
            }

        time_plane = time_2.to(state.dtype).view(1, 2, 1, 1, 1).expand(1, 2, d, h, w)
        obs_comp_5d = obs_comp[None].to(state.dtype)
        z_plane_s = z_plane.to(state.dtype)
        u_gamma, u_beta = self.update_film(cond_emb.to(state.dtype)).chunk(2, dim=0)
        u_gamma = (1.0 + 0.1 * torch.tanh(u_gamma)).view(1, -1, 1, 1, 1)
        u_beta = (0.1 * u_beta).view(1, -1, 1, 1, 1)

        for _ in range(self.same_frame_update_steps):
            prior_norm = self.render(state, times_phys, cond_id=cid_t)[0]
            projected = self.projector(prior_norm)
            residual = (sino - projected) / sino_scale
            prior_losses.append(residual.abs().mean())

            res_tokens = self.residual_encoder(residual, time_2, 1.0, z_bounds, cond_emb)
            res_att = self.attention(
                res_tokens, shape_zyx, float(self.geometry.pixel_mm), self.coordinate_scale, time_2, z_bounds, cond_emb
            )
            pieces = [
                state,
                obs_comp_5d,
                torch.log1p(prior_norm.clamp_min(0.0))[None, None].to(state.dtype),
                obs_att.to(state.dtype),
                res_att.to(state.dtype),
                time_plane,
                z_plane_s,
            ]
            if self.use_adjoint_feedback:
                bp = (self.projector.adjoint(residual) / self.projector.sensitivity).clamp(
                    -self.feedback_clip, self.feedback_clip
                )
                pieces.append(bp[None, None].to(state.dtype))
            upd_in = torch.cat(pieces, dim=1)
            h_upd = self.update_in(upd_in) * u_gamma + u_beta
            delta = self.update_out(h_upd)
            candidate = state + self.update_step * torch.tanh(delta)
            if not torch.isfinite(candidate).all():
                raise FloatingPointError("Nonfinite 3D RSI candidate state.")
            candidates.append(candidate)
            state = candidate
            history.append(state)

        return {
            "state": state,
            "prefix_states": history,
            "candidate_states": candidates,
            "prior_sino_losses": prior_losses,
            "sino": sino,
            "sino_scale": sino_scale,
            "cond_id": cid_t,
        }
