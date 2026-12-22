"""EvoPET 2D: Single-plane nnU-Net proposal, kinetic decoder, and HCV-gated recursive dual-domain updates."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .nnunet import NNUNetPETStateEncoder2D
from .kinetic import Analytical2TCMDecoder
from .geometry import RawSinoEncoder, sample_projector
from .rsi import accept_candidate, poisson_deviance_score
from .training_utils import performance_options


class RayToImageAttention(nn.Module):
    def __init__(self, width, grid):
        super().__init__()
        self.grid = grid
        self.query = nn.Sequential(nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width))
        self.key, self.value = nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, tokens, shape, pixel_mm, coordinate_scale, time):
        h, w = shape
        yy, xx = torch.meshgrid(torch.linspace(0, h-1, self.grid, device=tokens.device),
                                torch.linspace(0, w-1, self.grid, device=tokens.device), indexing='ij')
        pos = torch.stack([(xx-(w-1)/2)*pixel_mm, (yy-(h-1)/2)*pixel_mm], -1)/coordinate_scale
        descriptor = torch.cat([pos, time.expand(self.grid, self.grid, 2)], -1)
        q = self.query(descriptor.reshape(1, -1, 4))
        k, v = self.key(tokens), self.value(tokens)
        fused = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        return F.interpolate(fused.transpose(1, 2).reshape(1, -1, self.grid, self.grid),
                             size=shape, mode='bilinear', align_corners=False)


class PETWorldModel(nn.Module):
    tracer = 'analytical'

    def __init__(self, opt):
        super().__init__()
        cfg, kin = opt['world'], opt['kinetic']
        if cfg['backbone'] != 'nnunetv2_2d' or not cfg.get('random_single_frame'):
            raise ValueError('This entry point requires nnunetv2_2d and random_single_frame.')
        self.variant = cfg.get('variant', 'world123')
        if self.variant != 'world123':
            raise ValueError("This release supports only the full EvoPET model (world.variant: 'world123').")
        self.use_sino, self.causal = True, True
        self.random_single_frame = True
        self.rsi = opt['rsi']
        if self.rsi['verifier']['mode'] != 'poisson_thinning':
            raise ValueError('2D EvoPET requires poisson_thinning HCV with saved Poisson A/B counts.')
        self.verifier_enabled = True
        self.same_frame_update_steps = int(cfg['same_frame_update_steps'])
        self.update_step = float(cfg['update_logit_step'])
        if self.same_frame_update_steps < 0 or self.update_step <= 0:
            raise ValueError('Invalid RSI step count/size.')
        self.checkpoint_slices = bool(cfg.get('checkpoint_slices', False))
        self.query_chunk = int(self.rsi.get('sequence_query_chunk', 2))
        perf = performance_options(opt)
        self.checkpoint_slices = bool(perf.get('decoder_checkpoint', self.checkpoint_slices))
        self.query_chunk = int(perf.get('decoder_query_chunk', self.query_chunk))
        self.reuse_inference_projection = bool(perf.get('reuse_inference_projection', False))
        if self.query_chunk < 1:
            raise ValueError('sequence_query_chunk must be positive.')
        self.backbone = NNUNetPETStateEncoder2D(cfg['nnunet_widths'], kin.get('parameter_logit_bias_init'),
                                              cfg.get('nnunet_plans'), cfg.get('nnunet_configuration', '2d'))
        self.register_buffer('upper', torch.tensor(kin['parameter_upper'])[None, :, None, None])
        self.density_bounds = kin['density_bounds']
        if (len(kin['parameter_upper']) != 5 or min(kin['parameter_upper']) <= 0 or
                not 0 < self.density_bounds[0] < self.density_bounds[1]):
            raise ValueError('Invalid kinetic parameter/density bounds.')
        self.tracer = str(kin.get('tracer', 'analytical')).lower()
        self.uses_region_input = self.tracer == 'table'
        if self.uses_region_input:
            from .kinetic_table import Tabulated2TCMDecoder
            self.decoder = Tabulated2TCMDecoder(opt['frame']['durations'], kin)
        elif self.tracer == 'analytical':
            self.decoder = Analytical2TCMDecoder(opt['frame']['durations'], kin.get('quadrature_points', 16),
                                                 kin.get('decay_half_life_min', 109.8),
                                                 optimized=bool(perf.get('optimized_kinetics', False)))
        else:
            raise ValueError(f'Unknown kinetic.tracer: {self.tracer} (expected "analytical" or "table").')
        self.pixel_mm = float(opt['projection']['pixel_mm'])
        self.coordinate_scale = float(cfg['coordinate_scale_mm'])
        self.scale_condition = nn.Linear(2, 6)
        nn.init.zeros_(self.scale_condition.weight)
        nn.init.zeros_(self.scale_condition.bias)
        width = int(cfg['sino_width'])
        self.sino_encoder = RawSinoEncoder(width, cfg['token_grid'])
        self.attention = RayToImageAttention(width, int(cfg['query_grid']))
        self.sino_head = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.SiLU(), nn.Conv2d(width, 6, 1))
        nn.init.normal_(self.sino_head[-1].weight, std=float(cfg.get('sino_head_init_std', .001)))
        nn.init.zeros_(self.sino_head[-1].bias)
        self.residual_encoder = RawSinoEncoder(width, cfg['token_grid'])
        self.use_adjoint_feedback = bool(self.rsi.get('adjoint_feedback', True))
        channels = 6 + 1 + 1 + 2*width + 2 + int(self.use_adjoint_feedback)
        self.update = nn.Sequential(nn.Conv2d(channels, width, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(width, width, 3, padding=1), nn.SiLU(), nn.Conv2d(width, 6, 1))
        nn.init.normal_(self.update[-1].weight, std=.001)
        nn.init.zeros_(self.update[-1].bias)

    def physical(self, state):
        lo, hi = self.density_bounds
        return state[:, :5].sigmoid()*self.upper, lo+(hi-lo)*state[:, 5:6].sigmoid()

    def render(self, state, times, region=None):
        # [Q,1,Y,X]; singleton channel retained for existing loss/metric helpers.
        def decode(s, t):
            params, density = self.physical(s)
            if self.uses_region_input:
                return self.decoder(params, density, t[None], region)[0]
            return self.decoder(params, density, t[None])[0]
        outputs = []
        for start in range(0, len(times), self.query_chunk):
            t = times[start:start+self.query_chunk]
            if self.training and self.checkpoint_slices and torch.is_grad_enabled():
                outputs.append(checkpoint(decode, state, t, use_reentrant=False))
            else:
                outputs.append(decode(state, t))
        return torch.cat(outputs)

    def features(self, tokens, shape, time, pixel_mm):
        return self.attention(tokens, shape, pixel_mm, self.coordinate_scale, time)

    def forward(self, batch, projector=None):
        projector = sample_projector(projector, batch)
        pixel_mm = batch.get('pixel_mm', self.pixel_mm)
        image, times = batch['image'], batch['observed_times']
        if image.ndim != 4 or image.shape[:2] != (1, 1):
            raise ValueError('Expected one normalized A-only OSEM plane [1,1,Y,X].')
        time, shape = times[0], image.shape[-2:]
        scales = [batch['scale'].log(), batch['sino_scale'].log()]
        state = self.backbone(image, time)
        state = state + self.scale_condition(torch.stack(scales)[None]).reshape(1, 6, 1, 1)
        tokens = self.sino_encoder(batch['sino'], batch['geometry'], times, batch['sino_scale'])
        obs = self.features(tokens, shape, time, pixel_mm)
        state = state + self.sino_head(obs)
        history, candidates, prior_losses, trace = [state], [], [], []
        active = self.verifier_enabled
        status = dict(mode='poisson_thinning', active=active, max_steps=self.same_frame_update_steps,
                      accepted_steps=0, attempted_steps=0, stop_reason='max_steps',
                      independent_observation=True, full_measurement_proposal=False, trace=trace)
        if not self.same_frame_update_steps:
            status['stop_reason'] = 'zero_steps'
        if self.same_frame_update_steps and projector is None:
            raise ValueError('RSI requires the matching 2D projector.')
        cfg = self.rsi['verifier']
        current_score = None
        sensitivity = None
        if self.use_adjoint_feedback and self.same_frame_update_steps:
            sensitivity = projector.adjoint(torch.ones_like(batch['sino'][0])).clamp_min(1e-8)
        cached_projection = None
        for step in range(self.same_frame_update_steps):
            if cached_projection is None:
                prior = self.render(state, times, batch.get('region'))[0]
                projected = projector(prior)
            else:
                prior, projected = cached_projection
            residual = (batch['sino'][0] - projected)/batch['sino_scale']
            prior_losses.append(residual.abs().mean())
            residual_tokens = self.residual_encoder(residual, batch['geometry'], times, 1.)
            res = self.features(residual_tokens, shape, time, pixel_mm)
            pieces = [state, image, (prior/batch['scale'])[None], obs, res,
                      time.reshape(1, 2, 1, 1).expand(1, 2, *shape)]
            if self.use_adjoint_feedback:
                bp = projector.adjoint(residual)/sensitivity
                pieces.append(bp.clamp(-float(self.rsi['feedback_clip']), float(self.rsi['feedback_clip']))[None])
            candidate = state + self.update_step*torch.tanh(self.update(torch.cat(pieces, 1)))
            if not torch.isfinite(candidate).all():
                raise FloatingPointError('Nonfinite 2D RSI candidate.')
            candidates.append(candidate)
            entry = dict(step=step+1, accepted=True)
            if active:
                with torch.no_grad():
                    e = batch['poisson_exposure'].double()*(1-float(cfg['update_fraction']))
                    if current_score is None:
                        current_score = poisson_deviance_score(projected.double().clamp_min(0)*e, batch['heldout_counts'])
                    candidate_prior = self.render(candidate, times, batch.get('region'))[0]
                    candidate_projection = projector(candidate_prior)
                    score = poisson_deviance_score(
                        candidate_projection.double().clamp_min(0)*e, batch['heldout_counts'])
                    entry.update(previous_score=current_score, candidate_score=score,
                        accepted=accept_candidate(current_score, score, cfg['min_relative_improvement'],
                                                   cfg['min_absolute_improvement']))
                    if entry['accepted']:
                        current_score = score
                # Never reuse a detached verifier calculation in gradient training.
                if self.reuse_inference_projection and not torch.is_grad_enabled():
                    cached_projection = (candidate_prior, candidate_projection)
            trace.append(entry)
            status['attempted_steps'] += 1
            if not entry['accepted']:
                status['stop_reason'] = 'verifier_rejected'
                break
            state = candidate
            history.append(state)
            status['accepted_steps'] += 1
        # Rejected candidates receive GT training supervision, but are never
        # exported or used as z*. This prevents a rejecting HCV from starving U of gradients.
        return dict(state=state, prefix_states=history, candidate_states=candidates,
                    prior_sino_losses=prior_losses, rsi=status)
