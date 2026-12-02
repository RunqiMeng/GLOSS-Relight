# Standalone A4 inference release; extracted from the verified implementation.
import math, json, os, hashlib, time, tempfile, subprocess, shutil, inspect
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
from torch.nn import functional as F
import weakref
from gear.lighting import CHANNELS, render_geometry
from gear.motion import warp
def channel_norm(value):
    return F.layer_norm(value.permute(0, 2, 3, 4, 1).float(), (value.shape[1],)).to(value.dtype).permute(0, 4, 1, 2, 3)
class TemporalBuffer8(nn.Module):
    def __init__(self, source_channels, hidden=32, max_delta=1.):
        super().__init__()
        self.max_delta = float(max_delta)
        self.source = nn.Sequential(nn.Conv3d(source_channels, hidden, 1), nn.SiLU())
        self.anchor = nn.Sequential(nn.Conv2d(4, hidden, 3, padding=1), nn.SiLU())
        self.fusion = nn.Sequential(
            nn.Conv2d(hidden * 3 + 5, hidden, 1), nn.GroupNorm(8, hidden), nn.SiLU(),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.GroupNorm(8, hidden), nn.SiLU())
        self.head = nn.Conv2d(hidden, 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.rgb_head = nn.Conv2d(hidden, 3, 1)
        nn.init.zeros_(self.rgb_head.weight)
        nn.init.zeros_(self.rgb_head.bias)

    def forward(self, clean, anchor, backward, confidence, recipe):
        if clean.ndim != 5 or anchor.shape != (clean.shape[0], 8, *clean.shape[-2:]):
            raise ValueError('Expected aligned Source latent and eight-channel anchor')
        b, _, t, h, w = clean.shape
        if backward.shape != (b, t, 2, h, w) or confidence.shape != (b, t, 1, h, w):
            raise ValueError('Source flow support must match the latent endpoint grid')
        if not all(torch.isfinite(x).all() for x in (anchor, backward, confidence, recipe)):
            raise ValueError('Nonfinite motion-conditioned inputs')
        features = self.source(clean.to(self.source[0].weight))
        first = anchor[:, :4].float()
        reference = self.anchor(first.to(self.anchor[0].weight))
        previous = first
        # Preserve any user/fitting calibration relative to the recipe. For
        # normal paired inputs the shared renderer makes this nearly zero.
        initial_calibration = anchor[:, 4:].float() - render_geometry(first, recipe)[:, 4:]
        calibration = initial_calibration
        predictions = [anchor]
        propagated = [first]
        for k in range(1, t):
            flow = backward[:, k].float()
            moved, inside = warp(previous.float(), flow)
            moved_features, _ = warp(features[:, :, k-1].float(), flow)
            reliable = confidence[:, k].float().clamp(0, 1) * inside
            initial = reliable * moved + (1 - reliable) * first
            motion_delta = features[:, :, k].float() - moved_features
            joint = torch.cat((features[:, :, k].float(), motion_delta,
                               reference.float(), initial, reliable), dim=1)
            fused = self.fusion(joint)
            correction = self.max_delta * torch.tanh(self.head(fused))
            raw = initial + correction.float()
            normal = F.normalize(raw[:, :3], dim=1, eps=1e-6)
            depth = raw[:, 3:4].clamp(-1, 1)
            geometry = torch.cat((normal, depth), dim=1)
            rendered = render_geometry(geometry, recipe)
            moved_calibration, _ = warp(calibration, flow)
            calibration = reliable * moved_calibration + (1 - reliable) * initial_calibration
            # Full normalized log-gain range; zero initialization preserves the
            # transported anchor prior, but RGB can learn changes beyond recipe.
            rgb_correction = 2. * torch.tanh(self.rgb_head(fused)).float()
            gain = (rendered[:, 4:7] + calibration[:, :3] + rgb_correction).clamp(-1, 1)
            diffuse = (rendered[:, 7:] + calibration[:, 3:]).clamp(0, 1)
            predictions.append(torch.cat((geometry, gain, diffuse), dim=1).to(anchor))
            propagated.append(initial)
            previous = geometry
        self.last_transported_geometry = torch.stack(propagated, dim=1)
        return torch.stack(predictions, dim=1)

def condition_features(encoder, anchor, predicted, blend):
    """Use the same encoder and interpolation rule at every latent time."""
    static = encoder(anchor)
    if blend == 0 or predicted.shape[1] == 1:
        return static[:, None].expand(-1, predicted.shape[1], -1, -1, -1)
    b, t, c, h, w = predicted.shape
    encoded = encoder(predicted.reshape(b * t, c, h, w).to(anchor))
    encoded = encoded.reshape(b, t, *encoded.shape[1:])
    encoded = torch.cat((static[:, None], encoded[:, 1:]), dim=1)
    return encoded if blend == 1 else torch.lerp(static[:, None], encoded, blend)
SUPPRESSION_CAP = 1.5  # natural log units, not normalized gain

def mask_at(recipe, h, w):
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h, device=recipe.device),
                            torch.linspace(0, 1, w, device=recipe.device), indexing='ij')
    radius = ((xx[None, None] - recipe[:, 18:19, None, None])/.029).square()
    radius += ((yy[None, None] - recipe[:, 19:20, None, None])/.051).square()
    return (.75*torch.exp(-radius/2)+.25*torch.exp(-radius/8))*recipe[:, 21:22, None, None]

def tracked_recipe(recipe, track):
    xy, confidence = track
    p = recipe.clone().float()
    if xy is None:
        p[:, 21] = 0
    else:
        p[:, 18:20] = p.new_tensor(xy)
        p[:, 12:15] = p[:, 12:15].clamp(0, SUPPRESSION_CAP)*float(confidence)
    return p

def tracked_forward(self, clean, anchor, backward, confidence, recipe):
    track = self.track
    if not track or track[0][0] is None:
        return TemporalBuffer8.forward(self, clean, anchor, backward, confidence, recipe)
    b, _, t, h, w = clean.shape
    if b != 1 or len(track[::4]) != t or anchor.shape != (b, 8, h, w):
        raise ValueError('Source frame tracking must align with latent endpoints')
    recipes = [tracked_recipe(recipe, a) for a in track[::4]]
    features = self.source(clean.to(self.source[0].weight))
    first = anchor[:, :4].float()
    reference = self.anchor(first.to(self.anchor[0].weight))
    previous = first
    initial_calibration = anchor[:, 4:].float() - render_geometry(first, recipes[0])[:, 4:]
    calibration = initial_calibration
    original_region = mask_at(recipes[0], h, w)
    # Never restore a stale screen-space spot when flow becomes unreliable.
    fallback = torch.cat((initial_calibration[:, :3]*(1-original_region),
                          initial_calibration[:, 3:]), 1)
    predictions, propagated = [anchor], [first]
    for k in range(1, t):
        flow = backward[:, k].float()
        moved, inside = warp(previous.float(), flow)
        moved_features, _ = warp(features[:, :, k-1].float(), flow)
        reliable = confidence[:, k].float().clamp(0, 1)*inside
        initial = reliable*moved + (1-reliable)*first
        motion_delta = features[:, :, k].float()-moved_features
        joint = torch.cat((features[:, :, k].float(), motion_delta,
                           reference.float(), initial, reliable), 1)
        fused = self.fusion(joint)
        raw = initial + self.max_delta*torch.tanh(self.head(fused)).float()
        geometry = torch.cat((F.normalize(raw[:, :3], dim=1, eps=1e-6), raw[:, 3:4].clamp(-1,1)), 1)
        rendered = render_geometry(geometry, recipes[k])
        moved_calibration, _ = warp(calibration, flow)
        calibration = reliable*moved_calibration + (1-reliable)*fallback
        rgb_correction = 2.*torch.tanh(self.rgb_head(fused)).float()
        gain = (rendered[:, 4:7]+calibration[:, :3]+rgb_correction).clamp(-1,1)
        diffuse = (rendered[:, 7:]+calibration[:, 3:]).clamp(0,1)
        predictions.append(torch.cat((geometry, gain, diffuse), 1).to(anchor))
        propagated.append(initial)
        previous = geometry
    self.last_transported_geometry = torch.stack(propagated, 1)
    out = torch.stack(predictions, 1)
    if not torch.isfinite(out).all():
        raise ValueError('Nonfinite tracked buffer')
    return out

class TrackedTemporalBuffer8(TemporalBuffer8):
    track = None
    forward = tracked_forward
class LocalSpatialCrossAttention(nn.Module):
    """Memory-bounded, position-preserving cross-attention.

    Every video-latent position queries a local neighbourhood in the single
    anchor-frame spatial-light map.  This lets the first-frame control reach
    every latent time step without constructing a prohibitively large global
    attention matrix.
    """

    def __init__(
        self,
        source_channels: int,
        spatial_channels: int,
        attention_channels: int = 128,
        num_heads: int = 4,
        window_size: int = 3,
    ):
        super().__init__()
        if attention_channels % num_heads:
            raise ValueError("attention_channels must be divisible by num_heads")
        if window_size < 1 or window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd integer")
        self.num_heads = int(num_heads)
        self.head_dim = attention_channels // num_heads
        self.window_size = int(window_size)
        self.query = nn.Conv3d(source_channels, attention_channels, 1)
        self.key = nn.Conv2d(
            spatial_channels, attention_channels, kernel_size=2, stride=2
        )
        self.value = nn.Conv2d(
            spatial_channels, attention_channels, kernel_size=2, stride=2
        )
        self.output = nn.Conv3d(attention_channels, source_channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        neighbourhood = window_size * window_size
        self.relative_bias = nn.Parameter(torch.zeros(num_heads, neighbourhood))
        with torch.no_grad():
            self.relative_bias[:, neighbourhood // 2] = 2.0

    def forward(
        self, source_tokens: torch.Tensor, spatial_features: torch.Tensor
    ) -> torch.Tensor:
        batch, _, time, height, width = source_tokens.shape
        query = self.query(source_tokens).reshape(
            batch, self.num_heads, self.head_dim, time, height, width
        )
        key = self.key(spatial_features)
        value = self.value(spatial_features)
        if key.shape[-2:] != (height, width):
            key = F.interpolate(key, (height, width), mode="bilinear", align_corners=False)
            value = F.interpolate(value, (height, width), mode="bilinear", align_corners=False)
        padding = self.window_size // 2
        neighbourhood = self.window_size * self.window_size

        def neighbourhoods(tensor: torch.Tensor) -> torch.Tensor:
            unfolded = F.unfold(
                tensor, kernel_size=self.window_size, padding=padding
            )
            return unfolded.reshape(
                batch,
                self.num_heads,
                self.head_dim,
                neighbourhood,
                height,
                width,
            )

        key = neighbourhoods(key)
        value = neighbourhoods(value)
        score = (query.unsqueeze(4) * key.unsqueeze(3)).sum(2)
        score = score * (self.head_dim ** -0.5)
        score = score + self.relative_bias[None, :, None, :, None, None]
        attention = score.softmax(dim=3)
        fused = (attention.unsqueeze(2) * value.unsqueeze(3)).sum(4)
        fused = fused.reshape(batch, -1, time, height, width)
        return self.output(fused)

class MultiLayerConditionInjector(nn.Module):
    """Inject the same spatial/photo residual at selected Wan depths."""

    def __init__(self, channels: int, stages: int, initial_scale: float = 0.05):
        super().__init__()
        self.scales = nn.Parameter(torch.full((stages, channels), initial_scale))

    def forward(
        self, tokens: torch.Tensor, residual_grid: torch.Tensor, stage: int
    ) -> torch.Tensor:
        residual = residual_grid.permute(0, 2, 3, 4, 1).reshape_as(tokens)
        residual = F.layer_norm(residual.float(), (residual.shape[-1],)).to(tokens.dtype)
        scale = self.scales[stage].to(dtype=tokens.dtype)[None, None]
        return tokens + scale * residual

class NoiseLevelEmbedding(nn.Module):
    """Encode V8.1's scalar source-noise strength without another video encoder."""

    def __init__(self, channels: int, hidden_channels: int = 64, bands: int = 8):
        super().__init__()
        if hidden_channels < 1 or bands < 1:
            raise ValueError("noise embedding dimensions must be positive")
        frequencies = math.pi * (2.0 ** torch.arange(bands, dtype=torch.float32))
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * bands, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, channels),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, strength: torch.Tensor) -> torch.Tensor:
        value = strength.float().reshape(-1, 1)
        phase = value * self.frequencies[None]
        embedding = torch.cat((phase.sin(), phase.cos()), dim=1)
        return self.mlp(embedding.to(self.mlp[0].weight.dtype))
class TemporalInjector(MultiLayerConditionInjector):
    def forward(self, tokens, residual_grid, stage):
        residual = getattr(self._temporal_owner(), 'last_temporal_injection', None)
        if residual is None:
            return super().forward(tokens, residual_grid, stage)
        residual = residual.permute(0, 2, 3, 4, 1).reshape_as(tokens)
        return tokens+self.scales[stage].to(tokens.dtype)[None, None]*residual.to(tokens.dtype)

class ConditionAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.source_proj = nn.Conv3d(16,1536,(1,2,2),stride=(1,2,2))
        self.spatial_encoder = nn.Sequential(nn.Conv2d(8,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU(),
                                            nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU())
        self.spatial_attention = LocalSpatialCrossAttention(1536,64,128,4,3)
        self.photo_norm = nn.GroupNorm(32,1536,affine=False)
        self.photo_mlp = nn.Sequential(nn.Linear(1,256),nn.SiLU(),nn.Linear(256,3072))
        self.noise_level_embedding = NoiseLevelEmbedding(1536,hidden_channels=64)
        self.spatial_gate = nn.Parameter(torch.tensor(0.))
        self.photo_gate = nn.Parameter(torch.tensor(0.))
        self.clean_input_gate_logit = nn.Parameter(torch.tensor(0.))
        self.clean_mid_gate_logit = nn.Parameter(torch.tensor(0.))
        self.maximum_noise_strength = .30
        self.clean_gate_maximum = .25
        self.spatial_control_scale = self.photometric_control_scale = 1.
        self.temporal_light = TrackedTemporalBuffer8(16,32,1.)
        self._static_anchor = self._pending_clean_latent = self._pending_noise_strength = self._pending_photometric = None
        self._source_motion = self._light_recipe = self._condition_override = None
        self._dynamic_blend = 1.
    def set_clean_reference(
        self, clean_latent: torch.Tensor, noise_strength: torch.Tensor
    ) -> None:
        if clean_latent.ndim != 5:
            raise ValueError(
                f"clean_latent must be [B,C,T,H,W], got {tuple(clean_latent.shape)}"
            )
        if noise_strength.numel() not in (1, clean_latent.shape[0]):
            raise ValueError("noise_strength must contain one value per batch item")
        self._pending_clean_latent = clean_latent
        self._pending_noise_strength = noise_strength.reshape(-1)

    def _clean_gate(
        self, logit: torch.Tensor, noise_strength: torch.Tensor
    ) -> torch.Tensor:
        learned = self.clean_gate_maximum * torch.sigmoid(logit)
        relative_noise = (
            noise_strength / self.maximum_noise_strength
        ).clamp(0.0, 1.0)
        return learned.to(noise_strength.dtype) * relative_noise
    def set_photometric_control(self,value):
        if value.ndim!=2 or value.shape[1]!=1:raise ValueError('V20 accepts EV only, no temperature/Tint')
        self._pending_photometric=value
    def forward(self, source_latent):
        anchor, clean, noise, ev = (self._static_anchor, self._pending_clean_latent,
                                   self._pending_noise_strength, self._pending_photometric)
        motion, recipe, override = self._source_motion, self._light_recipe, self._condition_override
        self._source_motion = self._light_recipe = self._condition_override = None
        self._static_anchor = self._pending_clean_latent = self._pending_noise_strength = self._pending_photometric = None
        if any(x is None for x in (anchor, clean, noise, ev)) or clean.shape != source_latent.shape:
            raise RuntimeError("static adapter inputs missing or invalid")
        clean, noise = clean.to(source_latent), noise.to(source_latent)
        tokens = self.source_proj(source_latent)
        clean_tokens = channel_norm(self.source_proj(clean))
        clean_input = self._clean_gate(self.clean_input_gate_logit, noise)[:, None, None, None, None] * clean_tokens
        clean_mid = self._clean_gate(self.clean_mid_gate_logit, noise)[:, None, None, None, None] * clean_tokens
        embedding = self.noise_level_embedding(noise / self.maximum_noise_strength).to(tokens)[:, :, None, None, None]
        base = tokens + clean_input + embedding
        anchor = F.interpolate(anchor.to(source_latent), source_latent.shape[-2:], mode="bilinear", align_corners=False)
        blend = self._dynamic_blend
        if override is None:
            predicted = self.temporal_light(clean, anchor, *motion, recipe)
        else:
            predicted = override.to(anchor)
            if predicted.shape != (clean.shape[0], clean.shape[2], len(CHANNELS), *anchor.shape[-2:]):
                raise ValueError('Diagnostic sequence does not match the latent grid')
        self.last_predicted_templates = predicted
        conditions = condition_features(self.spatial_encoder, anchor, predicted, blend)
        spatial = torch.cat([self.spatial_attention(base[:, :, k:k+1], conditions[:, k])
                             for k in range(base.shape[2])], dim=2)
        spatial *= self.spatial_control_scale * (.5 + torch.sigmoid(self.spatial_gate))
        gamma, beta = self.photo_mlp((ev.to(base) / 4).clamp(-1, 1)).chunk(2, 1)
        photo = (.25 * torch.tanh(gamma)[:, :, None, None, None] * self.photo_norm(base + spatial)
                 + .25 * torch.tanh(beta)[:, :, None, None, None])
        photo *= self.photometric_control_scale * (.5 + torch.sigmoid(self.photo_gate))
        self.last_spatial_residual, self.last_photo_residual = spatial, photo
        self.last_condition_residual = spatial + photo
        self.last_clean_input_residual, self.last_clean_mid_residual = clean_input, clean_mid
        self.last_noise_strength = noise.detach()
        self.last_temporal_injection = channel_norm(spatial)
        self.last_template_blend = blend
        return base + spatial + photo
