# Standalone A4 inference release; extracted from the verified implementation.
import math, json, os, hashlib, time, tempfile, subprocess, shutil, inspect
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
from torch.nn import functional as F
import matplotlib
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw, ImageOps
def inferno_rgb_to_relative_depth(depth_rgb: torch.Tensor) -> torch.Tensor:
    """Invert the PPD inferno visualization to a normalized relative depth.

    PPD normalizes every frame before applying matplotlib's inferno palette.
    Inferno luminance is monotonic, so one-dimensional LUT inversion remains
    robust to the small color errors introduced by H.264 compression.
    """
    if depth_rgb.shape[0] != 3:
        raise ValueError(f"depth_rgb must be [3,H,W], got {tuple(depth_rgb.shape)}")
    device = depth_rgb.device
    rgb = depth_rgb.detach().float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()
    lut = np.asarray(
        matplotlib.colormaps["inferno"](np.linspace(0.0, 1.0, 256)),
        dtype=np.float32,
    )[:, :3]
    weights = np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
    lut_luma = np.maximum.accumulate(lut @ weights)
    lut_luma += np.arange(256, dtype=np.float32) * 1e-7
    luma = rgb @ weights
    relative = np.interp(luma, lut_luma, np.linspace(0.0, 1.0, 256)).astype(
        np.float32
    )
    return torch.from_numpy(relative).to(device=device)[None]

def backproject_relative_depth(
    relative_depth: torch.Tensor,
    fov_degrees: float = 55.0,
    near_plane: float = 0.35,
    depth_range: float = 1.65,
    inverse_depth: bool = True,
) -> torch.Tensor:
    """Backproject normalized PPD depth into a relative camera-space surface."""
    if relative_depth.shape[0] != 1:
        raise ValueError("relative_depth must be [1,H,W]")
    nearness = relative_depth.clamp(0, 1)
    z = near_plane + depth_range * ((1.0 - nearness) if inverse_depth else nearness)
    height, width = z.shape[-2:]
    aspect = width / max(height, 1)
    tan_half = math.tan(math.radians(fov_degrees) * 0.5)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, height, device=z.device),
        torch.linspace(-1.0, 1.0, width, device=z.device),
        indexing="ij",
    )
    x = xx[None] * z * tan_half * aspect
    y = yy[None] * z * tan_half
    return torch.cat((x, y, z), dim=0)
def decode_scene_normal(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode DSINE RGB normals and retain validity only for local fallback."""
    raw = rgb.float().clamp(0, 1) * 2 - 1
    valid = (
        (rgb.amax(0, keepdim=True) > 0.02)
        & (torch.linalg.vector_norm(raw, dim=0, keepdim=True) > 0.1)
    ).float()
    return -F.normalize(raw, dim=0, eps=1e-6) * valid, valid
CHANNELS = ("normal_x", "normal_y", "normal_z", "relative_depth",
            "log_gain_r", "log_gain_g", "log_gain_b", "target_diffuse")

PROTOCOL = "v20_motion_observed_gbuffer8_v2"

EPS = .01

BASE = .18

LIMIT = 4.0

def geometry(normal, depth_rgb):
    n, valid = decode_scene_normal(normal.float())
    d = inferno_rgb_to_relative_depth(depth_rgb.float())
    import torch.nn.functional as F
    smooth = F.avg_pool2d(F.pad(d[None], (2, 2, 2, 2), mode="replicate"), 5, 1)[0]
    points = backproject_relative_depth(smooth, 55., .35, 1.65)
    if not all(torch.isfinite(t).all() for t in (n, d, points)) or valid.float().mean() < .05:
        raise ValueError("invalid first-frame geometry")
    near = torch.from_numpy(gaussian_filter(((d[0] - .25) / .5).clamp(0, 1).numpy(), 5))
    return n, d, points, valid, near

def bases(geom, recipe):
    n, _, points, valid, near = geom
    directions = n.new_tensor([[-.7, -1, -.45], [.7, -1, -.45], [0, -.65, -1]])
    directions = torch.nn.functional.normalize(directions, dim=1)
    sky_diffuse = torch.einsum("ic,chw->ihw", directions, n).clamp(0, 1).mean(0)
    point_diffuse = torch.zeros_like(near)
    point = torch.zeros_like(near)
    if recipe.get("position") is not None:
        vector = torch.tensor(recipe["position"], dtype=points.dtype)[:, None, None] - points
        distance = torch.linalg.vector_norm(vector, dim=0).clamp_min(1e-4)
        point_diffuse = (n * vector / distance).sum(0).clamp(0, 1)
        point = point_diffuse / (1 + .65 * distance.square())
    mask = torch.zeros_like(near)
    if recipe.get("headlight_xy") is not None:
        x, y = recipe["headlight_xy"]
        yy, xx = torch.meshgrid(torch.linspace(0, 1, near.shape[0]), torch.linspace(0, 1, near.shape[1]), indexing="ij")
        r = ((xx-x)/.029).square() + ((yy-y)/.051).square()
        mask = .75 * torch.exp(-r/2) + .25 * torch.exp(-r/8)
    return near, point * valid[0], mask, sky_diffuse, point_diffuse

def render(geom, recipe, maps=None):
    n, depth, _, valid, _ = geom
    near, point, mask, sky_diffuse, point_diffuse = bases(geom, recipe) if maps is None else maps
    def rgb(key):
        t = torch.as_tensor(recipe.get(key, [0., 0., 0.]), dtype=n.dtype)
        if t.shape != (3,) or not torch.isfinite(t).all():
            raise ValueError("invalid RGB field: " + key)
        return t[:, None, None]
    source_point, target_point, suppress = (rgb(k) for k in ("source_point_rgb", "target_point_rgb", "suppression_rgb"))
    if min(source_point.min(), target_point.min(), suppress.min()) < 0:
        raise ValueError("point energies and suppression must be nonnegative")
    source = (BASE + EPS) * (.5 + sky_diffuse) + source_point * point
    ambient = ((BASE + EPS) * torch.exp(rgb("global_log") + rgb("near_log") * near)).clamp_min(EPS)
    ambient = ambient * (.5 + sky_diffuse)
    target = ambient + target_point * point
    sky_weight = ambient.mean(0)
    point_weight = target_point.mean() * point
    diffuse = (sky_weight * sky_diffuse + point_weight * point_diffuse) / (sky_weight + point_weight).clamp_min(1e-8)
    gain = (torch.log(target / source) - suppress * mask).clamp(-LIMIT, LIMIT) / LIMIT
    fields = torch.cat((n, depth * 2 - 1, gain, diffuse[None])) * valid
    if not torch.isfinite(fields).all():
        raise ValueError("nonfinite static G-buffer")
    return fields

def preset(name, *, headlight_xy=None):
    recipes = {
        "blue_hour": dict(global_log=[-.75, -.52, -.18], near_log=[.27, .16, -.02]),
        "overcast": dict(global_log=[.88, .79, .70], near_log=[-.25]*3),
        "warm_right": dict(position=[.95, -.40, -.35], target_point_rgb=[.8, .44, .176]),
    }
    recipe = dict(recipes[name])
    if name == "overcast" and headlight_xy is not None:
        recipe.update(headlight_xy=headlight_xy, suppression_rgb=[2., 1.9, 1.8])
    return recipe

def metadata_recipe(old):
    """Deterministic fallback from test-available metadata, with an explicit single-light limit."""
    ambient = np.asarray(old.get("ambient_rgb", [0., 0., 0.]), dtype=float)
    recipe = dict(global_log=np.clip(np.log((ambient + EPS) / (BASE + EPS)), -LIMIT, LIMIT).tolist())
    lights = old.get("lights", [])
    if lights:
        lamp = max(lights, key=lambda item: float(item.get("intensity", 1.)) * sum(item["rgb"]))
        position = lamp.get("position")
        if position is None:
            vector = np.asarray(lamp["direction"], dtype=float)
            position = (1.25 * vector / np.linalg.norm(vector)).tolist()
        recipe.update(position=position, target_point_rgb=(np.asarray(lamp["rgb"]) * float(lamp.get("intensity", 1.))).tolist())
    return recipe

def fit_paired(geom, source, target, initial):
    """Estimate compact recipe parameters; never return a raw image residual as a condition."""
    import cv2
    if source.shape != target.shape:
        raise ValueError("paired frame size mismatch")
    def linear(a):
        a = a.astype(np.float32) / 255
        return np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055)**2.4)
    s, t = linear(source), linear(target)
    weight = np.clip(np.minimum(s.mean(2), t.mean(2)) / .035, 0, 1)
    weight *= np.maximum(source.max(2), target.max(2)) < 250
    # Large changes in high-frequency image structure are unreliable correspondences.
    sl, tl = (np.log(v.mean(2) + EPS) for v in (s, t))
    edge_mismatch = np.abs((sl - cv2.GaussianBlur(sl, (0, 0), 2)) -
                           (tl - cv2.GaussianBlur(tl, (0, 0), 2)))
    weight *= np.minimum(1, .20 / np.maximum(edge_mismatch, 1e-6))
    h, w = geom[1].shape[-2:]
    def down(a):
        return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    conf = gaussian_filter(down(weight), 2.5)
    obs = gaussian_filter(down((np.log(t + EPS) - np.log(s + EPS)) * weight[..., None]), (2.5, 2.5, 0))
    obs = (obs / np.maximum(conf[..., None], 1e-6)).clip(-LIMIT, LIMIT)
    near, point, mask, sky_diffuse, _ = (a.numpy() for a in bases(geom, initial))
    conf *= geom[3][0].numpy()
    if conf.mean() < .08:
        raise ValueError("insufficient reliable paired support")
    # Jointly estimate ambient, local attenuation and point energies using the
    # exact renderer semantics. A weak prior discourages cancelling light pairs.
    active = np.array([True, True, bool(point.max()), bool(point.max()), bool(mask.max())])
    lower = np.array([-LIMIT, -LIMIT, 0, 0, 0])[active]
    upper = np.array([LIMIT, LIMIT, 4, 4, 4])[active]
    coefficients = []
    for c in range(3):
        def error(value):
            q = np.zeros(5)
            q[active] = value
            global_log, near_log, added, removed, attenuation = q
            new = np.maximum((BASE + EPS) * np.exp(global_log + near_log * near), EPS) * (.5 + sky_diffuse) + added * point
            gain = (np.log(new / ((BASE + EPS) * (.5 + sky_diffuse) + removed * point)) - attenuation * mask).clip(-LIMIT, LIMIT)
            return np.r_[((gain - obs[..., c]) * np.sqrt(conf)).ravel(), .15 * q[1:]]
        start = np.zeros(active.sum())
        start[0] = np.clip(np.median(obs[..., c]), -LIMIT + 1e-5, LIMIT - 1e-5)
        result = least_squares(error, start, bounds=(lower, upper), loss="soft_l1", f_scale=.15, max_nfev=60)
        if not result.success:
            raise ValueError("paired recipe solver did not converge")
        q = np.zeros(5)
        q[active] = result.x
        coefficients.append(q)
    recipe = dict(initial)
    recipe.update(zip(("global_log", "near_log", "target_point_rgb", "source_point_rgb", "suppression_rgb"),
                      np.asarray(coefficients).T.tolist()))
    predicted = render(geom, recipe)[4:7].numpy().transpose(1, 2, 0) * LIMIT
    mae = float(np.average(np.abs(predicted - obs).mean(2), weights=conf))
    if mae > .45:
        raise ValueError(f"paired recipe fit exceeds MAE limit: {mae:.4f}")
    return recipe, dict(weighted_mae=mae, confidence=float(conf.mean()),
                        status="zero_change" if np.max(np.abs(predicted)) < .015 else "valid")
OBSERVATION_VERSION = 'paired_linear_log_gain_v2_sigma2p5_fixed4'

def observed_gain(source, target, height, width):
    if source.shape != target.shape or source.ndim != 3 or source.shape[-1] != 3:
        raise ValueError('Aligned paired RGB frames are required')
    def linear(image):
        x = image.astype(np.float32) / 255.
        return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
    s, t = linear(source), linear(target)
    weight = np.clip(np.minimum(s.mean(2), t.mean(2)) / .035, 0., 1.)
    weight *= np.maximum(source.max(2), target.max(2)) < 250
    sl, tl = (np.log(x.mean(2) + EPS) for x in (s, t))
    mismatch = np.abs((sl - cv2.GaussianBlur(sl, (0, 0), 2)) -
                      (tl - cv2.GaussianBlur(tl, (0, 0), 2)))
    weight *= np.minimum(1., .20 / np.maximum(mismatch, 1e-6))
    def down(x):
        return cv2.resize(x, (width, height), interpolation=cv2.INTER_AREA)
    confidence = gaussian_filter(down(weight), 2.5)
    numerator = gaussian_filter(down((np.log(t + EPS) - np.log(s + EPS)) * weight[..., None]),
                                (2.5, 2.5, 0))
    gain = np.clip(numerator / np.maximum(confidence[..., None], 1e-6), -LIMIT, LIMIT) / LIMIT
    gain[confidence < 1e-6] = 0.
    if not np.isfinite(gain).all() or not np.isfinite(confidence).all():
        raise ValueError('Nonfinite paired RGB observation')
    return (torch.from_numpy(gain.transpose(2, 0, 1).copy()).float(),
            torch.from_numpy(confidence[None].copy()).float())

def paired_anchor(geom, source, target, initial):
    # Recipe fitting affects only diffuse. Failure does not erase observed RGB.
    try:
        recipe, audit = fit_paired(geom, source, target, initial)
    except ValueError as exc:
        recipe, audit = dict(initial), dict(status='metadata_diffuse_fallback', reason=str(exc))
    return anchor_from_observation(geom, source, target, recipe, audit)


def anchor_from_observation(geom, source, target, recipe, audit, observation=None):
    anchor = render(geom, recipe)
    gain, confidence = (observed_gain(source, target, *anchor.shape[-2:])
                        if observation is None else observation)
    anchor[4:7] = gain * geom[3]
    audit.update(rgb_condition=OBSERVATION_VERSION, rgb_confidence=float(confidence.mean()),
                 rgb_status='zero_change' if gain.abs().max() < .015 / LIMIT else 'observed',
                 diffuse_is_geometry_lighting_proxy=True)
    return anchor, recipe, audit
RENDER_VERSION = 'source_geometry_torch_renderer_v1'

RECIPE_SIZE = 22

def pack_recipe(recipe):
    values = []
    for name in ('global_log', 'near_log', 'source_point_rgb', 'target_point_rgb', 'suppression_rgb'):
        value = torch.as_tensor(recipe.get(name, [0., 0., 0.]), dtype=torch.float32)
        if value.shape != (3,) or not torch.isfinite(value).all():
            raise ValueError('Invalid RGB recipe field: ' + name)
        values.extend(value.tolist())
    for name, count in (('position', 3), ('headlight_xy', 2)):
        value = recipe.get(name)
        value = torch.zeros(count) if value is None else torch.as_tensor(value, dtype=torch.float32)
        if value.shape != (count,) or not torch.isfinite(value).all():
            raise ValueError('Invalid recipe field: ' + name)
        values.extend(value.tolist())
    values.extend((float(recipe.get('position') is not None), float(recipe.get('headlight_xy') is not None)))
    result = torch.tensor(values, dtype=torch.float32)
    if (result[6:15] < 0).any():
        raise ValueError('Point energies and suppression must be nonnegative')
    return result

def gaussian_near(value):
    """Match scipy.ndimage.gaussian_filter(sigma=5, truncate=4, mode=reflect)."""
    radius = 20
    positions = torch.arange(-radius, radius + 1, device=value.device, dtype=value.dtype)
    kernel = torch.exp(-.5 * (positions / 5).square())
    kernel = kernel / kernel.sum()
    result = value
    for dimension in (-2, -1):
        length = result.shape[dimension]
        index = torch.arange(-radius, length + radius, device=value.device).remainder(2 * length)
        index = torch.where(index < length, index, 2 * length - 1 - index)
        padded = result.index_select(dimension, index)
        weight = kernel.reshape(1, 1, -1, 1) if dimension == -2 else kernel.reshape(1, 1, 1, -1)
        result = F.conv2d(padded, weight)
    return result

def render_geometry(geometry, recipe):
    """N3 + encoded depth1 -> N3 + encoded depth1 + gain3 + diffuse1.

    Recipe slots are fixed for a clip. Visibility remains the inherited unit
    approximation, and the bright-spot suppression mask stays image-space.
    """
    if geometry.ndim != 4 or geometry.shape[1] != 4 or recipe.shape != (geometry.shape[0], RECIPE_SIZE):
        raise ValueError('Expected geometry [B,4,H,W] and packed recipe [B,22]')
    if not torch.isfinite(geometry).all() or not torch.isfinite(recipe).all():
        raise ValueError('Nonfinite geometry or recipe')
    with torch.autocast(device_type=geometry.device.type, enabled=False):
        geo, packed = geometry.float(), recipe.float()
        normal, depth = geo[:, :3], (geo[:, 3:4] + 1).mul(.5).clamp(0, 1)
        valid = (normal.square().sum(1, keepdim=True) > 1e-8).to(geo)
        smooth = F.avg_pool2d(F.pad(depth, (2, 2, 2, 2), mode='replicate'), 5, 1)
        points = torch.stack([backproject_relative_depth(d, 55., .35, 1.65) for d in smooth])
        near = gaussian_near(((depth - .25) / .5).clamp(0, 1))
        directions = F.normalize(geo.new_tensor([[-.7, -1, -.45], [.7, -1, -.45], [0, -.65, -1]]), dim=1)
        sky = torch.einsum('ic,bchw->bihw', directions, normal).clamp(0, 1).mean(1, keepdim=True)
        vector = packed[:, 15:18, None, None] - points
        distance = vector.norm(dim=1, keepdim=True).clamp_min(1e-4)
        point_diffuse = (normal * vector / distance).sum(1, keepdim=True).clamp(0, 1)
        point_diffuse = point_diffuse * packed[:, 20:21, None, None]
        point = point_diffuse / (1 + .65 * distance.square()) * valid
        global_log, near_log = packed[:, :3, None, None], packed[:, 3:6, None, None]
        source_point, target_point = packed[:, 6:9, None, None], packed[:, 9:12, None, None]
        source = (BASE + EPS) * (.5 + sky) + source_point * point
        ambient = ((BASE + EPS) * torch.exp(global_log + near_log * near)).clamp_min(EPS) * (.5 + sky)
        target = ambient + target_point * point
        sky_weight = ambient.mean(1, keepdim=True)
        point_weight = target_point.mean(1, keepdim=True) * point
        diffuse = (sky_weight * sky + point_weight * point_diffuse) / (sky_weight + point_weight).clamp_min(1e-8)
        h, w = normal.shape[-2:]
        yy, xx = torch.meshgrid(torch.linspace(0, 1, h, device=geo.device),
                                torch.linspace(0, 1, w, device=geo.device), indexing='ij')
        radius = ((xx[None, None] - packed[:, 18:19, None, None]) / .029).square()
        radius = radius + ((yy[None, None] - packed[:, 19:20, None, None]) / .051).square()
        mask = (.75 * torch.exp(-radius / 2) + .25 * torch.exp(-radius / 8)) * packed[:, 21:22, None, None]
        gain = (torch.log(target / source) - packed[:, 12:15, None, None] * mask).clamp(-LIMIT, LIMIT) / LIMIT
        fields = torch.cat((normal, depth * 2 - 1, gain, diffuse), dim=1) * valid
    if not torch.isfinite(fields).all():
        raise ValueError('Nonfinite rendered G-buffer')
    return fields
def track_spot(source, initial):
    """Source-only flow propagation and local bright-spot refinement.

    Forward/backward disagreement and low local brightness fade the mask.
    No Target pixels, fixed image-space hole, or unbounded attenuation.
    """
    if initial is None: return [(None,0.)]*len(source)
    h,w=source.shape[1:3]; scale=min(1.,416/w); ww,hh=round(w*scale),round(h*scale)
    gray=[cv2.cvtColor(cv2.resize(x,(ww,hh),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY) for x in source]
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    xy=np.asarray(initial,np.float32)*[ww-1,hh-1]; result=[]
    for t,img in enumerate(gray):
        flow_conf=1.
        if t:
            f=dis.calc(gray[t-1],img,None); b=dis.calc(img,gray[t-1],None)
            x,y=np.rint(xy).astype(int); x=np.clip(x,0,ww-1);y=np.clip(y,0,hh-1)
            vec=np.median(f[max(0,y-5):y+6,max(0,x-5):x+6].reshape(-1,2),axis=0)
            xy=xy+vec; q=np.clip(np.rint(xy).astype(int),[0,0],[ww-1,hh-1]); err=np.linalg.norm(vec+b[q[1],q[0]])
            flow_conf=float(np.exp(-err/3.))
        xy=np.clip(xy,[0,0],[ww-1,hh-1]); x,y=np.rint(xy).astype(int)
        r=round(ww*.055);x0,x1=max(0,x-r),min(ww,x+r+1);y0,y1=max(0,y-r),min(hh,y+r+1)
        local=cv2.GaussianBlur(img.astype(np.float32),(0,0),1.2)[y0:y1,x0:x1]
        yy,xx=np.indices(local.shape);dist=((xx+x0-xy[0])**2+(yy+y0-xy[1])**2)/max(r*r,1)
        score=local-55*dist; k=np.unravel_index(np.argmax(score),score.shape); peak=float(local[k]); pos=np.asarray([x0+k[1],y0+k[0]],np.float32)
        brightness=float(np.clip((peak-145)/75,0,1)); reliability=brightness*max(.25,flow_conf)
        if brightness>.2: xy=.25*xy+.75*pos
        result.append(((xy/[ww-1,hh-1]).tolist(),reliability))
    return result
POSITIONS = {'left': [-1.10, 0., .10], 'right': [1.10, 0., .10], 'top': [0., -1.10, .10]}

COLORS = {'neutral': [1., 1., 1.], 'warm': [.80, .44, .176], 'cool': [.25, .55, 1.],
          'red': [1., .035, .025], 'green': [.035, 1., .05], 'blue': [.035, .18, 1.]}

LUMA = np.array([.2126, .7152, .0722])

POWER = float(LUMA @ COLORS['warm']) * 3.

DEFAULTS = ('left', 'right', 'top', 'warm', 'cool', 'red', 'green', 'blue',
            'golden_hour', 'blue_hour', 'overcast', 'moonlit_night')

def template(name, strength=1.):
    """Return renderer recipe and matched prompt; no Target, no text parser."""
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError('strength must be positive and finite')
    direction = color = None
    if name in POSITIONS:
        direction, color = name, 'neutral'
    elif name in COLORS:
        direction, color = 'right', name
    elif '_' in name:
        a, b = name.split('_', 1)
        if a in POSITIONS and b in COLORS:
            direction, color = a, b
        elif b in POSITIONS and a in COLORS:
            direction, color = b, a
    if direction is not None:
        rgb = np.asarray(COLORS[color], dtype=float)
        rgb *= (POWER * strength) / (LUMA @ rgb)
        recipe = dict(global_log=[float(np.log(.75))] * 3,
                      position=POSITIONS[direction].copy(), target_point_rgb=rgb.tolist())
        location = {'left': 'the left side of the image', 'right': 'the right side of the image',
                    'top': 'above the subject'}[direction]
        prompt = f'Relight with a clearly visible {color} key light from {location}. Keep a subdued neutral ambient fill.'
    elif name == 'golden_hour':
        recipe = dict(global_log=[.10, -.10, -.30], near_log=[.10, .05, 0.],
                      position=[-1.10, -.15, .10], target_point_rgb=(np.array(COLORS['warm']) * 3. * strength).tolist())
        prompt = 'Relight at golden hour with low-angle warm sunlight from the left and soft warm ambient illumination.'
    elif name == 'blue_hour':
        recipe = dict(global_log=[-1.30, -1.02, -.42], near_log=[.30, .22, .05])
        prompt = 'Relight at blue hour with subdued cool blue ambient illumination and reduced overall brightness.'
    elif name == 'overcast':
        recipe = dict(global_log=[.14, .16, .18], near_log=[.08, .08, .08])
        prompt = 'Relight under an overcast sky with soft neutral diffuse illumination and no strong directional key light.'
    elif name == 'moonlit_night':
        recipe = dict(global_log=[-1.65, -1.43, -1.12], near_log=[.16, .15, .12],
                      position=[.65, -1.10, -.35], target_point_rgb=(np.array([.035, .075, .16]) * strength).tolist())
        prompt = 'Relight at moonlit night with a dark cool environment and weak cold light from the upper right.'
    else:
        raise ValueError(f'Unknown template {name!r}; use {DEFAULTS} or direction_color')
    return recipe, prompt + ' Preserve the subject, scene, and motion; maintain consistent lighting over time.'
_PALETTE = np.array([[23, 16, 74], [30, 84, 153], [26, 162, 171],
                     [115, 202, 112], [254, 232, 79]], dtype=np.float32)

def _heatmap(values):
    positions = np.linspace(0, 1, len(_PALETTE))
    return np.stack([np.interp(values, positions, channel) for channel in _PALETTE.T], axis=-1)

def color_preview(fields, path):
    fields = np.asarray(fields)
    if fields.ndim != 3 or fields.shape[0] != 8 or not np.isfinite(fields).all():
        raise ValueError("Expected a finite [8,H,W] static G-buffer")
    normal = 255 * (fields[:3].transpose(1, 2, 0) + 1) / 2
    depth = _heatmap((fields[3] + 1) / 2)
    gain = 255 * (fields[4:7].transpose(1, 2, 0) + 1) / 2
    diffuse = _heatmap(fields[7])
    panels = (
        ("Source Normal XYZ", "X/Y/Z as R/G/B | [-1, 1]", normal, None),
        ("Relative depth", "False color", depth, ("-1", "+1")),
        ("RGB log gain", "R/G/B | gray = zero change", gain, None),
        ("Target diffuse", "False color", diffuse, ("0", "1")),
    )
    panel_w, panel_h = 290, 178
    canvas = Image.new("RGB", (4 * panel_w, 255), "#16191f")
    draw = ImageDraw.Draw(canvas)
    gradient = Image.fromarray(np.rint(_heatmap(np.linspace(0, 1, 172)[None])).astype(np.uint8))
    gradient = gradient.resize((172, 7), Image.Resampling.NEAREST)
    for i, (title, label, values, limits) in enumerate(panels):
        x = i * panel_w
        draw.text((x + 7, 8), title, fill="white")
        pixels = np.rint(np.clip(values, 0, 255)).astype(np.uint8)
        tile = ImageOps.contain(Image.fromarray(pixels), (panel_w - 12, panel_h), Image.Resampling.BILINEAR)
        canvas.paste(tile, (x + (panel_w - tile.width) // 2, 27 + (panel_h - tile.height) // 2))
        draw.text((x + 7, 210), label, fill="#cccccc")
        if limits:
            draw.text((x + 7, 227), limits[0], fill="white")
            canvas.paste(gradient, (x + 32, 230))
            draw.text((x + 212, 227), limits[1], fill="white")
    path = Path(path)
    pending = path.with_name(path.stem + ".color.pending.jpg")
    canvas.save(pending, quality=95, subsampling=0)
    pending.replace(path)
