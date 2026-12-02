# Standalone A4 inference release; extracted from the verified implementation.
import math, json, os, hashlib, time, tempfile, subprocess, shutil, inspect
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
from torch.nn import functional as F
from gear.lighting import observed_gain, EPS, LIMIT
def linear(x):
    x=x.astype(np.float32)/255.
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)

def srgb(x):
    x=x.clip(0,1)
    return np.uint8(np.rint(np.clip(np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055),0,1)*255))

def basic_rgb_correction(source, raw, fields, indices, supports, alpha=1., cap=float(np.log(2.))):
    if source.shape!=raw.shape or source.ndim!=4 or source.shape[-1]!=3 or source.dtype!=np.uint8 or raw.dtype!=np.uint8:
        raise ValueError('Expected aligned uint8 Source/Raw frames')
    if len(indices)!=len(raw) or list(supports)!=list(indices[::4]) or fields.shape[:2]!=(len(supports),8):
        raise ValueError('G-buffer support indices do not match the video')
    if not np.isfinite(fields).all() or not 0<=alpha<=1 or not np.isfinite(cap) or cap<=0:
        raise ValueError('Invalid gain or correction parameters')
    h,w=fields.shape[-2:];H,W=source.shape[1:3];results=[];audit=[]
    for t,(s,p) in enumerate(zip(source,raw,strict=True)):
        k=t//4; nxt=min(k+1,len(fields)-1);lam=(t%4)/4
        desired=(1-lam)*fields[k,4:7]+lam*fields[nxt,4:7]
        valid=(1-lam)*(np.linalg.norm(fields[k,:3],axis=0)>.1)+lam*(np.linalg.norm(fields[nxt,:3],axis=0)>.1)
        measured,conf=observed_gain(s,p,h,w)
        weight=np.minimum(conf[0].numpy()/.15,1.)*valid
        delta=np.clip((desired-measured.numpy())*LIMIT,-cap,cap)*weight[None]*alpha
        full=cv2.resize(delta.transpose(1,2,0),(W,H),interpolation=cv2.INTER_LINEAR)
        # Same EPS convention as the paired log-gain definition. The raw
        # image's local detail is preserved; only a smooth RGB multiplier changes.
        out=srgb((linear(p)+EPS)*np.exp(full)-EPS)
        results.append(out)
        audit.append(dict(frame_index=int(indices[t]),mean_abs_log_correction=float(np.abs(delta).mean()),
                          confidence=float(weight.mean()),mean_log_correction=delta.mean((1,2)).tolist()))
    return np.stack(results),audit
RGB_ALPHA = .75

RGB_CAP = float(np.log(1.5))

def tracked_rgb_correction(source, raw, fields, indices, supports, alpha=1., cap=float(np.log(2)), *, motion, track):
    if source.shape != raw.shape or len(indices) != len(source) or list(supports) != list(indices[::4]):
        raise ValueError('Unaligned video or buffer')
    h, w = fields.shape[-2:]; H, W = source.shape[1:3]
    if not np.isfinite(fields).all(): raise ValueError('Nonfinite fields')
    out, stats = [], []
    for t, (s,p) in enumerate(zip(source, raw, strict=True)):
        k=t//4; nxt=min(k+1,len(fields)-1); lam=(t%4)/4
        desired=(1-lam)*fields[k,4:7]+lam*fields[nxt,4:7]
        measured, conf=observed_gain(s,p,h,w)
        valid=(1-lam)*(np.linalg.norm(fields[k,:3],axis=0)>.1)+lam*(np.linalg.norm(fields[nxt,:3],axis=0)>.1)
        flow=(1-lam)*motion[k,0]+lam*motion[nxt,0] if t else np.ones((h,w),np.float32)
        weight=np.minimum(conf[0].numpy()/.25,1.)*valid*(.30+.70*np.clip(flow,0,1))
        delta=np.clip((desired-measured.numpy())*LIMIT,-min(cap,RGB_CAP),min(cap,RGB_CAP))*weight[None]*min(alpha,RGB_ALPHA)
        full=cv2.resize(delta.transpose(1,2,0),(W,H),interpolation=cv2.INTER_LINEAR)
        # Soft photometric reliability at original resolution: prevents smooth
        # latent-grid confidence from overwriting invalid saturated highlights.
        smax=s.max(2).astype(np.float32); pmax=p.max(2).astype(np.float32)
        highlight=np.maximum(np.clip((smax-225)/27,0,1),np.clip((pmax-225)/27,0,1))
        highlight=cv2.GaussianBlur(cv2.dilate(highlight,np.ones((9,9),np.uint8)),(0,0),4)
        dark=np.clip(np.minimum(linear(s).mean(2),linear(p).mean(2))/.035,0,1)
        reliability=(1-highlight)*(.15+.85*dark)
        full*=reliability[...,None]
        xy, spot_conf=track[t]
        if xy is not None:
            yy,xx=np.ogrid[:H,:W]
            radius=((xx/(W-1)-xy[0])/.04)**2+((yy/(H-1)-xy[1])/.07)**2
            # Do not introduce extra gain at the moving saturated emitter.
            full*= (1-.8*float(spot_conf)*np.exp(-radius/2))[...,None]
        frame=srgb((linear(p)+EPS)*np.exp(full)-EPS)
        out.append(frame)
        stats.append(dict(frame_index=int(indices[t]),mean_abs_log_correction=float(np.abs(full).mean()),
                          reliability=float(reliability.mean()),mean_log_correction=full.mean((0,1)).tolist(),
                          tracked_spot=track[t]))
    return np.stack(out),stats
HIGH_SIZE = (720, 1248)

LUMA = np.array([.2126, .7152, .0722], dtype=np.float32)

def resize(x, size, interpolation):
    return cv2.resize(x, size[::-1], interpolation=interpolation)

def grid_for(size):
    y, x = np.indices(size, dtype=np.float32)
    return np.stack((x, y), axis=-1)

def warp(x, flow, grid):
    return cv2.remap(x, grid + flow, None, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)

def motion_neighbors(index, fwd, bwd, mask, grid, size):
    height, width = size
    for j, flow, confidence in (
        (index - 1, bwd[index], mask[index]),
        (index + 1, fwd[index], None),
    ):
        if j < 0 or j >= len(mask):
            continue
        if confidence is None:
            confidence = warp(mask[j], flow, grid)
        if size != mask.shape[1:]:
            new_flow = resize(flow, size, cv2.INTER_LINEAR)
            new_flow[..., 0] *= width / flow.shape[1]
            new_flow[..., 1] *= height / flow.shape[0]
            flow = new_flow
            confidence = resize(confidence, size, cv2.INTER_LINEAR)
        field = grid_for(size) if size != mask.shape[1:] else grid
        coords = field + flow
        valid = ((coords[..., 0] >= 0) & (coords[..., 0] <= width - 1) &
                 (coords[..., 1] >= 0) & (coords[..., 1] <= height - 1))
        yield j, flow, confidence * valid, field

def relax(anchor, fwd, bwd, mask, steps, strength, tolerance, clamp):
    """Jacobi steps for an anchored, robust motion-compensated pixel objective."""
    size = anchor.shape[1:3]
    grid = grid_for(mask.shape[1:])
    field = anchor.copy()
    for _ in range(steps):
        next_field = np.empty_like(field)
        for index, target in enumerate(anchor):
            total, weights = target.copy(), np.ones(size, dtype=np.float32)
            for j, flow, support, coords in motion_neighbors(index, fwd, bwd, mask, grid, size):
                moved = warp(field[j], flow, coords)
                delta = np.abs(warp(anchor[j], flow, coords) - target)
                if delta.ndim == 3:
                    delta = delta.mean(axis=-1)
                support *= strength / (1 + (delta / tolerance) ** 2)
                total += (support[..., None] if total.ndim == 3 else support) * moved
                weights += support
            if total.ndim == 3:
                weights = weights[..., None]
            next_field[index] = target + np.clip(total / weights - target, -clamp, clamp)
        field = next_field
    return field

def stable_base(raw, fwd, bwd, mask):
    # Smooth coarse RGB strongly and native texture more conservatively.
    rgb = raw.astype(np.float32) / 255
    low = np.stack([cv2.GaussianBlur(x, (0, 0), 1.4) for x in rgb])
    stable = relax(low, fwd, bwd, mask, 6, 2.5, .09, .10)
    detail = relax(rgb - low, fwd, bwd, mask, 2, .7, .045, .04)
    return np.clip(stable + detail, 0, 1)

def gradient(im):
    return (cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3, scale=.125),
            cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3, scale=.125))

def supported_detail(source, low_source, prediction, size):
    source_y = source.astype(np.float32) @ LUMA / 255
    low_y = low_source.astype(np.float32) @ LUMA / 255
    prediction_y = prediction @ LUMA
    # Retain high-frequency information unavailable at 480p.
    source_log = np.log(source_y + .04)
    native = source_log - resize(
        resize(source_log, size, cv2.INTER_AREA), source_y.shape, cv2.INTER_CUBIC)
    sx, sy = gradient(cv2.GaussianBlur(low_y, (0, 0), 1.0))
    px, py = gradient(cv2.GaussianBlur(prediction_y, (0, 0), 1.0))
    energy_s, energy_p = sx * sx + sy * sy, px * px + py * py
    smooth = lambda x: cv2.GaussianBlur(x, (0, 0), 2.2)
    correlation = smooth(sx * px + sy * py) / np.sqrt(smooth(energy_s) * smooth(energy_p) + 1e-8)
    alignment = np.clip((correlation - .15) / .55, 0, 1)
    # Reject source edges much stronger than the corresponding relit edge.
    edge_ratio = np.sqrt(smooth(energy_p) / (smooth(energy_s) + 1e-6))
    alignment *= np.clip(edge_ratio / .45, 0, 1)
    quality = np.clip((source_y - .025) / .08, 0, 1) * np.clip((.99 - source_y) / .08, 0, 1)
    return np.clip(native, -.20, .20) * resize(alignment, source_y.shape, cv2.INTER_LINEAR) * quality

def enhance(raw, source_native, source_low, fwd, bwd, mask):
    size = raw.shape[1:3]
    base = stable_base(raw, fwd, bwd, mask)
    detail = np.empty((len(raw), *HIGH_SIZE), dtype=np.float32)
    for t, source in enumerate(source_native):
        high = resize(source, HIGH_SIZE,
                      cv2.INTER_AREA if source.shape[0] > HIGH_SIZE[0] else cv2.INTER_CUBIC)
        detail[t] = supported_detail(high, source_low[t], base[t], size)
    detail = relax(detail, fwd, bwd, mask, 2, .95, .07, .09)
    for frame, d in zip(base, detail, strict=True):
        # Remove low-resolution leakage after temporal fusion.
        d -= resize(resize(d, size, cv2.INTER_AREA), HIGH_SIZE, cv2.INTER_CUBIC)
        high = resize(frame, HIGH_SIZE, cv2.INTER_CUBIC).clip(0, 1)
        # Shared RGB gain retains the base chromaticity until gamut clipping.
        rgb = high * np.exp(.9 * d[..., None])
        yield np.rint(rgb * 255).clip(0, 255).astype(np.uint8)
def gain_temporal(raw, guided, fwd, bwd, mask):
    """Robust anchored propagation of log gain, not RGB pixels, at quarter res."""
    size=raw.shape[1:3]; low=(size[0]//4,size[1]//4)
    eps=.01; cap=.75*np.log(1.5)
    fields=[]; valid=[]
    for a,b in zip(raw,guided,strict=True):
        a,b=linear(a),linear(b)
        # Recover the effective previously applied adjustment. Encoding and
        # clipping are not invertible; confidence-weighted spatial averaging
        # avoids turning their small differences into a correction texture.
        delta=np.clip(np.log(b+eps)-np.log(a+eps),-cap,cap)
        weight=np.clip(a.mean(2)/.035,0,1)*np.clip((.98-a.max(2))/.12,0,1)*np.clip((.98-b.max(2))/.12,0,1)
        denominator=resize(weight,low,cv2.INTER_AREA)
        numerator=resize(delta*weight[...,None],low,cv2.INTER_AREA)
        gain=numerator/np.maximum(denominator[...,None],.04)
        fields.append(gain.astype(np.float32));valid.append(denominator.astype(np.float32))
    anchor=np.stack(fields); valid=np.stack(valid)
    # Resample Source flows with correct displacement scaling, retaining the
    # cache's forward/backward reliability and suppressing invalid observations.
    def downflow(flow):
        x=np.stack([resize(f,low,cv2.INTER_LINEAR) for f in flow]); x[...,0]*=low[1]/size[1];x[...,1]*=low[0]/size[0];return x
    lm=np.stack([resize(m,low,cv2.INTER_AREA) for m in mask])*np.clip(valid/.25,0,1)
    stable=relax(anchor,downflow(fwd),downflow(bwd),lm,steps=12,strength=4.,tolerance=.18,clamp=.22)
    stable=np.clip(stable,-cap,cap)
    result=[]
    for frame, gain in zip(raw,stable,strict=True):
        a=linear(frame);full=resize(gain,size,cv2.INTER_LINEAR)
        # Preserve the tracked method's highlight reliability at full scale.
        # Never apply gain to saturated cores/black pixels.
        dark=np.clip(a.mean(2)/.035,0,1)
        highlight=np.clip((frame.max(2).astype(np.float32)-225)/27,0,1)
        highlight=cv2.GaussianBlur(cv2.dilate(highlight,np.ones((9,9),np.uint8)),(0,0),4)
        full*=((1-highlight)*(.15+.85*dark))[...,None]
        result.append(srgb((a+eps)*np.exp(full)-eps))
    return np.stack(result),dict(steps=12,strength=4.,robust_tolerance=.18,change_cap=.22,log_gain_cap=cap,
        gain_grid=list(low),anchor_mae=float(np.abs(anchor).mean()),smoothed_mae=float(np.abs(stable).mean()))
