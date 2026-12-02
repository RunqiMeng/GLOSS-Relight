# Standalone A4 inference release; extracted from the verified implementation.
import math, json, os, hashlib, time, tempfile, subprocess, shutil, inspect
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm
def warp_flow(frames, past_flows):

    N, _, H, W = frames.shape
    flow_new = past_flows[:, :2].clone()
    flow_new[:, 0, :, :] += torch.arange(W, device=flow_new.device)
    flow_new[:, 1, :, :] += torch.arange(H, device=flow_new.device)[:, None]
    # resides flow_new to [-1, 1]
    flow_new[:, 0] = (flow_new[:, 0] / (W - 1) - 0.5) * 2
    flow_new[:, 1] = (flow_new[:, 1] / (H - 1) - 0.5) * 2
    frame_warp = F.grid_sample(frames, flow_new.permute(0, 2, 3, 1), mode='bicubic', padding_mode='zeros', align_corners=True)

    return frame_warp

def compute_fwdbwd_mask(fwd_flow, bwd_flow, alpha=0.1):

    bwd2fwd_flow = warp_flow(bwd_flow, fwd_flow)
    fwd_lr_error = torch.linalg.norm(fwd_flow + bwd2fwd_flow, dim=1)
    fwd_mask = fwd_lr_error < alpha * (torch.linalg.norm(fwd_flow, dim=1) + torch.linalg.norm(bwd2fwd_flow, dim=1)) + alpha

    fwd2bwd_flow = warp_flow(fwd_flow, bwd_flow)
    bwd_lr_error = torch.linalg.norm(bwd_flow + fwd2bwd_flow, dim=1)
    bwd_mask = bwd_lr_error < alpha * (torch.linalg.norm(bwd_flow, dim=1) + torch.linalg.norm(fwd2bwd_flow, dim=1)) + alpha
    return fwd_mask, bwd_mask

def get_mask_bwds(org_images, flows, past_flows, alpha=0.1, diff_threshold=0.1):

    mask_bwds = torch.ones_like(org_images[:, 0], dtype=torch.bool)
    _, mask_bwds[1:] = compute_fwdbwd_mask(flows[:-1], past_flows[1:], alpha=alpha)
    org_images_warp = warp_flow(org_images[:-1], past_flows[1:])
    mask_bwds[1:] &= (org_images_warp - org_images[1:]).abs().max(dim=1).values < org_images.max().item() * diff_threshold
    mask_bwds = mask_bwds[:, None, ...].repeat(1, 3, 1, 1)
    mask_bwds = (-torch.nn.MaxPool2d(kernel_size=5, stride=1, padding=2)(-mask_bwds.float())).bool()  # dilate error area to enhance robustness

    return mask_bwds

def get_soft_mask_bwds(org_images, flows, past_flows, alpha=0.1, beta=1e2, diff_threshold=0.1, batch_size=64):

    mask_bwds = torch.ones_like(org_images[:, 0])

    for i in tqdm(range(0, len(flows) - 1, batch_size), desc="Computing soft masks"):
        fwd2bwd_flow = warp_flow(flows[:-1][i:i+batch_size], past_flows[1:][i:i+batch_size])
        mask_bwds[i+1:i+1+batch_size] *= torch.sigmoid(-beta * (torch.linalg.norm(past_flows[1:][i:i+batch_size] + fwd2bwd_flow, dim=1) - 
                     ((torch.linalg.norm(past_flows[1:][i:i+batch_size], dim=1) + torch.linalg.norm(fwd2bwd_flow, dim=1)) + 1) * alpha))

        diff_images_warp = warp_flow(org_images[:-1][i:i+batch_size], past_flows[1:][i:i+batch_size])
        diff_images_warp -= org_images[1:][i:i+batch_size]
        diff_images_warp = diff_images_warp.abs_().max(dim=1).values
        mask_bwds[i+1:i+1+batch_size] *= torch.sigmoid(-beta * (diff_images_warp - org_images.max().item() * diff_threshold))

    return mask_bwds[:, None]
def load_video(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) < 2 or fps <= 0:
        raise ValueError(f"Expected at least two frames and positive FPS: {path}")
    return np.stack(frames), fps

def load_flow_cache(path):
    # Older local caches serialized torch.__version__ as a TorchVersion object.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        data = torch.load(path, map_location="cpu", weights_only=True)
    data["signature"]["torch_version"] = str(data["signature"]["torch_version"])
    return data

def compute_flows(source, cache, flowmod, device, frames_rgb=None):
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    import torchvision
    checkpoint=Path(torch.hub.get_dir())/'checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth'
    signature = dict(source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                     backend="torchvision_raft_large_C_T_SKHT_V2", updates=12,
                     alpha=.5, beta=100, rgb_threshold=.1, torch_version=str(torch.__version__),
                     torchvision_version=str(torchvision.__version__),
                     checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                     reference_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     numeric_source_sha256=None if frames_rgb is None else hashlib.sha256(frames_rgb.tobytes()).hexdigest())
    if cache.exists():
        data = load_flow_cache(cache)
        if data["signature"] == signature:
            print("FLOW cache hit", cache, flush=True)
            return data
    data = frames_rgb if frames_rgb is not None else load_video(source)[0]
    frames = torch.from_numpy(data).permute(0, 3, 1, 2).float() / 255
    weights = Raft_Large_Weights.C_T_SKHT_V2
    net = raft_large(weights=weights, progress=True).to(device).eval()
    fwd, bwd = [], [torch.zeros(2, *frames.shape[-2:])]
    started = time.monotonic()
    with torch.inference_mode():
        for i in range(len(frames) - 1):
            # Both directions in one batch; models only see the exported Source.
            a = torch.stack([frames[i], frames[i+1]]).to(device)
            b = torch.stack([frames[i+1], frames[i]]).to(device)
            a, b = weights.transforms()(a, b)
            h,w=a.shape[-2:]
            a=F.pad(a,(0,(-w)%8,0,(-h)%8),mode='replicate')
            b=F.pad(b,(0,(-w)%8,0,(-h)%8),mode='replicate')
            out = net(a, b, num_flow_updates=12)[-1][...,:h,:w].float().cpu()
            fwd.append(out[0]); bwd.append(out[1])
            if (i + 1) % 10 == 0:
                print(f"FLOW {i+1}/{len(frames)-1} elapsed={time.monotonic()-started:.1f}s", flush=True)
    fwd.append(torch.zeros_like(fwd[0]))
    del net, a, b, out
    torch.cuda.empty_cache()
    fwd, bwd = torch.stack(fwd), torch.stack(bwd)
    with torch.no_grad():
        mask = flowmod.get_soft_mask_bwds(frames.to(device), fwd.to(device), bwd.to(device),
                                        alpha=.5, beta=100, diff_threshold=.1, batch_size=4).cpu()
    result = dict(signature=signature, fwd=fwd, bwd=bwd, mask=mask,
                  elapsed_seconds=time.monotonic()-started)
    temp=cache.with_suffix('.tmp.pt')
    torch.save(result, temp)
    temp.replace(cache)
    return result
