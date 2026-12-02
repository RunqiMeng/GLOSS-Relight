# Standalone A4 inference release; extracted from the verified implementation.
#!/usr/bin/env python3
"""Standalone GLOSS-Relight A4 one-step inference with explicit lighting controls."""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--normal",type=Path,help="Optional precomputed first-frame normal")
    p.add_argument("--depth",type=Path,help="Optional precomputed first-frame relative depth")
    p.add_argument("--model-root",type=Path,default=Path(os.environ.get("GLOSS_WAN_ROOT",ROOT/"model_assets/Wan2.1-T2V-1.3B")))
    from gear.geometry import geometry_args
    geometry_args(p)
    p.add_argument("--template", help="An explicit preset, e.g. left_golden_hour, overcast, right_warm")
    p.add_argument("--recipe-json", type=Path, help="Explicit A4 renderer parameters")
    p.add_argument("--prompt", help="Lighting text; overrides preset text, or selects a supported preset when unambiguous. Omit with a reference image for automatic reference-only control.")
    r = p.add_mutually_exclusive_group()
    r.add_argument("--reference-image", type=Path)
    r.add_argument("--reference-video", type=Path, help="Only the selected first reference frame is decoded")
    p.add_argument("--reference-index", type=int, default=None)
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--frames", type=int, help="Number of real frames (default: up to 81)")
    p.add_argument("--height", type=int); p.add_argument("--width", type=int)
    p.add_argument("--ev", type=float, default=None)
    p.add_argument("--strength", type=float, default=1.)
    p.add_argument("--seed", type=int, default=20261026)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--torch-cache", type=Path, help="TORCH_HOME for model dependencies")
    p.add_argument("--raft-hub", type=Path, help="Optional separate torch hub directory for RAFT")
    p.add_argument("--checkpoint",type=Path,default=Path(os.environ.get("GLOSS_CHECKPOINT",ROOT/"model.safetensors")),help="Trained GLOSS checkpoint (GLOSS_CHECKPOINT)")
    p.add_argument("--verify-base", action="store_true", help="Verify all base model file SHA-256 hashes")
    p.add_argument("--save-gbuffer", action="store_true")
    p.add_argument("--postprocess", action="store_true", help="Enable tracked RGB guidance, Temporal RGB and SS")
    p.add_argument("--raw", action="store_true", help="Explicitly request the default raw prediction")
    p.add_argument("--disable-tracking", action="store_true", help="Use the original trained temporal forward without tracked spotlight inference refinement")
    p.add_argument("--prepare-only", action="store_true", help="Prepare G-buffer only, no Wan model (CUDA needed if geometry is estimated)")
    return p


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def initialize(a):
    if a.torch_cache:
        os.environ["TORCH_HOME"] = str(a.torch_cache.resolve())
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch, cv2
    import gear.lighting as lighting  # Initialize numerical libraries before fixing CPU thread count.
    cv2.setNumThreads(2); torch.set_num_threads(4)
    return torch


def template_from_text(prompt):
    p = prompt.lower().replace("_", " ").replace("-", " ")
    directions = [d for d, expr in [("left", r"\bfrom (?:the )?left\b"), ("right", r"\bfrom (?:the )?right\b"),
                                     ("top", r"\b(?:from (?:directly )?above|overhead|from the top)\b")] if re.search(expr, p)]
    if len(directions) > 1:
        raise ValueError("Multiple explicit directions: provide --recipe-json")
    d = directions[0] if directions else None
    styles = [style for style, key in [("golden_hour", "golden hour"), ("blue_hour", "blue hour"), ("overcast", "overcast"), ("moonlit_night", "moonlight")] if key in p or (style == "moonlit_night" and "moonlit night" in p)]
    if len(styles) > 1:
        raise ValueError("Ambiguous atmosphere: use --template or --recipe-json")
    if styles:
        style = styles[0]
        if d and style in {"golden_hour", "blue_hour"}:
            return f"{'up' if d == 'top' else d}_{style}"
        return style
    colors = [c for c in ("warm", "cool", "neutral", "red", "green", "blue") if re.search(rf"\b{c}\b", p)]
    if d and len(colors) <= 1:
        return d if not colors else f"{d}_{colors[0]}"
    raise ValueError("No unambiguous supported lighting preset in text. Specify --template or --recipe-json.")


def lighting(a):
    from gear.lighting import template
    if a.template and a.recipe_json:
        raise ValueError("Choose either --template or --recipe-json")
    if not math.isfinite(a.strength) or a.strength <= 0:
        raise ValueError("Invalid strength")
    if a.recipe_json:
        j = json.loads(a.recipe_json.read_text())
        recipe = copy.deepcopy(j.get("recipe", j))
        ev = float(j.get("ev", 0.))
        prompt = a.prompt or j.get("prompt")
        if not prompt:
            raise ValueError("An explicit recipe also requires text (--prompt or JSON prompt)")
        return recipe, prompt, a.ev if a.ev is not None else ev, "explicit_recipe"
    key = a.template or template_from_text(a.prompt or "")
    presets = json.loads((ROOT / "configs" / "lighting_presets.json").read_text())
    if key in presets:
        v = presets[key]; recipe = copy.deepcopy(v["recipe"])
        if "target_point_rgb" in recipe:
            recipe["target_point_rgb"] = [x * a.strength for x in recipe["target_point_rgb"]]
        return recipe, a.prompt or v["prompt"], a.ev if a.ev is not None else v["ev"], key
    recipe, prompt = template(key, a.strength)
    return recipe, a.prompt or prompt, 0. if a.ev is None else a.ev, key


def geometry_input(a, gh, gw):
    import numpy as np, torch
    from PIL import Image
    from torch.nn import functional as F
    from scipy.ndimage import gaussian_filter
    import gear.lighting as c
    from utils.video_io import read_frames
    def anchor_file(path):
        return path / f"{a.start_frame:06d}.png" if path.is_dir() else path
    with Image.open(anchor_file(a.normal)) as im:
        n = torch.from_numpy(np.array(im.convert("RGB").resize((gw, gh), Image.Resampling.BILINEAR))).permute(2, 0, 1).float() / 255.
    depth = anchor_file(a.depth)
    if depth.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"}:
        d = torch.from_numpy(read_frames(depth, [a.start_frame], gh, gw, 300)[0]).permute(2, 0, 1).float() / 255.
        return c.geometry(n, d)
    with Image.open(depth) as im:
        arr = np.asarray(im)
        if arr.ndim == 3:
            d = torch.from_numpy(np.array(im.convert("RGB").resize((gw, gh), Image.Resampling.BILINEAR))).permute(2, 0, 1).float()/255.
            return c.geometry(n, d)
        if not (im.mode.startswith("I;16") or im.mode == "I" or arr.dtype == np.uint16) or arr.min() < 0 or arr.max() > 65535:
            raise ValueError("Scalar depth must be a uint16 normalized relative-depth PNG (not metric depth)")
        d = torch.from_numpy(arr.astype(np.float32)/65535.)[None, None]
        d = F.interpolate(d, (gh, gw), mode="bilinear", align_corners=False)[0]
    # Same actual A4 geometric operations, without inverting a palette twice.
    normal, valid = c.decode_scene_normal(n)
    smooth = F.avg_pool2d(F.pad(d[None], (2, 2, 2, 2), mode="replicate"), 5, 1)[0]
    points = c.backproject_relative_depth(smooth, 55., .35, 1.65)
    near = torch.from_numpy(gaussian_filter(((d[0]-.25)/.5).clamp(0, 1).numpy(), 5))
    if not all(torch.isfinite(x).all() for x in (normal, d, points)) or float(valid.mean()) < .05:
        raise ValueError("Invalid estimated geometry")
    return normal, d, points, valid, near


def prepare(a, out):
    import numpy as np, torch
    from PIL import Image
    import gear.lighting as cond
    from gear.lighting import paired_anchor
    from gear.motion import attach_motion
    from utils.video_io import read_frames, video_info
    from utils.video_io import video_fps
    info = video_info(a.source)
    n = min(81, int(info["nb_frames"]) - a.start_frame) if a.frames is None else a.frames
    if not (0 <= a.start_frame and 5 <= n <= 81 and a.start_frame + n <= int(info["nb_frames"])):
        raise ValueError("Require 5–81 consecutive valid source frames; process longer videos in separate clips")
    if (a.height is None) != (a.width is None):
        raise ValueError("Provide both dimensions or neither")
    h, w = (a.height, a.width) if a.height is not None else ((832, 480) if int(info["height"]) > int(info["width"]) else (480, 832))
    if min(h,w)<32 or h%32 or w%32 or h*w>480*832:
        raise ValueError("Inference resolution must be positive multiples of 32 within the 480x832 pixel budget")
    real_indices = list(range(a.start_frame, a.start_frame+n))
    source = read_frames(a.source, real_indices, h, w, 300)
    padded = 1+4*math.ceil((n-1)/4); extra = padded - n
    indices = real_indices + [real_indices[-1]]*extra
    if extra: source = np.concatenate((source, np.repeat(source[-1:], extra, axis=0)), axis=0)
    reference_only = bool(a.reference_image or a.reference_video) and not any((a.prompt,a.template,a.recipe_json))
    if reference_only:
        if a.strength != 1.:
            raise ValueError("--strength applies only to explicit lighting recipes; the reference defines the observed change")
        recipe, prompt, ev, key = None, None, 0. if a.ev is None else a.ev, "automatic_reference"
    else:
        recipe, prompt, ev, key = lighting(a)
    if not math.isfinite(float(ev)):
        raise ValueError("Invalid EV")
    if (a.normal is None) != (a.depth is None):
        raise ValueError("Provide both --normal and --depth, or omit both for automatic geometry")
    if a.normal is None:
        from gear.geometry import estimate_first_frame
        a.normal,a.depth,geometry_meta = estimate_first_frame(source[0],out/"geometry",a)
    else:
        geometry_meta = dict(mode="provided",normal=str(a.normal.resolve()),depth=str(a.depth.resolve()),
                             source_frame_index=a.start_frame,target_used=False)
    geom = geometry_input(a, h//8, w//8)
    audit = {"condition_mode": "source_only", "lighting_preset": key,"geometry":geometry_meta}
    if a.reference_image or a.reference_video:
        if a.reference_image:
            with Image.open(a.reference_image) as im:
                reference = np.array(im.convert("RGB").resize((w,h),Image.Resampling.BILINEAR))
        else:
            ref_index = a.start_frame if a.reference_index is None else a.reference_index
            reference = read_frames(a.reference_video, [ref_index], h, w, 300)[0]
        if reference_only:
            from gear.reference_control import infer_reference
            anchor, recipe, prompt, fit = infer_reference(geom, source[0], reference)
            fit["ev_source"] = "neutral_reference_default" if a.ev is None else "explicit_user_ev"
        else:
            anchor, recipe, fit = paired_anchor(geom, source[0], reference, recipe)
            fit["reference_mode"] = "explicit_text_or_recipe"
        audit.update(fit, condition_mode="reference_guided", target_used_for_gbuffer=True, later_target_used=False)
    else:
        anchor = cond.render(geom, recipe)
    sample = dict(anchor_condition=anchor, recipe=recipe, audit=audit, video_source=torch.from_numpy(source.copy()).permute(3,0,1,2).float()/127.5-1,
                  source_path=str(a.source.resolve()), sample_id=a.source.stem, caption_relight=prompt, frames_indices=indices,
                  target_loaded=False, photometric_control=torch.tensor([float(ev)]), video_original_length=n)
    attach_motion(sample, out/"cache/dis")
    if not a.disable_tracking:
        configure_tracking(sample, source)
    return sample, source, n, (h,w), video_fps(str(a.source))


def configure_tracking(sample, source):
    from gear.lighting import track_spot
    track = track_spot(source, sample["recipe"].get("headlight_xy"))
    sample["track"] = track
    sample["audit"].update(tracked_rgb_protocol="tracked_suppression_v1", tracked_spot=track,
                           suppression_cap=1.5, target_tracking=False, anchor_preserved=True)


def configuration(a):
    cfg = json.loads((ROOT/"configs/model.json").read_text())
    for name,x in cfg["base_files"].items():
        p=a.model_root/name
        if not p.is_file() or p.stat().st_size!=x["size"]:
            raise FileNotFoundError(f"Base model asset missing or differs in size: {p}")
        if a.verify_base and sha(p)!=x["sha256"]:
            raise ValueError(f"Base model SHA256 mismatch: {p}")
    return {**cfg["model_config"], "model_root":str(a.model_root.resolve())}, cfg


def build(a, out, state=None):
    import torch
    from safetensors.torch import load_file
    import models.model as api
    cfg, meta = configuration(a)
    state = load_file(str(a.checkpoint.resolve()),device="cpu") if state is None else state
    model = api.build_fresh(cfg, out/"cache/prompts", a.device).eval()
    api.load_weights(model, state)
    return model


def generate(model, sample, a):
    import torch
    import models.model as api
    torch.manual_seed(a.seed)
    prediction = api.predict(model, sample, blend=1.)
    fields = model.remove_condition_adapter.last_predicted_templates[0].detach().float().cpu().numpy()
    return prediction, fields


def save_conditions(out, sample, fields=None):
    import numpy as np
    from gear.lighting import CHANNELS
    from gear.lighting import color_preview
    anchor = sample["anchor_condition"].numpy()
    np.savez_compressed(out/"gbuffer.npz", fields=anchor, channels=CHANNELS, source_frame_index=sample["frames_indices"][0])
    color_preview(anchor,out/"gbuffer.jpg")
    if fields is not None:
        np.savez_compressed(out/"dynamic_gbuffer.npz", fields=fields, channels=CHANNELS,source_frame_indices=sample["frames_indices"][::4])
        for k in sorted({0,len(fields)//2,len(fields)-1}):
            color_preview(fields[k],out/f"dynamic_gbuffer_{sample['frames_indices'][::4][k]:06d}.jpg")


def postprocess(a, out, sample, source, fields, prediction, n, size, fps):
    import cv2, numpy as np, torch
    import utils.video_io as io
    from postprocessing.raft_flow import compute_flows
    import postprocessing.raft_flow as flowmod
    from torchvision.models.optical_flow import Raft_Large_Weights
    from utils.video_io import read_frames
    from utils.video_io import save_video
    import postprocessing.stabilization as ss
    from postprocessing.stabilization import gain_temporal
    p = out/"raw_padded.mp4" if n != len(source) else out/"raw.mp4"
    if n != len(source): save_video(prediction,p,str(a.source))
    raw = read_frames(p,list(range(len(source))),*size,300)
    # The tracked correction uses only Source, actual buffer and raw prediction.
    if not a.disable_tracking:
        from functools import partial
        correction = partial(ss.tracked_rgb_correction, motion=sample['condition_confidence'].detach().float().cpu().numpy(), track=sample['track'])
    else:
        correction = ss.basic_rgb_correction
    corrected, stats = correction(source,raw,fields,sample["frames_indices"],sample["frames_indices"][::4],alpha=.75,cap=float(np.log(1.5)))
    tensor = torch.from_numpy(corrected).permute(3,0,1,2).float()/127.5-1
    guided_path=out/"rgb_guided_padded.mp4" if n!=len(source) else out/"rgb_guided.mp4"
    save_video(tensor,guided_path,str(a.source))
    if n!=len(source): save_video(tensor[:,:n],out/"rgb_guided.mp4",str(a.source))
    if a.raft_hub: torch.hub.set_dir(str(a.raft_hub.resolve()))
    weights=Raft_Large_Weights.C_T_SKHT_V2
    checkpoint=Path(torch.hub.get_dir())/"checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth"
    if not checkpoint.is_file(): weights.get_state_dict(progress=True,check_hash=True)
    native=io.video(a.source,sample["frames_indices"]); low=io.resized(native,size)
    cache=out/"cache/raft.pt"
    flow=compute_flows(str(a.source),cache,flowmod,torch.device(a.device),frames_rgb=low)
    fwd,bwd=(flow[k].permute(0,2,3,1).contiguous().float().numpy() for k in ("fwd","bwd"));mask=flow["mask"][:,0].float().numpy()
    raw,guided=io.video(p),io.video(guided_path)
    temporal, params=gain_temporal(raw,guided,fwd,bwd,mask)
    io.encode(out/"temporal_rgb.mp4",temporal[:n],fps)
    ss.HIGH_SIZE=tuple(x*3//2 for x in size)
    high=ss.enhance(temporal,native,low,fwd,bwd,mask)
    from itertools import islice
    io.encode(out/"temporal_rgb_ss_high.mp4",islice(high,n),fps)
    io.encode(out/"temporal_rgb_ss.mp4",(ss.resize(x,size,cv2.INTER_AREA) for x in io.video(out/"temporal_rgb_ss_high.mp4")),fps)
    dump(out/"postprocess.json",{"protocol":"temporal_rgb_ss_v1","target_used":False,"alpha":.75,"cap":float(np.log(1.5)),"frames":n,"rgb_stats":stats[:n],"temporal":params})


def main():
    a=parser().parse_args()
    if a.raw and a.postprocess: raise ValueError("Choose --raw or --postprocess")
    initialize(a)
    import torch
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    sample,source,n,size,fps=prepare(a,out)
    dump(out/"metadata.json",{"protocol":"v20_motion_observed_gbuffer8_v2","step":10000,"source_frames_indices":sample["frames_indices"],"real_frames":n,
                            "prediction_resolution":list(size),"fps":fps,"seed":a.seed,"recipe":sample["recipe"],"prompt":sample["caption_relight"],"audit":sample["audit"]})
    if a.prepare_only:
        save_conditions(out,sample);print("PREPARED",out);return
    model=build(a,out)
    prediction,fields=generate(model,sample,a)
    if a.save_gbuffer or a.postprocess: save_conditions(out,sample,fields)
    from utils.video_io import save_video
    save_video(prediction[:,:n],out/"raw.mp4",str(a.source))
    model.clear_runtime();del model;gc.collect();torch.cuda.empty_cache()
    if a.postprocess: postprocess(a,out,sample,source,fields,prediction,n,size,fps)
    print("DONE",out,flush=True)


if __name__=="__main__":main()
