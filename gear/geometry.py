"""Source-only first-frame geometry for the flat GLOSS-Relight inference CLI.

Estimator models live in a separate asset directory and are never imported by
the Wan process. Run python -m scripts.setup_geometry_assets once before automatic inference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS = Path(os.environ.get("GLOSS_GEOMETRY_ROOT", ROOT / "model_assets/geometry"))
DSINE_REVISION = "a6b7d253d515f57404002da58f0c61e90d0387a3"
DA2_REVISION = "a561b849ebae10a6f5ef49e26c83cbbcd36c71bf"


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def geometry_args(parser):
    parser.add_argument("--geometry-model-root", type=Path, default=DEFAULT_ASSETS,
                        help="Installed DSINE/DA2 asset directory (GLOSS_GEOMETRY_ROOT)")
    parser.add_argument("--geometry-device", help="CUDA device for first-frame estimators; defaults to --device")
    parser.add_argument("--geometry-max-side", type=int, default=832,
                        help="Maximum first-frame estimator input side; 0 preserves the aligned inference size")


def installed_assets(root):
    root = Path(root).resolve()
    files = dict(dsine_repo=root/"DSINE-hub", dsine_checkpoint=root/"dsine.pt",
                 depth_repo=root/"Depth-Anything-V2", depth_checkpoint=root/"depth_anything_v2_vits.pth")
    required = [files["dsine_repo"]/"hubconf.py", files["dsine_repo"]/"models/dsine.py",
                files["depth_repo"]/"depth_anything_v2/dpt.py", files["dsine_checkpoint"], files["depth_checkpoint"]]
    missing = [str(x) for x in required if not x.is_file()]
    if missing:
        raise FileNotFoundError("Geometry assets missing: " + ", ".join(missing) +
                                f". Run python -m scripts.setup_geometry_assets --root {root} first.")
    return files


def estimate_first_frame(frame, out, args):
    """Estimate from the exact frame decoded by the inference reader, not Target."""
    assets = installed_assets(args.geometry_model_root)
    device = args.geometry_device or args.device
    if not str(device).startswith("cuda"):
        raise ValueError("Automatic DSINE requires a CUDA device; provide --normal and --depth for CPU preprocessing.")
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected the aligned uint8 RGB Source anchor")
    if args.geometry_max_side < 0:
        raise ValueError("--geometry-max-side must be >= 0")
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    first = out/"source_first.png"
    im = Image.fromarray(frame, mode="RGB")
    if args.geometry_max_side:
        im.thumbnail((args.geometry_max_side, args.geometry_max_side), Image.Resampling.BILINEAR)
    im.save(first)
    metadata = dict(mode="pretrained_source_first_frame", source_frame_index=args.start_frame,
                    aligned_resolution=list(frame.shape[:2]), estimator_resolution=[im.height, im.width],
                    input_sha256=file_sha(first), target_used=False,
                    normal_model="DSINE (authors' linked Torch Hub integration)",
                    depth_model="Depth Anything V2 Small relative", normal_encoding="DSINE RGB uint8",
                    depth_encoding="uint16, near-is-high, first-frame min-max normalized")
    started = time.perf_counter()
    env = os.environ.copy()
    dependency_dir = Path(args.geometry_model_root).resolve()/"python"
    if dependency_dir.is_dir():
        env["PYTHONPATH"] = str(dependency_dir) + os.pathsep + env.get("PYTHONPATH", "")
    # Separate processes release all estimator CUDA memory before Wan loads.
    for kind, repo, checkpoint, output in (
        ("normal", assets["dsine_repo"], assets["dsine_checkpoint"], out/"normal.png"),
        ("depth", assets["depth_repo"], assets["depth_checkpoint"], out/"depth.png"),
    ):
        print(f"Estimating {kind} with pretrained first-frame model...", flush=True)
        t = time.perf_counter()
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", kind,
                        "--repo", str(repo), "--checkpoint", str(checkpoint), "--image", str(first),
                        "--output", str(output), "--device", str(device)], cwd=repo, env=env, check=True)
        metadata[kind+"_seconds"] = round(time.perf_counter()-t, 3)
        metadata[kind+"_checkpoint_sha256"] = file_sha(checkpoint)
        metadata[kind+"_sha256"] = file_sha(output)
        metadata[kind+"_code_revision"] = subprocess.check_output(
            ["git","-C",str(repo),"rev-parse","HEAD"], text=True).strip()
    metadata["total_seconds"] = round(time.perf_counter()-started,3)
    (out/"geometry.json").write_text(json.dumps(metadata,indent=2)+"\n")
    return out/"normal.png", out/"depth.png", metadata


def worker(args):
    import torch
    import cv2
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Pretrained automatic geometry requires CUDA")
    torch.cuda.set_device(device.index if device.index is not None else 0)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve()!=ROOT]
    if args.worker == "normal":
        # Load the same Hub model and preprocessing, but do not download an
        # ImageNet initialization whose weights are immediately overwritten.
        sys.path.insert(0, str(args.repo))
        from models import dsine
        from hubconf import Predictor
        encoder = dsine.Encoder
        def uninitialized_encoder(*pos, **kw):
            kw["pretrained"] = False
            return encoder(*pos, **kw)
        dsine.Encoder = uninitialized_encoder
        try:
            net = dsine.DSINE()
        finally:
            dsine.Encoder = encoder
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"], strict=True)
        net = net.to(device).eval()
        net.pixel_coords = net.pixel_coords.to(device)
        predictor = Predictor(net)
        with torch.inference_mode():
            normal = predictor.infer_pil(Image.open(args.image).convert("RGB"))[0].detach().float().cpu().numpy()
        if normal.ndim != 3 or normal.shape[0] != 3 or not np.isfinite(normal).all():
            raise ValueError("DSINE did not return a finite CHW normal map")
        lengths = np.linalg.norm(normal, axis=0)
        if not np.isfinite(lengths).all() or np.mean(lengths>.1)<.95:
            raise ValueError("Invalid DSINE normal vectors")
        # The existing A4 decoder negates the DSINE normals; do not negate twice.
        rgb = ((np.clip(normal, -1, 1)+1)*127.5).astype(np.uint8).transpose(1,2,0)
        Image.fromarray(rgb).save(args.output)
    else:
        sys.path.insert(0, str(args.repo))
        from depth_anything_v2.dpt import DepthAnythingV2
        net = DepthAnythingV2(encoder="vits",features=64,out_channels=[48,96,192,384])
        net.load_state_dict(torch.load(args.checkpoint,map_location="cpu",weights_only=True),strict=True)
        net = net.to(device).eval()
        with torch.inference_mode():
            raw = np.asarray(net.infer_image(cv2.imread(str(args.image)),518), dtype=np.float32)
        if raw.ndim != 2 or not np.isfinite(raw).all() or float(raw.max()-raw.min()) <= 1e-8:
            raise ValueError("Invalid or constant DA2 depth")
        data = np.rint((raw-raw.min())/(raw.max()-raw.min())*65535).astype(np.uint16)
        Image.fromarray(data).save(args.output)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--worker", choices=("normal","depth"), required=True)
    for field in ("repo","checkpoint","image","output"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--device",required=True)
    worker(p.parse_args())
