"""Download or verify GLOSS-Relight inference assets without changing model weights."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from gear.geometry import DEFAULT_ASSETS, file_sha, installed_assets, DSINE_REVISION, DA2_REVISION

ROOT = Path(__file__).resolve().parent
WAN_REVISION = "37ec512624d61f7aa208f7ea8140a131f93afc9a"
GEOMETRY_SHA = {
    "dsine.pt": "629472c66ea9ec83bab6ba7c957ad7d983bb9c91063a54ad74ff5b8229cbf22f",
    "depth_anything_v2_vits.pth": "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378",
}


def verify(path, expected, size=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Unexpected file size: {path}")
    actual = file_sha(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}; expected {expected}, got {actual}")
    print("VERIFIED", path.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan-root", type=Path, default=Path(os.environ.get("GLOSS_WAN_ROOT", ROOT/"model_assets/Wan2.1-T2V-1.3B")))
    parser.add_argument("--geometry-root", type=Path, default=DEFAULT_ASSETS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", type=Path, help="Use a local trained GLOSS checkpoint")
    group.add_argument("--checkpoint-repo", help="Hugging Face model repository containing model.safetensors")
    parser.add_argument("--checkpoint-revision", default=None)
    parser.add_argument("--check-only", action="store_true", help="Verify existing files; no downloads or writes")
    parser.add_argument("--skip-geometry", action="store_true", help="For inference with supplied Normal/Depth")
    parser.add_argument("--with-postprocess", action="store_true", help="Prepare optional RAFT-Large weights")
    args=parser.parse_args()
    config=json.loads((ROOT/"configs/model.json").read_text(encoding="utf-8"))
    wan=args.wan_root.resolve()
    trained=(args.checkpoint or Path(os.environ.get("GLOSS_CHECKPOINT",ROOT/"model.safetensors"))).resolve()
    if not args.check_only:
        from huggingface_hub import hf_hub_download
        if args.checkpoint_repo and not trained.exists():
            trained=Path(hf_hub_download(args.checkpoint_repo,"model.safetensors",
                         revision=args.checkpoint_revision,local_dir=trained.parent)).resolve()
    if not trained.is_file():
        raise FileNotFoundError(
            "The trained GLOSS model is separate from the GitHub source. Supply --checkpoint "
            "or --checkpoint-repo, or place model.safetensors next to inference.py."
        )
    verify(trained, config["weights_sha256"])
    for name, info in config["base_files"].items():
        path=wan/name
        if not path.is_file() and not args.check_only:
            hf_hub_download(config["base_model"], name, revision=WAN_REVISION, local_dir=wan, token=False)
        verify(path, info["sha256"], info["size"])
    if not args.skip_geometry:
        root=args.geometry_root.resolve()
        if not args.check_only:
            subprocess.run([sys.executable,"-m","scripts.setup_geometry_assets","--root",str(root)],cwd=ROOT,check=True)
        assets=installed_assets(root)
        for key,revision in (("dsine_repo",DSINE_REVISION),("depth_repo",DA2_REVISION)):
            actual=subprocess.check_output(["git","-C",str(assets[key]),"rev-parse","HEAD"],text=True).strip()
            if actual!=revision:
                raise ValueError(f"Unexpected estimator revision {actual}: {assets[key]}")
        for name,sha in GEOMETRY_SHA.items():
            verify(root/name,sha)
    if args.with_postprocess:
        import torch
        from torchvision.models.optical_flow import Raft_Large_Weights
        weights=Raft_Large_Weights.C_T_SKHT_V2
        path=Path(torch.hub.get_dir())/"checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth"
        if args.check_only:
            if not path.is_file() or not file_sha(path).startswith("ff5fadd5"):
                raise ValueError(f"Missing or invalid RAFT checkpoint: {path}")
        else:
            weights.get_state_dict(progress=True,check_hash=True)
        print("VERIFIED",path.name,flush=True)
    print("ASSETS READY",flush=True)
    print("GLOSS_WAN_ROOT=",wan,sep="")
    print("GLOSS_CHECKPOINT=",trained,sep="")
    if not args.skip_geometry: print("GLOSS_GEOMETRY_ROOT=",args.geometry_root.resolve(),sep="")

if __name__=="__main__":main()
