#!/usr/bin/env python3
"""Run a bundled GLOSS-Relight example through the unchanged inference entry point."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def cases():
    manifest=json.loads((ROOT/"examples/cases.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version")!=1:
        raise ValueError("Unsupported example manifest")
    return manifest["cases"]


def example_file(relative):
    p=(ROOT/relative).resolve(strict=True)
    if not p.is_relative_to(ROOT/"examples") or not p.is_file():
        raise ValueError(f"Invalid example asset: {relative}")
    return p


def select_case(key):
    matches=[c for c in cases() if key in (c["key"],c["case_id"])]
    if len(matches)!=1:
        raise ValueError(f"Unknown example {key!r}; use --list")
    return matches[0]


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list",action="store_true",help="List the bundled examples and recommended lighting presets")
    p.add_argument("--case",help="Example name or numeric case ID (e.g. beach or 010461)")
    p.add_argument("--mode",choices=("text","reference"),default="text",
                   help="Text/preset control or automatic aligned first-frame reference control")
    p.add_argument("--template",help="Override the example's default lighting template (text mode)")
    p.add_argument("--prompt",help="Custom lighting prompt (text mode)")
    p.add_argument("--recipe-json",type=Path,help="Custom structured renderer parameters (text mode)")
    p.add_argument("--postprocess",action="store_true",help="Enable source-guided Temporal RGB + SS")
    p.add_argument("--output",type=Path,help="New output directory; defaults to outputs/<case>/<mode>_<lighting>_<raw|ss>")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--geometry-device")
    p.add_argument("--frames",type=int,default=None,help="Use the first 5–81 frames; defaults to the full example")
    p.add_argument("--seed",type=int,default=20261026)
    p.add_argument("--ev",type=float)
    p.add_argument("--strength",type=float,default=1.)
    for name in ("checkpoint","model-root","geometry-model-root","torch-cache","raft-hub"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--verify-base",action="store_true")
    p.add_argument("--prepare-only",action="store_true",help="Generate and save conditioning only (automatic geometry still needs CUDA)")
    p.add_argument("--dry-run",action="store_true",help="Print the resolved inference command without starting models")
    return p


def slug(value):
    return re.sub(r"[^a-zA-Z0-9_-]+","_",value).strip("_")[:60] or "custom"


def command(a):
    if not a.case:
        raise ValueError("--case is required (or use --list)")
    c=select_case(a.case)
    count=int(c["video"]["frames"])
    frames=count if a.frames is None else a.frames
    if not 5<=frames<=min(count,81):
        raise ValueError(f"--frames must be in [5,{min(count,81)}]")
    if not math.isfinite(a.strength) or a.strength<=0:
        raise ValueError("--strength must be positive and finite")
    if a.ev is not None and not math.isfinite(a.ev):
        raise ValueError("--ev must be finite")
    if a.prepare_only and a.postprocess:
        raise ValueError("--prepare-only and --postprocess cannot be combined")
    if a.template and a.recipe_json:
        raise ValueError("Choose --template or --recipe-json")
    cmd=[sys.executable,str(ROOT/"inference.py"),"--source",str(example_file(c["source"])),
         "--frames",str(frames),"--start-frame",str(c["source_start_frame"]),
         "--device",a.device,"--seed",str(a.seed),"--save-gbuffer"]
    if a.mode=="reference":
        if a.template or a.prompt or a.recipe_json or a.strength!=1.:
            raise ValueError("Reference mode uses only the bundled reference frame; text/recipe and strength overrides belong to text mode")
        if c["reference_frame_index"]!=c["source_start_frame"]:
            raise ValueError("Example reference is not aligned with its Source anchor")
        cmd+=["--reference-image",str(example_file(c["reference_image"]))]
        name="reference"
    else:
        if a.recipe_json:
            recipe=a.recipe_json.resolve(strict=True)
            cmd+=["--recipe-json",str(recipe)]
            name="text_recipe_"+slug(recipe.stem)
        elif a.template:
            cmd+=["--template",a.template]
            name="text_"+slug(a.template)
        elif a.prompt:
            # Let the existing prompt-to-template parser determine the recipe.
            name="text_prompt_"+hashlib.sha256(a.prompt.encode()).hexdigest()[:8]
        else:
            cmd+=["--template",c["default_template"],"--prompt",c["benchmark_lighting_prompt"]]
            name="text_"+slug(c["default_template"])
        if a.prompt:cmd+=["--prompt",a.prompt]
        if a.strength!=1.:cmd+=["--strength",str(a.strength)]
    if a.ev is not None:cmd+=["--ev",str(a.ev)]
    if a.geometry_device:cmd+=["--geometry-device",a.geometry_device]
    for flag in ("checkpoint","model_root","geometry_model_root","torch_cache","raft_hub"):
        p=getattr(a,flag)
        if p is not None:cmd+=["--"+flag.replace("_","-"),str(p.resolve())]
    if a.verify_base:cmd.append("--verify-base")
    if a.prepare_only:cmd.append("--prepare-only")
    if a.postprocess:cmd.append("--postprocess")
    suffix="_prepare" if a.prepare_only else "_ss" if a.postprocess else "_raw"
    out=(a.output.resolve() if a.output else ROOT/"outputs"/c["key"]/(name+suffix))
    cmd+=["--output",str(out)]
    return c,cmd,out


def main():
    p=parser()
    a=p.parse_args()
    if a.list:
        print(f"{'Example':<12} {'Case ID':<8} {'Category':<18} {'Default template':<17} Suggested templates")
        for c in cases():
            print(f"{c['key']:<12} {c['case_id']:<8} {c['category']:<18} {c['default_template']:<17} "+", ".join(c["suggested_templates"]))
        return
    try:c,cmd,out=command(a)
    except (ValueError,FileNotFoundError) as exc:p.error(str(exc))
    shown=subprocess.list2cmdline(cmd) if os.name=="nt" else shlex.join(cmd)
    print(f"Example: {c['key']} ({c['case_id']}) | Mode: {a.mode}",flush=True)
    print(shown,flush=True)
    if a.dry_run:return
    if out.exists():p.error(f"Output already exists: {out}; choose a new --output")
    subprocess.run(cmd,cwd=ROOT,check=True)

if __name__=="__main__":main()
