"""Install verified frozen first-frame geometry models in a separate asset cache."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from gear.geometry import DEFAULT_ASSETS, DSINE_REVISION, DA2_REVISION, file_sha

WEIGHTS = (
    ("camenduru/DSINE","dsine.pt","629472c66ea9ec83bab6ba7c957ad7d983bb9c91063a54ad74ff5b8229cbf22f"),
    ("depth-anything/Depth-Anything-V2-Small","depth_anything_v2_vits.pth","715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378"),
)


def checkout(root, name, url, revision):
    dest=root/name
    if dest.exists():
        actual=subprocess.check_output(["git","-C",str(dest),"rev-parse","HEAD"],text=True).strip()
        if actual!=revision:
            raise ValueError(f"{dest} is at {actual}, expected {revision}; choose a new --root")
        return
    # Stage into a temporary directory. Failed downloads never leave an
    # incomplete repository at the final asset path.
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(prefix=f".{name}-",dir=root) as tmp:
                stage=Path(tmp)/"repo"
                stage.mkdir()
                subprocess.run(["git","-C",str(stage),"init","-q"],check=True)
                subprocess.run(["git","-C",str(stage),"remote","add","origin",url],check=True)
                subprocess.run(["git","-C",str(stage),"-c","http.version=HTTP/1.1","fetch","--depth","1","origin",revision],
                               check=True,timeout=600)
                subprocess.run(["git","-C",str(stage),"checkout","--detach","FETCH_HEAD"],check=True)
                if dest.exists():
                    raise FileExistsError(dest)
                stage.rename(dest)
            return
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            if attempt==2: raise
            print(f"Retrying {name} checkout ({attempt+2}/3)",flush=True)
            time.sleep(3)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=DEFAULT_ASSETS)
    a=p.parse_args()
    root=a.root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    checkout(root,"DSINE-hub","https://github.com/hugoycj/DSINE-hub.git",DSINE_REVISION)
    checkout(root,"Depth-Anything-V2","https://github.com/DepthAnything/Depth-Anything-V2.git",DA2_REVISION)
    if not (root/"python/geffnet").is_dir() and importlib.util.find_spec("geffnet") is None:
        subprocess.run([sys.executable,"-m","pip","install","--no-deps","--target",str(root/"python"),"geffnet==1.0.2"],check=True)
    from huggingface_hub import hf_hub_download
    weights={}
    for repo,name,expected in WEIGHTS:
        path=root/name
        if not path.is_file():
            path=Path(hf_hub_download(repo_id=repo,filename=name,local_dir=root,token=False))
        actual=file_sha(path)
        if actual!=expected:
            raise ValueError(f"Geometry checkpoint checksum mismatch: {path}")
        weights[name]=dict(repo=repo,sha256=actual,bytes=path.stat().st_size)
    (root/"asset_manifest.json").write_text(json.dumps({"DSINE_revision":DSINE_REVISION,
        "DepthAnythingV2_revision":DA2_REVISION,"weights":weights},indent=2)+"\n",encoding="utf-8")
    print("GEOMETRY ASSETS READY:",root,flush=True)

if __name__=="__main__":main()
