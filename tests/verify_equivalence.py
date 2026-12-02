"""Compare two exported inference results without either implementation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("old",type=Path); p.add_argument("new",type=Path)
    args=p.parse_args()
    results={}
    for name in ("gbuffer.npz","dynamic_gbuffer.npz"):
        with np.load(args.old/name) as a, np.load(args.new/name) as b:
            results[name]={"max_abs_diff":float(np.max(np.abs(a["fields"]-b["fields"]))),
                           "equal":bool(np.array_equal(a["fields"],b["fields"]))}
    for name in ("raw.mp4","rgb_guided.mp4","temporal_rgb.mp4","temporal_rgb_ss_high.mp4","temporal_rgb_ss.mp4"):
        if (args.old/name).exists() and (args.new/name).exists():
            a,b=(hashlib.sha256((d/name).read_bytes()).hexdigest() for d in (args.old,args.new))
            results[name]={"sha256_equal":a==b,"old_sha256":a,"new_sha256":b}
    print(json.dumps(results,indent=2))
if __name__=="__main__": main()
