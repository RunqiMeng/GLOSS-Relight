# Standalone A4 inference release; extracted from the verified implementation.
import math, json, os, hashlib, time, tempfile, subprocess, shutil, inspect
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
from torch.nn import functional as F
def warp(value,backward):
    """Sample previous value at current->previous pixel offsets, align_corners=False."""
    b,_,h,w=value.shape
    if backward.shape!=(b,2,h,w): raise ValueError('Flow/value resolution mismatch')
    with torch.autocast(value.device.type,enabled=False):
        yy,xx=torch.meshgrid(torch.arange(h,device=value.device),torch.arange(w,device=value.device),indexing='ij')
        x=xx[None]+backward[:,0].float(); y=yy[None]+backward[:,1].float()
        grid=torch.stack(((x+.5)*2/w-1,(y+.5)*2/h-1),-1)
        inside=((x>=0)&(x<=w-1)&(y>=0)&(y<=h-1))[:,None].float()
        result=F.grid_sample(value.float(),grid,mode='bilinear',padding_mode='zeros',align_corners=False)
    return result.to(value.dtype),inside
def identity(path):
    p=Path(path).resolve(); s=p.stat()
    return [str(p),s.st_size,s.st_mtime_ns]

class FlowCache:
    def __init__(self,directory,require=False):
        self.directory=Path(directory); self.require=require

    def get(self,source_path,indices,source_video,grid_size):
        indices=[int(x) for x in indices]
        key_data={'format':'v101_dis_fb_v1','source':identity(source_path),'indices':indices,
            'grid_size':list(grid_size),'source_shape':list(source_video.shape),'opencv':cv2.__version__,
            'backend':'DIS_MEDIUM_CPU','fb_abs_pixels':1.,'fb_relative':.05}
        key=hashlib.sha256(json.dumps(key_data,sort_keys=True).encode()).hexdigest()
        path=self.directory/(key+'.npz')
        if path.exists():
            with np.load(path,allow_pickle=False) as item:
                if str(item['key'])!=key: raise ValueError('Motion cache identity mismatch')
                flow=torch.from_numpy(item['backward'].copy()); confidence=torch.from_numpy(item['confidence'].copy())
            if flow.shape!=(len(indices),2,*grid_size) or confidence.shape!=(len(indices),1,*grid_size):
                raise ValueError('Invalid cached flow shape')
            if not torch.isfinite(flow).all() or not torch.isfinite(confidence).all(): raise ValueError('Nonfinite motion cache')
            return flow,confidence,True
        if self.require: raise FileNotFoundError('Motion cache missing; run prepare_cache.py first: '+str(path))
        frames=source_video[:,::4].detach().cpu().float().clamp(-1,1).add(1).mul(127.5).byte().permute(1,2,3,0).numpy()
        h,w=source_video.shape[-2:]; fh,fw=max(16,h//2),max(16,w//2)
        gray=[cv2.cvtColor(cv2.resize(x,(fw,fh)),cv2.COLOR_RGB2GRAY) for x in frames]
        dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        result=[np.zeros((2,*grid_size),np.float32)]; masks=[np.zeros((1,*grid_size),np.float32)]
        for k in range(1,len(gray)):
            backward=dis.calc(gray[k],gray[k-1],None)
            forward=dis.calc(gray[k-1],gray[k],None)
            previous,inside=warp(torch.from_numpy(forward).permute(2,0,1)[None],
                                 torch.from_numpy(backward).permute(2,0,1)[None])
            err=np.linalg.norm(backward+previous[0].permute(1,2,0).numpy(),axis=-1)
            scale=np.linalg.norm(backward,axis=-1)+np.linalg.norm(previous[0].permute(1,2,0).numpy(),axis=-1)
            confidence=(err<1.+.05*scale).astype(np.float32)*inside[0,0].numpy()
            gh,gw=grid_size
            small=cv2.resize(backward,(gw,gh),interpolation=cv2.INTER_AREA)
            small[:,:,0]*=gw/fw; small[:,:,1]*=gh/fh
            if indices[k]==indices[k-1]: confidence*=0  # padded repeated frame is not a motion observation
            result.append(small.transpose(2,0,1)); masks.append(cv2.resize(confidence,(gw,gh),interpolation=cv2.INTER_AREA)[None])
        flow=np.stack(result); confidence=np.stack(masks).clip(0,1)
        self.directory.mkdir(parents=True,exist_ok=True)
        fd,temp=tempfile.mkstemp(prefix=key+'.',suffix='.npz',dir=self.directory); os.close(fd)
        try:
            np.savez_compressed(temp,key=np.asarray(key),backward=flow,confidence=confidence)
            os.replace(temp,path)
        finally:
            if os.path.exists(temp): os.unlink(temp)
        return torch.from_numpy(flow),torch.from_numpy(confidence),False
FLOW_VERSION = 'wan_endpoint_dis_fb_v1'

def backend_signature():
    return {str(Path(inspect.getfile(item)).resolve()): hashlib.sha256(Path(inspect.getfile(item)).read_bytes()).hexdigest()
            for item in (FlowCache, warp)}

def attach_motion(sample, directory):
    frames = sample['video_source']
    indices = sample['frames_indices']
    if frames.shape[1] != len(indices) or len(indices) < 5 or (len(indices) - 1) % 4:
        raise ValueError('Expected an aligned Wan 4k+1 Source clip')
    # Latent 0 is the first observation. Subsequent times use the endpoints of
    # the causal four-frame support groups, matching the inherited teacher.
    times = list(indices[::4])
    original = Path(sample['source_path']).resolve()
    info = original.stat()
    pixels = frames.detach().cpu().contiguous().numpy()
    numeric_sha = hashlib.sha256(memoryview(pixels)).hexdigest()
    signature = dict(version=FLOW_VERSION, source=[str(original), info.st_size, info.st_mtime_ns],
                     source_tensor_sha256=numeric_sha, indices=times, grid=[frames.shape[-2]//8, frames.shape[-1]//8],
                     backend='DIS_MEDIUM_CPU', opencv=cv2.__version__)
    signature['backend_code'] = backend_signature()
    # Namespace the inherited cache by actual decoded pixels, version, crop and
    # sampling. Its atomic unique-temporary writes support concurrent readers.
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    cache = FlowCache(Path(directory) / key)
    flow, confidence, hit = cache.get(original, times, frames, tuple(signature['grid']))
    if flow.shape != (len(times), 2, *signature['grid']) or confidence.shape != (len(times), 1, *signature['grid']):
        raise ValueError('Flow grid or temporal support differs from the condition grid')
    if (confidence < 0).any() or (confidence > 1).any():
        raise ValueError('Invalid Source-flow confidence')
    sample.update(condition_backward=flow, condition_confidence=confidence,
                  condition_flow_signature=signature, condition_flow_cache_hit=hit,
                  condition_frame_indices=times)
    return sample
