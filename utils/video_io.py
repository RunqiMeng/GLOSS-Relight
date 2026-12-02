# Standalone A4 inference release; extracted from the verified implementation.
import math, json, os, hashlib, time, tempfile, subprocess, shutil, inspect
from pathlib import Path
import cv2, numpy as np, torch
from torch import nn
from torch.nn import functional as F
from fractions import Fraction
import imageio, itertools
def video_info(path):
    ffprobe = 'ffprobe'
    result = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,nb_frames,r_frame_rate', '-of', 'json', str(path)],
        capture_output=True, text=True, check=True, timeout=30)
    stream = json.loads(result.stdout)['streams'][0]
    try:
        count = int(stream.get('nb_frames', 0))
    except (TypeError, ValueError):
        count = 0
    if count <= 0:
        # Some valid source files omit nb_frames. Decode only a bounded prefix,
        # rather than rejecting them or estimating frame count from duration.
        fallback = subprocess.run([ffprobe, '-v', 'error', '-threads', '1',
            '-select_streams', 'v:0', '-read_intervals', '%+#244', '-count_frames',
            '-show_entries', 'stream=nb_read_frames', '-of', 'json', str(path)],
            capture_output=True, text=True, check=True, timeout=120)
        count = min(240, int(json.loads(fallback.stdout)['streams'][0]['nb_read_frames']))
    if count <= 0: raise ValueError(f'No decodable frame prefix: {path}')
    stream['nb_frames'] = count
    return stream

def read_frames(path, indices, height, width, timeout=120):
    """Exact zero-based frame selection in a bounded, single-thread FFmpeg process."""
    if not indices or indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError('Inference requires consecutive frame indices')
    ffmpeg = 'ffmpeg'
    filters = f'trim=start_frame={indices[0]}:end_frame={indices[-1]+1},scale={width}:{height}:flags=bilinear'
    result = subprocess.run([ffmpeg, '-v', 'error', '-nostdin', '-threads', '1',
        '-i', str(path), '-an', '-sn', '-vf', filters, '-filter_threads', '1',
        '-vsync', '0', '-frames:v', str(len(indices)), '-threads', '1',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'], capture_output=True, timeout=timeout)
    expected = len(indices) * height * width * 3
    if result.returncode or len(result.stdout) != expected:
        raise RuntimeError(f'{path}: expected {expected} bytes, got {len(result.stdout)}; '
                           + result.stderr.decode(errors='replace')[-800:])
    return np.frombuffer(result.stdout, np.uint8).reshape(len(indices), height, width, 3).copy()
def video_fps(source):
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=avg_frame_rate,r_frame_rate','-of','json',str(source)],text=True))['streams'][0]
    for key in ('avg_frame_rate','r_frame_rate'):
        try:
            fps=float(Fraction(info.get(key,'0/1')))
            if fps>0:return fps
        except (ValueError,ZeroDivisionError):pass
    raise ValueError('Source FPS unavailable; refusing a silent 30-FPS fallback')

def save_video(video,path,source):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    frames=video.detach().cpu().float().clamp(-1,1).add(1).mul(127.5).byte().permute(1,2,3,0).numpy()
    writer=imageio.get_writer(str(path),fps=video_fps(source),codec='libx264',quality=8,
        macro_block_size=None,ffmpeg_params=['-movflags','+faststart'])
    try:
        for frame in frames:writer.append_data(frame)
    finally:writer.close()
READ_LOG=[]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):h.update(block)
    return h.hexdigest()

def probe(p):
 return json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,avg_frame_rate','-of','json',str(p)],text=True))['streams'][0]

def video(p,indices=None):
 p=Path(p).resolve();READ_LOG.append(str(p));cap=cv2.VideoCapture(str(p))
 if not cap.isOpened():raise ValueError('Video cannot open: '+str(p))
 wanted=None if indices is None else set(indices);frames={};allframes=[];i=0;last=max(indices) if indices is not None else None
 try:
  while last is None or i<=last:
   ok,frame=cap.read()
   if not ok:break
   if wanted is None:allframes.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
   elif i in wanted:frames[i]=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
   i+=1
 finally:cap.release()
 if indices is not None:
  if wanted-set(frames):raise ValueError('Source missing exact metadata indices')
  allframes=[frames[j] for j in indices]
 if not allframes:raise ValueError('No decodable frames')
 return np.stack(allframes)

def resized(frames,size):
 h,w=size
 if frames.shape[1:3]==(h,w):return frames
 return np.stack([cv2.resize(x,(w,h),interpolation=cv2.INTER_AREA if h<x.shape[0] else cv2.INTER_CUBIC) for x in frames])

def encode(p,frames,fps):
 """Identical lossless RGB-to-YUV444 H264 settings for ALL comparison branches."""
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.stem+'.tmp.mp4')
 frames=iter(frames);first=next(frames);h,w=first.shape[:2]
 cmd=['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-crf','0','-preset','veryfast','-pix_fmt','yuv444p','-threads','2','-movflags','+faststart',str(tmp)]
 proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE);count=0
 try:
  for frame in itertools.chain([first],frames):
   if frame.dtype!=np.uint8 or frame.shape!=(h,w,3):raise ValueError('Invalid output frame')
   proc.stdin.write(np.ascontiguousarray(frame).tobytes());count+=1
  proc.stdin.close();error=proc.stderr.read().decode();rc=proc.wait();proc.stderr.close()
  if rc:raise RuntimeError(error)
 except BaseException:
  if proc.poll() is None:proc.kill();proc.wait()
  raise
 actual=probe(tmp);num,den=map(float,actual['avg_frame_rate'].split('/'))
 if int(actual['nb_frames'])!=count or [int(actual['height']),int(actual['width'])]!=[h,w] or abs(num/den-fps)>.001:raise ValueError('Output count/size/FPS mismatch')
 if len(video(tmp))!=count:raise ValueError('Output not fully decodable')
 os.replace(tmp,p);return dict(path=str(p),sha256=sha(p),frames=count,height=h,width=w,fps=fps)
