"""Read-only model review: hash files, decode existing videos, make paired sheets."""
from pathlib import Path
import json
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent
FRAMES={
 '024_7f49118a':[0,25,120,240,303,305,400,410,425,440,480,599],
 '019_fcc23570':[0,220,233,250,299,310,385,455,480,520,575,599],
 '039_1f791160':[0,75,83,149,165,240,360,480,543,550,599],
}

def main():
 out=ROOT/'review';out.mkdir(exist_ok=True)
 report={}
 for case,frames in FRAMES.items():
  report[case]={};pairs={f:[] for f in frames}
  for group in ['control','verified_link']:
   job=ROOT/'delivery'/case/group
   for p in sorted(job.glob('*.mp4')):
    cap=cv2.VideoCapture(str(p));fps=cap.get(cv2.CAP_PROP_FPS);n=0
    while True:
     ok,im=cap.read()
     if not ok:break
     if p.name=='dual_incam.mp4' and n in pairs:
      tile=cv2.resize(im,(640,360));cv2.rectangle(tile,(0,0),(640,28),(0,0,0),-1)
      cv2.putText(tile,f'{case[:3]} f{n} {n/30:.2f}s | {group}',(8,20),0,.6,(255,255,255),1)
      pairs[n].append(tile)
     n+=1
    cap.release();assert n==600,(p,n)
    report[case][group+'/'+p.name]={'decoded_frames':n,'fps':fps}
   print('DECODE_OK',case,group,flush=True)
  for page,start in enumerate(range(0,len(frames),3)):
   rows=[]
   for f in frames[start:start+3]:
    assert len(pairs[f])==2
    rows.append(np.hstack(pairs[f]))
   ok,b=cv2.imencode('.jpg',np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,92]);assert ok
   (out/f'{case}_incam_{page:02d}.jpg').write_bytes(b.tobytes())
  if case.startswith('039'):
   for person in ['A','B']:
    load=lambda g:json.loads((ROOT/'delivery'/case/g/(person+'_completed.json')).read_text(encoding='utf-8'))
    a,b=load('control'),load('verified_link')
    assert a['prediction_sha256']==b['prediction_sha256']
    report[case]['prediction_'+person+'_identical']=True
 (out/'decode_audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
