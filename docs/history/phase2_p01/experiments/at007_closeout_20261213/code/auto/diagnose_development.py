"""Local development-only appearance sampling diagnostic. No holdout access."""
from pathlib import Path
import importlib.util
import json
import hashlib
import cv2
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'dev/run_20261211T150357_945873Z'
OUT=ROOT/'development_diagnostics'
OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('auto',ROOT/'scripts/phase2a_v01.py')
auto=importlib.util.module_from_spec(spec);spec.loader.exec_module(auto)
spec=importlib.util.spec_from_file_location('osnet13',Path('E:/SAI_work/_acl_recovery/boxmot13_source/boxmot/appearance/backbones/osnet.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
torch.manual_seed(0);torch.set_num_threads(4)
weight=ROOT.parent/'HHI-P01-AT007/weights/osnet_x0_25_msmt17.pt'
assert auto.digest(weight)==auto.REID_SHA
state=torch.load(weight,map_location='cpu',weights_only=False)
model=module.osnet_x0_25(num_classes=1041,pretrained=False)
model.load_state_dict(state,strict=True);model.eval()
mean=torch.tensor([.485,.456,.406]).view(1,3,1,1)
std=torch.tensor([.229,.224,.225]).view(1,3,1,1)
cfg=auto.read(RUN/'draft_config.json')
case='girlwalkchat'
rows=auto.read_rows(ROOT.parent/'HHI-P01-AT007/T2_conf01'/case/'tracking_frames.jsonl')
video=Path('E:/SAI_work/hhi_reconstruction/GVHMR/batch_video_static_retry/jobs/nodlg-girlwalkchat-540x960-30fps_6084badf/input_30fps.mp4')
cap=cv2.VideoCapture(str(video));w,h=int(cap.get(3)),int(cap.get(4))
obs,bf,bi=auto.observations(rows,w,h,cfg)
segments,events=auto.split_tracks(obs,bf,bi,cfg)
plan=auto.read(RUN/case/'auto_link_plan.json')
sample_sets={};wanted=set()
for s in segments:
    if s['status']!='pending':continue
    clean=[obs[k] for k in s['observation_keys'] if obs[k]['clean']]
    temporal=[]
    for block in np.array_split(sorted(clean,key=lambda o:o['frame']),min(cfg['K'],len(clean))):
        if len(block):temporal.append(max(block,key=lambda o:o['confidence'])['key'])
    sample_sets[s['segment_id']]={'top_confidence':s['sample_keys'],'temporal_bins':temporal}
    for threshold,spacing,label in [(.35,3,'ioa_035'),(.20,1,'ioa_020')]:
        candidates=[]
        for o in clean:
            box=np.array(o['xyxy']);area=np.prod(box[2:]-box[:2])
            fraction=max([np.prod(np.maximum(0,np.minimum(box[2:],np.array(q['xyxy'])[2:])-
                np.maximum(box[:2],np.array(q['xyxy'])[:2])))/area for q in bf[o['frame']] if q is not o] or [0.])
            if fraction<=threshold:candidates.append(o)
        chosen=[]
        for o in sorted(candidates,key=lambda x:-x['confidence']):
            if all(abs(o['frame']-obs[k]['frame'])>=spacing for k in chosen):chosen.append(o['key'])
            if len(chosen)==cfg['K']:break
        sample_sets[s['segment_id']][label]=chosen
    for keys in sample_sets[s['segment_id']].values():wanted.update(keys)
vectors={}
f=0
while True:
    ok,img=cap.read()
    if not ok:break
    keys=[o['key'] for o in bf[f] if o['key'] in wanted]
    if keys:
        if rows[f].get('decoded_bgr_sha256'):
            assert hashlib.sha256(img.tobytes()).hexdigest()==rows[f]['decoded_bgr_sha256']
        crops=[]
        for k in keys:
            x1,y1,x2,y2=np.round(obs[k]['xyxy']).astype(int)
            crop=img[max(0,y1):min(h,y2),max(0,x1):min(w,x2)]
            crops.append(cv2.cvtColor(cv2.resize(crop,(128,256),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB))
        x=torch.from_numpy(np.stack(crops)).float().permute(0,3,1,2)/255.
        with torch.inference_mode():values=model((x-mean)/std).numpy()
        vectors.update({k:auto.unit(v) for k,v in zip(keys,values)})
    f+=1
cap.release()
results={'purpose':'Development-only sampling comparison; independent CPU reproduction, not cloud regression',
         'torch':torch.__version__,'numpy':np.__version__,'source_video':str(video),
         'source_video_sha256':auto.digest(video),'video_frames':f,'policies':{}}
for policy in ['top_confidence','temporal_bins','ioa_035','ioa_020']:
    prototypes={sid:auto.unit(np.mean([vectors[k] for k in sets[policy]],axis=0)) for sid,sets in sample_sets.items() if sets[policy]}
    anchors={role:prototypes[sid] for role,sid in plan['anchors'].items()}
    comparisons={}
    for sid,prototype in prototypes.items():
        scores={role:float(prototype@anchor) for role,anchor in anchors.items()}
        comparisons[sid]={'similarities':scores,'signed_B_minus_A':scores['B']-scores['A'],
                         'sample_frames':[obs[k]['frame'] for k in sample_sets[sid][policy]]}
    results['policies'][policy]=comparisons
np.savez_compressed(OUT/'girlwalkchat_reid_samples.npz',keys=np.array(sorted(vectors)),features=np.stack([vectors[k] for k in sorted(vectors)]))
(OUT/'sampling_comparison.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
print(json.dumps(results,ensure_ascii=False,indent=2))
