#!/usr/bin/env python3
"""Render actual GVHMR control / externally audited verified_link experiments.

Uses the existing batch_two_person.py worker API and unchanged GVHMR weights.
control is runnable immediately. verified_link never guesses missing ID maps.
"""
import argparse
import collections
import copy
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import runpy
import shutil
import subprocess
import sys
import unittest

CASES=('024_7f49118a','019_fcc23570','039_1f791160')


def check(condition,message):
    if not condition:raise RuntimeError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def create_json(path,obj):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def load_rows(path):
    rows=[json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]
    check([r['frame'] for r in rows]==list(range(len(rows))),'Non-contiguous cache')
    return rows


def collect(rows,spans):
    """Convert inclusive, reviewed ranges to unique raw observations."""
    assigned={'A':{},'B':{}};used=set()
    for span in spans:
        role=span['person'];tid=span['source_track_id'];start=span['start_frame'];end=span['end_frame']
        check(role in assigned and type(tid) is int,'Invalid person/source ID')
        check(type(start) is int and type(end) is int and 0<=start<=end<len(rows),'Invalid inclusive frame range')
        n=0
        for f in range(start,end+1):
            detections=[d for d in rows[f]['tracker_output'] if int(d['track_id'])==tid]
            check(len(detections)<=1,'Duplicate raw ID in cache')
            if not detections:continue
            key=(f,tid);check(key not in used,'Source observation assigned twice')
            check(f not in assigned[role],'Two observations for one person at one frame')
            used.add(key);assigned[role][f]=copy.deepcopy(detections[0]);n+=1
        check(n>0,'Empty assignment range')
    check(all(assigned[r] for r in assigned),'Each person must have at least one actual observation')
    return assigned


def role_signature(observations):
    return hashlib.sha256(json.dumps([(f,observations[f]['xyxy']) for f in sorted(observations)],
                                    separators=(',',':'),allow_nan=False).encode()).hexdigest()


def longest_missing(mask):
    best=length=0
    for present in mask:
        length=0 if present else length+1;best=max(best,length)
    return best


def job_state(rows,assigned):
    import numpy as np
    history=[[] for _ in rows];masks={role:[False]*len(rows) for role in assigned}
    provenance=[{'frame':f,'A_source_track_id':None,'B_source_track_id':None} for f in range(len(rows))]
    tracks=[]
    for role,tid in [('A',1),('B',2)]:
        for f,d in assigned[role].items():
            box=np.asarray(d['xyxy'],dtype=np.float32)
            check(box.shape==(4,) and np.isfinite(box).all() and (box[2:]>box[:2]).all(),'Invalid source box')
            history[f].append({'id':tid,'bbx_xyxy':box});masks[role][f]=True
            provenance[f][role+'_source_track_id']=int(d['track_id'])
        fs=sorted(assigned[role]);tracks.append({'track_id':tid,'observed_frames':len(fs),
            'coverage':len(fs)/len(rows),'first_frame':fs[0],'last_frame':fs[-1],
            'observed_frame_ids':fs,'longest_missing_frames':longest_missing(masks[role])})
    summary={'total_frames':len(rows),'track_count':2,'selection':{'A':1,'B':2},'tracks':tracks,
        'frames_with_fewer_than_two_detections':sum(len(h)<2 for h in history),
        'frames_with_more_than_two_detections':0,
        'warning':'Observed masks exclude native GVHMR interpolation. Control may contain identity switches.'}
    return history,masks,provenance,summary


def checked_prediction(path,frames):
    import torch
    check(path.is_file(),f'Missing actual prediction: {path}')
    data=torch.load(path,map_location='cpu',weights_only=False)
    def finite(x):
        if isinstance(x,torch.Tensor):return bool(torch.isfinite(x).all())
        if isinstance(x,dict):return all(finite(v) for v in x.values())
        if isinstance(x,(list,tuple)):return all(finite(v) for v in x)
        return True
    check(finite(data),'Non-finite values in model output')
    check(data['smpl_params_incam']['body_pose'].shape[0]==frames,'Prediction frame count differs')
    check(data['smpl_params_global']['body_pose'].shape[0]==frames,'Global prediction frame count differs')
    return sha(path)


def prediction(job,role):return job/f'person_{role}/input_30fps/hmr4d_results.pt'


def slam(job,role):return job/f'person_{role}/input_30fps/preprocess/slam_results.pt'


def run_worker(args,pipeline,job,stage,camera,frames):
    marker=job/(stage+'_completed.json')
    if marker.exists():
        record=read(marker)
        check(record['pipeline_sha256']==sha(pipeline),'Pipeline differs from completed worker')
        if stage in ['A','B']:
            check(checked_prediction(prediction(job,stage),frames)==record['prediction_sha256'],
                  'Completed prediction changed')
        print('TRANSFER_STAGE_REUSED',job.parent.name,job.name,stage,flush=True)
        return
    log=job/'logs'/(stage+'.log');log.parent.mkdir(exist_ok=True)
    env=dict(os.environ);env['PYTHONHASHSEED']='0'
    command=[sys.executable,str(Path(__file__).resolve()),'_worker','--base',args.base,'--out',args.out,
        '--pipeline',str(pipeline),'--job',str(job),'--stage',stage,'--camera',camera]
    print('TRANSFER_STAGE_START',job.parent.name,job.name,stage,'LOG',log,flush=True)
    with log.open('a',encoding='utf-8') as handle:
        result=subprocess.run(command,cwd=Path(args.base)/'projects/GVHMR',env=env,
                              stdout=handle,stderr=subprocess.STDOUT)
    check(result.returncode==0,f'{stage} failed; original outputs retained. Read {log}')
    record={'returncode':0,'pipeline_sha256':sha(pipeline)}
    if stage in ['A','B']:record['prediction_sha256']=checked_prediction(prediction(job,stage),frames)
    create_json(marker,record)
    print('TRANSFER_STAGE_DONE',job.parent.name,job.name,stage,flush=True)


def copy_camera(source,target):
    check(source.is_file(),f'Expected original moving-camera cache missing: {source}')
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():check(sha(target)==sha(source),'Target camera cache differs; do not overwrite')
    else:shutil.copyfile(source,target)


def print_audit_packet(case,rows,stats):
    # Raw coordinates are review evidence, not automatically inferred identities.
    wanted={'024_7f49118a':[0,120,240,360,400,407,410,417,421,425,430,440,480,599],
            '019_fcc23570':[0,120,220,229,230,249,250,263,280,298,305,310,385,396,405,420,455,480,504,520,599],
            '039_1f791160':[0,60,66,75,82,85,145,150,160,164,170,240,360,480,540,542,549,555,599]}[case]
    print('RAW_AUDIT_CONTROL_IDS',case,stats['proposed_control_ids'],flush=True)
    for f in wanted:
        boxes=[(int(d['track_id']),[round(float(v)) for v in d['xyxy']]) for d in rows[f]['tracker_output']]
        print('RAW_AUDIT_FRAME',case,f,json.dumps(boxes,separators=(',',':')),flush=True)


def assignments(args,case,rows,meta,stats):
    if args.group=='control':
        ids=stats['proposed_control_ids']
        spans=[{'person':r,'source_track_id':int(ids[r]),'start_frame':0,'end_frame':len(rows)-1} for r in ['A','B']]
        return collect(rows,spans),None
    planpath=Path(args.out)/'identity_plans'/(case+'.json')
    check(planpath.is_file(),f'No reviewed plan for {case}: {planpath}; never guess a verified_link map')
    plan=read(planpath)
    check(plan['identity_audit_passed'] is True and bool(plan['reviewed_windows']),'Plan has not passed identity review')
    check(all(plan['person_descriptions'].get(k) for k in ['A','B']),'Missing person descriptions')
    check(plan['source_cache_sha256']==meta['cache_sha256'] and plan['source_video_sha256']==meta['video_sha256'],
          'Reviewed plan is for different inputs')
    check(plan['camera']==meta['camera'] and plan['control_ids']==stats['proposed_control_ids'],'Control/camera changed')
    check(all(s.get('identity_evidence') for s in plan['verified_spans']),'Missing identity evidence')
    return collect(rows,plan['verified_spans']),sha(planpath)


def build_job(root,case,group,rows,assigned,meta,context):
    import torch
    job=root/'reconstruction'/case/group;context_path=job/'input_context.json'
    if job.exists():
        check(context_path.is_file() and read(context_path)==context,'Existing job differs; do not overwrite')
        return job
    job.mkdir(parents=True)
    history,masks,provenance,summary=job_state(rows,assigned)
    # Links preserve exact processed video bytes; no trim or FPS conversion.
    os.symlink(meta['source_video'],job/'input_30fps.mp4')
    torch.save(history,job/'tracking_history.pt')
    create_json(job/'manifest.json',meta['original_manifest'])
    create_json(job/'tracking_summary.json',summary);create_json(job/'observation_masks.json',masks)
    create_json(job/'track_provenance.json',provenance);create_json(context_path,context)
    return job


def validate_videos(job,frames):
    import cv2
    result={}
    for name in ['dual_incam.mp4','dual_global.mp4']:
        path=job/name;check(path.is_file() and path.stat().st_size>0,f'Missing/empty render: {path}')
        cap=cv2.VideoCapture(str(path));count=0
        while True:
            ok,_=cap.read()
            if not ok:break
            count+=1
        cap.release();check(count==frames,f'Render incomplete: {name}, {count}/{frames}')
        result[name]={'sha256':sha(path),'decoded_frames':count,'bytes':path.stat().st_size}
    return result


def run(args):
    import numpy as np
    import torch
    base=Path(args.base);root=Path(args.out);ready=read(root/'prepare_complete.json')
    check(Path(sys.prefix).resolve()==(base/'envs/gvhmr').resolve(),'Use the original gvhmr Python')
    pipeline=base/'projects/GVHMR/inputs/batch_hhi/batch_two_person.py'
    pipeline_sha=ready['reference_sources']['batch_two_person.py']['sha256']
    check(sha(pipeline)==pipeline_sha,'Live batch pipeline changed since preparation; stop for interface review')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=base/'projects/GVHMR',text=True).strip()
    check(commit==ready['project_commit'],'Project commit changed since input preparation')
    cases=[args.case] if args.case else list(CASES)
    completed={};failed={}
    for case in cases:
        try:
            meta=ready['cases'][case];cache=root/'tracks'/case
            check(sha(cache/'tracking_frames.jsonl')==meta['cache_sha256'],'Prepared cache changed')
            check(sha(meta['source_video'])==meta['video_sha256'],'Processed input video changed')
            rows=load_rows(cache/'tracking_frames.jsonl');check(len(rows)==meta['frames'],'Cache length differs')
            stats=read(cache/'id_segments.json')
            if args.group=='control':print_audit_packet(case,rows,stats)
            assigned,plan_sha=assignments(args,case,rows,meta,stats)
            signatures={role:role_signature(d) for role,d in assigned.items()}
            context={'group':args.group,'case':case,'source_cache_sha256':meta['cache_sha256'],
                'source_video_sha256':meta['video_sha256'],'pipeline_sha256':pipeline_sha,
                'project_commit':commit,'identity_plan_sha256':plan_sha,'camera':meta['camera'],'seed':0,
                'person_observation_sha256':signatures,'missing_policy':'Original GVHMR interpolation unchanged',
                'validation_type':'Human-audited transfer; not automatic blind generalization',
                'python':sys.executable,'torch':torch.__version__,'numpy':np.__version__}
            job=build_job(root,case,args.group,rows,assigned,meta,context)
            control=root/'reconstruction'/case/'control'
            if args.group=='verified_link':
                check((control/'input_context.json').is_file(),'Run same-input control first')
                ctrl=read(control/'input_context.json')
                check(all(ctrl[k]==context[k] for k in ['source_cache_sha256','source_video_sha256',
                    'pipeline_sha256','project_commit','camera','seed']),'Control/treatment factors differ')
                shared_camera=slam(control,'A')
            else:shared_camera=slam(job,'A')
            for role in ['A','B']:
                marker=job/(role+'_completed.json')
                can_reuse=(args.group=='verified_link' and
                           signatures[role]==read(control/'input_context.json')['person_observation_sha256'][role])
                if can_reuse and not marker.exists():
                    digest=checked_prediction(prediction(control,role),len(rows))
                    check(not (job/f'person_{role}').exists(),'Partial reused directory exists; inspect before resume')
                    shutil.copytree(control/f'person_{role}',job/f'person_{role}')
                    create_json(marker,{'returncode':0,'pipeline_sha256':pipeline_sha,
                        'prediction_sha256':digest,'reused_from':str(control/f'person_{role}')})
                elif not marker.exists():
                    if meta['camera']=='moving' and not (args.group=='control' and role=='A'):
                        copy_camera(shared_camera,slam(job,role))
                run_worker(args,pipeline,job,role,meta['camera'],len(rows))
                if meta['camera']=='moving':
                    check(sha(slam(job,role))==sha(shared_camera),'Camera cache was changed by an inference stage')
            run_worker(args,pipeline,job,'render',meta['camera'],len(rows))
            videos=validate_videos(job,len(rows))
            record={'context':context,'observed_frames':{r:len(d) for r,d in assigned.items()},
                    'videos':videos,'camera_sha256':sha(shared_camera) if meta['camera']=='moving' else None,
                    'visual_verdict':'Not yet reviewed; render success is not identity-quality success'}
            final=job/'render_verified.json'
            if final.exists():check(read(final)==record,'Verified output differs')
            else:create_json(final,record)
            completed[case]=record
            print('TRANSFER_RENDER_READY',case,args.group,job,flush=True)
        except Exception as error:
            failed[case]=repr(error);print('TRANSFER_CASE_FAILED',case,args.group,repr(error),flush=True)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    create_json(root/(f'render_run_{args.group}_{stamp}.json'),{'completed':completed,'failed':failed,
        'script_sha256':sha(__file__),'created_utc':stamp})
    if failed:raise RuntimeError('Some cases failed; retained completed renders. '+json.dumps(failed,ensure_ascii=False))
    print('TRANSFER_RENDER_ALL_DONE',args.group,root/'reconstruction',flush=True)
    if args.group=='control':print('CONTROL_COMPLETE: next run --group verified_link using reviewed identity plans.',flush=True)


def worker(args):
    import numpy as np
    import torch
    project=Path(args.base)/'projects/GVHMR';os.chdir(project);sys.path.insert(0,str(project))
    random.seed(0);np.random.seed(0);torch.manual_seed(0)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    sys.argv=[str(args.pipeline),'--worker',args.stage,'--job-dir',args.job,'--camera',args.camera]
    runpy.run_path(str(args.pipeline),run_name='__main__')


class Tests(unittest.TestCase):
    def rows(self):
        return [{'frame':f,'tracker_output':[{'track_id':1,'xyxy':[0,0,5,10]},
                                             {'track_id':2,'xyxy':[10,0,15,10]}]} for f in range(6)]

    def test_disjoint_identity_swap(self):
        s=[{'person':p,'source_track_id':tid,'start_frame':lo,'end_frame':hi}
           for p,tid,lo,hi in [('A',1,0,2),('B',2,0,2),('A',2,3,5),('B',1,3,5)]]
        a=collect(self.rows(),s);self.assertEqual(a['A'][5]['track_id'],2)

    def test_duplicate_observation_refused(self):
        s=[{'person':p,'source_track_id':1,'start_frame':0,'end_frame':5} for p in ['A','B']]
        with self.assertRaises(RuntimeError):collect(self.rows(),s)

    def test_absent_frames_not_filled(self):
        rows=self.rows();rows[2]['tracker_output']=rows[2]['tracker_output'][1:]
        s=[{'person':p,'source_track_id':i,'start_frame':0,'end_frame':5} for p,i in [('A',1),('B',2)]]
        a=collect(rows,s);self.assertEqual(len(a['A']),5)

    def test_camera_independent_of_role_signature(self):
        a=collect(self.rows(),[{'person':p,'source_track_id':i,'start_frame':0,'end_frame':5} for p,i in [('A',1),('B',2)]])
        self.assertEqual(role_signature(a['A']),role_signature(copy.deepcopy(a['A'])))
        self.assertNotEqual(role_signature(a['A']),role_signature(a['B']))

    def test_longest_missing(self):self.assertEqual(longest_missing([False,False,True,False]),2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['run','selftest','_worker'])
    p.add_argument('--base',default=str(Path.home()/'chenhao_hhi'));p.add_argument('--out')
    p.add_argument('--group',choices=['control','verified_link'],default='control');p.add_argument('--case',choices=CASES)
    p.add_argument('--pipeline');p.add_argument('--job');p.add_argument('--stage',choices=['A','B','render'])
    p.add_argument('--camera',choices=['moving','static'])
    args=p.parse_args();args.out=args.out or str(Path(args.base)/'work/P01_transfer_v01')
    if args.command=='selftest':
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
        raise SystemExit(0 if result.wasSuccessful() else 1)
    elif args.command=='_worker':worker(args)
    else:run(args)
