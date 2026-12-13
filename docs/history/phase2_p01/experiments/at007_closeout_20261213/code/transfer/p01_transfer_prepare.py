#!/usr/bin/env python3
"""Prepare audited cross-case P01 reconstruction inputs; no 3D inference.

Separate from automatic/generalization benchmarks. Any later reviewed identity
spans are explicit human annotations, never automatic identity ground truth.
"""
import argparse
import collections
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest


CASES=('024_7f49118a','019_fcc23570','039_1f791160')
WINDOWS={'024_7f49118a':[(400,440)],'019_fcc23570':[(220,310),(385,520)],
         '039_1f791160':[(60,85),(145,170),(540,555)]}
EXTRA={'024_7f49118a':[400,407,410,417,421,425,430,440],
       '019_fcc23570':[220,229,230,249,250,263,280,298,305,310,385,396,405,420,455,480,504,520],
       '039_1f791160':[60,66,75,82,85,145,150,160,164,170,540,542,549,555]}


def check(condition,message):
    if not condition:raise RuntimeError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path,obj):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def load_rows(path):
    rows=[json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    check([r['frame'] for r in rows]==list(range(len(rows))),'Frame numbering differs from 0..N-1')
    for row in rows:
        ids=[int(d['track_id']) for d in row['tracker_output']]
        check(len(ids)==len(set(ids)),'Repeated tracker ID in one frame')
    return rows


def intervals(frames):
    output=[]
    for f in sorted(set(frames)):
        if not output or f!=output[-1][1]+1:output.append([f,f])
        else:output[-1][1]=f
    return output


def summarize(rows,width,height):
    tracks=collections.defaultdict(list);areas=collections.defaultdict(float)
    for row in rows:
        for d in row['tracker_output']:
            tid=int(d['track_id']);tracks[tid].append(row['frame'])
            x1,y1,x2,y2=d['xyxy']
            check(x2>x1 and y2>y1,'Invalid input tracker box')
            areas[tid]+=(x2-x1)*(y2-y1)/(width*height)
    ranking=sorted(tracks,key=lambda tid:(-areas[tid],tid))
    check(len(ranking)>=2,'Fewer than two source tracks; human review required')
    return {'frames':len(rows),'area_ranked_ids':ranking,
        'proposed_control_ids':{'A':ranking[0],'B':ranking[1]},
        'tracks':{str(tid):{'observed_frames':len(fs),'coverage':len(fs)/len(rows),
            'intervals':intervals(fs),'normalized_area_sum':areas[tid]} for tid,fs in tracks.items()}}


def validate_spans(rows,spans):
    """Pure validation: inclusive external human-reviewed time ranges.

    Same raw ID can belong to different people in non-overlapping ranges.
    Neither an observation nor an actor-frame slot can be used twice.
    """
    raw={(r['frame'],int(d['track_id'])):d for r in rows for d in r['tracker_output']}
    assigned={role:{} for role in ['A','B']};used=set()
    for span in spans:
        role=span.get('person');check(role in ['A','B'],'Person must be A/B')
        start,end=span.get('start_frame'),span.get('end_frame');tid=span.get('source_track_id')
        check(type(start) is int and type(end) is int and 0<=start<=end<len(rows),'Invalid inclusive span')
        check(type(tid) is int,'Source ID must be an integer')
        check(bool(span.get('identity_evidence')),'Every span needs a real-person audit note')
        found=0
        for f in range(start,end+1):
            key=(f,tid)
            if key not in raw:continue
            check(key not in used,'One source observation assigned more than once')
            check(f not in assigned[role],'Two observations assigned to one actor at same frame')
            used.add(key);assigned[role][f]=dict(source_track_id=tid,xyxy=raw[key]['xyxy']);found+=1
        check(found>0,'Span contains no source observation')
    check(all(assigned[role] for role in ['A','B']),'Both people need reviewed observations')
    return assigned


def jpg(path,image):
    import cv2
    ok,encoded=cv2.imencode('.jpg',image);check(ok,'JPG encode failed')
    Path(path).write_bytes(encoded.tobytes())


def review_video(case,video,rows,out):
    import cv2
    import numpy as np
    cap=cv2.VideoCapture(str(video));check(cap.isOpened(),'Cannot open processed video')
    width,height=int(cap.get(3)),int(cap.get(4));fps=cap.get(5)
    check(abs(fps-30)<.01,'Only original processed 30 FPS inputs are accepted')
    check(len(rows)==600,'Unexpected clip length; stop rather than assume frame windows')
    wanted=set([0,120,240,360,480,599]+EXTRA[case]);tiles=[]
    full=cv2.VideoWriter(str(out/'tracked_full.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
    check(full.isOpened(),'Cannot create full ID video')
    windows=[]
    for lo,hi in WINDOWS[case]:
        writer=cv2.VideoWriter(str(out/f'tracked_f{lo:03d}-{hi:03d}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(width,height))
        check(writer.isOpened(),'Cannot create review window');windows.append((lo,hi,writer))
    verified=[];f=0
    try:
        while True:
            ok,image=cap.read()
            if not ok:break
            check(f<len(rows),'Video longer than detection cache')
            expected=rows[f].get('decoded_bgr_sha256')
            if expected:
                check(hashlib.sha256(image.tobytes()).hexdigest()==expected,f'Decoded source BGR differs at f{f}')
                verified.append(f)
            for d in rows[f]['tracker_output']:
                tid=int(d['track_id']);color=((tid*67+40)%220+30,(tid*43+80)%220+30,(tid*97+10)%220+30)
                x1,y1,x2,y2=np.round(d['xyxy']).astype(int)
                cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
                cv2.putText(image,f'ID{tid} {d.get("confidence",0):.2f}',(max(0,x1),max(42,y1)),
                            cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
            cv2.rectangle(image,(0,0),(width,29),(0,0,0),-1)
            cv2.putText(image,f'{case} f{f} t={f/30:.3f}s RAW IDs / identity NOT assigned',
                        (8,21),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            full.write(image)
            for lo,hi,writer in windows:
                if lo<=f<=hi:writer.write(image)
            if f in wanted:
                jpg(out/f'f{f:03d}.jpg',image);tiles.append(cv2.resize(image,(640,round(height*640/width))))
            f+=1
    finally:
        cap.release();full.release()
        for _,_,writer in windows:writer.release()
    check(f==len(rows),'Video shorter than detection cache')
    for page,offset in enumerate(range(0,len(tiles),6)):
        block=tiles[offset:offset+6];th=block[0].shape[0]
        sheet=np.zeros((((len(block)+1)//2)*th,1280,3),np.uint8)
        for i,tile in enumerate(block):sheet[(i//2)*th:(i//2+1)*th,(i%2)*640:(i%2+1)*640]=tile
        jpg(out/f'review_{page:02d}.jpg',sheet)
    return summarize(rows,width,height),verified


def dependency(base):
    for name in ['phase2a_v01_r03.py','phase2a_v01_r02.py']:
        source=base/'diagnostics/HHI-P01-AT007'/name
        if source.is_file():
            spec=importlib.util.spec_from_file_location('at007_tracking',source)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            return module,source
    raise RuntimeError('Existing phase2a_v01_r02.py or r03.py must remain in diagnostics/HHI-P01-AT007/')


def prepare(args):
    base=Path(args.base);out=Path(args.out);project=base/'projects/GVHMR'
    import cv2
    check(Path(sys.prefix).resolve()==(base/'envs/gvhmr').resolve(),'Run prepare with the original envs/gvhmr/bin/python')
    module,source=dependency(base)
    jobs={case:project/'outputs/batch_hhi_new55_pilot/clips20-40/jobs'/case for case in CASES}
    for case,job in jobs.items():
        check((job/'input_30fps.mp4').is_file() and (job/'manifest.json').is_file(),f'Missing original processed input: {case}')
    out.mkdir(parents=True,exist_ok=True)
    check(not (out/'prepare_complete.json').exists(),'This preparation is complete; reuse its outputs, do not overwrite')
    snapshots=out/'reference_code';snapshots.mkdir(exist_ok=True)
    pipeline=project/'inputs/batch_hhi/batch_two_person.py'
    check(pipeline.is_file(),'Existing batch_two_person.py missing; do not guess its interface')
    refs={}
    for label,p in [('batch_two_person.py',pipeline),
                    ('run_AB_link.py',base/'diagnostics/HHI-P01-AT007/run_AB_link.py'),
                    ('run_008_filter_v02.py',base/'diagnostics/HHI-P01-AT007/run_008_filter_v02.py')]:
        if not p.is_file():continue
        target=snapshots/label
        if target.exists():check(sha(target)==sha(p),'Existing source snapshot differs; preserve and review')
        else:target.write_bytes(p.read_bytes())
        refs[label]={'original_path':str(p),'sha256':sha(p)}
    prepared={}
    yolo=project/'inputs/checkpoints/yolo/yolov8x.pt'
    for case,job in jobs.items():
        caseout=out/'tracks'/case
        check(not caseout.exists(),f'Prepared case already exists: {case}; preserve previous evidence')
        canonical=base/'work/AB_auto_v01/tracks'/case
        if not canonical.exists():
            print('GENERATING_UNIFORM_TRACKS',case,flush=True)
            module.track_one(case,job,canonical,args)
        else:print('REUSING_UNIFORM_TRACKS',case,flush=True)
        config=module.config_check(canonical)
        video=job/'input_30fps.mp4';video_hash=sha(video)
        check(config.get('video_sha256')==video_hash,'Cached source video differs')
        check(config.get('weight_sha256')==sha(yolo),'Cached detector weight differs')
        rows=load_rows(canonical/'tracking_frames.jsonl')
        manifest=read(job/'manifest.json');camera=manifest['signature']['camera']
        check(camera in ['moving','static'],'Unknown original camera mode')
        caseout.mkdir(parents=True)
        for name in ['tracking_frames.jsonl','run_config.json','tracking_summary.json']:
            shutil.copyfile(canonical/name,caseout/name)
        stats,verified=review_video(case,video,rows,caseout)
        save(caseout/'id_segments.json',stats)
        cache_hash=sha(caseout/'tracking_frames.jsonl')
        template={'case':case,'validation_type':'human_audited_transfer_not_automatic_blind_test',
            'source_cache_sha256':cache_hash,'source_video_sha256':video_hash,'camera':camera,
            'control_ids':stats['proposed_control_ids'],
            'person_descriptions':{'A':'','B':''},'identity_audit_passed':False,
            'reviewed_windows':[],'remaining_risks':[],'verified_spans':[],
            'span_schema_example_only':{'person':'A','source_track_id':None,'start_frame':None,
                'end_frame':None,'identity_evidence':'Fill only from reviewed new-cache frames; no old BoT-SORT ID reuse'},
            'pipeline_sha256':sha(pipeline)}
        save(caseout/'identity_plan.template.json',template)
        prepared[case]={'camera':camera,'frames':len(rows),'cache_sha256':cache_hash,'video_sha256':video_hash,
            'source_video':str(video),'original_manifest':manifest,'baseline_selection':stats['proposed_control_ids'],
            'baseline_observations':{role:stats['tracks'][str(tid)]['observed_frames'] for role,tid in stats['proposed_control_ids'].items()},
            'decoded_bgr_hash_frames':verified,'track_count':len(stats['tracks'])}
        save(caseout/'preparation_manifest.json',prepared[case])
        print('TRANSFER_2D_READY',case,prepared[case]['baseline_observations'],flush=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip()
    save(out/'prepare_complete.json',{'project_commit':commit,'tracking_helper':str(source),
        'tracking_helper_sha256':sha(source),'preparation_script_sha256':sha(__file__),
        'reference_sources':refs,'cases':prepared,'3d_inference_performed':False,
        'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    print('TRANSFER_PREPARE_COMPLETE',out,flush=True)
    print('STOP_BEFORE_3D: audit raw IDs and fill external identity plans first.',flush=True)


def validate(args):
    root=Path(args.out);plan=read(args.plan);case=plan['case']
    check(case in CASES,'Case outside approved experiment')
    caseout=root/'tracks'/case;rows=load_rows(caseout/'tracking_frames.jsonl')
    check(plan['source_cache_sha256']==sha(caseout/'tracking_frames.jsonl'),'Plan refers to another detection cache')
    manifest=read(caseout/'preparation_manifest.json')
    check(plan['source_video_sha256']==manifest['video_sha256'] and plan['camera']==manifest['camera'],
          'Plan source/camera differs')
    check(plan['identity_audit_passed'] is True,'Identity plan is not reviewed')
    check(all(plan['person_descriptions'].get(k) for k in ['A','B']),'Describe both real people')
    check(bool(plan['reviewed_windows']),'Record actual visual review windows')
    check(plan['control_ids']==manifest['baseline_selection'],'Control must retain baseline area-ranked selection')
    assigned=validate_spans(rows,plan['verified_spans'])
    print('IDENTITY_PLAN_VALID',case,{role:len(fs) for role,fs in assigned.items()},
          'Human-audited input validation only; not proof of 3D quality or automatic accuracy',flush=True)


class Tests(unittest.TestCase):
    def rows(self):
        return [{'frame':f,'tracker_output':[{'track_id':tid,'xyxy':[tid*10,0,tid*10+5,10]} for tid in [1,2]]} for f in range(6)]

    def span(self,role,tid,start,end):
        return {'person':role,'source_track_id':tid,'start_frame':start,'end_frame':end,'identity_evidence':'Synthetic test identity'}

    def test_intervals(self):self.assertEqual(intervals([0,1,4,5]),[[0,1],[4,5]])

    def test_same_id_can_change_actor_between_disjoint_spans(self):
        p=[self.span('A',1,0,2),self.span('B',2,0,2),self.span('A',2,3,5),self.span('B',1,3,5)]
        data=validate_spans(self.rows(),p);self.assertEqual(data['A'][5]['source_track_id'],2)

    def test_other_actor_same_time_allowed(self):
        data=validate_spans(self.rows(),[self.span('A',1,0,5),self.span('B',2,0,5)])
        self.assertEqual(len(data['A']),6);self.assertEqual(len(data['B']),6)

    def test_same_observation_cannot_go_to_both(self):
        with self.assertRaises(RuntimeError):validate_spans(self.rows(),[self.span('A',1,0,5),self.span('B',1,0,5)])

    def test_two_observations_for_one_actor_rejected(self):
        with self.assertRaises(RuntimeError):validate_spans(self.rows(),[self.span('A',1,0,5),self.span('A',2,0,5)])

    def test_range_is_inclusive(self):
        data=validate_spans(self.rows(),[self.span('A',1,0,0),self.span('B',2,5,5)])
        self.assertEqual(len(data['A']),1);self.assertIn(5,data['B'])

    def test_missing_source_observations_not_filled(self):
        rows=self.rows();rows[2]['tracker_output']=[{'track_id':2,'xyxy':[20,0,25,10]}]
        data=validate_spans(rows,[self.span('A',1,0,5),self.span('B',2,0,5)])
        self.assertNotIn(2,data['A']);self.assertEqual(len(data['A']),5)

    def test_identity_evidence_required(self):
        s=self.span('A',1,0,5);s['identity_evidence']=''
        with self.assertRaises(RuntimeError):validate_spans(self.rows(),[s,self.span('B',2,0,5)])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['selftest','prepare','validate'])
    parser.add_argument('--base',default=str(Path.home()/'chenhao_hhi'))
    parser.add_argument('--out');parser.add_argument('--plan')
    args=parser.parse_args();args.out=args.out or str(Path(args.base)/'work/P01_transfer_v01')
    if args.command=='selftest':
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
        raise SystemExit(0 if result.wasSuccessful() else 1)
    elif args.command=='prepare':prepare(args)
    else:
        check(bool(args.plan),'validate requires --plan');validate(args)
