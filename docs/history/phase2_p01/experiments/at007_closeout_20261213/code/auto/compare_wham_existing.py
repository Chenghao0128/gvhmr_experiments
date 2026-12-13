"""Read-only WHAM/Phase2A comparison. No inference, no A/B map injection."""
import argparse
import collections
import csv
import datetime
import hashlib
import json
from pathlib import Path

import cv2
import joblib
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def dump(path,x):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,ensure_ascii=False);f.write('\n')


def timestamps(video):
    cap=cv2.VideoCapture(str(video));assert cap.isOpened(),str(video)
    meta={'width':int(cap.get(3)),'height':int(cap.get(4)),'fps':float(cap.get(5)),
          'container_frames':int(cap.get(7))}
    times=[]
    while True:
        ok,_=cap.read()
        if not ok:break
        times.append(float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000)
    cap.release();assert times
    pts=np.array(times)
    if len(pts)>1 and not np.all(np.diff(pts)>0):
        pts=np.arange(len(times))/meta['fps'];meta['clock_method']='frame_index_over_reported_fps_fallback'
    else:meta['clock_method']='decoded_video_POS_MSEC'
    meta['decoded_frames']=len(times);meta['first_pts']=float(pts[0]);meta['last_pts']=float(pts[-1])
    return pts,meta


def grab(cap,f):
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(f));ok,img=cap.read();assert ok,f
    return img


def write_jpg(path,img):
    ok,encoded=cv2.imencode('.jpg',img);assert ok
    Path(path).write_bytes(encoded.tobytes())


def spans(values):
    out=[]
    for f in sorted(map(int,values)):
        if not out or f!=out[-1][1]+1:out.append([f,f])
        else:out[-1][1]=f
    return out


def panel(img,title,width,height):
    out=cv2.resize(img,(width,height));out[:28]=0
    cv2.putText(out,title,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
    return out


def run(args):
    root=Path(args.root);auto=Path(args.auto_run)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=root/'wham_compare'/('run_'+stamp);out.mkdir(parents=True)
    sources={
        'girlwalkchat':('nodlg-girlwalkchat-540x960-30fps',
            Path(args.gvhmr_data)/'batch_video_baseline/jobs/nodlg-girlwalkchat-540x960-30fps_6084badf/input_30fps.mp4',
            (132,172),[132,136,150,167,168,169,170,171,172]),
        '008':('008',Path(args.gvhmr_data)/'batch_hhi_new55_pilot/clips20-40/jobs/008_e7882c87/input_30fps.mp4',
            (476,479),[476,477,478,479])}
    report={'auto_run':str(auto),'created_utc':stamp,'case_results':{},
        'method':'Nearest decoded output-video timestamp; never compare equal frame numbers across different FPS without mapping.',
        'clock_limitation':'WHAM original input PTS/run manifest not locally available for 008. Output-video clock is a provisional proxy; verify cloud input metadata before final causal claims.',
        'inference_performed':False,'manual_identity_maps_fed_to_auto':False}
    for case,(name,source,window,selected) in sources.items():
        caseout=out/case;caseout.mkdir();wham_dir=Path(args.wham_root)/name
        track=wham_dir/'tracking_results.pth';video=wham_dir/'output.mp4'
        data=joblib.load(track)
        wr_times,wm=timestamps(video);ab_times,am=timestamps(source)
        baseline=Path(args.at007)/'T2_conf01'/case/'tracking_frames.jsonl'
        raw=[json.loads(l) for l in baseline.read_text(encoding='utf-8').splitlines()]
        provenance=json.loads((auto/case/'track_provenance.json').read_text(encoding='utf-8'))
        plan=json.loads((auto/case/'auto_link_plan.json').read_text(encoding='utf-8'))
        assert len(raw)==len(provenance)==len(ab_times)
        assert abs(am['fps']-30)<.01 and wm['width']==am['width']*2 and wm['height']==am['height']
        index=collections.defaultdict(list);statistics={}
        for tid,d in data.items():
            fs=np.asarray(d['frame_id']).astype(int)
            assert len(fs)==len(d['bbox'])==len(d['keypoints']) and len(set(fs))==len(fs)
            assert min(fs)>=0 and max(fs)<len(wr_times)
            statistics[str(int(tid))]={'frames':len(fs),'native_spans':spans(fs),
                'first_time_s':float(wr_times[fs[0]]),'last_time_s':float(wr_times[fs[-1]])}
            for j,f in enumerate(fs):index[int(f)].append((int(tid),d,j))
        sourcecap=cv2.VideoCapture(str(source));whamcap=cv2.VideoCapture(str(video))
        wanted=sorted(set(range(window[0],window[1]+1))|{0})
        rows=[];tiles=[];pixel_checks=[];writer=None
        # A 5 FPS review movie intentionally slows playback; on-frame times
        # remain source times, not playback times.
        for f in wanted:
            time=float(ab_times[f]);wf=int(np.abs(wr_times-time).argmin())
            error=float(wr_times[wf]-time)
            assert abs(error)<=max(1/wm['fps'],1/am['fps'])+.001
            source_img=grab(sourcecap,f);render=grab(whamcap,wf)
            left=render[:,:am['width']].copy()
            auto_img=source_img.copy();wham_img=source_img.copy()
            expected=raw[f].get('decoded_bgr_sha256')
            if expected:pixel_checks.append({'frame':f,'matches_cache':sha_bgr(source_img)==expected})
            assigned={v['source_observation_index']:role for role,v in provenance[f].items()
                      if role in ['A','B'] and v is not None}
            for k,d in enumerate(raw[f]['tracker_output']):
                role=assigned.get(k,'R');color={'A':(0,150,255),'B':(255,160,0)}.get(role,(160,160,160))
                x1,y1,x2,y2=np.round(d['xyxy']).astype(int)
                cv2.rectangle(auto_img,(x1,y1),(x2,y2),color,2)
                cv2.putText(auto_img,role+' ID'+str(d['track_id']),(max(0,x1),max(40,y1)),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
            wham_records=[]
            for tid,d,j in index[wf]:
                pts=np.asarray(d['keypoints'][j]);valid=pts[:,2]>.3
                center=np.mean(pts[valid,:2],axis=0).astype(int)
                color=(int((tid*71+70)%255),int((tid*43+140)%255),int((tid*97+100)%255))
                for x,y,_ in pts[valid]:cv2.circle(wham_img,(round(float(x)),round(float(y))),3,color,-1)
                cv2.putText(wham_img,'WH'+str(tid),tuple(center),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2)
                cv2.putText(left,'WH'+str(tid),tuple(center),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,255),2)
                wham_records.append({'id':tid,'crop_center':np.asarray(d['bbox'][j])[:2].tolist(),
                    'crop_side_pixels':float(d['bbox'][j][2]*200),
                    'visible_joints_gt_03':int(valid.sum()),'visible_lower_body_gt_03':int(valid[11:].sum())})
            row={'frame30':f,'time30_s':time,'wham_frame':wf,'wham_time_s':float(wr_times[wf]),
                'time_error_ms':error*1000,'wham_ids':[v['id'] for v in wham_records],
                'wham_observations':wham_records,'auto_A':provenance[f]['A'],'auto_B':provenance[f]['B'],
                'unassigned_source_ids':[d['track_id'] for k,d in enumerate(raw[f]['tracker_output']) if k not in assigned]}
            rows.append(row)
            height=480;width=round(am['width']*height/am['height'])
            top=np.hstack([panel(source_img,f'Source f{f} t={time:.4f}s',width,height),
                           panel(auto_img,f'Auto f{f}: A orange B blue R gray',width,height)])
            bottom=np.hstack([panel(wham_img,f'WHAM2D f{wf} dt={error*1000:.2f}ms',width,height),
                              panel(left,f'Existing WHAM render f{wf}',width,height)])
            combined=np.vstack([top,bottom])
            if f in selected or f==0:
                write_jpg(caseout/f'comparison_f{f:03d}.jpg',combined);tiles.append((f,combined))
            if window[0]<=f<=window[1]:
                if writer is None:
                    writer=cv2.VideoWriter(str(caseout/'comparison_slow5fps.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),5,
                                           (combined.shape[1],combined.shape[0]));assert writer.isOpened()
                writer.write(combined)
        if writer is not None:writer.release()
        sourcecap.release();whamcap.release()
        dump(caseout/'timestamp_alignment.json',rows)
        with (caseout/'timestamp_alignment.csv').open('x',encoding='utf-8-sig',newline='') as handle:
            fields=['frame30','time30_s','wham_frame','wham_time_s','time_error_ms','wham_ids','auto_A','auto_B','unassigned_source_ids']
            writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
            for row in rows:writer.writerow({k:json.dumps(row[k],ensure_ascii=False) if isinstance(row[k],(list,dict)) else row[k] for k in fields})
        dump(caseout/'wham_track_segments.json',statistics)
        report['case_results'][case]={'wham_video_metadata':wm,'processed_video_metadata':am,
            'wham_tracking_sha256':sha(track),'wham_video_sha256':sha(video),'local_source_video_sha256':sha(source),
            'auto_plan_sha256':sha(auto/case/'auto_link_plan.json'),
            'original_run_config':json.loads((auto/case/'run_config.json').read_text(encoding='utf-8')),
            'source_pixel_checks':pixel_checks,'wham_track_statistics':statistics,
            'auto_split_events':plan['split_events'],'review_frames':selected,
            'wham_to_auto_numeric_id_mapping':'None: independent ID spaces, requires real-person verification'}
    dump(out/'comparison_manifest.json',report)
    print('WHAM_COMPARE_DONE',out)
    for case,d in report['case_results'].items():
        print(case,'WHAM_FPS',d['wham_video_metadata']['fps'],'WHAM_FRAMES',d['wham_video_metadata']['decoded_frames'],
              'AB_FRAMES',d['processed_video_metadata']['decoded_frames'])


def sha_bgr(image):return hashlib.sha256(image.tobytes()).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='E:/SAI_work/云电脑文件/AB_auto_v01')
    p.add_argument('--auto-run',default='E:/SAI_work/云电脑文件/AB_auto_v01/dev/run_20261211T150357_945873Z')
    p.add_argument('--wham-root',default='E:/hhi_weights/wham_p01_outputs/p01_eval')
    p.add_argument('--gvhmr-data',default='E:/SAI_work/hhi_reconstruction/GVHMR')
    p.add_argument('--at007',default='E:/SAI_work/云电脑文件/HHI-P01-AT007')
    run(p.parse_args())
