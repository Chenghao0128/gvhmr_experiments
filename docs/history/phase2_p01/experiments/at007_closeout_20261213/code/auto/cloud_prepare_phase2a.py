"""Export cloud source/input metadata; optionally prepare only held-out YOLO caches.

No WHAM inference, no GVHMR reconstruction, no association or parameter tuning.
Uses existing environments; never installs or changes dependencies.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def versions(python):
    code='''import json,sys
from importlib.metadata import version,PackageNotFoundError
out={"python":sys.version,"executable":sys.executable}
for name in ["torch","torchvision","numpy","opencv-python","ultralytics","mmpose","timm","boxmot"]:
 try:out[name]=version(name)
 except PackageNotFoundError:out[name]=None
print(json.dumps(out))'''
    return json.loads(subprocess.check_output([str(python),'-c',code],text=True))


def main(args):
    import cv2
    base=Path(args.base);root=base/'work/AB_auto_v01'
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=root/'cloud_metadata'/stamp;out.mkdir(parents=True)
    report={'purpose':'Read-only metadata; optional held-out detection input generation only',
            'created_utc':stamp,'environment_changes':False,'model_inference_for_manifest':False,
            'code_sources':{},'environments':{},'weights':{},'original_input_candidates':[]}
    relevant=['BBOX_CONF','TRACKING_THR','VIS_THRESH','MINIMUM','get_track_id','medfilt','xyxy_to',
              'compute_bboxes','s_factor','linear_interpolate','moving_average_smooth','get_one_track',
              'VitPose_huge','vitpose-h-multi-coco','img_ds','use_udp','kp2d','frame_id']
    for repo,files in {
        'GVHMR':['hmr4d/utils/preproc/tracker.py','hmr4d/utils/preproc/vitpose.py','tools/demo/demo.py',
                 'hmr4d/utils/geo/hmr_cam.py'],
        'WHAM':['lib/models/preproc/detector.py','demo.py']}.items():
        project=base/'projects'/repo
        report['code_sources'][repo]={'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip(),'files':{}}
        for name in files:
            path=project/name
            if not path.is_file():continue
            data=path.read_bytes();lines=data.decode('utf-8').splitlines()
            dst=out/repo/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(data)
            report['code_sources'][repo]['files'][name]={'sha256':sha(path),
                'relevant_lines':[{'line':i+1,'text':line} for i,line in enumerate(lines) if any(k in line for k in relevant)]}
    for env in ['gvhmr','wham','at007-t3']:
        python=base/'envs'/env/'bin/python'
        report['environments'][env]=versions(python) if python.is_file() else {'missing':True}
    for name,path in {
        'GVHMR_vitpose':base/'projects/GVHMR/inputs/checkpoints/vitpose/vitpose-h-multi-coco.pth',
        'WHAM_vitpose':base/'projects/WHAM/checkpoints/vitpose-h-multi-coco.pth'}.items():
        report['weights'][name]={'path':str(path),'realpath':str(path.resolve()),
            'bytes':path.stat().st_size,'sha256':sha(path)} if path.is_file() else {'missing':True,'path':str(path)}
    # Search only video/input roots and three known source basenames, never the
    # full home directory or environment package trees. Ambiguous sources remain
    # candidates; do not silently select one by matching FPS.
    names=['008.mp4','002.mp4','nodlg-girlwalkchat-540x960-30fps.mp4']
    search_roots=[base/'videos',base/'inputs',base/'projects/GVHMR/inputs',base/'projects/WHAM/inputs']
    found=set()
    for video_root in search_roots:
        if not video_root.is_dir():continue
        for name in names:
            for path in video_root.rglob(name):
                if path.resolve() in found:continue
                found.add(path.resolve());cap=cv2.VideoCapture(str(path))
                meta={'path':str(path),'sha256':sha(path),'width':int(cap.get(3)),'height':int(cap.get(4)),
                      'fps':float(cap.get(5)),'container_frames':int(cap.get(7))}
                times=[]
                while True:
                    ok,_=cap.read()
                    if not ok:break
                    times.append(float(cap.get(cv2.CAP_PROP_POS_MSEC))/1000)
                cap.release();meta['decoded_frames']=len(times)
                pts_name='source_'+str(len(report['original_input_candidates']))+'_pts.json'
                (out/pts_name).write_text(json.dumps(times)+'\n',encoding='utf-8')
                meta['pts_file']=pts_name;report['original_input_candidates'].append(meta)
    if not report['original_input_candidates']:
        report['input_manifest_limitation']='No original videos found in whitelisted roots; exact WHAM source paths remain unresolved'
    (out/'manifest.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('CLOUD_METADATA_READY',out,flush=True)
    if args.tracks:
        script=Path(__file__).parent/'phase2a_v01_r03.py'
        assert script.is_file(),'Upload r03 next to this helper first'
        cases=['024_7f49118a','019_fcc23570','039_1f791160']
        for case in cases:
            assert not (root/'tracks'/case).exists(),f'Cache already exists: {case}; do not overwrite'
            assert (base/'projects/GVHMR/outputs/batch_hhi_new55_pilot/clips20-40/jobs'/case/'input_30fps.mp4').is_file()
        for case in cases:
            job=base/'projects/GVHMR/outputs/batch_hhi_new55_pilot/clips20-40/jobs'/case
            subprocess.run([str(base/'envs/gvhmr/bin/python'),str(script),'_track','--base',str(base),
                '--out',str(root),'--case',case,'--job',str(job)],check=True,cwd=base/'projects/GVHMR')
        print('HOLDOUT_INPUTS_READY; no holdout association, review or tuning performed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',default=str(Path.home()/'chenhao_hhi'))
    parser.add_argument('--tracks',action='store_true',help='Also generate the three newly authorized uniform YOLO/ByteTrack input caches')
    main(parser.parse_args())
