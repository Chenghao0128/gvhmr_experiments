"""Cloud-only retry: preserve 024 moving results; rerun 019/039 pairs as static."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

FAILED=('019_fcc23570','039_1f791160')

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if read(p)!=obj:raise RuntimeError(f'Existing retry metadata differs; retained: {p}')
    else:
        with p.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2);f.write('\n')

def main():
    base=Path.home()/'chenhao_hhi'
    if Path(sys.prefix).resolve()!=(base/'envs/gvhmr').resolve():
        raise RuntimeError('Use the original gvhmr Python; no package changes needed')
    source=base/'work/P01_transfer_v01'
    target=base/'work/P01_transfer_v01_static_retry'
    script=Path(__file__).resolve().parent/'p01_transfer_render.py'
    ready=read(source/'prepare_complete.json')
    assert (source/'reconstruction/024_7f49118a/control/render_verified.json').is_file(), '024 control must already be complete'
    for case in FAILED:
        assert (source/f'reconstruction/{case}/control/logs/A.log').is_file(),case
    # Preserve the approved source data and all failed moving-camera outputs.
    amended=copy.deepcopy(ready)
    amended['retry_provenance']={
        'original_root':str(source),'original_prepare_sha256':sha(source/'prepare_complete.json'),
        'reason':'SimpleVO relative pose solver returned None; independent static retry for both groups',
        'changed_cases':list(FAILED),'identity_maps_unchanged':True,
        'limitation':'Static assumption; no claim of accurate camera motion or shared global coordinates'}
    for case in FAILED:
        meta=amended['cases'][case]
        meta['original_camera']=meta['camera'];meta['camera']='static'
        meta['original_manifest']['signature']['camera']='static'
    target.mkdir(exist_ok=True)
    save(target/'prepare_complete.json',amended)
    tracks=target/'tracks'
    if tracks.exists():assert tracks.resolve()==(source/'tracks').resolve()
    else:tracks.symlink_to(source/'tracks',target_is_directory=True)
    for case in ready['cases']:
        plan=read(source/'identity_plans'/(case+'.json'))
        if case in FAILED:
            plan['camera']='static'
            plan['camera_retry']={'original_plan_sha256':sha(source/'identity_plans'/(case+'.json')),
                                  'source_camera':'moving','retry_camera':'static',
                                  'mapping_changed':False}
            plan['remaining_risks'].append('本次为 SimpleVO 失败后的独立 static 回退，两组均静态；不能据此评估真实相机运动。')
        save(target/'identity_plans'/(case+'.json'),plan)
    print('STATIC_RETRY_PREPARED',target,flush=True)
    def run(root,case,group):
        subprocess.run([sys.executable,str(script),'run','--out',str(root),
                        '--case',case,'--group',group],check=True)
    # 024 retains its completed moving-camera control and shared camera.
    run(source,'024_7f49118a','verified_link')
    reconstruction=target/'reconstruction';reconstruction.mkdir(exist_ok=True)
    existing=reconstruction/'024_7f49118a'
    original=source/'reconstruction/024_7f49118a'
    if existing.exists():assert existing.resolve()==original.resolve()
    else:existing.symlink_to(original,target_is_directory=True)
    for case in FAILED:
        for group in ('control','verified_link'):run(target,case,group)
    subprocess.run([sys.executable,str(Path(__file__).with_name('collect_transfer_retry.py')),
                    '--out',str(target)],check=True)

if __name__=='__main__':main()
