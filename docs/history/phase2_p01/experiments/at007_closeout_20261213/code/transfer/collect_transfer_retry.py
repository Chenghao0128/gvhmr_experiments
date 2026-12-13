"""Collect completed cloud renders and provenance into one directory, no ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

CASES=('024_7f49118a','019_fcc23570','039_1f791160')

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def copy(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        assert digest(source)==digest(target), f'Delivery file differs; retained: {target}'
    else:
        shutil.copy2(source,target)

def main(root):
    dest=root/'delivery';dest.mkdir(exist_ok=True)
    records={}
    for case in CASES:
        records[case]={}
        for group in ('control','verified_link'):
            job=root/'reconstruction'/case/group
            record=json.loads((job/'render_verified.json').read_text(encoding='utf-8'))
            assert all(v['decoded_frames']==600 for v in record['videos'].values())
            records[case][group]=record
            for name in ('dual_incam.mp4','dual_global.mp4',group+'_incam_global.mp4',
                         'render_verified.json','tracking_summary.json','observation_masks.json',
                         'track_provenance.json','input_context.json','manifest.json',
                         'A_completed.json','B_completed.json','render_completed.json'):
                source=job/name
                assert source.is_file(),source
                copy(source,dest/case/group/name)
            for log in (job/'logs').glob('*.log'):
                copy(log,dest/case/group/'logs'/log.name)
        copy(root/'identity_plans'/(case+'.json'),dest/'identity_plans'/(case+'.json'))
        for source in (root/'tracks'/case).glob('review_*.jpg'):
            copy(source,dest/'raw_identity_review'/case/source.name)
    copy(root/'prepare_complete.json',dest/'prepare_complete.json')
    for source in Path(__file__).resolve().parent.iterdir():
        if source.suffix in ('.py','.sh','.md'):copy(source,dest/'reproduction'/source.name)
    lines=['# P01 迁移重建：云端实际输出', '',
           '本包为人工核验映射迁移实验，不是自动承接器冻结盲测。渲染完整性已检查，画面质量仍待复核。', '',
           '| 样本 | 相机设置 | control A/B 有效观测 | verified_link A/B 有效观测 |',
           '|---|---|---|---|']
    for case,r in records.items():
        counts=lambda group:'/'.join(str(r[group]['observed_frames'][p]) for p in ('A','B'))
        lines.append(f'| {case} | {r["control"]["context"]["camera"]} | {counts("control")} | {counts("verified_link")} |')
    lines += ['', '每组包含双人 INCAM、GLOBAL 与原生合屏视频，均为 600 帧。',
              '024 拒绝开头 f0–24 混合区，并承接裤装 ID2→ID5；019 拒绝 f234–299 混合区，按真人纠正轨内换人并接后段；039 保持原始 ID1/ID8 不变。',
              '有效观测缺失仍由 GVHMR 原生插值处理。完整人体渲染不代表这些帧有真实观测。',
              '同样本两组固定相同 processed video、检测缓存、核心权重、随机种子与相机设置；024 保持 moving 并共享 control A 相机缓存，019/039 因 SimpleVO 失败另存两组均 static 的回退实验。原 moving 失败输出保留。',
              'GLOBAL 为既有渲染器诊断视图，尚未解决共享世界坐标问题。',
              '本轮未替换 WHAM 前端；WHAM 现有结果仅用于方法与失败边界对照。',
              '云端完整预测张量保留在 ../reconstruction/，本交付目录收集视频、配置、日志与追溯记录，避免重复搬运中间特征。', '']
    report=dest/'TRANSFER_RESULTS_PENDING_VISUAL_REVIEW.md'
    text='\n'.join(lines)
    if report.exists():assert report.read_text(encoding='utf-8')==text
    else:report.write_text(text,encoding='utf-8')
    manifest={str(p.relative_to(dest)):{'sha256':digest(p),'bytes':p.stat().st_size}
              for p in sorted(dest.rglob('*')) if p.is_file() and p.name!='delivery_manifest.json'}
    path=dest/'delivery_manifest.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==manifest
    else:path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('TRANSFER_DELIVERY_READY',dest,'files',len(manifest),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    main(Path(p.parse_args().out))
