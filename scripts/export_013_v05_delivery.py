"""Rebuild a clean 013 v05 Part B package from final parameters.

Run from the GVHMR repository root. Quality and previews are regenerated.
Delivery A=black, B=white throughout both shots. Source job labels differ.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from export_013_shared_ground_partb import correct_smpl_root_pivot, verify_world_params
from optimize_013_shared_ground_v1 import load, model_joints
from optimize_013_foot_contact_v04 import mesh_feet


IDENTITIES = [{"A": "B", "B": "A"}, {"A": "A", "B": "B"}]
JOINT_NAMES = np.array([
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee',
    'right_knee', 'left_ankle', 'right_ankle'], dtype='U16')


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def run(script, *args):
    subprocess.run([sys.executable, str(Path(__file__).parent / script),
                    *map(str, args)], check=True)


def append(target, key, value):
    target.setdefault(key, []).append(value)


def join_arrays(target):
    return {key: np.concatenate(value, axis=0) for key, value in target.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--ground', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    source, dest = args.source_root.resolve(), args.output_dir.resolve()
    ground_path = args.ground.resolve()
    if dest.exists() or source == dest or source in dest.parents or dest in source.parents:
        raise ValueError('Choose a fresh delivery directory outside source')
    jobs = [source / 'part1_v05', source / 'part2_v05']
    ground_report = json.loads((ground_path.parent / 'shared_mesh_ground_v3_diagnostics.json').read_text())
    with np.load(ground_path, allow_pickle=False) as q:
        transforms = q['T_world_from_camera'].copy()
        lengths = [int(np.sum(q['segment_id'] == i)) for i in (0, 1)]
        support = {f'{color}_{i}': q[f'{color}_segment{i}_support_mask'].copy()
                   for i in (0, 1) for color in ('black', 'white')}
    if lengths != [310, 291] or not np.isfinite(transforms).all():
        raise ValueError('Expected 013 shot lengths 310/291 and usable transforms')
    for t in transforms:
        if not np.allclose(t[:3, :3] @ t[:3, :3].T, np.eye(3), atol=1e-4) or np.linalg.det(t[:3, :3]) < .999:
            raise ValueError('Invalid rigid ground transform')
    for job in jobs:
        for label in 'AB':
            for name in ('hmr4d_results.pt', 'preprocess/vitpose.pt', 'preprocess/bbx.pt'):
                if not (job / f'person_{label}/input_30fps' / name).is_file():
                    raise FileNotFoundError(job / f'person_{label}/input_30fps' / name)
    for script in ('export_hhi_quality.py', 'audit_013_interaction_v01.py', 'batch_two_person_shared.py'):
        if not (Path(__file__).parent / script).is_file():
            raise FileNotFoundError(script)
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = dest.parent / (dest.name + '.building-' + uuid.uuid4().hex[:8])
    stage.mkdir()
    work = stage / '_work'
    work.mkdir()
    previews = stage / 'previews'
    previews.mkdir()
    diagnostics = stage / 'diagnostics'
    diagnostics.mkdir()

    # Regenerate quality from current v05 parameters, not earlier exports.
    for i, job in enumerate(jobs):
        qa = work / f'quality_segment{i}'
        run('export_hhi_quality.py', '--job', job, '--output-dir', qa,
            '--identity-A', 'white' if i == 0 else 'black',
            '--identity-B', 'black' if i == 0 else 'white')
        plane = work / f'segment{i}_plane.json'
        write_json(plane, {'plane_camera_y_equals_a_x_plus_b_z_plus_c':
                          ground_report['segments'][i]['plane_y_equals_a_x_plus_b_z_plus_c']})
        # Render directly into a temporary minimal job with links to source
        # inputs. Renderer writes only its own new output files here.
        render_job = work / f'render_segment{i}'
        render_job.mkdir()
        os.link(job / 'input_30fps.mp4', render_job / 'input_30fps.mp4')
        for label in 'AB':
            dst = render_job / f'person_{label}/input_30fps'
            dst.mkdir(parents=True)
            os.link(job / f'person_{label}/input_30fps/hmr4d_results.pt', dst / 'hmr4d_results.pt')
        run('batch_two_person_shared.py', '--worker', 'render', '--job-dir', render_job,
            '--camera', 'static', '--shared-incam-render', '--ground-plane-json', plane)
        for src_name, target in (
            ('dual_incam.mp4', 'original_overlay'),
            ('dual_global.mp4', 'shared_ground'),
            (f'{render_job.name}_incam_global.mp4', 'side_by_side')):
            shutil.copy2(render_job / src_name, previews / f'segment{i}_{target}.mp4')
    run('audit_013_interaction_v01.py', '--part1', jobs[0], '--part2', jobs[1],
        '--ground', ground_path, '--output-dir', work / 'interaction')
    shutil.copy2(work / 'interaction/interaction_quality.npz', stage / 'interaction_quality.npz')
    shutil.copy2(work / 'interaction/interaction_quality.json', diagnostics / 'interaction_audit.json')

    import torch
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx('supermotion').cuda().eval()
    mapper = load(Path('hmr4d/utils/body_model/smplx2smpl_sparse.pt')).cuda()
    motion, quality, wrists, contact = {}, {}, {}, {}
    checks, sizes = [], []
    fields = ('box_source', 'box_detected', 'pre_split', 'confidence_all',
              'confidence_arms', 'confidence_torso', 'confidence_per_joint',
              'reprojection_median_px', 'reprojection_per_joint_px',
              'reprojection_valid_joints', 'root_angle_step_deg')
    for i, job in enumerate(jobs):
        t = transforms[i].astype(float)
        with np.load(work / f'quality_segment{i}/quality.npz', allow_pickle=False) as q:
            qa = {key: q[key] for key in q.files}
        if not np.array_equal(qa['frame'], np.arange(lengths[i])):
            raise ValueError('Quality frame indices mismatch')
        append(quality, 'box_iou', qa['box_iou'])
        camera_intrinsics = []
        for label, source_label in IDENTITIES[i].items():
            folder = job / f'person_{source_label}/input_30fps'
            pred = load(folder / 'hmr4d_results.pt')
            raw = pred['smpl_params_incam']
            if len(raw['transl']) != lengths[i]:
                raise ValueError('Motion frame mismatch')
            incam = {key: value.numpy().astype(np.float32) for key, value in raw.items()}
            joints = model_joints(body, raw)
            world = dict(incam)
            root_rotation = Rotation.from_rotvec(incam['global_orient'].astype(float)).as_matrix()
            world['global_orient'] = Rotation.from_matrix(t[None, :3, :3] @ root_rotation).as_rotvec().astype(np.float32)
            world['transl'] = (incam['transl'] @ t[:3, :3].T + t[:3, 3]).astype(np.float32)
            correct_smpl_root_pivot(body, world, joints[:, 0], t[:3, :3], t[:3, 3])
            # Check every frame in bounded batches, including joint/root pivot.
            max_error = 0.
            for start in range(0, lengths[i], 32):
                frames = np.arange(start, min(start + 32, lengths[i]))
                max_error = max(max_error, verify_world_params(
                    body, raw, world, t[:3, :3], t[:3, 3], frames))
            checks.append({'segment_id': i, 'person': label,
                           'world_joint_transform_max_error_m': max_error})
            for key in ('body_pose', 'betas'):
                append(motion, f'{label}_{key}', incam[key])
            for key in ('global_orient', 'transl'):
                append(motion, f'{label}_{key}_camera', incam[key])
                append(motion, f'{label}_{key}_world', world[key])
            append(motion, f'{label}_pelvis_world', (joints[:, 0] @ t[:3, :3].T + t[:3, 3]).astype(np.float32))
            kp = load(folder / 'preprocess/vitpose.pt').numpy()
            append(wrists, f'{label}_xy', kp[:, [9, 10], :2].astype(np.float32))
            append(wrists, f'{label}_score', kp[:, [9, 10], 2].astype(np.float32))
            append(wrists, f'{label}_valid', (np.isfinite(kp[:, [9, 10], :2]).all(-1)
                                             & (kp[:, [9, 10], 2] >= .5)))
            # Keep the exact original COCO17 observations as well.
            append(wrists, f'{label}_keypoints_coco17', kp.astype(np.float32))
            for key in fields:
                append(quality, f'{label}_{key}', qa[f'{source_label}_{key}'])
            feet, _ = mesh_feet(body, mapper, raw)
            feet_world = feet @ t[:3, :3].T + t[:3, 3]
            color = 'black' if label == 'A' else 'white'
            mask = support[f'{color}_{i}']
            horizontal = np.full((len(feet), 2), np.nan, np.float32)
            consecutive = mask[1:] & mask[:-1]
            steps = np.linalg.norm(np.diff(feet_world[..., [0, 2]], axis=0), axis=-1)
            horizontal[1:] = np.where(consecutive, steps, np.nan)
            append(contact, f'{label}_foot_height_m', feet_world[..., 1].astype(np.float32))
            append(contact, f'{label}_support_candidate', mask)
            append(contact, f'{label}_horizontal_step_m', horizontal)
            camera_intrinsics.append(pred['K_fullimg'].numpy())
        if not np.allclose(*camera_intrinsics, atol=1e-5):
            raise ValueError('A/B intrinsics mismatch')
        append(motion, 'K_fullimg', camera_intrinsics[0].astype(np.float32))
        import cv2
        cap = cv2.VideoCapture(str(job / 'input_30fps.mp4'))
        if not cap.isOpened():
            raise ValueError('Cannot read source video')
        sizes.append([int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))])
        cap.release()
    common = dict(frame=np.arange(sum(lengths), dtype=np.int32),
                  time_seconds=np.arange(sum(lengths), dtype=np.float32)/30,
                  segment_id=np.repeat(np.arange(2, dtype=np.int8), lengths),
                  scene_cut=np.arange(sum(lengths)) == lengths[0])
    m = join_arrays(motion)
    m.update(common)
    m['fps'] = np.float32(30)
    m['T_world_from_camera'] = transforms.astype(np.float32)
    m['relative_root_B_minus_A_world'] = m['B_transl_world'] - m['A_transl_world']
    m['relative_pelvis_B_minus_A_world'] = m['B_pelvis_world'] - m['A_pelvis_world']
    np.savez_compressed(stage / 'motion.npz', **m)
    qual = join_arrays(quality)
    qual.update(common)
    np.savez_compressed(stage / 'quality.npz', **qual)
    w = join_arrays(wrists)
    w.update(common)
    np.savez_compressed(stage / 'vitpose_wrists.npz', **w,
                        wrist_joint_ids=np.array([9, 10], np.int32),
                        wrist_names=np.array(['left_wrist', 'right_wrist'], dtype='U16'))
    np.savez_compressed(stage / 'ground_contact_quality.npz', **common, **join_arrays(contact))
    files = {
        'tracking_source.npz': {f'{label}_{key}': qual[f'{label}_{key}']
                                for label in 'AB' for key in ('box_source', 'box_detected', 'pre_split')},
        'vitpose_confidence.npz': {'joint_names': JOINT_NAMES,
                                  **{f'{label}_score': qual[f'{label}_confidence_per_joint'] for label in 'AB'}},
        'box_iou.npz': {'box_iou': qual['box_iou']},
        'reprojection_error.npz': {'joint_names': JOINT_NAMES,
                                  **{f'{label}_error_px': qual[f'{label}_reprojection_per_joint_px'] for label in 'AB'},
                                  **{f'{label}_valid': np.isfinite(qual[f'{label}_reprojection_per_joint_px']) for label in 'AB'}},
    }
    for name, arrays in files.items():
        np.savez_compressed(stage / name, **common, **arrays)
    write_json(stage / 'quality_files.json', {
        'joint_names': JOINT_NAMES.tolist(), 'frame_count': sum(lengths),
        'identity': {'A': 'black clothing', 'B': 'white clothing'},
        'tracking_source': 'Observed provenance plus conservatively inferred filling labels. Unknown labels retained.',
        'confidence': 'Raw COCO17 detector scores, not calibrated occlusion probabilities.',
        'reprojection': 'Pixels in normalized input image, COCO body 5..16; face/invalid values NaN.',
        'wrists': 'vitpose_wrists.npz A/B_xy [601,2,2], A/B_score [601,2]; left then right; raw pixel observations; valid uses score>=0.5 without dropping data.',
        'ground_contact': 'Foot mesh proxy height for BOTH feet; support is a candidate. Horizontal step is NaN at cut and across missing or changed support.',
        'interaction': 'Uses explicit black/white labels. See diagnostics/interaction_audit.json for approximate distance/collision definitions.'})
    segments = [{'segment_id': i, 'start_frame': sum(lengths[:i]),
                 'stop_frame_exclusive': sum(lengths[:i+1]), 'image_size_wh': sizes[i],
                 'source_label_to_delivery': {value: key for key, value in IDENTITIES[i].items()}}
                for i in (0, 1)]
    write_json(stage / 'scene_segments.json', {'fps': 30, 'segments': segments,
                                              'cross_shot_extrinsics_calibrated': False})
    write_json(stage / 'shared_ground_transform.json', {
        'camera_axes': 'x right, y down, z forward', 'world_up': '+Y', 'ground': 'world Y=0',
        'units': 'model metres', 'T_world_from_camera': transforms.tolist(),
        'formula': 'column vectors X_world=R@X_camera+t; row vectors X_world=X_camera@R.T+t',
        'ground_source': 'v03 black predicted support-foot mesh plane, per shot',
        'camera_plane_y_equals_a_x_plus_b_z_plus_c': [s['plane_y_equals_a_x_plus_b_z_plus_c'] for s in ground_report['segments']],
        'SMPL_translation': 'transl_world includes shape-dependent root-pivot correction; use exported SMPL world parameters directly.',
        'independent_worlds': True, 'cut_at': lengths[0], 'all_frame_transform_checks': checks})
    write_json(stage / 'metadata.json', {
        'schema': 'hhi_partb_delivery_v2', 'sample_id': '013', 'version': '013_v05_delivery_v01',
        'status': 'trial_delivery_with_known_limitations', 'frame_count': sum(lengths), 'fps': 30,
        'coordinate_frame': 'per_shot_shared_candidate_ground_y_up',
        'identities': {'A': 'black clothing', 'B': 'white clothing'},
        'preview_colors': [{'segment': 0, 'orange': 'B white', 'blue': 'A black'},
                           {'segment': 1, 'orange': 'A black', 'blue': 'B white'}],
        'source_jobs': list(map(str, jobs)),
        'known_limitations': ['Segment0 white support |height|>3cm 13.57%, >5cm 2.14%.',
                              'Segment0 arm contact alignment requires review.',
                              'Segment1 collision proxy peak about 13.35%; approximate diagnostic.',
                              'Two independent camera/world frames across cut at frame310.',
                              'Frame indexes refer to normalized 30fps clip; source-file timestamp mapping is unavailable.'],
        'user_visual_feedback': 'Segment0 shaking noticeably reduced after v05 root smoothing.'})
    for name in ('013_v05_stability_report.json',):
        if (source / name).is_file():
            shutil.copy2(source / name, diagnostics / name)
    for i in (0, 1):
        shutil.copy2(work / f'quality_segment{i}/quality_meta.json', diagnostics / f'segment{i}_quality_meta.json')
    (stage / 'README.md').write_text('''# 013 v05 Part B 使用说明

本包为附质量信息的试用交付，601帧，30fps。A始终为黑衣，B始终为白衣。

## 坐标与分镜

帧索引从0开始。片段0为[0,310)，片段1为[310,601)。两段各有独立世界坐标，分别以预测脚底拟合的地面作为Y=0，Y轴向上。任何差分、插值、平滑或接触约束均应在片段内部执行。

motion.npz中A/B_body_pose、A/B_betas与A/B_global_orient_world、A/B_transl_world可直接用于SMPL模型。角度为轴角弧度，位置为模型米。_camera字段保存最终相机系参数。transl是SMPL平移参数，骨盆位置请用A/B_pelvis_world。世界参数已处理根旋转中心偏置。

## 文件

| 文件 | 用途 |
|---|---|
| motion.npz | 最终v05双人动作，相机系与逐镜头世界系 |
| shared_ground_transform.json | 世界变换、地面方程、全帧关节转换校验 |
| scene_segments.json | 分段边界、图像尺寸、源身份映射 |
| tracking_source.npz | 每人逐帧框来源及标志 |
| vitpose_confidence.npz | 原始COCO17逐关节score |
| box_iou.npz | 双人检测框IoU，提示交叠 |
| reprojection_error.npz | 基于最终动作重算的逐关节像素误差 |
| vitpose_wrists.npz | 原始ViTPose腕部像素坐标和分数，以及完整COCO17观测 |
| ground_contact_quality.npz | 双脚高度、支撑候选、连续支撑水平步长 |
| interaction_quality.npz | 骨盆关系、手腕距离、身份和轨迹告警、穿模代理 |
| quality.npz | 四项质量指标及均值的兼容总表 |
| quality_files.json | 字段语义和关节顺序 |
| metadata.json | 版本、身份与已知限制 |
| previews/ | 两段原图叠加、共同地面及组合预览 |
| diagnostics/ | 本轮优化与审计证据 |
| manifest.json | 文件大小、SHA256、NPZ数组形状 |

## 原始腕部坐标

vitpose_wrists.npz中的A_xy/B_xy形状为[601,2,2]，第二维依次为左腕、右腕，末维为像素x/y。A_score/B_score为[601,2]。坐标直接来自原始vitpose.pt，低分观测仍保留。A_valid/B_valid表示坐标有限且score>=0.5。像素基准为本包原图叠加预览使用的标准化input_30fps画面；每段图像宽高见scene_segments.json，K_fullimg见motion.npz。A/B_keypoints_coco17为完整[x,y,score]观测。

## 预览身份

片段0橙色为白衣B、蓝色为黑衣A。片段1橙色为黑衣A、蓝色为白衣B。数据字段身份跨段一致，预览颜色遵循源任务编号。

## 下游筛选

四项质量指标独立保存，按人物、关节和时序筛选。框来源含未知状态时按原值保留。人脸关节重投影误差使用NaN表示不可用。脚底支撑标签和网格穿模比例属于自动诊断近似值。片段0白衣存在残余接地异常，片段0双人接触和片段1交叠需重点检查。完整限制见metadata.json。
''', encoding='utf-8')
    # Work contains only new quality files and disposable render links/outputs.
    shutil.rmtree(work)
    manifest = []
    for path in sorted(stage.rglob('*')):
        if not path.is_file():
            continue
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8*1024*1024), b''):
                h.update(block)
        row = {'path': path.relative_to(stage).as_posix(), 'bytes': path.stat().st_size,
               'sha256': h.hexdigest()}
        if path.suffix == '.npz':
            with np.load(path, allow_pickle=False) as q:
                row['arrays'] = {key: {'shape': list(q[key].shape), 'dtype': str(q[key].dtype)} for key in q.files}
                if 'frame' in q and not np.array_equal(q['frame'], common['frame']):
                    raise ValueError(f'Frame integrity mismatch: {path}')
        manifest.append(row)
    write_json(stage / 'manifest.json', {'files': manifest, 'frame_count': 601,
                                        'world_parameter_checks': checks, 'file_integrity_pass': True})
    if dest.exists():
        raise FileExistsError(dest)
    stage.rename(dest)
    print('Saved clean delivery', dest)
    print('Files', len(manifest)+1, 'frames 601, A black / B white, cut310')
    print('Wrists vitpose_wrists.npz, [601,2,2] raw normalized-image pixel coordinates')


if __name__ == '__main__':
    main()
