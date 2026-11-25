"""Export video 013 static-shot motions into per-shot shared-ground frames.

No cross-cut extrinsic calibration is claimed. Uses the original incam motion
and the v3 black-foot-mesh ground plane; never applies rejected v2/v3 shifts.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation


MAPPING = [{'black': 'B', 'white': 'A'}, {'black': 'A', 'white': 'B'}]


def load_torch(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def verify_world_params(body, raw, transformed, rotation, translation, frames):
    with torch.no_grad():
        original = body(**{k: v[frames].cuda() for k, v in raw.items()}).joints[:, :22].cpu().numpy()
        world = body(**{k: torch.from_numpy(v[frames]).cuda() for k, v in transformed.items()}).joints[:, :22].cpu().numpy()
    expected = original @ rotation.T + translation
    error = float(np.max(np.linalg.norm(world - expected, axis=-1)))
    if error > 1e-3:
        raise ValueError(f'World parameter transform failed mesh joint verification: {error:.5f} m')
    return error


def correct_smpl_root_pivot(body, world, incam_pelvis, rotation, translation):
    """Preserve the full mesh transform when SMPL root rotates about J0."""
    modeled = []
    with torch.no_grad():
        for start in range(0, len(incam_pelvis), 32):
            stop = min(start + 32, len(incam_pelvis))
            chunks = {key: torch.from_numpy(value[start:stop]).cuda()
                      for key, value in world.items()}
            modeled.append(body(**chunks).joints[:, 0].cpu().numpy())
    modeled = np.concatenate(modeled)
    expected = incam_pelvis.astype(np.float64) @ rotation.T + translation
    root_pivot_delta = expected - modeled
    world['transl'] = (world['transl'].astype(np.float64) + root_pivot_delta).astype(np.float32)
    return float(np.max(np.linalg.norm(root_pivot_delta, axis=-1)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('part1', 'part2', 'quality1', 'quality2', 'v3', 'output_dir'):
        p.add_argument('--' + name.replace('_', '-'), required=True, type=Path)
    args = p.parse_args()
    jobs = [args.part1.resolve(), args.part2.resolve()]
    qualities = [args.quality1.resolve(), args.quality2.resolve()]
    dest = args.output_dir.resolve()
    if any(dest == j or j in dest.parents for j in jobs):
        raise ValueError('Output must be outside source jobs')
    v3_path = args.v3.resolve()
    v3 = np.load(v3_path, allow_pickle=False)
    v3_diag = json.loads((v3_path.parent / 'shared_mesh_ground_v3_diagnostics.json').read_text(encoding='utf-8'))
    if v3_diag.get('schema') != '013_mesh_ground_candidate_v3':
        raise ValueError('Incorrect v3 diagnostics')
    for i, job in enumerate(jobs):
        if Path(v3_diag['source_jobs'][i]) != job:
            raise ValueError('Source jobs do not match v3 ground estimation')
    transform = v3['T_world_from_camera']
    if transform.shape != (2, 4, 4) or not np.isfinite(transform).all():
        raise ValueError('Both per-shot mesh ground transforms must be finite')
    if not all(row.get('plane_usable', False) for row in v3_diag['segments']):
        raise ValueError('Ground plane failed v3 screen')
    if not np.allclose(v3['white_applied_shift_camera_xyz'], 0, atol=1e-8):
        raise ValueError('Expected zero applied shifts; this export keeps original incam motion')
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx('supermotion').cuda().eval()
    result = {'fps': np.float32(30), 'T_world_from_camera': transform.astype(np.float32),
              'scene_cut': v3['scene_cut'], 'segment_id': v3['segment_id'],
              'frame': v3['frame'], 'time_seconds': v3['frame'].astype(np.float32) / 30,
              'white_applied_shift_camera_xyz': np.zeros((2, 3), np.float32)}
    report = {'schema': '013_partb_shared_ground_v1', 'source_jobs': list(map(str, jobs)),
              'source_v3': str(v3_path), 'quality_sources': list(map(str, qualities)),
              'identity': {'black': ['B', 'A'], 'white': ['A', 'B']},
              'cut_at_frame': int(v3_diag['cut_at']), 'fps': 30,
              'coordinate_units': 'model metres; absolute metric scale not independently calibrated',
              'camera_axes': 'x right, y down, z forward',
              'world_axes': 'per shot: x chosen by minimum rotation, y up, z right handed',
              'world_transform': 'column vectors X_world = T_world_from_camera[segment_id] @ X_camera_homogeneous; no person-specific shift',
              'ground': 'world y=0 fits BLACK predicted support foot mesh for each static shot; white feet independently checked by v3',
              'same_shot_shared_camera_ground': True, 'cross_shot_extrinsics_calibrated': False,
              'scene_cut_no_continuity_constraint': True,
              'visual_identity_contact_ground_validated': False,
              'warning': 'Do not treat segment 0/1 world trajectories as continuous. Fitted mesh plane is not an observed physical floor; numeric agreement requires visual review.',
              'segments': []}
    lengths = []
    for segment, job in enumerate(jobs):
        quality = np.load(qualities[segment] / 'quality.npz', allow_pickle=False)
        rot = transform[segment, :3, :3].astype(np.float64)
        offset = transform[segment, :3, 3].astype(np.float64)
        if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4) or np.linalg.det(rot) < .999:
            raise ValueError(f'Invalid rigid rotation for segment {segment}')
        n = int(np.sum(v3['segment_id'] == segment))
        if len(quality['frame']) != n:
            raise ValueError(f'Quality frame count mismatch in segment {segment}')
        if not np.array_equal(quality['frame'], np.arange(n)):
            raise ValueError('Unexpected per-shot quality frame indexing')
        lengths.append(n)
        result[f'segment{segment}_box_iou'] = quality['box_iou'].astype(np.float32)
        max_error, pivot_adjustment = {}, {}
        for person in ('black', 'white'):
            source_label = MAPPING[segment][person]
            base = job / f'person_{source_label}' / 'input_30fps'
            prediction = load_torch(base / 'hmr4d_results.pt')
            raw = prediction['smpl_params_incam']
            if len(raw['transl']) != n:
                raise ValueError(f'Motion frame count mismatch: {base}')
            incam = {k: v.numpy().astype(np.float32) for k, v in raw.items()}
            root = Rotation.from_rotvec(incam['global_orient'].astype(np.float64)).as_matrix()
            world = dict(incam)
            world['global_orient'] = Rotation.from_matrix(rot[None] @ root).as_rotvec().astype(np.float32)
            world['transl'] = (incam['transl'].astype(np.float64) @ rot.T + offset).astype(np.float32)
            prefix = f'{person}_segment{segment}'
            pivot_adjustment[person] = correct_smpl_root_pivot(
                body, world, v3[f'{prefix}_joints_camera_xyz'][:, 0], rot, offset)
            for key in ('transl', 'global_orient', 'body_pose', 'betas'):
                result[f'{prefix}_{key}_incam'] = incam[key]
                result[f'{prefix}_{key}_world'] = world[key]
            result[f'{prefix}_K_fullimg'] = prediction['K_fullimg'].numpy().astype(np.float32)
            result[f'{prefix}_support_mask'] = v3[f'{prefix}_support_mask']
            result[f'{prefix}_mesh_foot_camera_xyz'] = v3[f'{prefix}_mesh_foot_camera_xyz']
            if person == 'white':
                result[f'{prefix}_mesh_foot_height_before_m'] = v3[
                    f'white_segment{segment}_mesh_foot_height_before_m']
            for key in ('box_source', 'confidence_per_joint', 'confidence_arms',
                        'confidence_torso', 'reprojection_per_joint_px',
                        'reprojection_median_px'):
                result[f'{prefix}_{key}'] = quality[f'{source_label}_{key}']
            frames = [0, n // 2, n - 1]
            max_error[person] = verify_world_params(body, raw, world, rot, offset, frames)
        source = v3_diag['segments'][segment]
        report['segments'].append({
            'segment_id': segment, 'frames': n, 'original_frames': [sum(lengths[:-1]), sum(lengths) - 1],
            'T_world_from_camera': transform[segment].tolist(),
            'black_support_samples': source['black_support_samples'],
            'black_inliers': source['black_inliers'],
            'white_support_samples': source['white_support_samples'],
            'black_height_p05_p50_p95_m': source['black_height_p05_p50_p95_m'],
            'white_height_p05_p50_p95_m': source['white_height_before_p05_p50_p95_m'],
            'world_param_transform_max_joint_error_m': max_error,
            'root_pivot_translation_adjustment_max_m': pivot_adjustment})
    if lengths != [v3_diag['cut_at'], len(v3['frame']) - v3_diag['cut_at']]:
        raise ValueError('Part lengths do not match edit boundary')
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / '013_partb_shared_ground.npz', **result)
    (dest / '013_partb_shared_ground.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Saved', dest, 'frames', lengths, 'cut', lengths[0])
    for segment in report['segments']:
        print('segment', segment['segment_id'], 'black/white mesh-height 5/50/95% m',
              segment['black_height_p05_p50_p95_m'], segment['white_height_p05_p50_p95_m'],
              'world-parameter check m', segment['world_param_transform_max_joint_error_m'])
    print('Per-shot shared worlds exported; cross-shot camera transform unknown; visual review pending')


if __name__ == '__main__':
    main()
