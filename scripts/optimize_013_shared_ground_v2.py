"""Conservative per-shot shared-ground translation experiment for 013.

Run from GVHMR root after v1. This only tests a constant 3D translation of the
white person's incam motion against the v1 black-anchor floor. Foot joints are
proxies, not measured shoe soles. Failed candidates are never applied.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

from optimize_013_shared_ground_v1 import (
    ANKLES_2D, BODY_TO_COCO, COCO_BODY, FOOT_JOINTS, load, model_joints,
    reprojection,
)


def select_support(joints, kp):
    """Select at most one confidently observed, slow ankle per frame."""
    ankle = kp[:, ANKLES_2D]
    d2 = np.linalg.norm(np.diff(ankle[:, :, :2], axis=0), axis=-1)
    d3 = np.linalg.norm(np.diff(joints[:, FOOT_JOINTS], axis=0), axis=-1)
    stable = np.zeros((len(kp), 2), bool)
    stable[1:] = ((ankle[1:, :, 2] >= .75) & (ankle[:-1, :, 2] >= .75)
                  & (d2 < 3.) & (d3 < .02))
    # Between two stable feet, the lower image ankle is the ground candidate.
    scores = np.where(stable, ankle[:, :, 1], -np.inf)
    choice = np.argmax(scores, axis=1)
    frames = np.flatnonzero(stable.any(axis=1))
    mask = np.zeros_like(stable)
    mask[frames, choice[frames]] = True
    return mask


def projected_residual(shift, joints, kp, k):
    xyz = joints[:, BODY_TO_COCO] + shift
    z = np.maximum(xyz[:, :, 2], .1)
    xy = np.stack((k[:, 0, 0, None] * xyz[:, :, 0] / z + k[:, 0, 2, None],
                   k[:, 1, 1, None] * xyz[:, :, 1] / z + k[:, 1, 2, None]), -1)
    valid = (kp[:, COCO_BODY, 2] > .6) & (xyz[:, :, 2] > .1)
    confidence = np.sqrt(kp[:, COCO_BODY, 2])
    return ((xy - kp[:, COCO_BODY, :2]) * confidence[..., None])[valid].ravel()


def finite_quantiles(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return [None, None]
    return [float(np.median(values)), float(np.quantile(values, .95))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--part1', required=True, type=Path)
    p.add_argument('--part2', required=True, type=Path)
    p.add_argument('--v1', required=True, type=Path, help='v1 shared_ground_candidate.npz')
    p.add_argument('--output-dir', required=True, type=Path)
    args = p.parse_args()
    jobs = [args.part1.resolve(), args.part2.resolve()]
    dest = args.output_dir.resolve()
    if any(dest == job or job in dest.parents for job in jobs):
        raise ValueError('Output must be outside both source jobs')
    prior = np.load(args.v1, allow_pickle=False)
    if not all(key in prior for key in ('T_world_from_camera', 'scene_cut', 'frame')):
        raise ValueError('Incorrect v1 NPZ input')
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx('supermotion').cuda().eval()
    mapping = [{'black': 'B', 'white': 'A'}, {'black': 'A', 'white': 'B'}]
    lengths = [int(np.sum(prior['segment_id'] == i)) for i in (0, 1)]
    if int(prior['scene_cut'].sum()) != 1 or int(np.flatnonzero(prior['scene_cut'])[0]) != lengths[0]:
        raise ValueError('Expected 013 cut at part1 end')
    report = {'schema': '013_shared_ground_candidate_v2', 'source_jobs': list(map(str, jobs)),
              'source_v1': str(args.v1.resolve()), 'frames': lengths, 'cut_at': lengths[0],
              'identity': mapping, 'cross_shot_extrinsics_calibrated': False,
              'floor_source': 'v1 black foot-joint RANSAC plane, NOT verified physical floor',
              'limitations': 'Single support foot is selected by 2D confidence and low motion. Foot joints are not soles. Numeric passing still requires video inspection.',
              'segments': []}
    accepted_shift = np.zeros((2, 3), np.float32)
    trial_shift = np.zeros((2, 3), np.float32)
    exported = {}
    for segment, job in enumerate(jobs):
        t = np.asarray(prior['T_world_from_camera'][segment], np.float64)
        if not np.allclose(t[:3, :3] @ t[:3, :3].T, np.eye(3), atol=1e-3):
            raise ValueError('v1 transform is not rigid')
        # World +Y is the camera-space plane normal; leave that plane fixed.
        up = t[:3, :3].T @ np.array([0., 1., 0.])
        origin = -t[:3, :3].T @ t[:3, 3]
        items = {}
        for color in ('black', 'white'):
            base = job / f"person_{mapping[segment][color]}" / 'input_30fps'
            pred = load(base / 'hmr4d_results.pt')
            joints = model_joints(body, pred['smpl_params_incam'])
            kp = load(base / 'preprocess/vitpose.pt').numpy()
            k = pred['K_fullimg'].numpy()
            if len(joints) != lengths[segment] or len(kp) != len(joints) or len(k) != len(joints):
                raise ValueError(f'Frame count mismatch: {base}')
            items[color] = (joints, kp, k, pred['smpl_params_incam'])
        joints, kp, k, params = items['white']
        mask = select_support(joints, kp)
        selected = joints[:, FOOT_JOINTS][mask]
        if len(selected) < 20:
            row = {'segment_id': segment, 'support_samples': len(selected), 'accepted': False,
                   'reason': 'insufficient single-foot support candidates'}
            report['segments'].append(row)
            continue
        heights = (selected - origin) @ up
        stride = np.arange(0, len(joints), 3)
        j_small, kp_small, k_small = joints[stride], kp[stride], k[stride]
        # 2D is dominant; floor target and 3D magnitude are soft penalties.
        # Bound the correction to 6 cm per camera axis. Do not extrapolate 10 cm.
        def residual(x):
            img = projected_residual(x, j_small, kp_small, k_small)
            ground = (heights + x @ up) * 350.
            regularizer = x * (10. / .03)
            return np.r_[img, ground, regularizer]
        result = least_squares(residual, np.zeros(3), bounds=(-.06, .06),
                               loss='soft_l1', f_scale=8., max_nfev=80)
        x = result.x
        trial_shift[segment] = x
        before = finite_quantiles(reprojection(joints, kp, k))
        after = finite_quantiles(reprojection(joints + x, kp, k))
        ground_before = finite_quantiles(np.abs(heights))
        ground_after = finite_quantiles(np.abs(heights + x @ up))
        # Preserve nonselected motion if geometry vs observation conflicts.
        # A small improvement is insufficient when feet remain far from floor.
        # These are proxy-joint screening limits, not a proof of mesh contact.
        okay = bool(result.success and after[0] <= before[0] + 3.
                    and after[1] <= before[1] + 5.
                    and ground_after[0] <= ground_before[0] - .01
                    and ground_after[0] <= .05 and ground_after[1] <= .08)
        if okay:
            accepted_shift[segment] = x
        report['segments'].append({'segment_id': segment, 'support_samples': len(selected),
                                   'support_fraction_of_frames': len(selected) / len(joints),
                                   'trial_shift_camera_xyz_m': x.tolist(),
                                   'trial_vertical_component_m': float(x @ up),
                                   'support_foot_height_before_p05_p50_p95_m':
                                   np.quantile(heights, [.05, .5, .95]).tolist(),
                                   'support_abs_height_before_median_p95_m': ground_before,
                                   'support_abs_height_trial_median_p95_m': ground_after,
                                   'reprojection_before_median_p95_px': before,
                                   'reprojection_trial_median_p95_px': after,
                                   'accepted': okay,
                                   'screening_limits': {'support_abs_height_median_m': .05,
                                                        'support_abs_height_p95_m': .08,
                                                        'reprojection_median_increase_px': 3.,
                                                        'reprojection_p95_increase_px': 5.},
                                   'reason': 'numeric gate passed; visual review required' if okay else
                                   'numeric gate failed; original motion retained'})
        for color, (j, _, _, param) in items.items():
            prefix = f'{color}_segment{segment}'
            exported[f'{prefix}_transl_incam'] = param['transl'].numpy().astype(np.float32)
            exported[f'{prefix}_global_orient_incam'] = param['global_orient'].numpy().astype(np.float32)
            exported[f'{prefix}_body_pose_incam'] = param['body_pose'].numpy().astype(np.float32)
            exported[f'{prefix}_betas_incam'] = param['betas'].numpy().astype(np.float32)
            exported[f'{prefix}_joints_incam'] = j.astype(np.float32)
    exported.update({'T_world_from_camera': prior['T_world_from_camera'],
                     'frame': prior['frame'], 'scene_cut': prior['scene_cut'],
                     'segment_id': prior['segment_id'],
                     'white_trial_shift_camera_xyz': trial_shift,
                     'white_applied_shift_camera_xyz': accepted_shift})
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / 'shared_ground_v2.npz', **exported)
    (dest / 'shared_ground_v2_diagnostics.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    for row in report['segments']:
        print('segment', row['segment_id'], 'support', row['support_samples'],
              'accepted', row['accepted'], row['reason'])
        if 'reprojection_before_median_p95_px' in row:
            print('  |height| median/p95 (m)', row['support_abs_height_before_median_p95_m'],
                  '->', row['support_abs_height_trial_median_p95_m'])
            print('  reprojection median/p95 (px)', row['reprojection_before_median_p95_px'],
                  '->', row['reprojection_trial_median_p95_px'])
    print('Saved', dest)


if __name__ == '__main__':
    main()
