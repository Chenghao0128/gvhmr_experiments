"""013 isolated mesh-foot floor experiment; source jobs are never modified.

Per edited shot, fit a black-person floor from stable SMPL foot mesh points,
then try a bounded white-person incam translation with 2D projection constraints.
The ground remains model inferred; visual validation is mandatory.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

from optimize_013_shared_ground_v1 import (
    ANKLES_2D, FOOT_JOINTS, align_up, fit_plane, load, reprojection,
)
from optimize_013_shared_ground_v2 import finite_quantiles, projected_residual


def mesh_feet_and_joints(body, mapper, params):
    n = len(params['transl'])
    feet = np.full((n, 2, 3), np.nan, np.float32)
    joints = np.empty((n, 22, 3), np.float32)
    with torch.no_grad():
        for start in range(0, n, 16):
            end = min(n, start + 16)
            out = body(**{k: v[start:end].cuda() for k, v in params.items()})
            verts = torch.stack([torch.matmul(mapper, v) for v in out.vertices])
            joints[start:end] = out.joints[:, :22].cpu().numpy()
            for local in range(end - start):
                anchors = out.joints[local, [7, 10, 8, 11]]
                dist = torch.linalg.vector_norm(verts[local, :, None] - anchors[None], dim=-1)
                left = dist[:, :2].min(dim=1).values
                right = dist[:, 2:].min(dim=1).values
                for foot, near in enumerate(((left < .25) & (left < right),
                                             (right < .25) & (right <= left))):
                    if bool(near.any()):
                        region = verts[local][near]
                        # Camera +Y points down: mesh point with maximal Y.
                        feet[start + local, foot] = region[region[:, 1].argmax()].cpu().numpy()
    return feet, joints


def support_mask(feet, kp):
    ankle = kp[:, ANKLES_2D]
    mask = np.zeros((len(feet), 2), bool)
    d3 = np.linalg.norm(np.diff(feet, axis=0), axis=-1)
    d2 = np.linalg.norm(np.diff(ankle[:, :, :2], axis=0), axis=-1)
    mask[1:] = ((ankle[1:, :, 2] >= .75) & (ankle[:-1, :, 2] >= .75)
                & (d3 < .04) & (d2 < 3.) & np.isfinite(feet[1:]).all(-1))
    # At most one support foot: prefer the lower observed ankle in the image.
    scores = np.where(mask, ankle[:, :, 1], -np.inf)
    result = np.zeros_like(mask)
    frames = np.flatnonzero(mask.any(axis=1))
    result[frames, np.argmax(scores[frames], axis=1)] = True
    return result


def concise(values):
    values = np.asarray(values, np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return [float(v) for v in np.quantile(values, [.05, .5, .95])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part1', type=Path, required=True)
    parser.add_argument('--part2', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    jobs = [args.part1.resolve(), args.part2.resolve()]
    dest = args.output_dir.resolve()
    if any(dest == j or j in dest.parents for j in jobs):
        raise ValueError('Output must be outside source job')
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx('supermotion').cuda().eval()
    mapper = load(Path('hmr4d/utils/body_model/smplx2smpl_sparse.pt')).cuda()
    mapping = [{'black': 'B', 'white': 'A'}, {'black': 'A', 'white': 'B'}]
    report = {'schema': '013_mesh_ground_candidate_v3', 'source_jobs': list(map(str, jobs)),
              'identity_in_source_jobs': mapping, 'fps': 30,
              'camera_axes': 'x right, y down, z forward',
              'world_axes': 'x minimally rotated to ground +Y, y up, z resulting right-handed axis',
              'transform_convention': 'column vectors: X_world = T_world_from_camera[segment] @ [X_camera + person_shift_camera[segment],1]',
              'cross_shot_extrinsics_calibrated': False,
              'floor_source': 'black-person model mesh support points within each static shot',
              'limitations': 'Nearest-anchor foot vertex selection is approximate; predicted mesh contacts are not independently measured physical floor; numeric gate is not visual validation.',
              'segments': []}
    exported = {}
    transforms, shifts, lengths = [], [], []
    for segment, job in enumerate(jobs):
        if json.loads((job / 'manifest.json').read_text(encoding='utf-8'))['signature']['camera'] != 'static':
            raise ValueError(f'Not a static-camera job: {job}')
        data = {}
        for color in ('black', 'white'):
            base = job / f"person_{mapping[segment][color]}" / 'input_30fps'
            pred = load(base / 'hmr4d_results.pt')
            params = pred['smpl_params_incam']
            kp = load(base / 'preprocess/vitpose.pt').numpy()
            k = pred['K_fullimg'].numpy()
            feet, joints = mesh_feet_and_joints(body, mapper, params)
            if len(feet) != len(kp) or len(kp) != len(k):
                raise ValueError(f'Frame count mismatch: {base}')
            mask = support_mask(feet, kp)
            data[color] = (feet, joints, mask, kp, k, params)
            prefix = f'{color}_segment{segment}'
            exported[prefix + '_mesh_foot_camera_xyz'] = feet
            exported[prefix + '_support_mask'] = mask
            exported[prefix + '_joints_camera_xyz'] = joints
            for key in ('transl', 'global_orient', 'body_pose', 'betas'):
                exported[prefix + '_' + key + '_incam'] = params[key].numpy().astype(np.float32)
        n = len(data['black'][0])
        if n != len(data['white'][0]) or not np.allclose(data['black'][4], data['white'][4], atol=1e-5):
            raise ValueError(f'A/B frame or camera mismatch: {job}')
        lengths.append(n)
        black_feet, _, black_mask, _, _, _ = data['black']
        white_feet, white_joints, white_mask, kp, k, _ = data['white']
        anchor = black_feet[black_mask].astype(np.float64)
        target = white_feet[white_mask].astype(np.float64)
        row = {'segment_id': segment, 'frames': n,
               'black_support_samples': len(anchor), 'white_support_samples': len(target),
               'accepted': False}
        t = np.eye(4)
        x = np.zeros(3)
        if len(anchor) >= 30 and len(target) >= 30:
            try:
                coeff, up, black_resid, inliers = fit_plane(anchor, threshold=.035)
                design = np.column_stack((anchor[:, 0], anchor[:, 2], np.ones(len(anchor))))
                # The floor is unstable when support points do not span X/Z.
                condition = float(np.linalg.cond(design))
                tilt = float(np.rad2deg(np.arctan(np.linalg.norm(coeff[:2]))))
                origin_xz = np.median(anchor[:, [0, 2]], axis=0)
                origin = np.array([origin_xz[0], coeff[0] * origin_xz[0]
                                   + coeff[1] * origin_xz[1] + coeff[2], origin_xz[1]])
                rot = align_up(up)
                t[:3, :3], t[:3, 3] = rot, -rot @ origin
                black_height = (anchor - origin) @ up
                white_height = (target - origin) @ up
                row.update({'plane_y_equals_a_x_plus_b_z_plus_c': coeff.tolist(),
                            'plane_tilt_deg': tilt, 'design_condition': condition,
                            'black_inliers': inliers, 'black_height_p05_p50_p95_m': concise(black_height),
                            'white_height_before_p05_p50_p95_m': concise(white_height),
                            'white_joint_minus_mesh_height_p05_p50_p95_m': concise(
                                ((white_joints[:, FOOT_JOINTS][white_mask] - target) @ up))})
                # Retain diagnostic fit but do not optimize against an unstable plane.
                stable = (condition < 1000 and tilt < 20 and inliers >= 30
                          and inliers / len(anchor) >= .55
                          and np.median(np.abs(black_height)) < .035)
                row['plane_usable'] = bool(stable)
                if stable:
                    stride = np.arange(0, n, 3)
                    def objective(translation):
                        img = projected_residual(translation, white_joints[stride], kp[stride], k[stride])
                        floor = (white_height + translation @ up) * 350.
                        return np.r_[img, floor, translation * (10. / .03)]
                    fit = least_squares(objective, np.zeros(3), bounds=(-.06, .06),
                                        loss='soft_l1', f_scale=8., max_nfev=80)
                    x = fit.x
                    h_after = white_height + x @ up
                    before = finite_quantiles(reprojection(white_joints, kp, k))
                    after = finite_quantiles(reprojection(white_joints + x, kp, k))
                    ground_before = finite_quantiles(np.abs(white_height))
                    ground_after = finite_quantiles(np.abs(h_after))
                    accepted = bool(fit.success and ground_after[0] <= .05
                                    and ground_after[1] <= .08
                                    and ground_after[0] <= ground_before[0] - .01
                                    and after[0] <= before[0] + 3.
                                    and after[1] <= before[1] + 5.)
                    row.update({'trial_shift_camera_xyz_m': x.tolist(),
                                'white_height_trial_p05_p50_p95_m': concise(h_after),
                                'white_abs_height_before_median_p95_m': ground_before,
                                'white_abs_height_trial_median_p95_m': ground_after,
                                'white_reprojection_before_median_p95_px': before,
                                'white_reprojection_trial_median_p95_px': after,
                                'accepted': accepted})
                else:
                    row['reason'] = 'Black mesh floor is too uncertain; no correction attempted'
            except (ValueError, np.linalg.LinAlgError) as error:
                row['reason'] = f'Plane fit unavailable: {error}'
        else:
            row['reason'] = 'Too few high-confidence support samples'
        # Applied shift is zero unless the numeric screen passes. An uncertain
        # floor must not silently masquerade as an identity world transform.
        if not row.get('plane_usable', False):
            t[:] = np.nan
        applied = x if row['accepted'] else np.zeros(3)
        row.setdefault('reason', 'Numeric gate passed; inspect video before delivery' if row['accepted']
                       else 'Numeric gate failed; original motion retained')
        transforms.append(t)
        shifts.append(applied)
        report['segments'].append(row)
        if row.get('plane_usable', False):
            origin_from_t = -t[:3, :3].T @ t[:3, 3]
            up_from_t = t[:3, :3].T @ np.array([0., 1., 0.])
            foot_heights = (white_feet - origin_from_t) @ up_from_t
        else:
            foot_heights = np.full((n, 2), np.nan)
        exported[f'white_segment{segment}_mesh_foot_height_before_m'] = foot_heights.astype(np.float32)
    exported['T_world_from_camera'] = np.asarray(transforms, np.float32)
    exported['white_applied_shift_camera_xyz'] = np.asarray(shifts, np.float32)
    exported['black_applied_shift_camera_xyz'] = np.zeros((2, 3), np.float32)
    exported['segment_id'] = np.r_[np.zeros(lengths[0], np.int8), np.ones(lengths[1], np.int8)]
    exported['frame'] = np.arange(sum(lengths), dtype=np.int32)
    exported['scene_cut'] = exported['frame'] == lengths[0]
    report['cut_at'] = lengths[0]
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / 'shared_mesh_ground_v3.npz', **exported)
    (dest / 'shared_mesh_ground_v3_diagnostics.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    for row in report['segments']:
        print('Segment', row['segment_id'], 'support black/white',
              row['black_support_samples'], row['white_support_samples'],
              'plane usable', row.get('plane_usable', False), 'accepted', row['accepted'])
        for key in ('white_joint_minus_mesh_height_p05_p50_p95_m',
                    'white_abs_height_before_median_p95_m',
                    'white_abs_height_trial_median_p95_m',
                    'white_reprojection_before_median_p95_px',
                    'white_reprojection_trial_median_p95_px', 'reason'):
            if key in row:
                print(' ', key, row[key])
    print('Saved', dest)


if __name__ == '__main__':
    main()
