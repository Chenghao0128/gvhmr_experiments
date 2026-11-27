"""013 v05: screen planar root-smoothing candidates for shot 0.

Run from GVHMR root with v04 candidate_v06 as source. World Y is preserved.
Screens are experimental tolerances, not independently validated quality labels.
"""
import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import spsolve

from optimize_013_shared_ground_v1 import load, model_joints, reprojection
from audit_013_interaction_v01 import wrist_interaction


def smooth(values, strength):
    n = len(values)
    second_difference = sparse.diags(
        [np.ones(n-2), -2*np.ones(n-2), np.ones(n-2)], [0, 1, 2], shape=(n-2, n))
    system = sparse.eye(n, format='csc') + strength * (second_difference.T @ second_difference)
    return spsolve(system.tocsc(), values)


def summary(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        raise ValueError('Metric contains no finite observations')
    return [float(v) for v in np.quantile(values, [.5, .95, 1.])]


def motion_stats(points):
    return {
        'step_m': summary(np.linalg.norm(np.diff(points, axis=0), axis=-1)),
        'acceleration_mps2': summary(np.linalg.norm(np.diff(points, n=2, axis=0), axis=-1)*900),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', required=True, type=Path)
    p.add_argument('--ground', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--max-shift-m', type=float, default=.06)
    args = p.parse_args()
    source, dest = args.source_root.resolve(), args.output_dir.resolve()
    if dest.exists() or dest == source or source in dest.parents or dest in source.parents:
        raise ValueError('Choose a fresh output directory outside source')
    if not 0 < args.max_shift_m <= .15:
        raise ValueError('max-shift-m must lie in (0, .15]')
    q = np.load(args.ground, allow_pickle=False)
    transform = np.asarray(q['T_world_from_camera'][0], dtype=float)
    if not np.isfinite(transform).all() or not np.allclose(
            transform[:3, :3] @ transform[:3, :3].T, np.eye(3), atol=1e-4):
        raise ValueError('Invalid shot 0 ground transform')
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx('supermotion').cuda().eval()
    actors = {}
    # In part1, B=black and A=white.
    for color, label in [('black', 'B'), ('white', 'A')]:
        folder = source / 'part1_v04' / f'person_{label}/input_30fps'
        pred = load(folder / 'hmr4d_results.pt')
        kp = load(folder / 'preprocess/vitpose.pt').numpy()
        joints = model_joints(body, pred['smpl_params_incam'])
        k = pred['K_fullimg'].numpy()
        if not len(joints) == len(kp) == len(k) == int(np.sum(q['segment_id'] == 0)):
            raise ValueError('Frame counts do not match shot 0')
        world = joints @ transform[:3, :3].T + transform[:3, 3]
        actors[color] = dict(label=label, pred=pred, kp=kp, joints=joints, k=k,
                             world=world, pelvis=world[:, 0])
    n = len(actors['black']['pelvis'])
    center = (actors['black']['pelvis'] + actors['white']['pelvis']) / 2
    relative = actors['white']['pelvis'] - actors['black']['pelvis']
    baseline_contact = np.stack([
        wrist_interaction(actors['black']['world'], actors['white']['world'])[0],
        wrist_interaction(actors['white']['world'], actors['black']['world'])[0]], axis=1)
    baseline = {color: dict(motion_stats(a['pelvis']),
                            reprojection_px=summary(reprojection(a['joints'], a['kp'], a['k'])))
                for color, a in actors.items()}
    # Fade each correction to exactly zero at both segment endpoints.
    fade = np.minimum(1., np.minimum(np.arange(n), np.arange(n)[::-1]) / 10.)
    trials, eligible = [], []
    for strength in (1., 4., 16., 64.):
        for relative_strength in (0., strength*.25):
            center_delta = (smooth(center[:, [0, 2]], strength) - center[:, [0, 2]]) * fade[:, None]
            relative_delta = ((smooth(relative[:, [0, 2]], relative_strength)
                               - relative[:, [0, 2]]) * fade[:, None]
                              if relative_strength else np.zeros_like(center_delta))
            corrections = {}
            measurements = {}
            checks = []
            for color, sign in [('black', -1.), ('white', 1.)]:
                world_delta = np.zeros((n, 3))
                world_delta[:, [0, 2]] = center_delta + sign*relative_delta/2
                camera_delta = world_delta @ transform[:3, :3]
                a = actors[color]
                moved = a['joints'] + camera_delta[:, None]
                reproj = summary(reprojection(moved, a['kp'], a['k']))
                metrics = motion_stats(a['pelvis'] + world_delta)
                metrics['reprojection_px'] = reproj
                metrics['max_shift_m'] = float(np.linalg.norm(camera_delta, axis=-1).max())
                metrics['max_world_y_change_m'] = float(np.max(np.abs(world_delta[:, 1])))
                b = baseline[color]
                checks.extend([
                    metrics['max_shift_m'] <= args.max_shift_m,
                    reproj[0] <= b['reprojection_px'][0] + 1.,
                    reproj[1] <= b['reprojection_px'][1] + 3.,
                    metrics['acceleration_mps2'][1] <= b['acceleration_mps2'][1]*.9,
                ])
                measurements[color] = metrics
                corrections[color] = (world_delta, camera_delta)
            moved_black = actors['black']['world'] + corrections['black'][0][:, None]
            moved_white = actors['white']['world'] + corrections['white'][0][:, None]
            contact = np.stack([wrist_interaction(moved_black, moved_white)[0],
                                wrist_interaction(moved_white, moved_black)[0]], axis=1)
            contact_change = float(np.quantile(np.abs(contact-baseline_contact), .95))
            distance_change = float(np.max(np.abs(
                np.linalg.norm(moved_white[:, 0]-moved_black[:, 0], axis=1)
                - np.linalg.norm(relative, axis=1))))
            checks.extend([contact_change <= .02, distance_change <= .03])
            row = dict(strength=strength, relative_strength=relative_strength,
                       people=measurements, contact_distance_change_p95_m=contact_change,
                       pelvis_distance_change_max_m=distance_change, passed=bool(all(checks)))
            trials.append(row)
            if row['passed']:
                score = sum(v['acceleration_mps2'][1] for v in measurements.values())
                eligible.append((score, row, corrections))
    chosen = min(eligible, key=lambda item: item[0]) if eligible else None
    corrections = chosen[2] if chosen else {
        color: (np.zeros((n, 3)), np.zeros((n, 3))) for color in actors}
    report = dict(iteration='013_v05', source=str(source),
                  experimental_gate='each actor acceleration P95 improves >=10%; body reprojection median/P95 increases <=1/3px; shift <=configured bound; contact-distance P95 change <=2cm; pelvis-distance max change <=3cm',
                  baseline=baseline, trials=trials, selected=chosen[1] if chosen else None,
                  candidate_applied=chosen is not None, visual_review_pending=True,
                  scope='shot 0 root translation in world XZ only',
                  known_limits='Body reprojection uses per-frame joint medians. Collision and support-foot horizontal slip must be audited after smoothing.',
                  scene_cut_frame=n)
    dest.mkdir(parents=True)
    for part in (1, 2):
        shutil.copytree(source / f'part{part}_v04', dest / f'part{part}_v05',
                        ignore=shutil.ignore_patterns('*.mp4', '*.npz', 'global_display_alignment.json'))
        shutil.copy2(source / f'part{part}_v04/input_30fps.mp4', dest / f'part{part}_v05/input_30fps.mp4')
    for color, a in actors.items():
        updated = copy.deepcopy(a['pred'])
        original = updated['smpl_params_incam']['transl']
        updated['smpl_params_incam']['transl'] = original + torch.from_numpy(
            corrections[color][1]).to(dtype=original.dtype)
        torch.save(updated, dest / f"part1_v05/person_{a['label']}/input_30fps/hmr4d_results.pt")
    np.savez_compressed(dest / '013_v05_root_corrections.npz',
                        black_camera_xyz=corrections['black'][1],
                        white_camera_xyz=corrections['white'][1],
                        T_world_from_camera=q['T_world_from_camera'])
    (dest / '013_v05_stability_report.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    for part in (1, 2):
        (dest / f'part{part}_v05/013_v05_iteration.json').write_text(json.dumps({
            'iteration': '013_v05', 'source': str(source / f'part{part}_v04'),
            'source_global_parameters_stale': True, 'render_from': 'smpl_params_incam',
            'visual_review_pending': True}, indent=2), encoding='utf-8')
    print('Saved', dest)
    print('Eligible trials', len(eligible), '/', len(trials))
    if chosen:
        for color in actors:
            print(color, 'before', baseline[color], 'after', chosen[1]['people'][color])
        print('Selected strengths', chosen[1]['strength'], chosen[1]['relative_strength'])
    else:
        print('No trial passed; source motion retained. Inspect per-trial metrics in report.')


if __name__ == '__main__':
    main()
