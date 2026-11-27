"""Paired root candidates from evaluation caches; isolated camera-space output.

Run from GVHMR root. No GPU or body-model evaluation required. Output is a
review candidate, never an automatic world-motion or delivery acceptance.
"""
import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch


def stat(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    return {'n': int(x.size), 'median': float(np.median(x)),
            'p95': float(np.quantile(x, .95)), 'max': float(x.max())} if x.size else {'n': 0}


def wrist_distances(owner, other):
    """Each wrist to the other person's four arm bone segments (metres)."""
    p = owner[:, [20, 21], None, :]
    a = other[:, [16, 18, 17, 19]][:, None]
    b = other[:, [18, 20, 19, 21]][:, None]
    ab = b-a
    u = np.clip(np.sum((p-a)*ab, -1)/np.maximum(np.sum(ab*ab, -1), 1e-12), 0, 1)
    return np.linalg.norm(p-(a+u[..., None]*ab), axis=-1).min(-1)


def pair_metrics(q, deltas):
    j = {p: q[f'{p}_joints_camera']+deltas[p][:, None] for p in 'AB'}
    base = {p: q[f'{p}_joints_camera'] for p in 'AB'}
    n = len(j['A'])
    cuts = np.asarray(q['cut_candidate'], bool)
    edge = ~cuts[1:]
    acceleration_valid = edge[:-1] & edge[1:]
    pelvis_before = np.linalg.norm(base['A'][:, 0]-base['B'][:, 0], axis=-1)
    pelvis_after = np.linalg.norm(j['A'][:, 0]-j['B'][:, 0], axis=-1)
    out = {'pelvis_distance_change_m': stat(np.abs(pelvis_after-pelvis_before)),
           'people': {}}
    wrist_change = np.concatenate([
        np.abs(wrist_distances(j[p], j[o])-wrist_distances(base[p], base[o])).ravel()
        for p, o in [('A', 'B'), ('B', 'A')]])
    out['wrist_arm_distance_change_m'] = stat(wrist_change)
    passed = (out['pelvis_distance_change_m'].get('max', 1) <= .03
              and out['wrist_arm_distance_change_m'].get('p95', 1) <= .02)
    for p in 'AB':
        feet = q[f'{p}_mesh_feet_camera']
        support = q[f'{p}_support_candidate'].astype(bool)
        valid = support[1:] & support[:-1] & edge[:, None]
        before = stat(np.linalg.norm(np.diff(feet, axis=0), axis=-1)[valid])
        after = stat(np.linalg.norm(np.diff(feet+deltas[p][:, None], axis=0), axis=-1)[valid])
        slip_pass = (after['p95'] <= max(before['p95']*1.2, before['p95']+.005)
                     if before['n'] else None)
        if slip_pass is False:
            passed = False
        acc0 = stat(np.linalg.norm(np.diff(base[p][:, 0], n=2, axis=0), axis=-1)[acceleration_valid]*900)
        acc1 = stat(np.linalg.norm(np.diff(j[p][:, 0], n=2, axis=0), axis=-1)[acceleration_valid]*900)
        out['people'][p] = {'acceleration_before_mps2': acc0, 'acceleration_after_mps2': acc1,
                            'support_3d_step_before_m': before, 'support_3d_step_after_m': after,
                            'support_step_gate': slip_pass,
                            'max_camera_translation_change_m': float(np.linalg.norm(deltas[p], axis=-1).max())}
    out['pair_numeric_gate'] = bool(passed)
    out['unverified'] = ['true_ground', 'world_horizontal_foot_slip', 'mesh_penetration',
                         'true_contact', 'camera_motion', 'visual_quality']
    return out


def process(item, cache_root, output, include_moving):
    result = {'job_id': item['job_id'], 'source_job': item.get('job'),
              'status': 'blocked', 'camera_setting': item.get('camera_setting')}
    if item.get('status') != 'done':
        result['reason'] = 'evaluation_not_done'
        return result
    if 'identity_and_observation_repair_first' in item.get('measured_routes', []):
        result['reason'] = 'identity_and_observation_repair_first'
        return result
    if item.get('camera_setting') != 'static' and not include_moving:
        result['reason'] = 'moving_camera_validation_required; use --include-moving-candidates for review only'
        return result
    fingerprints = item.get('source_fingerprint', [])
    if len(fingerprints) != 5:
        raise ValueError('Expected video and two prediction/ViTPose source fingerprints')
    for filename, size, mtime in fingerprints:
        st = Path(filename).stat()
        if st.st_size != size or st.st_mtime_ns != mtime:
            raise ValueError(f'Stale evaluation: {filename}')
    with np.load(cache_root/item['job_id']/'diagnostic_arrays.npz', allow_pickle=False) as z:
        q = {k: z[k] for k in z.files}
    n = item['frames']
    if len(q['frame']) != n or not item.get('same_intrinsics'):
        raise ValueError('Frame/intrinsics mismatch')
    choices = {}
    for p in 'AB':
        choices[p] = [0]+[int(t['strength']) for t in item['people'][p]['smoothing_trials']
                          if t['projection_motion_screen_pass']]
    trials = []
    best = None
    for a, b in itertools.product(choices['A'], choices['B']):
        if a == b == 0:
            continue
        delta = {p: q[f'{p}_root_delta_strength_{s}'].astype(np.float64) if s else np.zeros((n, 3))
                 for p, s in zip('AB', (a, b))}
        if any(d.shape != (n, 3) or not np.isfinite(d).all() for d in delta.values()):
            raise ValueError('Invalid cached root correction')
        metrics = pair_metrics(q, delta)
        score = sum(metrics['people'][p]['acceleration_after_mps2'].get('p95', 1e9)/
                    max(metrics['people'][p]['acceleration_before_mps2'].get('p95', 0), 1e-8) for p in 'AB')
        trials.append({'strengths': {'A': a, 'B': b}, 'score': score, **metrics})
        if metrics['pair_numeric_gate'] and (best is None or score < best[0]):
            best = (score, (a, b), delta, metrics)
    result['trials'] = trials
    if best is None:
        result.update(status='rejected', reason='no_joint_candidate_passed')
        return result
    _, strengths, deltas, metrics = best
    folder = output/item['job_id']
    folder.mkdir()
    for p, strength in zip('AB', strengths):
        path = Path(item['job'])/f'person_{p}/input_30fps/hmr4d_results.pt'
        pred = torch.load(path, map_location='cpu', weights_only=False)
        params = {k: v.clone() for k, v in pred['smpl_params_incam'].items()}
        if params['transl'].shape != (n, 3):
            raise ValueError('Translation shape mismatch')
        original = params['transl'].clone()
        params['transl'] += torch.as_tensor(deltas[p], dtype=params['transl'].dtype)
        assert torch.allclose(params['transl']-original,
                              torch.as_tensor(deltas[p], dtype=original.dtype), atol=1e-6)
        torch.save({'smpl_params_incam': params, 'K_fullimg': pred['K_fullimg'],
                    'metadata': {'schema': 'baseline13_root_candidate_v01', 'source': str(path),
                                 'strength': strength, 'coordinate_system': 'camera',
                                 'global_parameters_intentionally_absent': True,
                                 'review_required': True}}, folder/f'person_{p}_camera_candidate.pt')
    np.savez_compressed(folder/'root_corrections.npz', frame=q['frame'],
                        scene_cut_candidate=q['cut_candidate'],
                        A_translation_delta_camera_m=deltas['A'], B_translation_delta_camera_m=deltas['B'])
    result.update(status='camera_candidate_ready_review_required',
                  strengths=dict(zip('AB', strengths)), selected_metrics=metrics,
                  reason='paired_numeric_checks_passed; no delivery/world acceptance')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--include-moving-candidates', action='store_true')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cohort = json.loads((args.evaluation_root/'cohort_report.json').read_text(encoding='utf-8'))
    rows = []
    for item in cohort['items']:
        try:
            row = process(item, args.evaluation_root, args.output_dir, args.include_moving_candidates)
        except Exception as exc:
            row = {'job_id': item['job_id'], 'status': 'error', 'reason': f'{type(exc).__name__}: {exc}'}
        rows.append(row)
        print(row['job_id'], row['status'], row.get('strengths', ''), row.get('reason', ''), flush=True)
        (args.output_dir/'batch_repair_report.json').write_text(json.dumps({
            'schema': 'baseline13_paired_root_repair_v01', 'items': rows,
            'status_counts': dict(Counter(r['status'] for r in rows)),
            'thresholds': {'max_pelvis_distance_change_m': .03, 'p95_wrist_arm_distance_change_m': .02,
                           'support_step_p95_limit': 'max(before*1.2,before+0.005m)'},
            'note': 'Experimental numerical gates. Fixed baseline support masks; no ground or collision certification.'
        }, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print('Saved', args.output_dir.resolve(), dict(Counter(r['status'] for r in rows)))
    if any(r['status'] == 'error' for r in rows):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
