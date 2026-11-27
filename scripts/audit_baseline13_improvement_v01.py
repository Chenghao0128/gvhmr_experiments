"""Audit paired root candidates against frozen evaluation caches (CPU only).

Produces per-job JSON/NPZ and cohort CSV. All geometry is camera-space unless
explicitly labelled relative to a fixed, model-fitted plane. No ground truth.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from apply_baseline13_root_candidates_v01 import wrist_distances

BODY = np.array([16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])


def stats(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not values.size:
        return {'n': 0}
    return {'n': int(values.size), 'median': float(np.median(values)),
            'p95': float(np.quantile(values, .95)), 'max': float(values.max()),
            'mean': float(values.mean())}


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def errors(joints, keypoints, intrinsics):
    xyz = joints[:, BODY]
    z = xyz[..., 2]
    pixel = np.stack((intrinsics[:, 0, 0, None]*xyz[..., 0]/np.maximum(z, .05)
                      + intrinsics[:, 0, 2, None],
                      intrinsics[:, 1, 1, None]*xyz[..., 1]/np.maximum(z, .05)
                      + intrinsics[:, 1, 2, None]), axis=-1)
    result = np.linalg.norm(pixel-keypoints[:, 5:17, :2], axis=-1)
    result[(keypoints[:, 5:17, 2] < .5) | (z <= .05)] = np.nan
    return result


def angle(vectors):
    norms = np.linalg.norm(vectors, axis=-1)
    angles = np.arctan2(vectors[:, 2], vectors[:, 0])
    angles[norms < 1e-8] = np.nan
    return angles


def angle_steps(angles, valid):
    return np.rad2deg(np.abs(np.angle(np.exp(1j*np.diff(angles)))))[valid]


def audit(item, evaluation, candidates, output):
    key = item['job_id']
    folder = output/key
    folder.mkdir()
    if item['status'] != 'camera_candidate_ready_review_required':
        return {'job_id': key, 'status': item['status'], 'reason': item.get('reason')}, []
    evidence = json.loads((evaluation/key/'report.json').read_text(encoding='utf-8'))
    for filename, size, mtime in evidence['source_fingerprint']:
        st = Path(filename).stat()
        if (st.st_size, st.st_mtime_ns) != (size, mtime):
            raise ValueError('Source changed since evaluation: '+filename)
    with np.load(evaluation/key/'diagnostic_arrays.npz', allow_pickle=False) as cache:
        q = {name: cache[name] for name in cache.files}
    with np.load(candidates/key/'root_corrections.npz', allow_pickle=False) as cache:
        deltas = {p: cache[f'{p}_translation_delta_camera_m'] for p in 'AB'}
    cuts = q['cut_candidate'].astype(bool)
    edge = ~cuts[1:]
    acc_valid = edge[:-1] & edge[1:]
    report = {'job_id': key, 'status': 'audited', 'camera_setting': evidence['camera_setting'],
              'frames': len(cuts), 'cut_candidates': np.flatnonzero(cuts).tolist(),
              'metrics': {}, 'unchanged_parameter_checks': {},
              'observation_quality': {}, 'ground_status': 'unverified',
              'unavailable': {'mesh_penetration': 'Cached joints and foot points cannot measure full-mesh penetration.',
                              'true_contact': 'No contact ground truth.',
                              'identity_repair': 'No identity reassignment applied.',
                              'shared_world': 'Camera-space candidates; no calibrated common world exported.'}}
    arrays = {'frame': q['frame'], 'cut_candidate': cuts}
    rows = []

    def record(name, before, after, unit):
        a, b = np.asarray(before), np.asarray(after)
        if a.shape != b.shape:
            raise ValueError('Metric shape mismatch: '+name)
        valid = np.isfinite(a) & np.isfinite(b)
        a, b = a[valid], b[valid]
        sa, sb = stats(a), stats(b)
        metric = {'unit': unit, 'before': sa, 'after': sb}
        if sa['n']:
            metric['p95_change'] = sb['p95']-sa['p95']
            metric['p95_reduction_percent'] = (100*(sa['p95']-sb['p95'])/sa['p95']
                                               if abs(sa['p95']) > 1e-12 else None)
        report['metrics'][name] = metric
        arrays[name+'_before'] = np.asarray(before)
        arrays[name+'_after'] = np.asarray(after)
        rows.append({'job_id': key, 'metric': name, 'unit': unit,
                     'samples': sa['n'], 'before_median': sa.get('median'),
                     'after_median': sb.get('median'), 'before_p95': sa.get('p95'),
                     'after_p95': sb.get('p95'), 'before_max': sa.get('max'),
                     'after_max': sb.get('max'), 'p95_change': metric.get('p95_change'),
                     'p95_reduction_percent': metric.get('p95_reduction_percent')})

    joints = {p: q[f'{p}_joints_camera'].astype(float) for p in 'AB'}
    updated = {p: joints[p]+deltas[p][:, None] for p in 'AB'}
    for p in 'AB':
        original = load(Path(evidence['job'])/f'person_{p}/input_30fps/hmr4d_results.pt')['smpl_params_incam']
        current = load(candidates/key/f'person_{p}_camera_candidate.pt')['smpl_params_incam']
        checks = {name: bool(torch.equal(original[name], current[name]))
                  for name in original if name != 'transl'}
        report['unchanged_parameter_checks'][p] = checks
        if not all(checks.values()):
            raise ValueError('Pose changed; cached translation-only audit is invalid')
        actual = (current['transl']-original['transl']).numpy()
        if not np.allclose(actual, deltas[p], atol=2e-6):
            raise ValueError('Export/cached correction mismatch')
        kp = q[f'{p}_vitpose']
        e0 = errors(joints[p], kp, q[f'{p}_K_fullimg'])
        e1 = errors(updated[p], kp, q[f'{p}_K_fullimg'])
        for label, columns in [('body', list(range(12))), ('ankle', [10, 11]),
                               ('wrist', [4, 5]), ('shoulder', [0, 1])]:
            record(f'{p}_{label}_reprojection_px', e0[:, columns], e1[:, columns], 'px')
        for label, columns in [('arms', list(range(5, 11))), ('torso', [5, 6, 11, 12]),
                               ('ankle', [15, 16]), ('wrist', [9, 10])]:
            report['observation_quality'][p+'_'+label+'_score'] = stats(kp[:, columns, 2])
        report['observation_quality'][p+'_box_source_counts'] = evidence['people'][p]['box_source_counts']
        for label, difference, mask, factor, unit in [
            ('root_step', 1, edge, 100., 'cm/frame'),
            ('root_acceleration', 2, acc_valid, 900., 'm/s2')]:
            record(p+'_'+label, np.linalg.norm(np.diff(joints[p][:, 0], n=difference, axis=0), axis=-1)[mask]*factor,
                   np.linalg.norm(np.diff(updated[p][:, 0], n=difference, axis=0), axis=-1)[mask]*factor, unit)
        shoulder0 = joints[p][:, 17]-joints[p][:, 16]
        shoulder1 = updated[p][:, 17]-updated[p][:, 16]
        record(p+'_shoulder_line_camera_yaw_step', angle_steps(angle(shoulder0), edge),
               angle_steps(angle(shoulder1), edge), 'deg/frame')
        feet = q[f'{p}_mesh_feet_camera']
        support = q[f'{p}_support_candidate'].astype(bool)
        valid = support[1:] & support[:-1] & edge[:, None]
        record(p+'_support_3d_foot_step', np.linalg.norm(np.diff(feet, axis=0), axis=-1)[valid]*100,
               np.linalg.norm(np.diff(feet+deltas[p][:, None], axis=0), axis=-1)[valid]*100, 'cm/frame')

    for name, v0, v1 in [
        ('pair_center', (joints['A'][:, 0]+joints['B'][:, 0])/2, (updated['A'][:, 0]+updated['B'][:, 0])/2),
        ('pair_relative', joints['A'][:, 0]-joints['B'][:, 0], updated['A'][:, 0]-updated['B'][:, 0])]:
        record(name+'_acceleration', np.linalg.norm(np.diff(v0, n=2, axis=0), axis=-1)[acc_valid]*900,
               np.linalg.norm(np.diff(v1, n=2, axis=0), axis=-1)[acc_valid]*900, 'm/s2')
    d0 = np.linalg.norm(joints['A'][:, 0]-joints['B'][:, 0], axis=-1)
    d1 = np.linalg.norm(updated['A'][:, 0]-updated['B'][:, 0], axis=-1)
    record('pelvis_distance', d0, d1, 'm')
    record('pelvis_distance_speed', np.abs(np.diff(d0))[edge]*30, np.abs(np.diff(d1))[edge]*30, 'm/s')
    for p, other in [('A', 'B'), ('B', 'A')]:
        record(p+'_wrist_to_other_arm', wrist_distances(joints[p], joints[other]),
               wrist_distances(updated[p], updated[other]), 'm')

    # Reuse the same baseline plane and support mask for each before/after pair.
    # Rejected planes remain diagnostics and cannot certify actual clearance.
    for fit in evidence.get('ground_comparison', {}).get('foot_mesh', []):
        coeff = fit.get('plane_y_equals_a_x_plus_b_z_plus_c')
        if coeff is None:
            continue
        anchor = fit['anchor']
        normal = np.array([coeff[0], -1., coeff[1]])
        normal /= np.linalg.norm(normal)
        report.setdefault('plane_diagnostics', {})[anchor] = fit
        for p in 'AB':
            feet = q[f'{p}_mesh_feet_camera']
            support = q[f'{p}_support_candidate'].astype(bool)
            h0 = (feet@normal-coeff[2]*normal[1])[support]
            h1 = ((feet+deltas[p][:, None])@normal-coeff[2]*normal[1])[support]
            prefix = f'plane_{anchor}_diagnostic_{p}'
            record(prefix+'_absolute_height', np.abs(h0)*100, np.abs(h1)*100, 'cm')
            for cm in [2, 3, 5]:
                for label, test in [('clearance', lambda h: h > cm/100),
                                    ('penetration', lambda h: h < -cm/100)]:
                    report['metrics'][prefix+f'_{label}_over_{cm}cm_percent'] = {
                        'unit': 'percent', 'before': float(test(h0).mean()*100) if h0.size else None,
                        'after': float(test(h1).mean()*100) if h1.size else None,
                        'samples': int(h0.size), 'plane_status': fit['status']}
    np.savez_compressed(folder/'audit_arrays.npz', **arrays)
    (folder/'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return report, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-root', type=Path, required=True)
    parser.add_argument('--candidate-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cohort = json.loads((args.candidate_root/'batch_repair_report.json').read_text(encoding='utf-8'))
    reports, rows = [], []
    for item in cohort['items']:
        try:
            report, metrics = audit(item, args.evaluation_root, args.candidate_root, args.output_dir)
            rows.extend(metrics)
        except Exception as exc:
            report = {'job_id': item['job_id'], 'status': 'error', 'reason': f'{type(exc).__name__}: {exc}'}
        reports.append(report)
        print('\n'+report['job_id'], report['status'], flush=True)
        for name, metric in report.get('metrics', {}).items():
            if 'root_acceleration' in name or 'body_reprojection' in name or 'support_3d' in name:
                a, b = metric['before'], metric['after']
                print(name, 'P95', a.get('p95'), '->', b.get('p95'), metric['unit'], flush=True)
    (args.output_dir/'cohort_audit.json').write_text(json.dumps({
        'schema': 'baseline13_improvement_audit_v01', 'fps': 30, 'items': reports,
        'notes': ['All audited candidates change translation only.',
                  'Fixed cut masks exclude cross-cut derivatives.',
                  'Foot support masks are baseline estimates, not contact ground truth.',
                  'Camera-space shoulder yaw is not world-facing direction.',
                  'Ground diagnostics retain rejected fits explicitly.']},
        ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    if rows:
        with (args.output_dir/'metric_comparison.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print('\nSaved', args.output_dir.resolve())
    if any(r['status'] == 'error' for r in reports):
        raise SystemExit(2)


if __name__ == '__main__':
    main()
