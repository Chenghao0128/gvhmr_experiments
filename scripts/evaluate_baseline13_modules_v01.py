"""Batch evidence collection and bounded root-smoothing trials for baseline13.

Reads existing pilot jobs. Saves diagnostic arrays, per-job reports and CSV.
No motion parameters are overwritten or automatically accepted.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from optimize_013_shared_ground_v1 import load, model_joints, reprojection
from optimize_013_foot_contact_v04 import mesh_feet
from screen_baseline13_shared_ground_v02 import fit_robust


def stats(values):
    v = np.asarray(values)
    v = v[np.isfinite(v)]
    return dict(n=len(v), median=float(np.median(v)), p95=float(np.quantile(v, .95)),
                maximum=float(np.max(v))) if len(v) else dict(n=0)


def windows(mask):
    ids = np.flatnonzero(mask)
    if not len(ids):
        return []
    groups = np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)
    return [[int(g[0]), int(g[-1])+1] for g in groups]


def save(path, value):
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def video_evidence(path, n):
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open {path}')
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    differences, hist_diff = [0.], [0.]
    previous = previous_hist = None
    frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        image = cv2.resize(frame, (96, 54)).astype(np.float32)/255
        hist = cv2.calcHist([frame], [0, 1], None, [16, 16], [0, 256, 0, 256])
        cv2.normalize(hist, hist, norm_type=cv2.NORM_L1)
        if previous is not None:
            differences.append(float(np.mean(np.abs(image-previous))))
            hist_diff.append(float(cv2.compareHist(previous_hist, hist, cv2.HISTCMP_BHATTACHARYYA)))
        previous, previous_hist = image, hist
        frames += 1
    cap.release()
    if frames != n:
        raise ValueError(f'Decoded video frames {frames} != motion frames {n}')
    diff, hist = np.asarray(differences), np.asarray(hist_diff)
    baseline = np.median(diff[1:]) if n > 1 else 0.
    # Only a review hint. All smoothing trials are bounded by these candidates.
    suspect = (diff > max(.12, baseline*8)) & (hist > .25)
    suspect[0] = False
    return size, diff, hist, np.flatnonzero(suspect).tolist()


def support_mask(joints, kp, source, width):
    ankle = kp[:, [15, 16]]
    good = np.zeros((len(kp), 2), bool)
    good[1:] = ((ankle[1:, :, 2] >= .75) & (ankle[:-1, :, 2] >= .75)
                & (np.linalg.norm(np.diff(ankle[..., :2], axis=0), axis=-1) < 3.*width/1280)
                & (np.linalg.norm(np.diff(joints[:, [10, 11]], axis=0), axis=-1) < .02)
                & (source[1:, None] == 'detected') & (source[:-1, None] == 'detected'))
    choice = np.argmax(np.where(good, ankle[..., 1], -np.inf), axis=1)
    frames = np.flatnonzero(good.any(axis=1))
    mask = np.zeros_like(good)
    mask[frames, choice[frames]] = True
    return mask


def plane_test(points, masks, anchor):
    target = 'B' if anchor == 'A' else 'A'
    frames, feet = np.nonzero(masks[anchor])
    # Disjoint time blocks reduce adjacent-frame leakage.
    train = (frames//15) % 2 == 0
    held = ~train
    cross = points[target][masks[target]]
    result = {'anchor': anchor, 'train_n': int(train.sum()), 'heldout_n': int(held.sum()),
              'cross_n': len(cross)}
    if train.sum() < 25 or held.sum() < 15 or len(cross) < 20:
        return dict(result, status='insufficient_support')
    try:
        coeff, condition, inliers = fit_robust(points[anchor][frames[train], feet[train]])
        up = np.array([coeff[0], -1., coeff[1]])
        up /= np.linalg.norm(up)
        def height(x):
            return x @ up - coeff[2]*up[1]
        within = height(points[anchor][frames[held], feet[held]])
        between = height(cross)
        result.update(plane_y_equals_a_x_plus_b_z_plus_c=coeff.tolist(), condition=condition,
                      train_inliers=inliers, tilt_deg=float(np.rad2deg(np.arctan(np.linalg.norm(coeff[:2])))),
                      heldout_abs_m=stats(np.abs(within)), cross_abs_m=stats(np.abs(between)),
                      cross_signed_median_m=float(np.median(between)))
        passed = (result['heldout_abs_m']['p95'] <= .06
                  and result['cross_abs_m']['p95'] <= .10 and abs(np.median(between)) <= .05)
        result['status'] = 'geometric_candidate' if passed else 'cross_person_residual_rejected'
    except (ValueError, np.linalg.LinAlgError) as exc:
        result.update(status='fit_unavailable', reason=str(exc))
    return result


def smooth_segments(values, strength, cuts):
    result = values.copy()
    for start, stop in zip(cuts[:-1], cuts[1:]):
        n = stop-start
        if n < 5:
            continue
        d = sparse.diags([np.ones(n-2), -2*np.ones(n-2), np.ones(n-2)],
                         [0, 1, 2], shape=(n-2, n))
        solution = spsolve((sparse.eye(n)+strength*(d.T@d)).tocsc(), values[start:stop])
        fade = np.minimum(1., np.minimum(np.arange(n), np.arange(n)[::-1])/5.)
        result[start:stop] += (solution-values[start:stop])*fade[:, None]
    return result


def inspect(row, destination, quality_root, body, mapper):
    job = Path(row['selected']['job']).resolve()
    key = row['selected']['job_id']
    quality_path = quality_root/key/'quality/quality.npz'
    quality_inputs = [job/f'person_{person}/input_30fps/{name}' for person in 'AB'
                      for name in ('hmr4d_results.pt', 'preprocess/vitpose.pt', 'preprocess/bbx.pt')]
    stale = quality_path.is_file() and any(
        path.stat().st_mtime_ns > quality_path.stat().st_mtime_ns for path in quality_inputs)
    if not quality_path.is_file() or stale:
        quality_dir = destination/'quality'
        subprocess.run([sys.executable, str(Path(__file__).parent/'export_hhi_quality.py'),
                        '--job', str(job), '--output-dir', str(quality_dir)], check=True)
        quality_path = quality_dir/'quality.npz'
    with np.load(quality_path, allow_pickle=False) as data:
        q = {k: data[k] for k in data.files}
    n = len(q['frame'])
    if n < 5:
        raise ValueError('At least five frames required')
    size, image_diff, histogram_diff, cut_candidates = video_evidence(job/'input_30fps.mp4', n)
    width, height = size
    cuts = [0, *cut_candidates, n]
    arrays = dict(frame=np.arange(n, dtype=np.int32), image_difference=image_diff,
                  histogram_difference=histogram_diff,
                  cut_candidate=np.isin(np.arange(n), cut_candidates))
    cameras, actors, masks, feet, joint_feet = [], {}, {}, {}, {}
    report = dict(job_id=key, job=str(job), status='done', frames=n,
                  camera_setting=row['selected'].get('camera_setting', 'unknown'),
                  image_size_wh=size, cut_candidates=cut_candidates, people={},
                  caveats=['Cut candidates require confirmation; no confirmed-cut source was supplied.',
                           'Foot and contact values use predicted geometry.',
                           'Smoothing trials are diagnostics in camera XYZ; moving-camera world motion is unverified.'])
    for person in 'AB':
        folder = job/f'person_{person}/input_30fps'
        pred = load(folder/'hmr4d_results.pt')
        kp = load(folder/'preprocess/vitpose.pt').numpy()
        params = pred['smpl_params_incam']
        joints = model_joints(body, params)
        mesh, _ = mesh_feet(body, mapper, params)
        k = pred['K_fullimg'].numpy()
        if not len(kp) == len(joints) == len(k) == n:
            raise ValueError(f'Frame mismatch {person}')
        source = q[f'{person}_box_source']
        mask = support_mask(joints, kp, source, width)
        mask &= np.isfinite(mesh).all(axis=-1)
        mask[cut_candidates] = False
        masks[person], feet[person], joint_feet[person] = mask, mesh, joints[:, [10, 11]]
        actors[person] = dict(joints=joints, kp=kp, k=k)
        cameras.append(k)
        step = np.linalg.norm(np.diff(joints[:, 0], axis=0), axis=-1)
        acceleration = np.linalg.norm(np.diff(joints[:, 0], n=2, axis=0), axis=-1)*900
        valid_step = ~np.isin(np.arange(1, n), cut_candidates)
        valid_acc = ~np.isin(np.arange(1, n-1), cut_candidates) & ~np.isin(np.arange(2, n), cut_candidates)
        base_reproj = stats(reprojection(joints, kp, k))
        trials = []
        for strength in (1., 4., 16., 64.):
            smoothed = smooth_segments(joints[:, 0].astype(float), strength, cuts)
            delta = smoothed-joints[:, 0]
            new_reproj = stats(reprojection(joints+delta[:, None], kp, k))
            new_acc = stats((np.linalg.norm(np.diff(smoothed, n=2, axis=0), axis=-1)*900)[valid_acc])
            max_shift = float(np.linalg.norm(delta, axis=-1).max())
            screen = (max_shift <= .06 and new_reproj.get('median', 1e9) <= base_reproj.get('median', -1e9)+1
                      and new_reproj.get('p95', 1e9) <= base_reproj.get('p95', -1e9)+3
                      and new_acc.get('p95', 1e9) <= stats(acceleration[valid_acc]).get('p95', 0)*.9)
            trials.append(dict(strength=strength, acceleration_mps2=new_acc,
                               reprojection_px=new_reproj, max_shift_m=max_shift,
                               projection_motion_screen_pass=bool(screen),
                               acceptance='pending_camera_contact_ground_slip_checks'))
            arrays[f'{person}_root_delta_strength_{int(strength)}'] = delta.astype(np.float32)
        gaps = windows(source != 'detected')
        report['people'][person] = dict(
            box_source_counts=dict(Counter(source.tolist())), non_detected_windows=gaps,
            longest_non_detected_frames=max((b-a for a,b in gaps), default=0),
            ankle_score=stats(kp[:, [15, 16], 2]), support_frames=int(mask.sum()),
            body_reprojection_px=base_reproj, root_step_m=stats(step[valid_step]),
            root_acceleration_mps2=stats(acceleration[valid_acc]), smoothing_trials=trials,
            smoothing_screened_candidate_count=sum(t['projection_motion_screen_pass'] for t in trials))
        for name, value in dict(joints_camera=joints, vitpose=kp, mesh_feet_camera=mesh,
                                joint_feet_camera=joint_feet[person], support_candidate=mask,
                                box_source=source, K_fullimg=k).items():
            arrays[f'{person}_{name}'] = value
    distance = np.linalg.norm(actors['A']['kp'][:, [5,6,11,12], :2]
                              - actors['B']['kp'][:, [5,6,11,12], :2], axis=-1)
    visible = (actors['A']['kp'][:, [5,6,11,12], 2] >= .4) & (actors['B']['kp'][:, [5,6,11,12], 2] >= .4)
    close = (distance < 15.*width/1280) & visible
    duplicate = (close[:, 0] & close[:, 1]) | (close.sum(axis=1) >= 3)
    arrays['duplicate_torso_suspect'] = duplicate
    report['duplicate_torso_windows'] = windows(duplicate)
    report['same_intrinsics'] = bool(np.allclose(*cameras, atol=1e-5))
    report['ground_comparison'] = {}
    for method, points in [('foot_joints', joint_feet), ('foot_mesh', feet)]:
        report['ground_comparison'][method] = [plane_test(points, masks, anchor) for anchor in 'AB']
    routes = []
    if np.any(duplicate) or any(x['longest_non_detected_frames'] >= 30 for x in report['people'].values()):
        routes.append('identity_and_observation_repair_first')
    if report['camera_setting'] != 'static':
        routes.append('camera_motion_validation')
    if any(x['smoothing_screened_candidate_count'] for x in report['people'].values()):
        routes.append('root_stability_candidate_available')
    if min(x['support_frames'] for x in report['people'].values()) < 30:
        routes.append('insufficient_ground_observation')
    else:
        routes.append('inspect_mesh_cross_person_plane')
    report['measured_routes'] = routes
    np.savez_compressed(destination/'diagnostic_arrays.npz', **arrays)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot-report', required=True, type=Path)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    rows = json.loads(args.pilot_report.read_text(encoding='utf-8'))
    dest = args.output_dir.resolve()
    if len(rows) != 13:
        raise ValueError(f'Expected 13 sources, got {len(rows)}')
    if dest.exists() and not args.resume:
        raise FileExistsError('Output exists; use --resume or a new path')
    for row in rows:
        if row.get('selected'):
            job = Path(row['selected']['job']).resolve()
            if dest == job or job in dest.parents or dest in job.parents:
                raise ValueError('Output overlaps source job')
    dest.mkdir(parents=True, exist_ok=True)
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx('supermotion').cuda().eval()
    mapper = load(Path('hmr4d/utils/body_model/smplx2smpl_sparse.pt')).cuda()
    results = []
    for index, row in enumerate(rows):
        selected = row.get('selected')
        key = selected['job_id'] if selected else f'unavailable_{index}'
        folder = dest/key
        folder.mkdir(exist_ok=True)
        report_path = folder/'report.json'
        fingerprint = []
        if selected:
            source_job = Path(selected['job']).resolve()
            for relative in ['input_30fps.mp4'] + [
                    f'person_{person}/input_30fps/{name}' for person in 'AB'
                    for name in ('hmr4d_results.pt', 'preprocess/vitpose.pt')]:
                path = source_job/relative
                if path.is_file():
                    st = path.stat()
                    fingerprint.append([str(path), st.st_size, st.st_mtime_ns])
        try:
            if not selected:
                result = dict(job_id=key, status='missing_input', source=row.get('source'))
            elif args.resume and report_path.exists():
                previous = json.loads(report_path.read_text(encoding='utf-8'))
                result = previous if (previous.get('status') == 'done'
                    and previous.get('source_fingerprint') == fingerprint) else inspect(
                    row, folder, args.pilot_report.parent, body, mapper)
            else:
                result = inspect(row, folder, args.pilot_report.parent, body, mapper)
        except Exception as exc:
            result = dict(job_id=key, status='error', reason=f'{type(exc).__name__}: {exc}')
            (folder/'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        result['source_fingerprint'] = fingerprint
        save(report_path, result)
        results.append(result)
        save(dest/'cohort_report.json', {'schema': 'baseline13_module_evaluation_v01',
             'completed': len(results), 'total': 13, 'thresholds_are_experimental': True,
             'status_counts': dict(Counter(x['status'] for x in results)), 'items': results})
        print(f'[{index+1}/13] {key} {result["status"]}', flush=True)
        print(result.get('measured_routes', result.get('reason', '')), flush=True)
    with (dest/'cohort_summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(['job_id','status','camera','duplicate_windows','A_support','B_support',
                         'A_root_candidates','B_root_candidates','routes'])
        for item in results:
            people = item.get('people', {})
            writer.writerow([item['job_id'], item['status'], item.get('camera_setting'),
                             item.get('duplicate_torso_windows'),
                             *[people.get(x,{}).get('support_frames') for x in 'AB'],
                             *[people.get(x,{}).get('smoothing_screened_candidate_count') for x in 'AB'],
                             item.get('measured_routes', item.get('reason'))])
    print('Saved', dest, 'status', dict(Counter(x['status'] for x in results)), flush=True)
    if any(x['status'] != 'done' for x in results):
        sys.exit(2)


if __name__ == '__main__':
    main()
