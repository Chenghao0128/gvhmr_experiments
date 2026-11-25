"""Diagnose the f84-96 girlhug contact before modifying either motion.

GVHMR A = black dress (junior B), GVHMR B = cream dress (junior A).
Evaluates joint geometry in the shared fixed-camera frame and a hypothetical
constant translation of black A. All outputs are diagnostic; no motion edit.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

COCO_BODY = np.arange(5, 17)
SMPLX_BODY = np.array([16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])


def closest(point, start, end):
    edge = end - start
    fraction = np.clip(np.sum((point - start) * edge, axis=-1) /
                       np.maximum(np.sum(edge * edge, axis=-1), 1e-9), 0, 1)
    return start + fraction[..., None] * edge


def project(p, k):
    z = np.maximum(p[..., 2], 1e-6)
    return np.stack((k[..., 0, 0] * p[..., 0] / z + k[..., 0, 2],
                     k[..., 1, 1] * p[..., 1] / z + k[..., 1, 2]), axis=-1)


def joints(body, params, length):
    chunks = []
    with torch.no_grad():
        for start in range(0, length, 32):
            tensors = {name: x[start:start + 32].cuda() for name, x in params.items()}
            chunks.append(body(**tensors).joints[:, :22].detach().cpu().numpy())
    return np.concatenate(chunks).astype(np.float64)


def reprojection_median(j, kp, k):
    p = j[:, SMPLX_BODY]
    xy = project(p, k[:, None])
    valid = (kp[:, COCO_BODY, 2] >= 0.5) & (p[..., 2] > 0.05)
    error = np.linalg.norm(xy - kp[:, COCO_BODY, :2], axis=-1)
    return np.array([np.median(error[f, valid[f]]) if valid[f].sum() >= 4
                     else np.nan for f in range(len(j))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    job, dest = args.job.resolve(), args.output_dir.resolve()
    if dest == job or job in dest.parents:
        raise ValueError("Output must be outside the input job")
    pred = {}
    kp = {}
    for person in "AB":
        folder = job / f"person_{person}/input_30fps"
        pred[person] = torch.load(folder / "hmr4d_results.pt", map_location="cpu", weights_only=False)
        kp[person] = torch.load(folder / "preprocess/vitpose.pt", map_location="cpu", weights_only=False).numpy()
    n = len(kp["A"])
    if len(kp["B"]) != n:
        raise ValueError("A/B frame count mismatch")
    ka, kb = (pred[p]["K_fullimg"].numpy() for p in "AB")
    if not np.allclose(ka, kb):
        raise ValueError("A/B intrinsics differ")
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    a = joints(body, pred["A"]["smpl_params_incam"], n)
    b = joints(body, pred["B"]["smpl_params_incam"], n)
    # Black right wrist -> cream left shoulder/elbow segment.
    wrist, shoulder, elbow = a[:, 21], b[:, 16], b[:, 18]
    target = closest(wrist, shoulder, elbow)
    correction = target - wrist  # proposed displacement of black A, camera xyz
    distance = np.linalg.norm(correction, axis=-1)
    # Compare against the 2D ViTPose landmarks. COCO wrist=10, left shoulder=5, elbow=7.
    kp_wrist = kp["A"][:, 10, :2]
    kp_arm_start = kp["B"][:, 5, :2]
    kp_arm_end = kp["B"][:, 7, :2]
    pixel_target = closest(kp_wrist, kp_arm_start, kp_arm_end)
    pixel_distance = np.linalg.norm(kp_wrist - pixel_target, axis=-1)
    model_xy = project(wrist, ka)
    model_arm_xy = closest(model_xy, project(shoulder, ka), project(elbow, ka))
    model_pixel_distance = np.linalg.norm(model_xy - model_arm_xy, axis=-1)
    baseline_reproj = reprojection_median(a, kp["A"], ka)
    # A single constant translation is a diagnostic counterfactual, not a proposed result.
    window = slice(84, 97)
    delta = np.median(correction[window], axis=0)
    shifted = a + delta
    shifted_reproj = reprojection_median(shifted, kp["A"], ka)
    shifted_contact = np.linalg.norm(closest(shifted[:, 21], shoulder, elbow) - shifted[:, 21], axis=1)
    foot_y_diff = b[:, [7, 8, 10, 11], 1].max(axis=1) - a[:, [7, 8, 10, 11], 1].max(axis=1)
    scores = np.minimum.reduce((kp["A"][:, 10, 2], kp["B"][:, 5, 2], kp["B"][:, 7, 2]))
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in range(n):
        rows.append(dict(frame=f, time_seconds=f / 30, kp_contact_min_score=float(scores[f]),
                         kp_wrist_to_arm_px=float(pixel_distance[f]),
                         model_projected_wrist_to_arm_px=float(model_pixel_distance[f]),
                         contact_3d_m=float(distance[f]),
                         root_correction_black_x_m=float(correction[f, 0]),
                         root_correction_black_y_m=float(correction[f, 1]),
                         root_correction_black_z_m=float(correction[f, 2]),
                         black_2d_reprojection_px=float(baseline_reproj[f]),
                         black_2d_reprojection_if_constant_shift_px=float(shifted_reproj[f]),
                         contact_if_constant_shift_m=float(shifted_contact[f]),
                         foot_y_cream_minus_black_m=float(foot_y_diff[f]),
                         foot_y_if_constant_shift_m=float(foot_y_diff[f] - delta[1])))
    with (dest / "contact_diagnosis.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("f | 2D kp gap px (min score) | 3D gap m | correction black xyz m | A reproj px -> shift px | foot diff m -> shift m")
    for f in (84, 90, 96, 103, 110, 114, 115, 130, 145, 160):
        r = rows[f]
        print(f"{f:3d} | {r['kp_wrist_to_arm_px']:5.1f} ({r['kp_contact_min_score']:.2f})"
              f" | {r['contact_3d_m']:.3f} | ({r['root_correction_black_x_m']:+.3f},"
              f" {r['root_correction_black_y_m']:+.3f}, {r['root_correction_black_z_m']:+.3f})"
              f" | {r['black_2d_reprojection_px']:.1f}->{r['black_2d_reprojection_if_constant_shift_px']:.1f}"
              f" | {r['foot_y_cream_minus_black_m']:+.3f}->{r['foot_y_if_constant_shift_m']:+.3f}")
    print("f84-96 median constant displacement xyz (m):", np.round(delta, 3).tolist())
    print("f84-96 median contact m baseline -> hypothetical shift:",
          round(float(np.median(distance[window])), 3),
          round(float(np.median(shifted_contact[window])), 3))
    print("f84-96 median 2D kp contact px:", round(float(np.median(pixel_distance[window])), 1))
    (dest / "diagnosis_meta.json").write_text(json.dumps({
        "contact": "GVHMR A black right wrist -> GVHMR B cream left upper arm; approximate skeleton joints",
        "coordinates": "shared camera x right, y down, z forward; camera assumed fixed",
        "constant_shift": "Counterfactual only; no motion was changed",
        "cautions": "2D points can belong to the wrong person; camera tilt and foot contact state remain unknown"
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", dest / "contact_diagnosis.csv")


if __name__ == "__main__":
    main()
