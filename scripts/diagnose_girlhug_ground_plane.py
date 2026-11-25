"""Fit a shared static-camera ground plane to observed foot mesh points.

Diagnostic only. A plane that fits these predicted points is not necessarily
the real floor: camera calibration, depth and support state remain uncertain.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


def foot_points(body, mapper, pred, length):
    result = np.full((length, 2, 3), np.nan, dtype=np.float64)
    params = pred["smpl_params_incam"]
    with torch.no_grad():
        for start in range(0, length, 16):
            end = min(length, start + 16)
            out = body(**{k: v[start:end].cuda() for k, v in params.items()})
            verts = torch.stack([torch.matmul(mapper, v) for v in out.vertices])
            for i in range(end - start):
                # Assign each vertex to its nearest foot first. The previous
                # overlapping 0.25m balls could choose the exact same sole
                # vertex for left and right when the feet were close together.
                anchors = out.joints[i, [7, 10, 8, 11]]
                distances = torch.linalg.vector_norm(
                    verts[i, :, None] - anchors[None], dim=-1)
                left = distances[:, :2].min(dim=1).values
                right = distances[:, 2:].min(dim=1).values
                for side, near in enumerate(((left < 0.25) & (left < right),
                                             (right < 0.25) & (right <= left))):
                    if bool(near.any()):
                        selected = verts[i][near]
                        # Camera +y points downward; lowest sole has maximal y.
                        result[start + i, side] = selected[selected[:, 1].argmax()].cpu().numpy()
    return result


def fit_plane(points, seed=4):
    x = np.column_stack((points[:, 0], points[:, 2], np.ones(len(points))))
    y = points[:, 1]
    rng = np.random.default_rng(seed)
    best = np.zeros(len(points), dtype=bool)
    for _ in range(1500):
        sample = rng.choice(len(points), 3, replace=False)
        if np.linalg.cond(x[sample]) > 1e4:
            continue
        coefficients = np.linalg.solve(x[sample], y[sample])
        if np.linalg.norm(coefficients[:2]) > 0.6:
            continue
        residual = np.abs(x @ coefficients - y) / np.sqrt(1 + np.sum(coefficients[:2] ** 2))
        inlier = residual < 0.035
        if inlier.sum() > best.sum():
            best = inlier
    if best.sum() < 30:
        raise ValueError("Insufficient coherent foot points for a common ground-plane fit")
    coefficients = np.linalg.lstsq(x[best], y[best], rcond=None)[0]
    residual = np.abs(x @ coefficients - y) / np.sqrt(1 + np.sum(coefficients[:2] ** 2))
    inlier = residual < 0.035
    return coefficients, inlier, residual, float(np.linalg.cond(x[inlier]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    job, dest = args.job.resolve(), args.output_dir.resolve()
    if dest == job or job in dest.parents:
        raise ValueError("Output must be outside input job")
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    mapper = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt",
                        map_location="cpu", weights_only=False).cuda()
    points, confidence = {}, {}
    for person in "AB":
        folder = job / f"person_{person}/input_30fps"
        pred = torch.load(folder / "hmr4d_results.pt", map_location="cpu", weights_only=False)
        kp = torch.load(folder / "preprocess/vitpose.pt", map_location="cpu", weights_only=False).numpy()
        confidence[person] = kp[:, [15, 16], 2]
        points[person] = foot_points(body, mapper, pred, len(kp))
    n = len(points["A"])
    if len(points["B"]) != n:
        raise ValueError("A/B length mismatch")
    candidates = {}
    all_points = []
    source = []
    for person in "AB":
        p = points[person]
        speed = np.r_[np.full((1, 2), np.nan), np.linalg.norm(np.diff(p, axis=0), axis=-1)]
        eligible = (np.arange(n)[:, None] >= 30) & (confidence[person] >= 0.75)
        eligible &= (speed < 0.04) & np.isfinite(p).all(axis=-1)
        candidates[person] = eligible
        for frame, foot in np.argwhere(eligible):
            all_points.append(p[frame, foot])
            source.append((person, int(frame), int(foot)))
    if len(all_points) < 30:
        raise ValueError("Too few observed stable feet; relax threshold only after reviewing detections")
    xyz = np.asarray(all_points)
    coefficients, inlier, residual, cond = fit_plane(xyz)
    a, b, c = (float(x) for x in coefficients)
    normal_scale = np.sqrt(1 + a*a + b*b)
    height = {person: (a*p[..., 0] + b*p[..., 2] + c - p[..., 1]) / normal_scale
              for person, p in points.items()}
    counts = {}
    for person in "AB":
        indices = np.array([who == person for who, _, _ in source])
        counts[person] = dict(candidates=int(indices.sum()), inliers=int((indices & inlier).sum()),
                              residual_median_m=float(np.median(residual[indices])),
                              residual_p95_m=float(np.percentile(residual[indices], 95)))
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "ground_plane_foot_heights.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame", "time_seconds", "A_left_m", "A_right_m", "B_left_m", "B_right_m",
                         "A_left_candidate", "A_right_candidate", "B_left_candidate", "B_right_candidate"))
        for f in range(n):
            writer.writerow((f, f/30, *height["A"][f], *height["B"][f],
                             *candidates["A"][f].astype(int), *candidates["B"][f].astype(int)))
    print("Plane camera-y = a*x + b*z + c:", [round(x, 4) for x in (a, b, c)])
    print("Plane tilt from camera-horizontal (deg):", round(float(np.rad2deg(np.arctan(np.hypot(a, b)))), 2),
          "design condition:", round(cond, 1))
    print("Candidates/inliers and residuals (m):", counts)
    print("frame | A left/right signed foot height m | B left/right signed foot height m")
    for f in (20, 30, 40, 60, 84, 90, 96, 115, 130, 160, 200, 300, 396):
        print(f, np.round(height["A"][f], 3).tolist(), np.round(height["B"][f], 3).tolist())
    for person in "AB":
        valid = candidates[person]
        h = height[person][valid]
        print(person, "stable-foot signed height median/5%/95% (m):",
              np.round(np.quantile(h, [0.5, 0.05, 0.95]), 3).tolist())
        separation = np.linalg.norm(points[person][:, 0] - points[person][:, 1], axis=-1)
        finite = np.isfinite(separation)
        print(person, "distinct-foot audit: median 3D separation m",
              round(float(np.median(separation[finite])), 3),
              "frames with separation <1mm:", int(np.sum(separation[finite] < 0.001)))
    report = dict(schema="girlhug_ground_plane_diagnostic_v2", source_job=str(job),
                  plane_camera_y_equals_a_x_plus_b_z_plus_c=[a, b, c],
                  tilt_degrees=float(np.rad2deg(np.arctan(np.hypot(a, b)))),
                  design_condition=cond, counts=counts,
                  limits="Predicted feet are used to fit a plane. Low residuals do not independently prove a physical floor. 2D confidence and low foot velocity are only candidate filters.")
    (dest / "ground_plane_diagnosis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", dest / "ground_plane_foot_heights.csv")


if __name__ == "__main__":
    main()
