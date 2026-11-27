"""V02: decouple camera assumptions from common-plane geometric evidence.

Fit a plane using only alternating stable A foot-joint samples; validate on
held-out A samples and all stable B samples. This measures cross-person plane
support and never edits or renders any GVHMR prediction. For jobs run with
moving-camera mode, a single plane is only a testable hypothesis in camera
coordinates, never a validated world floor. Joint locations are proxies for
soles; passing this screen is NOT a reconstructed physical floor.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch


def intervals(mask):
    where = np.flatnonzero(mask)
    if len(where) == 0:
        return 0
    groups = np.split(where, np.flatnonzero(np.diff(where) > 1) + 1)
    return max(map(len, groups))


def stable_support(joints, kp, box_source):
    """Select at most one static, high-confidence foot joint per frame."""
    foot = joints[:, [10, 11], :]
    ankle = kp[:, [15, 16], :]
    d3 = np.linalg.norm(np.diff(foot, axis=0), axis=-1)
    d2 = np.linalg.norm(np.diff(ankle[..., :2], axis=0), axis=-1)
    good = np.zeros((len(kp), 2), dtype=bool)
    good[1:] = ((d3 < .02) & (d2 < 3.) & (ankle[1:, :, 2] >= .75)
                & (ankle[:-1, :, 2] >= .75)
                & (box_source[1:, None] == "detected")
                & (box_source[:-1, None] == "detected"))
    # Bottommost visible ankle is only a support hypothesis, not a ground label.
    choice = np.argmax(np.where(good, ankle[..., 1], -np.inf), axis=1)
    frames = np.flatnonzero(good.any(axis=1))
    return frames, foot[frames, choice[frames]]


def fit_robust(points, trials=500, threshold=.03):
    """Fit camera Y = a*X + b*Z + c using centered, scaled X/Z."""
    xz = points[:, [0, 2]]
    center = xz.mean(axis=0)
    scale = xz.std(axis=0)
    if np.any(scale < .001):
        raise ValueError("A support has too little X/Z variation to identify a plane")
    design = np.column_stack(((xz - center) / scale, np.ones(len(points))))
    y = points[:, 1]
    condition = float(np.linalg.cond(design))
    if len(points) < 16 or np.linalg.matrix_rank(design) < 3 or not np.isfinite(condition) or condition > 150:
        raise ValueError(f"A support ill-conditioned: n={len(points)}, cond={condition:.1f}")
    def physical_coefficients(normalized):
        slope = normalized[:2] / scale
        return np.array([slope[0], slope[1], normalized[2] - np.dot(slope, center)])
    rng = np.random.default_rng(13)
    best = None
    for _ in range(trials):
        sample = rng.choice(len(points), 3, replace=False)
        sub = design[sample]
        if np.linalg.cond(sub) > 1000:
            continue
        coeff = physical_coefficients(np.linalg.solve(sub, y[sample]))
        if np.linalg.norm(coeff[:2]) > .8:
            continue
        residual = np.abs(y - (xz @ coeff[:2] + coeff[2])) / np.sqrt(1 + np.dot(coeff[:2], coeff[:2]))
        inliers = residual <= threshold
        score = (int(inliers.sum()), -float(np.median(residual[inliers])) if inliers.any() else -np.inf)
        if best is None or score > best[0]:
            best = (score, inliers)
    if best is None or best[0][0] < 12:
        raise ValueError("No robust plane supported by A fitting samples")
    coeff = physical_coefficients(np.linalg.lstsq(design[best[1]], y[best[1]], rcond=None)[0])
    return coeff, condition, int(best[1].sum())


def residual(points, coeff):
    values = (points[:, 1] - (points[:, 0] * coeff[0] + points[:, 2] * coeff[1] + coeff[2]))
    return values / np.sqrt(1 + np.dot(coeff[:2], coeff[:2]))


def metrics(x):
    return dict(n=int(len(x)), median_abs_m=round(float(np.median(np.abs(x))), 4),
                p95_abs_m=round(float(np.percentile(np.abs(x), 95)), 4),
                median_signed_m=round(float(np.median(x)), 4))


def get_joints(body, params):
    all_joints = []
    with torch.no_grad():
        for start in range(0, len(params["transl"]), 32):
            out = body(**{key: val[start:start + 32].cuda()
                          for key, val in params.items()})
            all_joints.append(out.joints[:, :22].cpu().numpy())
    return np.concatenate(all_joints).astype(np.float64)


def inspect(row, repair, quality_root, body):
    ident = row["selected"]["job_id"]
    item = dict(job_id=ident, source=row["source"], camera=row["selected"]["camera_setting"],
                route=row["route"], status="blocked", reason="",
                camera_assumption="static mode" if row["selected"]["camera_setting"] == "static"
                else "moving inference mode; camera stability unverified")
    if row["route"] == "stepped_support_review":
        item["reason"] = "multi-level support: a single plane is inapplicable"
        return item
    if row["route"] in ("identity_review_first", "review_both_persons_entry", "camera_review_first"):
        item["reason"] = "tracking or camera requires review before geometry"
        return item
    if max(repair["longest_non_detected_frames"].values()) >= 30:
        item["reason"] = "direct observations missing for at least 30 consecutive frames"
        return item
    qpath = quality_root / ident / "quality" / "quality.npz"
    job = Path(row["selected"]["job"])
    with np.load(qpath, allow_pickle=False) as q:
        source = {p: q[f"{p}_box_source"].copy() for p in "AB"}
    samples = {}
    for p in "AB":
        base = job / f"person_{p}" / "input_30fps"
        pred = torch.load(base / "hmr4d_results.pt", map_location="cpu", weights_only=False)
        kp = torch.load(base / "preprocess/vitpose.pt", map_location="cpu", weights_only=False).numpy()
        if len(kp) != len(source[p]) or len(pred["smpl_params_incam"]["transl"]) != len(kp):
            raise ValueError("Frame counts differ between prediction, pose, and tracking")
        joints = get_joints(body, pred["smpl_params_incam"])
        samples[p] = stable_support(joints, kp, source[p])
    a_frames, a_points = samples["A"]
    b_frames, b_points = samples["B"]
    item["support_samples"] = {"A": len(a_frames), "B": len(b_frames)}
    if len(a_frames) < 32 or len(b_frames) < 16:
        item["reason"] = "insufficient independent stable feet on A or B"
        return item
    # Alternate A support observations, leaving disjoint frames for validation.
    train, heldout = a_points[::2], a_points[1::2]
    try:
        plane, condition, inliers = fit_robust(train)
    except ValueError as exc:
        item["reason"] = str(exc)
        return item
    a_eval = metrics(residual(heldout, plane))
    b_eval = metrics(residual(b_points, plane))
    tilt = float(np.degrees(np.arctan(np.linalg.norm(plane[:2]))))
    item.update(plane_camera_y=[round(float(v), 6) for v in plane],
                plane_tilt_deg=round(tilt, 2), design_condition=round(condition, 2),
                A_train_inliers=inliers, A_heldout=a_eval, B_cross_person=b_eval)
    if a_eval["p95_abs_m"] > .06 or b_eval["p95_abs_m"] > .10 or abs(b_eval["median_signed_m"]) > .05:
        item.update(status="rejected_cross_person_plane", reason="held-out A or B foot-joint residual failed")
    elif item["camera"] == "moving":
        item.update(status="plane_supported_camera_unverified",
                    reason="foot-joint hypothesis only; independent camera-motion check required")
    else:
        item.update(status="plane_supported_candidate", reason="foot-joint plane only; mesh and image checks pending")
    return item


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-report", required=True, type=Path)
    p.add_argument("--repair-plan", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args()
    rows = json.loads(args.pilot_report.read_text(encoding="utf-8"))
    repairs = {x["job_id"]: x for x in json.loads(args.repair_plan.read_text(encoding="utf-8"))["items"]}
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    results = []
    for row in rows:
        ident = row["selected"]["job_id"]
        try:
            result = inspect(row, repairs[ident], args.pilot_report.parent, body)
        except Exception as exc:
            result = dict(job_id=ident, status="error", reason=f"{type(exc).__name__}: {exc}")
        results.append(result)
        (out / "shared_ground_screen.json").write_text(json.dumps({"schema": "shared_ground_screen_v02",
            "measurement": "foot joints, not physical soles; moving-camera modes unverified",
            "plane_thresholds_are_provisional": True, "items": results}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(ident, result["status"], result["reason"], flush=True)
    if len(results) != 13:
        raise ValueError(f"Expected 13 sources, got {len(results)}")
    with (out / "shared_ground_screen.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        fields = ["job_id", "camera", "camera_assumption", "route", "status", "reason", "plane_tilt_deg",
                  "A_heldout_p95_m", "B_cross_person_p95_m", "B_signed_median_m"]
        writer.writerow(fields)
        for item in results:
            writer.writerow([item.get("job_id", ""), item.get("camera", ""),
                             item.get("camera_assumption", ""), item.get("route", ""),
                             item["status"], item["reason"], item.get("plane_tilt_deg", ""),
                             item.get("A_heldout", {}).get("p95_abs_m", ""),
                             item.get("B_cross_person", {}).get("p95_abs_m", ""),
                             item.get("B_cross_person", {}).get("median_signed_m", "")])
    print("Cohort:", dict(Counter(item["status"] for item in results)), flush=True)
    print("Saved", out, flush=True)


if __name__ == "__main__":
    main()
