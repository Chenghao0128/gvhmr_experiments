"""013 per-shot static-camera shared-ground candidate. Run from GVHMR root.

This is an isolated experiment: no source .pt or preview is overwritten. World
geometry uses one camera frame and one ground plane within each edited shot.
The output keeps camera-frame SMPL parameters plus an explicit common transform;
it does not pretend the original independent global parameters are shared.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


BODY_TO_COCO = np.array([16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])
COCO_BODY = np.arange(5, 17)
FOOT_JOINTS = [10, 11]  # SMPL-X left/right foot; confirm in rendered overlays.
ANKLES_2D = [15, 16]  # COCO left/right ankle.


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def model_joints(body, params):
    chunks = []
    with torch.no_grad():
        for start in range(0, len(params["transl"]), 32):
            current = {k: v[start:start + 32].cuda() for k, v in params.items()}
            chunks.append(body(**current).joints[:, :22].cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


def contact_candidates(joints, kp):
    foot = joints[:, FOOT_JOINTS]
    d3 = np.linalg.norm(np.diff(foot, axis=0), axis=2)
    d2 = np.linalg.norm(np.diff(kp[:, ANKLES_2D, :2], axis=0), axis=2)
    mask = np.zeros((len(foot), 2), dtype=bool)
    mask[1:] = (d3 < 0.035) & (d2 < 6.0) & (kp[1:, ANKLES_2D, 2] >= 0.6) & (kp[:-1, ANKLES_2D, 2] >= 0.6)
    return mask


def fit_plane(points, threshold=0.03, trials=800):
    """Fit camera-space y=ax+bz+c with a fixed seed and robust residual gate."""
    if len(points) < 25:
        raise ValueError(f"Too few anchor contact candidates: {len(points)}")
    x = np.column_stack((points[:, 0], points[:, 2], np.ones(len(points))))
    y = points[:, 1]
    rng = np.random.default_rng(13)
    best = None
    for _ in range(trials):
        ids = rng.choice(len(points), 3, replace=False)
        if np.linalg.cond(x[ids]) > 1000:
            continue
        coeff = np.linalg.solve(x[ids], y[ids])
        if np.linalg.norm(coeff[:2]) > 1.5:
            continue
        residual = np.abs(y - x @ coeff) / np.sqrt(1 + np.sum(coeff[:2] ** 2))
        inlier = residual < threshold
        score = (int(inlier.sum()), -float(np.median(residual[inlier])) if inlier.any() else -1e9)
        if best is None or score > best[0]:
            best = (score, inlier)
    if best is None or best[0][0] < 20:
        raise ValueError("No stable ground plane supported by the anchor feet")
    coeff = np.linalg.lstsq(x[best[1]], y[best[1]], rcond=None)[0]
    normal_up = np.array([coeff[0], -1.0, coeff[1]])
    normal_up /= np.linalg.norm(normal_up)
    residual_up = (points[:, 1] - x @ coeff) * normal_up[1]
    return coeff, normal_up, residual_up, int(best[1].sum())


def align_up(normal_up):
    """Column-vector rotation from the fitted camera ground normal to world +Y."""
    target = np.array([0., 1., 0.])
    cross = np.cross(normal_up, target)
    sine = np.linalg.norm(cross)
    cosine = np.dot(normal_up, target)
    if sine < 1e-9:
        if cosine < 0:
            # A level camera has up=(0,-1,0): fix the 180-degree gauge about X.
            return np.diag([1., -1., -1.])
        return np.eye(3)
    axis = cross / sine
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + sine * k + (1 - cosine) * (k @ k)


def reprojection(joints, kp, k):
    xyz = joints[:, BODY_TO_COCO]
    z = xyz[..., 2]
    ok = (kp[:, COCO_BODY, 2] >= .5) & (z > .05)
    projected = np.stack((k[:, 0, 0, None] * xyz[..., 0] / np.maximum(z, .05) + k[:, 0, 2, None],
                          k[:, 1, 1, None] * xyz[..., 1] / np.maximum(z, .05) + k[:, 1, 2, None]), axis=-1)
    err = np.linalg.norm(projected - kp[:, COCO_BODY, :2], axis=-1)
    return np.array([np.median(row[valid]) if valid.sum() >= 4 else np.nan
                     for row, valid in zip(err, ok)], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part1", type=Path, required=True)
    parser.add_argument("--part2", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    jobs = [args.part1.resolve(), args.part2.resolve()]
    outdir = args.output_dir.resolve()
    if any(outdir == j or j in outdir.parents for j in jobs):
        raise ValueError("Output must be outside both source jobs")
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    data = {"black": [], "white": []}
    # Verified with 2D keypoints: first shot A=white/B=black, second A=black/B=white.
    mapping = [{"black": "B", "white": "A"}, {"black": "A", "white": "B"}]
    cuts = []
    for i, job in enumerate(jobs):
        meta = json.loads((job / "manifest.json").read_text(encoding="utf-8"))
        if meta["signature"]["camera"] != "static":
            raise ValueError(f"Expected static-camera inference: {job}")
        segment_length = None
        intrinsics = []
        for name in ("black", "white"):
            base = job / f"person_{mapping[i][name]}" / "input_30fps"
            pred = load(base / "hmr4d_results.pt")
            params = pred["smpl_params_incam"]
            kp = load(base / "preprocess" / "vitpose.pt").numpy()
            k = pred["K_fullimg"].numpy()
            joints = model_joints(body, params)
            if not (len(params["transl"]) == len(kp) == len(joints) == len(k)):
                raise ValueError(f"Frame count mismatch: {base}")
            if segment_length is None:
                segment_length = len(joints)
            if segment_length != len(joints):
                raise ValueError(f"A/B frame count mismatch in {job}")
            intrinsics.append(k)
            data[name].append(dict(params={key: value.numpy() for key, value in params.items()},
                                   kp=kp, k=k, joints=joints,
                                   contact=contact_candidates(joints, kp)))
        if not np.allclose(*intrinsics, atol=1e-5):
            raise ValueError(f"A/B intrinsics differ in {job}")
        cuts.append(segment_length)
    arrays = {"fps": np.float32(30), "frame": np.arange(sum(cuts), dtype=np.int32),
              "segment_id": np.r_[np.zeros(cuts[0], np.int8), np.ones(cuts[1], np.int8)],
              "scene_cut": np.isin(np.arange(sum(cuts)), [cuts[0]])}
    report = {"schema": "013_shared_ground_candidate_v1", "source_jobs": [str(j) for j in jobs],
              "frames": cuts, "cut_at": cuts[0], "fps": 30,
              "identity": {"black": ["B", "A"], "white": ["A", "B"]},
              "source": "smpl_params_incam from static per-shot inference",
              "camera_axes": "x right, y down, z forward", "world_axes": "x chosen by minimal rotation to +Y; y up; z resulting right-handed axis",
              "transform_convention": "column vectors: X_world = T_world_from_camera[segment_id] @ [X_camera+white_shift_camera_xyz[segment_id] if white,1]",
              "cross_shot_extrinsics_calibrated": False,
              "limitations": "Each shot has its own world origin; do not treat the edit boundary as continuous motion. Ground is fitted to model foot joints, not measured 3D truth. Joint/contact assumptions and video overlays need review. Candidate translation is not accepted unless numeric and visual gates pass."}

    segment_fits = []
    for segment in range(2):
        anchor_data = data["black"][segment]
        white_data = data["white"][segment]
        anchor = anchor_data["joints"][:, FOOT_JOINTS][anchor_data["contact"]]
        target = white_data["joints"][:, FOOT_JOINTS][white_data["contact"]]
        coeff, normal_up, anchor_error, support = fit_plane(anchor)
        if len(target) < 20:
            raise ValueError(f"Shot {segment}: too few white-person contact candidates: {len(target)}")
        origin_xz = np.median(anchor[:, [0, 2]], axis=0)
        origin = np.array([origin_xz[0], coeff[0]*origin_xz[0] + coeff[1]*origin_xz[1] + coeff[2], origin_xz[1]])
        target_error = (target - origin) @ normal_up
        correction = -float(np.median(target_error))
        rotation = align_up(normal_up)
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = -rotation @ origin
        segment_fits.append((origin, normal_up, correction, rotation, transform))
        report.setdefault("segments", []).append({
            "segment_id": segment, "camera_ground_y_equals_a_x_plus_b_z_plus_c": coeff.tolist(),
            "ground_origin_camera": origin.tolist(), "ground_up_normal_camera": normal_up.tolist(),
            "black_contact_candidates": len(anchor), "black_ransac_inliers": support,
            "white_contact_candidates": len(target),
            "black_contact_height_median_m": float(np.median(anchor_error)),
            "white_contact_height_before_median_m": float(np.median(target_error)),
            "white_correction_along_up_m": correction})
    arrays["T_world_from_camera"] = np.stack([v[4] for v in segment_fits]).astype(np.float32)
    arrays["white_shift_camera_xyz"] = np.stack([v[2]*v[1] for v in segment_fits]).astype(np.float32)

    all_original, all_shifted = [], []
    for name in ("black", "white"):
        motion = {key: np.concatenate([d["params"][key] for d in data[name]])
                  for key in ("body_pose", "betas", "global_orient", "transl")}
        collected = {key: [] for key in ("contact", "before", "after", "foot_before", "foot_after", "transl_candidate", "root_world", "joints_world")}
        for segment, d in enumerate(data[name]):
            origin, normal_up, correction, rotation, _ = segment_fits[segment]
            shift = correction * normal_up if name == "white" else np.zeros(3)
            joints, kp, k = d["joints"], d["kp"], d["k"]
            transl = d["params"]["transl"]
            collected["contact"].append(d["contact"])
            before_segment = reprojection(joints, kp, k)
            after_segment = reprojection(joints + shift, kp, k)
            collected["before"].append(before_segment)
            collected["after"].append(after_segment)
            report["segments"][segment][f"{name}_reprojection_before_median_px"] = float(np.nanmedian(before_segment))
            report["segments"][segment][f"{name}_reprojection_after_median_px"] = float(np.nanmedian(after_segment))
            report["segments"][segment][f"{name}_reprojection_before_p95_px"] = float(np.nanquantile(before_segment, .95))
            report["segments"][segment][f"{name}_reprojection_after_p95_px"] = float(np.nanquantile(after_segment, .95))
            collected["foot_before"].append((joints[:, FOOT_JOINTS] - origin) @ normal_up)
            collected["foot_after"].append((joints[:, FOOT_JOINTS] + shift - origin) @ normal_up)
            collected["transl_candidate"].append(transl + shift)
            collected["root_world"].append((transl + shift - origin) @ rotation.T)
            collected["joints_world"].append((joints + shift - origin) @ rotation.T)
        before = np.concatenate(collected["before"])
        after = np.concatenate(collected["after"])
        for label, key in (("contact_candidate", "contact"), ("reprojection_before_px", "before"),
                           ("reprojection_after_px", "after"), ("foot_height_before_m", "foot_before"),
                           ("foot_height_after_m", "foot_after"), ("transl_camera_candidate", "transl_candidate"),
                           ("root_world_candidate", "root_world"), ("joints_world_candidate", "joints_world")):
            arrays[f"{name}_{label}"] = np.concatenate(collected[key]).astype(np.float32 if key != "contact" else bool)
        for key, value in motion.items():
            arrays[f"{name}_{key}_incam"] = value.astype(np.float32)
        report[f"{name}_reprojection_before_median_px"] = float(np.nanmedian(before))
        report[f"{name}_reprojection_after_median_px"] = float(np.nanmedian(after))
        report[f"{name}_reprojection_before_p95_px"] = float(np.nanquantile(before, .95))
        report[f"{name}_reprojection_after_p95_px"] = float(np.nanquantile(after, .95))
        all_original.extend(before[np.isfinite(before)].tolist())
        all_shifted.extend(after[np.isfinite(after)].tolist())

    report["candidate_gate_pass"] = bool(
        all(abs(v[2]) <= .15 for v in segment_fits)
        and all(row["white_reprojection_after_median_px"] - row["white_reprojection_before_median_px"] <= 3.0
                and row["white_reprojection_after_p95_px"] - row["white_reprojection_before_p95_px"] <= 8.0
                for row in report["segments"]))
    report["candidate_gate"] = "Each shot: |shift|<=0.15m and >=25/20 foot candidates; white reprojection median increase<=3px and p95 increase<=8px; visual contact and identity checks still required"
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / "shared_ground_candidate.npz", **arrays)
    (outdir / "shared_ground_diagnostics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", outdir)
    for row in report["segments"]:
        print("Shot", row["segment_id"], "black contact/inliers:", row["black_contact_candidates"], row["black_ransac_inliers"], "white contact:", row["white_contact_candidates"])
        print("White pre-shift ground height / candidate correction (m):", round(row["white_contact_height_before_median_m"], 4), round(row["white_correction_along_up_m"], 4))
    print("Reprojection median before -> candidate (px):", round(float(np.median(all_original)), 2), "->", round(float(np.median(all_shifted)), 2))
    print("Numeric gate:", "PASS (visual review needed)" if report["candidate_gate_pass"] else "FAIL (diagnostic only)")


if __name__ == "__main__":
    main()
