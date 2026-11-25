"""Export measured per-frame HHI diagnostics from a completed GVHMR batch job.

Run in the GVHMR conda environment from the repository root. This script reads
existing results; it never changes the motion or its cached preprocessing.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix


# SMPL-X body joint indices, corresponding to COCO17 joints 5..16.
# The five COCO face joints have no equivalent in the body-only SMPL-X joints.
COCO_BODY = np.arange(5, 17)
SMPLX_BODY = np.array([16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])
TORSO = np.array([5, 6, 11, 12])
ARMS = np.array([5, 6, 7, 8, 9, 10])
COCO17_JOINT_NAMES = np.array([
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
], dtype="U16")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def iou(a, b):
    lo = np.maximum(a[:, :2], b[:, :2])
    hi = np.minimum(a[:, 2:], b[:, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=1)
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(axis=1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(axis=1)
    union = area_a + area_b - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def angular_steps(orient):
    r = axis_angle_to_matrix(orient.float())
    d = r[1:] @ r[:-1].transpose(-1, -2)
    cosine = ((d.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    return np.r_[0., torch.rad2deg(torch.acos(cosine)).numpy()].astype(np.float32)


def joints_from_prediction(pred, body, device, n):
    params = pred["smpl_params_incam"]
    batches = []
    with torch.no_grad():
        for start in range(0, n, 32):
            p = {k: v[start:start + 32].to(device) for k, v in params.items()}
            batches.append(body(**p).joints[:, SMPLX_BODY.tolist()].detach().cpu().numpy())
    return np.concatenate(batches).astype(np.float32)


def reprojection(joints, kp, k):
    n = len(kp)
    out = np.full(n, np.nan, dtype=np.float32)
    per_joint = np.full((n, kp.shape[1]), np.nan, dtype=np.float32)
    visible = kp[:, COCO_BODY, 2] >= 0.5
    xyz = joints
    z = xyz[:, :, 2]
    valid = visible & np.isfinite(xyz).all(axis=-1) & (z > 0.05)
    z_safe = np.maximum(z, 0.05)
    u = k[:, 0, 0, None] * xyz[:, :, 0] / z_safe + k[:, 0, 2, None]
    v = k[:, 1, 1, None] * xyz[:, :, 1] / z_safe + k[:, 1, 2, None]
    error = np.linalg.norm(np.stack((u, v), -1) - kp[:, COCO_BODY, :2], axis=-1)
    per_joint[:, COCO_BODY] = np.where(valid, error, np.nan)
    for f in range(n):
        if valid[f].sum() >= 4:
            out[f] = float(np.median(error[f, valid[f]]))
    return out, valid.sum(axis=1).astype(np.int16), per_joint


def classify_box_sources(observed, boxes, n):
    """Classify filled boxes only when their values establish how they were filled."""
    labels = np.full(n, "gap_unknown", dtype="U16")
    known = np.asarray(sorted(observed), dtype=np.int64)
    labels[known] = "detected"
    first, last = int(known[0]), int(known[-1])
    labels[:first] = "pre_detection"
    labels[last + 1:] = "post_detection"
    if first and np.allclose(boxes[:first], boxes[first], rtol=0, atol=1e-3):
        labels[:first] = "held"
    if last + 1 < n and np.allclose(boxes[last + 1:], boxes[last], rtol=0, atol=1e-3):
        labels[last + 1:] = "held"
    for left, right in zip(known[:-1], known[1:]):
        if right - left < 2:
            continue
        for f in range(left + 1, right):
            expected = boxes[left] + (boxes[right] - boxes[left]) * ((f - left) / (right - left))
            if np.allclose(boxes[left], boxes[right], rtol=0, atol=1e-3):
                # Linear interpolation and a held box are indistinguishable.
                continue
            if np.allclose(boxes[f], expected, rtol=0, atol=1e-3):
                labels[f] = "interpolated"
            elif np.allclose(boxes[f], boxes[left], rtol=0, atol=1e-3):
                labels[f] = "held"
            elif np.allclose(boxes[f], boxes[right], rtol=0, atol=1e-3):
                labels[f] = "held"
    return labels


def parse_frame_range(value, n):
    if not value:
        return np.zeros(n, dtype=bool)
    try:
        start, stop = (int(part) for part in value.split(":"))
    except (ValueError, TypeError) as exc:
        raise ValueError("pre-split range must be START:STOP, half-open frame indices") from exc
    if not 0 <= start < stop <= n:
        raise ValueError(f"pre-split range {value} is outside 0:{n}")
    mask = np.zeros(n, dtype=bool)
    mask[start:stop] = True
    return mask


def box_ownership(kp, own, other):
    # Torso only: crossing hands are normal during an embrace.
    p = kp[:, TORSO, :2]
    valid = kp[:, TORSO, 2] >= 0.5
    def inside(box):
        return ((p >= box[:, None, :2]) & (p <= box[:, None, 2:])).all(axis=-1)
    inside_own, inside_other = inside(own), inside(other)
    count = valid.sum(axis=1)
    own_fraction = np.divide((valid & inside_own).sum(axis=1), count,
                             out=np.full(len(kp), np.nan, np.float32), where=count > 0)
    other_only = valid & inside_other & ~inside_own
    other_fraction = np.divide(other_only.sum(axis=1), count,
                               out=np.full(len(kp), np.nan, np.float32), where=count > 0)
    return own_fraction.astype(np.float32), other_fraction.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--identity-A", default="unverified")
    parser.add_argument("--identity-B", default="unverified")
    parser.add_argument("--pre-split-A", help="Manually verified [START:STOP) pre-split frames for A")
    parser.add_argument("--pre-split-B", help="Manually verified [START:STOP) pre-split frames for B")
    parser.add_argument("--cut-frames", nargs="*", type=int, default=[],
                        help="First frame of each new shot; do not smooth across these boundaries")
    args = parser.parse_args()
    job = args.job.resolve()
    outdir = args.output_dir.resolve()
    if outdir == job or job in outdir.parents:
        raise ValueError("Choose an output directory outside the input job")
    summary = json.loads((job / "tracking_summary.json").read_text(encoding="utf-8"))
    n = summary["total_frames"]
    if any(f <= 0 or f >= n for f in args.cut_frames):
        raise ValueError("Cut frames must lie strictly within the video")
    observations = {int(t["track_id"]): set(t["observed_frame_ids"]) for t in summary["tracks"]}
    records = {}
    for person in "AB":
        base = job / f"person_{person}" / "input_30fps"
        pred = load(base / "hmr4d_results.pt")
        kp = load(base / "preprocess" / "vitpose.pt").numpy()
        bb = load(base / "preprocess" / "bbx.pt")["bbx_xyxy"].numpy()
        if len(kp) != n or len(bb) != n or len(pred["K_fullimg"]) != n:
            raise ValueError(f"Length mismatch for person_{person}")
        observed = observations[summary["selection"][person]]
        if not observed:
            raise ValueError(f"No directly observed boxes for {person}")
        box_source = classify_box_sources(observed, bb, n)
        pre_split = parse_frame_range(getattr(args, f"pre_split_{person}"), n)
        box_detected = box_source == "detected"
        box_source[pre_split] = "pre-split"
        records[person] = dict(pred=pred, kp=kp, box=bb, box_source=box_source,
                               box_detected=box_detected, pre_split=pre_split,
                               confidence_all=kp[:, :, 2].mean(axis=1).astype(np.float32),
                               confidence_torso=kp[:, TORSO, 2].mean(axis=1).astype(np.float32),
                               confidence_arms=kp[:, ARMS, 2].mean(axis=1).astype(np.float32),
                               confidence_per_joint=kp[:, :, 2].astype(np.float32),
                               root_angle_step_deg=angular_steps(pred["smpl_params_incam"]["global_orient"]),
                               root_camera=pred["smpl_params_incam"]["transl"].numpy().astype(np.float32))
    overlap = iou(records["A"]["box"], records["B"]["box"]).astype(np.float32)
    result = dict(frame=np.arange(n, dtype=np.int32), time_seconds=np.arange(n, dtype=np.float32)/30,
                  box_iou=overlap, pelvis_distance_camera_m=np.linalg.norm(
                      records["A"]["root_camera"] - records["B"]["root_camera"], axis=1).astype(np.float32))
    result["scene_cut"] = np.isin(np.arange(n), args.cut_frames)
    if not torch.allclose(records["A"]["pred"]["K_fullimg"], records["B"]["pred"]["K_fullimg"]):
        raise ValueError("A/B camera intrinsics differ; cannot claim a shared camera frame")
    from hmr4d.utils.smplx_utils import make_smplx
    device = "cuda" if torch.cuda.is_available() else "cpu"
    body = make_smplx("supermotion").to(device).eval()
    for person in "AB":
        r = records[person]
        other = records["B" if person == "A" else "A"]
        own, other_only = box_ownership(r["kp"], r["box"], other["box"])
        xyz = joints_from_prediction(r["pred"], body, device, n)
        err, cnt, err_joint = reprojection(xyz, r["kp"], r["pred"]["K_fullimg"].numpy())
        for key in ("box_source", "box_detected", "pre_split", "confidence_all", "confidence_torso", "confidence_arms",
                    "confidence_per_joint", "root_angle_step_deg", "root_camera"):
            result[f"{person}_{key}"] = r[key]
        result[f"{person}_torso_inside_own_box"] = own
        result[f"{person}_torso_other_only_fraction"] = other_only
        result[f"{person}_reprojection_median_px"] = err
        result[f"{person}_reprojection_valid_joints"] = cnt
        result[f"{person}_reprojection_per_joint_px"] = err_joint
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / "quality.npz", **result)
    common = dict(frame=result["frame"], time_seconds=result["time_seconds"])
    np.savez_compressed(
        outdir / "tracking_source.npz", **common,
        A_box_source=result["A_box_source"], B_box_source=result["B_box_source"],
        A_box_detected=result["A_box_detected"], B_box_detected=result["B_box_detected"],
        A_pre_split=result["A_pre_split"], B_pre_split=result["B_pre_split"],
    )
    np.savez_compressed(
        outdir / "vitpose_confidence.npz", **common,
        joint_names=COCO17_JOINT_NAMES,
        A_score=result["A_confidence_per_joint"],
        B_score=result["B_confidence_per_joint"],
    )
    np.savez_compressed(
        outdir / "box_iou.npz", **common,
        A_box_xyxy=records["A"]["box"].astype(np.float32),
        B_box_xyxy=records["B"]["box"].astype(np.float32),
        box_iou=result["box_iou"],
    )
    np.savez_compressed(
        outdir / "reprojection_error.npz", **common,
        joint_names=COCO17_JOINT_NAMES,
        A_error_px=result["A_reprojection_per_joint_px"],
        B_error_px=result["B_reprojection_per_joint_px"],
        A_valid=np.isfinite(result["A_reprojection_per_joint_px"]),
        B_valid=np.isfinite(result["B_reprojection_per_joint_px"]),
    )
    split_meta = {
        "schema": "hhi_quality_split_v1", "fps": 30, "frame_count": n,
        "array_layout": "All per-joint arrays are [frame, coco17_joint].",
        "joint_names": COCO17_JOINT_NAMES.tolist(),
        "files": {
            "tracking_source.npz": "Raw per-person provenance labels; no automatic keep/drop mask.",
            "vitpose_confidence.npz": "A_score/B_score are raw ViTPose scores [T,17].",
            "box_iou.npz": "Filled A/B xyxy boxes and their IoU [T]; overlap hint only.",
            "reprojection_error.npz": "A_error_px/B_error_px [T,17]; NaN and valid=false mean unavailable, not zero error.",
        },
        "reprojection_joint_mapping": "COCO face joints 0..4 are unavailable; SMPL-X body joints are mapped to COCO 5..16. A joint is valid only when its ViTPose score >=0.5 and predicted depth is valid.",
        "warning": "These are raw diagnostic channels. Downstream must combine person, joint and temporal context; no calibrated probability or automatic bad-frame mask is supplied.",
    }
    (outdir / "quality_files.json").write_text(
        json.dumps(split_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = dict(schema="hhi_quality_v2", source_job=str(job), fps=30, frame_count=n,
                identity={"A": args.identity_A, "B": args.identity_B},
                reprojection="SMPL-X body joints mapped to COCO 5..16; per-joint pixels NaN for face/invalid/score <0.5; median requires >=4 valid joints. Verify SMPL-X/COCO joint mapping and overlays before using as a mask",
                box_source="Detected from tracking_summary observed_frame_ids. Interpolated/held are inferred only where filled bbx.pt values unambiguously agree with linear interpolation/previous held box. pre_detection/post_detection are outside observed span; pre_split is assigned only by explicit manual frame range, and box_detected preserves whether a pre_split frame was observed. Other gaps are gap_unknown.",
                box_iou="Overlap of the two filled boxes, including interpolated/held frames; an overlap hint, not an identity or contact test",
                scene_cut_frames=sorted(set(args.cut_frames)),
                note="Raw diagnostics, not calibrated probabilities. A wrong-person 2D pose can have low reprojection error. Camera-space pelvis distance is not contact distance or shared-world validation. No automatic bad-frame mask is issued.")
    (outdir / "quality_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    camera_mode = "unknown"
    manifest = job / "manifest.json"
    if manifest.is_file():
        camera_mode = json.loads(manifest.read_text(encoding="utf-8")).get("signature", {}).get("camera", "unknown")
    coordinate = dict(schema="hhi_coordinate_v1", source_job=str(job), camera_mode=camera_mode,
                      motion_source="A/B smpl_params_incam; camera-space XYZ, frame-synchronized at 30 fps",
                      shared_camera_frame=True, static_camera_assumed=(camera_mode == "static"),
                      shared_world_validated=False,
                      camera_axes="x right, y down, z forward; metres if source model scale is metric",
                      T_shared_camera_from_incam=np.eye(4).tolist(),
                      ground_plane={"status": "unestimated", "normal": None, "offset": None},
                      shared_ground_validated=False, relative_depth_validated=False,
                      warning="Identity camera transform gives one camera reference only. For moving camera it changes each frame; for static camera it is fixed but not ground aligned. global_display_alignment.json is display-only and must not be used as shared-world calibration.")
    (outdir / "coordinate_meta.json").write_text(json.dumps(coordinate, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved aggregate and split quality files in", outdir, "frames", n)
    for person in "AB":
        values = result[f"{person}_root_angle_step_deg"]
        print(person, "top root-angle steps (frame, deg):",
              [(int(i), round(float(values[i]), 2)) for i in np.argsort(values)[-6:][::-1]])


if __name__ == "__main__":
    main()
