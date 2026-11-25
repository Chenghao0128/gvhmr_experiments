"""Package a reviewed girlhug result for the Part A -> Part B interface.

Requires a separately generated quality.npz. Creates a new delivery directory;
never changes the source reconstruction job.
"""
import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def video_meta(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        return dict(path=str(path.resolve()), frames=frames, fps=fps,
                    width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    duration_seconds=frames/fps)
    finally:
        capture.release()


def copy_required(source, target):
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", required=True, type=Path)
    p.add_argument("--quality-dir", required=True, type=Path)
    p.add_argument("--source-video", required=True, type=Path)
    p.add_argument("--plane-diagnosis", required=True, type=Path)
    p.add_argument("--audit", required=True, type=Path)
    p.add_argument("--segment-audit", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args()
    job, quality, output = args.job.resolve(), args.quality_dir.resolve(), args.output_dir.resolve()
    if output.exists() or output in (job, quality) or job in output.parents:
        raise ValueError("Delivery output must be a fresh directory outside source jobs")
    alignment_path = job / "global_display_alignment.json"
    alignment = json.loads(alignment_path.read_text(encoding="utf-8"))
    if alignment.get("source") != "smpl_params_incam for both people":
        raise ValueError("Source job is not a shared-incam render")
    if not alignment.get("ground_plane_source"):
        raise ValueError("Source job has no fitted candidate ground plane")
    row_rotation = np.asarray(alignment["camera_to_display_row_vectors"], dtype=np.float32)
    offset = np.asarray(alignment["common_display_offset"], dtype=np.float32)
    if row_rotation.shape != (3, 3) or not np.allclose(row_rotation.T@row_rotation, np.eye(3), atol=1e-5):
        raise ValueError("Invalid camera-to-world rotation")
    if np.linalg.det(row_rotation) < 0.999:
        raise ValueError("Camera-to-world transform contains reflection")
    column_rotation = row_rotation.T
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = column_rotation
    transform[:3, 3] = -offset
    inverse = np.linalg.inv(transform).astype(np.float32)
    predictions = {}
    n = None
    motion = dict(schema=np.asarray("hhi_motion_v1"), fps=np.asarray(30., np.float32),
                  coordinate_frame=np.asarray("shared_ground_y_up_metric_candidate"),
                  T_shared_ground_from_camera=transform,
                  T_camera_from_shared_ground=inverse)
    for person in "AB":
        path = job / f"person_{person}/input_30fps/hmr4d_results.pt"
        predictions[person] = torch.load(path, map_location="cpu", weights_only=False)
        params = predictions[person]["smpl_params_incam"]
        size = len(params["transl"])
        if n is None:
            n = size
        elif size != n:
            raise ValueError("A/B frame count mismatch")
        orient_camera = axis_angle_to_matrix(params["global_orient"].float())
        orient_world = torch.from_numpy(column_rotation)[None] @ orient_camera
        transl_camera = params["transl"].numpy().astype(np.float32)
        transl_world = transl_camera@row_rotation - offset
        motion[f"{person}_body_pose"] = params["body_pose"].numpy().astype(np.float32)
        motion[f"{person}_betas"] = params["betas"].numpy().astype(np.float32)
        motion[f"{person}_global_orient_camera"] = params["global_orient"].numpy().astype(np.float32)
        motion[f"{person}_transl_camera"] = transl_camera
        motion[f"{person}_global_orient_world"] = matrix_to_axis_angle(orient_world).numpy().astype(np.float32)
        motion[f"{person}_transl_world"] = transl_world
    if n != 397:
        raise ValueError(f"Expected 397 processed frames, got {n}")
    if not torch.allclose(predictions["A"]["K_fullimg"], predictions["B"]["K_fullimg"]):
        raise ValueError("A/B intrinsics differ")
    motion["frame"] = np.arange(n, dtype=np.int32)
    motion["time_seconds"] = np.arange(n, dtype=np.float32)/30
    motion["K_fullimg"] = predictions["A"]["K_fullimg"].numpy().astype(np.float32)
    motion["relative_root_B_minus_A_world"] = motion["B_transl_world"] - motion["A_transl_world"]
    output.mkdir(parents=True)
    np.savez_compressed(output / "motion.npz", **motion)
    copy_required(quality / "quality.npz", output / "quality.npz")
    copy_required(quality / "quality_meta.json", output / "quality_meta.json")
    preview_map = {
        "dual_incam.mp4": "preview_original_overlay.mp4",
        "dual_global.mp4": "preview_shared_ground.mp4",
        f"{job.name}_incam_global.mp4": "preview_side_by_side.mp4",
    }
    for source_name, target_name in preview_map.items():
        copy_required(job / source_name, output / target_name)
    diagnostics = output / "diagnostics"
    diagnostic_map = {
        args.plane_diagnosis.resolve() / "ground_plane_diagnosis.json": "ground_plane_diagnosis.json",
        args.plane_diagnosis.resolve() / "ground_plane_foot_heights.csv": "ground_plane_foot_heights.csv",
        args.audit.resolve(): "v07_audit.json",
        args.segment_audit.resolve(): "v07_segment_audit.json",
        job / "root_selection_report.json": "root_selection_report.json",
    }
    for source, name in diagnostic_map.items():
        copy_required(source, diagnostics / name)
    plane = json.loads((args.plane_diagnosis.resolve() / "ground_plane_diagnosis.json").read_text())
    transform_meta = dict(schema="hhi_shared_ground_transform_v1",
                          source_camera_frame="GVHMR smpl_params_incam: x right, y down, z forward",
                          target_frame="shared candidate ground: x/z horizontal, y up, metres",
                          ground_plane_camera_y_equals_a_x_plus_b_z_plus_c=plane["plane_camera_y_equals_a_x_plus_b_z_plus_c"],
                          plane_tilt_degrees=plane["tilt_degrees"],
                          T_shared_ground_from_camera=transform.tolist(),
                          T_camera_from_shared_ground=inverse.tolist(),
                          row_vector_formula="p_shared = p_camera @ R_row - common_display_offset",
                          R_row=row_rotation.tolist(), common_display_offset=offset.tolist(),
                          application="The exact same rigid transform is applied to A and B for every frame; their relative positions are preserved after the v07 root correction.",
                          validation="Candidate plane fitted from predicted stable/high-confidence foot points; not independently calibrated from scene geometry.",
                          not_the_old_method="No independent first-frame rigid alignment of two smpl_params_global trajectories is used.")
    (output / "shared_ground_transform.json").write_text(json.dumps(transform_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    with np.load(output / "quality.npz", allow_pickle=False) as qdata:
        fields = sorted(qdata.files)
        source_counts = {p: dict(Counter(qdata[f"{p}_box_source"].tolist())) for p in "AB"}
        if len(qdata["frame"]) != n:
            raise ValueError("Quality/motion frame count mismatch")
        required = ["box_iou", "A_box_source", "B_box_source", "A_confidence_arms",
                    "B_confidence_arms", "A_confidence_torso", "B_confidence_torso",
                    "A_reprojection_median_px", "B_reprojection_median_px",
                    "A_reprojection_per_joint_px", "B_reprojection_per_joint_px"]
        missing = [name for name in required if name not in qdata]
        if missing:
            raise ValueError(f"Quality file misses required fields: {missing}")
    original_meta = video_meta(args.source_video.resolve())
    processed_meta = video_meta(job / "input_30fps.mp4")
    metadata = dict(schema="hhi_partb_delivery_v1", sample_id="girlhug",
                    version="v08_delivery_from_v07", frame_count=n, fps=30,
                    identities={"A":"black dress; orange preview; junior calls B (generated)",
                                "B":"cream dress; blue preview; junior calls A (fixed reference)"},
                    videos={"original":original_meta,"processed":processed_meta,
                            "frame_mapping":"processed_time = processed_frame/30; original_frame ~= round(processed_time*original_fps)"},
                    motion_file="motion.npz", quality_file="quality.npz",
                    transform_file="shared_ground_transform.json",
                    quality_fields=fields, box_source_counts=source_counts,
                    modification_history=[
                        "cream B ViTPose confidence was invalidated for processed frames 115:146 before its diagnostic rerun; those scores remain zero in quality.npz",
                        "black A right shoulder/elbow pose optimized on processed frames 78:103 with maximum axis-angle component change 0.6 rad",
                        "cream B root translation uses conservative alpha=0.8 correction on processed frames 25:111",
                        "shared candidate ground transform is common to both people and constant over time"],
                    known_limits=[
                        "f25-49 remains low quality: ground penetration and body reprojection tail remain elevated",
                        "candidate ground is inferred from predicted feet rather than external camera/scene calibration",
                        "quality metrics are diagnostics, not calibrated probabilities; wrong-person 2D points can still appear confident",
                        "v07 changes junior's fixed cream reference root on f25-110, so earlier Kimodo outputs require revalidation"],
                    delivery_status="candidate_for_PartB_with_masks_and_known_limits; visual review required")
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    readme = """# girlhug v08 Part B delivery\n\n- `motion.npz`: A/B SMPL motion in camera and shared candidate-ground coordinates.\n- `quality.npz`: per-frame tracking provenance, ViTPose confidence, box IoU and 3D-to-2D reprojection diagnostics.\n- `quality_meta.json`: field semantics and limitations.\n- `metadata.json`: identity, frame mapping, modification history and known limitations.\n- `shared_ground_transform.json`: shared transform and ground convention.\n- `preview_original_overlay.mp4`: meshes over the processed original video.\n- `preview_shared_ground.mp4`: shared candidate-ground visualization.\n- `preview_side_by_side.mp4`: combined review video.\n- `diagnostics/`: ground, audit, segment and root-selection evidence.\n\nThis is a candidate delivery. Frames 25-49 remain low quality and should be masked or separately repaired.\n"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    manifest = []
    for path in sorted(p for p in output.rglob("*") if p.is_file() and p.name != "manifest.json"):
        manifest.append(dict(path=path.relative_to(output).as_posix(), bytes=path.stat().st_size,
                             sha256=sha256(path)))
    (output / "manifest.json").write_text(json.dumps({"schema":"hhi_delivery_manifest_v1","files":manifest}, indent=2), encoding="utf-8")
    print("Saved delivery", output)
    print("frames", n, "box sources", source_counts)
    for item in manifest:
        print(item["path"], item["bytes"])


if __name__ == "__main__":
    main()
