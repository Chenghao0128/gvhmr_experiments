"""Package a freshly rebuilt girlhug job for Part B delivery."""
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


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def copy_file(source, target):
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {path}")
        frames, fps = int(cap.get(7)), float(cap.get(5))
        return dict(path=str(path.resolve()), frames=frames, fps=fps,
                    width=int(cap.get(3)), height=int(cap.get(4)),
                    duration_seconds=frames/fps)
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job", required=True, type=Path)
    p.add_argument("--baseline-job", type=Path,
                   help="Fresh, unmasked run used to include original ViTPose wrists")
    p.add_argument("--quality-dir", required=True, type=Path)
    p.add_argument("--source-video", required=True, type=Path)
    p.add_argument("--plane-dir", required=True, type=Path)
    p.add_argument("--audit-json", required=True, type=Path)
    p.add_argument("--segment-audit-json", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args()
    job, quality, output = args.job.resolve(), args.quality_dir.resolve(), args.output_dir.resolve()
    if output.exists() or output in (job, quality) or job in output.parents:
        raise ValueError("Output must be a fresh directory outside the source job")
    alignment = json.loads((job / "global_display_alignment.json").read_text())
    if alignment.get("source") != "smpl_params_incam for both people" or not alignment.get("ground_plane_source"):
        raise ValueError("Job is missing a shared-incam candidate-ground render")
    row_rotation = np.asarray(alignment["camera_to_display_row_vectors"], dtype=np.float32)
    offset = np.asarray(alignment["common_display_offset"], dtype=np.float32)
    if not np.allclose(row_rotation.T@row_rotation, np.eye(3), atol=1e-5) or np.linalg.det(row_rotation) < .999:
        raise ValueError("Invalid proper rigid rotation")
    prediction = {person: torch.load(job / f"person_{person}/input_30fps/hmr4d_results.pt",
                                      map_location="cpu", weights_only=False) for person in "AB"}
    n = len(prediction["A"]["smpl_params_incam"]["transl"])
    if n != 397 or len(prediction["B"]["smpl_params_incam"]["transl"]) != n:
        raise ValueError("Expected 397 synchronized A/B frames")
    if not torch.allclose(prediction["A"]["K_fullimg"], prediction["B"]["K_fullimg"]):
        raise ValueError("A/B intrinsics differ")
    column_rotation = torch.from_numpy(row_rotation.T)
    motion = dict(schema=np.asarray("hhi_motion_v1"), frame=np.arange(n, dtype=np.int32),
                  time_seconds=np.arange(n, dtype=np.float32)/30, fps=np.asarray(30, np.float32),
                  K_fullimg=prediction["A"]["K_fullimg"].numpy().astype(np.float32),
                  coordinate_frame=np.asarray("shared_candidate_ground_y_up"))
    for person in "AB":
        params = prediction[person]["smpl_params_incam"]
        camera_rotation = axis_angle_to_matrix(params["global_orient"].float())
        world_rotation = column_rotation[None]@camera_rotation
        camera_translation = params["transl"].numpy().astype(np.float32)
        motion[f"{person}_body_pose"] = params["body_pose"].numpy().astype(np.float32)
        motion[f"{person}_betas"] = params["betas"].numpy().astype(np.float32)
        motion[f"{person}_global_orient_camera"] = params["global_orient"].numpy().astype(np.float32)
        motion[f"{person}_transl_camera"] = camera_translation
        motion[f"{person}_global_orient_world"] = matrix_to_axis_angle(world_rotation).numpy().astype(np.float32)
        motion[f"{person}_transl_world"] = camera_translation@row_rotation - offset
    motion["relative_root_B_minus_A_world"] = motion["B_transl_world"] - motion["A_transl_world"]
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = row_rotation.T
    transform[:3, 3] = -offset
    motion["T_world_from_camera"] = transform
    output.mkdir(parents=True)
    np.savez_compressed(output / "motion.npz", **motion)
    copy_file(quality / "quality.npz", output / "quality.npz")
    copy_file(quality / "quality_meta.json", output / "quality_meta.json")
    for name in ("tracking_source.npz", "vitpose_confidence.npz", "box_iou.npz",
                 "reprojection_error.npz", "quality_files.json"):
        copy_file(quality / name, output / name)
    previews = {"dual_incam.mp4":"preview_original_overlay.mp4",
                "dual_global.mp4":"preview_shared_ground.mp4",
                f"{job.name}_incam_global.mp4":"preview_side_by_side.mp4"}
    for source_name, target_name in previews.items():
        copy_file(job / source_name, output / target_name)
    diagnostic_files = {
        args.plane_dir.resolve()/"ground_plane_diagnosis.json":"ground_plane_diagnosis.json",
        args.plane_dir.resolve()/"ground_plane_foot_heights.csv":"ground_plane_foot_heights.csv",
        args.audit_json.resolve():"v07_method_audit.json",
        args.segment_audit_json.resolve():"v07_method_segment_audit.json",
        job/"root_selection_report.json":"root_selection_report.json"}
    for source, name in diagnostic_files.items():
        copy_file(source, output/"diagnostics"/name)
    plane = json.loads((args.plane_dir.resolve()/"ground_plane_diagnosis.json").read_text())
    root_selection = json.loads((job/"root_selection_report.json").read_text())
    selected_alpha = root_selection.get("selected", {}).get("alpha")
    if selected_alpha is None:
        raise ValueError("Fresh rebuild has no accepted conservative root coefficient")
    transform_meta = dict(schema="hhi_shared_ground_transform_v1",
        source_frame="GVHMR incam: x right, y down, z forward, metres",
        target_frame="shared candidate ground: y up, ground Y=0, metres",
        plane_camera_y_equals_a_x_plus_b_z_plus_c=plane["plane_camera_y_equals_a_x_plus_b_z_plus_c"],
        T_world_from_camera=transform.tolist(), row_vector_formula="p_world = p_camera @ R_row - offset",
        R_row=row_rotation.tolist(), offset=offset.tolist(),
        rule="Both people receive exactly the same constant rigid transform. Relative root position is preserved from their synchronized incam predictions.",
        old_method_not_used="No independent first-frame alignment of A/B smpl_params_global trajectories.",
        limitation="Ground plane is fitted from reconstructed feet, not external camera/scene calibration.")
    (output/"shared_ground_transform.json").write_text(json.dumps(transform_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    with np.load(output/"quality.npz", allow_pickle=False) as q:
        required = ["A_box_source","B_box_source","A_confidence_arms","B_confidence_arms",
                    "A_confidence_torso","B_confidence_torso","box_iou",
                    "A_reprojection_median_px","B_reprojection_median_px",
                    "A_reprojection_per_joint_px","B_reprojection_per_joint_px"]
        missing = [name for name in required if name not in q]
        if missing or len(q["frame"]) != n:
            raise ValueError(f"Incomplete quality file: {missing}")
        fields = sorted(q.files)
        source_counts = {person:dict(Counter(q[f"{person}_box_source"].tolist())) for person in "AB"}
    metadata = dict(schema="hhi_partb_delivery_v1", sample_id="girlhug", version="v08_fresh_rebuild_v07_method",
        frame_count=n, fps=30,
        identities={"A":"black dress, orange preview, junior B/generated",
                    "B":"cream dress, blue preview, junior A/fixed reference"},
        original_video=video_info(args.source_video.resolve()), processed_video=video_info(job/"input_30fps.mp4"),
        frame_mapping="time=processed_frame/30; original_frame��round(time*original_fps)",
        files={"motion":"motion.npz", "quality_aggregate":"quality.npz",
               "tracking_source":"tracking_source.npz",
               "vitpose_confidence":"vitpose_confidence.npz",
               "box_iou":"box_iou.npz",
               "reprojection_error":"reprojection_error.npz",
               "quality_schema":"quality_files.json",
               "transform":"shared_ground_transform.json"},
        quality_fields=fields, box_source_counts=source_counts,
        selected_root_correction_alpha=selected_alpha,
        method=["fresh static-camera GVHMR reconstruction from original video",
                "cream B invalid 2D observations suppressed on processed f115:145 and B rerun",
                "black A right shoulder/elbow local correction on f78:102, axis-angle component cap 0.6 rad",
                "one candidate ground plane fitted to reliable reconstructed feet",
                f"cream B conservative root correction alpha={selected_alpha} selected by the v07 numeric gate",
                "one constant camera-to-ground rigid transform applied equally to A and B"],
        known_limits=["f25-49 remains a low-quality interval and should be masked/reviewed",
                      "candidate ground is not external metric calibration",
                      "quality scores are diagnostic values, not calibrated probabilities",
                      "the rebuilt cream reference differs from earlier Kimodo input and must be revalidated"],
        status="Part B candidate with masks and known limitations; visual review required")
    wrist_note = ""
    if args.baseline_job is not None:
        from export_vitpose_wrists import build_payload

        wrist_name = "vitpose_wrists.npz"
        wrists = build_payload(output, args.baseline_job.resolve(), job, metadata["processed_video"])
        np.savez_compressed(output / wrist_name, **wrists)
        metadata["files"]["vitpose_wrists"] = wrist_name
        wrist_note = (
            "- `vitpose_wrists.npz`: original A/B left/right wrist XY in processed image pixels, "
            "aligned to `motion.npz:K_fullimg`, with raw and effective ViTPose scores.\n"
        )
    (output/"metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (output/"README.md").write_text(
        "# girlhug v08 fresh rebuild delivery\n\n"
        "- `motion.npz`: A/B SMPL motion in camera and shared candidate-ground coordinates.\n"
        "- `quality.npz`: tracking provenance, ViTPose confidence, box IoU, and reprojection error.\n"
        "- `tracking_source.npz`: per-person frame provenance labels.\n"
        "- `vitpose_confidence.npz`: raw COCO17 per-joint ViTPose scores `[T,17]`.\n"
        "- `box_iou.npz`: per-frame box overlap and the filled A/B boxes.\n"
        "- `reprojection_error.npz`: COCO17 per-joint pixel errors and validity masks `[T,17]`.\n"
        "- `quality_files.json`: schemas, joint order, validity rules, and warnings.\n"
        "- `shared_ground_transform.json`: common coordinate and ground convention.\n"
        "- `metadata.json`: identity, method, frame mapping, and limitations.\n"
        "- `preview_*.mp4`: original overlay, shared-ground view, and side-by-side review.\n"
        "- `diagnostics/`: numerical audit evidence.\n" + wrist_note, encoding="utf-8")
    files = []
    for path in sorted(p for p in output.rglob("*") if p.is_file() and p.name != "manifest.json"):
        files.append(dict(path=path.relative_to(output).as_posix(), bytes=path.stat().st_size,
                          sha256=digest(path)))
    (output/"manifest.json").write_text(json.dumps({"schema":"hhi_delivery_manifest_v1","files":files}, indent=2), encoding="utf-8")
    print("Saved delivery", output, "frames", n, "box sources", source_counts)
    for item in files:
        print(item["path"], item["bytes"])


if __name__ == "__main__":
    main()
