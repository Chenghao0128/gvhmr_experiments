"""Build shared-camera/global motion candidates for the complete first-13 cohort.

Static cameras: both GVHMR incam predictions already share one camera frame.
Moving cameras: A's incam-to-global root pose supplies the SAME per-frame rigid
transform for A and B. This is an A-anchored candidate, not calibrated world
motion. Never mix separately inferred A/B GVHMR global trajectories.

Blocked identity/camera cases are recorded, not silently exported. No input
file is modified. No floor or contact correction is claimed.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def orient_steps(rotations):
    delta = rotations[1:] @ rotations[:-1].transpose(-1, -2)
    c = ((delta.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    return torch.rad2deg(torch.acos(c)).numpy()


def build(row, item, destination):
    job = Path(row["selected"]["job"])
    pred = {}
    for p in "AB":
        pred[p] = torch.load(job / f"person_{p}/input_30fps/hmr4d_results.pt",
                             map_location="cpu", weights_only=False)
    a, b = (pred[p]["smpl_params_incam"] for p in "AB")
    n = len(a["transl"])
    if n != len(b["transl"]) or not torch.allclose(pred["A"]["K_fullimg"], pred["B"]["K_fullimg"]):
        raise ValueError("A/B frames or camera intrinsics differ")
    camera = row["selected"]["camera_setting"]
    if camera == "static":
        r = torch.eye(3).expand(n, 3, 3).clone()
        t = torch.zeros((n, 3))
        frame = "shared_static_camera_y_down"
        anchor = "no external world origin or floor"
    elif camera == "moving":
        ag = pred["A"]["smpl_params_global"]
        if len(ag["transl"]) != n:
            raise ValueError("A global and incam lengths differ")
        rc = axis_angle_to_matrix(a["global_orient"].float())
        rg = axis_angle_to_matrix(ag["global_orient"].float())
        r = rg @ rc.transpose(-1, -2)
        t = ag["transl"].float() - (r @ a["transl"].float()[..., None]).squeeze(-1)
        frame = "A_anchored_GVHMR_global_candidate"
        anchor = "A inferred global root, not independently calibrated camera motion"
    else:
        raise ValueError(f"Unexpected camera setting: {camera}")
    if not torch.isfinite(r).all() or not torch.isfinite(t).all():
        raise ValueError("Non-finite candidate camera transform")
    transform = torch.eye(4).expand(n, 4, 4).clone()
    transform[:, :3, :3] = r
    transform[:, :3, 3] = t
    motion = {"frame": np.arange(n, dtype=np.int32), "fps": np.asarray(30., np.float32),
              "T_candidate_from_camera": transform.numpy(),
              "K_fullimg": pred["A"]["K_fullimg"].numpy()}
    for p, params in (("A", a), ("B", b)):
        root = params["transl"].float()
        rotation = axis_angle_to_matrix(params["global_orient"].float())
        world_root = (r @ root[..., None]).squeeze(-1) + t
        world_rotation = r @ rotation
        motion[f"{p}_transl"] = world_root.numpy()
        motion[f"{p}_global_orient"] = matrix_to_axis_angle(world_rotation).numpy()
        motion[f"{p}_body_pose"] = params["body_pose"].numpy()
        motion[f"{p}_betas"] = params["betas"].numpy()
    cam_distance = torch.linalg.vector_norm(a["transl"] - b["transl"], dim=-1)
    shared_distance = torch.linalg.vector_norm(
        torch.from_numpy(motion["A_transl"] - motion["B_transl"]), dim=-1)
    distance_error = float((cam_distance - shared_distance).abs().max())
    step_r = orient_steps(r)
    step_t = torch.linalg.vector_norm(t[1:] - t[:-1], dim=-1).numpy()
    output = destination / row["selected"]["job_id"]
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "shared_candidate_motion.npz", **motion)
    report = dict(source_job=str(job), frames=n, camera_setting=camera,
                  coordinate_frame=frame, camera_transform_anchor=anchor,
                  relative_root_distance_max_rigid_error_m=distance_error,
                  transform_rotation_step_p95_deg=float(np.percentile(step_r, 95)),
                  transform_rotation_step_max_deg=float(np.max(step_r)),
                  transform_translation_step_p95_m=float(np.percentile(step_t, 95)),
                  transform_translation_step_max_m=float(np.max(step_t)),
                  longest_non_detected_frames=item["longest_non_detected_frames"],
                  status="diagnostic_candidate_only", ground_validated=False,
                  relative_depth_validated=False, contact_validated=False,
                  warning="Static: shared camera is not a surveyed floor. Moving: A's inferred global may drift or jump. An identical rigid transform preserves incam relative geometry but cannot repair an incorrect incam depth, body pose or contact.")
    (output / "candidate_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-report", required=True, type=Path)
    parser.add_argument("--repair-plan", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    rows = load_json(args.pilot_report)
    plan = {i["job_id"]: i for i in load_json(args.repair_plan)["items"] if "job_id" in i}
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    summary = []
    for row in rows:
        if not row.get("selected") or row.get("quality_status") != "done":
            summary.append(dict(source=row["source"], status="blocked_missing_baseline"))
            continue
        ident = row["selected"]["job_id"]
        item = plan[ident]
        longest = item["longest_non_detected_frames"]
        if row["route"] in ("identity_review_first", "camera_review_first", "review_both_persons_entry") \
                or max(longest.values()) >= 30:
            summary.append(dict(job_id=ident, status="blocked_identity_or_camera_review",
                                route=row["route"], longest_non_detected_frames=longest))
            continue
        try:
            report = build(row, item, root)
            summary.append(dict(job_id=ident, status="candidate_generated", route=row["route"],
                                camera=row["selected"]["camera_setting"],
                                transform_rotation_step_max_deg=report["transform_rotation_step_max_deg"]))
        except Exception as exc:
            summary.append(dict(job_id=ident, status="failed", error=str(exc)))
        (root / "run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(ident, summary[-1]["status"], flush=True)
    if len(summary) != 13:
        raise ValueError(f"Expected 13 sources; found {len(summary)}")
    (root / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (root / "candidate_queue.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["job_id", "status", "route", "camera", "transform_rotation_step_max_deg", "error"])
        for item in summary:
            writer.writerow([item.get(k, "") for k in ("job_id", "status", "route", "camera",
                                                         "transform_rotation_step_max_deg", "error")])
    print("Cohort:", dict(Counter(i["status"] for i in summary)), flush=True)


if __name__ == "__main__":
    main()
