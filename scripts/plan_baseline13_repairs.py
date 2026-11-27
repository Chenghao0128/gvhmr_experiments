"""Plan evidence-backed repair candidates for the first 13 GVHMR jobs.

Read-only. Uses the existing pilot report, per-frame quality and original
ViTPose caches. It does not edit any input motion or infer identity from IoU.
Run from the GVHMR root in the gvhmr environment.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def intervals(mask):
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return [[int(group[0]), int(group[-1]) + 1] for group in groups]


def per_person(job, label):
    base = job / f"person_{label}" / "input_30fps" / "preprocess" / "vitpose.pt"
    value = torch.load(base, map_location="cpu", weights_only=False)
    if value.ndim != 3 or tuple(value.shape[1:]) != (17, 3):
        raise ValueError(f"Unexpected ViTPose shape in {base}: {tuple(value.shape)}")
    return value.numpy()


def propose(row, quality_root, max_gap):
    job = Path(row["selected"]["job"])
    file = quality_root / row["selected"]["job_id"] / "quality" / "quality.npz"
    a, b = per_person(job, "A"), per_person(job, "B")
    if a.shape != b.shape:
        raise ValueError(f"A/B ViTPose length mismatch: {job}")
    with np.load(file, allow_pickle=False) as q:
        if len(q["frame"]) != len(a):
            raise ValueError(f"Quality/video length mismatch: {job}")
        angle = {p: q[f"{p}_root_angle_step_deg"].copy() for p in "AB"}
        reproj = {p: q[f"{p}_reprojection_median_px"].copy() for p in "AB"}
        source = {p: q[f"{p}_box_source"].copy() for p in "AB"}
        overlap = q["box_iou"].copy()

    # Torso duplicates are a warning, not an identity verdict. Two people's
    # wrists can genuinely meet; shoulders and hips are more discriminative.
    joints = [5, 6, 11, 12]
    distance = np.linalg.norm(a[:, joints, :2] - b[:, joints, :2], axis=-1)
    visible = (a[:, joints, 2] >= .4) & (b[:, joints, 2] >= .4)
    close = (distance < 15) & visible
    duplicate = ((close[:, 0] & close[:, 1]) |
                 ((close.sum(axis=1) >= 3) & (visible.sum(axis=1) >= 3)))
    # Include short holes within a duplicate stretch as a single review region.
    duplicate_windows = intervals(duplicate)
    merged = []
    for start, end in duplicate_windows:
        if merged and start - merged[-1][1] <= 2:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    duplicate_windows = merged

    suspects = []
    for start, end in duplicate_windows:
        left, right = max(0, start - 2), min(len(a), end + 2)
        peak = {p: round(float(np.nanmax(angle[p][left:right])), 2) for p in "AB"}
        both_direct = all(np.all(source[p][start:end] == "detected") for p in "AB")
        duration = end - start
        suspects.append(dict(
            start_frame=start, stop_frame_exclusive=end, frames=duration,
            review_start_frame=max(0, start - 1),
            review_stop_frame_exclusive=min(len(a), end + 2),
            shoulder_hip_duplicate=True, both_boxes_direct=bool(both_direct),
            adjacent_root_angle_peak_deg=peak,
            action=("inspect_pose_owner_then_trial_mask" if duration <= max_gap
                    and both_direct else "identity_or_occlusion_review_first"),
            note="Duplicate range is not a mask range. Inspect boundary frames, including one-sided mixed poses, and identify the wrong person before editing.",
        ))

    root_spikes = {}
    for p in "AB":
        valid = np.isfinite(angle[p]) & (angle[p] >= 15)
        root_spikes[p] = [dict(frame=int(i), angle_deg=round(float(angle[p][i]), 2),
                               reprojection_px=(round(float(reproj[p][i]), 2)
                                                if np.isfinite(reproj[p][i]) else None))
                          for i in np.flatnonzero(valid)]
    gaps = {p: intervals(source[p] != "detected") for p in "AB"}
    longest = {p: max((end - start for start, end in gaps[p]), default=0) for p in "AB"}
    route = row["route"]
    if max(longest.values()) >= 30 or route == "identity_review_first":
        priority = "track_identity_first"
    elif suspects or any(root_spikes.values()):
        priority = "pose_input_then_motion_trial"
    elif route in {"shared_contact_review", "local_arm_review"}:
        priority = "shared_geometry_or_local_pose_review"
    else:
        priority = route
    return dict(source=row["source"], job_id=row["selected"]["job_id"],
                source_job=str(job), original_route=route, priority=priority,
                review_flags=sorted(set((["camera_review_first"] if route == "camera_review_first" else [])
                                        + (["long_tracking_gap"] if max(longest.values()) >= 30 else []))),
                camera_setting=row["selected"]["camera_setting"], frames=len(a),
                longest_non_detected_frames=longest, duplicate_torso_windows=suspects,
                root_angle_spikes_over_15deg=root_spikes,
                box_iou_median=float(np.median(overlap)),
                world_status="unvalidated; independent global display is not a shared world")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--short-gap-max-frames", type=int, default=30)
    args = parser.parse_args()
    rows = json.loads(args.pilot_report.read_text(encoding="utf-8"))
    quality_root = args.pilot_report.parent
    if args.short_gap_max_frames < 1:
        parser.error("--short-gap-max-frames must be positive")
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}")
    result = []
    for row in rows:
        if row.get("quality_status") != "done" or not row.get("selected"):
            result.append(dict(source=row["source"], priority="missing_quality"))
            continue
        item = propose(row, quality_root, args.short_gap_max_frames)
        result.append(item)
        print(item["job_id"], item["priority"], "duplicate_windows",
              [(x["start_frame"], x["stop_frame_exclusive"])
               for x in item["duplicate_torso_windows"]], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"schema": "baseline13_repair_plan_v01",
                                       "frame_ranges": "half-open [start, stop)",
                                       "items": result}, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print("Saved", args.output, "for", len(result), "sources")


if __name__ == "__main__":
    main()
