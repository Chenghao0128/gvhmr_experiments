"""Audit all 13 baseline HHI clips and any isolated pose trial as one cohort.

This is a quality gate and work queue, not a learned quality score. It reads
existing files and never changes a prediction or promotes a candidate.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def finite_summary(values):
    good = np.asarray(values)[np.isfinite(values)]
    if not len(good):
        return {"median": None, "p95": None, "valid": 0}
    return {"median": round(float(np.median(good)), 3),
            "p95": round(float(np.percentile(good, 95)), 3), "valid": int(len(good))}


def quality(path):
    with np.load(path, allow_pickle=False) as q:
        n = len(q["frame"])
        people = {}
        for p in "AB":
            sources = q[f"{p}_box_source"]
            angle = q[f"{p}_root_angle_step_deg"]
            people[p] = dict(
                detected_fraction=round(float(np.mean(sources == "detected")), 4),
                max_root_angle_step_deg=round(float(np.nanmax(angle)), 3),
                root_spike_frames_30deg=np.flatnonzero(angle >= 30).astype(int).tolist(),
                torso_score=finite_summary(q[f"{p}_confidence_torso"]),
                reprojection_px=finite_summary(q[f"{p}_reprojection_median_px"]),
            )
        return n, people


def summarize_candidate(item, candidate_roots):
    ident = item["job_id"]
    found = []
    for root in candidate_roots:
        job = root / ident
        audit = job / "pose_trial_audit.json"
        if not audit.is_file():
            continue
        quality_path = root / "quality" / ident / "quality.npz"
        info = read(audit)
        candidate = dict(job=str(job), audit=str(audit),
                         numeric_gate=info.get("numeric_gate", "not_computed"),
                         gate_failures=info.get("gate_failures", []),
                         windows=info.get("windows", []),
                         rendered=(job / "dual_incam.mp4").is_file())
        if quality_path.is_file():
            n, people = quality(quality_path)
            candidate["frames"] = n
            candidate["people"] = people
        found.append(candidate)
    return found


def select_status(route, candidates, longest, baseline, duplicate_windows):
    if route == "camera_review_first":
        return "blocked_camera_and_tracking_review" if max(longest.values()) >= 30 else "blocked_camera_assumption"
    if route == "identity_review_first" or max(longest.values()) >= 30:
        return "blocked_track_identity"
    if any(c.get("numeric_gate") == "PASS_REQUIRES_VISUAL_REVIEW" for c in candidates):
        return "candidate_requires_visual_review"
    if candidates:
        return "candidate_failed_or_incomplete"
    if duplicate_windows or any(baseline[p]["root_spike_frames_30deg"] for p in "AB"):
        return "pose_input_review"
    if route == "limited_lower_body_observation":
        return "limited_observation"
    return "geometry_or_local_motion_review"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-report", required=True, type=Path)
    parser.add_argument("--repair-plan", required=True, type=Path)
    parser.add_argument("--candidate-root", action="append", type=Path, default=[])
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = read(args.pilot_report)
    plan = {i["job_id"]: i for i in read(args.repair_plan)["items"] if "job_id" in i}
    result = []
    for row in rows:
        if row.get("quality_status") != "done":
            result.append(dict(source=row["source"], status="missing_baseline_quality"))
            continue
        ident = row["selected"]["job_id"]
        if ident not in plan:
            raise ValueError(f"No repair plan entry for {ident}")
        qpath = args.pilot_report.parent / ident / "quality" / "quality.npz"
        n, baseline = quality(qpath)
        item = plan[ident]
        longest = item["longest_non_detected_frames"]
        windows = item["duplicate_torso_windows"]
        candidates = summarize_candidate(item, args.candidate_root)
        status = select_status(row["route"], candidates, longest, baseline, windows)
        result.append(dict(job_id=ident, source=row["source"], route=row["route"],
                           camera=row["selected"]["camera_setting"], frames=n,
                           status=status, longest_non_detected_frames=longest,
                           duplicate_torso_windows=windows, baseline=baseline,
                           candidates=candidates,
                           warning="No candidate is automatically accepted; shared world and contact need separate evaluation."))
        print(ident, status, "candidates", len(candidates), flush=True)
    if len(result) != 13:
        raise ValueError(f"Expected 13 entries, got {len(result)}")
    counts = dict(Counter(i["status"] for i in result))
    (out / "cohort_audit.json").write_text(
        json.dumps({"schema": "baseline13_cohort_audit_v01", "counts": counts,
                    "items": result}, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "cohort_queue.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["job_id", "route", "camera", "status", "longest_gap_A", "longest_gap_B",
                         "A_max_angle_deg", "B_max_angle_deg", "A_reprojection_p95_px",
                         "B_reprojection_p95_px", "candidate_count", "candidate_gate"])
        for i in result:
            if "job_id" not in i:
                writer.writerow([i["source"], "", "", i["status"]])
                continue
            writer.writerow([i["job_id"], i["route"], i["camera"], i["status"],
                             i["longest_non_detected_frames"]["A"],
                             i["longest_non_detected_frames"]["B"],
                             i["baseline"]["A"]["max_root_angle_step_deg"],
                             i["baseline"]["B"]["max_root_angle_step_deg"],
                             i["baseline"]["A"]["reprojection_px"]["p95"],
                             i["baseline"]["B"]["reprojection_px"]["p95"],
                             len(i["candidates"]),
                             ";".join(c["numeric_gate"] for c in i["candidates"])])
    print("Cohort statuses:", counts, "\nSaved", out, flush=True)


if __name__ == "__main__":
    main()
