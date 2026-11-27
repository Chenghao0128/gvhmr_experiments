"""Run isolated, specified 2D-pose mask trials for first-13 GVHMR jobs.

The input JSON explicitly selects the person and half-open bad-frame ranges.
Nothing is inferred from box overlap or duplicated skeletons alone. Original
video is shared through a read-only symlink; all edited caches are copied.
Run from GVHMR root with the gvhmr environment, one GPU job at a time.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def copy_required(source, target, person):
    target.mkdir(parents=True, exist_ok=False)
    os.symlink((source / "input_30fps.mp4").resolve(), target / "input_30fps.mp4")
    for name in ("tracking_summary.json", "tracking_history.pt", "manifest.json"):
        if (source / name).is_file():
            shutil.copy2(source / name, target / name)
    for p in "AB":
        src = source / f"person_{p}" / "input_30fps"
        dst = target / f"person_{p}" / "input_30fps"
        cache = dst / "preprocess"
        cache.mkdir(parents=True)
        for name in ("bbx.pt", "vitpose.pt", "vit_features.pt", "slam_results.pt"):
            if (src / "preprocess" / name).is_file():
                shutil.copy2(src / "preprocess" / name, cache / name)
        if p != person:
            shutil.copy2(src / "hmr4d_results.pt", dst / "hmr4d_results.pt")


def check_ranges(ranges, n):
    if not ranges:
        raise ValueError("No ranges specified")
    normalized = []
    for pair in ranges:
        if len(pair) != 2:
            raise ValueError(f"Expected [start, stop), got {pair}")
        start, stop = pair
        if not isinstance(start, int) or not isinstance(stop, int) or not 0 <= start < stop <= n:
            raise ValueError(f"Invalid half-open range {pair} for {n} frames")
        if stop - start > 30:
            raise ValueError(f"Range {pair} exceeds 30 frames: review identity or occlusion first")
        normalized.append((start, stop))
    normalized.sort()
    if any(a[1] > b[0] for a, b in zip(normalized, normalized[1:])):
        raise ValueError("Overlapping ranges")
    return normalized


def compare(source, target, person, ranges, output):
    def prediction(root):
        return torch.load(root / f"person_{person}/input_30fps/hmr4d_results.pt",
                          map_location="cpu", weights_only=False)

    old, new = prediction(source), prediction(target)
    from pytorch3d.transforms import axis_angle_to_matrix

    def steps(x):
        rotation = axis_angle_to_matrix(x["smpl_params_incam"]["global_orient"].float())
        delta = rotation[1:] @ rotation[:-1].transpose(-1, -2)
        cosine = ((delta.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
        return np.r_[0, torch.rad2deg(torch.acos(cosine)).numpy()]

    a, b = steps(old), steps(new)
    n = len(a)
    impacted = np.zeros(n, dtype=bool)
    for start, stop in ranges:
        impacted[max(0, start - 2):min(n, stop + 3)] = True
    metrics = []
    for start, stop in ranges:
        sl = slice(max(0, start - 2), min(n, stop + 3))
        metrics.append(dict(range=[start, stop],
                            before_peak_deg=round(float(a[sl].max()), 3),
                            after_peak_deg=round(float(b[sl].max()), 3)))
    old_p = old["smpl_params_incam"]
    new_p = new["smpl_params_incam"]
    root_delta = torch.linalg.vector_norm(old_p["transl"] - new_p["transl"], dim=-1).numpy()
    outside = ~impacted
    report = dict(person=person, windows=metrics,
                  max_root_translation_change_outside_windows_m=round(float(root_delta[outside].max()), 5),
                  max_angle_step_outside_windows_deg=dict(before=round(float(a[outside].max()), 3),
                                                          after=round(float(b[outside].max()), 3)),
                  status="diagnostic_candidate_only",
                  caveats=["Mask interval reprojection is unavailable because keypoint scores are zero.",
                           "A lower angular step is not evidence of correct pose or identity.",
                           "Independent GVHMR global rendering does not validate shared world geometry."])
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def compare_quality(baseline, candidate, person, ranges, audit_path):
    with np.load(baseline, allow_pickle=False) as old, np.load(candidate, allow_pickle=False) as new:
        n = len(new["frame"])
        outside = np.ones(n, dtype=bool)
        for start, stop in ranges:
            outside[start:stop] = False
        key = f"{person}_reprojection_median_px"
        metrics = {}
        for label, values in (("before", old[key]), ("after", new[key])):
            valid = values[outside & np.isfinite(values)]
            metrics[label] = dict(valid_frames=len(valid),
                                  median_px=round(float(np.median(valid)), 3) if len(valid) else None,
                                  p95_px=round(float(np.percentile(valid, 95)), 3) if len(valid) else None)
    audit = load_json(audit_path)
    audit["reprojection_outside_mask"] = metrics
    failures = []
    before, after = metrics["before"], metrics["after"]
    if before["valid_frames"] != after["valid_frames"]:
        failures.append("valid_reprojection_frame_count_changed")
    if before["median_px"] is not None and after["median_px"] is not None:
        if after["median_px"] > before["median_px"] + 1.0:
            failures.append("reprojection_median_worse_over_1px")
        if after["p95_px"] > before["p95_px"] + 0.5:
            failures.append("reprojection_p95_worse_over_0p5px")
    remaining = audit["max_angle_step_outside_windows_deg"]["after"]
    if remaining >= 30:
        failures.append("unresolved_root_angle_step_over_30deg")
    if audit["max_root_translation_change_outside_windows_m"] > 0.05:
        failures.append("root_translation_changed_over_5cm_outside_windows")
    audit["numeric_gate"] = "FAIL" if failures else "PASS_REQUIRES_VISUAL_REVIEW"
    audit["gate_failures"] = failures
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Reprojection outside masked frames:", metrics,
          "gate:", audit["numeric_gate"], failures, flush=True)
    return audit["numeric_gate"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-report", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    spec = load_json(args.spec)
    rows = load_json(args.pilot_report)
    jobs = {r["selected"]["job_id"]: r for r in rows if r.get("selected")}
    if not isinstance(spec.get("trials"), list) or not spec["trials"]:
        parser.error("spec must contain a non-empty trials list")
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=False)
    runner = Path("inputs/batch_hhi/batch_two_person.py").resolve()
    quality = Path("inputs/batch_hhi/export_hhi_quality.py").resolve()
    if not runner.is_file() or not quality.is_file():
        parser.error("Run in GVHMR root with batch_two_person.py and export_hhi_quality.py installed")
    seen = set()
    summary = []
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path.cwd()), env.get("PYTHONPATH")]))
    try:
        for trial in spec["trials"]:
            ident, person = trial["job_id"], trial["person"]
            if ident not in jobs or person not in ("A", "B") or ident in seen:
                raise ValueError(f"Unknown/repeated job or invalid person: {ident} {person}")
            seen.add(ident)
            source = Path(jobs[ident]["selected"]["job"]).resolve()
            if source == output or source in output.parents:
                raise ValueError("Output must not be inside the source job")
            pose_path = source / f"person_{person}/input_30fps/preprocess/vitpose.pt"
            pose = torch.load(pose_path, map_location="cpu", weights_only=False)
            if pose.ndim != 3 or tuple(pose.shape[1:]) != (17, 3):
                raise ValueError(f"Unexpected ViTPose shape: {pose_path}")
            ranges = check_ranges(trial["ranges"], len(pose))
            candidate = output / ident
            record = dict(job_id=ident, person=person, ranges=ranges,
                          baseline_job=str(source), candidate_job=str(candidate), status="preparing")
            summary.append(record)
            (output / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            copy_required(source, candidate, person)
            revised = pose.clone()
            for start, stop in ranges:
                revised[start:stop, :, 2] = 0
            torch.save(revised, candidate / f"person_{person}/input_30fps/preprocess/vitpose.pt")
            camera = jobs[ident]["selected"]["camera_setting"]
            cmd = [sys.executable, str(runner), "--job-dir", str(candidate), "--camera", camera]
            with (candidate / "run.log").open("w", encoding="utf-8") as log:
                subprocess.run(cmd + ["--worker", person], stdout=log, stderr=subprocess.STDOUT,
                               check=True, env=env)
                record["status"] = "inferred"
                if not args.no_render:
                    subprocess.run(cmd + ["--worker", "render"], stdout=log, stderr=subprocess.STDOUT,
                                   check=True, env=env)
                    record["status"] = "rendered"
            compare(source, candidate, person, ranges, candidate / "pose_trial_audit.json")
            quality_dir = output / "quality" / ident
            with (candidate / "quality.log").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, str(quality), "--job", str(candidate),
                                "--output-dir", str(quality_dir)],
                               stdout=log, stderr=subprocess.STDOUT, check=True, env=env)
            baseline_quality = args.pilot_report.parent / ident / "quality" / "quality.npz"
            gate = compare_quality(baseline_quality, quality_dir / "quality.npz", person,
                                   ranges, candidate / "pose_trial_audit.json")
            record["status"] = "numeric_gate_failed" if gate == "FAIL" else "needs_visual_review"
            (output / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        if summary:
            summary[-1]["status"] = "failed"
            summary[-1]["error"] = str(exc)
            (output / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
