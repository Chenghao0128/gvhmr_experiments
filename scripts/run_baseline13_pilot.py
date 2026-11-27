"""Batch triage and explicitly approved shared-camera previews for the first 13 videos."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


INPUTS = ["input_30fps.mp4", "tracking_summary.json", "manifest.json"] + [
    f"person_{person}/input_30fps/{file}"
    for person in "AB"
    for file in ("hmr4d_results.pt", "preprocess/vitpose.pt", "preprocess/bbx.pt")
]
SHARED_PREVIEW_ROUTES = {"shared_contact_review", "local_arm_review"}


def route(source):
    name = Path(source).stem.lower()
    for keywords, action in (
        (("bb7067", "girlwalkchat"), "identity_review_first"),
        (("girlhug",), "compare_existing_v08"),
        (("embrace",), "bbox_2d_3d_window_review"),
        (("overlookhandshake",), "camera_review_first"),
        (("shakinghands",), "stepped_support_review"),
        (("oldmanhandshake",), "local_arm_review"),
        (("handholdwalk", "couplehug"), "shared_contact_review"),
        (("handhold",), "scale_and_contact_review"),
    ):
        if any(keyword in name for keyword in keywords):
            return action
    if "handshake" in name:
        if "640x" in name or "5595df70" in name:
            return "review_both_persons_entry"
        if "1920x" in name or "426x" in name:
            return "limited_lower_body_observation"
    return "manual_triage"


def discover(roots):
    by_source = {}
    for root in roots:
        if not (root / "jobs").is_dir():
            raise FileNotFoundError(root / "jobs")
        for file in sorted((root / "jobs").glob("*/manifest.json")):
            manifest = json.loads(file.read_text(encoding="utf-8"))
            source = manifest["source_relative_path"]
            signature = manifest["signature"]
            job = file.parent
            candidate = dict(job=str(job), job_id=job.name, camera_setting=signature["camera"],
                             sha256=signature["source_sha256"],
                             missing=[name for name in INPUTS if not (job / name).is_file()])
            by_source.setdefault(source, []).append(candidate)
    rows = []
    for source, candidates in sorted(by_source.items()):
        hashes = {item["sha256"] for item in candidates}
        selected = next((item for item in candidates if not item["missing"]), None)
        rows.append(dict(source=source, route=route(source),
                         selected=selected if len(hashes) == 1 else None,
                         source_conflict=len(hashes) != 1, candidates=candidates))
    return rows


def run_script(script, arguments, log):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(Path.cwd()), env.get("PYTHONPATH")]))
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run([sys.executable, str(script), *map(str, arguments)],
                       stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, default=Path("outputs/batch_video_baseline"))
    parser.add_argument("--retry-root", type=Path, default=Path("outputs/batch_video_static_retry"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--select", action="append", default=[], help="Exact job ID from the plan, repeatable")
    parser.add_argument("--confirmed-static", action="append", default=[],
                        help="Exact job ID of a confirmed fixed-camera, single-shot clip with stable identities")
    args = parser.parse_args()
    rows = discover([args.baseline_root.resolve(), args.retry_root.resolve()])
    if len(rows) != 13:
        parser.error(f"Expected 13 distinct source paths, found {len(rows)}")
    jobs = {r["selected"]["job_id"]: r for r in rows if r["selected"]}
    unknown = (set(args.select) | set(args.confirmed_static)) - jobs.keys()
    if unknown:
        parser.error(f"Unknown or incomplete selected jobs: {', '.join(sorted(unknown))}")
    for job_id in args.confirmed_static:
        if jobs[job_id]["route"] not in SHARED_PREVIEW_ROUTES:
            parser.error(f"{job_id} must complete its routed review before shared preview")

    output = args.output_root.resolve()
    for root in (args.baseline_root.resolve(), args.retry_root.resolve()):
        if output == root or root in output.parents:
            parser.error("--output-root must be outside both input roots")
    output.mkdir(parents=True, exist_ok=False)
    report = output / "pilot_report.json"
    scripts = Path(__file__).resolve().parent

    for row in rows:
        job = row["selected"]
        row["quality_status"] = "pending" if job else "no_usable_input"
        row["preview_status"] = "pending" if job and job["job_id"] in args.confirmed_static else "not_requested"
        print(job["job_id"] if job else row["source"], row["route"], row["quality_status"], flush=True)
    report.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.plan_only:
        return

    failed = False
    for row in rows:
        job = row["selected"]
        if job is None or (args.select and job["job_id"] not in args.select):
            if job:
                row["quality_status"] = "not_selected"
            continue
        source = Path(job["job"])
        dest = output / job["job_id"]
        dest.mkdir()
        stage = "quality"
        try:
            run_script(scripts / "export_hhi_quality.py",
                       ["--job", source, "--output-dir", dest / "quality"], dest / "quality.log")
            row["quality_status"] = "done"
            if job["job_id"] in args.confirmed_static:
                stage = "preview"
                preview = dest / "shared_camera_preview"
                for name in INPUTS:
                    target = preview / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source / name, target)
                run_script(scripts / "batch_two_person_shared.py",
                           ["--worker", "render", "--job-dir", preview, "--camera", "static",
                            "--shared-incam-render"], dest / "preview.log")
                row["preview_status"] = "diagnostic_done"
        except (OSError, subprocess.CalledProcessError) as exc:
            failed = True
            row[f"{stage}_status"] = "failed"
            row["error"] = str(exc)
            print(f"{job['job_id']}: {stage} failed: {exc}", file=sys.stderr)
        finally:
            report.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    report.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
