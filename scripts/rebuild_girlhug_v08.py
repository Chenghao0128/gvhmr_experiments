"""Fresh original-video rebuild using the validated girlhug v07 method chain."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch


def run(label, command, repo):
    print(f"\n[{label}]", " ".join(str(x) for x in command), flush=True)
    subprocess.run([str(x) for x in command], cwd=repo, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-video", required=True, type=Path)
    p.add_argument("--work-root", required=True, type=Path)
    p.add_argument("--delivery-dir", required=True, type=Path)
    args = p.parse_args()
    repo = Path.cwd().resolve()
    scripts = repo / "inputs/batch_hhi"
    source = args.source_video.resolve()
    work, delivery = args.work_root.resolve(), args.delivery_dir.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if work.exists() or delivery.exists() or work == delivery:
        raise FileExistsError("--work-root and --delivery-dir must be fresh distinct paths")
    required = ["batch_two_person.py", "optimize_girlhug_arm.py",
                "diagnose_girlhug_ground_plane.py", "optimize_girlhug_root_v06.py",
                "select_girlhug_root_v07.py", "batch_two_person_shared.py",
                "export_hhi_quality.py", "audit_girlhug_v07.py",
                "summarize_girlhug_v07_segments.py", "export_girlhug_delivery.py",
                "export_vitpose_wrists.py"]
    missing = [name for name in required if not (scripts/name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing scripts: {missing}")
    py = Path(sys.executable).resolve()
    source_dir = work / "source"
    source_dir.mkdir(parents=True)
    staged_source = source_dir / "girlhug_original.mp4"
    shutil.copy2(source, staged_source)
    stage00 = work / "stage00_fresh_gvhmr_static"
    run("fresh GVHMR", [py, scripts/"batch_two_person.py", "--input-dir", source_dir,
                         "--output-root", stage00, "--camera", "static", "--max-side", "1280"], repo)
    jobs = [path for path in (stage00/"jobs").iterdir() if path.is_dir()]
    if len(jobs) != 1:
        raise ValueError(f"Expected exactly one fresh baseline job, found {jobs}")
    baseline = jobs[0]
    stage01 = work / "stage01_occlusion_rerun"
    stage01.mkdir()
    for filename in ("input_30fps.mp4", "tracking_history.pt", "tracking_summary.json"):
        shutil.copy2(baseline/filename, stage01/filename)
    shutil.copytree(baseline/"person_A", stage01/"person_A")
    target_pre = stage01/"person_B/input_30fps/preprocess"
    target_pre.parent.mkdir(parents=True)
    shutil.copytree(baseline/"person_B/input_30fps/preprocess", target_pre)
    keypoints_path = target_pre/"vitpose.pt"
    keypoints = torch.load(keypoints_path, map_location="cpu", weights_only=False)
    if tuple(keypoints.shape) != (397, 17, 3):
        raise ValueError(f"Unexpected fresh VitPose shape {tuple(keypoints.shape)}")
    keypoints[115:146, :, 2] = 0
    torch.save(keypoints, keypoints_path)
    run("cream occlusion rerun", [py, scripts/"batch_two_person.py", "--worker", "B",
                                  "--job-dir", stage01, "--camera", "static"], repo)
    stage02 = work / "stage02_arm_contact_cap060"
    run("black arm optimization", [py, scripts/"optimize_girlhug_arm.py",
                                    "--source-job", stage01, "--output-job", stage02,
                                    "--max-component-delta", "0.6"], repo)
    arm_report = json.loads((stage02/"arm_optimization_report.json").read_text())
    if not arm_report.get("numeric_gate_passed"):
        raise RuntimeError("Fresh arm optimization did not pass its numeric gate")
    plane_dir = work / "stage02_ground_plane_diagnosis"
    run("candidate ground diagnosis", [py, scripts/"diagnose_girlhug_ground_plane.py",
                                        "--job", stage02, "--output-dir", plane_dir], repo)
    stage03 = work / "stage03_root_ground_full"
    run("root feasibility", [py, scripts/"optimize_girlhug_root_v06.py",
                              "--source-job", stage02, "--plane-diagnosis", plane_dir,
                              "--output-job", stage03], repo)
    tradeoff = work / "stage03_root_tradeoff"
    stage04 = work / "stage04_conservative_root"
    run("conservative root selection", [py, scripts/"select_girlhug_root_v07.py",
                                         "--source-job", stage02, "--v06-job", stage03,
                                         "--plane-diagnosis", plane_dir,
                                         "--analysis-dir", tradeoff, "--output-job", stage04], repo)
    if not stage04.is_dir():
        raise RuntimeError("No conservative root correction passed; fresh rebuild stopped")
    plane_json = plane_dir/"ground_plane_diagnosis.json"
    run("fresh delivery render", [py, scripts/"batch_two_person_shared.py", "--worker", "render",
                                  "--job-dir", stage04, "--camera", "static",
                                  "--shared-incam-render", "--ground-plane-json", plane_json], repo)
    quality = work / "stage04_quality"
    run("quality export", [py, scripts/"export_hhi_quality.py", "--job", stage04,
                            "--output-dir", quality,
                            "--identity-A", "black dress; orange; junior B/generated",
                            "--identity-B", "cream dress; blue; junior A/fixed"], repo)
    audit = work / "stage04_audit"
    run("independent audit", [py, scripts/"audit_girlhug_v07.py", "--v05", stage02,
                               "--v07", stage04, "--plane-diagnosis", plane_dir,
                               "--output-dir", audit], repo)
    segment = work / "stage04_segment_audit"
    run("segment audit", [py, scripts/"summarize_girlhug_v07_segments.py", "--v05", stage02,
                           "--v07", stage04, "--plane-diagnosis", plane_dir,
                           "--output-dir", segment], repo)
    run("Part B package", [py, scripts/"export_girlhug_delivery.py", "--job", stage04,
                            "--baseline-job", baseline,
                            "--quality-dir", quality, "--source-video", source,
                            "--plane-dir", plane_dir, "--audit-json", audit/"audit.json",
                            "--segment-audit-json", segment/"segment_audit.json",
                            "--output-dir", delivery], repo)
    provenance = dict(schema="girlhug_fresh_rebuild_v1", source_video=str(source),
                      source_sha256=__import__("hashlib").sha256(source.read_bytes()).hexdigest(),
                      work_root=str(work), baseline_job=str(baseline), final_job=str(stage04),
                      delivery=str(delivery), method="fresh static GVHMR then v07 method chain; no old v07 motion files used")
    (delivery/"rebuild_provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_path = delivery/"manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    provenance_path = delivery/"rebuild_provenance.json"
    manifest["files"].append(dict(path="rebuild_provenance.json", bytes=provenance_path.stat().st_size,
                                  sha256=__import__("hashlib").sha256(provenance_path.read_bytes()).hexdigest()))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nFresh rebuild complete:", delivery, flush=True)


if __name__ == "__main__":
    main()
