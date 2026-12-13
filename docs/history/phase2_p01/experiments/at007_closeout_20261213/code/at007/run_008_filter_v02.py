import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

base = Path.home() / "chenhao_hhi"
project = Path.cwd()
previous = base / "work/AB_link_008_v01/linked"
experiment = base / "work/AB_link_008_v02"
job = experiment / "linked"
pipeline = project / "inputs/batch_hhi/batch_two_person.py"
precheck = base / "diagnostics/HHI-P01-AT007/box_filter_precheck.json"

assert np.__version__ == "1.23.5"
assert not experiment.exists(), f"目录已存在，请回传：{experiment}"
report = json.loads(precheck.read_text())
assert not any(report["cases"][case][role]
               for case in ("girlwalkchat", "002") for role in ("A", "B"))
assert not report["cases"]["008"]["A"]

history = torch.load(previous / "tracking_history.pt", map_location="cpu")
original_history = copy.deepcopy(history)
masks = json.loads((previous / "observation_masks.json").read_text())
provenance = json.loads((previous / "track_provenance.json").read_text())
rule = report["rule"]
filtered = []

# Apply the same rule independently to the original observed boxes.
for tid, role in ((1, "A"), (2, "B")):
    heights = {
        i: float(d["bbx_xyxy"][3] - d["bbx_xyxy"][1])
        for i, frame in enumerate(original_history)
        for d in frame if d["id"] == tid
    }
    for frame, height in heights.items():
        neighbors = [
            value for i, value in heights.items()
            if i != frame and abs(i - frame) <= rule["half_window_frames"]
        ]
        if len(neighbors) < rule["minimum_neighbors"]:
            continue
        median = float(np.median(neighbors))
        if height >= rule["height_ratio_threshold"] * median:
            continue
        original_box = next(d for d in original_history[frame] if d["id"] == tid)
        filtered.append({
            "frame": frame, "person": role,
            "original_box": np.asarray(original_box["bbx_xyxy"]).tolist(),
            "height": height, "H_med": median, "ratio": height / median,
            "source_track_id": provenance[frame][f"{role}_source_track_id"],
        })
        history[frame] = [d for d in history[frame] if d["id"] != tid]
        masks[role][frame] = False
        provenance[frame][f"{role}_source_track_id"] = None
        provenance[frame][f"{role}_filtered"] = True

actual = sorted((r["person"], r["frame"]) for r in filtered)
expected = sorted((role, r["frame"])
                  for role in ("A", "B")
                  for r in report["cases"]["008"][role])
assert actual == expected, (actual, expected)
assert sum(masks["A"]) == 600
assert sum(masks["B"]) == 594

def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")

job.mkdir(parents=True)
(job / "logs").mkdir()
(job / "input_30fps.mp4").symlink_to(
    (previous / "input_30fps.mp4").resolve(strict=True)
)
shutil.copy2(previous / "manifest.json", job / "manifest.json")
shutil.copytree(previous / "person_A", job / "person_A")

camera_source = previous / "person_B/input_30fps/preprocess/slam_results.pt"
camera_target = job / "person_B/input_30fps/preprocess/slam_results.pt"
camera_target.parent.mkdir(parents=True)
shutil.copy2(camera_source, camera_target)

torch.save(history, job / "tracking_history.pt")
save(job / "observation_masks.json", masks)
save(job / "track_provenance.json", provenance)
save(job / "filtered_boxes.json", {"rule": rule, "removed": filtered})

summary = json.loads((previous / "tracking_summary.json").read_text())
for row in summary["tracks"]:
    role = "A" if row["track_id"] == 1 else "B"
    frames = [i for i, observed in enumerate(masks[role]) if observed]
    longest = current = 0
    for observed in masks[role]:
        current = 0 if observed else current + 1
        longest = max(longest, current)
    row.update(
        observed_frames=len(frames), coverage=len(frames) / len(history),
        first_frame=frames[0], last_frame=frames[-1],
        longest_missing_frames=longest, observed_frame_ids=frames,
    )
summary["frames_with_fewer_than_two_detections"] = sum(
    len(frame) < 2 for frame in history
)
save(job / "tracking_summary.json", summary)
save(experiment / "run_config.json", {
    "comparison_baseline": str(previous),
    "project_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip(),
    "python": sys.executable, "numpy": np.__version__,
    "torch": torch.__version__, "camera": "moving", "seed": 0,
    "mapping": {"A": [2], "B": [1, 3, 4]},
    "rule": rule, "filtered_observations": actual,
    "A_reused_from": str(previous / "person_A"),
    "B_camera_reused_from": str(camera_source),
    "missing_box_policy": "Existing GVHMR interpolation",
})

print("V02_INPUT_READY", actual, {"A": sum(masks["A"]), "B": sum(masks["B"])},
      flush=True)

worker = """
import random, runpy, sys
import numpy as np
import torch
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
pipeline = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(pipeline, run_name="__main__")
"""

for stage in ("B", "render"):
    log = job / "logs" / f"{stage}.log"
    print("V02_START", stage, "LOG", log, flush=True)
    with log.open("x") as output:
        result = subprocess.run([
            sys.executable, "-c", worker, str(pipeline),
            "--worker", stage, "--job-dir", str(job), "--camera", "moving",
        ], cwd=project, stdout=output, stderr=subprocess.STDOUT)
    if result.returncode:
        print("\n".join(log.read_text(errors="replace").splitlines()[-35:]))
        raise SystemExit(f"V02_FAILED {stage}; log={log}")
    save(job / f"{stage}_completed.json", {"returncode": 0})
    print("V02_STAGE_DONE", stage, flush=True)

for old, new in (
    (camera_source, camera_target),
    (previous / "person_A/input_30fps/hmr4d_results.pt",
     job / "person_A/input_30fps/hmr4d_results.pt"),
):
    assert hashlib.sha256(old.read_bytes()).digest() == hashlib.sha256(new.read_bytes()).digest(), new
print("V02_A_AND_CAMERA_IDENTICAL", flush=True)

# Generate same-frame source / v01 / v02 visual evidence.
evidence = experiment / "review"
evidence.mkdir()
groups = {
    "f474-484": list(range(474, 485)),
    "regression": [58, 59, 60, 61, 62, 490, 520, 600],
}
wanted = set(sum(groups.values(), []))
pictures = {}
for label, path in (
    ("source", job / "input_30fps.mp4"),
    ("v01", previous / "dual_incam.mp4"),
    ("v02", job / "dual_incam.mp4"),
):
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), path
    images = {}
    i = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        if i in wanted:
            images[i] = cv2.resize(image, (640, 360))
        i += 1
    cap.release()
    assert i == 601, (path, i)
    pictures[label] = images

for name, frames in groups.items():
    panels = []
    for frame in frames:
        tiles = []
        for label in ("source", "v01", "v02"):
            tile = pictures[label][frame].copy()
            cv2.putText(tile, f"{label} f{frame}", (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(tile)
        panel = np.hstack(tiles)
        assert cv2.imwrite(str(evidence / f"{name}_f{frame:03d}.jpg"), panel)
        panels.append(panel)
    assert cv2.imwrite(str(evidence / f"{name}_all.jpg"), np.vstack(panels))
    writer = cv2.VideoWriter(
        str(evidence / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
        30, (1920, 360),
    )
    assert writer.isOpened()
    for panel in panels:
        writer.write(panel)
    writer.release()

# Joint rotation steps, using rotation matrices to avoid axis-angle wrap artifacts.
metrics = {}
for label, folder in (("v01", previous), ("v02", job)):
    prediction = torch.load(
        folder / "person_B/input_30fps/hmr4d_results.pt", map_location="cpu"
    )
    pose = prediction["smpl_params_incam"]["body_pose"].numpy().reshape(601, 21, 3)
    assert np.isfinite(pose).all()
    rotation = np.array([
        [cv2.Rodrigues(joint)[0] for joint in frame] for frame in pose
    ])
    relative = rotation[1:] @ rotation[:-1].transpose(0, 1, 3, 2)
    cosine = (np.trace(relative, axis1=-2, axis2=-1) - 1) / 2
    steps = np.degrees(np.arccos(np.clip(cosine, -1, 1))).max(axis=1)
    metrics[label] = {
        "definition": "Per transition maximum geodesic rotation of 21 body joints, degrees",
        "p95": float(np.percentile(steps, 95)),
        "maximum": float(steps.max()),
        "maximum_destination_frame": int(steps.argmax() + 1),
        "f476_to_481": {
            f"{i-1}->{i}": float(steps[i-1]) for i in range(477, 482)
        },
    }
save(evidence / "rotation_step_metrics.json", metrics)
print("V02_METRICS", json.dumps(metrics), flush=True)
print("V02_ALL_DONE", experiment, flush=True)
