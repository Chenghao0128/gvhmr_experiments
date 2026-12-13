import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

project = Path.cwd()
base = Path.home() / "chenhao_hhi"
experiment = base / "work/AB_link_girlwalkchat_v01"
cache = base / "diagnostics/HHI-P01-AT007/T2_conf01/girlwalkchat"
original = project / "outputs/batch_video_static_retry/jobs/nodlg-girlwalkchat-540x960-30fps_6084badf"
pipeline = project / "inputs/batch_hhi/batch_two_person.py"
video = original / "input_30fps.mp4"

assert not experiment.exists(), f"实验目录已存在，请回传此提示：{experiment}"
assert np.__version__ == "1.23.5", np.__version__
commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], text=True
).strip()
assert commit.startswith("ee960bb"), commit

rows = [
    json.loads(line)
    for line in (cache / "tracking_frames.jsonl").open()
]
assert [row["frame"] for row in rows] == list(range(298))
manifest = json.loads((original / "manifest.json").read_text())
assert manifest["signature"]["camera"] == "static"

# Confirm that cached detections and tracks belong to the same decoded video.
cap = cv2.VideoCapture(str(video))
assert cap.isOpened(), video
checked = []
for row in rows:
    ok, frame = cap.read()
    assert ok, row["frame"]
    if "decoded_bgr_sha256" in row:
        assert hashlib.sha256(frame.tobytes()).hexdigest() == row["decoded_bgr_sha256"]
        checked.append(row["frame"])
assert not cap.read()[0]
cap.release()

observations = {}
for tid in (1, 2, 4):
    observations[tid] = [
        row["frame"] for row in rows
        if any(t["track_id"] == tid for t in row["tracker_output"])
    ]
assert observations[1] == list(range(298))
assert observations[2] == list(range(137))
assert observations[4] == list(range(167, 298))

def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

def longest_missing(mask):
    longest = current = 0
    for observed in mask:
        current = 0 if observed else current + 1
        longest = max(longest, current)
    return longest

experiment.mkdir(parents=True)
save(experiment / "run_config.json", {
    "project_commit": commit,
    "python": sys.executable,
    "numpy": np.__version__,
    "torch": torch.__version__,
    "camera": "static",
    "cache_source": str(cache),
    "cache_sha256": hashlib.sha256(
        (cache / "tracking_frames.jsonl").read_bytes()
    ).hexdigest(),
    "pipeline_sha256": hashlib.sha256(pipeline.read_bytes()).hexdigest(),
    "decoded_pixel_checked_frames": checked,
    "control": {"A": [1], "B": [2]},
    "linked": {"A": [1], "B": [2, 4]},
    "excluded_track_ids": [3],
    "missing_box_policy": "Existing GVHMR interpolation",
    "seed": 0,
    "A_reconstruction": "Computed once in control, copied to linked",
})

for variant in ("control", "linked"):
    job = experiment / variant
    job.mkdir()
    (job / "logs").mkdir()
    (job / "input_30fps.mp4").symlink_to(video)
    save(job / "manifest.json", manifest)

    history = []
    masks = {"A": [], "B": []}
    provenance = []
    for row in rows:
        frame = []
        mapping = {}
        for track in row["tracker_output"]:
            tid = track["track_id"]
            if tid == 1:
                person, target_id = "A", 1
            elif tid == 2 or (variant == "linked" and tid == 4):
                person, target_id = "B", 2
            else:
                continue
            assert person not in mapping, (variant, row["frame"], person)
            box = np.asarray(track["xyxy"], dtype=np.float32)
            assert np.isfinite(box).all()
            assert box[2] > box[0] and box[3] > box[1]
            frame.append({"id": target_id, "bbx_xyxy": box})
            mapping[person] = tid
        history.append(frame)
        for person in masks:
            masks[person].append(person in mapping)
        provenance.append({
            "frame": row["frame"],
            "A_source_track_id": mapping.get("A"),
            "B_source_track_id": mapping.get("B"),
        })

    torch.save(history, job / "tracking_history.pt")
    save(job / "observation_masks.json", masks)
    save(job / "track_provenance.json", provenance)
    tracks = []
    for person, tid in (("A", 1), ("B", 2)):
        frames = [i for i, value in enumerate(masks[person]) if value]
        tracks.append({
            "track_id": tid,
            "observed_frames": len(frames),
            "coverage": len(frames) / 298,
            "first_frame": frames[0],
            "last_frame": frames[-1],
            "longest_missing_frames": longest_missing(masks[person]),
            "observed_frame_ids": frames,
        })
    save(job / "tracking_summary.json", {
        "total_frames": 298,
        "track_count": 2,
        "selection": {"A": 1, "B": 2},
        "tracks": tracks,
        "frames_with_fewer_than_two_detections": sum(len(f) < 2 for f in history),
        "frames_with_more_than_two_detections": 0,
        "warning": "Explicit identity mapping. Missing frames use existing interpolation; see observation_masks.json.",
    })
    print("AB_INPUT_READY", variant,
          {p: sum(mask) for p, mask in masks.items()}, flush=True)

# Separate processes prevent monkey-patched Tracker methods leaking between runs.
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

def run(variant, stage):
    job = experiment / variant
    log = job / "logs" / f"{stage}.log"
    print("AB_START", variant, stage, "LOG", log, flush=True)
    command = [
        sys.executable, "-c", worker, str(pipeline),
        "--worker", stage, "--job-dir", str(job), "--camera", "static",
    ]
    with log.open("x") as output:
        result = subprocess.run(
            command, cwd=project, stdout=output, stderr=subprocess.STDOUT
        )
    if result.returncode:
        print("\n".join(log.read_text(errors="replace").splitlines()[-35:]),
              flush=True)
        raise SystemExit(f"AB_FAILED {variant} {stage}; log={log}")
    if stage in ("A", "B"):
        prediction = job / f"person_{stage}/input_30fps/hmr4d_results.pt"
        assert prediction.is_file(), prediction
    save(job / f"{stage}_completed.json", {"returncode": 0})
    print("AB_STAGE_DONE", variant, stage, flush=True)

run("control", "A")
run("control", "B")
run("control", "render")

shutil.copytree(
    experiment / "control/person_A",
    experiment / "linked/person_A",
)
run("linked", "B")
run("linked", "render")

print("AB_ALL_DONE", experiment, flush=True)
for variant in ("control", "linked"):
    for path in sorted((experiment / variant).glob("*.mp4")):
        if not path.is_symlink():
            print("AB_VIDEO", path, flush=True)
