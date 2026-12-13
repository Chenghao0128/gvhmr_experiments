"""AT007 independent D1/T1 tracking replay and evidence export."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import cv2
import ultralytics
from ultralytics import YOLO


CASES = {
    "bb7067": ("outputs/batch_video_static_retry/jobs/bb7067c8d2b02c588b096a9adcb6ac22_c86abb8c", 182, [(45, 105)]),
    "girlwalkchat": ("outputs/batch_video_static_retry/jobs/nodlg-girlwalkchat-540x960-30fps_6084badf", 298, [(105, 195)]),
    "008": ("outputs/batch_hhi_new55_pilot/clips20-40/jobs/008_e7882c87", 601, [(245, 280), (465, 505)]),
    "002": ("outputs/batch_hhi_new55_pilot/clips20-40/jobs/002_27588992", 600, [(520, 550)]),
}
ALLOWED = {"D1": {"bb7067", "002"}, "T1": {"girlwalkchat", "008", "002"}}

parser = argparse.ArgumentParser()
parser.add_argument("variant", choices=sorted(ALLOWED))
parser.add_argument("case", choices=sorted(CASES))
args = parser.parse_args()
if args.case not in ALLOWED[args.variant]:
    parser.error("variant/case pair is not in the first AT007 stage")

root = Path.cwd()
job_rel, expected_frames, focus = CASES[args.case]
job = root / job_rel
video = job / "input_30fps.mp4"
weight = root / "inputs/checkpoints/yolo/yolov8x.pt"
at005 = Path.home() / f"chenhao_hhi/diagnostics/HHI-P01-AT005-WB1jNI/{args.case}/baseline_frames.jsonl"
output = Path.home() / "chenhao_hhi/diagnostics/HHI-P01-AT007" / args.variant / args.case

if ultralytics.__version__ != "8.2.42":
    raise SystemExit(f"Ultralytics changed: {ultralytics.__version__}")
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
if not commit.startswith("ee960bb"):
    raise SystemExit(f"Project commit changed: {commit}")
if not all(path.is_file() for path in (video, weight, at005, job / "manifest.json")):
    raise SystemExit("Missing video/weight/AT005 log/manifest")
if output.exists():
    raise SystemExit(f"Refusing to overwrite an existing run: {output}")

manifest = json.loads((job / "manifest.json").read_text(encoding="utf-8"))
base = [json.loads(line) for line in at005.open(encoding="utf-8")]
if len(base) != expected_frames or manifest["processed_metadata"]["frames"] != expected_frames:
    raise SystemExit("AT005/manifest frame count mismatch")

output.mkdir(parents=True)
logs = []
current = {"frame": -1}
actual = {}


def boxes(result):
    bb = result.boxes
    if bb is None or len(bb) == 0:
        return []
    xyxy, conf = bb.xyxy.cpu().numpy(), bb.conf.cpu().numpy()
    ids = bb.id.int().cpu().numpy() if bb.id is not None else None
    return [{"xyxy": [round(float(v), 3) for v in xyxy[i]],
             "confidence": round(float(conf[i]), 6),
             "track_id": int(ids[i]) if ids is not None else None}
            for i in range(len(bb))]


def state(tracker):
    return {name: [{"id": int(t.track_id), "frame": int(t.frame_id)} for t in getattr(tracker, key, [])]
            for name, key in (("tracked", "tracked_stracks"), ("lost", "lost_stracks"), ("removed", "removed_stracks"))}


def pre_track(predictor):
    current["frame"] += 1
    idx = current["frame"]
    row = {"frame": idx, "time_s": round(idx / 30, 6),
           "post_nms_detections": boxes(predictor.results[0])}
    if idx in (0, 55, 56, 59, 60, 132, 133, 166, 167, 260, 261, 264, 265, 478, 479, 520, 540):
        row["decoded_bgr_sha256"] = hashlib.sha256(predictor.batch[1][0].tobytes()).hexdigest()
    logs.append(row)


def post_track(predictor):
    row = logs[current["frame"]]
    row["tracker_output"] = boxes(predictor.results[0])
    row["tracker_state"] = state(predictor.trackers[0])


def on_start(predictor):
    a = predictor.args
    actual.update({"tracker": str(a.tracker), "tracker_class": type(predictor.trackers[0]).__name__,
                   "conf": float(a.conf), "iou": float(a.iou), "classes": a.classes,
                   "imgsz": a.imgsz, "max_det": int(a.max_det),
                   "agnostic_nms": bool(a.agnostic_nms),
                   "tracker_values": vars(predictor.trackers[0].args).copy()})


run_args = {"device": "cuda", "conf": 0.5 if args.variant == "D1" else 0.1,
            "iou": 0.95 if args.variant == "D1" else 0.7,
            "classes": 0, "imgsz": 640, "max_det": 300,
            "agnostic_nms": False, "tracker": "botsort.yaml",
            "verbose": False, "stream": True}

model = YOLO(str(weight))
model.add_callback("on_predict_postprocess_end", pre_track)
start = time.perf_counter()
stream = model.track(str(video), **run_args)
model.add_callback("on_predict_postprocess_end", post_track)
model.add_callback("on_predict_start", on_start)
frame_count = sum(1 for _ in stream)
elapsed = round(time.perf_counter() - start, 3)
if frame_count != expected_frames or len(logs) != expected_frames:
    raise SystemExit(f"Incomplete video {frame_count}/{expected_frames}")
if actual.get("tracker_class") != "BOTSORT":
    raise SystemExit(f"Wrong tracker: {actual}")

hash_matches = {}
for row in logs:
    idx = row["frame"]
    if "decoded_bgr_sha256" in row and "decoded_bgr_sha256" in base[idx]:
        hash_matches[idx] = row["decoded_bgr_sha256"] == base[idx]["decoded_bgr_sha256"]
if not all(hash_matches.values()):
    raise SystemExit(f"Decoded source pixels differ from AT005: {hash_matches}")

with (output / "tracking_frames.jsonl").open("w", encoding="utf-8") as fh:
    for row in logs:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")

observed = defaultdict(list)
for row in logs:
    for bb in row["tracker_output"]:
        observed[bb["track_id"]].append(row["frame"])

rows = []
for idx, row in enumerate(logs):
    old = base[idx]
    rows.append({"frame": idx, "baseline_detection_count": len(old["post_nms_conf_0_5"]),
                 "new_detection_count": len(row["post_nms_detections"]),
                 "baseline_track_count": len(old["tracker_output"]),
                 "new_track_count": len(row["tracker_output"]),
                 "new_track_ids": ",".join(str(b["track_id"]) for b in row["tracker_output"])})
with (output / "frame_comparison.csv").open("w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

cap = cv2.VideoCapture(str(video))
if not cap.isOpened():
    raise SystemExit("Cannot open processed input for video evidence")
writers = {}
try:
    for index in range(expected_frames):
        ok, img = cap.read()
        if not ok:
            raise SystemExit(f"Video decode failed at {index}")
        matches = [(lo, hi) for lo, hi in focus if lo <= index <= hi]
        if not matches:
            continue
        for bb in logs[index]["tracker_output"]:
            x1, y1, x2, y2 = map(lambda x: int(round(x)), bb["xyxy"])
            tid = bb["track_id"]
            color = ((tid * 83) % 200 + 40, (tid * 137) % 200 + 40, (tid * 61) % 200 + 40)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, f"ID {tid} {bb['confidence']:.2f}", (max(0, x1), max(20, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
        cv2.rectangle(img, (0, 0), (min(img.shape[1], 450), 33), (0, 0, 0), -1)
        cv2.putText(img, f"{args.variant} {args.case} f{index} t={index/30:.3f}s",
                    (6, 24), cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 2)
        for lo, hi in matches:
            key = (lo, hi)
            if key not in writers:
                target = output / f"tracked_f{lo:03d}-{hi:03d}.mp4"
                writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), 30,
                                         (img.shape[1], img.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot create video: {target}")
                writers[key] = writer
            writers[key].write(img)
finally:
    cap.release()
    for writer in writers.values():
        writer.release()

config = {"variant": args.variant, "case": args.case, "project_commit": commit,
          "ultralytics_version": ultralytics.__version__, "video": str(video),
          "weight": str(weight), "manifest_signature": manifest["signature"],
          "actual": actual, "requested": run_args, "frames": frame_count,
          "elapsed_seconds": elapsed, "AT005_decoded_pixel_hash_matches": hash_matches,
          "baseline_reused": str(at005)}
(output / "run_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
summary = {"variant": args.variant, "case": args.case, "frames": frame_count,
           "tracks": {str(k): {"observed": len(fs), "first": fs[0], "last": fs[-1]}
                      for k, fs in sorted(observed.items())},
           "total_frames_with_2plus_tracks": sum(len(row["tracker_output"]) >= 2 for row in logs),
           "total_frames_with_3plus_tracks": sum(len(row["tracker_output"]) >= 3 for row in logs),
           "baseline_frames_with_2plus_tracks": sum(len(row["tracker_output"]) >= 2 for row in base),
           "different_detection_count_frames": sum(r["baseline_detection_count"] != r["new_detection_count"] for r in rows),
           "elapsed_seconds": elapsed}
(output / "tracking_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

# Mirror only finished, reviewable evidence to the Windows E drive mount.
mirror_root = Path(os.environ.get(
    "HHI_AT007_MIRROR_ROOT",
    "/media/cpd/本地磁盘E/SAI_work/云电脑文件/HHI-P01-AT007",
))
mirror_files = sorted(output.glob("tracked_f*.mp4")) + [
    output / "tracking_summary.json", output / "run_config.json",
    output / "frame_comparison.csv",
]
if mirror_root.is_dir():
    target_dir = mirror_root / args.variant / args.case
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        for source in mirror_files:
            dest = target_dir / source.name
            if dest.exists():
                raise FileExistsError(f"Will not overwrite E-drive evidence: {dest}")
            temp = dest.with_name(dest.name + ".partial")
            if temp.exists():
                raise FileExistsError(f"Existing partial E-drive transfer: {temp}")
            try:
                shutil.copyfile(source, temp)
                if temp.stat().st_size != source.stat().st_size:
                    raise IOError(f"Incomplete E-drive transfer: {source}")
                temp.replace(dest)
            finally:
                if temp.exists():
                    temp.unlink()
        print("MIRROR_COMPLETE", target_dir, flush=True)
    except (OSError, IOError) as exc:
        print("MIRROR_FAILED", repr(exc), "SERVER_OUTPUT_INTACT", output, flush=True)
else:
    print("MIRROR_UNAVAILABLE", mirror_root, "SERVER_OUTPUT_INTACT", output, flush=True)
print("RUN_COMPLETE", json.dumps(summary, ensure_ascii=False), flush=True)
print("OUTPUT", output, flush=True)
