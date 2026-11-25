"""Prepare a small COCO-17 skeleton task from the existing GVHMR baseline."""
import argparse
import json
import pathlib
import subprocess
import zipfile

import torch
from PIL import Image


JOB = None
OUT = None
FRAMES = range(309, 328)
FFMPEG = "ffmpeg"
KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
             "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
             "left_knee", "right_knee", "left_ankle", "right_ankle"]
EDGES = [(6, 8), (8, 10), (7, 9), (9, 11), (6, 7), (6, 12), (7, 13), (12, 13),
         (12, 14), (14, 16), (13, 15), (15, 17), (1, 2), (1, 3), (2, 4), (3, 5)]


def main():
    global JOB, OUT, FFMPEG, FRAMES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=pathlib.Path,
                        help="Completed two-person job containing input_30fps.mp4")
    parser.add_argument("--output-dir", required=True, type=pathlib.Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--start-frame", type=int, default=309)
    parser.add_argument("--stop-frame", type=int, default=328,
                        help="Half-open stop frame")
    args = parser.parse_args()
    JOB, OUT, FFMPEG = args.job.resolve(), args.output_dir.resolve(), args.ffmpeg
    FRAMES = range(args.start_frame, args.stop_frame)
    if not JOB.is_dir() or not (JOB / "input_30fps.mp4").is_file():
        raise FileNotFoundError(JOB)
    OUT.mkdir(parents=True, exist_ok=True)
    frame_dir = OUT / "frames"
    frame_dir.mkdir(exist_ok=True)
    # The input is already 30 fps; select by decoded frame number to preserve indices.
    start, stop = FRAMES.start, FRAMES.stop - 1
    subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-i", str(JOB / "input_30fps.mp4"),
                    "-vf", f"select=between(n\\,{start}\\,{stop})", "-fps_mode", "passthrough",
                    "-q:v", "2", str(frame_dir / "temp_%03d.jpg")], check=True)
    temp_frames = sorted(frame_dir.glob("temp_*.jpg"))
    if len(temp_frames) != len(FRAMES):
        raise RuntimeError(f"Expected {len(FRAMES)} frames; got {len(temp_frames)}")
    images, annotations = [], []
    original_points = {}
    for label in "AB":
        source = JOB / f"person_{label}" / "input_30fps" / "preprocess"
        original_points[label] = (torch.load(source / "vitpose.pt", map_location="cpu", weights_only=False),
                                  torch.load(source / "bbx.pt", map_location="cpu", weights_only=False)["bbx_xyxy"])
    for image_id, (frame, temp) in enumerate(zip(FRAMES, temp_frames), 1):
        filename = f"frame_{frame:06d}.jpg"
        temp.rename(frame_dir / filename)
        with Image.open(frame_dir / filename) as im:
            width, height = im.size
        images.append({"id": image_id, "file_name": filename, "width": width, "height": height})
        for person_index, label in enumerate("AB", 1):
            kp, boxes = original_points[label]
            vals = kp[frame].tolist()
            # COCO visibility: 2=visible, 0=not labeled. CVAT export will be
            # manually checked before converting back into GVHMR confidence.
            points = [item for x, y, score in vals for item in (round(x, 2), round(y, 2), 2 if score > 0.2 else 0)]
            x0, y0, x1, y1 = boxes[frame].tolist()
            annotations.append({"id": (image_id - 1) * 2 + person_index, "image_id": image_id,
                                "category_id": 1, "iscrowd": 0,
                                "bbox": [round(x0, 2), round(y0, 2), round(x1-x0, 2), round(y1-y0, 2)],
                                "area": round(max(0, x1-x0) * max(0, y1-y0), 2),
                                "num_keypoints": sum(points[3*i+2] > 0 for i in range(17)),
                                "keypoints": points, "attributes": {"track_id": person_index, "person": label}})
    data = {"info": {"description": f"Wedding embrace frames {start}-{stop} from existing 30fps GVHMR baseline"},
            "licenses": [], "images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "person", "supercategory": "person",
                            "keypoints": KEYPOINTS, "skeleton": EDGES}]}
    (OUT / "person_keypoints.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "frame_map.json").write_text(json.dumps({str(i): f for i, f in enumerate(FRAMES, 1)}, indent=2), encoding="utf-8")
    with zipfile.ZipFile(OUT / "frames_for_cvat.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(frame_dir.glob("frame_*.jpg")):
            z.write(path, path.name)
    print(f"Prepared {len(images)} frames and {len(annotations)} skeletons in {OUT}")


if __name__ == "__main__":
    main()
