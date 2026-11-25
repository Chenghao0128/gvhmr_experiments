"""Read-only frame audit of the existing wedding embrace baseline."""
import argparse
import csv
import json
import pathlib
import subprocess
import tempfile

import torch
from PIL import Image, ImageDraw


JOB = None
OUT = None
FFMPEG = "ffmpeg"
FRAMES = range(309, 328)  # 10.30 to 10.90 seconds at 30 fps
COLORS = {"A": "#ff6b24", "B": "#1677ff"}
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12),
         (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def extract(video, dest):
    dest.mkdir()
    start, stop = FRAMES.start, FRAMES.stop - 1
    subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-i", str(video),
                    "-vf", f"select=between(n\\,{start}\\,{stop})", "-fps_mode", "passthrough",
                    str(dest / "%03d.png")], check=True)
    files = sorted(dest.glob("*.png"))
    if len(files) != len(FRAMES):
        raise RuntimeError(f"Expected {len(FRAMES)} decoded frames in {video}, got {len(files)}")
    return dict(zip(FRAMES, files))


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
    hist = torch.load(JOB / "tracking_history.pt", map_location="cpu", weights_only=False)
    tracks = json.loads((JOB / "tracking_summary.json").read_text(encoding="utf-8"))
    people = {}
    for label in COLORS:
        base = JOB / f"person_{label}" / "input_30fps" / "preprocess"
        people[label] = (torch.load(base / "bbx.pt", map_location="cpu", weights_only=False)["bbx_xyxy"],
                         torch.load(base / "vitpose.pt", map_location="cpu", weights_only=False))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        temp = pathlib.Path(tmp)
        originals = extract(JOB / "input_30fps.mp4", temp / "original")
        previews = extract(JOB / "dual_global.mp4", temp / "global")
        cells = []
        for f in FRAMES:
            img = Image.open(originals[f]).convert("RGB")
            draw = ImageDraw.Draw(img)
            row = {"frame": f, "seconds": round(f / 30, 3)}
            for label, (boxes, keypoints) in people.items():
                color = COLORS[label]
                ident = tracks["selection"][label]
                seen = next((d for d in hist[f] if d["id"] == ident), None)
                xyxy = boxes[f].tolist()
                pts = keypoints[f].tolist()
                row[f"{label}_direct_detection"] = bool(seen)
                row[f"{label}_box"] = json.dumps([round(v, 1) for v in xyxy])
                row[f"{label}_low_score_joints"] = sum(p[2] <= 0.2 for p in pts)
                row[f"{label}_left_wrist_score"] = round(pts[9][2], 3)
                row[f"{label}_right_wrist_score"] = round(pts[10][2], 3)
                draw.rectangle(xyxy, outline=color, width=3)
                draw.text((xyxy[0] + 4, xyxy[1] + 4), f"{label} ID={ident} {'det' if seen else 'gap'}", fill=color,
                          stroke_width=2, stroke_fill="black")
                for a, b in EDGES:
                    if pts[a][2] > 0.2 and pts[b][2] > 0.2:
                        draw.line((pts[a][0], pts[a][1], pts[b][0], pts[b][1]), fill=color, width=3)
                for x, y, score in pts:
                    if score > 0.2:
                        draw.ellipse((x-3, y-3, x+3, y+3), fill=color)
            a, b = (people[label][1][f] for label in ("A", "B"))
            visible = (a[:, 2] > 0.2) & (b[:, 2] > 0.2)
            row["A_B_keypoint_mean_distance_px"] = round(float(torch.linalg.vector_norm(a[visible, :2] - b[visible, :2], dim=-1).mean()), 1)
            rows.append(row)
            if f % 2 == 1 or f in (FRAMES.start, (FRAMES.start + FRAMES.stop - 1) // 2, FRAMES.stop - 1):
                preview = Image.open(previews[f]).convert("RGB")
                cell = Image.new("RGB", (960, 290), "#f3f3f3")
                cell.paste(img.resize((480, 270)), (0, 20))
                cell.paste(preview.resize((480, 270)), (480, 20))
                ImageDraw.Draw(cell).text((8, 3), f"frame {f}, {f/30:.2f}s  |  boxes + COCO-17 keypoints / existing global", fill="black")
                cells.append(cell)
        sheet = Image.new("RGB", (960, 290 * len(cells)), "white")
        for i, cell in enumerate(cells):
            sheet.paste(cell, (0, 290*i))
        sheet.save(OUT / "embrace_10p3_10p9_layers.jpg", quality=90)
    with (OUT / "frame_metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} frame metrics and {len(cells)} evidence frames in {OUT}")


if __name__ == "__main__":
    main()
