"""Compare girlhug shared-camera and independently aligned global geometry.

Run from the GVHMR repository in the gvhmr environment. Does not change inputs.
The contact proxy measures GVHMR A (black) right wrist to GVHMR B (cream)
left shoulder-to-elbow segment, matching the junior's B hand -> A upper arm.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


FRAMES = (0, 84, 90, 96, 103, 114, 115, 130, 145, 160, 200, 300, 396)
FOOT = (7, 8, 10, 11)  # SMPL-X ankles and feet; proxy, not a support-state detector


def make_joints(body, params, n):
    chunks = []
    with torch.no_grad():
        for start in range(0, n, 32):
            part = {k: v[start:start + 32].cuda() for k, v in params.items()}
            chunks.append(body(**part).joints[:, :22].detach().cpu().numpy())
    return np.concatenate(chunks).astype(np.float64)


def hand_to_upper_arm(black, cream):
    wrist = black[:, 21]
    shoulder, elbow = cream[:, 16], cream[:, 18]
    arm = elbow - shoulder
    denom = np.maximum((arm * arm).sum(axis=1), 1e-9)
    fraction = np.clip(((wrist - shoulder) * arm).sum(axis=1) / denom, 0, 1)
    target = shoulder + fraction[:, None] * arm
    return np.linalg.norm(wrist - target, axis=1)


def floor_proxy_difference(black, cream):
    # Camera +y points down. Compare the lowest of the four foot/ankle
    # joint positions for each person; camera tilt and non-contact remain.
    return cream[:, FOOT, 1].max(axis=1) - black[:, FOOT, 1].max(axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-job", type=Path, required=True)
    p.add_argument("--shared-job", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    old, new, out = args.source_job, args.shared_job, args.output_dir
    if out.resolve() in (old.resolve(), new.resolve()):
        raise ValueError("Output directory must differ from input jobs")
    with np.load(new / "shared_camera_motion.npz") as values:
        n = len(values["frame"])
    align = json.loads((old / "global_display_alignment.json").read_text())["alignments"]
    transforms = {a["person"]: (np.asarray(a["rotation_row_vectors"]),
                                  np.asarray(a["translation"])) for a in align}
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    incam, glob = {}, {}
    for person in "AB":
        path = old / f"person_{person}" / "input_30fps" / "hmr4d_results.pt"
        pred = torch.load(path, map_location="cpu", weights_only=False)
        incam[person] = make_joints(body, pred["smpl_params_incam"], n)
        joints = make_joints(body, pred["smpl_params_global"], n)
        r, t = transforms[person]
        glob[person] = joints @ r + t
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    data = {}
    for method, joints in (("old_aligned_global", glob), ("shared_incam", incam)):
        a, b = joints["A"], joints["B"]
        data[method] = dict(
            root_distance_m=np.linalg.norm(b[:, 0] - a[:, 0], axis=1),
            black_right_wrist_to_cream_left_upper_arm_m=hand_to_upper_arm(a, b),
            foot_y_cream_minus_black_m=floor_proxy_difference(a, b))
    for f in range(n):
        row = {"frame": f, "time_seconds": round(f / 30, 4)}
        for method, measurements in data.items():
            row.update({f"{method}_{key}": float(value[f]) for key, value in measurements.items()})
        rows.append(row)
    with (out / "geometry_comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("frame | old/new root distance m | old/new wrist-to-arm m | old/new foot-y diff m")
    for f in FRAMES:
        o, s = data["old_aligned_global"], data["shared_incam"]
        hand = "black_right_wrist_to_cream_left_upper_arm_m"
        print(f"{f:3d} | {o['root_distance_m'][f]:.3f}/{s['root_distance_m'][f]:.3f}"
              f" | {o[hand][f]:.3f}/{s[hand][f]:.3f}"
              f" | {o['foot_y_cream_minus_black_m'][f]:+.3f}/{s['foot_y_cream_minus_black_m'][f]:+.3f}")
    print("Contact f84-96 median wrist-to-upper-arm m:",
          {k: round(float(np.median(v[hand][84:97])), 3) for k, v in data.items()})
    (out / "readme.json").write_text(json.dumps({
        "sample": "girlhug", "fps": 30,
        "identity": "GVHMR A black = junior B; GVHMR B cream = junior A",
        "old": "SMPL-X global joints with each person's first-frame rigid display alignment applied",
        "shared": "SMPL-X incam joints in the same static-camera coordinate frame",
        "contact_proxy": "black right wrist to cream left shoulder-elbow line segment; ignores hand mesh and skin",
        "foot_proxy": "difference of each person's lowest ankle/foot joint in camera y; positive means cream is lower in camera coordinates",
        "limits": "Camera tilt, floor plane, visibility and actual support state are not estimated. These values alone cannot prove contact or grounded motion."
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", out / "geometry_comparison.csv")


if __name__ == "__main__":
    main()
