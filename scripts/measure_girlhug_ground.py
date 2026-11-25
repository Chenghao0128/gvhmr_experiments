"""Measure displayed foot-to-ground clearance for the shared-camera girlhug render.

Reconstructs the same SMPL vertices and shared display offset as the renderer.
The y=0 display plane is a rendering reference, not a calibrated real floor.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


def compute(body, mapper, pred, camera_to_display, floor_offset_y, length):
    params = pred["smpl_params_incam"]
    foot_min = np.empty(length, np.float32)
    whole_mesh_min = np.empty(length, np.float32)
    with torch.no_grad():
        for start in range(0, length, 16):
            end = min(start + 16, length)
            values = {k: v[start:end].cuda() for k, v in params.items()}
            body_out = body(**values)
            # Same SMPL-X -> SMPL mapping as batch_two_person_shared.py.
            vertices = torch.stack([torch.matmul(mapper, v) for v in body_out.vertices])
            foot_joints = body_out.joints[:, [7, 8, 10, 11], :]
            for i in range(end - start):
                v = vertices[i]
                displayed_height = (v @ camera_to_display)[:, 1] - floor_offset_y
                whole_mesh_min[start + i] = float(displayed_height.min())
                near_foot = torch.linalg.vector_norm(
                    v[:, None, :] - foot_joints[i][None, :, :], dim=-1).min(dim=1).values < 0.25
                if not bool(near_foot.any()):
                    raise RuntimeError(f"No foot-near vertices at frame {start + i}")
                foot_min[start + i] = float(displayed_height[near_foot].min())
    return foot_min, whole_mesh_min


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    job, out = args.job.resolve(), args.output_dir.resolve()
    if out == job or job in out.parents:
        raise ValueError("Output must be outside the job")
    alignment = json.loads((job / "global_display_alignment.json").read_text())
    if alignment.get("source") != "smpl_params_incam for both people":
        raise ValueError("Expected shared-incam display alignment")
    y_offset = float(alignment["common_display_offset"][1])
    camera_to_display = torch.as_tensor(alignment["camera_to_display_row_vectors"],
                                        dtype=torch.float32, device="cuda")
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    mapper = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt",
                        map_location="cpu", weights_only=False).cuda()
    data = {}
    n = None
    for person in "AB":
        path = job / f"person_{person}/input_30fps/hmr4d_results.pt"
        pred = torch.load(path, map_location="cpu", weights_only=False)
        size = len(pred["smpl_params_incam"]["transl"])
        if n is None:
            n = size
        elif size != n:
            raise ValueError("A/B length mismatch")
        data[person] = compute(body, mapper, pred, camera_to_display, y_offset, n)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "display_ground_clearance.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame", "seconds", "orange_A_foot_mesh_min_m", "blue_B_foot_mesh_min_m",
                         "orange_A_whole_mesh_min_m", "blue_B_whole_mesh_min_m"))
        for f in range(n):
            writer.writerow((f, round(f / 30, 4), float(data["A"][0][f]),
                             float(data["B"][0][f]), float(data["A"][1][f]), float(data["B"][1][f])))
    print("Display floor y=0; offset_y=", round(y_offset, 4),
          "m; ground-plane source=", alignment.get("ground_plane_source"))
    print("frame | orange foot clearance m | blue foot clearance m | A minus B m")
    for f in (0, 20, 84, 90, 96, 103, 115, 130, 145, 160, 200, 300, 396):
        a, b = data["A"][0][f], data["B"][0][f]
        print(f"{f:3d} | {a:+.3f} | {b:+.3f} | {a-b:+.3f}")
    for person in "AB":
        values = data[person][0][20:]
        print(person, "f20+ foot clearance median/p95/max (m):",
              [round(float(x), 3) for x in (np.median(values), np.percentile(values, 95), np.max(values))],
              "fraction above 10cm/20cm:",
              [round(float(np.mean(values > limit)), 3) for limit in (0.1, 0.2)])
    (out / "ground_meta.json").write_text(json.dumps({
        "reference": "shared-camera display y=0 from common_display_offset, not independently measured floor",
        "foot": "minimum rendered SMPL mesh vertex within 0.25m of four SMPL-X ankle/foot joints",
        "exclusions": "f0-19 excluded from summary because orange track has no direct observation",
        "limits": "A foot lifted during a step is not necessarily erroneous. Camera pitch and true support plane are uncalibrated."
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", out / "display_ground_clearance.csv")


if __name__ == "__main__":
    main()
