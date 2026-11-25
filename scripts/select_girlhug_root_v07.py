"""Line search on the rejected v06 root correction; publish only a gated v07.

All changes remain in the fixed-camera root of cream GVHMR B, f25..110.
No new fit is performed and no source job is modified.
"""
import argparse
import copy
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from optimize_girlhug_root_v06 import START, STOP, BODY_COCO, BODY_SMPLX
from optimize_girlhug_root_v06 import contact_distance, get_joints, project


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-job", required=True, type=Path)
    parser.add_argument("--v06-job", required=True, type=Path)
    parser.add_argument("--plane-diagnosis", required=True, type=Path)
    parser.add_argument("--analysis-dir", required=True, type=Path)
    parser.add_argument("--output-job", required=True, type=Path)
    args = parser.parse_args()
    source, v06, analysis, output = (p.resolve() for p in
                                     (args.source_job, args.v06_job, args.analysis_dir, args.output_job))
    if analysis.exists() or output.exists() or source in output.parents:
        raise ValueError("Use fresh separate analysis and candidate paths")
    change = np.load(v06 / "root_correction_camera_xyz_f25_110.npy", allow_pickle=False)
    if change.shape != (STOP - START, 3):
        raise ValueError(f"Unexpected root correction shape {change.shape}")
    change = torch.tensor(change, device="cuda", dtype=torch.float32)
    plane_dir = args.plane_diagnosis.resolve()
    plane = json.loads((plane_dir / "ground_plane_diagnosis.json").read_text())
    a, b, _ = map(float, plane["plane_camera_y_equals_a_x_plus_b_z_plus_c"])
    denom = np.sqrt(1 + a*a + b*b)
    with (plane_dir / "ground_plane_foot_heights.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))[START:STOP]
    original_foot = torch.tensor([[float(row[f"B_{side}_m"]) for side in ("left", "right")]
                                  for row in rows], device="cuda", dtype=torch.float32)
    support = torch.tensor([[int(row[f"B_{side}_candidate"]) for side in ("left", "right")]
                            for row in rows], device="cuda", dtype=torch.bool)
    frames = torch.arange(START, STOP, device="cuda")
    support &= (frames[:, None] >= 35) & (frames[:, None] <= 100)
    pred = {p: torch.load(source / f"person_{p}/input_30fps/hmr4d_results.pt",
                          map_location="cpu", weights_only=False) for p in "AB"}
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    black, cream = (get_joints(body, pred[p]) for p in "AB")
    kp = torch.load(source / "person_B/input_30fps/preprocess/vitpose.pt",
                    map_location="cpu", weights_only=False)[START:STOP].cuda()
    k = pred["B"]["K_fullimg"][START:STOP].cuda()
    observed = kp[:, BODY_COCO, :2]
    valid = (kp[:, BODY_COCO, 2] >= 0.5) & (cream[:, BODY_SMPLX, 2] > 0.05)
    ankle_valid = valid[:, -2:] & ((frames[:, None] >= 35) & (frames[:, None] <= 100))
    if int(support.sum()) < 25 or int(ankle_valid.sum()) < 20:
        raise ValueError("Insufficient support or ankle observations")
    contact_window = slice(84 - START, 97 - START)

    def evaluate(alpha):
        with torch.no_grad():
            d = alpha*change
            h = original_foot + (a*d[:, 0, None] + b*d[:, 2, None] - d[:, 1, None])/denom
            pixels = project(cream[:, BODY_SMPLX] + d[:, None], k)
            error = torch.linalg.vector_norm(pixels - observed, dim=-1)
            contact = contact_distance(black[:, 21], cream[:, 16] + d, cream[:, 18] + d)
            penetration = torch.relu(-h[support])
            return dict(alpha=float(alpha), penetration_median_m=float(penetration.median()),
                        penetration_p95_m=float(torch.quantile(penetration, 0.95)),
                        reprojection_median_px=float(error[valid].median()),
                        reprojection_p95_px=float(torch.quantile(error[valid], 0.95)),
                        ankle_reprojection_p95_px=float(torch.quantile(error[:, -2:][ankle_valid], 0.95)),
                        contact_median_m=float(contact[contact_window].median()),
                        max_root_change_m=float(d.norm(dim=-1).max()),
                        f40_foot_left_right_m=[float(x) for x in h[40 - START]],
                        f84_foot_left_right_m=[float(x) for x in h[84 - START]])

    trial = [evaluate(float(alpha)) for alpha in np.linspace(0, 1, 21)]
    base = trial[0]
    for row in trial:
        row["gate"] = bool(row["penetration_median_m"] <= base["penetration_median_m"] - 0.02
                           and row["reprojection_median_px"] <= base["reprojection_median_px"] + 3
                           and row["reprojection_p95_px"] <= base["reprojection_p95_px"] + 5
                           and row["ankle_reprojection_p95_px"] <= base["ankle_reprojection_p95_px"] + 5
                           and row["contact_median_m"] <= base["contact_median_m"] + 0.03)
    feasible = [row for row in trial if row["gate"]]
    selected = max(feasible, key=lambda x: (base["penetration_median_m"] - x["penetration_median_m"], x["alpha"])) if feasible else None
    analysis.mkdir(parents=True)
    with (analysis / "root_tradeoff.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = [key for key in trial[0] if key not in ("f40_foot_left_right_m", "f84_foot_left_right_m")]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trial)
    diagnosis = dict(schema="girlhug_root_tradeoff_v07", source=str(source), rejected_v06=str(v06),
                     plane=str(plane_dir), baseline=base, selected=selected,
                     gate="median penetration improvement >=0.02m; body 2D median <=+3px, p95 <=+5px; ankle 2D p95 <=+5px; contact <=+0.03m",
                     limitation="Line search on v06 only, not a validated ground truth. Cream person's root changes if candidate saved.")
    (analysis / "root_tradeoff.json").write_text(json.dumps(diagnosis, ensure_ascii=False, indent=2), encoding="utf-8")
    print("alpha | ground median/p95 m | body 2D median/p95 px | ankle 2D p95 px | contact m | gate")
    for row in trial[::2]:
        print(f"{row['alpha']:.2f} | {row['penetration_median_m']:.3f}/{row['penetration_p95_m']:.3f}"
              f" | {row['reprojection_median_px']:.1f}/{row['reprojection_p95_px']:.1f}"
              f" | {row['ankle_reprojection_p95_px']:.1f} | {row['contact_median_m']:.3f} | {row['gate']}")
    if selected is None:
        print("No feasible alpha; no v07 motion was written. Saved diagnostics:", analysis)
        return
    output.mkdir(parents=True)
    shutil.copy2(source / "input_30fps.mp4", output / "input_30fps.mp4")
    for person in "AB":
        shutil.copytree(source / f"person_{person}", output / f"person_{person}")
    for filename in ("tracking_history.pt", "tracking_summary.json"):
        shutil.copy2(source / filename, output / filename)
    updated = copy.deepcopy(pred["B"])
    updated["smpl_params_incam"]["transl"][START:STOP] += (selected["alpha"]*change).cpu()
    torch.save(updated, output / "person_B/input_30fps/hmr4d_results.pt")
    (output / "root_selection_report.json").write_text(json.dumps(diagnosis, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Selected alpha", selected["alpha"], "numeric gate PASS; visual review required")
    print("Saved candidate", output)


if __name__ == "__main__":
    main()
