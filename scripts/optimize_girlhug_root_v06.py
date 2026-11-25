"""Constrained root-only ground feasibility test for girlhug, f25..110.

GVHMR B = cream dress (junior's fixed A); A = black dress. All B body angles,
A motion, camera, ground plane, and frames outside the window stay frozen.
Results are candidates until the numeric and visual gates pass.
"""
import argparse
import copy
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


START, STOP = 25, 111
BODY_COCO = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
BODY_SMPLX = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]


def project(joints, k):
    z = joints[..., 2].clamp_min(0.05)
    return torch.stack((k[:, None, 0, 0] * joints[..., 0] / z + k[:, None, 0, 2],
                        k[:, None, 1, 1] * joints[..., 1] / z + k[:, None, 1, 2]), dim=-1)


def contact_distance(wrist, shoulder, elbow):
    arm = elbow - shoulder
    factor = ((wrist - shoulder) * arm).sum(-1) / arm.square().sum(-1).clamp_min(1e-9)
    closest = shoulder + factor.clamp(0, 1)[:, None] * arm
    return torch.linalg.vector_norm(wrist - closest, dim=-1)


def get_joints(body, pred):
    params = pred["smpl_params_incam"]
    with torch.no_grad():
        result = body(**{k: v[START:STOP].cuda() for k, v in params.items()})
    return result.joints[:, :22].detach()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-job", required=True, type=Path)
    p.add_argument("--plane-diagnosis", required=True, type=Path)
    p.add_argument("--output-job", required=True, type=Path)
    p.add_argument("--steps", type=int, default=350)
    args = p.parse_args()
    source, output = args.source_job.resolve(), args.output_job.resolve()
    if output.exists() or output == source or source in output.parents:
        raise ValueError(f"Output must be a fresh sibling job: {output}")
    plane_path = args.plane_diagnosis.resolve()
    report = json.loads((plane_path / "ground_plane_diagnosis.json").read_text())
    a, b, c = map(float, report["plane_camera_y_equals_a_x_plus_b_z_plus_c"])
    denominator = np.sqrt(1 + a*a + b*b)
    with (plane_path / "ground_plane_foot_heights.csv").open(encoding="utf-8-sig", newline="") as stream:
        ground = list(csv.DictReader(stream))
    original_h = torch.tensor([[float(row[f"B_{side}_m"]) for side in ("left", "right")]
                               for row in ground[START:STOP]], device="cuda", dtype=torch.float32)
    support = torch.tensor([[int(row[f"B_{side}_candidate"]) for side in ("left", "right")]
                            for row in ground[START:STOP]], device="cuda", dtype=torch.bool)
    frames = torch.arange(START, STOP, device="cuda")
    support &= (frames[:, None] >= 35) & (frames[:, None] <= 100)
    if int(support.sum()) < 25:
        raise ValueError("Too few high-confidence, low-motion feet in the diagnostic CSV")
    pred = {person: torch.load(source / f"person_{person}/input_30fps/hmr4d_results.pt",
                               map_location="cpu", weights_only=False) for person in "AB"}
    if len(pred["B"]["smpl_params_incam"]["transl"]) < STOP:
        raise ValueError("Video shorter than optimization window")
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    black, cream = (get_joints(body, pred[person]) for person in "AB")
    k = pred["B"]["K_fullimg"][START:STOP].cuda()
    kp = torch.load(source / "person_B/input_30fps/preprocess/vitpose.pt",
                    map_location="cpu", weights_only=False)[START:STOP].cuda()
    targets = kp[:, BODY_COCO, :2]
    valid = (kp[:, BODY_COCO, 2] >= 0.5) & (cream[:, BODY_SMPLX, 2] > 0.05)
    if int(valid.sum()) < 100:
        raise ValueError("Too few reliable 2D body observations")
    contact_slice = slice(84 - START, 97 - START)
    initial_contact = contact_distance(black[:, 21], cream[:, 16], cream[:, 18]).detach()
    delta = torch.nn.Parameter(torch.zeros(STOP - START, 3, device="cuda"))
    opt = torch.optim.Adam([delta], lr=0.006)
    trace = []

    def metrics(change):
        foot_height = original_h + (a*change[:, 0, None] + b*change[:, 2, None]
                                    - change[:, 1, None])/denominator
        joints = cream[:, BODY_SMPLX] + change[:, None]
        pixels = project(joints, k)
        error = torch.linalg.vector_norm(pixels - targets, dim=-1)
        contact = contact_distance(black[:, 21], cream[:, 16] + change,
                                   cream[:, 18] + change)
        return foot_height, error, contact

    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        foot, error, contact = metrics(delta)
        # Foot support is a candidate, not a hard contact label. Penalize
        # penetration; allow small positive heights for movement and shoes.
        ground_loss = (F.relu(-foot[support]) / 0.04).square().mean()
        reprojection_loss = F.smooth_l1_loss((error[valid] / 10),
                                             torch.zeros_like(error[valid]), beta=1.0)
        contact_loss = (F.relu(contact[contact_slice] - initial_contact[contact_slice] - 0.02)
                        / 0.04).square().mean()
        prior_loss = (delta / 0.15).square().mean()
        velocity_loss = ((delta[1:] - delta[:-1]) / 0.03).square().mean()
        acceleration_loss = ((delta[2:] - 2*delta[1:-1] + delta[:-2]) / 0.015).square().mean()
        seam_loss = (delta[[0, -1]] / 0.02).square().mean()
        loss = (ground_loss + 2.0*reprojection_loss + 2.0*contact_loss
                + 0.25*prior_loss + 0.3*velocity_loss + 0.2*acceleration_loss + seam_loss)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite optimization objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([delta], 2.0)
        opt.step()
        with torch.no_grad():
            norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            delta.mul_((0.2/norm).clamp(max=1.0))
        if step % 50 == 0 or step == args.steps - 1:
            trace.append(dict(step=step, objective=float(loss.detach()),
                              penetration_m=float(F.relu(-foot[support]).median().detach()),
                              reprojection_median_px=float(error[valid].median().detach())))

    def summary(change):
        with torch.no_grad():
            foot, error, contact = metrics(change)
            by_frame = {}
            for frame in (40, 50, 84, 90, 96):
                idx = frame - START
                by_frame[str(frame)] = dict(foot_left_right_m=foot[idx].cpu().tolist(),
                                            reprojection_median_px=float(error[idx][valid[idx]].median()),
                                            contact_m=float(contact[idx]),
                                            delta_xyz_m=change[idx].cpu().tolist())
            return dict(frames=by_frame,
                        ground_penetration_median_m=float(F.relu(-foot[support]).median()),
                        ground_penetration_p95_m=float(torch.quantile(F.relu(-foot[support]), .95)),
                        reprojection_median_px=float(error[valid].median()),
                        reprojection_p95_px=float(torch.quantile(error[valid], .95)),
                        contact_f84_96_median_m=float(contact[contact_slice].median()))

    baseline = summary(torch.zeros_like(delta))
    adjusted = summary(delta.detach())
    passed = (baseline["ground_penetration_median_m"] - adjusted["ground_penetration_median_m"] >= 0.03
              and adjusted["reprojection_median_px"] <= baseline["reprojection_median_px"] + 3
              and adjusted["reprojection_p95_px"] <= baseline["reprojection_p95_px"] + 5
              and adjusted["contact_f84_96_median_m"] <= baseline["contact_f84_96_median_m"] + 0.03
              and float(delta.detach().norm(dim=-1).max()) <= 0.201)
    output.mkdir(parents=True)
    shutil.copy2(source / "input_30fps.mp4", output / "input_30fps.mp4")
    for person in "AB":
        shutil.copytree(source / f"person_{person}", output / f"person_{person}")
    for filename in ("tracking_history.pt", "tracking_summary.json"):
        shutil.copy2(source / filename, output / filename)
    updated = copy.deepcopy(pred["B"])
    updated["smpl_params_incam"]["transl"][START:STOP] += delta.detach().cpu()
    torch.save(updated, output / "person_B/input_30fps/hmr4d_results.pt")
    metadata = dict(schema="girlhug_root_ground_v06", experiment=output.name,
                    source_job=str(source), plane_diagnosis=str(plane_path),
                    modified="only cream GVHMR B incam root translation f25..110",
                    baseline=baseline, adjusted=adjusted, numeric_gate_passed=bool(passed),
                    max_root_change_m=float(delta.detach().norm(dim=-1).max()),
                    warning="Feasibility candidate only; independent global parameters stale, junior's fixed cream anchor changed. Visual and downstream contact validation mandatory.",
                    optimization=trace)
    (output / "root_ground_report.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    np.save(output / "root_correction_camera_xyz_f25_110.npy", delta.detach().cpu().numpy())
    print("before: penetration median/p95 m", round(baseline["ground_penetration_median_m"], 3),
          round(baseline["ground_penetration_p95_m"], 3), "2D median/p95 px",
          round(baseline["reprojection_median_px"], 1), round(baseline["reprojection_p95_px"], 1),
          "contact m", round(baseline["contact_f84_96_median_m"], 3))
    print("after:  penetration median/p95 m", round(adjusted["ground_penetration_median_m"], 3),
          round(adjusted["ground_penetration_p95_m"], 3), "2D median/p95 px",
          round(adjusted["reprojection_median_px"], 1), round(adjusted["reprojection_p95_px"], 1),
          "contact m", round(adjusted["contact_f84_96_median_m"], 3))
    print("max root delta m", round(metadata["max_root_change_m"], 3),
          "numeric gate", "PASS" if passed else "FAIL; do not publish")
    for frame in (40, 50, 84, 90, 96):
        print("f"+str(frame), "foot before/after",
              [round(x, 3) for x in baseline["frames"][str(frame)]["foot_left_right_m"]],
              [round(x, 3) for x in adjusted["frames"][str(frame)]["foot_left_right_m"]],
              "delta xyz", [round(x, 3) for x in adjusted["frames"][str(frame)]["delta_xyz_m"]])
    print("Saved diagnostic candidate", output)


if __name__ == "__main__":
    main()
