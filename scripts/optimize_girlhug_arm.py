"""Pilot: adjust only black A's right shoulder/elbow around girlhug f84-96.

Frozen: both roots, cream B, all other body joints, and all frames outside
f78-102. Optimizes 3D hand-to-upper-arm proximity while penalizing changes
to observed 2D elbow/wrist, original angles, and temporal discontinuities.
Always writes to a new output job. The result still requires visual review.
"""
import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import torch

START, END = 78, 103          # Python slice; contact f84..96 inclusive
CONTACT = slice(84 - START, 97 - START)
JOINT_COLS = [48, 49, 50, 54, 55, 56]  # right shoulder 17, right elbow 19


def project(joint, k):
    z = joint[..., 2].clamp_min(0.05)
    return torch.stack((k[..., 0, 0] * joint[..., 0] / z + k[..., 0, 2],
                        k[..., 1, 1] * joint[..., 1] / z + k[..., 1, 2]), dim=-1)


def segment_distance(point, shoulder, elbow):
    edge = elbow - shoulder
    t = ((point - shoulder) * edge).sum(-1) / (edge.square().sum(-1) + 1e-9)
    closest = shoulder + t.clamp(0, 1)[:, None] * edge
    return torch.linalg.vector_norm(point - closest, dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-job", required=True, type=Path)
    parser.add_argument("--output-job", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--max-component-delta", type=float, default=0.6,
                        help="Maximum absolute change of any optimized axis-angle component in radians")
    args = parser.parse_args()
    if not 0 < args.max_component_delta <= 0.8:
        parser.error("--max-component-delta must be in (0, 0.8]")
    source, output = args.source_job.resolve(), args.output_job.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh output job: {output}")
    if output == source or source in output.parents:
        raise ValueError("Output must be outside the source job")
    paths = {p: source / f"person_{p}/input_30fps/hmr4d_results.pt" for p in "AB"}
    pred = {p: torch.load(path, map_location="cpu", weights_only=False) for p, path in paths.items()}
    n = len(pred["A"]["smpl_params_incam"]["body_pose"])
    if n != len(pred["B"]["smpl_params_incam"]["body_pose"]) or n < END:
        raise ValueError("A/B frame count or contact interval mismatch")
    if not torch.allclose(pred["A"]["K_fullimg"], pred["B"]["K_fullimg"]):
        raise ValueError("A/B camera intrinsics differ")
    original = pred["A"]["smpl_params_incam"]["body_pose"][START:END].cuda()
    reference = original[:, JOINT_COLS].detach().clone()
    kp = torch.load(source / "person_A/input_30fps/preprocess/vitpose.pt",
                    map_location="cpu", weights_only=False)[START:END].cuda()
    k = pred["A"]["K_fullimg"][START:END].cuda()
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    for parameter in body.parameters():
        parameter.requires_grad_(False)

    def inputs(person, body_pose=None):
        values = pred[person]["smpl_params_incam"]
        batch = {name: tensor[START:END].cuda() for name, tensor in values.items()}
        if body_pose is not None:
            batch["body_pose"] = body_pose
        return batch

    with torch.no_grad():
        cream_joints = body(**inputs("B")).joints[:, :22].detach()
        shoulder, elbow = cream_joints[:, 16], cream_joints[:, 18]
    variable = torch.nn.Parameter(reference.clone())
    optimizer = torch.optim.Adam([variable], lr=0.02)
    # Only COCO right elbow (8) and wrist (10); reliable visibility gates losses.
    observed = kp[:, [8, 10], :2]
    confident = (kp[:, [8, 10], 2] >= 0.5).float()
    iteration_log = []
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        updated = original.clone()
        updated[:, JOINT_COLS] = variable
        joints = body(**inputs("A", body_pose=updated)).joints[:, :22]
        distance = segment_distance(joints[:, 21], shoulder, elbow)
        pixels = project(joints[:, [19, 21]], k[:, None])
        pixel_error = torch.linalg.vector_norm(pixels - observed, dim=-1)
        weight = confident.sum().clamp_min(1)
        reproj_loss = (confident * (pixel_error / 10).square()).sum() / weight
        contact_loss = (distance[CONTACT] / 0.10).square().mean()
        pose_loss = ((variable - reference) / 0.5).square().mean()
        correction = variable - reference
        seam_loss = correction[[0, -1]].square().mean() / (0.1 ** 2)
        smooth_loss = (correction[1:] - correction[:-1]).square().mean() / (0.10 ** 2)
        loss = (contact_loss + 1.0 * reproj_loss + 0.35 * pose_loss
                + 1.0 * seam_loss + 0.3 * smooth_loss)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite optimization objective at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([variable], 5.0)
        optimizer.step()
        with torch.no_grad():
            lower = reference - args.max_component_delta
            upper = reference + args.max_component_delta
            variable.copy_(torch.maximum(torch.minimum(variable, upper), lower))
        if step % 30 == 0 or step == args.steps - 1:
            iteration_log.append(dict(step=step, objective=float(loss.item()),
                                      contact_m=float(distance[CONTACT].median().item()),
                                      elbow_wrist_reprojection_px=float(
                                          (pixel_error * confident).sum().div(weight).item())))

    def measure(angle_values):
        with torch.no_grad():
            pose = original.clone()
            pose[:, JOINT_COLS] = angle_values
            joints = body(**inputs("A", body_pose=pose)).joints[:, :22]
            dist = segment_distance(joints[:, 21], shoulder, elbow)
            pixels = project(joints[:, [19, 21]], k[:, None])
            error = torch.linalg.vector_norm(pixels - observed, dim=-1)
            report = {}
            for f in (84, 90, 96):
                i = f - START
                report[str(f)] = dict(contact_m=float(dist[i]),
                                      wrist_elbow_reprojection_px=float(
                                          (error[i] * confident[i]).sum() / confident[i].sum().clamp_min(1)))
            return report, float(dist[CONTACT].median()), float(
                (error[CONTACT] * confident[CONTACT]).sum() /
                confident[CONTACT].sum().clamp_min(1))

    before, before_contact, before_2d = measure(reference)
    after, after_contact, after_2d = measure(variable.detach())
    maximum_angle_delta = float((variable.detach() - reference).abs().max())
    numeric_gate = (after_contact <= 0.12 and after_2d <= before_2d + 3.0
                    and maximum_angle_delta <= 0.8)
    report = dict(method="black A right shoulder/elbow only, f78-102; cream B frozen",
                  experiment_name=output.name,
                  max_component_delta_limit_rad=args.max_component_delta,
                  before=dict(frames=before, contact_median_m=before_contact,
                              elbow_wrist_2d_mean_px=before_2d),
                  after=dict(frames=after, contact_median_m=after_contact,
                             elbow_wrist_2d_mean_px=after_2d),
                  max_axis_angle_component_delta_rad=maximum_angle_delta,
                  contact_improved=after_contact < before_contact,
                  numeric_gate_passed=bool(numeric_gate),
                  numeric_gate="contact median <=0.12m; 2D mean increase <=3px; max angle component change <=0.8rad; visual validation still mandatory",
                  caution="Pilot, not validated contact or completed world/ground. Only incam A pose was edited; original independent global parameters are stale.",
                  optimization=iteration_log)
    # Copy the existing complete experiment, then change one pose tensor only.
    output.mkdir(parents=True)
    shutil.copy2(source / "input_30fps.mp4", output / "input_30fps.mp4")
    for person in "AB":
        dst = output / f"person_{person}/input_30fps"
        dst.mkdir(parents=True)
        shutil.copy2(paths[person], dst / "hmr4d_results.pt")
        src_pre = source / f"person_{person}/input_30fps/preprocess"
        (dst / "preprocess").mkdir()
        for filename in ("vitpose.pt", "bbx.pt"):
            shutil.copy2(src_pre / filename, dst / "preprocess" / filename)
    result = copy.deepcopy(pred["A"])
    result["smpl_params_incam"]["body_pose"][START:END, JOINT_COLS] = variable.detach().cpu()
    torch.save(result, output / "person_A/input_30fps/hmr4d_results.pt")
    for filename in ("tracking_history.pt", "tracking_summary.json"):
        shutil.copy2(source / filename, output / filename)
    (output / "arm_optimization_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Before: contact median", round(before_contact, 3), "m, right elbow/wrist 2D mean", round(before_2d, 1), "px")
    print("After:  contact median", round(after_contact, 3), "m, right elbow/wrist 2D mean", round(after_2d, 1), "px")
    print("Maximum axis-angle component delta:", round(maximum_angle_delta, 3), "rad")
    print("Numeric gate:", "PASS" if numeric_gate else "FAIL (diagnostic candidate only)")
    print("Saved isolated candidate:", output)


if __name__ == "__main__":
    main()
