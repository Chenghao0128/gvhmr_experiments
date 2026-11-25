"""013 v04: conservative local leg/foot pose optimization on persistent contacts.

Keeps the v03 cut-aware per-shot ground transforms and root trajectories.
Only persistent (>3 cm for >=3 frames) support-foot anomalies are optimized.
Every window is independently gated; rejected windows retain v03 motion.
Source jobs are never modified.
"""
import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


MAPPING = [{"black": "B", "white": "A"}, {"black": "A", "white": "B"}]
COCO_LEGS = [11, 12, 13, 14, 15, 16]
SMPLX_LEGS = [1, 2, 4, 5, 7, 8]
# SMPL-X body_pose stores joints 1..21. Chains: hip, knee, ankle, foot.
POSE_COLS = {
    0: [0, 1, 2, 9, 10, 11, 18, 19, 20, 27, 28, 29],
    1: [3, 4, 5, 12, 13, 14, 21, 22, 23, 30, 31, 32],
}
FOOT_ANCHORS = {0: [7, 10], 1: [8, 11]}


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def map_vertices(mapper, vertices):
    return torch.stack([torch.matmul(mapper, value) for value in vertices])


def mesh_feet(body, mapper, params):
    """Return sole proxy points and their fixed mapped-mesh vertex IDs."""
    n = len(params["transl"])
    points = np.full((n, 2, 3), np.nan, np.float32)
    indices = np.full((n, 2), -1, np.int64)
    with torch.no_grad():
        for start in range(0, n, 16):
            stop = min(n, start + 16)
            out = body(**{key: value[start:stop].cuda() for key, value in params.items()})
            verts = map_vertices(mapper, out.vertices)
            for local in range(stop - start):
                anchors = out.joints[local, [7, 10, 8, 11]]
                distance = torch.linalg.vector_norm(
                    verts[local, :, None] - anchors[None], dim=-1)
                left = distance[:, :2].min(dim=1).values
                right = distance[:, 2:].min(dim=1).values
                masks = ((left < .25) & (left < right),
                         (right < .25) & (right <= left))
                for foot, mask in enumerate(masks):
                    # torch.flatnonzero is unavailable in the GVHMR Torch 2.3
                    # environment; this is equivalent and version compatible.
                    ids = torch.nonzero(mask, as_tuple=False).flatten()
                    if len(ids):
                        vertex = ids[verts[local, ids, 1].argmax()]
                        indices[start + local, foot] = int(vertex)
                        points[start + local, foot] = verts[local, vertex].cpu().numpy()
    return points, indices


def project(joints, intrinsics):
    z = joints[..., 2].clamp_min(.05)
    return torch.stack((
        intrinsics[:, None, 0, 0] * joints[..., 0] / z + intrinsics[:, None, 0, 2],
        intrinsics[:, None, 1, 1] * joints[..., 1] / z + intrinsics[:, None, 1, 2]), -1)


def frame_runs(frames, minimum=3):
    frames = sorted(set(int(frame) for frame in frames))
    if not frames:
        return []
    groups, start, previous = [], frames[0], frames[0]
    for frame in frames[1:]:
        if frame != previous + 1:
            if previous - start + 1 >= minimum:
                groups.append((start, previous))
            start = frame
        previous = frame
    if previous - start + 1 >= minimum:
        groups.append((start, previous))
    return groups


def build_windows(height, support, pad=5):
    persistent = np.zeros_like(support, bool)
    runs_by_foot = {"left": [], "right": []}
    for foot, name in ((0, "left"), (1, "right")):
        bad = np.flatnonzero(support[:, foot] & np.isfinite(height[:, foot])
                            & (np.abs(height[:, foot]) > .03))
        for start, stop in frame_runs(bad, minimum=3):
            persistent[start:stop + 1, foot] = True
            runs_by_foot[name].append([start, stop])
    active = persistent.any(axis=1)
    expanded = np.zeros(len(active), bool)
    for frame in np.flatnonzero(active):
        expanded[max(0, frame - pad):min(len(active), frame + pad + 1)] = True
    windows = []
    for start, stop in frame_runs(np.flatnonzero(expanded), minimum=1):
        pairs = np.argwhere(persistent[start:stop + 1])
        pairs[:, 0] += start
        windows.append((start, stop + 1, pairs))
    return windows, runs_by_foot


def statistics(height, support):
    values = height[support]
    values = values[np.isfinite(values)]
    if not len(values):
        return {"samples": 0}
    absolute = np.abs(values)
    return {
        "samples": int(len(values)),
        "signed_p05_p50_p95_m": np.quantile(values, [.05, .5, .95]).tolist(),
        "absolute_median_m": float(np.median(absolute)),
        "absolute_p95_m": float(np.quantile(absolute, .95)),
        "absolute_max_m": float(np.max(absolute)),
        "above_3cm_ratio": float(np.mean(values > .03)),
        "below_minus_3cm_ratio": float(np.mean(values < -.03)),
        "absolute_above_3cm_ratio": float(np.mean(absolute > .03)),
        "absolute_above_5cm_ratio": float(np.mean(absolute > .05)),
    }


def optimize_window(body, mapper, params, kp, intrinsics, vertex_ids,
                    transform, start, stop, pairs, steps, max_delta):
    original_pose = params["body_pose"][start:stop].cuda()
    local_pairs = pairs.copy()
    local_pairs[:, 0] -= start
    sides = sorted(set(int(value) for value in local_pairs[:, 1]))
    cols = sorted({column for side in sides for column in POSE_COLS[side]})
    reference = original_pose[:, cols].detach().clone()
    variable = torch.nn.Parameter(reference.clone())
    batch = {key: value[start:stop].cuda() for key, value in params.items()}
    kp_window = kp[start:stop].cuda()
    k_window = intrinsics[start:stop].cuda()
    rotation_row_y = torch.tensor(transform[1, :3], device="cuda", dtype=torch.float32)
    translation_y = torch.tensor(transform[1, 3], device="cuda", dtype=torch.float32)
    world_rotation = torch.tensor(transform[:3, :3], device="cuda", dtype=torch.float32)
    world_translation = torch.tensor(transform[:3, 3], device="cuda", dtype=torch.float32)
    pair_frames = torch.tensor(local_pairs[:, 0], device="cuda", dtype=torch.long)
    pair_feet = torch.tensor(local_pairs[:, 1], device="cuda", dtype=torch.long)
    pair_vertices = torch.tensor(
        [vertex_ids[frame, foot] for frame, foot in pairs],
        device="cuda", dtype=torch.long)
    if bool((pair_vertices < 0).any()):
        raise ValueError("Missing sole mesh vertex for optimization target")
    edge_previous, edge_next = [], []
    for index in range(1, len(local_pairs)):
        if (local_pairs[index, 1] == local_pairs[index - 1, 1]
                and local_pairs[index, 0] == local_pairs[index - 1, 0] + 1):
            edge_previous.append(index - 1)
            edge_next.append(index)
    edge_previous = torch.tensor(edge_previous, device="cuda", dtype=torch.long)
    edge_next = torch.tensor(edge_next, device="cuda", dtype=torch.long)
    ankle_columns = [4 if side == 0 else 5 for side in sides]

    with torch.no_grad():
        base_out = body(**batch)
        base_verts = map_vertices(mapper, base_out.vertices)
        base_sole = base_verts[pair_frames, pair_vertices].detach()

    optimizer = torch.optim.Adam([variable], lr=.012)
    trace = []

    def evaluate(values, gradients):
        pose = original_pose.clone()
        pose[:, cols] = values
        current = dict(batch)
        current["body_pose"] = pose
        context = torch.enable_grad() if gradients else torch.no_grad()
        with context:
            out = body(**current)
            verts = map_vertices(mapper, out.vertices)
            sole = verts[pair_frames, pair_vertices]
            height = sole @ rotation_row_y + translation_y
            sole_world = sole @ world_rotation.T + world_translation
            legs = out.joints[:, SMPLX_LEGS]
            pixels = project(legs, k_window)
            observed = kp_window[:, COCO_LEGS, :2]
            confidence = kp_window[:, COCO_LEGS, 2]
            valid = (confidence >= .6) & (legs[..., 2] > .05)
            error = torch.linalg.vector_norm(pixels - observed, dim=-1)
        return height, sole, sole_world, error, valid

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        height, sole, sole_world, error, valid = evaluate(variable, True)
        # A one-centimetre contact band avoids forcing every model vertex to an
        # implausibly exact y=0 lock.
        ground_excess = F.relu(height.abs() - .01)
        ground_loss = F.smooth_l1_loss(
            ground_excess / .012, torch.zeros_like(ground_excess), beta=1.)
        if int(valid.sum()):
            reprojection_loss = F.smooth_l1_loss(
                error[valid] / 8., torch.zeros_like(error[valid]), beta=1.)
        else:
            reprojection_loss = torch.zeros((), device="cuda")
        horizontal_loss = ((sole[:, [0, 2]] - base_sole[:, [0, 2]]) / .025).square().mean()
        if len(edge_previous):
            slip = torch.linalg.vector_norm(
                sole_world[edge_next][:, [0, 2]] - sole_world[edge_previous][:, [0, 2]], dim=-1)
            slip_excess = F.relu(slip - .02)
            slip_loss = F.smooth_l1_loss(
                slip_excess / .015, torch.zeros_like(slip_excess), beta=1.)
        else:
            slip_loss = torch.zeros((), device="cuda")
        correction = variable - reference
        prior_loss = (correction / .18).square().mean()
        smooth_loss = ((correction[1:] - correction[:-1]) / .06).square().mean()
        if len(correction) >= 3:
            acceleration_loss = ((correction[2:] - 2*correction[1:-1]
                                  + correction[:-2]) / .04).square().mean()
        else:
            acceleration_loss = torch.zeros((), device="cuda")
        seam_loss = (correction[[0, -1]] / .025).square().mean()
        loss = (ground_loss + 1.8*reprojection_loss + .3*horizontal_loss + .3*slip_loss
                + .35*prior_loss + .25*smooth_loss + .12*acceleration_loss
                + 1.2*seam_loss)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite v04 objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([variable], 3.)
        optimizer.step()
        with torch.no_grad():
            variable.copy_(torch.maximum(torch.minimum(
                variable, reference + max_delta), reference - max_delta))
        if step % 40 == 0 or step == steps - 1:
            trace.append({"step": step, "objective": float(loss.detach()),
                          "target_abs_height_median_m": float(height.abs().median().detach()),
                          "leg_reprojection_median_px": float(error[valid].median().detach())
                          if int(valid.sum()) else None})

    before_h, _, before_world, before_e, before_v = evaluate(reference, False)
    after_h, _, after_world, after_e, after_v = evaluate(variable.detach(), False)
    before_abs = before_h.abs().cpu().numpy()
    after_abs = after_h.abs().cpu().numpy()
    before_error = before_e[before_v].cpu().numpy()
    after_error = after_e[after_v].cpu().numpy()
    before_ankle = before_e[:, ankle_columns][before_v[:, ankle_columns]].cpu().numpy()
    after_ankle = after_e[:, ankle_columns][after_v[:, ankle_columns]].cpu().numpy()
    ankle_available = bool(len(before_ankle) and len(after_ankle))
    if len(edge_previous):
        before_slip = torch.linalg.vector_norm(
            before_world[edge_next][:, [0, 2]] - before_world[edge_previous][:, [0, 2]], dim=-1).cpu().numpy()
        after_slip = torch.linalg.vector_norm(
            after_world[edge_next][:, [0, 2]] - after_world[edge_previous][:, [0, 2]], dim=-1).cpu().numpy()
    else:
        before_slip = np.zeros(0, np.float32)
        after_slip = np.zeros(0, np.float32)
    delta = variable.detach() - reference
    report = {
        "window_local_frames": [start, stop - 1],
        "target_pairs": [[int(frame), "left" if foot == 0 else "right"]
                         for frame, foot in pairs],
        "optimized_sides": ["left" if side == 0 else "right" for side in sides],
        "target_abs_height_before_median_p95_m": [float(np.median(before_abs)),
                                                   float(np.quantile(before_abs, .95))],
        "target_abs_height_after_median_p95_m": [float(np.median(after_abs)),
                                                  float(np.quantile(after_abs, .95))],
        "leg_reprojection_before_median_p95_px": [float(np.median(before_error)),
                                                   float(np.quantile(before_error, .95))],
        "leg_reprojection_after_median_p95_px": [float(np.median(after_error)),
                                                  float(np.quantile(after_error, .95))],
        "target_ankle_reprojection_before_median_p95_px":
            [float(np.median(before_ankle)), float(np.quantile(before_ankle, .95))]
            if ankle_available else [None, None],
        "target_ankle_reprojection_after_median_p95_px":
            [float(np.median(after_ankle)), float(np.quantile(after_ankle, .95))]
            if ankle_available else [None, None],
        "support_horizontal_step_before_median_p95_m":
            [float(np.median(before_slip)), float(np.quantile(before_slip, .95))]
            if len(before_slip) else [None, None],
        "support_horizontal_step_after_median_p95_m":
            [float(np.median(after_slip)), float(np.quantile(after_slip, .95))]
            if len(after_slip) else [None, None],
        "max_axis_angle_component_delta_rad": float(delta.abs().max()),
        "boundary_delta_max_rad": float(delta[[0, -1]].abs().max()),
        "optimization": trace,
    }
    accepted = bool(
        report["target_abs_height_after_median_p95_m"][0]
            <= report["target_abs_height_before_median_p95_m"][0] - .005
        and report["target_abs_height_after_median_p95_m"][1]
            <= report["target_abs_height_before_median_p95_m"][1]
        and report["leg_reprojection_after_median_p95_px"][0]
            <= report["leg_reprojection_before_median_p95_px"][0] + 2.
        and report["leg_reprojection_after_median_p95_px"][1]
            <= report["leg_reprojection_before_median_p95_px"][1] + 4.
        and ankle_available
        and report["target_ankle_reprojection_after_median_p95_px"][0]
            <= report["target_ankle_reprojection_before_median_p95_px"][0] + 3.
        and report["target_ankle_reprojection_after_median_p95_px"][1]
            <= report["target_ankle_reprojection_before_median_p95_px"][1] + 6.
        and (not len(before_slip)
             or report["support_horizontal_step_after_median_p95_m"][1]
                <= max(report["support_horizontal_step_before_median_p95_m"][1] * 1.2,
                       report["support_horizontal_step_before_median_p95_m"][1] + .005))
        # Saturating the angle bound means the unconstrained optimum remains
        # outside the trusted region; require review instead of auto-applying.
        and report["max_axis_angle_component_delta_rad"] < max_delta - 1e-4
        and report["boundary_delta_max_rad"] <= .05)
    report["accepted"] = accepted
    report["gate"] = ("height median improves >=0.5cm and p95 non-worse; leg 2D "
                      "median/p95 +<=2/4px; target ankle +<=3/6px; support horizontal "
                      "step p95 +<=max(20%,0.5cm); max angle must not hit limit; "
                      "boundary <=0.05rad; contact band is +/-1cm")
    updated = params["body_pose"].clone()
    if accepted:
        updated[start:stop, cols] = variable.detach().cpu()
    return updated, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part1", required=True, type=Path)
    parser.add_argument("--part2", required=True, type=Path)
    parser.add_argument("--v3", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--max-angle-delta", type=float, default=.35)
    args = parser.parse_args()
    if not 0 < args.max_angle_delta <= .5:
        parser.error("--max-angle-delta must be in (0, 0.5]")
    sources = [args.part1.resolve(), args.part2.resolve()]
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh v04 output directory: {output}")
    if any(output == source or source in output.parents for source in sources):
        raise ValueError("Output must be outside source jobs")
    v3_path = args.v3.resolve()
    v3 = np.load(v3_path, allow_pickle=False)
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    for parameter in body.parameters():
        parameter.requires_grad_(False)
    mapper = load(Path("hmr4d/utils/body_model/smplx2smpl_sparse.pt")).cuda()
    report = {
        "schema": "013_foot_contact_v04_candidate_v2",
        "iteration": "013_v04",
        "source_iteration": "013_v03",
        "source_jobs": list(map(str, sources)),
        "source_ground": str(v3_path),
        "modified": ("accepted windows only: lower-body pose with +/-1cm contact band, "
                     "ankle reprojection and support-foot slip gates; roots, camera, "
                     "identity, cut and v03 ground frozen"),
        "scene_cut_frame": int(np.sum(v3["segment_id"] == 0)),
        "cross_shot_continuity": False,
        "visual_validation_required": True,
        "segments": [],
    }
    pending = []
    for segment, source in enumerate(sources):
        transform = v3["T_world_from_camera"][segment]
        segment_report = {"segment_id": segment, "people": {}}
        for color in ("black", "white"):
            label = MAPPING[segment][color]
            base = source / f"person_{label}/input_30fps"
            pred = load(base / "hmr4d_results.pt")
            params = pred["smpl_params_incam"]
            kp = load(base / "preprocess/vitpose.pt")
            intrinsics = pred["K_fullimg"]
            feet, vertex_ids = mesh_feet(body, mapper, params)
            height = feet @ transform[1, :3] + transform[1, 3]
            support = v3[f"{color}_segment{segment}_support_mask"].astype(bool)
            if len(feet) != len(support):
                raise ValueError(f"Frame mismatch segment {segment} {color}")
            windows, runs = build_windows(height, support)
            original_statistics = statistics(height, support)
            current = copy.deepcopy(pred)
            window_reports = []
            for start, stop, pairs in windows:
                updated, window_report = optimize_window(
                    body, mapper, current["smpl_params_incam"], kp, intrinsics,
                    vertex_ids, transform, start, stop, pairs, args.steps,
                    args.max_angle_delta)
                if window_report["accepted"]:
                    current["smpl_params_incam"]["body_pose"] = updated
                window_reports.append(window_report)
            final_feet, _ = mesh_feet(body, mapper, current["smpl_params_incam"])
            final_height = final_feet @ transform[1, :3] + transform[1, 3]
            candidate_statistics = statistics(final_height, support)
            # A window can improve its selected targets while worsening other
            # support frames in that same person. Apply a second, person-level
            # regression gate and roll back every window if it fails.
            person_gate = bool(
                candidate_statistics["absolute_median_m"]
                    <= original_statistics["absolute_median_m"] + .001
                and candidate_statistics["absolute_p95_m"]
                    <= original_statistics["absolute_p95_m"] + .002
                and candidate_statistics["absolute_max_m"]
                    <= original_statistics["absolute_max_m"] + .01
                and candidate_statistics["absolute_above_3cm_ratio"]
                    <= original_statistics["absolute_above_3cm_ratio"] + 1e-9
                and candidate_statistics["absolute_above_5cm_ratio"]
                    <= original_statistics["absolute_above_5cm_ratio"] + 1e-9)
            for window_report in window_reports:
                window_report["locally_accepted"] = window_report["accepted"]
                window_report["applied_after_person_gate"] = bool(
                    window_report["accepted"] and person_gate)
            if not person_gate:
                current = copy.deepcopy(pred)
                final_statistics = original_statistics
            else:
                final_statistics = candidate_statistics
            person_report = {
                "source_person_label": label,
                "persistent_abnormal_runs_local": runs,
                "candidate_windows": len(windows),
                "locally_accepted_windows": int(sum(
                    row["locally_accepted"] for row in window_reports)),
                "applied_windows": int(sum(
                    row["applied_after_person_gate"] for row in window_reports)),
                "person_level_gate_passed": person_gate,
                "person_level_gate": ("median <= before+0.1cm; p95 <= before+0.2cm; "
                                      "max <= before+1cm; >3cm and >5cm ratios non-worse; "
                                      "failure rolls back this person's complete v04 change"),
                "before": original_statistics,
                "candidate_before_person_gate": candidate_statistics,
                "after": final_statistics,
                "windows": window_reports,
            }
            segment_report["people"][color] = person_report
            pending.append((segment, label, current))
        report["segments"].append(segment_report)

    output.mkdir(parents=True)
    job_names = []
    for segment, source in enumerate(sources):
        destination = output / f"part{segment + 1}_v04"
        shutil.copytree(source, destination)
        job_names.append(str(destination))
        for seg, label, prediction in pending:
            if seg == segment:
                torch.save(prediction,
                           destination / f"person_{label}/input_30fps/hmr4d_results.pt")
        metadata = {
            "iteration": "013_v04", "source_job": str(source),
            "scene_segment": segment,
            "warning": ("smpl_params_incam contains accepted v04 lower-body changes; "
                        "source smpl_params_global remains stale and must not be used. "
                        "Use v03 per-shot shared-ground transform and re-export after audit."),
        }
        (destination / "013_v04_iteration.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    report["output_jobs"] = job_names
    (output / "013_v04_optimization_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved 013 v04 isolated candidate", output)
    for segment in report["segments"]:
        for color, row in segment["people"].items():
            print("segment", segment["segment_id"], color,
                  "windows", row["candidate_windows"],
                  "local accepted", row["locally_accepted_windows"],
                  "applied", row["applied_windows"],
                  "person gate", row["person_level_gate_passed"],
                  "|h|>3cm", round(row["before"].get("absolute_above_3cm_ratio", 0), 4),
                  "->", round(row["after"].get("absolute_above_3cm_ratio", 0), 4))
            for window in row["windows"]:
                print(" ", window["window_local_frames"], window["optimized_sides"],
                      "local accepted", window["locally_accepted"],
                      "applied", window["applied_after_person_gate"],
                      "height med/p95", [round(x, 4) for x in window["target_abs_height_before_median_p95_m"]],
                      "->", [round(x, 4) for x in window["target_abs_height_after_median_p95_m"]],
                      "2D med/p95", [round(x, 2) for x in window["leg_reprojection_before_median_p95_px"]],
                      "->", [round(x, 2) for x in window["leg_reprojection_after_median_p95_px"]],
                      "ankle", [round(x, 2) if x is not None else None
                                for x in window["target_ankle_reprojection_before_median_p95_px"]],
                      "->", [round(x, 2) if x is not None else None
                             for x in window["target_ankle_reprojection_after_median_p95_px"]],
                      "slip p95", window["support_horizontal_step_before_median_p95_m"][1],
                      "->", window["support_horizontal_step_after_median_p95_m"][1])
    print("Source jobs unchanged; old independent global parameters in copied jobs are stale")


if __name__ == "__main__":
    main()
