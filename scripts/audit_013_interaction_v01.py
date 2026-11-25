"""Audit 013 two-person interaction in the cut-aware shared-ground frames.

Outputs per-frame interaction metrics and a JSON summary. The mesh penetration
measurement is an explicitly labelled signed-nearest-vertex proxy, not exact
continuous collision detection. Source jobs are read-only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


MAPPING = [{"black": "B", "white": "A"}, {"black": "A", "white": "B"}]
COCO_BODY = np.arange(5, 17)
TORSO_COCO = [5, 6, 11, 12]


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def model_geometry(body, mapper, params):
    vertices, joints = [], []
    with torch.no_grad():
        for start in range(0, len(params["transl"]), 16):
            stop = min(len(params["transl"]), start + 16)
            out = body(**{key: value[start:stop].cuda() for key, value in params.items()})
            vertices.append(torch.stack([
                torch.matmul(mapper, value) for value in out.vertices]).cpu().numpy())
            joints.append(out.joints[:, :22].cpu().numpy())
    return np.concatenate(vertices).astype(np.float32), np.concatenate(joints).astype(np.float32)


def transform_points(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]


def point_segment_distance(point, start, stop):
    edge = stop - start
    factor = np.sum((point - start) * edge, axis=-1) / np.maximum(np.sum(edge * edge, axis=-1), 1e-12)
    closest = start + np.clip(factor, 0, 1)[..., None] * edge
    return np.linalg.norm(point - closest, axis=-1)


def closest_point_triangle(point, a, b, c):
    """Single point/triangle distance, from Real-Time Collision Detection."""
    ab, ac, ap = b - a, c - a, point - a
    d1, d2 = np.dot(ab, ap), np.dot(ac, ap)
    if d1 <= 0 and d2 <= 0:
        return np.linalg.norm(point - a)
    bp = point - b
    d3, d4 = np.dot(ab, bp), np.dot(ac, bp)
    if d3 >= 0 and d4 <= d3:
        return np.linalg.norm(point - b)
    vc = d1*d4 - d3*d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return np.linalg.norm(point - (a + v*ab))
    cp = point - c
    d5, d6 = np.dot(ab, cp), np.dot(ac, cp)
    if d6 >= 0 and d5 <= d6:
        return np.linalg.norm(point - c)
    vb = d5*d2 - d1*d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return np.linalg.norm(point - (a + w*ac))
    va = d3*d6 - d5*d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return np.linalg.norm(point - (b + w*(c - b)))
    denominator = 1. / (va + vb + vc)
    v, w = vb*denominator, vc*denominator
    return np.linalg.norm(point - (a + ab*v + ac*w))


def wrist_interaction(joints_a, joints_b):
    """For A's left/right wrists, distances to B's two arms and torso proxy."""
    n = len(joints_a)
    arm = np.empty((n, 2), np.float32)
    torso = np.empty((n, 2), np.float32)
    # SMPL-X: hips 1/2, shoulders 16/17, elbows 18/19, wrists 20/21.
    for frame in range(n):
        other = joints_b[frame]
        triangles = ((other[16], other[17], other[1]),
                     (other[17], other[2], other[1]))
        for side, wrist_index in enumerate((20, 21)):
            wrist = joints_a[frame, wrist_index]
            distances = []
            for shoulder, elbow, hand in ((16, 18, 20), (17, 19, 21)):
                distances.append(point_segment_distance(wrist, other[shoulder], other[elbow]))
                distances.append(point_segment_distance(wrist, other[elbow], other[hand]))
            arm[frame, side] = min(distances)
            torso[frame, side] = min(closest_point_triangle(wrist, *triangle)
                                      for triangle in triangles)
    return arm, torso


def vertex_normals(vertices, faces):
    triangle = vertices[faces]
    face_normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    result = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(result, faces[:, corner], face_normal)
    return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12)


def penetration_proxy(source, target, target_normals, sample_step=10):
    """Approximate source vertices lying behind the nearest target surface."""
    sampled = source[::sample_step]
    distance, index = cKDTree(target).query(sampled, k=1)
    direction = sampled - target[index]
    signed = np.sum(direction * target_normals[index], axis=-1)
    # Restrict to a local 8cm neighbourhood; nearest-vertex normal signs are
    # unreliable for distant, separate surfaces.
    depth = np.where((signed < 0) & (distance <= .08), distance, 0.)
    return (float(np.mean(depth > .005)), float(np.mean(depth > .01)),
            float(np.max(depth)), float(np.mean(distance < .02)))


def root_orientation_metrics(global_orient, transform):
    camera_rotation = Rotation.from_rotvec(global_orient).as_matrix()
    world_rotation = transform[:3, :3][None] @ camera_rotation
    forward = world_rotation @ np.array([0., 0., 1.])
    forward[:, 1] = 0
    forward /= np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1e-12)
    yaw = np.arctan2(forward[:, 0], forward[:, 2])
    return world_rotation, yaw


def wrap_degrees(value):
    return (value + 180.) % 360. - 180.


def rotation_step_degrees(rotation):
    result = np.zeros(len(rotation), np.float32)
    if len(rotation) > 1:
        relative = rotation[1:] @ np.swapaxes(rotation[:-1], -1, -2)
        cosine = np.clip((np.trace(relative, axis1=1, axis2=2) - 1.) / 2., -1., 1.)
        result[1:] = np.rad2deg(np.arccos(cosine))
    return result


def keypoint_assignment_cost(current_a, current_b, previous_a, previous_b):
    def cost(first, second):
        valid = (first[COCO_BODY, 2] >= .5) & (second[COCO_BODY, 2] >= .5)
        if valid.sum() < 6:
            return np.nan
        return float(np.median(np.linalg.norm(
            first[COCO_BODY, :2][valid] - second[COCO_BODY, :2][valid], axis=-1)))
    same = cost(current_a, previous_a) + cost(current_b, previous_b)
    swapped = cost(current_a, previous_b) + cost(current_b, previous_a)
    return same, swapped


def finite_summary(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return {"median": float(np.median(values)), "p95": float(np.quantile(values, .95)),
            "max": float(np.max(values))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part1", required=True, type=Path)
    parser.add_argument("--part2", required=True, type=Path)
    parser.add_argument("--ground", required=True, type=Path,
                        help="v3 shared_mesh_ground_v3.npz")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    jobs = [args.part1.resolve(), args.part2.resolve()]
    output = args.output_dir.resolve()
    if output == jobs[0] or output == jobs[1] or any(job in output.parents for job in jobs):
        raise ValueError("Output must be outside source jobs")
    ground_path = args.ground.resolve()
    ground = np.load(ground_path, allow_pickle=False)
    transforms = ground["T_world_from_camera"].astype(np.float64)
    lengths = [int(np.sum(ground["segment_id"] == value)) for value in (0, 1)]
    if transforms.shape != (2, 4, 4) or not np.isfinite(transforms).all():
        raise ValueError("Expected two finite per-shot transforms")
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    mapper = load(Path("hmr4d/utils/body_model/smplx2smpl_sparse.pt")).cuda()
    faces = np.asarray(make_smplx("smpl").faces, np.int64)
    arrays = {
        "frame": np.arange(sum(lengths), dtype=np.int32),
        "time_seconds": np.arange(sum(lengths), dtype=np.float32) / 30,
        "segment_id": ground["segment_id"].astype(np.int8),
        "scene_cut": ground["scene_cut"].astype(bool),
        "T_world_from_camera": transforms.astype(np.float32),
    }
    report = {
        "schema": "013_interaction_audit_v01", "fps": 30,
        "source_jobs": list(map(str, jobs)), "source_ground": str(ground_path),
        "scene_cut_frame": lengths[0], "segments_have_independent_world_frames": True,
        "relative_orientation_convention": "SMPL root local +Z projected onto each shot world XZ; visually validate facing axis",
        "torso_distance_definition": "wrist to two-triangle shoulder/hip torso proxy, not skin surface",
        "penetration_definition": "signed nearest mapped-SMPL vertex-normal proxy; sampled every 10 vertices; local distance <=8cm; not exact collision volume",
        "segments": [],
    }
    offset = 0
    beta_by_identity = {"black": [], "white": []}
    for segment, job in enumerate(jobs):
        transform = transforms[segment]
        n = lengths[segment]
        data = {}
        for identity in ("black", "white"):
            label = MAPPING[segment][identity]
            base = job / f"person_{label}/input_30fps"
            prediction = load(base / "hmr4d_results.pt")
            params = prediction["smpl_params_incam"]
            keypoints = load(base / "preprocess/vitpose.pt").numpy()
            if len(params["transl"]) != n or len(keypoints) != n:
                raise ValueError(f"Frame mismatch {job} {identity}")
            vertices_camera, joints_camera = model_geometry(body, mapper, params)
            vertices_world = transform_points(vertices_camera, transform)
            joints_world = transform_points(joints_camera, transform)
            root_rotation, yaw = root_orientation_metrics(
                params["global_orient"].numpy(), transform)
            beta_by_identity[identity].append(params["betas"].numpy().mean(axis=0))
            data[identity] = {"label": label, "vertices": vertices_world,
                              "joints": joints_world, "kp": keypoints,
                              "rotation": root_rotation, "yaw": yaw}

        black, white = data["black"], data["white"]
        pelvis_vector = white["joints"][:, 0] - black["joints"][:, 0]
        pelvis_distance = np.linalg.norm(pelvis_vector, axis=-1)
        distance_velocity = np.r_[np.nan, np.diff(pelvis_distance) * 30].astype(np.float32)
        relative_yaw = wrap_degrees(np.rad2deg(white["yaw"] - black["yaw"])).astype(np.float32)
        relative_rotation = white["rotation"] @ np.swapaxes(black["rotation"], -1, -2)
        cosine = np.clip((np.trace(relative_rotation, axis1=1, axis2=2) - 1.) / 2., -1., 1.)
        relative_rotation_deg = np.rad2deg(np.arccos(cosine)).astype(np.float32)
        black_arm, black_torso = wrist_interaction(black["joints"], white["joints"])
        white_arm, white_torso = wrist_interaction(white["joints"], black["joints"])

        penetration = {key: np.zeros(n, np.float32) for key in (
            "black_in_white_5mm_ratio", "black_in_white_10mm_ratio",
            "black_in_white_max_depth_m", "black_white_close_surface_2cm_ratio",
            "white_in_black_5mm_ratio", "white_in_black_10mm_ratio",
            "white_in_black_max_depth_m")}
        for frame in range(n):
            black_normals = vertex_normals(black["vertices"][frame], faces)
            white_normals = vertex_normals(white["vertices"][frame], faces)
            biw = penetration_proxy(black["vertices"][frame], white["vertices"][frame], white_normals)
            wib = penetration_proxy(white["vertices"][frame], black["vertices"][frame], black_normals)
            penetration["black_in_white_5mm_ratio"][frame] = biw[0]
            penetration["black_in_white_10mm_ratio"][frame] = biw[1]
            penetration["black_in_white_max_depth_m"][frame] = biw[2]
            penetration["black_white_close_surface_2cm_ratio"][frame] = max(biw[3], wib[3])
            penetration["white_in_black_5mm_ratio"][frame] = wib[0]
            penetration["white_in_black_10mm_ratio"][frame] = wib[1]
            penetration["white_in_black_max_depth_m"][frame] = wib[2]

        same_cost = np.full(n, np.nan, np.float32)
        swapped_cost = np.full(n, np.nan, np.float32)
        identity_suspect = np.zeros(n, bool)
        for frame in range(1, n):
            same, swapped = keypoint_assignment_cost(
                black["kp"][frame], white["kp"][frame],
                black["kp"][frame - 1], white["kp"][frame - 1])
            same_cost[frame], swapped_cost[frame] = same, swapped
            identity_suspect[frame] = bool(
                np.isfinite(same) and np.isfinite(swapped)
                and swapped + 30 < same and swapped < .7*same)

        trajectory_jump = np.zeros(n, bool)
        per_identity = {}
        for identity, actor in data.items():
            step = np.r_[0., np.linalg.norm(np.diff(actor["joints"][:, 0], axis=0), axis=-1)].astype(np.float32)
            angle_step = rotation_step_degrees(actor["rotation"])
            jump = (step > .15) | (angle_step > 25.)
            trajectory_jump |= jump
            prefix = f"{identity}_segment{segment}"
            arrays[prefix + "_pelvis_world"] = actor["joints"][:, 0].astype(np.float32)
            arrays[prefix + "_root_step_m"] = step
            arrays[prefix + "_root_angle_step_deg"] = angle_step
            per_identity[identity] = {
                "root_step_m": finite_summary(step),
                "root_angle_step_deg": finite_summary(angle_step),
                "trajectory_jump_frames_local": np.flatnonzero(jump).tolist(),
                "source_person_label": actor["label"],
            }

        sl = slice(offset, offset + n)
        arrays["pelvis_distance_m"] = arrays.get("pelvis_distance_m", np.full(sum(lengths), np.nan, np.float32))
        arrays["pelvis_distance_velocity_mps"] = arrays.get("pelvis_distance_velocity_mps", np.full(sum(lengths), np.nan, np.float32))
        arrays["relative_yaw_deg"] = arrays.get("relative_yaw_deg", np.full(sum(lengths), np.nan, np.float32))
        arrays["relative_root_rotation_geodesic_deg"] = arrays.get("relative_root_rotation_geodesic_deg", np.full(sum(lengths), np.nan, np.float32))
        arrays["black_wrist_to_white_arm_m"] = arrays.get("black_wrist_to_white_arm_m", np.full((sum(lengths), 2), np.nan, np.float32))
        arrays["black_wrist_to_white_torso_proxy_m"] = arrays.get("black_wrist_to_white_torso_proxy_m", np.full((sum(lengths), 2), np.nan, np.float32))
        arrays["white_wrist_to_black_arm_m"] = arrays.get("white_wrist_to_black_arm_m", np.full((sum(lengths), 2), np.nan, np.float32))
        arrays["white_wrist_to_black_torso_proxy_m"] = arrays.get("white_wrist_to_black_torso_proxy_m", np.full((sum(lengths), 2), np.nan, np.float32))
        arrays["identity_same_assignment_cost_px"] = arrays.get("identity_same_assignment_cost_px", np.full(sum(lengths), np.nan, np.float32))
        arrays["identity_swapped_assignment_cost_px"] = arrays.get("identity_swapped_assignment_cost_px", np.full(sum(lengths), np.nan, np.float32))
        arrays["identity_switch_suspect"] = arrays.get("identity_switch_suspect", np.zeros(sum(lengths), bool))
        arrays["trajectory_jump_suspect"] = arrays.get("trajectory_jump_suspect", np.zeros(sum(lengths), bool))
        arrays["pelvis_distance_m"][sl] = pelvis_distance
        arrays["pelvis_distance_velocity_mps"][sl] = distance_velocity
        arrays["relative_yaw_deg"][sl] = relative_yaw
        arrays["relative_root_rotation_geodesic_deg"][sl] = relative_rotation_deg
        arrays["black_wrist_to_white_arm_m"][sl] = black_arm
        arrays["black_wrist_to_white_torso_proxy_m"][sl] = black_torso
        arrays["white_wrist_to_black_arm_m"][sl] = white_arm
        arrays["white_wrist_to_black_torso_proxy_m"][sl] = white_torso
        arrays["identity_same_assignment_cost_px"][sl] = same_cost
        arrays["identity_swapped_assignment_cost_px"][sl] = swapped_cost
        arrays["identity_switch_suspect"][sl] = identity_suspect
        arrays["trajectory_jump_suspect"][sl] = trajectory_jump
        for key, value in penetration.items():
            if key not in arrays:
                arrays[key] = np.full(sum(lengths), np.nan, np.float32)
            arrays[key][sl] = value

        report["segments"].append({
            "segment_id": segment, "frames": n,
            "original_frame_range": [offset, offset + n - 1],
            "T_world_from_camera": transform.tolist(),
            "pelvis_distance_m": finite_summary(pelvis_distance),
            "absolute_pelvis_distance_velocity_mps": finite_summary(np.abs(distance_velocity)),
            "relative_yaw_deg": finite_summary(np.abs(relative_yaw)),
            "relative_root_rotation_geodesic_deg": finite_summary(relative_rotation_deg),
            "black_wrist_to_white_arm_m": finite_summary(black_arm),
            "black_wrist_to_white_torso_proxy_m": finite_summary(black_torso),
            "white_wrist_to_black_arm_m": finite_summary(white_arm),
            "white_wrist_to_black_torso_proxy_m": finite_summary(white_torso),
            "penetration_proxy_5mm_symmetric_max_ratio": finite_summary(np.maximum(
                penetration["black_in_white_5mm_ratio"], penetration["white_in_black_5mm_ratio"])),
            "penetration_proxy_max_depth_m": finite_summary(np.maximum(
                penetration["black_in_white_max_depth_m"], penetration["white_in_black_max_depth_m"])),
            "identity_switch_suspect_frames_local": np.flatnonzero(identity_suspect).tolist(),
            "trajectory_jump_suspect_frames_local": np.flatnonzero(trajectory_jump).tolist(),
            "people": per_identity,
        })
        offset += n

    report["shape_consistency_across_cut"] = {
        identity: {"betas_l2": float(np.linalg.norm(beta_by_identity[identity][1]
                                                    - beta_by_identity[identity][0]))}
        for identity in ("black", "white")}
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "interaction_quality.npz", **arrays)
    (output / "interaction_quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    transform_meta = {
        "schema": "013_cut_aware_shared_ground_transform_v01",
        "scene_cut_frame": lengths[0], "fps": 30,
        "segments_have_independent_world_frames": True,
        "formula": "column vectors: X_world = T_world_from_camera[segment] @ X_camera_homogeneous",
        "T_world_from_camera": transforms.tolist(),
        "warning": "No cross-shot camera extrinsic calibration; do not join trajectories across frame 310.",
    }
    (output / "shared_ground_transform.json").write_text(
        json.dumps(transform_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", output / "interaction_quality.npz")
    print("Scene cut", lengths[0], "independent segment transforms: 2")
    for row in report["segments"]:
        print("segment", row["segment_id"],
              "pelvis m", row["pelvis_distance_m"],
              "identity suspects", len(row["identity_switch_suspect_frames_local"]),
              "trajectory suspects", len(row["trajectory_jump_suspect_frames_local"]),
              "penetration proxy", row["penetration_proxy_5mm_symmetric_max_ratio"])


if __name__ == "__main__":
    main()
