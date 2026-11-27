"""Compare joint-foot and SMPL-X mesh-foot plane evidence on three HHI clips.

Sources: baseline girlhug, approved girlhug V08 final job, oldmanhandshake,
and couplehug. This is a read-only diagnostic, not a root correction.
All planes are camera-space hypotheses. Moving-camera settings need separate
camera validation; the lowest foot-near mesh vertex is only a sole proxy.
"""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch

from screen_baseline13_shared_ground_v02 import stable_support, fit_robust, residual, metrics, get_joints


def foot_mesh_at(body, params, frames, sides):
    points = np.full((len(frames), 3), np.nan, dtype=np.float64)
    for start in range(0, len(frames), 16):
        stop = min(start + 16, len(frames))
        index = torch.as_tensor(frames[start:stop], dtype=torch.long)
        with torch.no_grad():
            out = body(**{key: value[index].cuda() for key, value in params.items()})
            vertices = out.vertices
            anchors = out.joints[:, [7, 10, 8, 11]]
            for local, side in enumerate(sides[start:stop]):
                v = vertices[local]
                pair = anchors[local, [0, 1] if side == 0 else [2, 3]]
                other = anchors[local, [2, 3] if side == 0 else [0, 1]]
                near = torch.linalg.vector_norm(v[:, None] - pair[None], dim=-1).min(dim=1).values
                far = torch.linalg.vector_norm(v[:, None] - other[None], dim=-1).min(dim=1).values
                valid = torch.nonzero((near < .25) & (near <= far), as_tuple=False).flatten()
                if len(valid):
                    chosen = valid[v[valid, 1].argmax()]
                    points[start + local] = v[chosen].cpu().numpy()
    return points


def selected_points(body, job, label, source):
    base = job / f"person_{label}" / "input_30fps"
    pred = torch.load(base / "hmr4d_results.pt", map_location="cpu", weights_only=False)
    params = pred["smpl_params_incam"]
    kp = torch.load(base / "preprocess/vitpose.pt", map_location="cpu", weights_only=False).numpy()
    if len(params["transl"]) != len(kp) or len(source) != len(kp):
        raise ValueError(f"Input frame mismatch for {base}")
    joints = get_joints(body, params)
    frames, joint_points = stable_support(joints, kp, source)
    if len(frames) == 0:
        return dict(frames=frames, joint=joint_points, mesh=np.empty((0, 3)))
    sides = np.linalg.norm(joints[frames][:, [10, 11]] - joint_points[:, None], axis=2).argmin(axis=1)
    mesh = foot_mesh_at(body, params, frames, sides)
    good = np.isfinite(mesh).all(axis=1)
    return dict(frames=frames[good], joint=joint_points[good], mesh=mesh[good],
                excluded_mesh_points=int((~good).sum()))


def describe(a, b, name):
    if len(a) < 32 or len(b) < 16:
        return dict(status="insufficient_support", A_samples=int(len(a)), B_samples=int(len(b)))
    try:
        coeff, condition, inliers = fit_robust(a[::2])
    except ValueError as exc:
        return dict(status="fit_failed", reason=str(exc))
    a_res = residual(a[1::2], coeff)
    b_res = residual(b, coeff)
    half = len(b_res) // 2
    return dict(status="measured", plane_y_ax_bz_c=np.round(coeff, 6).tolist(),
                design_condition=round(condition, 2), A_train_inliers=inliers,
                A_heldout=metrics(a_res), B_cross_person=metrics(b_res),
                B_first_half_signed_m=round(float(np.median(b_res[:half])), 4),
                B_second_half_signed_m=round(float(np.median(b_res[half:])), 4),
                measurement=name)


def camera_rotation_summary(job):
    path = job / "person_A" / "input_30fps" / "preprocess" / "slam_results.pt"
    if not path.is_file():
        return dict(status="no_saved_vo", reason="static run or missing camera estimate")
    try:
        value = torch.load(path, map_location="cpu", weights_only=False)
        rotation = np.asarray(value, dtype=np.float64)
        if rotation.ndim != 3 or rotation.shape[1:] != (4, 4):
            return dict(status="unsupported_vo_shape", shape=list(rotation.shape))
        r = rotation[:, :3, :3]
        if not np.isfinite(r).all() or np.max(np.abs(r @ r.transpose(0, 2, 1) - np.eye(3))) > .01:
            return dict(status="invalid_rotation")
        step = r[1:] @ r[:-1].transpose(0, 2, 1)
        anchored = r @ r[0].T
        def angle(v):
            return np.degrees(np.arccos(np.clip((np.trace(v, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        per_frame, relative_first = angle(step), angle(anchored)
        return dict(status="measured_vo_rotation_only", frames=len(r),
                    step_p95_deg=round(float(np.percentile(per_frame, 95)), 3),
                    step_max_deg=round(float(per_frame.max()), 3),
                    from_first_p95_deg=round(float(np.percentile(relative_first, 95)), 3),
                    from_first_max_deg=round(float(relative_first.max()), 3),
                    limitation="VO rotation is an estimate, not external camera calibration; translation untested")
    except Exception as exc:
        return dict(status="vo_read_error", error=f"{type(exc).__name__}: {exc}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-report", required=True, type=Path)
    p.add_argument("--girlhug-v08-delivery", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    args = p.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = json.loads(args.pilot_report.read_text(encoding="utf-8"))
    by_name = {}
    for row in report:
        ident = row["selected"]["job_id"]
        for key in ("nodlg-girlhug", "nodlg-oldmanhandshake", "nodlg-couplehug"):
            if ident.startswith(key):
                by_name[key] = row
    if len(by_name) != 3:
        raise ValueError(f"Expected girlhug, oldman, couplehug in pilot report: {list(by_name)}")
    delivery = args.girlhug_v08_delivery.resolve()
    provenance = json.loads((delivery / "rebuild_provenance.json").read_text(encoding="utf-8"))
    v08_job = Path(provenance["final_job"])
    if not v08_job.is_dir():
        raise FileNotFoundError(f"V08 job from provenance: {v08_job}")
    items = []
    for key in ("nodlg-girlhug", "nodlg-oldmanhandshake", "nodlg-couplehug"):
        row = by_name[key]
        ident = row["selected"]["job_id"]
        quality = args.pilot_report.parent / ident / "quality" / "quality.npz"
        items.append((key + "_baseline", Path(row["selected"]["job"]), quality,
                      row["selected"]["camera_setting"]))
    items.insert(1, ("nodlg-girlhug_v08", v08_job, delivery / "quality.npz", "static"))
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    results = []
    for label, job, quality, camera in items:
        row = dict(label=label, job=str(job), camera_mode=camera,
                   note="camera-frame plane hypothesis; mesh vertex is a sole proxy")
        row["camera_rotation"] = camera_rotation_summary(job)
        try:
            with np.load(quality, allow_pickle=False) as q:
                sources = {person: q[f"{person}_box_source"].copy() for person in "AB"}
            points = {person: selected_points(body, job, person, sources[person]) for person in "AB"}
            row["support_samples"] = {person: len(points[person]["frames"]) for person in "AB"}
            row["mesh_point_exclusions"] = {person: points[person].get("excluded_mesh_points", 0)
                                            for person in "AB"}
            for measurement in ("joint", "mesh"):
                row[measurement] = describe(points["A"][measurement], points["B"][measurement], measurement)
            row["status"] = "measured"
        except Exception as exc:
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"
        results.append(row)
        (output / "mesh_ground_comparison.json").write_text(json.dumps({"schema": "mesh_ground_comparison_v01",
            "items": results}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(label, row["status"], row.get("support_samples", {}),
              "VO:", row["camera_rotation"], flush=True)
        for method in ("joint", "mesh"):
            d = row.get(method, {})
            if d.get("status") == "measured":
                print(" ", method, "A heldout p95", d["A_heldout"]["p95_abs_m"],
                      "B signed median", d["B_cross_person"]["median_signed_m"],
                      "B p95", d["B_cross_person"]["p95_abs_m"],
                      "B half medians", d["B_first_half_signed_m"], d["B_second_half_signed_m"], flush=True)
    with (output / "mesh_ground_comparison.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["label", "camera_mode", "support_A", "support_B", "type",
                         "A_heldout_p95_m", "B_signed_median_m", "B_p95_m", "B_first_m", "B_second_m", "status"])
        for row in results:
            for method in ("joint", "mesh"):
                d = row.get(method, {})
                writer.writerow([row["label"], row["camera_mode"], row.get("support_samples", {}).get("A", ""),
                    row.get("support_samples", {}).get("B", ""), method,
                    d.get("A_heldout", {}).get("p95_abs_m", ""),
                    d.get("B_cross_person", {}).get("median_signed_m", ""),
                    d.get("B_cross_person", {}).get("p95_abs_m", ""),
                    d.get("B_first_half_signed_m", ""), d.get("B_second_half_signed_m", ""),
                    d.get("status", row["status"])])
    print("Cohort:", dict(Counter(row["status"] for row in results)), flush=True)
    print("Saved", output, flush=True)


if __name__ == "__main__":
    main()
