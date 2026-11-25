"""Independent audit of girlhug v05 -> v07 using saved motions and observations.

No inference or motion edits. Uses the previously fitted candidate plane as a
diagnostic reference; it is not external proof of the physical floor.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


COCO_BODY = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
SMPLX_BODY = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]
FRAMES = (20, 24, 25, 30, 40, 50, 60, 84, 90, 96, 103, 109, 110, 111, 115, 160)


def read(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def quantiles(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0, "median": None, "p95": None, "max": None}
    return {"n": int(len(x)), "median": float(np.median(x)),
            "p95": float(np.percentile(x, 95)), "max": float(np.max(x))}


def pose_joints(body, pred, start, stop):
    parts = []
    params = pred["smpl_params_incam"]
    with torch.no_grad():
        for lo in range(start, stop, 32):
            hi = min(lo + 32, stop)
            p = {k: v[lo:hi].cuda() for k, v in params.items()}
            parts.append(body(**p).joints[:, :22].detach().cpu().numpy())
    return np.concatenate(parts)


def reprojection(joints, kp, k):
    p = joints[:, SMPLX_BODY]
    z = np.maximum(p[..., 2], 0.05)
    xy = np.stack((k[:, None, 0, 0]*p[..., 0]/z + k[:, None, 0, 2],
                   k[:, None, 1, 1]*p[..., 1]/z + k[:, None, 1, 2]), axis=-1)
    error = np.linalg.norm(xy - kp[:, COCO_BODY, :2], axis=-1)
    valid = (kp[:, COCO_BODY, 2] >= 0.5) & (p[..., 2] > 0.05)
    return error, valid


def wrist_to_arm(a, b):
    wrist, shoulder, elbow = a[:, 21], b[:, 16], b[:, 18]
    edge = elbow - shoulder
    factor = np.clip(((wrist-shoulder)*edge).sum(-1) /
                     np.maximum((edge*edge).sum(-1), 1e-9), 0, 1)
    return np.linalg.norm(wrist - (shoulder + factor[:, None]*edge), axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v05", required=True, type=Path)
    parser.add_argument("--v07", required=True, type=Path)
    parser.add_argument("--plane-diagnosis", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    old, new, plane, out = (p.resolve() for p in
                            (args.v05, args.v07, args.plane_diagnosis, args.output_dir))
    if out.exists() or out in (old, new):
        raise ValueError("Choose a new output directory distinct from the jobs")
    predictions = {}
    kp = {}
    for version, job in (("v05", old), ("v07", new)):
        predictions[version] = {p: read(job / f"person_{p}/input_30fps/hmr4d_results.pt") for p in "AB"}
        kp[version] = {p: read(job / f"person_{p}/input_30fps/preprocess/vitpose.pt").numpy() for p in "AB"}
    n = len(kp["v05"]["A"])
    if n != 397 or any(len(kp[v][p]) != n for v in predictions for p in "AB"):
        raise ValueError("Unexpected A/B processed-frame count")
    for p in "AB":
        if not np.array_equal(kp["v05"][p], kp["v07"][p]):
            raise ValueError(f"{p} 2D observations changed")
        if not torch.equal(predictions["v05"][p]["K_fullimg"],
                           predictions["v07"][p]["K_fullimg"]):
            raise ValueError(f"{p} camera intrinsics changed")
    for key in ("body_pose", "betas", "global_orient", "transl"):
        if not torch.equal(predictions["v05"]["A"]["smpl_params_incam"][key],
                           predictions["v07"]["A"]["smpl_params_incam"][key]):
            raise ValueError("Orange A incam changed unexpectedly")
        if key != "transl" and not torch.equal(predictions["v05"]["B"]["smpl_params_incam"][key],
                                                predictions["v07"]["B"]["smpl_params_incam"][key]):
            raise ValueError(f"Blue B {key} changed unexpectedly")
    old_root = predictions["v05"]["B"]["smpl_params_incam"]["transl"].numpy()
    new_root = predictions["v07"]["B"]["smpl_params_incam"]["transl"].numpy()
    correction = new_root - old_root
    if not np.allclose(correction[:25], 0, atol=1e-6) or not np.allclose(correction[111:], 0, atol=1e-6):
        raise ValueError("Root correction leaked outside f25..110")
    plane_info = json.loads((plane / "ground_plane_diagnosis.json").read_text())
    a, b, _ = map(float, plane_info["plane_camera_y_equals_a_x_plus_b_z_plus_c"])
    denom = np.sqrt(1 + a*a + b*b)
    with (plane / "ground_plane_foot_heights.csv").open(encoding="utf-8-sig", newline="") as stream:
        foot_rows = list(csv.DictReader(stream))
    if len(foot_rows) != n:
        raise ValueError("Ground diagnostic frame count mismatch")
    foot_old = np.array([[float(row[f"B_{side}_m"]) for side in ("left", "right")]
                         for row in foot_rows])
    foot_new = foot_old + (a*correction[:, 0, None] + b*correction[:, 2, None]
                           - correction[:, 1, None])/denom
    support = np.array([[int(row[f"B_{side}_candidate"]) for side in ("left", "right")]
                        for row in foot_rows], dtype=bool)
    support[:35] = False
    support[101:] = False
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    joints = {"A": pose_joints(body, predictions["v05"]["A"], 25, 111)}
    for version in ("v05", "v07"):
        joints[version] = pose_joints(body, predictions[version]["B"], 25, 111)
    k = predictions["v05"]["B"]["K_fullimg"][25:111].numpy()
    errors = {v: reprojection(joints[v], kp[v]["B"][25:111], k) for v in ("v05", "v07")}
    if not np.array_equal(errors["v05"][1], errors["v07"][1]):
        raise ValueError("2D validity mask changed")
    valid = errors["v05"][1]
    ankle_valid = valid[:, -2:].copy()
    ankle_valid[:10] = False
    ankle_valid[76:] = False
    contact = {v: wrist_to_arm(joints["A"], joints[v])[84-25:97-25] for v in ("v05", "v07")}
    root_a = predictions["v05"]["A"]["smpl_params_incam"]["transl"].numpy()
    relative = {v: np.linalg.norm(predictions[v]["B"]["smpl_params_incam"]["transl"].numpy()
                                    - root_a, axis=1) for v in ("v05", "v07")}
    result = {"schema":"girlhug_v07_independent_audit_v1", "frames":n,
              "identity":"GVHMR A orange black = junior B; GVHMR B blue cream = junior A",
              "invariants":{"orange_A_unchanged":True,"body_pose_and_orient_unchanged":True,
                            "kp2d_unchanged":True,"B_root_only_f25_110":True,
                            "root_delta_max_m":float(np.linalg.norm(correction,axis=1).max())},
              "plane":"candidate from predicted feet; not external physical ground",
              "support_foot_count":int(support.sum()), "metrics":{}}
    for version in ("v05", "v07"):
        err = errors[version][0]
        foot = foot_old if version == "v05" else foot_new
        penetration = np.maximum(-foot[support], 0)
        result["metrics"][version] = dict(
            penetration_m=quantiles(penetration),
            fraction_support_penetrates_over_3cm=float(np.mean(penetration > .03)),
            fraction_support_penetrates_over_5cm=float(np.mean(penetration > .05)),
            body_reprojection_px=quantiles(err[valid]),
            ankle_reprojection_px=quantiles(err[:, -2:][ankle_valid]),
            contact_f84_96_m=quantiles(contact[version]),
            relative_root_distance_f84_96_m=quantiles(relative[version][84:97]))
    result["frame_checks"] = {}
    for f in FRAMES:
        result["frame_checks"][str(f)] = dict(
            blue_foot_v05_m=foot_old[f].tolist(), blue_foot_v07_m=foot_new[f].tolist(),
            B_root_delta_xyz_m=correction[f].tolist(),
            relative_pelvis_distance_v05_m=float(relative["v05"][f]),
            relative_pelvis_distance_v07_m=float(relative["v07"][f]))
    result["seams"] = {}
    for f in (25, 26, 109, 110, 111):
        result["seams"][str(f)] = {v: float(np.linalg.norm(
            predictions[v]["B"]["smpl_params_incam"]["transl"][f].numpy() -
            predictions[v]["B"]["smpl_params_incam"]["transl"][f-1].numpy()))
            for v in ("v05", "v07")}
    out.mkdir(parents=True)
    (out / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Validated 397 frames; A/poses/2D unchanged; only B root f25-110 changed; max delta m",
          round(result["invariants"]["root_delta_max_m"], 3))
    print("Metric                              v05 median/p95         v07 median/p95")
    for label, key in (("support foot penetration m","penetration_m"),
                       ("body reprojection px","body_reprojection_px"),
                       ("ankle reprojection px","ankle_reprojection_px"),
                       ("contact f84-96 m","contact_f84_96_m"),
                       ("relative root f84-96 m","relative_root_distance_f84_96_m")):
        values = [result["metrics"][v][key] for v in ("v05", "v07")]
        print(f"{label:34s} {values[0]['median']:.3f}/{values[0]['p95']:.3f}       {values[1]['median']:.3f}/{values[1]['p95']:.3f}")
    for v in ("v05", "v07"):
        m = result["metrics"][v]
        print(v, "support penetration >3cm/>5cm fraction:",
              round(m["fraction_support_penetrates_over_3cm"],3),
              round(m["fraction_support_penetrates_over_5cm"],3))
    print("B root seam step lengths (m), frame -> v05/v07:")
    for f, values in result["seams"].items():
        print(f, round(values["v05"],4), round(values["v07"],4))
    for f in (30, 40, 50, 84, 90, 96, 110, 111):
        m = result["frame_checks"][str(f)]
        print("f"+str(f), "B feet before/after (m)",
              np.round(m["blue_foot_v05_m"],3).tolist(),
              np.round(m["blue_foot_v07_m"],3).tolist(),
              "root delta xyz (m)",np.round(m["B_root_delta_xyz_m"],3).tolist())
    print("Saved", out / "audit.json")


if __name__ == "__main__":
    main()
