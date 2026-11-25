"""Segment-level audit for girlhug v05 versus v07.

Read-only. Statistics use the fitted candidate plane from the existing ground
diagnosis; they do not establish an independently calibrated physical floor.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch


SEGMENTS = ((25, 49), (50, 83), (84, 96), (97, 110), (111, 396))
COCO = np.array([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
SMPLX = np.array([16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def q(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, median=None, p95=None, max=None)
    return dict(n=int(len(values)), median=float(np.median(values)),
                p95=float(np.percentile(values, 95)), max=float(values.max()))


def joints(body, pred, length):
    chunks = []
    with torch.no_grad():
        for start in range(0, length, 32):
            end = min(start + 32, length)
            values = {k: v[start:end].cuda() for k, v in pred["smpl_params_incam"].items()}
            chunks.append(body(**values).joints[:, :22].cpu().numpy())
    return np.concatenate(chunks)


def reprojection(joint, kp, k):
    p = joint[:, SMPLX]
    z = np.maximum(p[..., 2], 0.05)
    xy = np.stack((k[:, None, 0, 0]*p[..., 0]/z + k[:, None, 0, 2],
                   k[:, None, 1, 1]*p[..., 1]/z + k[:, None, 1, 2]), axis=-1)
    error = np.linalg.norm(xy - kp[:, COCO, :2], axis=-1)
    valid = (kp[:, COCO, 2] >= 0.5) & (p[..., 2] > 0.05)
    return error, valid


def contact(black, cream):
    wrist, shoulder, elbow = black[:, 21], cream[:, 16], cream[:, 18]
    edge = elbow - shoulder
    t = np.clip(((wrist - shoulder)*edge).sum(-1) /
                np.maximum((edge*edge).sum(-1), 1e-9), 0, 1)
    return np.linalg.norm(wrist - shoulder - t[:, None]*edge, axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v05", required=True, type=Path)
    parser.add_argument("--v07", required=True, type=Path)
    parser.add_argument("--plane-diagnosis", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    v05, v07, plane_dir, out = (x.resolve() for x in
                                (args.v05, args.v07, args.plane_diagnosis, args.output_dir))
    if out.exists() or out in (v05, v07):
        raise ValueError("Choose a fresh output directory")
    pred = {version: {p: load(job / f"person_{p}/input_30fps/hmr4d_results.pt") for p in "AB"}
            for version, job in (("v05", v05), ("v07", v07))}
    kp = load(v05 / "person_B/input_30fps/preprocess/vitpose.pt").numpy()
    n = len(kp)
    if n != 397:
        raise ValueError(f"Expected 397 processed frames, got {n}")
    plane = json.loads((plane_dir / "ground_plane_diagnosis.json").read_text())
    a, b, _ = map(float, plane["plane_camera_y_equals_a_x_plus_b_z_plus_c"])
    denom = np.sqrt(1 + a*a + b*b)
    with (plane_dir / "ground_plane_foot_heights.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    old_foot = np.array([[float(row[f"B_{side}_m"]) for side in ("left", "right")]
                         for row in rows])
    support = np.array([[int(row[f"B_{side}_candidate"]) for side in ("left", "right")]
                        for row in rows], dtype=bool)
    root = {version: pred[version]["B"]["smpl_params_incam"]["transl"].numpy()
            for version in ("v05", "v07")}
    correction = root["v07"] - root["v05"]
    foot = {"v05": old_foot,
            "v07": old_foot + (a*correction[:, 0, None] + b*correction[:, 2, None]
                                - correction[:, 1, None])/denom}
    from hmr4d.utils.smplx_utils import make_smplx
    body = make_smplx("supermotion").cuda().eval()
    black = joints(body, pred["v05"]["A"], n)
    cream = {version: joints(body, pred[version]["B"], n) for version in ("v05", "v07")}
    k = pred["v05"]["B"]["K_fullimg"].numpy()
    errors = {version: reprojection(cream[version], kp, k) for version in ("v05", "v07")}
    contacts = {version: contact(black, cream[version]) for version in ("v05", "v07")}
    speed = {version: np.r_[0., np.linalg.norm(np.diff(root[version], axis=0), axis=1)]
             for version in ("v05", "v07")}
    result = dict(schema="girlhug_v07_segment_audit_v1", frame_convention="processed 30fps, inclusive bounds",
                  source_v05=str(v05), source_v07=str(v07),
                  ground_reference="candidate plane fitted from predicted foot points; not external calibration",
                  segments=[])
    print("segment | ver | support n pen med/p95 >3cm >5cm | body2D med/p95 | ankle2D med/p95 | root step p95/max(frame) | corr max")
    for first, last in SEGMENTS:
        frames = np.arange(first, last + 1)
        segment = dict(first_frame=first, last_frame=last, seconds=[first/30, last/30], versions={})
        for version in ("v05", "v07"):
            selected_support = support[frames]
            penetration = np.maximum(-foot[version][frames][selected_support], 0)
            error, valid = errors[version]
            body_values = error[frames][valid[frames]]
            ankle_error = error[frames, -2:]
            ankle_valid = valid[frames, -2:]
            ankle_values = ankle_error[ankle_valid]
            step = speed[version][frames]
            max_local = int(frames[np.argmax(step)])
            values = dict(support_samples=int(selected_support.sum()), penetration_m=q(penetration),
                          penetration_over_3cm_fraction=float(np.mean(penetration > .03)) if len(penetration) else None,
                          penetration_over_5cm_fraction=float(np.mean(penetration > .05)) if len(penetration) else None,
                          body_reprojection_px=q(body_values), ankle_reprojection_px=q(ankle_values),
                          root_step_m=q(step), root_step_max_frame=max_local,
                          root_correction_m=q(np.linalg.norm(correction[frames], axis=1)),
                          contact_m=q(contacts[version][frames]) if first <= 96 and last >= 84 else None)
            segment["versions"][version] = values
            p, body_q, ankle_q, step_q, corr_q = (values[x] for x in
                                                   ("penetration_m", "body_reprojection_px",
                                                    "ankle_reprojection_px", "root_step_m", "root_correction_m"))
            print(f"f{first}-{last} | {version} | {values['support_samples']:3d} {p['median']:.3f}/{p['p95']:.3f}"
                  f" {values['penetration_over_3cm_fraction']:.3f} {values['penetration_over_5cm_fraction']:.3f}"
                  f" | {body_q['median']:.1f}/{body_q['p95']:.1f} | {ankle_q['median']:.1f}/{ankle_q['p95']:.1f}"
                  f" | {step_q['p95']:.3f}/{step_q['max']:.3f}(f{max_local}) | {corr_q['max']:.3f}")
        result["segments"].append(segment)
    contact_slice = slice(84, 97)
    print("contact f84-96 median/p95 m:",
          {v: [round(float(np.median(contacts[v][contact_slice])), 3),
               round(float(np.percentile(contacts[v][contact_slice], 95)), 3)] for v in ("v05", "v07")})
    out.mkdir(parents=True)
    (out / "segment_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", out / "segment_audit.json")


if __name__ == "__main__":
    main()
