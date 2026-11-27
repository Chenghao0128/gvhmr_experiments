"""Render every generated first-13 shared-coordinate candidate in one pass.

One side-by-side MP4 per job: original video with both incam meshes, then A/B
after the SAME per-frame rigid transform recorded in shared_candidate_motion.
The scene's visual floor is synthetic and is not a ground-plane measurement.
Input GVHMR jobs are read-only; no original video is copied.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def render_one(folder):
    from hmr4d.utils.smplx_utils import make_smplx
    from hmr4d.utils.net_utils import to_cuda
    from hmr4d.utils.video_io_utils import get_video_reader, get_writer
    from hmr4d.utils.vis.renderer import (
        Renderer, get_global_cameras_static, get_ground_params_from_points,
    )

    audit = read_json(folder / "candidate_audit.json")
    job = Path(audit["source_job"])
    with np.load(folder / "shared_candidate_motion.npz", allow_pickle=False) as pack:
        frames = pack["frame"].copy()
        transform = torch.from_numpy(pack["T_candidate_from_camera"].copy()).float()
        k = torch.from_numpy(pack["K_fullimg"].copy()).float()
        expected = {p: torch.from_numpy(pack[f"{p}_transl"].copy()).float() for p in "AB"}
    n = len(frames)
    if n != audit["frames"] or not np.array_equal(frames, np.arange(n)):
        raise ValueError("Candidate frame indices differ from source")
    if transform.shape != (n, 4, 4) or k.shape != (n, 3, 3):
        raise ValueError("Invalid camera transform or intrinsics shape")
    if not torch.allclose(k, k[0].expand_as(k), atol=1e-5):
        raise ValueError("Renderer requires constant intrinsics; do not silently use frame zero")
    rotation, translation = transform[:, :3, :3], transform[:, :3, 3]
    orth = rotation @ rotation.transpose(-1, -2)
    if (not torch.isfinite(transform).all() or
            (orth - torch.eye(3)).abs().max() > 1e-3 or
            (torch.linalg.det(rotation) - 1).abs().max() > 1e-3):
        raise ValueError("Candidate transform is not a finite proper rigid transform")

    cap = cv2.VideoCapture(str(job / "input_30fps.mp4"))
    if not cap.isOpened():
        raise FileNotFoundError(job / "input_30fps.mp4")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if width <= 0 or height <= 0:
        raise ValueError("Invalid input video dimensions")

    body = make_smplx("supermotion").cuda().eval()
    mapper = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt",
                        map_location="cpu", weights_only=False).cuda()
    faces = torch.as_tensor(make_smplx("smpl").faces.astype(np.int64))
    incam = []
    with torch.no_grad():
        for person in "AB":
            pred = torch.load(job / f"person_{person}/input_30fps/hmr4d_results.pt",
                              map_location="cpu", weights_only=False)
            params = pred["smpl_params_incam"]
            if len(params["transl"]) != n or not torch.allclose(pred["K_fullimg"], k, atol=1e-5):
                raise ValueError("Candidate and source prediction disagree on frames/intrinsics")
            reconstructed = (rotation @ params["transl"].float()[..., None]).squeeze(-1) + translation
            if (reconstructed - expected[person]).abs().max() > 1e-3:
                raise ValueError(f"Candidate {person} root differs from shared transform")
            chunks = []
            for start in range(0, n, 24):
                result = body(**to_cuda({key: value[start:start+24]
                                        for key, value in params.items()}))
                chunks.append(torch.stack([torch.matmul(mapper, v) for v in result.vertices]).cpu())
            incam.append(torch.cat(chunks))
    del body, mapper
    torch.cuda.empty_cache()
    incam = torch.stack(incam, dim=1)  # [frame, person, vertex, xyz]
    candidate = torch.einsum("tij,tpvj->tpvi", rotation, incam) + translation[:, None, None, :]
    # Preserve the candidate's A/B relative geometry. This flip and offset are
    # shared by both bodies, and affect display only, not exported motion.
    display = candidate @ torch.diag(torch.tensor([1., -1., -1.]))
    offset = display[0].reshape(-1, 3).mean(0)
    offset[1] = display[..., 1].min()
    display = display - offset
    flat = display.reshape(n, -1, 3)
    camera_r, camera_t, lights = get_global_cameras_static(
        flat, beta=2., cam_height_degree=20, target_center_height=1.)
    floor_scale, cx, cz = get_ground_params_from_points(flat.mean(1), flat)
    count = incam.shape[2]
    colors = torch.tensor([[1., .4, .2], [.2, .6, 1.]], device="cuda")
    vertex_colors = colors[:, None].expand(2, count, 3).reshape(1, -1, 3)
    renderer_i = Renderer(width, height, device="cuda",
                          faces=torch.cat([faces, faces + count]), K=k[0])
    renderer_w = Renderer(width, height, device="cuda", faces=faces, K=k[0])
    renderer_w.set_ground(floor_scale * 1.5, cx, cz)
    output = folder / "preview_shared_compare.mp4"
    temporary = folder / "preview_shared_compare.building.mp4"
    reader = iter(get_video_reader(job / "input_30fps.mp4"))
    writer = get_writer(temporary, fps=30, crf=20)
    mode = audit["coordinate_frame"]
    right_label = ("A-ANCHORED CANDIDATE" if "A_anchored" in mode
                   else "SHARED STATIC CAMERA")
    completed = 0
    try:
        with torch.no_grad():
            for f in tqdm(range(n), desc=f"Render {folder.name}"):
                raw = next(reader)
                left = renderer_i.render_mesh(incam[f].reshape(-1, 3).cuda(), raw,
                                              colors=vertex_colors)
                camera = renderer_w.create_camera(camera_r[f], camera_t[f])
                right = renderer_w.render_with_ground(display[f].cuda(), colors, camera, lights)
                left = np.ascontiguousarray(left, np.uint8)
                right = np.ascontiguousarray(right, np.uint8)
                font = max(.3, min(width / 900, .65))
                cv2.putText(left, "INCAM | A orange / B blue", (5, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), 1)
                cv2.putText(right, right_label, (5, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, font, (30, 30, 30), 1)
                cv2.putText(right, "DISPLAY FLOOR UNVALIDATED", (5, 36),
                            cv2.FONT_HERSHEY_SIMPLEX, font, (30, 30, 30), 1)
                writer.write_frame(np.concatenate([left, right], axis=1))
                completed += 1
    finally:
        reader.close()
        writer.close()
    if completed != n or not temporary.is_file():
        raise RuntimeError(f"Rendered {completed}/{n} frames; output incomplete")
    temporary.replace(output)
    return dict(video=str(output), frames=n, width=width * 2, height=height,
                camera_mode=audit["camera_setting"], status="diagnostic_preview_only",
                display_offset=offset.tolist(),
                warning="The visible grid is a synthetic display floor; shared ground/contact and world motion are not validated.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--select", action="append", default=[], help="Optional exact job ID; default all")
    args = parser.parse_args()
    root = args.candidate_root.resolve()
    summary_path = root / "run_summary.json"
    if not summary_path.is_file():
        parser.error(f"Missing {summary_path}; run build_baseline13_shared_candidates.py first")
    records = json.loads(summary_path.read_text(encoding="utf-8"))
    ids = {r["job_id"] for r in records if r.get("status") == "candidate_generated"}
    if set(args.select) - ids:
        parser.error("--select includes a missing or blocked candidate")
    selection = set(args.select) if args.select else ids
    results = []
    for item in records:
        ident = item.get("job_id")
        if ident not in selection:
            continue
        folder = root / ident
        try:
            result = render_one(folder)
            print(ident, "rendered", result["frames"], "frames", flush=True)
        except Exception as exc:
            result = dict(status="failed", error=str(exc))
            print(ident, "FAILED", exc, flush=True)
        result["job_id"] = ident
        results.append(result)
        (root / "render_summary.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Render cohort:", dict(Counter(r["status"] for r in results)), flush=True)


if __name__ == "__main__":
    main()
