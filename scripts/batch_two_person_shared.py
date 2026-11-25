"""Batch baseline for the official GVHMR checkout. Run on the GPU server."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import time
import traceback

EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
VERSION = "hhi_batch_baseline_v1"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def job_name(relative):
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(relative).stem)[:65] or "video"
    return stem + "_" + hashlib.sha256(relative.encode("utf-8")).hexdigest()[:8]


def longest_missing(frame_ids, length):
    observed = set(int(f) for f in frame_ids)
    longest = current = 0
    for frame in range(length):
        current = 0 if frame in observed else current + 1
        longest = max(longest, current)
    return longest


def fit_rigid(source, target):
    """Row-vector rigid fit; preserves scale. Used for display only."""
    import numpy as np
    source, target = np.asarray(source), np.asarray(target)
    sc, tc = source.mean(0), target.mean(0)
    u, _, vh = np.linalg.svd((source-sc).T @ (target-tc))
    rotation = u @ vh
    if np.linalg.det(rotation) < 0:
        u = u.copy()
        u[:, -1] *= -1
        rotation = u @ vh
    translation = tc - sc @ rotation
    return rotation, translation


def plane_to_display_rotation(a, b):
    """Row-vector rotation after camera-axis flip, mapping plane up to +Y."""
    import numpy as np
    up = np.asarray([a, 1., -b], dtype=np.float64)
    up /= np.linalg.norm(up)
    target = np.asarray([0., 1., 0.])
    v = np.cross(up, target)
    s = np.linalg.norm(v)
    if s < 1e-12:
        return np.eye(3, dtype=np.float32)
    c = float(np.dot(up, target))
    cross = np.asarray([[0.,-v[2],v[1]], [v[2],0.,-v[0]], [-v[1],v[0],0.]])
    column_rotation = np.eye(3) + cross + cross@cross * ((1.-c)/(s*s))
    return column_rotation.T.astype(np.float32)


def probe(video):
    import cv2
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {video}")
        n, w, h = int(capture.get(7)), int(capture.get(3)), int(capture.get(4))
        fps = float(capture.get(5))
        if min(n, w, h, fps) <= 0 or not math.isfinite(fps):
            raise ValueError(f"Invalid video metadata: {video}")
        return {"frames": n, "width": w, "height": h, "fps": fps, "duration_seconds": n/fps}
    finally:
        capture.release()


def normalize(source, destination, max_side):
    meta = probe(source)
    ratio = min(1., max_side/max(meta["width"], meta["height"])) if max_side else 1.
    w = max(2, int(meta["width"]*ratio)//2*2)
    h = max(2, int(meta["height"]*ratio)//2*2)
    temporary = destination.with_name("normalizing.mp4")
    subprocess.run([shutil.which("ffmpeg"), "-y", "-v", "error", "-i", str(source),
                    "-map", "0:v:0", "-vf", f"scale={w}:{h},fps=30", "-an",
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(temporary)], check=True)
    target_meta = probe(temporary)
    if abs(target_meta["fps"]-30) > .001:
        raise ValueError("Video was not resampled to 30 FPS")
    temporary.replace(destination)
    return meta, target_meta


def track_job(job):
    import torch
    from hmr4d.utils.preproc import Tracker
    video = job/"input_30fps.mp4"
    if (job/"tracking_history.pt").is_file() and (job/"tracking_summary.json").is_file():
        existing = json.loads((job/"tracking_summary.json").read_text())
        if len(existing.get("selection",{})) != 2:
            raise ValueError("Cached tracking has fewer than two candidates; see tracking_summary.json")
        if existing["total_frames"] != probe(video)["frames"]:
            raise ValueError("Cached tracking frame count mismatch")
        print("Reusing original tracking history and candidate selection",flush=True)
        return
    tracker = Tracker()
    history = tracker.track(str(video))
    ids, boxes, ranked = tracker.sort_track_length(history, str(video))
    total = len(history)
    if not total:
        raise ValueError("Empty tracking history")
    tracks = [{"track_id": int(t), "observed_frames": len(ids[t]), "coverage": len(ids[t])/total,
               "first_frame": int(min(ids[t])), "last_frame": int(max(ids[t])),
               "longest_missing_frames": longest_missing(ids[t], total),
               "observed_frame_ids": [int(f) for f in ids[t]]} for t in ranked]
    summary = {"total_frames": total, "track_count": len(ranked),
               "frames_with_fewer_than_two_detections": sum(len(f)<2 for f in history),
               "frames_with_more_than_two_detections": sum(len(f)>2 for f in history),
               "tracks": tracks, "selection": {},
               "warning": "Top two cumulative-area tracks are candidates, not verified person identities. Missing frames use the original GVHMR interpolation."}
    if len(ranked) >= 2:
        summary["selection"] = {"A": int(ranked[0]), "B": int(ranked[1])}
    write_json(job/"tracking_summary.json", summary)
    torch.save(history, job/"tracking_history.pt")
    if len(ranked)<2:
        raise ValueError(f"Only {len(ranked)} track(s); refusing to fabricate a second person")


def infer_job(job, person, camera):
    import torch
    from hmr4d.utils.preproc import Tracker
    summary = json.loads((job/"tracking_summary.json").read_text())
    chosen = summary["selection"][person]
    history = torch.load(job/"tracking_history.pt", map_location="cpu")
    original_sort = Tracker.sort_track_length

    def select(history, video):
        ids, boxes, _ = original_sort(history, video)
        return ids, boxes, [chosen]

    Tracker.track = lambda self, video: history
    Tracker.sort_track_length = staticmethod(select)
    sys.argv = ["tools/demo/demo.py", "--video", str(job/"input_30fps.mp4"),
                "--output_root", str(job/f"person_{person}"), "--verbose"]
    if camera == "static":
        sys.argv.append("-s")
    runpy.run_path("tools/demo/demo.py", run_name="__main__")


def render_job(job, shared_incam=False, display_floor_lift_m=0., ground_plane_json=None):
    import cv2
    import numpy as np
    import torch
    from tqdm import tqdm
    from hmr4d.utils.smplx_utils import make_smplx
    from hmr4d.utils.net_utils import to_cuda
    from hmr4d.utils.video_io_utils import get_video_reader, get_writer, merge_videos_horizontal
    from hmr4d.utils.vis.renderer import Renderer, get_global_cameras_static, get_ground_params_from_points

    with torch.no_grad():
        predictions, paths = [], []
        for person in ("A", "B"):
            path = job/f"person_{person}"/"input_30fps"/"hmr4d_results.pt"
            paths.append(path)
            predictions.append(torch.load(path, map_location="cpu"))
        meta = probe(job/"input_30fps.mp4")
        n, w, h = meta["frames"], meta["width"], meta["height"]
        ka, kb = [p["K_fullimg"] for p in predictions]
        if ka.shape != kb.shape or not torch.allclose(ka, kb):
            raise ValueError("A/B intrinsics differ")
        if not torch.allclose(ka, ka[0].expand_as(ka)):
            raise ValueError("This renderer requires constant intrinsics")
        body = make_smplx("supermotion").cuda()
        mapper = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt", map_location="cpu").cuda()
        faces = torch.as_tensor(make_smplx("smpl").faces.astype(np.int64))
        incam, glob = [], []
        for pred in predictions:
            world_field = "smpl_params_incam" if shared_incam else "smpl_params_global"
            for field, collection in [("smpl_params_incam", incam), (world_field, glob)]:
                params = pred[field]
                if any(v.shape[0] != n for v in params.values()):
                    raise ValueError("Parameter/video length mismatch")
                chunks = []
                for start in range(0, n, 32):
                    output = body(**to_cuda({k:v[start:start+32] for k,v in params.items()}))
                    chunks.append(torch.stack([torch.matmul(mapper,v) for v in output.vertices]).cpu())
                collection.append(torch.cat(chunks))
        del body, mapper
        torch.cuda.empty_cache()

        # Preserve each GVHMR global trajectory; place its initial mesh into the
        # first shared camera reference. These constant rigid transforms are for
        # diagnostic visualization, not a solution to multi-person world recovery.
        alignments = []
        if not shared_incam:
            for i in range(2):
                rotation, translation = fit_rigid(glob[i][0], incam[i][0])
                rotation = torch.from_numpy(rotation).to(glob[i])
                translation = torch.from_numpy(translation).to(glob[i])
                error = ((glob[i][0]@rotation+translation-incam[i][0])**2).sum(-1).mean().sqrt()
                glob[i] = glob[i]@rotation+translation
                alignments.append({"person": "AB"[i], "rotation_row_vectors":rotation.tolist(),
                                   "translation":translation.tolist(), "initial_mesh_rms":float(error)})
        incam = torch.stack(incam, dim=1)
        camera_flip = torch.diag(torch.tensor([1.,-1.,-1.]))
        glob = torch.stack(glob, dim=1)@camera_flip
        plane_info = None
        extra_rotation = torch.eye(3)
        if ground_plane_json is not None:
            plane_info = json.loads(Path(ground_plane_json).read_text(encoding="utf-8"))
            a,b,c = plane_info["plane_camera_y_equals_a_x_plus_b_z_plus_c"]
            extra_rotation = torch.from_numpy(plane_to_display_rotation(a,b))
            glob = glob @ extra_rotation
        offset = glob[0].reshape(-1,3).mean(0)
        if plane_info is not None:
            # Camera plane passes through (0,c,0); after flip it passes
            # through (0,-c,0), and the common rotation makes it horizontal.
            offset[1] = -float(c)*extra_rotation[1,1]
        else:
            offset[1] = glob[...,1].min()
        if shared_incam:
            offset[1] += display_floor_lift_m
        glob -= offset
        if shared_incam:
            write_json(job/"global_display_alignment.json", {
                "method":"shared static-camera incam coordinates; one fitted candidate ground plane and one common rigid display transform" if plane_info else "shared static-camera incam coordinates; one display rotation and one common display offset",
                "source":"smpl_params_incam for both people",
                "camera_to_display_row_vectors":(camera_flip@extra_rotation).tolist(),
                "display_formula":"display_xyz = camera_xyz @ camera_to_display_row_vectors - common_display_offset",
                "common_display_offset":offset.tolist(),
                "display_floor_lift_m":display_floor_lift_m,
                "floor_reference":plane_info["plane_camera_y_equals_a_x_plus_b_z_plus_c"] if plane_info else "Uncalibrated minimum mesh vertex",
                "ground_plane_source":str(Path(ground_plane_json).resolve()) if ground_plane_json else None,
                "warning":"Common display transform only. Fitted plane comes from model-predicted feet and is not independently calibrated. No actor-specific height or pose modification."})
            motion = {"fps":np.asarray(30., dtype=np.float32),
                      "frame":np.arange(n, dtype=np.int32),
                      "K_fullimg":ka.numpy(),
                      "coordinate_frame":np.asarray("shared_static_camera_xyz_right_down_forward")}
            for label, pred in zip("AB", predictions):
                params = pred["smpl_params_incam"]
                for key in ("body_pose", "betas", "global_orient", "transl"):
                    motion[f"{label}_{key}"] = params[key].numpy()
            motion["relative_root_B_minus_A"] = motion["B_transl"] - motion["A_transl"]
            np.savez_compressed(job/"shared_camera_motion.npz", **motion)
        else:
            write_json(job/"global_display_alignment.json", {
                "method":"independent global trajectories, each rigidly aligned to its initial incam mesh",
                "alignments":alignments,"common_display_offset":offset.tolist(),
                "warning":"Diagnostic only. Relative depth, common gravity, contact and shared-world consistency are not established."})

        vcount = incam.shape[2]
        colors = torch.tensor([[1.,.4,.2],[.2,.6,1.]], device="cuda")
        vertex_colors = colors[:,None].expand(2,vcount,3).reshape(1,-1,3)
        render_i = Renderer(w,h,device="cuda",faces=torch.cat([faces,faces+vcount]),K=ka[0])
        render_g = Renderer(w,h,device="cuda",faces=faces,K=ka[0])
        flat = glob.reshape(n,-1,3)
        rotations, translations, lights = get_global_cameras_static(flat,beta=2.,cam_height_degree=20,target_center_height=1.)
        scale,cx,cz = get_ground_params_from_points(flat.mean(1),flat)
        render_g.set_ground(scale*1.5,cx,cz)
        reader = iter(get_video_reader(job/"input_30fps.mp4"))
        ipath,gpath = job/"dual_incam.mp4",job/"dual_global.mp4"
        itmp,gtmp = job/"rendering_incam.mp4",job/"rendering_global.mp4"
        wi,wg = get_writer(itmp,fps=30,crf=20),get_writer(gtmp,fps=30,crf=20)
        try:
            for frame in tqdm(range(n),desc="Render dual incam/global"):
                raw = next(reader)
                image_i = render_i.render_mesh(incam[frame].reshape(-1,3).cuda(),raw,colors=vertex_colors)
                camera = render_g.create_camera(rotations[frame],translations[frame])
                image_g = render_g.render_with_ground(glob[frame].cuda(),colors,camera,lights)
                image_i = np.ascontiguousarray(image_i,dtype=np.uint8)
                image_g = np.ascontiguousarray(image_g,dtype=np.uint8)
                font_scale = max(.3,min(w/900,.65))
                for image,text,color in [(image_i,"INCAM | A orange / B blue",(255,255,255)),
                                         (image_g,"COMMON PLANE | diagnostic" if plane_info else "SHARED CAMERA | static assumption" if shared_incam else "GLOBAL | initial alignment only",(20,20,20))]:
                    cv2.putText(image,text,(5,18),cv2.FONT_HERSHEY_SIMPLEX,font_scale,color,1)
                    cv2.putText(image,f"frame {frame} | {frame/30:.2f}s",(5,36),cv2.FONT_HERSHEY_SIMPLEX,font_scale,color,1)
                wi.write_frame(image_i)
                wg.write_frame(image_g)
        finally:
            reader.close()
            wi.close()
            wg.close()
        itmp.replace(ipath)
        gtmp.replace(gpath)
        combined = job/(job.name+"_incam_global.mp4")
        temporary = job/"merging.mp4"
        merge_videos_horizontal([str(ipath),str(gpath)],str(temporary))
        if probe(temporary)["frames"] != n:
            raise ValueError("Combined video has the wrong frame count")
        temporary.replace(combined)

        quality = {}
        for person,path in zip(("A","B"),paths):
            kp_paths = list(path.parent.rglob("vitpose.pt"))
            if len(kp_paths)==1:
                kp = torch.load(kp_paths[0],map_location="cpu")
                valid = kp[...,2]>.2
                delta = torch.linalg.vector_norm(kp[1:,:,:2]-kp[:-1,:,:2],dim=-1)
                good = valid[1:]&valid[:-1]
                values = delta[good]
                quality[person] = {"low_score_fraction":float((~valid).float().mean()),
                                   "joint_step_p95_pixels":float(torch.quantile(values,.95)) if values.numel() else None}
        write_json(job/"keypoint_diagnostics.json",{"score_threshold":.2,"people":quality,
                   "warning":"Image-space step statistics are screening clues, not accuracy or identity-switch measurements."})


def preflight():
    if not Path("tools/demo/demo.py").is_file():
        raise ValueError("Run from /root/projects/GVHMR")
    if not shutil.which("ffmpeg"):
        raise ValueError("ffmpeg is missing; install the ffmpeg system package first")
    import cv2
    import torch
    from pytorch3d import _C
    if not hasattr(cv2,"VideoCapture"):
        raise ValueError("Broken cv2 import in the active environment")
    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable in active environment")
    required = ["inputs/checkpoints/gvhmr/gvhmr_siga24_release.ckpt",
                "inputs/checkpoints/hmr2/epoch=10-step=25000.ckpt",
                "inputs/checkpoints/vitpose/vitpose-h-multi-coco.pth",
                "inputs/checkpoints/yolo/yolov8x.pt",
                "inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz",
                "inputs/checkpoints/body_models/smpl/SMPL_NEUTRAL.pkl"]
    missing = [p for p in required if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(str(missing))
    print("Preflight OK:",torch.cuda.get_device_name(0),flush=True)


def summarize(root, records):
    write_json(root/"summary.json",records)
    fields = ["video","job","status","failed_stage","elapsed_seconds","combined_video",
              "track_count","A_coverage","B_coverage","A_longest_gap","B_longest_gap","fewer_two_frames","error"]
    with (root/"summary.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    succeeded = sum(r["status"]=="success" for r in records)
    lines = ["# Dual-person baseline run",f"Completed: {succeeded}/{len(records)} successful.",
             "", "No manual pose correction, identity repair or temporal filtering was applied.",
             "Global previews use initial-frame rigid display alignment; shared-world accuracy is unverified.",
             "Top-two tracks are candidates; ID fragmentation, long gaps, keypoint mixing and contact must be reviewed.",
             "", "| Video | Status | A coverage | B coverage |", "|---|---|---|---|"]
    for r in records:
        lines.append(f"| {r['video']} | {r['status']} | {r.get('A_coverage','')} | {r.get('B_coverage','')} |")
    (root/"README_results.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir")
    parser.add_argument("--output-root",default="outputs/batch_video_baseline")
    parser.add_argument("--camera",choices=["moving","static"],default="moving")
    parser.add_argument("--max-side",type=int,default=1280,help="0 keeps original resolution; default caps the long side")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--worker",choices=["track","A","B","render"],help=argparse.SUPPRESS)
    parser.add_argument("--job-dir",help=argparse.SUPPRESS)
    parser.add_argument("--shared-incam-render",action="store_true",help="Render both incam predictions in the same fixed-camera frame; diagnostic only")
    parser.add_argument("--display-floor-lift-m",type=float,default=0.,help="Shared display-floor correction in meters; requires --shared-incam-render")
    parser.add_argument("--ground-plane-json",type=Path,help="Fitted candidate ground plane JSON; requires --shared-incam-render")
    args = parser.parse_args()
    if args.display_floor_lift_m and not args.shared_incam_render:
        parser.error("--display-floor-lift-m requires --shared-incam-render")
    if not 0. <= args.display_floor_lift_m <= 1.:
        parser.error("--display-floor-lift-m must be between 0 and 1 meter")
    if args.ground_plane_json and not args.shared_incam_render:
        parser.error("--ground-plane-json requires --shared-incam-render")
    if args.worker:
        if args.shared_incam_render and (args.worker != "render" or args.camera != "static"):
            raise ValueError("--shared-incam-render requires --worker render --camera static")
        job = Path(args.job_dir).resolve()
        if args.worker=="track":track_job(job)
        elif args.worker=="render":render_job(job, shared_incam=args.shared_incam_render,
                                               display_floor_lift_m=args.display_floor_lift_m,
                                               ground_plane_json=args.ground_plane_json)
        else:infer_job(job,args.worker,args.camera)
        return
    preflight()
    if args.check:
        return
    if not args.input_dir:
        parser.error("--input-dir is required")
    if args.max_side<0 or (args.max_side and args.max_side<2):
        parser.error("--max-side must be 0 or at least 2")
    source = Path(args.input_dir).resolve()
    root = Path(args.output_root).resolve()
    if root==source or root.is_relative_to(source):
        raise ValueError("Output directory must be outside the input tree")
    files = sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:
        raise ValueError("No input videos found")
    root.mkdir(parents=True,exist_ok=True)
    (root/"previews").mkdir(exist_ok=True)
    records = []
    script = str(Path(__file__).resolve())
    for index,video in enumerate(files,1):
        relative = video.relative_to(source).as_posix()
        name = job_name(relative)
        job = root/"jobs"/name
        job.mkdir(parents=True,exist_ok=True)
        (job/"logs").mkdir(exist_ok=True)
        record = {"video":relative,"job":name,"status":"failed","failed_stage":"prepare"}
        started = time.time()
        print(f"\n[{index}/{len(files)}] {relative}",flush=True)
        try:
            signature = {"version":VERSION,"source_sha256":file_hash(video),"camera":args.camera,"max_side":args.max_side}
            manifest_path = job/"manifest.json"
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text())
                if manifest["signature"] != signature:
                    raise ValueError("Input/settings changed; choose a new --output-root")
            else:
                manifest = {"source_relative_path":relative,"signature":signature}
                write_json(manifest_path,manifest)
            done = job/"result.json"
            combined = job/(name+"_incam_global.mp4")
            if done.exists() and combined.exists():
                saved = json.loads(done.read_text())
                if saved.get("status")=="success":
                    shutil.copy2(combined,root/"previews"/combined.name)
                    records.append(saved)
                    summarize(root,records)
                    print("Already complete; reused",flush=True)
                    continue
            normalized = job/"input_30fps.mp4"
            if not normalized.exists():
                before,after = normalize(video,normalized,args.max_side)
                manifest.update(source_metadata=before,processed_metadata=after)
                write_json(manifest_path,manifest)
            for stage in ("track","A","B","render"):
                record["failed_stage"] = stage
                command = [sys.executable,script,"--worker",stage,"--job-dir",str(job),"--camera",args.camera]
                log_path = job/"logs"/(stage+".log")
                print("Stage:",stage,flush=True)
                with log_path.open("w",encoding="utf-8") as log:
                    subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
                if stage=="track":
                    tracking = json.loads((job/"tracking_summary.json").read_text())
                    by_id = {r["track_id"]:r for r in tracking["tracks"]}
                    record.update(track_count=tracking["track_count"],fewer_two_frames=tracking["frames_with_fewer_than_two_detections"])
                    for p in ("A","B"):
                        row = by_id[tracking["selection"][p]]
                        record[p+"_coverage"] = round(row["coverage"],4)
                        record[p+"_longest_gap"] = row["longest_missing_frames"]
            tracking = json.loads((job/"tracking_summary.json").read_text())
            by_id = {r["track_id"]:r for r in tracking["tracks"]}
            record.update(track_count=tracking["track_count"],fewer_two_frames=tracking["frames_with_fewer_than_two_detections"])
            for p in ("A","B"):
                row = by_id[tracking["selection"][p]]
                record[p+"_coverage"] = round(row["coverage"],4)
                record[p+"_longest_gap"] = row["longest_missing_frames"]
            preview = root/"previews"/combined.name
            shutil.copy2(combined,preview)
            record.update(status="success",failed_stage="",combined_video=str(preview))
        except Exception as exc:
            record["error"] = str(exc)
            (job/"failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
            print("FAILED:",record["failed_stage"],str(exc),flush=True)
        record["elapsed_seconds"] = round(time.time()-started,2)
        write_json(job/"result.json",record)
        records.append(record)
        summarize(root,records)
        print("Result:",record["status"],"elapsed:",record["elapsed_seconds"],flush=True)
    failures = sum(r["status"]!="success" for r in records)
    print(f"\nFinished {len(records)} videos; failures={failures}; previews={root/'previews'}",flush=True)
    if failures:
        sys.exit(2)


if __name__=="__main__":
    main()
