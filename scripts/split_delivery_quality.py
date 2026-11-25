"""Split an existing HHI delivery quality.npz into four downstream channels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


JOINT_NAMES = np.array([
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
], dtype="U16")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", required=True, type=Path)
    args = parser.parse_args()
    delivery = args.delivery.resolve()
    quality_path = delivery / "quality.npz"
    if not quality_path.is_file():
        raise FileNotFoundError(quality_path)
    with np.load(quality_path, allow_pickle=False) as source:
        q = {key: source[key] for key in source.files}
    required = [
        "frame", "time_seconds", "box_iou", "A_box_source", "B_box_source",
        "A_box_detected", "B_box_detected", "A_pre_split", "B_pre_split",
        "A_confidence_per_joint", "B_confidence_per_joint",
        "A_reprojection_per_joint_px", "B_reprojection_per_joint_px",
    ]
    missing = [key for key in required if key not in q]
    if missing:
        raise KeyError(f"quality.npz lacks required arrays: {missing}")
    n = len(q["frame"])
    common = dict(frame=q["frame"], time_seconds=q["time_seconds"])
    np.savez_compressed(
        delivery / "tracking_source.npz", **common,
        A_box_source=q["A_box_source"], B_box_source=q["B_box_source"],
        A_box_detected=q["A_box_detected"], B_box_detected=q["B_box_detected"],
        A_pre_split=q["A_pre_split"], B_pre_split=q["B_pre_split"],
    )
    np.savez_compressed(
        delivery / "vitpose_confidence.npz", **common, joint_names=JOINT_NAMES,
        A_score=q["A_confidence_per_joint"], B_score=q["B_confidence_per_joint"],
    )
    np.savez_compressed(
        delivery / "box_iou.npz", **common, box_iou=q["box_iou"],
    )
    np.savez_compressed(
        delivery / "reprojection_error.npz", **common, joint_names=JOINT_NAMES,
        A_error_px=q["A_reprojection_per_joint_px"],
        B_error_px=q["B_reprojection_per_joint_px"],
        A_valid=np.isfinite(q["A_reprojection_per_joint_px"]),
        B_valid=np.isfinite(q["B_reprojection_per_joint_px"]),
    )
    schema = {
        "schema": "hhi_quality_split_v1", "fps": 30, "frame_count": n,
        "array_layout": "Per-joint arrays use [frame, coco17_joint].",
        "joint_names": JOINT_NAMES.tolist(),
        "files": {
            "tracking_source.npz": "A/B frame provenance labels and explicit flags.",
            "vitpose_confidence.npz": "A_score and B_score, float32 [T,17].",
            "box_iou.npz": "box_iou, float32 [T], overlap hint only.",
            "reprojection_error.npz": "A/B_error_px and A/B_valid [T,17].",
        },
        "reprojection_validity": "COCO face 0..4 are unavailable. Body 5..16 is valid only when ViTPose score >=0.5 and predicted depth is valid. Invalid errors are NaN and valid=false.",
        "warning": "Raw diagnostic channels only. Filter by person, joint and temporal context downstream; no automatic bad-frame mask is supplied.",
    }
    (delivery / "quality_files.json").write_text(
        json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata_path = delivery / "metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata.setdefault("files", {}).update({
            "tracking_source": "tracking_source.npz",
            "vitpose_confidence": "vitpose_confidence.npz",
            "box_iou": "box_iou.npz",
            "reprojection_error": "reprojection_error.npz",
            "quality_schema": "quality_files.json",
        })
        metadata["quality_storage"] = "Four separate raw channels plus quality.npz retained for backward compatibility."
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    readme_path = delivery / "README.md"
    if readme_path.is_file():
        readme = readme_path.read_text(encoding="utf-8")
        marker = "## Split quality channels"
        if marker not in readme:
            readme += (
                "\n## Split quality channels\n\n"
                "- `tracking_source.npz`: per-person frame provenance.\n"
                "- `vitpose_confidence.npz`: raw COCO17 scores `[T,17]`.\n"
                "- `box_iou.npz`: per-frame overlap hint `[T]`.\n"
                "- `reprojection_error.npz`: COCO17 pixel errors and validity `[T,17]`.\n"
                "- `quality_files.json`: joint order and validity semantics.\n"
            )
            readme_path.write_text(readme, encoding="utf-8")
    files = []
    for path in sorted(p for p in delivery.rglob("*") if p.is_file() and p.name != "manifest.json"):
        files.append({"path": path.relative_to(delivery).as_posix(),
                      "bytes": path.stat().st_size, "sha256": sha256(path)})
    (delivery / "manifest.json").write_text(
        json.dumps({"schema": "hhi_delivery_manifest_v1", "files": files}, indent=2),
        encoding="utf-8")
    print("Split quality channels saved in", delivery)
    for name in ("tracking_source.npz", "vitpose_confidence.npz", "box_iou.npz",
                 "reprojection_error.npz", "quality_files.json"):
        path = delivery / name
        print(name, path.stat().st_size, "bytes")
    print("Manifest regenerated:", len(files), "files")


if __name__ == "__main__":
    main()
