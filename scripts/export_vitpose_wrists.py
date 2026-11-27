"""Export original and effective COCO17 wrist observations for a rebuilt delivery."""

import argparse
import json
from pathlib import Path

import numpy as np


WRISTS = [9, 10]


def load_keypoints(job, person):
    import torch

    path = job / f"person_{person}" / "input_30fps" / "preprocess" / "vitpose.pt"
    return torch.load(path, map_location="cpu", weights_only=True).numpy()


def build_payload(delivery, baseline, final, processed_video):
    with np.load(delivery / "motion.npz", allow_pickle=False) as motion:
        frame, time, fps = (motion[key] for key in ("frame", "time_seconds", "fps"))
        if motion["K_fullimg"].shape != (len(frame), 3, 3):
            raise ValueError("Expected one K_fullimg matrix per frame")

    payload = dict(
        frame=frame, time_seconds=time, fps=fps,
        joint_names=np.array(["left_wrist", "right_wrist"]),
        coco17_index=np.array(WRISTS, dtype=np.int32),
        image_size_wh=np.array([processed_video[key] for key in ("width", "height")]),
        coordinate_frame=np.array("processed_full_image_xy_pixels"),
        intrinsics_reference=np.array("motion.npz:K_fullimg"),
    )
    with np.load(delivery / "vitpose_confidence.npz", allow_pickle=False) as quality:
        for key in ("frame", "time_seconds"):
            np.testing.assert_array_equal(quality[key], payload[key])
        np.testing.assert_array_equal(quality["joint_names"][WRISTS], payload["joint_names"])
        for person in "AB":
            original = load_keypoints(baseline, person)
            effective = load_keypoints(final, person)
            if original.shape != (len(frame), 17, 3) or effective.shape != original.shape:
                raise ValueError(f"Invalid ViTPose shape for person {person}")
            np.testing.assert_array_equal(original[:, WRISTS, :2], effective[:, WRISTS, :2])
            np.testing.assert_array_equal(effective[:, :, 2], quality[f"{person}_score"])
            payload[f"{person}_xy_px"] = original[:, WRISTS, :2].astype(np.float32)
            payload[f"{person}_score_raw"] = original[:, WRISTS, 2].astype(np.float32)
            payload[f"{person}_score_effective"] = effective[:, WRISTS, 2].astype(np.float32)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    delivery, output = args.delivery.resolve(), args.output.resolve()
    if output.suffix != ".npz" or delivery in output.parents:
        parser.error("--output must be an .npz path outside the original delivery")
    provenance = json.loads((delivery / "rebuild_provenance.json").read_text(encoding="utf-8"))
    metadata = json.loads((delivery / "metadata.json").read_text(encoding="utf-8"))
    baseline, final = (Path(provenance[key]) for key in ("baseline_job", "final_job"))
    payload = build_payload(delivery, baseline, final, metadata["processed_video"])
    with output.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    print(f"Saved {output} ({len(payload['frame'])} frames, 2 wrists per person)")


if __name__ == "__main__":
    main()
