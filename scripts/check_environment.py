"""Report local prerequisites without installing or changing dependencies."""
import importlib.util
import json
import platform
import shutil
from pathlib import Path


def main():
    project = Path(__file__).resolve().parents[1]
    videos = project / "data" / "raw_videos"
    report = {
        "python": platform.python_version(),
        "project": str(project),
        "commands": {name: shutil.which(name) for name in ("git", "ffmpeg", "ffprobe", "nvidia-smi")},
        "modules": {name: importlib.util.find_spec(name) is not None for name in ("torch", "numpy", "cv2")},
        "raw_videos": [str(path.relative_to(project)) for path in sorted(videos.iterdir())
                       if path.is_file() and path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm"}],
    }
    if report["modules"]["torch"]:
        try:
            import torch
            report["torch"] = {"version": torch.__version__, "cuda_available": torch.cuda.is_available(), "cuda_build": torch.version.cuda}
        except Exception as error:
            report["torch_import_error"] = str(error)
    output = project / "reports" / "environment.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
