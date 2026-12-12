"""CLI script to preprocess raw videos into 32-frame MTCNN face .npy clips and a CSV manifest."""

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

from tqdm import tqdm

from hst_dfd.config import HSTDFDConfig
from hst_dfd.preprocessing import FaceVideoPreprocessor

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def collect_videos(root: Path, label: int, manipulation: str) -> List[Tuple[Path, int, str]]:
    if not root.exists():
        return []
    return [
        (p, label, manipulation)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess videos for HST-DFD.")
    parser.add_argument("--real-dir", type=Path, required=True, help="Directory of real videos (label=0).")
    parser.add_argument("--fake-dir", type=Path, required=True, help="Directory of fake videos (label=1).")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for .npy clips.")
    parser.add_argument("--manifest", type=Path, required=True, help="Output CSV manifest path.")
    parser.add_argument("--manipulation", type=str, default="fake", help="Manipulation tag for fake videos.")
    parser.add_argument("--num-frames", type=int, default=32)
    args = parser.parse_args()

    cfg = HSTDFDConfig(num_frames=args.num_frames)
    preprocessor = FaceVideoPreprocessor(
        num_frames=cfg.num_frames,
        image_size=cfg.image_size,
        margin_ratio=cfg.face_margin_ratio,
    )

    items = collect_videos(args.real_dir, 0, "original") + collect_videos(
        args.fake_dir, 1, args.manipulation
    )
    if not items:
        raise RuntimeError("No video files found in --real-dir or --fake-dir.")

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for video_path, label, manip in tqdm(items, desc="Preprocessing videos"):
        sub_dir = args.out_dir / ("real" if label == 0 else manip)
        try:
            npy_path = preprocessor.preprocess_and_save(video_path, sub_dir)
            rows.append({"path": str(npy_path), "label": label, "manipulation": manip})
        except Exception as exc:
            print(f"[WARN] Skipping {video_path}: {exc}")

    with open(args.manifest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "manipulation"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} preprocessed clips and manifest to {args.manifest}")


if __name__ == "__main__":
    main()
