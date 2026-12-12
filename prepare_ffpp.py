"""Preprocess FaceForensics++ (c23/c40/raw) and create leakage-free train/val/test manifests."""

import argparse
import csv
import random
from pathlib import Path
from typing import Dict, List, Tuple

from tqdm import tqdm

from hst_dfd.config import HSTDFDConfig
from hst_dfd.preprocessing import FaceVideoPreprocessor

MANIPULATIONS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


def collect_ffpp_videos(
    raw_root: Path, compression: str = "c23"
) -> List[Tuple[Path, int, str, str]]:
    """Return list of (video_path, label, manipulation, target_id)."""
    items: List[Tuple[Path, int, str, str]] = []

    orig_dir = raw_root / "original_sequences" / "youtube" / compression / "videos"
    if not orig_dir.exists():
        raise FileNotFoundError(f"Original videos directory not found: {orig_dir}")

    for vid in sorted(orig_dir.glob("*.mp4")):
        items.append((vid, 0, "original", vid.stem))

    for manip in MANIPULATIONS:
        manip_dir = raw_root / "manipulated_sequences" / manip / compression / "videos"
        if not manip_dir.exists():
            print(f"[WARN] Skipping missing folder: {manip_dir}")
            continue
        for vid in sorted(manip_dir.glob("*.mp4")):
            target_id = vid.stem.split("_")[0]
            items.append((vid, 1, manip, target_id))

    return items


def split_target_ids(
    target_ids: List[str],
    train_ratio: float = 0.72,
    val_ratio: float = 0.14,
    seed: int = 42,
) -> Dict[str, str]:
    """Split video IDs deterministically into train/val/test (matching FF++ 720/140/140)."""
    ids = sorted(set(target_ids))
    rng = random.Random(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    split_map: Dict[str, str] = {}
    for idx, vid_id in enumerate(ids):
        if idx < n_train:
            split_map[vid_id] = "train"
        elif idx < n_train + n_val:
            split_map[vid_id] = "val"
        else:
            split_map[vid_id] = "test"
    return split_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess FaceForensics++ and generate split manifests.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--clips-dir", type=Path, default=Path("data/clips"))
    parser.add_argument("--manifests-dir", type=Path, default=Path("data"))
    parser.add_argument("--compression", type=str, default="c23", choices=["raw", "c23", "c40"])
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = HSTDFDConfig(num_frames=args.num_frames)
    items = collect_ffpp_videos(args.raw_root, compression=args.compression)
    split_map = split_target_ids([t_id for _, _, _, t_id in items], seed=args.seed)

    preprocessor = FaceVideoPreprocessor(
        num_frames=cfg.num_frames,
        image_size=cfg.image_size,
        margin_ratio=cfg.face_margin_ratio,
    )

    split_rows: Dict[str, List[Dict[str, object]]] = {"train": [], "val": [], "test": []}
    for video_path, label, manip, target_id in tqdm(items, desc=f"Preprocessing FF++ ({args.compression})"):
        out_sub = args.clips_dir / manip
        expected_npy = out_sub / f"{video_path.stem}.npy"
        try:
            if expected_npy.exists():
                npy_path = expected_npy
            else:
                npy_path = preprocessor.preprocess_and_save(video_path, out_sub)
            split_name = split_map[target_id]
            split_rows[split_name].append(
                {
                    "path": str(npy_path),
                    "label": label,
                    "manipulation": manip,
                }
            )
        except Exception as exc:
            print(f"[WARN] Skipping {video_path}: {exc}")

    args.manifests_dir.mkdir(parents=True, exist_ok=True)
    for split_name, rows in split_rows.items():
        manifest_path = args.manifests_dir / f"{split_name}_manifest.csv"
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["path", "label", "manipulation"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} clips to {manifest_path}")


if __name__ == "__main__":
    main()
