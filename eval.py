"""Evaluation and single-video forensic inference script for HST-DFD."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from hst_dfd import HSTDFD, HSTDFDConfig
from hst_dfd.dataset import ClipTransform, PreprocessedClipDataset
from hst_dfd.metrics import compute_metrics
from hst_dfd.preprocessing import FaceVideoPreprocessor


def evaluate_manifest(model: HSTDFD, manifest: Path, cfg: HSTDFDConfig, device: torch.device, tta: bool) -> None:
    ds = PreprocessedClipDataset(manifest, config=cfg, train=False)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    all_probs, all_targets, all_manips = [], [], []
    model.eval()
    with torch.no_grad():
        for clips, labels, manips in loader:
            clips = clips.to(device)
            logits = model(clips)["logits"]
            if tta:
                logits = 0.5 * (logits + model(torch.flip(clips, dims=[-1]))["logits"])
            probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(labels.numpy())
            all_manips.extend(manips)

    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_targets)
    overall = compute_metrics(y_true, y_prob)
    print("Overall metrics:", {k: round(v, 4) for k, v in overall.items()})

    # Per-manipulation breakdown (against original real videos)
    by_manip = defaultdict(list)
    for idx, m in enumerate(all_manips):
        by_manip[m].append(idx)

    real_indices = by_manip.get("original", [])
    for manip, fake_indices in by_manip.items():
        if manip == "original" or not real_indices:
            continue
        subset_idx = real_indices + fake_indices
        sub_metrics = compute_metrics(y_true[subset_idx], y_prob[subset_idx])
        print(f"Manipulation [{manip}]:", {k: round(v, 4) for k, v in sub_metrics.items()})


def infer_video(model: HSTDFD, video_path: Path, cfg: HSTDFDConfig, device: torch.device, tta: bool) -> None:
    prep = FaceVideoPreprocessor(
        num_frames=cfg.num_frames,
        image_size=cfg.image_size,
        margin_ratio=cfg.face_margin_ratio,
        device=str(device),
    )
    faces = prep.extract_face_clip(video_path)
    transform = ClipTransform(cfg, train=False)
    clip = transform(faces).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        out = model(clip)
        logits = out["logits"]
        if tta:
            logits = 0.5 * (logits + model(torch.flip(clip, dims=[-1]))["logits"])
        prob = float(torch.sigmoid(logits).item())
        attn = out["attention_weights"].squeeze(0).cpu().numpy()

    verdict = "FAKE" if prob >= 0.5 else "REAL"
    top_frames = np.argsort(attn)[::-1][:5].tolist()
    print(f"Video: {video_path}")
    print(f"Prediction: {verdict} (fake_probability={prob:.4f})")
    print(f"Top-5 suspicious sampled frame indices: {top_frames}")
    print(f"Attention weights (sum={attn.sum():.4f}): {np.round(attn, 4).tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate or run inference with HST-DFD.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Evaluate on a preprocessed CSV manifest.")
    parser.add_argument("--video", type=Path, help="Run inference on a single raw video file.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tta", action="store_true", help="Enable horizontal-flip TTA.")
    args = parser.parse_args()

    if not args.manifest and not args.video:
        parser.error("Provide either --manifest or --video.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg: HSTDFDConfig = ckpt.get("config", HSTDFDConfig())
    cfg.batch_size = args.batch_size
    cfg.pretrained_backbone = False

    model = HSTDFD(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    if args.manifest:
        evaluate_manifest(model, args.manifest, cfg, device, args.tta)
    if args.video:
        infer_video(model, args.video, cfg, device, args.tta)


if __name__ == "__main__":
    main()
