"""Video clip dataset with temporally consistent spatial/color augmentations."""

import csv
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from .config import HSTDFDConfig


class ClipTransform:
    """Applies identical random augmentations across all T frames of a video clip."""

    def __init__(self, config: HSTDFDConfig, train: bool = True) -> None:
        self.config = config
        self.train = train
        self.normalize = transforms.Normalize(
            mean=list(config.imagenet_mean),
            std=list(config.imagenet_std),
        )

    def __call__(self, frames: List[Image.Image]) -> torch.Tensor:
        do_hflip = self.train and (random.random() < self.config.hflip_prob)
        brightness_factor = (
            1.0 + random.uniform(-self.config.brightness_jitter, self.config.brightness_jitter)
            if self.train
            else 1.0
        )
        contrast_factor = (
            1.0 + random.uniform(-self.config.contrast_jitter, self.config.contrast_jitter)
            if self.train
            else 1.0
        )
        angle = (
            random.uniform(-self.config.affine_degrees, self.config.affine_degrees)
            if self.train
            else 0.0
        )
        tx = (
            random.uniform(-self.config.affine_translate[0], self.config.affine_translate[0])
            * self.config.image_size
            if self.train
            else 0.0
        )
        ty = (
            random.uniform(-self.config.affine_translate[1], self.config.affine_translate[1])
            * self.config.image_size
            if self.train
            else 0.0
        )

        tensors: List[torch.Tensor] = []
        for img in frames:
            if img.size != (self.config.image_size, self.config.image_size):
                img = img.resize((self.config.image_size, self.config.image_size), Image.Resampling.BILINEAR)
            if self.train:
                if do_hflip:
                    img = TF.hflip(img)
                img = TF.adjust_brightness(img, brightness_factor)
                img = TF.adjust_contrast(img, contrast_factor)
                img = TF.affine(img, angle=angle, translate=[int(round(tx)), int(round(ty))], scale=1.0, shear=[0.0, 0.0])

            t = TF.to_tensor(img)
            t = self.normalize(t)
            tensors.append(t)

        return torch.stack(tensors, dim=0)  # (T, 3, H, W)


class PreprocessedClipDataset(Dataset):
    """Dataset reading pre-extracted .npy face clips listed in a CSV manifest.

    Manifest CSV columns: path,label[,manipulation]
      - path: path to .npy array of shape (T, H, W, 3) uint8
      - label: 0 for real, 1 for fake
      - manipulation (optional): e.g. original, Deepfakes, Face2Face, FaceSwap, NeuralTextures
    """

    def __init__(
        self,
        manifest_csv: Path,
        config: Optional[HSTDFDConfig] = None,
        train: bool = True,
    ) -> None:
        self.config = config or HSTDFDConfig()
        self.transform = ClipTransform(self.config, train=train)
        self.samples: List[Dict[str, object]] = []

        with open(manifest_csv, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append(
                    {
                        "path": Path(row["path"]),
                        "label": int(row["label"]),
                        "manipulation": row.get("manipulation", "unknown"),
                    }
                )

        if not self.samples:
            raise ValueError(f"No samples found in manifest: {manifest_csv}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        item = self.samples[idx]
        arr = np.load(item["path"])  # (T, H, W, 3) uint8
        frames = [Image.fromarray(arr[t]) for t in range(arr.shape[0])]
        clip = self.transform(frames)
        label = torch.tensor(float(item["label"]), dtype=torch.float32)
        return clip, label, str(item["manipulation"])
