"""Video frame extraction, MTCNN face cropping (20% margin), and uniform sampling."""

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

try:
    from facenet_pytorch import MTCNN
except ImportError:  # pragma: no cover - optional at import time
    MTCNN = None


def expand_and_clip_box(
    box: np.ndarray,
    img_width: int,
    img_height: int,
    margin_ratio: float = 0.20,
) -> Tuple[int, int, int, int]:
    """Expand bounding box [x1, y1, x2, y2] by margin_ratio on each side and clip."""
    x1, y1, x2, y2 = [float(v) for v in box]
    w = x2 - x1
    h = y2 - y1
    dx = w * margin_ratio
    dy = h * margin_ratio
    nx1 = max(0, int(round(x1 - dx)))
    ny1 = max(0, int(round(y1 - dy)))
    nx2 = min(img_width, int(round(x2 + dx)))
    ny2 = min(img_height, int(round(y2 + dy)))
    return nx1, ny1, max(nx1 + 1, nx2), max(ny1 + 1, ny2)


def sample_uniform_indices(total_frames: int, num_frames: int = 32) -> List[int]:
    """Uniformly sample num_frames indices from [0, total_frames - 1]."""
    if total_frames <= 0:
        raise ValueError("Video has no frames.")
    if total_frames >= num_frames:
        return np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()
    # Pad short clips evenly by repeating indices deterministically.
    return np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()


class FaceVideoPreprocessor:
    """Extracts 32 uniformly sampled, MTCNN-cropped 224x224 face frames from a video."""

    def __init__(
        self,
        num_frames: int = 32,
        image_size: int = 224,
        margin_ratio: float = 0.20,
        device: Optional[str] = None,
    ) -> None:
        if MTCNN is None:
            raise ImportError(
                "facenet-pytorch is required for MTCNN preprocessing. Install via `pip install facenet-pytorch`."
            )
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.num_frames = num_frames
        self.image_size = image_size
        self.margin_ratio = margin_ratio
        self.mtcnn = MTCNN(keep_all=False, select_largest=True, device=resolved_device)

    def extract_face_clip(self, video_path: Path) -> List[Image.Image]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            # Fallback when metadata frame count is missing.
            all_frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                all_frames.append(frame)
            cap.release()
            indices = sample_uniform_indices(len(all_frames), self.num_frames)
            raw_frames = [all_frames[i] for i in indices]
        else:
            indices = sample_uniform_indices(total_frames, self.num_frames)
            raw_frames = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    if raw_frames:
                        raw_frames.append(raw_frames[-1].copy())
                    continue
                raw_frames.append(frame)
            cap.release()

        if not raw_frames:
            raise RuntimeError(f"No readable frames in video: {video_path}")

        cropped_faces: List[Image.Image] = []
        last_box: Optional[np.ndarray] = None
        for bgr in raw_frames:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            boxes, _ = self.mtcnn.detect(pil_img)

            if boxes is not None and len(boxes) > 0:
                box = boxes[0]
                last_box = box
            elif last_box is not None:
                box = last_box
            else:
                # Center square fallback if face detector fails on initial frame.
                w, h = pil_img.size
                side = min(w, h)
                box = np.array([(w - side) / 2, (h - side) / 2, (w + side) / 2, (h + side) / 2])

            x1, y1, x2, y2 = expand_and_clip_box(box, pil_img.width, pil_img.height, self.margin_ratio)
            face = pil_img.crop((x1, y1, x2, y2)).resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            )
            cropped_faces.append(face)

        while len(cropped_faces) < self.num_frames:
            cropped_faces.append(cropped_faces[-1].copy())

        return cropped_faces[: self.num_frames]

    def preprocess_and_save(self, video_path: Path, out_dir: Path) -> Path:
        """Save preprocessed 32-frame face clip as uint8 .npy (T, H, W, 3) for fast training."""
        out_dir.mkdir(parents=True, exist_ok=True)
        faces = self.extract_face_clip(video_path)
        arr = np.stack([np.asarray(img, dtype=np.uint8) for img in faces], axis=0)
        out_path = out_dir / f"{video_path.stem}.npy"
        np.save(out_path, arr)
        return out_path
