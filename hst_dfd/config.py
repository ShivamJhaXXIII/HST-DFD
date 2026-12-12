"""Configuration defaults matching the HST-DFD paper (and laptop-safe overrides)."""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class HSTDFDConfig:
    """Hyperparameters for preprocessing, architecture, loss, and training."""

    # Data & preprocessing (Section III-A)
    num_frames: int = 32
    image_size: int = 224
    face_margin_ratio: float = 0.20
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Augmentations (Section III-A)
    hflip_prob: float = 0.5
    brightness_jitter: float = 0.2
    contrast_jitter: float = 0.2
    affine_degrees: float = 10.0
    affine_translate: Tuple[float, float] = (0.05, 0.05)

    # Multi-scale spatial extractor (Section III-C)
    pretrained_backbone: bool = True
    scale_block_indices: Tuple[int, int, int] = (2, 4, 7)
    scale_proj_channels: int = 128
    spatial_embed_dim: int = 512

    # Temporal Bi-LSTM + Attention (Section III-D)
    lstm_hidden_size: int = 256
    lstm_num_layers: int = 1
    attention_dim: int = 256

    # Progressive fusion MLP (Section III-E)
    fusion_dims: Tuple[int, int, int] = (512, 256, 128)
    fusion_dropouts: Tuple[float, float, float] = (0.5, 0.5, 0.3)
    fusion_norm: str = "layernorm"

    # Composite loss (Section III-F)
    bce_weight: float = 0.6
    focal_weight: float = 0.4
    focal_alpha: float = 0.5
    focal_gamma: float = 2.0

    # Optimization & training schedule (Section IV-A)
    lr: float = 1e-4
    head_lr_mult: float = 5.0
    finetune_lr: float = 1e-5
    weight_decay: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)
    warmup_epochs: int = 2
    phase1_epochs: int = 10
    phase2_epochs: int = 30
    phase3_epochs: int = 10
    early_stopping_patience: int = 10
    balanced_sampling: bool = True
    monitor_metric: str = "auc_roc"

    # Batching (paper uses 16 x 2 = 32; override on 4GB VRAM GPUs)
    batch_size: int = 16
    grad_accum_steps: int = 2
    use_amp: bool = True
    gradient_checkpointing: bool = False
    num_workers: int = 4
