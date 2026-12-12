"""HST-DFD model architecture implementation in PyTorch."""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import EfficientNet_B4_Weights, efficientnet_b4

from .config import HSTDFDConfig


class MultiScaleSpatialExtractor(nn.Module):
    """Extracts and fuses multi-scale features from EfficientNet-B4 blocks 2, 4, and 7."""

    def __init__(
        self,
        pretrained: bool = True,
        block_indices: Tuple[int, int, int] = (2, 4, 7),
        proj_channels: int = 128,
        embed_dim: int = 512,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        weights = EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = efficientnet_b4(weights=weights)
        self.features = backbone.features
        self.block_indices = tuple(sorted(block_indices))
        self.max_block_idx = max(self.block_indices)
        self.gradient_checkpointing = gradient_checkpointing

        # Infer exact channel widths dynamically so projections match the torchvision blocks.
        in_channels = self._infer_block_channels()
        self.scale_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(ch, proj_channels, kernel_size=1, bias=False),
                    nn.AdaptiveAvgPool2d(1),
                )
                for ch in in_channels
            ]
        )
        self.fc = nn.Linear(proj_channels * len(self.block_indices), embed_dim)

    def _infer_block_channels(self) -> List[int]:
        was_training = self.features.training
        self.features.eval()
        channels: List[int] = []
        with torch.no_grad():
            x = torch.zeros(1, 3, 224, 224)
            for idx in range(self.max_block_idx + 1):
                x = self.features[idx](x)
                if idx in self.block_indices:
                    channels.append(x.shape[1])
        self.features.train(was_training)
        return channels

    def _run_block(self, block: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and x.requires_grad:
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Args: frames of shape (B*T, 3, 224, 224). Returns: (B*T, embed_dim)."""
        # Ensure gradient checkpointing works from the first block if enabled.
        x = frames
        if self.gradient_checkpointing and self.training and not x.requires_grad:
            x = x.detach().requires_grad_(True)

        pooled_scales: List[torch.Tensor] = []
        proj_idx = 0
        for idx in range(self.max_block_idx + 1):
            x = self._run_block(self.features[idx], x)
            if idx in self.block_indices:
                feat = self.scale_projs[proj_idx](x).flatten(1)
                pooled_scales.append(feat)
                proj_idx += 1

        concat = torch.cat(pooled_scales, dim=1)
        # Paper Eq. (1): FC_512(ReLU([Pool(F_2) + Pool(F_4) + Pool(F_7)]))
        return self.fc(F.relu(concat))


class TemporalAttentionModule(nn.Module):
    """Bidirectional LSTM followed by additive frame-level attention."""

    def __init__(
        self,
        input_dim: int = 512,
        hidden_size: int = 256,
        num_layers: int = 1,
        attention_dim: int = 256,
    ) -> None:
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        bilstm_out_dim = hidden_size * 2
        self.attn_proj = nn.Linear(bilstm_out_dim, attention_dim)
        self.attn_vector = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Args: seq (B, T, 512). Returns: context (B, 512), weights (B, T)."""
        h, _ = self.bilstm(seq)
        scores = self.attn_vector(torch.tanh(self.attn_proj(h))).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(h * weights.unsqueeze(-1), dim=1)
        return context, weights


class ProgressiveFusionModule(nn.Module):
    """Three-layer progressive dimensionality reduction MLP with Norm and Dropout."""

    def __init__(
        self,
        in_dim: int = 1024,
        dims: Tuple[int, int, int] = (512, 256, 128),
        dropouts: Tuple[float, float, float] = (0.5, 0.5, 0.3),
        norm_type: str = "layernorm",
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        curr_dim = in_dim
        for out_dim, drop_p in zip(dims, dropouts):
            norm_layer: nn.Module = (
                nn.BatchNorm1d(out_dim) if norm_type == "batchnorm" else nn.LayerNorm(out_dim)
            )
            layers.extend(
                [
                    nn.Linear(curr_dim, out_dim),
                    norm_layer,
                    nn.ReLU(inplace=True),
                    nn.Dropout(p=drop_p),
                ]
            )
            curr_dim = out_dim
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HSTDFD(nn.Module):
    """Hybrid Spatio-Temporal Deepfake Detector (HST-DFD)."""

    def __init__(self, config: Optional[HSTDFDConfig] = None) -> None:
        super().__init__()
        self.config = config or HSTDFDConfig()

        self.spatial = MultiScaleSpatialExtractor(
            pretrained=self.config.pretrained_backbone,
            block_indices=self.config.scale_block_indices,
            proj_channels=self.config.scale_proj_channels,
            embed_dim=self.config.spatial_embed_dim,
            gradient_checkpointing=self.config.gradient_checkpointing,
        )
        self.temporal = TemporalAttentionModule(
            input_dim=self.config.spatial_embed_dim,
            hidden_size=self.config.lstm_hidden_size,
            num_layers=self.config.lstm_num_layers,
            attention_dim=self.config.attention_dim,
        )
        fusion_in_dim = self.config.spatial_embed_dim + (self.config.lstm_hidden_size * 2)
        # Legacy pickled HSTDFDConfig instances lack fusion_norm in __dict__ and used BatchNorm1d.
        fusion_norm = self.config.__dict__.get("fusion_norm", "batchnorm")
        self.fusion = ProgressiveFusionModule(
            in_dim=fusion_in_dim,
            dims=self.config.fusion_dims,
            dropouts=self.config.fusion_dropouts,
            norm_type=fusion_norm,
        )
        self.classifier = nn.Linear(self.config.fusion_dims[-1], 1)

    def set_temporal_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze Bi-LSTM + Attention for Phase 1 spatial pre-training."""
        for param in self.temporal.parameters():
            param.requires_grad = not frozen

    def forward(self, video: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            video: Tensor of shape (B, T, 3, 224, 224).

        Returns:
            Dictionary with:
                - logits: (B, 1) raw classification logits
                - probs: (B, 1) sigmoid probabilities
                - attention_weights: (B, T) frame-level suspicion scores
        """
        b, t, c, h, w = video.shape
        frames = video.view(b * t, c, h, w)
        spatial_feats = self.spatial(frames).view(b, t, -1)

        context, attn_weights = self.temporal(spatial_feats)
        spatial_mean = spatial_feats.mean(dim=1)
        fused_in = torch.cat([spatial_mean, context], dim=1)
        fused_out = self.fusion(fused_in)
        logits = self.classifier(fused_out)

        return {
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "attention_weights": attn_weights,
        }
