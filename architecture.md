# HST-DFD Project Architecture & Technical Reference

**HST-DFD (Hybrid Spatio-Temporal Deepfake Detector)** is a PyTorch implementation of the architecture described in [conference_285.tex](file:///c:/Coding/Final_Year_Project_v2/IEEE_Conference_Template__1_/conference_285.tex). It detects manipulated facial videos by combining **multi-scale spatial feature extraction** (EfficientNet-B4 across hierarchical stages) with **bidirectional temporal modeling and frame-level attention** (Bi-LSTM + additive attention), fused through a **progressive dimensionality-reduction MLP**.

---

## 1. Project Overview & Goals

Deepfake manipulation methods introduce complementary artifacts across two domains:
* **Spatial artifacts:** Blending boundaries, abnormal skin textures, color mismatches, and frequency/upsampling inconsistencies within individual frames.
* **Temporal artifacts:** Unnatural blinking, frame-to-frame flickering, lighting shifts, and physically implausible facial motion across time.

HST-DFD addresses both in a unified end-to-end model that outputs:
1. A **video-level manipulation probability** (`probs`, thresholded at `0.5` for `REAL` vs `FAKE`).
2. **Frame-level attention weights** (`attention_weights` across `T = 32` sampled frames) indicating which frames contributed most strongly to the forensic decision.

### Paper Benchmarks (Reference Targets)
From [conference_285.tex](file:///c:/Coding/Final_Year_Project_v2/IEEE_Conference_Template__1_/conference_285.tex#L475-L526) on the full **FaceForensics++ (`c23`)** dataset (1,000 real + 4,000 fake videos):
* **In-dataset (`FF++ c23`):** `95.2%` Accuracy, `94.1%` Precision, `96.3%` Recall, `0.98` AUC-ROC (per-manipulation: up to `97.1%` on Face2Face, `93.5%` on NeuralTextures).
* **Cross-dataset generalization:** `87.3%` Accuracy on Celeb-DF, `82.1%` Accuracy on DFDC.

---

## 2. Repository Layout

| Path | Purpose |
| :--- | :--- |
| [hst_dfd/__init__.py](file:///c:/Coding/Final_Year_Project_v2/hst_dfd/__init__.py) | Public package exports (`HSTDFD`, `HSTDFDConfig`, `FocalLoss`, `CompositeDeepfakeLoss`) |
| [hst_dfd/config.py](file:///c:/Coding/Final_Year_Project_v2/hst_dfd/config.py) | `HSTDFDConfig` dataclass defining all data, architecture, loss, and training defaults |
| [hst_dfd/preprocessing.py](file:///c:/Coding/Final_Year_Project_v2/hst_dfd/preprocessing.py) | `FaceVideoPreprocessor` (OpenCV decoding, uniform 32-frame sampling, MTCNN cropping) |
| [hst_dfd/dataset.py](file:///c:/Coding/Final_Year_Project_v2/hst_dfd/dataset.py) | `PreprocessedClipDataset` and `ClipTransform` (temporally consistent augmentations) |
| [hst_dfd/model.py](file:///c:/Coding/Final_Year_Project_v2/hst_dfd/model.py) | `HSTDFD`, `MultiScaleSpatialExtractor`, `TemporalAttentionModule`, `ProgressiveFusionModule` |
| [hst_dfd/losses.py](file:///c:/Coding/Final_Year_Project_v2/hst_dfd/losses.py) | `FocalLoss` and `CompositeDeepfakeLoss` (`0.6 * BCE + 0.4 * Focal`) |
| [hst_dfd/metrics.py](file:///c:/Coding/Final_Year_Project_v2/hst_dfd/metrics.py) | `compute_metrics` and `compute_eer` (Accuracy, Precision, Recall, F1, AUC-ROC, EER) |
| [face_forensics_download.py](file:///c:/Coding/Final_Year_Project_v2/face_forensics_download.py) | Official FaceForensics++ download script (`--server EU2`, `-c c23`, `-n`) |
| [prepare_ffpp.py](file:///c:/Coding/Final_Year_Project_v2/prepare_ffpp.py) | Batch FF++ preprocessor generating leakage-free `train` / `val` / `test` CSV manifests |
| [preprocess.py](file:///c:/Coding/Final_Year_Project_v2/preprocess.py) | Generic CLI preprocessor for a `--real-dir` / `--fake-dir` pair |
| [train.py](file:///c:/Coding/Final_Year_Project_v2/train.py) | Resumable 3-phase training script with thermal controls and CSV history logging |
| [eval.py](file:///c:/Coding/Final_Year_Project_v2/eval.py) | Manifest evaluation (overall + per-manipulation) and single-video forensic inference |
| [requirements.txt](file:///c:/Coding/Final_Year_Project_v2/requirements.txt) | Python package dependencies (paired with CUDA 12.4 PyTorch build) |
| [README.md](file:///c:/Coding/Final_Year_Project_v2/README.md) | Quickstart setup, preprocessing, training, and evaluation commands |
| [IEEE_Conference_Template__1_/conference_285.tex](file:///c:/Coding/Final_Year_Project_v2/IEEE_Conference_Template__1_/conference_285.tex) | IEEE conference paper manuscript describing the method and experimental setup |

### Runtime Data & Artifact Directories
* `data/raw/` — Downloaded `.mp4` videos (`original_sequences/youtube/c23/videos` and `manipulated_sequences/{Deepfakes,Face2Face,FaceSwap,NeuralTextures}/c23/videos`).
* `data/clips/` — Preprocessed `(32, 224, 224, 3)` `uint8` `.npy` face clips grouped by category.
* `data/{train,val,test}_manifest.csv` — CSV manifests with columns `path,label,manipulation`.
* `checkpoints/` — Saved training state and metrics:
  * `hst_dfd_best.pt` — Best model weights by validation loss (`model_state_dict`, `config`, `val_loss`, `val_metrics`, `phase`, `epoch`).
  * `hst_dfd_last.pt` — Full resumable training state (model, optimizer, scheduler, AMP scaler, phase, epoch, batch index, running loss, patience counter).
  * `training_history.csv` — Per-epoch log of `lr`, `train_loss`, `val_loss`, `accuracy`, `precision`, `recall`, `f1`, `auc_roc`, and `eer`.

---

## 3. End-to-End Architecture

```mermaid
flowchart TD
    V["Raw Video (.mp4)"] --> P["FaceVideoPreprocessor: 32 Uniform Frames + MTCNN (+20% Margin) -> 224x224 uint8 .npy"]
    P --> T["ClipTransform: Temporally Consistent Augs + ImageNet Norm -> (B, 32, 3, 224, 224)"]
    T --> RS["Reshape Frames: (B*32, 3, 224, 224)"]

    subgraph Spatial ["MultiScaleSpatialExtractor (EfficientNet-B4)"]
        RS --> B2["Block 2: 56x56x32"]
        B2 --> B4["Block 4: 28x28x112"]
        B4 --> B7["Block 7: 7x7x448"]
        B2 --> P2["1x1 Conv (128) + GAP -> (B*32, 128)"]
        B4 --> P4["1x1 Conv (128) + GAP -> (B*32, 128)"]
        B7 --> P7["1x1 Conv (128) + GAP -> (B*32, 128)"]
        P2 & P4 & P7 --> CAT["Concat (B*32, 384) -> ReLU -> FC (512)"]
    end

    CAT --> SEQ["Reshape Sequence s_t: (B, 32, 512)"]

    subgraph Temporal ["TemporalAttentionModule"]
        SEQ --> LSTM["1-Layer Bi-LSTM (hidden=256/dir) -> h_t: (B, 32, 512)"]
        LSTM --> ATT["Additive Attention (d_a=256) -> weights alpha_t: (B, 32)"]
        LSTM & ATT --> CTX["Weighted Context Vector c: (B, 512)"]
    end

    SEQ --> MEAN["Temporal Mean Pool: (B, 512)"]
    MEAN & CTX --> FUSE_IN["Concat Fusion Input: (B, 1024)"]

    subgraph Fusion ["ProgressiveFusionModule + Classifier"]
        FUSE_IN --> L1["Linear 1024->512 + Norm + ReLU + Dropout(0.5)"]
        L1 --> L2["Linear 512->256 + Norm + ReLU + Dropout(0.5)"]
        L2 --> L3["Linear 256->128 + Norm + ReLU + Dropout(0.3)"]
        L3 --> CLF["Linear 128->1 -> logits (B, 1) -> Sigmoid -> probs"]
    end
```

### Verified Parameter Breakdown
Measured directly on `HSTDFD(HSTDFDConfig(pretrained_backbone=False))`:

| Module | Parameters | Share |
| :--- | :---: | :---: |
| `spatial` (`MultiScaleSpatialExtractor`) | `17,821,512` | 88.1% |
| `temporal` (`TemporalAttentionModule`) | `1,708,544` | 8.4% |
| `fusion` (`ProgressiveFusionModule`) | `690,816` | 3.4% |
| `classifier` (`nn.Linear(128, 1)`) | `129` | <0.1% |
| **Total** | **`20,221,001`** | **100%** |

---

## 4. Detailed Component Specification

### 4.1 Data Acquisition (`face_forensics_download.py`)
Downloads subsets from FaceForensics++ (`original`, `Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`) at a chosen compression (`raw`, `c23`, `c40`) and file type (`videos`, `masks`, `models`).
* Because the `EU` mirror (`canis.vc.in.tum.de:8100`) may refuse connections, `--server EU2` (`kaldir.vc.in.tum.de/faceforensics/`) is used.
* Using `-n <N>` slices `filelist[:N]` in aligned source/target pair order from `filelist.json`, keeping real and manipulated pairs matched across subsets.
* Existing files are skipped automatically (`os.path.isfile`), making downloads resumable.

### 4.2 Preprocessing & Leakage-Free Splitting (`hst_dfd/preprocessing.py`, `prepare_ffpp.py`, `preprocess.py`)
1. **Frame decoding:** Opens each video via OpenCV (`cv2.VideoCapture`). Uses `CAP_PROP_FRAME_COUNT` for random-access seeking, falling back to full sequential read if frame-count metadata is invalid.
2. **Uniform sampling:** `sample_uniform_indices` uses `np.linspace(0, total_frames - 1, 32, dtype=int)` to sample exactly `T = 32` frames (deterministically repeating indices if a clip has fewer than 32 frames).
3. **MTCNN face detection:** Runs `facenet_pytorch.MTCNN(keep_all=False, select_largest=True)` per sampled frame.
   * If a frame fails detection, reuses `last_box`; if the initial frame fails, falls back to a centered square crop.
4. **Margin expansion & resizing:** Expands the bounding box `[x1, y1, x2, y2]` by `20%` on each side (`margin_ratio=0.20`), clips to image bounds, crops, and bilinearly resizes to `224 x 224`.
5. **Clip serialization:** Stacks into `(32, 224, 224, 3)` `uint8` `.npy` files (~`4,816,896` bytes ≈ `4.59 MiB` per clip).
6. **Leakage-free splitting (`prepare_ffpp.py`):**
   * Groups manipulated videos by `target_id = vid.stem.split("_")[0]` and original videos by `vid.stem`.
   * Shuffles unique IDs deterministically (`seed=42`) and splits `72%` train / `14%` val / `14%` test so the same source actor/video never appears in more than one split.

### 4.3 Dataset & Temporally Consistent Augmentation (`hst_dfd/dataset.py`)
`PreprocessedClipDataset` loads `(32, 224, 224, 3)` `uint8` arrays from a CSV manifest (`path,label,manipulation`) and passes the 32 PIL frames through `ClipTransform`:
* **Training augmentations** (sampled **once per clip** and applied identically to all 32 frames to preserve temporal motion/flicker cues):
  * Random horizontal flip (`p = 0.5`)
  * Brightness jitter (`±0.2`)
  * Contrast jitter (`±0.2`)
  * Affine rotation (`±10°`) and translation (`±5%` of `224 px`)
* **Normalization (train & eval):** Converts to `[0, 1]` float tensor and applies ImageNet statistics: `mean = (0.485, 0.456, 0.406)`, `std = (0.229, 0.224, 0.225)`.
* Output clip tensor shape: `(32, 3, 224, 224)`.

### 4.4 Multi-Scale Spatial Extractor (`hst_dfd/model.py`)
`MultiScaleSpatialExtractor` reshapes `(B, T, 3, 224, 224)` into `(B*T, 3, 224, 224)` and passes frames through `torchvision.models.efficientnet_b4(weights=IMAGENET1K_V1).features`:
* Extracts feature maps at block indices `(2, 4, 7)`, with dynamically inferred channel widths `[32, 112, 448]`:
  * **Block 2 (`56 x 56 x 32`):** Fine edges, texture primitives, color gradients.
  * **Block 4 (`28 x 28 x 112`):** Mid-level facial parts and geometric relationships.
  * **Block 7 (`7 x 7 x 448`):** High-level semantic identity and expression representations.
* Each scale passes through a `1x1 Conv2d -> 128` projection (no bias) + `AdaptiveAvgPool2d(1)`, producing three `128`-d vectors.
* Concatenated into `384`-d, followed by `ReLU` and `Linear(384, 512)` to produce frame embeddings `s_t` of shape `(B, T, 512)`.
* Supports activation checkpointing (`torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`) per EfficientNet block during training when `gradient_checkpointing=True`.

### 4.5 Bidirectional Temporal Modeling & Attention (`hst_dfd/model.py`)
`TemporalAttentionModule` processes `{s_1, ..., s_T}`:
1. **Bi-LSTM:** Single-layer bidirectional LSTM (`input_size=512`, `hidden_size=256` per direction), yielding concatenated hidden states `h_t` of shape `(B, 32, 512)`.
2. **Additive frame attention:**
   * Score: `e_t = w_a^T tanh(W_h h_t + b_a)` with `attention_dim = 256` (`Linear(512, 256)` + `Linear(256, 1, bias=False)`).
   * Normalized weights: `alpha = softmax(e, dim=1)` of shape `(B, 32)`.
   * Context vector: `c = sum_t (alpha_t * h_t)` of shape `(B, 512)`.

### 4.6 Progressive Feature Fusion & Classifier (`hst_dfd/model.py`)
1. Averages spatial embeddings across time: `s_mean = mean_t(s_t)` of shape `(B, 512)`.
2. Concatenates `[s_mean, c]` → `(B, 1024)`.
3. Applies 3 progressive `Linear -> Norm -> ReLU -> Dropout` blocks (using `LayerNorm` when `batch_size <= 4` / `--laptop-4gb` to avoid noisy micro-batch statistics, or `BatchNorm1d` for `batch_size >= 16`; legacy checkpoints default to `BatchNorm1d`):
   * Layer 1: `1024 -> 512`, Dropout `0.5`
   * Layer 2: `512 -> 256`, Dropout `0.5`
   * Layer 3: `256 -> 128`, Dropout `0.3`
4. Final linear head `Linear(128, 1)` outputs raw `logits` (and `probs = sigmoid(logits)`).

### 4.7 Composite Loss & Metrics (`hst_dfd/losses.py`, `hst_dfd/metrics.py`)
* **Loss (`CompositeDeepfakeLoss`):**
  * `L_total = 0.6 * L_BCE + 0.4 * L_Focal`
  * `L_BCE`: `nn.BCEWithLogitsLoss()`
  * `L_Focal`: Binary Focal Loss on raw logits with `gamma = 2.0` and `alpha = 0.5` when 50/50 balanced batch sampling is enabled (or `0.25` when `--no-balanced-sampling` is used on 80%-fake FF++ so the 20% minority `REAL` class receives `0.75` weight).
* **Metrics (`compute_metrics`):** Accuracy, Precision, Recall, F1 (at threshold `0.5`), AUC-ROC, and Equal Error Rate (`compute_eer`, point on the ROC curve minimizing `|FNR - FPR|`).

---

## 5. Training Pipeline & Hardware Adaptation (`train.py`)

### 3-Phase Training Schedule
Configured via `HSTDFDConfig` ([hst_dfd/config.py](file:///c:/Coding/Final_Year_Project_v2/hst_dfd/config.py)) and executed in `PHASES` ([train.py](file:///c:/Coding/Final_Year_Project_v2/train.py#L29-L34)):

| Phase | Max Epochs | Temporal Branch | Learning Rate (Backbone / Heads) | Scheduler | Validation TTA |
| :--- | :---: | :--- | :---: | :--- | :---: |
| `Phase1-Spatial` | `10` | **Frozen** (`set_temporal_frozen(True)`) | `1e-4` / `5e-4` | 2-ep warmup + cosine | Off |
| `Phase2-Joint` | `30` | **Unfrozen** (end-to-end) | `1e-4` / `5e-4` | 2-ep warmup + cosine | Off |
| `Phase3-Finetune` | `10` | **Unfrozen** (end-to-end, reloads best Phase 2 weights) | `1e-5` / `5e-5` | 2-ep warmup + cosine | **On** (`hflip`) |

* **Optimizer & Balancing:** `AdamW` (`weight_decay = 1e-4`, `betas = (0.9, 0.999)`) with `50/50` interleaved real-vs-fake batch sampling (disabled via `--no-balanced-sampling`) and differential head LR (`--head-lr-mult 5.0`).
* **Model Selection & Early Stopping:** Monitors `auc_roc` by default (`--monitor val_loss` optional), saving `hst_dfd_best.pt` on improvement and stopping a phase after `10` consecutive epochs without improvement.

### Laptop 4 GB VRAM Profile (`--laptop-4gb`)
Designed for the local **NVIDIA GeForce RTX 2050 (4 GB VRAM)** while keeping the paper's effective batch size of `32`:

| Setting | Paper Default (10+ GB VRAM) | `--laptop-4gb` |
| :--- | :---: | :---: |
| `batch_size` | `16` | `2` |
| `grad_accum_steps` | `2` | `16` |
| Effective batch size | `32` | `32` |
| `use_amp` (FP16) | `True` | `True` |
| `gradient_checkpointing` | `False` | `True` |
| `fusion_norm` | `"batchnorm"` | `"layernorm"` |
| `num_workers` | `4` | `2` |

### Fault-Tolerant Resumption & Thermal Controls
[train.py](file:///c:/Coding/Final_Year_Project_v2/train.py) implements atomic persistence so long laptop runs survive interruptions:
* **Mid-epoch & per-epoch checkpointing:** Saves `checkpoints/hst_dfd_last.pt` via `atomic_torch_save` (writes `.tmp` then `os.replace`) every `--save-every-steps` optimizer steps (default `5` steps = `80` batches at `--laptop-4gb`), at every epoch boundary, and immediately on `Ctrl+C` (`KeyboardInterrupt`).
* **Deterministic batch resumption:** `build_epoch_loader` seeds a per-epoch `torch.Generator` (`seed + phase_idx * 10000 + epoch`) and slices `Subset(train_ds, perm[start_batch * batch_size:])`, allowing exact mid-epoch continuation without repeating already-trained batches.
* **Best checkpoint & metrics history:** Updates `checkpoints/hst_dfd_best.pt` whenever the monitored metric (`auc_roc` by default, or `val_loss`) improves, and appends every epoch's metrics to `checkpoints/training_history.csv`.
* **Thermal & session flags:**
  * `--resume` / `--resume-from <path>`: Continues from saved `phase_idx`, `epoch`, `batch_idx`, optimizer, scheduler, and scaler states.
  * `--init-from <path>`: Warm-starts weights from a best checkpoint into a fresh run when no resume state exists.
  * `--cooldown-seconds <N>`: Calls `torch.cuda.empty_cache()` and sleeps `N` seconds between epochs to reduce sustained GPU temperatures.
  * `--max-epochs <N>`: Exits cleanly after `N` epochs in the current session.

---

## 6. Evaluation & Forensic Inference (`eval.py`)

[eval.py](file:///c:/Coding/Final_Year_Project_v2/eval.py) loads `checkpoints/hst_dfd_best.pt` (setting `pretrained_backbone=False` before loading `model_state_dict`) and supports two modes:
1. **Dataset Evaluation (`--manifest data/test_manifest.csv`):**
   * Reports overall metrics (`accuracy`, `precision`, `recall`, `f1`, `auc_roc`, `eer`).
   * Computes per-manipulation metrics (`Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`) paired against `original` real clips.
2. **Single-Video Inference (`--video path/to/video.mp4`):**
   * Extracts 32 MTCNN-cropped face frames on the fly, prints `REAL` / `FAKE` verdict, `fake_probability`, the **Top-5 suspicious sampled frame indices** ranked by `attention_weights`, and the full 32-frame attention vector.
3. **Test-Time Augmentation (`--tta`):** Averages logits from the original clip and its horizontally flipped counterpart (`torch.flip(clips, dims=[-1])`).

---

## 7. Environment, Storage & Current Project State

### Software Environment
* **OS / Python:** Windows with `C:\Python313\python.exe` in `.venv` (PyTorch CUDA builds require Python `<= 3.13`).
* **Core packages ([requirements.txt](file:///c:/Coding/Final_Year_Project_v2/requirements.txt)):** `torch>=2.0.0` (`+cu124`), `torchvision>=0.15.0`, `opencv-python>=4.8.0`, `facenet-pytorch>=2.5.3`, `Pillow>=10.0.0`, `numpy>=1.24.0`, `scikit-learn>=1.3.0`, `tqdm>=4.66.0`.

### Disk Footprint

| Asset | Current 1,000-Video `c23` Subset | Full 5,000-Video `c23` Paper Set |
| :--- | :---: | :---: |
| `.venv/` (PyTorch CUDA + dependencies) | `4.69 GiB` | `4.69 GiB` |
| `data/raw/` (`.mp4` videos) | `1.66 GiB` (1,000 videos) | `~8.5–10 GiB` (5,000 videos) |
| `data/clips/` (`.npy` clips, ~`4.59 MiB`/clip) | `~4.49 GiB` (1,000 clips) | `~22.43 GiB` (5,000 clips) |
| `checkpoints/` (`hst_dfd_best.pt` ~78 MiB + `hst_dfd_last.pt` ~213 MiB) | `~0.3 GiB` | `~0.3 GiB` |
| **Total (keeping raw + clips + `.venv`)** | **~11.1 GiB** | **~36–37 GiB** |

### Current Workspace Dataset & Training Snapshot
* **Dataset downloaded & preprocessed:** `1,000` `c23` videos (`200` each of `original`, `Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`), split into **720 train / 140 val / 140 test** clips (`20%` real / `80%` fake class ratio).
* **RTX 2050 (4 GB) runtime profile:** Uses ~`3,949 / 4,096 MiB` VRAM under `--laptop-4gb`, running at ~`11–15 min/epoch` (reaching ~`86.4 °C` under sustained 100% load without cooldown/elevation).
* **Training progress logged in `checkpoints/training_history.csv`:**
  * Completed `Phase1-Spatial` Epochs `1–10` (best `val_loss = 0.358016` at Epoch 9).
  * Completed `Phase2-Joint` Epochs `1–14` so far (best overall `val_loss = 0.335670` at `Phase2-Joint` Epoch 5).
  * *Engineering note on current small-subset metrics:* Because the FF++ subset has an `80%` fake / `20%` real split and `focal_alpha = 0.75` further weights positive (`fake`) examples, validation predictions currently skew toward predicting `FAKE` (`recall = 1.00`, `accuracy = 0.80`, `auc_roc ≈ 0.53–0.56`). Evaluating on `test_manifest.csv` once Phase 2 & 3 finish—and optionally tuning `focal_alpha` or class weighting—will clarify real-vs-fake separation on the 1,000-video subset.
