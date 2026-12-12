# HST-DFD: Hybrid Spatio-Temporal Deepfake Video Detection

PyTorch implementation of the **HST-DFD** architecture described in `IEEE_Conference_Template__1_/conference_285.tex`.

## Environment Setup (Windows + NVIDIA RTX 2050 4 GB)

PyTorch CUDA builds require Python <= 3.13 (`C:\Python313\python.exe` is available on this machine). Create a virtual environment and install dependencies:

```powershell
uv venv .venv --python C:\Python313\python.exe
.\.venv\Scripts\Activate.ps1
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt
```

## 1. Preprocess FaceForensics++ Videos (MTCNN + 32 Uniform Frames)

Run the FaceForensics++ batch preprocessor (resumable, splits by target video ID `72% / 14% / 14%` with zero leakage):

```powershell
.\.venv\Scripts\python.exe prepare_ffpp.py --raw-root data/raw --compression c23
```

Or preprocess a single custom real/fake pair with `preprocess.py`:

```powershell
python preprocess.py `
  --real-dir data/raw/real `
  --fake-dir data/raw/Deepfakes `
  --manipulation Deepfakes `
  --out-dir data/clips `
  --manifest data/train_manifest.csv
```

## 2. Train (3-Phase Schedule, Resumable)

**On this laptop (RTX 2050 4 GB VRAM):**

```powershell
.\.venv\Scripts\python.exe train.py `
  --train-manifest data/train_manifest.csv `
  --val-manifest data/val_manifest.csv `
  --laptop-4gb `
  --resume
```

- `--laptop-4gb` preserves the paper's effective batch size of `32` using `batch_size=2`, `grad_accum_steps=16`, `FP16` mixed precision, EfficientNet-B4 gradient checkpointing, and `LayerNorm` in the fusion head (so small `batch_size=2` micro-batches remain stable).
- Training uses **50/50 real-vs-fake balanced batch sampling**, differential head learning rates (`5x` backbone LR), and selects the best checkpoint by **`auc_roc`** (`--monitor val_loss` is also available).
- `--resume` automatically picks up from `checkpoints/hst_dfd_last.pt` (saving progress every 5 optimizer steps, after every epoch, and immediately on `Ctrl+C`).
- Optional thermal/resource controls:
  - `--max-epochs 2` stops cleanly after 2 epochs so you can train in shorter sessions.
  - `--cooldown-seconds 30` pauses 30 seconds between epochs to let the GPU cool down.
  - `--init-from checkpoints/hst_dfd_best.pt` warm-starts weights from an earlier best checkpoint if `hst_dfd_last.pt` does not exist yet.
  - `--output-dir checkpoints_v2` keeps a separate checkpoint directory when starting a fresh run.
- Per-epoch metrics are appended to `checkpoints/training_history.csv`.

**Paper default (10+ GB VRAM, e.g. RTX 3080):**

```powershell
python train.py `
  --train-manifest data/train_manifest.csv `
  --val-manifest data/val_manifest.csv `
  --batch-size 16 `
  --grad-accum 2
```

## 3. Evaluate & Run Forensic Inference

```powershell
python eval.py --checkpoint checkpoints/hst_dfd_best.pt --manifest data/test_manifest.csv --tta
python eval.py --checkpoint checkpoints/hst_dfd_best.pt --video path/to/sample.mp4 --tta
```
