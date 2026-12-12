"""Three-phase training script for HST-DFD matching Section IV-A of the paper.

Supports automatic progress saving (after optimizer steps, epochs, and Ctrl+C),
resuming from the exact phase/epoch/batch, and laptop thermal/resource controls.
"""

import argparse
import csv
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from hst_dfd import CompositeDeepfakeLoss, HSTDFD, HSTDFDConfig
from hst_dfd.dataset import PreprocessedClipDataset
from hst_dfd.metrics import compute_metrics

PHASES: Tuple[Tuple[str, str, bool, bool], ...] = (
    # (phase_name, lr_attr, freeze_temporal, tta_val)
    ("Phase1-Spatial", "lr", True, False),
    ("Phase2-Joint", "lr", False, False),
    ("Phase3-Finetune", "finetune_lr", False, True),
)


def atomic_torch_save(payload: Dict[str, Any], target_path: Path) -> None:
    """Write checkpoint to a temporary file then atomically replace target_path."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def append_history_row(
    history_path: Path,
    phase_name: str,
    epoch: int,
    train_loss: float,
    val_loss: float,
    metrics: Dict[str, float],
    lr: float,
) -> None:
    """Append per-epoch training and validation metrics to CSV for tracking and plotting."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = history_path.exists()
    fieldnames = [
        "timestamp",
        "phase",
        "epoch",
        "lr",
        "train_loss",
        "val_loss",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auc_roc",
        "eer",
    ]
    with open(history_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "phase": phase_name,
                "epoch": epoch,
                "lr": f"{lr:.8g}",
                "train_loss": f"{train_loss:.6f}",
                "val_loss": f"{val_loss:.6f}",
                "accuracy": f"{metrics['accuracy']:.6f}",
                "precision": f"{metrics['precision']:.6f}",
                "recall": f"{metrics['recall']:.6f}",
                "f1": f"{metrics['f1']:.6f}",
                "auc_roc": f"{metrics['auc_roc']:.6f}",
                "eer": f"{metrics['eer']:.6f}",
            }
        )


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
) -> LambdaLR:
    """Linear warmup for warmup_epochs followed by cosine annealing."""

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return LambdaLR(optimizer, lr_lambda)


def _cycle_shuffled(indices: List[int], count: int, g: torch.Generator) -> List[int]:
    """Deterministically sample `count` indices by cycling full shuffled passes."""
    out: List[int] = []
    while len(out) < count:
        order = torch.randperm(len(indices), generator=g).tolist()
        out.extend(indices[i] for i in order)
    return out[:count]


def _rotating_slice(
    indices: List[int],
    count: int,
    seed: int,
    phase_idx: int,
    epoch: int,
) -> List[int]:
    """Visit all items in shuffled passes across consecutive epochs without overlap."""
    n = len(indices)
    start = ((epoch - 1) * count) % n
    pass_idx = ((epoch - 1) * count) // n
    out: List[int] = []
    cursor = start
    cur_pass = pass_idx
    while len(out) < count:
        g_pass = torch.Generator()
        g_pass.manual_seed(seed + phase_idx * 10000 + cur_pass)
        shuffled = [indices[i] for i in torch.randperm(n, generator=g_pass).tolist()]
        take = min(count - len(out), n - cursor)
        out.extend(shuffled[cursor : cursor + take])
        cursor = 0
        cur_pass += 1
    return out


def build_epoch_loader(
    train_ds: PreprocessedClipDataset,
    cfg: HSTDFDConfig,
    device: torch.device,
    seed: int,
    phase_idx: int,
    epoch: int,
    start_batch: int = 0,
) -> Tuple[DataLoader, int]:
    """Build a deterministic (optionally 50/50 balanced) DataLoader supporting mid-epoch resume."""
    n_samples = len(train_ds)
    g = torch.Generator()
    g.manual_seed(seed + phase_idx * 10000 + epoch)

    real_indices = [i for i, s in enumerate(train_ds.samples) if int(s["label"]) == 0]
    fake_indices = [i for i, s in enumerate(train_ds.samples) if int(s["label"]) == 1]

    if cfg.balanced_sampling and real_indices and fake_indices:
        num_pairs = max(1, n_samples // 2)
        if len(real_indices) <= len(fake_indices):
            real_seq = _cycle_shuffled(real_indices, num_pairs, g)
            fake_seq = _rotating_slice(fake_indices, num_pairs, seed, phase_idx, epoch)
        else:
            fake_seq = _cycle_shuffled(fake_indices, num_pairs, g)
            real_seq = _rotating_slice(real_indices, num_pairs, seed, phase_idx, epoch)

        perm = []
        for r_idx, f_idx in zip(real_seq, fake_seq):
            perm.append(r_idx)
            perm.append(f_idx)
    else:
        perm = torch.randperm(n_samples, generator=g).tolist()

    drop_last = len(perm) > cfg.batch_size
    if drop_last:
        usable = (len(perm) // cfg.batch_size) * cfg.batch_size
        perm = perm[:usable]

    total_batches = max(1, math.ceil(len(perm) / cfg.batch_size))
    start_sample = start_batch * cfg.batch_size
    rem_perm = [] if start_sample >= len(perm) else perm[start_sample:]

    subset = Subset(train_ds, rem_perm)
    loader = DataLoader(
        subset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    return loader, total_batches


@torch.no_grad()
def evaluate_epoch(
    model: HSTDFD,
    loader: DataLoader,
    criterion: CompositeDeepfakeLoss,
    device: torch.device,
    use_amp: bool,
    tta_hflip: bool = False,
) -> Tuple[float, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    all_targets, all_probs = [], []

    for clips, labels, _ in loader:
        clips = clips.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out = model(clips)
            logits = out["logits"]
            if tta_hflip:
                flipped = torch.flip(clips, dims=[-1])
                logits = 0.5 * (logits + model(flipped)["logits"])
            loss = criterion(logits, labels)

        total_loss += float(loss.item()) * clips.size(0)
        all_probs.append(torch.sigmoid(logits).squeeze(-1).cpu().numpy())
        all_targets.append(labels.cpu().numpy())

    avg_loss = total_loss / max(1, len(loader.dataset))
    metrics = compute_metrics(np.concatenate(all_targets), np.concatenate(all_probs))
    return avg_loss, metrics


def save_resume_state(
    resume_path: Path,
    model: HSTDFD,
    cfg: HSTDFDConfig,
    phase_idx: int,
    epoch: int,
    batch_idx: int,
    best_val_loss: float,
    patience_counter: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[LambdaLR] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    running_loss: float = 0.0,
    samples_seen: int = 0,
    training_complete: bool = False,
) -> None:
    """Persist full training state atomically so training can resume at exact batch/epoch."""
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "config": cfg,
        "phase_idx": phase_idx,
        "epoch": epoch,
        "batch_idx": batch_idx,
        "best_val_loss": best_val_loss,
        "patience_counter": patience_counter,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "running_loss": running_loss,
        "samples_seen": samples_seen,
        "training_complete": training_complete,
    }
    atomic_torch_save(payload, resume_path)


def train_one_epoch(
    model: HSTDFD,
    loader: DataLoader,
    total_batches: int,
    start_batch: int,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scheduler: LambdaLR,
    criterion: CompositeDeepfakeLoss,
    device: torch.device,
    cfg: HSTDFDConfig,
    phase_idx: int,
    phase_name: str,
    epoch: int,
    best_val_loss: float,
    patience_counter: int,
    resume_path: Path,
    save_every_steps: int,
    initial_running_loss: float = 0.0,
    initial_samples_seen: int = 0,
) -> Tuple[float, int, bool]:
    """Train one epoch (optionally resuming mid-epoch). Returns (raw_loss, samples_seen, interrupted)."""
    model.train()
    optimizer.zero_grad(set_to_none=True)

    running_loss = initial_running_loss
    samples_seen = initial_samples_seen
    last_saved_batch = start_batch
    last_saved_loss = initial_running_loss
    last_saved_samples = initial_samples_seen
    optim_steps_done = 0

    pbar = tqdm(
        loader,
        desc=f"{phase_name} E{epoch}",
        initial=start_batch,
        total=total_batches,
        leave=False,
    )

    try:
        for local_step, (clips, labels, _) in enumerate(pbar):
            global_step = start_batch + local_step
            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=cfg.use_amp):
                out = model(clips)
                loss = criterion(out["logits"], labels) / cfg.grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * cfg.grad_accum_steps * clips.size(0)
            samples_seen += clips.size(0)

            is_accum_boundary = (
                ((global_step + 1) % cfg.grad_accum_steps == 0)
                or ((global_step + 1) == total_batches)
            )
            if is_accum_boundary:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

                last_saved_batch = global_step + 1
                last_saved_loss = running_loss
                last_saved_samples = samples_seen
                optim_steps_done += 1

                if save_every_steps > 0 and (optim_steps_done % save_every_steps == 0) and last_saved_batch < total_batches:
                    save_resume_state(
                        resume_path=resume_path,
                        model=model,
                        cfg=cfg,
                        phase_idx=phase_idx,
                        epoch=epoch,
                        batch_idx=last_saved_batch,
                        best_val_loss=best_val_loss,
                        patience_counter=patience_counter,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        running_loss=last_saved_loss,
                        samples_seen=last_saved_samples,
                    )
                    pbar.set_postfix(saved_batch=last_saved_batch)
    except KeyboardInterrupt:
        optimizer.zero_grad(set_to_none=True)
        save_resume_state(
            resume_path=resume_path,
            model=model,
            cfg=cfg,
            phase_idx=phase_idx,
            epoch=epoch,
            batch_idx=last_saved_batch,
            best_val_loss=best_val_loss,
            patience_counter=patience_counter,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            running_loss=last_saved_loss,
            samples_seen=last_saved_samples,
        )
        print(
            f"\n[PAUSED] Saved progress at {phase_name} Epoch {epoch}, "
            f"batch {last_saved_batch}/{total_batches} -> {resume_path}"
        )
        return 0.0, 0, True

    return running_loss, samples_seen, False


def get_phase_epochs(cfg: HSTDFDConfig, phase_idx: int) -> int:
    if phase_idx == 0:
        return cfg.phase1_epochs
    if phase_idx == 1:
        return cfg.phase2_epochs
    return cfg.phase3_epochs


def initial_best_score(monitor_metric: str) -> float:
    return -float("inf") if monitor_metric == "auc_roc" else float("inf")


def evaluate_monitor(
    monitor_metric: str,
    val_loss: float,
    val_metrics: Dict[str, float],
    best_score: float,
) -> Tuple[bool, float]:
    """Return (improved, current_score) for the configured monitor metric."""
    if monitor_metric == "auc_roc":
        score = float(val_metrics.get("auc_roc", float("nan")))
        if math.isnan(score):
            return False, score
        return score > best_score, score
    return val_loss < best_score, val_loss


def build_optimizer(model: HSTDFD, base_lr: float, cfg: HSTDFDConfig) -> AdamW:
    """Use base_lr for pretrained backbone and boosted lr for newly initialized heads."""
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("spatial.features.")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("spatial.features.")]
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": base_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": base_lr * cfg.head_lr_mult})
    return AdamW(param_groups, weight_decay=cfg.weight_decay, betas=cfg.betas)


def run_phase(
    phase_idx: int,
    phase_name: str,
    epochs: int,
    lr: float,
    tta_val: bool,
    model: HSTDFD,
    train_ds: PreprocessedClipDataset,
    val_loader: DataLoader,
    criterion: CompositeDeepfakeLoss,
    device: torch.device,
    cfg: HSTDFDConfig,
    best_ckpt_path: Path,
    resume_path: Path,
    history_path: Path,
    best_score: float,
    seed: int,
    save_every_steps: int,
    cooldown_seconds: int,
    epochs_ran_this_session: int,
    max_epochs_per_run: Optional[int],
    start_epoch: int = 1,
    start_batch: int = 0,
    patience_counter: int = 0,
    initial_running_loss: float = 0.0,
    initial_samples_seen: int = 0,
    resume_optimizer_state: Optional[Dict[str, Any]] = None,
    resume_scheduler_state: Optional[Dict[str, Any]] = None,
    resume_scaler_state: Optional[Dict[str, Any]] = None,
) -> Tuple[float, int, bool]:
    """Run one training phase. Returns (best_score, epochs_ran_this_session, should_stop)."""
    optimizer = build_optimizer(model, lr, cfg)
    scheduler = build_warmup_cosine_scheduler(optimizer, min(cfg.warmup_epochs, epochs), epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.use_amp)

    if resume_optimizer_state is not None:
        optimizer.load_state_dict(resume_optimizer_state)
    if resume_scheduler_state is not None:
        scheduler.load_state_dict(resume_scheduler_state)
    if resume_scaler_state is not None:
        scaler.load_state_dict(resume_scaler_state)

    for epoch in range(start_epoch, epochs + 1):
        epoch_start_batch = start_batch if epoch == start_epoch else 0
        epoch_init_loss = initial_running_loss if epoch == start_epoch else 0.0
        epoch_init_samples = initial_samples_seen if epoch == start_epoch else 0

        train_loader, total_batches = build_epoch_loader(
            train_ds=train_ds,
            cfg=cfg,
            device=device,
            seed=seed,
            phase_idx=phase_idx,
            epoch=epoch,
            start_batch=epoch_start_batch,
        )

        raw_loss, samples_seen, interrupted = train_one_epoch(
            model=model,
            loader=train_loader,
            total_batches=total_batches,
            start_batch=epoch_start_batch,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            criterion=criterion,
            device=device,
            cfg=cfg,
            phase_idx=phase_idx,
            phase_name=phase_name,
            epoch=epoch,
            best_val_loss=best_score,
            patience_counter=patience_counter,
            resume_path=resume_path,
            save_every_steps=save_every_steps,
            initial_running_loss=epoch_init_loss,
            initial_samples_seen=epoch_init_samples,
        )
        if interrupted:
            return best_score, epochs_ran_this_session, True

        train_loss = raw_loss / max(1, samples_seen)
        current_lr = optimizer.param_groups[0]["lr"]

        try:
            val_loss, val_metrics = evaluate_epoch(
                model, val_loader, criterion, device, cfg.use_amp, tta_hflip=tta_val
            )
        except KeyboardInterrupt:
            # Epoch training finished, but validation was interrupted; save before validation/scheduler step
            save_resume_state(
                resume_path=resume_path,
                model=model,
                cfg=cfg,
                phase_idx=phase_idx,
                epoch=epoch,
                batch_idx=total_batches,
                best_val_loss=best_score,
                patience_counter=patience_counter,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                running_loss=raw_loss,
                samples_seen=samples_seen,
            )
            print(f"\n[PAUSED] Interrupted during validation of {phase_name} Epoch {epoch}. Saved -> {resume_path}")
            return best_score, epochs_ran_this_session, True

        scheduler.step()
        epochs_ran_this_session += 1
        print(
            f"[{phase_name}] Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"acc={val_metrics['accuracy']:.4f} auc={val_metrics['auc_roc']:.4f}"
        )
        append_history_row(history_path, phase_name, epoch, train_loss, val_loss, val_metrics, current_lr)

        improved, current_score = evaluate_monitor(cfg.monitor_metric, val_loss, val_metrics, best_score)
        if improved:
            best_score = current_score
            patience_counter = 0
            atomic_torch_save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "val_loss": val_loss,
                    "val_metrics": val_metrics,
                    "monitor_metric": cfg.monitor_metric,
                    "best_score": best_score,
                    "phase": phase_name,
                    "epoch": epoch,
                },
                best_ckpt_path,
            )
            print(
                f"  -> New best checkpoint saved to {best_ckpt_path} "
                f"({cfg.monitor_metric}={best_score:.4f}, val_loss={val_loss:.4f})"
            )
        else:
            patience_counter += 1

        early_stopped = patience_counter >= cfg.early_stopping_patience
        phase_done = (epoch >= epochs) or early_stopped

        if phase_done:
            next_phase_idx = phase_idx + 1
            save_resume_state(
                resume_path=resume_path,
                model=model,
                cfg=cfg,
                phase_idx=next_phase_idx,
                epoch=1,
                batch_idx=0,
                best_val_loss=best_score,
                patience_counter=0,
                optimizer=None,
                scheduler=None,
                scaler=None,
                training_complete=(next_phase_idx >= len(PHASES)),
            )
            if early_stopped:
                print(f"[{phase_name}] Early stopping triggered after {epoch} epochs.")
            if max_epochs_per_run is not None and epochs_ran_this_session >= max_epochs_per_run:
                print(f"[PAUSE] Reached --max-epochs={max_epochs_per_run}. Resume later with --resume.")
                return best_score, epochs_ran_this_session, True
            break
        else:
            save_resume_state(
                resume_path=resume_path,
                model=model,
                cfg=cfg,
                phase_idx=phase_idx,
                epoch=epoch + 1,
                batch_idx=0,
                best_val_loss=best_score,
                patience_counter=patience_counter,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
            )

        if max_epochs_per_run is not None and epochs_ran_this_session >= max_epochs_per_run:
            print(f"[PAUSE] Reached --max-epochs={max_epochs_per_run}. Resume later with --resume.")
            return best_score, epochs_ran_this_session, True

        if cooldown_seconds > 0:
            print(f"[COOLDOWN] Sleeping {cooldown_seconds}s to let GPU cool down...")
            try:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                time.sleep(cooldown_seconds)
            except KeyboardInterrupt:
                print(f"\n[PAUSED] Stopped during cooldown. Progress already saved -> {resume_path}")
                return best_score, epochs_ran_this_session, True

    return best_score, epochs_ran_this_session, False


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HST-DFD with resumable checkpointing.")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument(
        "--laptop-4gb",
        action="store_true",
        help="Use 4GB-VRAM-safe settings (batch_size=2, grad_accum=16, gradient_checkpointing=True).",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Auto-resume from <output-dir>/hst_dfd_last.pt if it exists (else start fresh).",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Explicit path to a resume checkpoint (overrides <output-dir>/hst_dfd_last.pt).",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Optional model weights checkpoint (e.g. hst_dfd_best.pt) to warm-start a fresh run.",
    )
    parser.add_argument(
        "--save-every-steps",
        type=int,
        default=5,
        help="Save mid-epoch resume checkpoint every N optimizer steps (0 disables mid-epoch auto-save; Ctrl+C still saves).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Stop cleanly after running N epochs in this session (useful for thermal/time budgeting).",
    )
    parser.add_argument(
        "--cooldown-seconds",
        type=int,
        default=0,
        help="Seconds to pause between epochs so the GPU can cool down.",
    )
    parser.add_argument(
        "--no-balanced-sampling",
        action="store_true",
        help="Disable 50/50 real-vs-fake balanced batch sampling during training.",
    )
    parser.add_argument(
        "--monitor",
        type=str,
        default="auc_roc",
        choices=["auc_roc", "val_loss"],
        help="Validation metric used for best-checkpoint selection and early stopping.",
    )
    parser.add_argument(
        "--head-lr-mult",
        type=float,
        default=5.0,
        help="Learning rate multiplier for non-backbone layers (projection, Bi-LSTM, fusion, classifier).",
    )
    args = parser.parse_args()

    use_balanced = not args.no_balanced_sampling
    eff_batch = 2 if args.laptop_4gb else args.batch_size
    cfg = HSTDFDConfig(
        num_frames=args.num_frames,
        batch_size=eff_batch,
        grad_accum_steps=16 if args.laptop_4gb else args.grad_accum,
        gradient_checkpointing=True if args.laptop_4gb else False,
        pretrained_backbone=not args.no_pretrained,
        num_workers=2 if args.laptop_4gb else 4,
        fusion_norm="layernorm" if (args.laptop_4gb or eff_batch <= 4) else "batchnorm",
        balanced_sampling=use_balanced,
        focal_alpha=0.5 if use_balanced else 0.25,
        head_lr_mult=args.head_lr_mult,
        monitor_metric=args.monitor,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.use_amp = cfg.use_amp and (device.type == "cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = args.output_dir / "hst_dfd_best.pt"
    resume_path = args.resume_from if args.resume_from is not None else (args.output_dir / "hst_dfd_last.pt")
    history_path = args.output_dir / "training_history.csv"

    train_ds = PreprocessedClipDataset(args.train_manifest, config=cfg, train=True)
    val_ds = PreprocessedClipDataset(args.val_manifest, config=cfg, train=False)

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = HSTDFD(cfg).to(device)
    criterion = CompositeDeepfakeLoss(
        bce_weight=cfg.bce_weight,
        focal_weight=cfg.focal_weight,
        focal_alpha=cfg.focal_alpha,
        focal_gamma=cfg.focal_gamma,
    )

    start_phase_idx = 0
    start_epoch = 1
    start_batch = 0
    best_score = initial_best_score(cfg.monitor_metric)
    patience_counter = 0
    initial_running_loss = 0.0
    initial_samples_seen = 0
    resume_opt_state = None
    resume_sched_state = None
    resume_scaler_state = None

    should_load_resume = (args.resume_from is not None) or (args.resume and resume_path.exists())
    if args.resume_from is not None and not resume_path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

    if should_load_resume:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if ckpt.get("training_complete", False):
            print(f"Training in {resume_path} is already complete (best {cfg.monitor_metric}={ckpt['best_val_loss']:.4f}).")
            sys.exit(0)

        ckpt_cfg: Optional[HSTDFDConfig] = ckpt.get("config")
        if ckpt_cfg is not None and ckpt.get("batch_idx", 0) > 0 and ckpt_cfg.batch_size != cfg.batch_size:
            raise ValueError(
                f"Cannot resume mid-epoch with different batch_size "
                f"(checkpoint={ckpt_cfg.batch_size}, current={cfg.batch_size})."
            )

        model.load_state_dict(ckpt["model_state_dict"])
        start_phase_idx = int(ckpt.get("phase_idx", 0))
        start_epoch = int(ckpt.get("epoch", 1))
        start_batch = int(ckpt.get("batch_idx", 0))
        best_score = float(ckpt.get("best_val_loss", initial_best_score(cfg.monitor_metric)))
        patience_counter = int(ckpt.get("patience_counter", 0))
        initial_running_loss = float(ckpt.get("running_loss", 0.0))
        initial_samples_seen = int(ckpt.get("samples_seen", 0))
        resume_opt_state = ckpt.get("optimizer_state_dict")
        resume_sched_state = ckpt.get("scheduler_state_dict")
        resume_scaler_state = ckpt.get("scaler_state_dict")

        phase_name = PHASES[start_phase_idx][0] if start_phase_idx < len(PHASES) else "Done"
        print(
            f"[RESUMED] Loaded {resume_path} -> {phase_name}, Epoch {start_epoch}, "
            f"batch {start_batch}, best_{cfg.monitor_metric}={best_score:.4f}"
        )
    elif args.init_from is not None:
        if not args.init_from.exists():
            raise FileNotFoundError(f"Init checkpoint not found: {args.init_from}")
        init_ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"])
        if cfg.monitor_metric == "auc_roc":
            init_auc = init_ckpt.get("val_metrics", {}).get("auc_roc")
            if init_auc is not None and not math.isnan(float(init_auc)):
                best_score = float(init_auc)
        elif "val_loss" in init_ckpt:
            best_score = float(init_ckpt["val_loss"])
        print(f"[INIT] Warm-started weights from {args.init_from} (best_{cfg.monitor_metric}={best_score:.4f})")
    elif args.resume:
        print(f"[INFO] --resume passed, but {resume_path} does not exist yet. Starting fresh.")

    epochs_ran_this_session = 0
    for phase_idx in range(start_phase_idx, len(PHASES)):
        phase_name, lr_attr, freeze_temporal, tta_val = PHASES[phase_idx]
        phase_epochs = get_phase_epochs(cfg, phase_idx)
        phase_lr = float(getattr(cfg, lr_attr))

        is_resumed_phase = (phase_idx == start_phase_idx)
        # Reload best Phase 2 weights before starting Phase 3 fine-tuning.
        if phase_idx == 2 and (not is_resumed_phase or (start_epoch == 1 and start_batch == 0)) and best_ckpt_path.exists():
            best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(best_ckpt["model_state_dict"])
            print(f"[Phase3-Finetune] Reloaded best weights from {best_ckpt_path} ({cfg.monitor_metric}={best_score:.4f})")

        model.set_temporal_frozen(freeze_temporal)

        best_score, epochs_ran_this_session, should_stop = run_phase(
            phase_idx=phase_idx,
            phase_name=phase_name,
            epochs=phase_epochs,
            lr=phase_lr,
            tta_val=tta_val,
            model=model,
            train_ds=train_ds,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            cfg=cfg,
            best_ckpt_path=best_ckpt_path,
            resume_path=resume_path,
            history_path=history_path,
            best_score=best_score,
            seed=args.seed,
            save_every_steps=args.save_every_steps,
            cooldown_seconds=args.cooldown_seconds,
            epochs_ran_this_session=epochs_ran_this_session,
            max_epochs_per_run=args.max_epochs,
            start_epoch=start_epoch if is_resumed_phase else 1,
            start_batch=start_batch if is_resumed_phase else 0,
            patience_counter=patience_counter if is_resumed_phase else 0,
            initial_running_loss=initial_running_loss if is_resumed_phase else 0.0,
            initial_samples_seen=initial_samples_seen if is_resumed_phase else 0,
            resume_optimizer_state=resume_opt_state if is_resumed_phase else None,
            resume_scheduler_state=resume_sched_state if is_resumed_phase else None,
            resume_scaler_state=resume_scaler_state if is_resumed_phase else None,
        )

        # Clear resume-only states once consumed by the starting phase
        resume_opt_state = None
        resume_sched_state = None
        resume_scaler_state = None

        if should_stop:
            return

    print(f"Training complete. Best checkpoint saved to {best_ckpt_path} ({cfg.monitor_metric}={best_score:.4f})")


if __name__ == "__main__":
    main()
