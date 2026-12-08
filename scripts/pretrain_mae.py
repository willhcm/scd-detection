#!/usr/bin/env python
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "code"))

from pretraining.MAE import ConvNeXtV2FCMAE
from scripts.pretrain import save_norm_stats
from scripts.pretrain_data import build_pretraining_loaders


def train_epoch(
    model,
    dataloader,
    optimizer,
    scaler,
    device,
    amp_enabled,
    progress=False,
    progress_desc="Training"):

    model.train()
    total_loss = 0.0
    batches = 0

    batch_iterator = (
        tqdm(dataloader, desc=progress_desc, leave=False)
        if progress
        else dataloader
    )
    for images, _ in batch_iterator:
        images = images.to(device, non_blocking=device.type == "cuda")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda" if amp_enabled else "cpu",
            enabled=amp_enabled,
        ):
            loss = model(images)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        batches += 1

    if batches == 0:
        raise RuntimeError("Training dataloader is empty")
    return total_loss / batches


@torch.inference_mode()
def validate(
    model,
    dataloader,
    device,
    amp_enabled,
    progress=False,
    progress_desc="Validation",
):
    model.eval()
    total_loss = 0.0
    batches = 0

    batch_iterator = (
        tqdm(dataloader, desc=progress_desc, leave=False)
        if progress
        else dataloader
    )
    for images, _ in batch_iterator:
        images = images.to(device, non_blocking=device.type == "cuda")
        with torch.autocast(
            device_type="cuda" if amp_enabled else "cpu",
            enabled=amp_enabled,
        ):
            loss = model(images)
        total_loss += loss.item()
        batches += 1

    if batches == 0:
        raise RuntimeError("Validation dataloader is empty")
    return total_loss / batches


def main():
    parser = argparse.ArgumentParser(
        description="Dense ConvNeXt V2 Tiny FCMAE pretraining on DEM tiles.")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--output", type=str, default="results/pretraining/convnextv2_tiny_fcmae_encoder.pt")
    parser.add_argument("--sample", action="store_true", help="Balance prepared tiles by region and resolution.")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--crop", type=int, default=512)
    parser.add_argument("--patch_size", type=int, choices=(32,), default=32)
    parser.add_argument("--mask_ratio", type=float, default=0.75)
    parser.add_argument("--decoder_embed_dim", type=int, default=512)
    parser.add_argument("--decoder_depth", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--scale_min", type=float, default=1.0)
    parser.add_argument("--scale_max", type=float, default=6.0)
    parser.add_argument("--max_nodata", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_augment", action="store_true")
    parser.add_argument("--device",type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no_norm_pix_loss", action="store_true", help="Disable per-patch target normalization.")

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    output = REPO_ROOT / args.output
    train_loader, val_loader, norm_stats = build_pretraining_loaders(args, output)

    device = torch.device(args.device)
    amp_enabled = device.type == "cuda"

    model = ConvNeXtV2FCMAE(
        patch_size=args.patch_size,
        mask_ratio=args.mask_ratio,
        decoder_embed_dim=args.decoder_embed_dim,
        decoder_depth=args.decoder_depth,
        norm_pix_loss=not args.no_norm_pix_loss,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95))
    
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=args.warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs - args.warmup_epochs, eta_min=1e-6)

    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[args.warmup_epochs])
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_encoder_state = None
    for epoch in range(args.epochs):
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            amp_enabled,
        )
        val_loss = validate(model, val_loader, device, amp_enabled)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(
            f"Epoch {epoch + 1}/{args.epochs} - "
            f"train loss: {train_loss:.4f} - val loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_encoder_state = {
                key: value.detach().cpu().clone()
                for key, value in model.encoder.state_dict().items()
            }

        if (epoch + 1) % 50 == 0:
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "train_losses": train_losses,
                    "val_losses": val_losses,
                },
                output.with_suffix(f"_checkpoint.pt"),
            )
            print(f"Saved checkpoint to {output.with_suffix(f'_checkpoint.pt')}")

        scheduler.step()

    encoder_output = output.with_suffix(".pt")
    encoder_output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_encoder_state, encoder_output)
    stats_output = encoder_output.with_name(
        encoder_output.stem + "_norm_stats.json"
    )
    save_norm_stats(stats_output, norm_stats)
    metrics_output = encoder_output.with_name(
        encoder_output.stem + "_metrics.npz"
    )
    np.savez_compressed(
        metrics_output,
        train_losses=np.asarray(train_losses, dtype=np.float32),
        val_losses=np.asarray(val_losses, dtype=np.float32),
        best_epoch=np.asarray(best_epoch, dtype=np.int32),
        best_val_loss=np.asarray(best_val_loss, dtype=np.float32),
    )
    print(f"Saved ConvNeXt V2 encoder to {encoder_output}")
    print(f"Saved normalization statistics to {stats_output}")
    print(f"Saved FCMAE metrics to {metrics_output}")


if __name__ == "__main__":
    main()
