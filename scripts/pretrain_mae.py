#!/usr/bin/env python
import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import rasterio
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "code"))

from loaders.DatasetTools import DatasetWrapper
from pretraining.MAE import ConvNeXtV2FCMAE
from pretraining.Pretrainer import DEMPretrainDataset, collate_images
from scripts.pretrain import (
    compute_norm_stats,
    find_rasters,
    load_norm_stats,
    save_norm_stats,
    split_rasters_to_vrts,
)


def train_epoch(model, dataloader, optimizer, scaler, device, amp_enabled):
    model.train()
    total_loss = 0.0
    batches = 0

    for images, _ in dataloader:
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
def validate(model, dataloader, device, amp_enabled):
    model.eval()
    total_loss = 0.0
    batches = 0

    for images, _ in dataloader:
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
        description="Dense ConvNeXt V2 Tiny FCMAE pretraining on DEM rasters."
    )
    parser.add_argument("--raster_root", type=str)
    parser.add_argument("--raster_paths", nargs="+", type=str)
    parser.add_argument("--labeled_root", type=str)
    parser.add_argument("--norm_stats", type=str)
    parser.add_argument(
        "--output",
        type=str,
        default="results/pretraining/convnextv2_tiny_fcmae_encoder.pt",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--length", type=int, default=20000)
    parser.add_argument("--val_length", type=int, default=None)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--crop", type=int, default=512)
    parser.add_argument("--patch_size", type=int, choices=(32,), default=32)
    parser.add_argument("--mask_ratio", type=float, default=0.6)
    parser.add_argument("--decoder_embed_dim", type=int, default=512)
    parser.add_argument("--decoder_depth", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--scale_min", type=float, default=1.0)
    parser.add_argument("--scale_max", type=float, default=6.0)
    parser.add_argument("--max_nodata", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_augment", action="store_true")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--no_norm_pix_loss",
        action="store_true",
        help="Disable per-patch target normalization.",
    )
    args = parser.parse_args()

    if bool(args.raster_root) == bool(args.raster_paths):
        parser.error("Provide exactly one of --raster_root or --raster_paths")
    if not 0.0 < args.val_split < 1.0:
        parser.error("--val_split must be greater than 0 and less than 1")
    if args.epochs < 1 or args.batch_size < 1 or args.length < 1:
        parser.error("--epochs, --batch_size, and --length must be positive")
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    if args.crop < 2 * args.patch_size or args.crop % args.patch_size:
        parser.error(
            f"--crop must be a multiple of {args.patch_size} and at least "
            f"{2 * args.patch_size}"
        )
    if args.patience < 1:
        parser.error("--patience must be positive")
    if not 0.0 < args.scale_min <= args.scale_max:
        parser.error("Scale bounds must satisfy 0 < --scale_min <= --scale_max")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    raster_paths = (
        find_rasters(args.raster_root)
        if args.raster_root
        else [str(Path(path).resolve()) for path in args.raster_paths]
    )
    val_length = (
        math.ceil(args.length * args.val_split)
        if args.val_length is None
        else args.val_length
    )
    if val_length <= 0:
        parser.error("--val_length must be greater than zero")

    output = REPO_ROOT / args.output
    vrt_dir = output.with_name(f"{output.stem}_split_vrts")
    train_paths, val_paths = split_rasters_to_vrts(
        raster_paths,
        args.val_split,
        vrt_dir,
    )

    if args.norm_stats:
        norm_stats = load_norm_stats(args.norm_stats)
    elif args.labeled_root:
        labeled_wrapper = DatasetWrapper(args.labeled_root)
        labeled_wrapper.generate_dataset()
        norm_stats = labeled_wrapper.normalization_stats
    else:
        resolutions = []
        for path in train_paths:
            with rasterio.open(path) as src:
                resolutions.append(abs(src.transform.a))
        norm_stats = compute_norm_stats(
            train_paths,
            max_res=max(resolutions) * args.scale_max,
            crop=args.crop,
            seed=args.seed,
        )

    train_dataset = DEMPretrainDataset(
        raster_paths=train_paths,
        norm_stats=norm_stats,
        crop=args.crop,
        length=args.length,
        scale_range=(args.scale_min, args.scale_max),
        max_nodata=args.max_nodata,
        augment=not args.no_augment,
    )
    val_dataset = DEMPretrainDataset(
        raster_paths=val_paths,
        norm_stats=norm_stats,
        crop=args.crop,
        length=val_length,
        scale_range=(args.scale_min, args.scale_max),
        max_nodata=args.max_nodata,
        augment=False,
    )
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "collate_fn": collate_images,
        "pin_memory": args.device.startswith("cuda"),
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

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
        betas=(0.9, 0.95),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_encoder_state = None
    bad_epochs = 0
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
            bad_epochs = 0
        else:
            bad_epochs += 1

        scheduler.step()
        if bad_epochs >= args.patience:
            print(f"Early stopping after {epoch + 1} epochs")
            break

    if best_encoder_state is None:
        raise RuntimeError("FCMAE training did not produce a best encoder state")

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
