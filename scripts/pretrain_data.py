import math
import sys
from pathlib import Path

import rasterio
import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "code"))

from pretraining.Pretrainer import (
    DEMPretrainDataset,
    build_weighted_sampler,
    compute_pretrain_norm_stats,
    prepared_tile_paths,
    collate_images,
)


def build_pretraining_loaders(args, output):

    sample = args.sample

    train_paths = prepared_tile_paths(args.root, split="train")
    val_paths = prepared_tile_paths(args.root, split="val")

    norm_stats = compute_pretrain_norm_stats(train_paths, seed=args.seed)

    train_dataset = DEMPretrainDataset(paths=train_paths, norm_stats=norm_stats, augment=not args.no_augment)
    val_dataset = DEMPretrainDataset(paths=val_paths, norm_stats=norm_stats, augment=False)
    
    train_sampler = (build_weighted_sampler(train_dataset, num_samples=len(train_dataset)) if sample else None)

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "collate_fn": collate_images,
        "pin_memory": args.device.startswith("cuda"),
        "persistent_workers": args.workers > 0,
    }
    train_loader_options = (
        {"sampler": train_sampler}
        if train_sampler is not None
        else {"shuffle": True}
    )
    train_loader = DataLoader(train_dataset, prefetch_factor=4, **train_loader_options, **loader_options,)
    val_loader = DataLoader(
        val_dataset,
        prefetch_factor=4,
        shuffle=False,
        **loader_options
    )
    return train_loader, val_loader, norm_stats
