import math
import sys
from pathlib import Path

import rasterio
import torch
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "code"))

from loaders.DatasetTools import DatasetWrapper
from pretraining.Pretrainer import (
    DEMPretrainDataset,
    build_weighted_sampler,
    compute_pretrain_norm_stats,
    prepared_tile_paths,
    collate_images,
)
from scripts.pretrain import (
    compute_norm_stats,
    find_rasters,
    load_norm_stats,
    split_rasters_to_vrts,
)


def build_pretraining_loaders(args, output):
    prepared = args.prepared_root is not None
    sample = args.sample
    if prepared:
        train_paths = prepared_tile_paths(args.prepared_root, split="train")
        val_paths = prepared_tile_paths(args.prepared_root, split="val")
    else:
        raster_paths = (
            find_rasters(args.raster_root)
            if args.raster_root
            else [str(Path(path).resolve()) for path in args.raster_paths]
        )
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
    elif prepared:
        norm_stats = compute_pretrain_norm_stats(train_paths, seed=args.seed)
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

    if prepared:
        train_dataset = DEMPretrainDataset(
            root=args.prepared_root,
            norm_stats=norm_stats,
            augment=not args.no_augment,
            split="train",
            sample=sample
        )
        val_dataset = DEMPretrainDataset(
            root=args.prepared_root,
            norm_stats=norm_stats,
            augment=False,
            split="val",
            sample=sample
        )

        if sample:
            train_sampler = build_weighted_sampler(
                train_dataset,
                num_samples=args.length,
            )
        else:
            train_sampler = None
        if args.val_length is not None:
            if args.val_length < 1:
                raise ValueError("--val_length must be greater than zero")
            count = min(args.val_length, len(val_dataset))
            generator = torch.Generator().manual_seed(args.seed)
            indices = torch.randperm(len(val_dataset), generator=generator)[:count]
            val_dataset = Subset(val_dataset, indices.tolist())
    else:
        val_length = (
            math.ceil(args.length * args.val_split)
            if args.val_length is None
            else args.val_length
        )
        if val_length <= 0:
            raise ValueError("--val_length must be greater than zero")
        train_dataset = DEMPretrainDataset(
            raster_paths=train_paths,
            norm_stats=norm_stats,
            crop=args.crop,
            length=args.length,
            scale_range=(args.scale_min, args.scale_max),
            max_nodata=args.max_nodata,
            sample=False,
            augment=not args.no_augment,
        )
        val_dataset = DEMPretrainDataset(
            raster_paths=val_paths,
            norm_stats=norm_stats,
            crop=args.crop,
            length=val_length,
            scale_range=(args.scale_min, args.scale_max),
            max_nodata=args.max_nodata,
            sample=False,
            augment=False,
        )
        train_sampler = None

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "collate_fn": collate_images,
        "pin_memory": args.device.startswith("cuda"),
        "persistent_workers": args.workers > 0,
    }
    if train_sampler is not None:
        train_loader = DataLoader(
            train_dataset,
            sampler=train_sampler,
            **loader_options,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            shuffle=True,
            **loader_options,
        )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_options,
    )
    return train_loader, val_loader, norm_stats
