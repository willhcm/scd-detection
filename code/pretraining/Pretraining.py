"""Shared datasets, loaders, and training utilities for DEM pretraining."""

import json
import re
import sys
from pathlib import Path

# Resolve against this file so imports work regardless of the process cwd.
REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
sys.path.insert(0, str(CODE_DIR))

import torch
import random
import numpy as np
import rasterio
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from modelling.MaskRCNN import MaskRCNNDataset


def collate_images(batch):
    # the labelled dataset returns (image, target); pretraining only needs image + resolution
    images = torch.stack([img for img, _ in batch])
    res = torch.stack([t["resolution"] for _, t in batch])
    return images, res


LAYERS = ["DEM", "DEM_SLOPE", "RR", "LAPLACE"]
PAD = 48 # 4 * sigma (12) for gaussian smoothing of RR


def _prepared_tile_resolution(archive):
    resolution_key = "res" if "res" in archive else "resolution_m"
    return float(np.asarray(archive[resolution_key]).item())


def _prepared_tile_values(archive):
    image_key = "data" if "data" in archive else "image"
    image = np.asarray(archive[image_key], dtype=np.float32)
    return image, _prepared_tile_resolution(archive)


def prepared_tile_paths(root, split=None):
    root = Path(root)
    if split not in (None, "train", "val"):
        raise ValueError(f"Unsupported prepared-tile split: {split}")

    tile_dir = root if split is None else root / split
    if not tile_dir.is_dir():
        raise FileNotFoundError(
            f"Prepared tile directory does not exist: {tile_dir}"
        )

    paths = sorted(tile_dir.rglob("*.npz"))
    if not paths:
        raise ValueError(f"No prepared .npz tiles found under {tile_dir}")
    return paths


def compute_pretrain_norm_stats(
    tile_paths,
    samples=300,
    pixels_per_tile=4096,
    seed=42,
):
    if not tile_paths:
        raise ValueError("Cannot compute normalization statistics without tiles")
    if samples < 1 or pixels_per_tile < 1:
        raise ValueError("samples and pixels_per_tile must be positive")

    rng = np.random.default_rng(seed)
    selected_indices = rng.choice(
        len(tile_paths),
        size=min(samples, len(tile_paths)),
        replace=False,
    )
    channel_values = {name: [] for name in ("DEM", "SLOPE", "RR", "LAPLACE")}
    max_res = 0.0

    for path in tile_paths:
        with np.load(path, allow_pickle=False) as archive:
            resolution = _prepared_tile_resolution(archive)
        if not np.isfinite(resolution) or resolution <= 0:
            raise ValueError(f"Invalid tile resolution in {path}: {resolution}")
        max_res = max(max_res, resolution)

    for index in selected_indices:
        path = tile_paths[int(index)]
        with np.load(path, allow_pickle=False) as archive:
            image, _ = _prepared_tile_values(archive)
        if image.ndim != 3 or image.shape[0] != len(LAYERS):
            raise ValueError(
                f"Expected {len(LAYERS)} DEM bands in {path}, got {image.shape}"
            )

        dem = image[0]
        finite_dem = dem[np.isfinite(dem)]
        if not finite_dem.size:
            continue
        sampled = rng.choice(
            finite_dem,
            size=min(pixels_per_tile, finite_dem.size),
            replace=False,
        )
        channel_values["DEM"].append(sampled - np.median(finite_dem))

        for name, band in (
            ("SLOPE", np.power(np.maximum(image[1], 0), 0.25)),
            ("RR", image[2]),
            ("LAPLACE", image[3]),
        ):
            values = band[np.isfinite(band)]
            if values.size:
                sampled = rng.choice(
                    values,
                    size=min(pixels_per_tile, values.size),
                    replace=False,
                )
                channel_values[name].append(sampled)

    stats = {"max_res": max_res}
    for name, chunks in channel_values.items():
        if not chunks:
            raise ValueError(f"Could not collect finite samples for {name}")
        values = np.concatenate(chunks)
        median = float(np.median(values))
        q25, q75 = np.percentile(values, [25, 75])
        iqr = float(q75 - q25)
        if not np.isfinite(iqr) or iqr <= 0:
            raise ValueError(f"IQR is zero while computing {name} normalization")
        stats[name] = {"median": median, "iqr": iqr}
    return stats


_TILE_PATH_PATTERN = re.compile(
    r"^(?P<region>.+)_x(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    r"_res(?P<resolution>(?:\d+(?:\.\d*)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?)m_"
)


def _tile_sampling_metadata(path):
    match = _TILE_PATH_PATTERN.match(Path(path).stem)
    if match is None:
        raise ValueError(
            "Prepared tile filename must contain region, scale, and resolution "
            f"as '<region>_x<scale>_res<resolution>m_...': {path}"
        )
    return match.group("region"), round(float(match.group("resolution")), 6)


def build_weighted_sampler(dataset, num_samples=None):
    if not dataset.prepared_mode:
        raise ValueError("Weighted sampling is only available for prepared tiles")
    if not dataset.paths:
        raise ValueError("Cannot sample an empty prepared dataset")

    metadata = [_tile_sampling_metadata(path) for path in dataset.paths]
    region_counts = {}
    resolution_counts = {}
    for region, resolution in metadata:
        region_counts[region] = region_counts.get(region, 0) + 1
        resolution_counts[resolution] = resolution_counts.get(resolution, 0) + 1

    weights = [
        1.0 / (region_counts[region] * resolution_counts[resolution])
        for region, resolution in metadata
    ]
    return torch.utils.data.WeightedRandomSampler(
        weights,
        num_samples=len(weights) if num_samples is None else num_samples,
        replacement=True,
    )


class DEMPretrainDataset(MaskRCNNDataset):
    def __init__(
        self,
        paths,
        norm_stats=None,
        crop=512,
        length=20000,
        scale_range=(0.5, 2),
        max_nodata=0.05,
        augment=True):

        self.crop = crop
        self.length = length
        self.scale_range = scale_range
        self.max_nodata = max_nodata
        self.coordinate_stride = crop
        self._src = {}
        self.paths = paths

        if norm_stats is None:
            raise ValueError(
                "norm_stats are required for prepared-tile pretraining"
            )
        super().__init__(paths, norm_stats, augment=augment)

    def __len__(self):
        return len(self.paths)

    def sampler(self, num_samples=None):
        return build_weighted_sampler(self, num_samples=num_samples)

    def _open(self, path):
        if path not in self._src:
            self._src[path] = rasterio.open(path)
        return self._src[path]

    def _balanced_path_schedule(self):
        paths = list(self.all_coordinates)
        if self.length < len(paths):
            raise ValueError(
                "length must be at least the number of raster paths so each "
                "raster can be represented in every epoch"
            )
        per_path = self.length // len(paths)
        remainder = self.length % len(paths)
        path_schedule = [path for path in paths for _ in range(per_path)]
        path_schedule.extend(random.sample(paths, remainder))
        random.shuffle(path_schedule)
        return path_schedule
    
    def __getitem__(self, idx):
            
        path = self.paths[idx]
        with np.load(path, allow_pickle=False) as archive:
            image, res = _prepared_tile_values(archive)
        if image.ndim != 3 or image.shape[0] != len(LAYERS):
            raise ValueError(
                f"Expected {len(LAYERS)} DEM bands in {path}, got {image.shape}"
            )
        if not np.isfinite(res) or res <= 0:
            raise ValueError(f"Invalid resolution in {path}: {res}")
            
        li = {n: i for i, n in enumerate(LAYERS)}
        idxs = list(range(len(LAYERS)))

        if self.augment:
            dummy = np.zeros(image.shape[1:], np.float32)
            image, _, res = self._spatial_augment(image, dummy, res)

        image = self.handle_outliers(image, li, idxs)
        image = self._normalise(image, li, idxs)

        r = np.log1p(res) / np.log1p(self.norm_stats["max_res"])
        if self.augment:
            r = self._augment_resolution(r)
        return torch.from_numpy(image), {"resolution": torch.tensor([r], dtype=torch.float32)}


def build_pretraining_loaders(args):
    train_paths = prepared_tile_paths(args.root, split="train")
    val_paths = prepared_tile_paths(args.root, split="val")
    norm_stats = compute_pretrain_norm_stats(train_paths, seed=args.seed)

    train_dataset = DEMPretrainDataset(
        paths=train_paths,
        norm_stats=norm_stats,
        augment=not args.no_augment,
    )
    val_dataset = DEMPretrainDataset(
        paths=val_paths,
        norm_stats=norm_stats,
        augment=False,
    )
    train_sampler = (
        build_weighted_sampler(train_dataset, num_samples=len(train_dataset))
        if args.sample
        else None
    )

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "collate_fn": collate_images,
        "pin_memory": args.device.startswith("cuda"),
        "persistent_workers": args.workers > 0,
    }
    if args.workers > 0:
        loader_options["prefetch_factor"] = 4

    train_loader = DataLoader(
        train_dataset,
        **(
            {"sampler": train_sampler}
            if train_sampler is not None
            else {"shuffle": True}
        ),
        **loader_options,
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_options,
    )
    return train_loader, val_loader, norm_stats


def save_norm_stats(path, stats):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)


def train_epoch(
    model,
    dataloader,
    optimizer,
    scaler,
    device,
    amp_enabled,
    progress=False,
    progress_desc="Training",
    resolution_conditioned=False,
):
    model.train()
    total_loss = 0.0
    batches = 0

    batch_iterator = (
        tqdm(dataloader, desc=progress_desc, leave=False)
        if progress
        else dataloader
    )
    for images, resolution in batch_iterator:
        images = images.to(device, non_blocking=device.type == "cuda")
        resolution = resolution.to(
            device,
            non_blocking=device.type == "cuda",
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type="cuda" if amp_enabled else "cpu",
            enabled=amp_enabled,
        ):
            loss = (
                model(images, resolution)
                if resolution_conditioned
                else model(images)
            )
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
    resolution_conditioned=False,
):
    model.eval()
    total_loss = 0.0
    batches = 0

    batch_iterator = (
        tqdm(dataloader, desc=progress_desc, leave=False)
        if progress
        else dataloader
    )
    for images, resolution in batch_iterator:
        images = images.to(device, non_blocking=device.type == "cuda")
        resolution = resolution.to(
            device,
            non_blocking=device.type == "cuda",
        )
        with torch.autocast(
            device_type="cuda" if amp_enabled else "cpu",
            enabled=amp_enabled,
        ):
            loss = (
                model(images, resolution)
                if resolution_conditioned
                else model(images)
            )
        total_loss += loss.item()
        batches += 1

    if batches == 0:
        raise RuntimeError("Validation dataloader is empty")
    return total_loss / batches


def run_pretraining(
    model,
    args,
    model_name,
    encoder_name,
    resolution_conditioned=False,
    progress=False,
    require_best_state=False,
):
    output = REPO_ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, norm_stats = build_pretraining_loaders(args)

    device = torch.device(args.device)
    amp_enabled = device.type == "cuda"
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.01,
        total_iters=args.warmup_epochs,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs - args.warmup_epochs,
        eta_min=1e-6,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        [warmup, cosine],
        milestones=[args.warmup_epochs],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_encoder_state = None
    start_epoch = 0

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device)
        required_keys = {
            "epoch",
            "model_state_dict",
            "optimizer_state_dict",
            "scaler_state_dict",
            "scheduler_state_dict",
        }
        missing_keys = required_keys.difference(checkpoint)
        if missing_keys:
            missing = ", ".join(sorted(missing_keys))
            raise ValueError(f"Checkpoint is missing required state: {missing}")

        start_epoch = checkpoint["epoch"]
        if start_epoch >= args.epochs:
            raise ValueError(
                f"Checkpoint is at epoch {start_epoch}; --epochs must be greater "
                "to continue training."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        train_losses = list(checkpoint.get("train_losses", []))
        val_losses = list(checkpoint.get("val_losses", []))
        saved_best_state = checkpoint.get("best_encoder_state")
        if saved_best_state is not None:
            best_encoder_state = {
                key: value.detach().cpu().clone()
                for key, value in saved_best_state.items()
            }
            best_val_loss = checkpoint["best_val_loss"]
            best_epoch = checkpoint["best_epoch"]
        else:
            best_encoder_state = {
                key: value.detach().cpu().clone()
                for key, value in model.encoder.state_dict().items()
            }
            if val_losses:
                best_val_loss = val_losses[-1]
                best_epoch = start_epoch

        if checkpoint.get("checkpoint_version", 0) < 1:
            scheduler.step()

        print(f"Resuming from epoch {start_epoch} using {args.resume}")

    print(
        f"Starting {model_name} pretraining from epoch {start_epoch + 1} "
        f"to {args.epochs}..."
    )
    for epoch in range(start_epoch, args.epochs):
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            amp_enabled,
            progress=progress,
            progress_desc=f"Train {epoch + 1}/{args.epochs}",
            resolution_conditioned=resolution_conditioned,
        )
        val_loss = validate(
            model,
            val_loader,
            device,
            amp_enabled,
            progress=progress,
            progress_desc=f"Validate {epoch + 1}/{args.epochs}",
            resolution_conditioned=resolution_conditioned,
        )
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

        scheduler.step()

        if (epoch + 1) % 50 == 0:
            checkpoint_path = output.with_name(
                f"{output.stem}_epoch{epoch + 1}.pt"
            )
            torch.save(
                {
                    "checkpoint_version": 1,
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "train_losses": train_losses,
                    "val_losses": val_losses,
                    "best_encoder_state": best_encoder_state,
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                },
                checkpoint_path,
            )
            print(f"Saved checkpoint to {checkpoint_path}")

    if require_best_state and best_encoder_state is None:
        raise RuntimeError(
            f"{model_name} training did not produce a best encoder state"
        )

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
    print(f"Saved {encoder_name} to {encoder_output}")
    print(f"Saved normalization statistics to {stats_output}")
    print(f"Saved {model_name} metrics to {metrics_output}")