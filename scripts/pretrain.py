#!/usr/bin/env python
import argparse
import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))

import cv2
import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from torch.utils.data import DataLoader
import math

from loaders.DatasetTools import DatasetWrapper
from helpers.DEMFeatures import derive_dem_bands
from pretraining.Pretrainer import (
    CPCModel,
    DEMPretrainDataset,
    Pretrainer,
    collate_images,
)


RASTER_SUFFIXES = {".tif", ".tiff"}
BAND_STATS = ("DEM", "SLOPE", "RR", "LAPLACE")


def find_rasters(raster_root):
    root = Path(raster_root)
    if not root.exists():
        raise FileNotFoundError(f"Raster root does not exist: {root}")
    rasters = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in RASTER_SUFFIXES
    )
    if not rasters:
        raise RuntimeError(f"No GeoTIFF rasters found under {raster_root}")
    return [str(path) for path in rasters]


def load_norm_stats(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Normalization statistics not found: {path}")

    if path.suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            stats = json.load(handle)
    else:
        with np.load(path, allow_pickle=True) as archive:
            if "norm_stats" not in archive:
                raise KeyError(f"{path} does not contain a 'norm_stats' value")
            stats = archive["norm_stats"].item()

    if "max_res" not in stats:
        raise KeyError(f"Normalization statistics do not contain 'max_res': {path}")
    return stats


GDAL_DTYPES = {
    "uint8": "Byte",
    "uint16": "UInt16",
    "int16": "Int16",
    "uint32": "UInt32",
    "int32": "Int32",
    "uint64": "UInt64",
    "int64": "Int64",
    "float32": "Float32",
    "float64": "Float64",
}


def write_window_vrt(src, source_path, window, vrt_path):
    width = int(window.width)
    height = int(window.height)
    root = ET.Element(
        "VRTDataset",
        rasterXSize=str(width),
        rasterYSize=str(height),
    )
    if src.crs:
        ET.SubElement(root, "SRS").text = src.crs.to_wkt()

    transform = src.window_transform(window)
    geotransform = (
        transform.c, transform.a, transform.b,
        transform.f, transform.d, transform.e,
    )
    ET.SubElement(root, "GeoTransform").text = ", ".join(
        f"{value:.17g}" for value in geotransform
    )

    for band_number, dtype in enumerate(src.dtypes, start=1):
        try:
            gdal_dtype = GDAL_DTYPES[dtype]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported raster dtype {dtype!r} in {source_path}"
            ) from exc

        band = ET.SubElement(
            root,
            "VRTRasterBand",
            dataType=gdal_dtype,
            band=str(band_number),
        )
        nodata = src.nodatavals[band_number - 1]
        if nodata is not None:
            ET.SubElement(band, "NoDataValue").text = str(nodata)

        simple_source = ET.SubElement(band, "SimpleSource")
        ET.SubElement(
            simple_source,
            "SourceFilename",
            relativeToVRT="0",
        ).text = str(Path(source_path).resolve())
        ET.SubElement(simple_source, "SourceBand").text = str(band_number)
        ET.SubElement(
            simple_source,
            "SrcRect",
            xOff=str(int(window.col_off)),
            yOff=str(int(window.row_off)),
            xSize=str(width),
            ySize=str(height),
        )
        ET.SubElement(
            simple_source,
            "DstRect",
            xOff="0",
            yOff="0",
            xSize=str(width),
            ySize=str(height),
        )

    vrt_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(vrt_path, encoding="UTF-8", xml_declaration=True)


def split_rasters_to_vrts(raster_paths, val_split, vrt_dir):
    if not 0.0 < val_split < 1.0:
        raise ValueError("--val_split must be greater than 0 and less than 1")

    train_paths = []
    val_paths = []
    vrt_dir = Path(vrt_dir)

    for index, raster_path in enumerate(raster_paths):
        source_path = Path(raster_path).resolve()
        with rasterio.open(source_path) as src:

            val_width = min(
                max(int(round(src.width * val_split)), 1),
                src.width - 1)
            
            train_width = src.width - val_width
            train_window = Window(0, 0, train_width, src.height)
            val_window = Window(train_width, 0, val_width, src.height)

            raster_name = f"{index:05d}_{source_path.stem}"
            train_vrt = vrt_dir / f"{raster_name}_train.vrt"
            val_vrt = vrt_dir / f"{raster_name}_val.vrt"
            write_window_vrt(src, source_path, train_window, train_vrt)
            write_window_vrt(src, source_path, val_window, val_vrt)

        train_paths.append(str(train_vrt))
        val_paths.append(str(val_vrt))

    return train_paths, val_paths


def compute_norm_stats(raster_paths, max_res, samples=300, crop=256, seed=42):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    channel_values = {name: [] for name in BAND_STATS}

    for _ in range(samples):
        path = raster_paths[rng.integers(0, len(raster_paths))]
        with rasterio.open(path) as src:
            if src.width < crop or src.height < crop:
                continue
            col = int(rng.integers(0, src.width - crop + 1))
            row = int(rng.integers(0, src.height - crop + 1))
            arr = src.read(
                1,
                window=Window(col, row, crop, crop),
                masked=True,
            )

        dem = arr.filled(np.nan).astype(np.float32)
        valid = np.isfinite(dem)
        if not valid.any():
            continue
        dem[~valid] = np.median(dem[valid])
        bands = derive_dem_bands(dem, sigma_px=12)

        dem_rel = dem - np.median(dem)
        channel_values["DEM"].append(dem_rel.ravel()[::64])
        channel_values["SLOPE"].append(
            np.power(bands[1].ravel()[::64], 0.25)
        )
        channel_values["RR"].append(bands[2].ravel()[::64])
        channel_values["LAPLACE"].append(bands[3].ravel()[::64])

    stats = {"max_res": float(max_res)}
    for name, chunks in channel_values.items():
        if not chunks:
            raise RuntimeError(
                f"Could not collect finite samples for normalization band {name}"
            )
        values = np.concatenate(chunks)
        values = values[np.isfinite(values)]
        median = float(np.median(values))
        q25, q75 = np.percentile(values, [25, 75])
        iqr = float(q75 - q25)
        if iqr <= 0:
            raise RuntimeError(f"IQR is zero while computing {name} normalization")
        stats[name] = {"median": median, "iqr": iqr}
    return stats


def save_norm_stats(path, stats):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Contrastive CPC pretraining for the DEM Mask R-CNN backbone."
    )
    parser.add_argument(
        "--raster_root",
        type=str,
        help="Directory recursively searched for unlabeled .tif/.tiff DEM rasters.",
    )
    parser.add_argument(
        "--raster_paths",
        nargs="+",
        type=str,
        help="Explicit unlabeled DEM raster paths.",
    )
    parser.add_argument(
        "--labeled_root",
        type=str,
        help=(
            "Labeled tile root used to estimate normalization statistics "
            "with the default Mask R-CNN train/validation split."
        ),
    )
    parser.add_argument(
        "--norm_stats",
        type=str,
        help="JSON or NPZ normalization statistics. NPZ must contain a 'norm_stats' value.",
    )
    parser.add_argument("--output", type=str, default="results/pretraining/cpc_encoder.pt")
    parser.add_argument(
        "--continue_from",
        type=str,
        help=(
            "Initialize the CPC encoder from a saved encoder state dict. "
            "CPC context/projection layers and optimizer start fresh."
        ),
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--length", type=int, default=20000)
    parser.add_argument(
        "--val_length",
        type=int,
        default=None,
        help="Validation samples per epoch; defaults to min(--length, 4000).",
    )
    parser.add_argument(
        "--val_split",
        type=float,
        default=0.2,
        help="Fraction of each raster's eastern side reserved for validation.",
    )
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--crop", type=int, default=512)
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument(
        "--patch_batch_size",
        type=int,
        default=256,
        help="Number of image patches encoded at once; lower this to reduce peak GPU memory.",
    )
    parser.add_argument(
        "--contrastive_chunk_size",
        type=int,
        default=1024,
        help="Number of predictions per contrastive-logit chunk.",
    )
    parser.add_argument("--n_steps", type=int, default=3)
    parser.add_argument("--proj_dim", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--scale_min", type=float, default=1.0)
    parser.add_argument("--scale_max", type=float, default=6.0)
    parser.add_argument("--max_nodata", type=float, default=0.05)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no_augment", action="store_true")
    args = parser.parse_args()

    val_length = math.ceil(args.length * args.val_split if args.val_length is None else args.val_length)

    if val_length <= 0:
        parser.error("--val_length must be greater than zero")
    if args.patch_batch_size <= 0 or args.contrastive_chunk_size <= 0:
        parser.error("--patch_batch_size and --contrastive_chunk_size must be positive")

    if bool(args.raster_root) == bool(args.raster_paths):
        parser.error("Provide exactly one of --raster_root or --raster_paths")
    if not 0.0 < args.val_split < 1.0:
        parser.error("--val_split must be greater than 0 and less than 1")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    raster_paths = (
        find_rasters(args.raster_root)
        if args.raster_root
        else [str(Path(path).resolve()) for path in args.raster_paths])

    output = REPO_ROOT / args.output
    vrt_dir = output.with_name(f"{output.stem}_split_vrts")
    train_paths, val_paths = split_rasters_to_vrts(
        raster_paths,
        args.val_split,
        vrt_dir,
    )

    print(f"Created train/validation VRTs in {vrt_dir}")
    print(f"Using {len(train_paths)} rasters for both training and validation")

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
        max_res = max(resolutions) * args.scale_max
        norm_stats = compute_norm_stats(
            train_paths,
            max_res=max_res,
            crop=args.crop,
            seed=args.seed,
        )

    dataset = DEMPretrainDataset(
        raster_paths=train_paths,
        norm_stats=norm_stats,
        crop=args.crop,
        length=args.length,
        scale_range=(args.scale_min, args.scale_max),
        max_nodata=args.max_nodata,
        augment=not args.no_augment,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_images,
        pin_memory=args.device.startswith("cuda"),
        persistent_workers=args.workers > 0,
    )
    val_dataloader = None
    if val_paths:
        val_dataset = DEMPretrainDataset(
            raster_paths=val_paths,
            norm_stats=norm_stats,
            crop=args.crop,
            length=val_length,
            scale_range=(args.scale_min, args.scale_max),
            max_nodata=args.max_nodata,
            augment=False,
        )
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            collate_fn=collate_images,
            pin_memory=args.device.startswith("cuda"),
            persistent_workers=args.workers > 0,
        )
        print(
            f"Samples per epoch: {args.length} train, {val_length} validation"
        )

    model = CPCModel(
        patch_size=args.patch_size,
        stride=args.stride,
        n_steps=args.n_steps,
        proj_dim=args.proj_dim,
        temp=args.temperature,
        patch_batch_size=args.patch_batch_size,
        contrastive_chunk_size=args.contrastive_chunk_size,
    )
    if args.continue_from:
        checkpoint = Path(args.continue_from)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Encoder checkpoint not found: {checkpoint}"
            )
        encoder_state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        model.encoder.load_state_dict(encoder_state, strict=True)
        print(f"Initialized CPC encoder from {checkpoint}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    trainer = Pretrainer(
        model,
        optimizer,
        args.device,
        log_every=args.log_every,
        patience=args.patience,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6,
    )

    encoder_output = output.with_suffix(".pt")
    trainer.pretrain(
        dataloader,
        epochs=args.epochs,
        val_dataloader=val_dataloader,
        scheduler=scheduler,
    )
    
    trainer.save_encoder(encoder_output)

    stats_output = encoder_output.with_name(
        encoder_output.stem + "_norm_stats.json"
    )
    save_norm_stats(stats_output, norm_stats)
    metrics_output = encoder_output.with_name(
        encoder_output.stem + "_metrics.npz"
    )
    np.savez_compressed(
        metrics_output,
        train_losses=np.asarray(trainer.train_losses, dtype=np.float32),
        val_losses=np.asarray(trainer.val_losses, dtype=np.float32),
        best_epoch=np.asarray(trainer.best_epoch, dtype=np.int32),
        best_val_loss=np.asarray(trainer.best_val_loss, dtype=np.float32),
    )
    print(f"Saved pretrained encoder to {encoder_output}")
    print(f"Saved normalization statistics to {stats_output}")
    print(f"Saved pretraining metrics to {metrics_output}")


if __name__ == "__main__":
    main()
