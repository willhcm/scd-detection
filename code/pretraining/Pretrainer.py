# pretrainer class for pretraining the model on unlabeled DEM data
# Approach based on Contrastive Predictive Coding.
import re
import sys
from pathlib import Path

# Resolve against this file so imports work regardless of the process cwd.
REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
sys.path.insert(0, str(CODE_DIR))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from helpers.DEMFeatures import derive_dem_bands
from modelling.MaskRCNN import MaskRCNN, MaskRCNNDataset
import random
import numpy as np
import cv2
import rasterio
from affine import Affine
from rasterio.windows import Window
from rasterio.warp import Resampling, reproject
import torch
from tqdm.auto import tqdm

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
        return len(self.paths) if self.prepared_mode else self.length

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