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

class RowCausalConv(nn.Module):
    # output row i only sees input rows i-1 and i
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, kernel_size=(2, 1))

    def forward(self, x):
        return self.conv(F.pad(x, (0, 0, 1, 0)))


class CPCModel(nn.Module):
    def __init__(
        self,
        patch_size=64,
        stride=64,
        n_steps=3,
        proj_dim=128,
        temp=0.1,
        patch_batch_size=256,
        contrastive_chunk_size=1024,
    ):
        super().__init__()
        if patch_batch_size <= 0 or contrastive_chunk_size <= 0:
            raise ValueError("Patch and contrastive chunk sizes must be positive")
        self.encoder = MaskRCNN().model.backbone
        for p in self.encoder.parameters():
            p.requires_grad = True

        c_enc = self.encoder.out_channels
        self.pool_proj = nn.Linear(4 * c_enc, c_enc)
        dim = c_enc

        self.patch_size = patch_size
        self.stride = stride
        self.temp = temp
        self.patch_batch_size = patch_batch_size
        self.contrastive_chunk_size = contrastive_chunk_size

        layers = []
        for _ in range(3):
            layers += [RowCausalConv(dim), nn.ReLU(inplace=True), nn.Conv2d(dim, dim, 1), nn.ReLU(inplace=True)]
        self.context_network = nn.Sequential(*layers)
        self.up = 800 / 512

        self.predictors = nn.ModuleList([nn.Linear(dim, proj_dim) for _ in range(n_steps)])
        self.target_proj = nn.Linear(dim, proj_dim)

    def encode_patches(self, x, res):
        B, _, H, W = x.shape
        p, s = self.patch_size, self.stride
        gh, gw = (H - p) // s + 1, (W - p) // s + 1 # gives an grid of patches, each of size p x p, with stride s

        patch_grid = (
            x.unfold(2, p, s)
            .unfold(3, p, s)
            .permute(0, 2, 3, 1, 4, 5)
        )
        total_patches = B * gh * gw
        embeddings = []

        def encode_chunk(patches, conditions):
            if self.up != 1.0:
                patches = F.interpolate(
                    patches,
                    scale_factor=self.up,
                    mode="bilinear",
                    align_corners=False,
                )
            self.encoder.set_condition(conditions)
            out = self.encoder(patches)
            feats = torch.cat(
                [out[k].mean(dim=(2, 3)) for k in ("0", "1", "2", "3")],
                dim=1,
            )
            return self.pool_proj(feats)

        for start in range(0, total_patches, self.patch_batch_size):
            stop = min(start + self.patch_batch_size, total_patches)
            indices = torch.arange(start, stop, device=x.device)
            image_indices = torch.div(indices, gh * gw, rounding_mode="floor")
            grid_indices = indices.remainder(gh * gw)
            rows = torch.div(grid_indices, gw, rounding_mode="floor")
            cols = grid_indices.remainder(gw)
            patches = patch_grid[image_indices, rows, cols]
            conditions = res.index_select(0, image_indices)

            if self.training and torch.is_grad_enabled():
                feats = checkpoint(
                    encode_chunk,
                    patches,
                    conditions,
                    use_reentrant=False,
                )
            else:
                feats = encode_chunk(patches, conditions)
            embeddings.append(feats)

        return torch.cat(embeddings).reshape(B, gh, gw, -1)

    def _contrastive_loss(self, pred, tgt):
        losses = []
        for start in range(0, len(pred), self.contrastive_chunk_size):
            stop = min(start + self.contrastive_chunk_size, len(pred))
            pred_chunk = pred[start:stop]
            labels = torch.arange(start, stop, device=pred.device)

            def chunk_loss(predictions, targets, chunk_labels):
                logits = predictions @ targets.T / self.temp
                return F.cross_entropy(
                    logits,
                    chunk_labels,
                    reduction="sum",
                )

            if self.training and torch.is_grad_enabled():
                chunk_loss_value = checkpoint(
                    chunk_loss,
                    pred_chunk,
                    tgt,
                    labels,
                    use_reentrant=False,
                )
            else:
                chunk_loss_value = chunk_loss(pred_chunk, tgt, labels)
            losses.append(chunk_loss_value)

        return torch.stack(losses).sum() / len(pred)

    def forward(self, x, res):
        z = self.encode_patches(x, res)  # B, gh, gw, D. Grid of patch embeddings. Each patch embedding is a D-dimensional vector representing the features of the corresponding patch in the input image.
        gh = z.shape[1]

        c = self.context_network(z.permute(0, 3, 1, 2)).permute(0, 2, 3, 1) # uses RowCausalConv to process the grid of patch embeddings and produce a context representation for each patch.
        targets = F.normalize(self.target_proj(z), dim=-1)

        
        loss = 0.0
        for k, head in enumerate(self.predictors, start=1):
            if gh - k < 1:
                break
            pred = F.normalize(head(c[:, :gh - k]), dim=-1).flatten(0, 2)
            tgt = targets[:, k:].flatten(0, 2)

            # every other future patch in the batch is a negative
            loss = loss + self._contrastive_loss(pred, tgt)

        return loss / len(self.predictors)


def collate_images(batch):
    # the labelled dataset returns (image, target); pretraining only needs image + resolution
    images = torch.stack([img for img, _ in batch])
    res = torch.stack([t["resolution"] for _, t in batch])
    return images, res


class Pretrainer:
    def __init__(self, model, optimizer, device, log_every=10):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.log_every = log_every
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float("inf")
        self.best_epoch = -1
        self.best_state = None

    @torch.inference_mode()
    def validate(self, dataloader):
        self.model.eval()
        running = 0.0
        num_batches = 0
        for images, res in tqdm(
            dataloader,
            total=len(dataloader),
            desc="Validation",
            leave=False,
        ):
            images = images.to(self.device)
            res = res.to(self.device)
            running += self.model(images, res).item()
            num_batches += 1
        if num_batches == 0:
            raise RuntimeError("Validation dataloader is empty")
        return running / num_batches

    def pretrain(self, dataloader, epochs, scheduler, val_dataloader=None):

        print(f"Starting pretraining for {epochs} epochs on {self.device}")
        for epoch in range(epochs):
            self.model.train()
            running = 0.0
            epoch_loss = 0.0
            num_batches = 0

            for i, (images, res) in enumerate(dataloader):
                images = images.to(self.device)
                res = res.to(self.device)

                self.optimizer.zero_grad()
                loss = self.model(images, res)
                loss.backward()
                self.optimizer.step()

                running += loss.item()
                epoch_loss += loss.item()
                num_batches += 1

            train_loss = epoch_loss / max(num_batches, 1)
            self.train_losses.append(train_loss)
            print(f"Epoch {epoch + 1}/{epochs} - train loss: {train_loss:.4f}")
            if val_dataloader is not None:
                print(f"Epoch {epoch + 1}/{epochs} - train loss: {train_loss:.4f} - validating...")
                val_loss = self.validate(val_dataloader)
                self.val_losses.append(val_loss)
                print(
                    f"Epoch {epoch + 1}/{epochs} - "
                    f"train loss: {train_loss:.4f} - val loss: {val_loss:.4f}"
                )
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_epoch = epoch + 1
                    self.best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in self.model.encoder.state_dict().items()
                    }
                    print(f"New best encoder at epoch {self.best_epoch}")
            else:
                print(
                    f"Epoch {epoch + 1}/{epochs} - "
                    f"train loss: {train_loss:.4f}"
                )

            scheduler.step()

        print("Finished pretraining")
        if self.best_state is not None:
            self.model.encoder.load_state_dict(self.best_state)

    def save_encoder(self, path):
        if self.best_state is not None:
            torch.save(self.best_state, path)
            return
        torch.save(self.model.encoder.state_dict(), path)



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