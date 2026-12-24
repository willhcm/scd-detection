
from modelling.MaskRCNN import _BANDS_TO_LOAD
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
import sys
import random

CODE_DIR = Path("../../code").resolve()
sys.path.insert(0, str(CODE_DIR))
from helpers.DEMFeatures import handle_outliers
from helpers.VetoHelpers import VETO_SCALAR_NAMES, VETO_BAND_INDEX
from modelling.ViT import ViTEncoder

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None
    
class ScalarFiLM(nn.Module):
    def __init__(self, dim, n_scalars=4, hidden=256):
        super().__init__()
        self.norm = nn.GroupNorm(32, dim, affine=False)
        self.embed = nn.Sequential(
            nn.Linear(n_scalars, 128),
            nn.SiLU(),
            nn.Linear(128, hidden),
            nn.SiLU())
        
        # mask encoder
        self.mask_encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
            nn.Flatten())
        
        self.to_film = nn.Linear(hidden + (64 * 16), 3 * dim)
        nn.init.zeros_(self.to_film.weight)
        nn.init.zeros_(self.to_film.bias)

        self.body = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1))

    def forward(self, x, s, m):
        if m.ndim == 3:
            m = m.unsqueeze(1)
        cond = torch.cat([self.embed(s), self.mask_encoder(m.float())], dim=1)
        gamma, beta, alpha = self.to_film(cond)[:, :, None, None].chunk(3, dim=1)
        h = self.norm(x) * (1 + gamma) + beta
        return x + alpha * self.body(h)

class Vetoer(nn.Module):
    """Screens out false positives from Mask R-CNN predictions."""

    def __init__(self, n_regions, n_scalars=len(VETO_SCALAR_NAMES), dropout=0.4,
                 pretrained_encoder=None):
        super().__init__()
        self.encoder = ViTEncoder(in_channels=4)
        dim = self.encoder.embed_dim

        if pretrained_encoder is not None:
            state = torch.load(pretrained_encoder, map_location="cpu")
            self.encoder.load_state_dict(state)

        self.film = ScalarFiLM(dim, n_scalars)
        self.classifier = nn.Linear(2 * dim, 1)
        self.region_head = nn.Sequential(
            nn.Linear(2 * dim, 128),
            nn.GELU(),
            nn.Linear(128, n_regions))

    @staticmethod
    def mask_weighted_pool(features, mask):
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        mask = F.interpolate(mask.float(), size=features.shape[-2:], mode="area")
        return (features * mask).sum((2, 3)) / mask.sum((2, 3)).clamp_min(1e-6)

    def forward(self, local, local_mask, broad, scalar_features, lam=0.05):
        local_map = self.film(self.encoder(local), scalar_features, local_mask)
        broad_map = self.encoder(broad)

        z = torch.cat([self.mask_weighted_pool(local_map, local_mask), broad_map.mean((2, 3))], dim=1)

        logits = self.classifier(z)
        region = self.region_head(GradReverse.apply(z, lam))
        return logits, region

# AI assistance in handling shapes and channels for VetoDataset
class VetoDataset(Dataset):
    """
    A PyTorch Dataset class for loading and preprocessing data for the Veto classifier.
    Each item in the dataset consists of local RGB data, DEM context, scalar features and a binary label"""

    def __init__(
        self,
        paths,
        norm_stats,
        augment=False):

        self.paths = list(paths)
        self.norm_stats = norm_stats
        self.augment = augment

        self.build_region_map()

    def __len__(self):
        return len(self.paths)
    
    def _augment(self, context, candidate, scalars, candidate_mask, sigma=0.5):
        """
        Apply identical spatial transformations to DEM, Slope and Mask Channels. Add small guassian noise to scalars.
        """

        context = context.copy()
        candidate = candidate.copy()
        scalars = scalars.copy()
        candidate_mask = candidate_mask.copy()

        flip_x = random.random() > 0.5
        flip_y = random.random() > 0.5
        k = random.choice([0, 1, 2, 3])

        def transform(image):
            if flip_x:
                image = image[:, :, ::-1]
            if flip_y:
                image = image[:, ::-1, :]
            if k:
                image = np.rot90(image, k, axes=(1, 2))
            return image

        context = transform(context)
        candidate = transform(candidate)
        candidate_mask = transform(candidate_mask)

        # scale sigma to the range of the scalars, to avoid overwhelming the signal with noise.
        for i, scalar in enumerate(scalars):
            if np.isfinite(scalar):
                scalars[i] += np.random.normal(0, sigma * abs(scalar) * 0.1)

        return (context, candidate, scalars, candidate_mask)

    def prepare_scalars(self, scalars):
        stats = self.norm_stats['scalars']
        prepared = []
        for name, value in zip(VETO_SCALAR_NAMES, scalars):
            value = scalars[name]
            if np.isfinite(value):
                median = stats[name]['median']
                iqr = stats[name]['iqr']
                if iqr > 0:
                    value = (value - median) / iqr
                else:
                    value = 0.0
            else:
                value = 0.0
            prepared.append(value)
        return prepared

    def _normalise(self, image, li, band_indices):

        # DEM
        dem = image[band_indices.index(li["DEM"])]

        valid = np.isfinite(dem)
        if not valid.any():
            raise ValueError("DEM contains no finite pixels")

        dem_median = np.median(dem[valid])
        dem_rel = np.where(valid, dem, dem_median) - dem_median

        # slope log scaled, then Robust scaling
        slope = image[band_indices.index(li["DEM_SLOPE"])]
        rr = image[band_indices.index(li["RR"])]
        laplace = image[band_indices.index(li["LAPLACE"])]

        slope = np.power(np.maximum(slope, 0), 0.25)

        # Robust scaling all (more efficient):
        for band in ['DEM', 'SLOPE', 'RR', 'LAPLACE']:
            median = self.norm_stats[band]['median']
            iqr = self.norm_stats[band]['iqr']

            if band == 'DEM':
                dem_rel = dem_rel / iqr 
            elif band == 'SLOPE':
                slope = (slope - median) / iqr         
            elif band == 'RR':
                rr = (rr - median) / iqr
            elif band == 'LAPLACE':
                laplace = (laplace - median) / iqr

        out = np.stack([dem_rel, slope, rr, laplace], axis=0)
        return np.clip(out, -20, 20).astype(np.float32)

    def build_region_map(self):
        self.region_map = {}
        regions = self.norm_stats['regions']
        for i, region in enumerate(regions):
            self.region_map[region] = i

    def _region_to_int_label(self, region):
        """
        Convert a region map to an integer label based on the provided region name.
        """
        if region not in self.region_map:
            raise ValueError(f"Region '{region}' not found in region map.")
        return self.region_map[region]

    def __getitem__(self, idx):

        path = self.paths[idx]

        # open path and fetch data for this sample
        with np.load(path) as data:
            context = data["context"].astype(np.float32, copy=True)
            candidate = data["candidate"].astype(np.float32, copy=True)
            scalar_features = data["scalar_features"].astype(np.float32, copy=True)
            candidate_mask = data["candidate_mask"].astype(np.float32, copy=True)
            label = float(data["label"])  
            region = data['region']

        band_indices = [VETO_BAND_INDEX[b] for b in _BANDS_TO_LOAD]
        region = str(data["region"])
        context, candidate = (
            self._normalise(handle_outliers(x, VETO_BAND_INDEX, band_indices), VETO_BAND_INDEX, band_indices) for x in (context, candidate))


        # reshape (why?)
        s = self.prepare_scalars(scalar_features)
        s = np.asarray(s, dtype=np.float32).reshape(-1)

        if self.augment:
            context, candidate, candidate_mask, s = self._augment(context, candidate, s, candidate_mask)

        # to tensors for numpy
        context = torch.from_numpy(np.ascontiguousarray(context, dtype=np.float32))
        candidate = torch.from_numpy(np.ascontiguousarray(candidate, dtype=np.float32))
        s = torch.from_numpy(np.ascontiguousarray(s, dtype=np.float32))
        label = torch.tensor(label, dtype=torch.float32) # 1 is accept, 0 is reject
        candidate_mask = torch.from_numpy(np.ascontiguousarray(candidate_mask, dtype=np.float32))
        region = torch.tensor(np.ascontiguousarray(self._region_to_int_label(region), dtype=np.float32))

        return (context, candidate, candidate_mask, s, label)