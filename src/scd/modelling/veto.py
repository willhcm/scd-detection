import random
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch import Tensor
from torch.utils.data import Dataset

from scd.utils.features import handle_outliers, VETO_SCALAR_NAMES, VETO_BAND_INDEX
from scd.modelling.vit import ViTEncoder

_BANDS_TO_LOAD = ['DEM', 'SLOPE', 'RR', 'LAPLACE']

class MaskAttnPool(nn.Module):
    def __init__(self, dim: int, floor: float = 1e-4) -> None:
        """Initialize mask-weighted attention pooling."""
        super().__init__()
        self.floor = floor
        self.score = nn.Conv2d(dim, 1, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, feats: Tensor, mask: Tensor) -> Tensor:
        """Pool spatial features using the candidate mask.

        Args:
            feats: Spatial feature map.
            mask: Candidate mask aligned to the feature map.

        Returns:
            Mask-weighted feature vector.
        """
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        mask = F.interpolate(mask.float(), size=feats.shape[-2:], mode="area")

        logits = self.score(feats) + mask.clamp_min(self.floor).log()
        attn = logits.flatten(2).softmax(-1)
        return (feats.flatten(2) * attn).sum(-1)

class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx, x: Tensor, lam: float) -> Tensor:
        """Pass features through unchanged while recording the reversal scale.

        Args:
            ctx: Autograd context for the backward pass.
            x: Input features.
            lam: Gradient-reversal strength.

        Returns:
            The input feature tensor.
        """
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad: Tensor) -> tuple[Tensor, None]:
        """Reverse the feature gradient for adversarial training.

        Args:
            ctx: Context containing the reversal strength.
            grad: Gradient received from the next layer.

        Returns:
            Reversed feature gradient and no gradient for the scale.
        """
        return -ctx.lam * grad, None
    
class ScalarFiLM(nn.Module):
    def __init__(self, dim: int, n_scalars: int = 4, hidden: int = 256) -> None:
        """Initialize scalar- and mask-conditioned feature modulation."""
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

    def forward(self, x: Tensor, s: Tensor, m: Tensor) -> Tensor:
        """Condition feature maps on scalar values and a candidate mask.

        Args:
            x: Feature map to modulate.
            s: Candidate scalar features.
            m: Candidate mask.

        Returns:
            Residual feature map after modulation.
        """
        if m.ndim == 3:
            m = m.unsqueeze(1)
        cond = torch.cat([self.embed(s), self.mask_encoder(m.float())], dim=1)
        gamma, beta, alpha = self.to_film(cond)[:, :, None, None].chunk(3, dim=1)
        h = self.norm(x) * (1 + gamma) + beta
        return x + alpha * self.body(h)

class Vetoer(nn.Module):
    """Scores detector candidates as real or false positives.

    A shared ViT encodes the candidate and context crops. Scalars and the candidate mask condition the candidate features.
    Returns (logits, region logits). The region head is adversarial and only used in training.
    """

    def __init__(
        self,
        n_regions: int,
        n_scalars: int = len(VETO_SCALAR_NAMES),
        pretrained_encoder: str | Path | None = None) -> None:
        """Initialize the candidate classifier and adversarial region head.

        Args:
            n_regions: Number of training regions.
            n_scalars: Number of scalar candidate features.
            pretrained_encoder: Optional encoder checkpoint to load.
        """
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
        
        self.pool = MaskAttnPool(dim)

    def forward(
        self,
        local: Tensor,
        local_mask: Tensor,
        broad: Tensor,
        scalar_features: Tensor,
        lam: float = 0.05) -> tuple[Tensor, Tensor]:
        """Return candidate and region logits for local/context crop batches.

        Args:
            local: Candidate crop batch.
            local_mask: Candidate mask batch.
            broad: Broader context crop batch.
            scalar_features: Candidate scalar-feature batch.
            lam: Gradient-reversal strength for the region head.

        Returns:
            Candidate logits and adversarial region logits.
        """
        local_map = self.film(self.encoder(local), scalar_features, local_mask)
        broad_map = self.encoder(broad)

        z = torch.cat([self.pool(local_map, local_mask), broad_map.mean((2, 3))], dim=1)

        logits = self.classifier(z)
        region = self.region_head(GradReverse.apply(z, lam))
        return logits, region

class VetoDataset(Dataset):
    """Loads candidate .npz files as (context, candidate, candidate_mask, scalars, label, region). Label 1 is retain, 0 is reject."""

    def __init__(
        self,
        paths: Sequence[str | Path],
        norm_stats: dict[str, Any],
        augment: bool = False) -> None:
        """Initialize candidate loading, normalization, and augmentation.

        Args:
            paths: Candidate archive paths.
            norm_stats: Per-band and per-scalar normalization statistics.
            augment: Whether to apply random spatial and scalar augmentation.
        """

        self.paths = list(paths)
        self.norm_stats = norm_stats
        self.augment = augment

        self.build_region_map()

    def __len__(self) -> int:
        """Return the number of candidate archives."""
        return len(self.paths)
    
    def _augment(
        self,
        context: np.ndarray,
        candidate: np.ndarray,
        scalars: np.ndarray,
        candidate_mask: np.ndarray,
        sigma: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Apply the same random flips and rotation to both crops and the mask, and add small Gaussian noise to the scalars."""

        context = context.copy()
        candidate = candidate.copy()
        scalars = scalars.copy()
        candidate_mask = candidate_mask.copy()

        flip_x = random.random() > 0.5
        flip_y = random.random() > 0.5
        k = random.choice([0, 1, 2, 3])

        def transform(image: np.ndarray) -> np.ndarray:
            """Apply the sampled spatial transforms to one array."""
            if flip_x:
                image = image[..., ::-1]
            if flip_y:
                image = image[..., ::-1, :]
            return np.rot90(image, k, axes=(-2, -1))

        context = transform(context)
        candidate = transform(candidate)
        candidate_mask = transform(candidate_mask)

        # scale sigma to the range of the scalars, to avoid overwhelming the signal with noise.
        for i, scalar in enumerate(scalars):
            if np.isfinite(scalar):
                scalars[i] += np.random.normal(0, sigma * abs(scalar) * 0.1)

        return (context, candidate, scalars, candidate_mask)

    def prepare_scalars(self, scalars: Sequence[float] | np.ndarray) -> list[float]:
        """Normalize scalar features using the configured training statistics.

        Args:
            scalars: Raw scalar candidate features.

        Returns:
            Normalized scalar values.
        """
        prepared = []
        for name, value in zip(VETO_SCALAR_NAMES, scalars):
            if np.isfinite(value):
                median = self.norm_stats[name]['median']
                iqr = self.norm_stats[name]['iqr']
                if iqr > 0:
                    value = (value - median) / iqr
                else:
                    value = 0.0
            else:
                value = 0.0
            prepared.append(value)
        return prepared

    def _normalise(
        self, image: np.ndarray, li: dict[str, int], band_indices: list[int]) -> np.ndarray:
        """Normalize and clip the selected DEM feature bands."""

        # DEM
        dem = image[band_indices.index(li["DEM"])]

        valid = np.isfinite(dem)
        if not valid.any():
            raise ValueError("DEM contains no finite pixels")

        dem_median = np.median(dem[valid])
        dem_rel = np.where(valid, dem, dem_median) - dem_median

        # slope log scaled, then Robust scaling
        slope = image[band_indices.index(li["SLOPE"])]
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

    def build_region_map(self) -> None:
        """Map each known region name to its training label.

        Returns:
            None.
        """
        self.region_map = {}
        regions = self.norm_stats['regions']
        for i, region in enumerate(regions):
            self.region_map[region] = i

    def _region_to_int_label(self, region: str) -> int:
        """Return a region label, or ``-1`` for an unseen region."""
        return self.region_map.get(region, -1)

    def __getitem__(
        self, idx: int) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Load and prepare one candidate sample."""

        path = self.paths[idx]

        # open path and fetch data for this sample
        with np.load(path) as data:
            context = data["context"].astype(np.float32, copy=True)
            candidate = data["candidate"].astype(np.float32, copy=True)
            scalar_features = data["scalar_features"].astype(np.float32, copy=True)
            candidate_mask = data["candidate_mask"].astype(np.float32, copy=True)
            label = float(data["label"])  
            region = str(data["region"])

        band_indices = [VETO_BAND_INDEX[b] for b in _BANDS_TO_LOAD]
        
        context, candidate = (
            self._normalise(handle_outliers(x, VETO_BAND_INDEX, band_indices), VETO_BAND_INDEX, band_indices) for x in (context, candidate))

        s = self.prepare_scalars(scalar_features)
        s = np.asarray(s, dtype=np.float32).reshape(-1)

        if self.augment:
            context, candidate, s, candidate_mask = self._augment(context, candidate, s, candidate_mask)

        # to tensors for numpy
        context = torch.from_numpy(np.ascontiguousarray(context, dtype=np.float32))
        candidate = torch.from_numpy(np.ascontiguousarray(candidate, dtype=np.float32))
        s = torch.from_numpy(np.ascontiguousarray(s, dtype=np.float32))
        label = torch.tensor(label, dtype=torch.float32) # 1 is accept, 0 is reject
        candidate_mask = torch.from_numpy(np.ascontiguousarray(candidate_mask, dtype=np.float32))
        region = torch.tensor(self._region_to_int_label(region), dtype=torch.long)

        return (context, candidate, candidate_mask, s, label, region)