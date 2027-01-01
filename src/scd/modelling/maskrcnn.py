import random
from pathlib import Path
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.ndimage import label, find_objects
import cv2
from matplotlib import image
from torch.utils.data import Dataset
import torch
from torch import Tensor
import torch.nn as nn
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights

from scd.modelling.mae import create_convnextv2_encoder
from scd.utils.features import handle_outliers

REPO_ROOT = Path(__file__).resolve().parents[3]
_BANDS_TO_LOAD = ['DEM', 'DEM_SLOPE', 'RR', 'LAPLACE']


class ResolutionFiLM(nn.Module):
    """Generates per-channel gamma and beta from a scalar resolution (feature-wise linear modulation)."""

    def __init__(self, out_channels: int = 256, hidden: int = 64) -> None:
        """Initialize a network that predicts per-channel modulation values."""
        super().__init__()
        self.gen = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_channels * 2),
        )
        self.out_channels = out_channels

        nn.init.zeros_(self.gen[-1].weight)
        nn.init.zeros_(self.gen[-1].bias)

    def forward(self, cond: Tensor) -> tuple[Tensor, Tensor]:
        """Generate gamma and beta features from resolution conditioning.

        Args:
            cond: Batch of normalized resolution values.

        Returns:
            Per-channel gamma and beta tensors.
        """
        gamma, beta = self.gen(cond).chunk(2, dim=1)
        return gamma, beta

# encodes film resolutions into backbone features, so that the RPN and ROI heads can be conditioned on resolution.
class FiLMBackbone(nn.Module):
    """Wraps a backbone and FPN so every FPN level is modulated by the tile resolution before the RPN and ROI heads."""

    def __init__(self, backbone_with_fpn: Any, encode_resolution: bool = True) -> None:
        """Wrap a feature-pyramid backbone with optional resolution conditioning."""
        super().__init__()
        print(f"FiLMBackbone: encode_resolution={encode_resolution}")
        self.body = backbone_with_fpn.body
        self.fpn = backbone_with_fpn.fpn
        self.out_channels = backbone_with_fpn.out_channels

        if encode_resolution:
            self.film = ResolutionFiLM(out_channels=self.out_channels)
        else:
            self.film = None
        self._cond = None

    def set_condition(self, cond: Tensor | None) -> None:
        """Set the resolution values used to modulate the next forward pass.

        Args:
            cond: Normalized resolution value for each batch item.

        Returns:
            None.
        """
        # cond: (B, 1) tensor, same device + batch order as the images
        self._cond = cond

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """Extract and modulate a pyramid of image features.

        Args:
            x: Batched image tensor.

        Returns:
            Feature maps keyed by pyramid level.
        """
        feats = self.body(x)
        if isinstance(feats, (list, tuple)):
            feats = OrderedDict(
                (str(index), feature) for index, feature in enumerate(feats)
            )
        feats = self.fpn(feats)
        
        if self.film is None:
            return feats
        
        if self._cond is None:
            return feats

        gamma, beta = self.film(self._cond)
        gamma = gamma[:, :, None, None]
        beta = beta[:, :, None, None]

        return {k: v * (1 + gamma) + beta for k, v in feats.items()}


class ConvNeXtV2FPN(nn.Module):
    def __init__(self, in_channels: int = 4, out_channels: int = 256) -> None:
        """Initialize a ConvNeXt V2 backbone with a feature pyramid."""
        super().__init__()
        self.body = create_convnextv2_encoder(in_channels, size='tiny')
        self.fpn = FeaturePyramidNetwork(
            self.body.feature_info.channels(),
            out_channels,
            extra_blocks=LastLevelMaxPool(),
        )
        self.out_channels = out_channels

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """Return pyramid features for an input batch.

        Args:
            x: Batched image tensor.

        Returns:
            Feature maps keyed by pyramid level.
        """
        features = self.body(x)
        features = OrderedDict(
            (str(index), feature) for index, feature in enumerate(features)
        )
        return self.fpn(features)

class MaskRCNN(nn.Module):
    """Mask R-CNN with a 4-channel ConvNeXt V2 Tiny + FPN backbone and FiLM conditioning on resolution.

    mode: 'train' loads COCO weights for the RPN and ROI heads; 'eval' skips them. The final box and mask predictors are always new.
    """

    def __init__(
        self,
        num_classes: int = 2,
        staged: bool = False,
        image_size: int = 800,
        mode: str = 'train') -> None:
        """Initialize the detector and its resolution-conditioned backbone.

        Args:
            num_classes: Number of object classes including background.
            staged: Whether staged backbone training is enabled.
            image_size: Detector's minimum and maximum input size.
            mode: ``"eval"`` skips downloading COCO head weights.
        """

        super().__init__()

        # changed proposal thresholds 
        self.model = maskrcnn_resnet50_fpn(weights_backbone=None)
        
        self.model.transform.min_size = (image_size,)
        self.model.transform.max_size = image_size

        self.in_channels = 4
        loss_weights = {'loss_classifier': 2.0, 'loss_box_reg': 1.0, 'loss_mask': 1.0, 'loss_objectness': 1.5, 'loss_rpn_box_reg': 1.0}

        self.staged = staged
 
        self.model.backbone = FiLMBackbone(
            ConvNeXtV2FPN(in_channels=self.in_channels))

        if mode != 'eval':
            self._load_coco_heads()

        self.model.transform.image_mean = [0.0] * self.in_channels
        self.model.transform.image_std = [1.0] * self.in_channels
        self._replace_heads(num_classes)

        # multiplies each named loss the model returns
        self.loss_weights = loss_weights or {}

    def _load_coco_heads(self) -> None:
        """Load COCO-pretrained RPN and ROI head weights."""
        state = MaskRCNN_ResNet50_FPN_Weights.COCO_V1.get_state_dict(progress=True)
        for name in ("rpn", "roi_heads"):
            prefix = name + "."
            getattr(self.model, name).load_state_dict(
                {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)})

    def backbone_stage_modules(self) -> dict[str, tuple[nn.Module, ...]]:
        """Return backbone modules grouped by staged-training name.

        Returns:
            Backbone modules keyed by training stage name.
        """
        body = self.model.backbone.body
        return {"conv1": (body.stem_0, body.stem_1),
                "layer1": (body.stages_0,),
                "layer2": (body.stages_1,),
                "layer3": (body.stages_2,),
                "layer4": (body.stages_3,)}

    def set_training_stage(self, stage: int) -> None:
        """Freeze or unfreeze backbone modules for one training stage.

        Args:
            stage: Training stage number from one through five.

        Returns:
            None.
        """

        backbone = self.model.backbone
        backbone.requires_grad_(False)
        if hasattr(backbone, "film"):
            backbone.film.requires_grad_(True)

        self.model.rpn.requires_grad_(True)
        self.model.roi_heads.requires_grad_(True)
        backbone.fpn.requires_grad_(True)

        layers = self.backbone_stage_modules()
        names = ["conv1"]
        if stage >= 3:
            names.append("layer4")
        if stage >= 4:
            names.append("layer3")
        if stage >= 5:
            names += ["layer2", "layer1"]

        for name in names:
            for m in layers[name]:
                m.requires_grad_(True)
 
    def _replace_heads(self, num_classes: int) -> None:
        """Replace the box and mask predictors to output num_classes."""
        box_in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(box_in_features, num_classes)
 
        mask_in_features = self.model.roi_heads.mask_predictor.conv5_mask.in_channels
        mask_hidden_layers = 256
        self.model.roi_heads.mask_predictor = MaskRCNNPredictor(
            mask_in_features, mask_hidden_layers, num_classes)

    def forward(
        self,
        images: list[Tensor],
        resolutions: Tensor | None = None,
        targets: list[dict[str, Tensor]] | None = None) -> dict[str, Tensor] | list[dict[str, Tensor]]:
        """Run detector inference or return weighted training losses.

        Args:
            images: Input image tensors.
            resolutions: Normalized resolution feature for each image.
            targets: Optional object labels and masks for training.

        Returns:
            Training loss values or per-image detection predictions.
        """
        self.model.backbone.set_condition(resolutions)

        if self.training:
            loss_dict = self.model(images, targets)
 
            weighted = {
                k: v * self.loss_weights.get(k, 1.0) for k, v in loss_dict.items()
            }
            return weighted
 
        return self.model(images, targets)

# AI assistance with several refactors of dataset when changing augmentation and channel logic.
class MaskRCNNDataset(Dataset):
    """Loads .npz tiles as (image, target). The target holds boxes, labels, instance masks and normalised resolution."""

    # remove path checking for time optimisation
    def __init__(
        self,
        all_paths: Sequence[str | Path],
        norm_stats: dict[str, Any],
        augment: bool = True,
        min_instance_area: int = 25) -> None:
        """Initialize tile paths and training normalization settings."""

        self.augment = augment
        self.paths = all_paths
        self.min_instance_area = min_instance_area
        self.norm_stats = norm_stats
        self.seen_resolutions = []
        self.object_sizes = []
        self.real_object_diameters = []
        self.record_stats = True
        self.return_diagnostics = False

    def __len__(self) -> int:
        """Return the number of tile archives."""
        return len(self.paths)

    def _mask_to_instances(
        self, mask: np.ndarray) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Split a binary mask into instance boxes, labels, masks, and areas."""
        binary = mask > 0

        labelled, n = label(binary)
        objects = find_objects(labelled)

        instance_masks = []
        boxes = []
        areas = []

        for instance_id, slc in enumerate(objects, start=1):
            if slc is None:
                continue

            inst_mask = labelled == instance_id
            area = inst_mask.sum()

            if area < self.min_instance_area:
                continue

            y_slice, x_slice = slc
            y_min, y_max = y_slice.start, y_slice.stop
            x_min, x_max = x_slice.start, x_slice.stop

            if x_max <= x_min or y_max <= y_min:
                continue

            boxes.append([x_min, y_min, x_max, y_max])
            instance_masks.append(inst_mask.astype(np.uint8))
            areas.append(area)

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, mask.shape[0], mask.shape[1]), dtype=torch.uint8)
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.ones((len(boxes),), dtype=torch.int64)
            masks = torch.as_tensor(np.stack(instance_masks), dtype=torch.uint8)
            areas = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd = torch.zeros((len(boxes),), dtype=torch.int64)

        return boxes, labels, masks, areas, iscrowd

    def _crop_zoom(
        self, image: np.ndarray, mask: np.ndarray, res: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Randomly crop and resize an image and mask together."""
        h, w = mask.shape
        s = random.uniform(0.7, 0.9)
        ch, cw = int(h * s), int(w * s)
        y = random.randint(0, h - ch)
        x = random.randint(0, w - cw)

        image = image[:, y:y + ch, x:x + cw]
        mask = mask[y:y + ch, x:x + cw]

        image = np.stack([
            cv2.resize(np.ascontiguousarray(c), (w, h),
                       interpolation=cv2.INTER_LINEAR)
            for c in image
        ])
        mask = cv2.resize(np.ascontiguousarray(mask), (w, h),
                          interpolation=cv2.INTER_NEAREST)

        return image, mask, res * s
    
    # same augmentation changes as made in FPNCN
    def _spatial_augment(
        self, image: np.ndarray, mask: np.ndarray, res: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Apply the same random flips, rotation and crop-zoom to the image and mask. Crop-zoom also scales res."""
        image = image.copy()
        mask = mask.copy()
        
        if random.random() > 0.5:
            image = image[:, :, ::-1]
            mask = mask[:, ::-1]

        if random.random() > 0.5:
            image = image[:, ::-1, :]
            mask = mask[::-1, :]

        k = random.choice([0, 1, 2, 3])
        if k:
            image = np.rot90(image, k, axes=(1, 2))
            mask = np.rot90(mask, k)

        if random.random() < 0.5:
            image, mask, res = self._crop_zoom(image, mask, res)

        return (np.ascontiguousarray(image), np.ascontiguousarray(mask), res)

    @staticmethod
    def _augment_resolution(res_value: float) -> float:

        """Add Gaussian noise to the normalised log resolution, clipped to [0, 1]."""
        noise = np.random.normal(loc=0.0, scale=0.1)
        resolution_augmented = res_value + noise
        resolution_augmented = np.clip(resolution_augmented, 0.0, 1.0)
        return resolution_augmented
    

    def _normalise(
        self, image: np.ndarray, li: dict[str, int], band_indices: list[int]) -> np.ndarray:
        """Normalize and clip the four selected DEM feature bands."""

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


    def __getitem__(self, idx: int) -> tuple[Tensor, dict[str, Tensor]]:
        """Load a tile and return its image and detector targets."""
        path = self.paths[idx]
        d = np.load(path, allow_pickle=True)
        res = float(d['res'])

        if not np.isfinite(res) or res <= -1:
            raise ValueError(f"Invalid resolution in {path}: {res}")

        layer_names = list(d["layer_names"])
        li = {name: i for i, name in enumerate(layer_names)}
        band_indices = [li[b] for b in _BANDS_TO_LOAD]

        image = d["image"][band_indices].astype(np.float32)
        raw_labels = d["labels"]
        if raw_labels.ndim == 0:
            if raw_labels.item() is not None:
                raise ValueError(f"Expected a 2-D label mask in {path}, got a scalar.")
            mask = np.zeros(image.shape[1:], dtype=np.float32)
        else:
            mask = raw_labels.astype(np.float32)
            if mask.shape != image.shape[1:]:
                raise ValueError(
                    f"Label mask shape {mask.shape} does not match image shape "
                    f"{image.shape[1:]} in {path}."
                )

        if self.augment:
            # rotate / flip
            image, mask, res = self._spatial_augment(image, mask, res)

        res_value = np.log1p(res)  / np.log1p(self.norm_stats['max_res'])  # log scale and normalize to [0, 1]

        image = handle_outliers(image, li, band_indices)
        image = self._normalise(image, li, band_indices)
        if self.augment:
            res_value = self._augment_resolution(res_value)
        
        if not np.isfinite(image).all() or not np.isfinite(res_value):
            raise ValueError(f"Non-finite model input after preprocessing: {path}")

        boxes, labels, masks, areas, iscrowd = self._mask_to_instances(mask)

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": torch.tensor([idx]),
            "area": areas,
            "iscrowd": iscrowd,
            "resolution": torch.tensor([res_value], dtype=torch.float32)}
        if self.return_diagnostics:
            target["_physical_resolution"] = torch.tensor([res], dtype=torch.float32)
        
        real_object_diameter = np.sqrt(areas) * res 
        if self.record_stats:
            self.seen_resolutions.append(res_value)
            self.object_sizes.extend(np.sqrt(areas))
            self.real_object_diameters.append(real_object_diameter)

        image = torch.from_numpy(image)

        return image, target