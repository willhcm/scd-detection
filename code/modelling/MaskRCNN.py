from pathlib import Path
import sys
from collections import OrderedDict

from matplotlib import image

CODE_DIR = Path("../../code").resolve()
sys.path.insert(0, str(CODE_DIR))

from torchvision.models.detection import maskrcnn_resnet50_fpn
import torch.nn as nn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool
import torch
from torch.utils.data import Dataset
import random
import numpy as np
from scipy.ndimage import label, find_objects
import cv2
from tqdm.auto import tqdm
from modelling.helpers import calculate_hillshade
from modelling.ViT import ViTBackboneBody, ViTEncoder

from functools import partial
from torchvision.models.detection.rpn import RPNHead
from torchvision.models.detection.faster_rcnn import FastRCNNConvFCHead
from torchvision.models.detection.mask_rcnn import MaskRCNNHeads


_BANDS_TO_LOAD = ['DEM', 'DEM_SLOPE', 'RR', 'LAPLACE']

# ChatGPT assistance with FiLM encodings for resolution
# specifically with incorporation into pre-existing MaskRCNN wrapper and condition-setting for forward()
# actual film module
class ResolutionFiLM(nn.Module):
    """
    Generates per-channel gamma/beta from a scalar resolution value.

    Feature Linear Modulation.
    """

    def __init__(self, out_channels=256, hidden=64):
        super().__init__()
        self.gen = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_channels * 2),
        )
        self.out_channels = out_channels

        nn.init.zeros_(self.gen[-1].weight)
        nn.init.zeros_(self.gen[-1].bias)

    def forward(self, cond):
        gamma, beta = self.gen(cond).chunk(2, dim=1)
        return gamma, beta

# encodes film resolutions into backbone features, so that the RPN and ROI heads can be conditioned on resolution.
class FiLMBackbone(nn.Module):
    """
    Wraps torchvision's BackboneWithFPN so every FPN level gets modulated
    by a resolution conditioning vector before being handed to the RPN/ROI heads.
    Actual implementation of FiLM onto backbone features. Embeds the resolution of the input image, allowing the model to adapt predictions based on this context.
    """

    def __init__(self, backbone_with_fpn, encode_resolution=True):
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

    def set_condition(self, cond):
        # cond: (B, 1) tensor, same device + batch order as the images
        self._cond = cond

    def forward(self, x):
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


def create_convnextv2_tiny_encoder(in_channels=4):
    import timm

    return timm.create_model(
        "convnextv2_tiny",
        pretrained=False,
        in_chans=in_channels,
        features_only=True,
        out_indices=(0, 1, 2, 3),
    )


class ConvNeXtV2FPN(nn.Module):
    def __init__(self, in_channels=4, out_channels=256):
        super().__init__()
        self.body = create_convnextv2_tiny_encoder(in_channels)
        self.fpn = FeaturePyramidNetwork(
            self.body.feature_info.channels(),
            out_channels,
            extra_blocks=LastLevelMaxPool(),
        )
        self.out_channels = out_channels

    def forward(self, x):
        features = self.body(x)
        features = OrderedDict(
            (str(index), feature) for index, feature in enumerate(features)
        )
        return self.fpn(features)


class ViTFPN(nn.Module):
    def __init__(
        self,
        in_channels=4,
        out_channels=256,
        patch_size=16,
        embed_dim=192,
        depth=12,
        num_heads=3,
        drop_path_rate=0.2,
        image_size=800):

        super().__init__()
        self.body = ViTBackboneBody(
            ViTEncoder(
                in_channels=in_channels,
                patch_size=patch_size,
                embed_dim=embed_dim,
                depth=depth,
                num_heads=num_heads,
                drop_path_rate=drop_path_rate,
                image_size=image_size,
            )
        )
        self.fpn = FeaturePyramidNetwork(
            [self.body.encoder.embed_dim] * 4,
            out_channels,
            extra_blocks=LastLevelMaxPool(),
        )
        self.out_channels = out_channels

    def forward(self, x):
        return self.fpn(self.body(x))


class MaskRCNN(nn.Module):
    """
    Wrapper around torchvision's Mask R-CNN model.
    Includes custom modifications to allow for FiLM conditioning on resolution and custom anchor sizes/aspect ratios.
    """

    def __init__(
        self,
        num_classes=2,
        pretrained=False,
        backbone_name="resnet50",
        vit_patch_size=16,
        vit_embed_dim=192,
        vit_depth=12,
        vit_num_heads=3,
        vit_drop_path_rate=0.2,
        upgrade_heads=False,
        image_size=800, 
        encode_resolution=True):

        super().__init__()

        if backbone_name not in {"resnet50", "convnextv2_tiny", "vit"}:
            raise ValueError(f"Unsupported Mask R-CNN backbone: {backbone_name}")
        if pretrained and backbone_name != "resnet50":
            raise ValueError(
                "TorchVision detection weights are only supported with the ResNet-50 backbone.")
        if image_size < 1:
            raise ValueError("image_size must be positive")
        if backbone_name == "vit":
            if vit_patch_size < 1:
                raise ValueError("vit_patch_size must be positive")
            if image_size % vit_patch_size:
                raise ValueError(
                    "image_size must be divisible by vit_patch_size for ViT"
                )

        # changed proposal thresholds 
        weights = "DEFAULT" if pretrained else None
        self.model = maskrcnn_resnet50_fpn(
            weights=weights,
            weights_backbone="DEFAULT" if pretrained else None)
        
        self.model.transform.min_size = (image_size,)
        self.model.transform.max_size = image_size

        self.in_channels = 4
        self.backbone_name = backbone_name
        loss_weights = {'loss_classifier': 2.0, 'loss_box_reg': 1.0, 'loss_mask': 1.0, 'loss_objectness': 1.5, 'loss_rpn_box_reg': 1.0}

        self.pretrained = pretrained
 
        if backbone_name == "convnextv2_tiny":
            self.model.backbone = FiLMBackbone(
                ConvNeXtV2FPN(in_channels=self.in_channels))
            if upgrade_heads:
                self._upgrade_heads()
            
        elif backbone_name == "vit":
            self.model.backbone = FiLMBackbone(
                ViTFPN(
                    in_channels=self.in_channels,
                    patch_size=vit_patch_size,
                    embed_dim=vit_embed_dim,
                    depth=vit_depth,
                    num_heads=vit_num_heads,
                    drop_path_rate=vit_drop_path_rate,
                    image_size=image_size), 
                    encode_resolution=encode_resolution)
            
            if upgrade_heads:
                self._upgrade_heads()

        else:
            self._replace_input_conv(self.in_channels)
            self.model.backbone = FiLMBackbone(self.model.backbone)

        self.model.transform.image_mean = [0.0] * self.in_channels
        self.model.transform.image_std = [1.0] * self.in_channels
        self._replace_heads(num_classes)

        # multiplies each named loss the model returns
        self.loss_weights = loss_weights or {}

        self.set_training_stage(stage=1)

    def _upgrade_heads(self):
        gn = partial(nn.GroupNorm, 32)
        rpn = self.model.rpn
        num_anchors = rpn.head.cls_logits.out_channels

        # two convs in the RPN head instead of one
        rpn.head = RPNHead(256, num_anchors, conv_depth=2)

        # four conv+norm layers, then one fc, in the box head
        self.model.roi_heads.box_head = FastRCNNConvFCHead(
            (256, 7, 7), [256] * 4, [1024], norm_layer=gn
        )

        # normalised mask head
        self.model.roi_heads.mask_head = MaskRCNNHeads(256, [256] * 4, 1, norm_layer=gn)
        

    def backbone_stage_modules(self):
        body = self.model.backbone.body
        if self.backbone_name == "convnextv2_tiny":
            return {
                "conv1": (body.stem_0, body.stem_1),
                "layer1": (body.stages_0,),
                "layer2": (body.stages_1,),
                "layer3": (body.stages_2,),
                "layer4": (body.stages_3,),
            }
        if self.backbone_name == "vit":
            encoder = body.encoder
            blocks = list(encoder.blocks)
            quarter = max(1, len(blocks) // 4)
            return {
                "conv1": (encoder.patch_embed,),
                "layer1": tuple(blocks[:quarter]),
                "layer2": tuple(blocks[quarter:2 * quarter]),
                "layer3": tuple(blocks[2 * quarter:3 * quarter]),
                "layer4": (*blocks[3 * quarter:], encoder.norm),
            }
        return {
            "conv1": (body.conv1,),
            "layer1": (body.layer1,),
            "layer2": (body.layer2,),
            "layer3": (body.layer3,),
            "layer4": (body.layer4,),
        }

    def set_training_stage(self, stage):
        """
        Sets which parts of the model are trainable based on the training stage.
        Stage 1: Train RPN, ROI heads, and new input conv.
        Stage 2: Unfreeze FPN.
        Stage 3: Unfreeze layer4 of the ResNet backbone.
        Stage 4: Unfreeze layer3 of the ResNet backbone.
        Stage 5: Unfreeze all layers of the backbone.
        For ViT, all layers are trainable from the start.
        """

        if stage == 'ViT' or stage == 'ConvNeXt':
            for p in self.model.parameters():
                p.requires_grad = True
            return

        if not self.pretrained:
            pass

        # Freeze backbone.
        for parameter in self.model.backbone.parameters():
            parameter.requires_grad = False

        for parameter in self.model.backbone.film.parameters():
            parameter.requires_grad = True
        if self.backbone_name == "vit":
            for parameter in self.model.backbone.body.levels.parameters():
                parameter.requires_grad = True

        # Heads always train.
        for parameter in self.model.rpn.parameters():
            parameter.requires_grad = True

        for parameter in self.model.roi_heads.parameters():
            parameter.requires_grad = True

        if stage >= 2:
            # Adapt the feature pyramid.
            for parameter in self.model.backbone.fpn.parameters():
                parameter.requires_grad = True

        unfreeze = []
        if stage >= 3:
            unfreeze.append("layer4")
        if stage >= 4:
            unfreeze.append("layer3")
        if stage >= 5:
            for parameter in self.model.parameters():
                parameter.requires_grad = True

    def _replace_input_conv(self, in_channels):
        """
        Replaces the first convolutional layer of the backbone to accept a different number of input channels."""
        old_conv = self.model.backbone.body.conv1

        new_conv = nn.Conv2d(
            in_channels,
            old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False)

        with torch.no_grad():
            if in_channels == 3:
                new_conv.weight.copy_(old_conv.weight)
            else:
                # Average RGB filters, then repeat for all input channels.
                mean_weight = old_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight.copy_(mean_weight.repeat(1, in_channels, 1, 1))

        self.model.backbone.body.conv1 = new_conv
 
    def _replace_heads(self, num_classes):
        """
        Replaces the classification and mask heads of the model to predict a different number of classes.
        """
        box_in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = FastRCNNPredictor(box_in_features, num_classes)
 
        mask_in_features = self.model.roi_heads.mask_predictor.conv5_mask.in_channels
        mask_hidden_layers = 256
        self.model.roi_heads.mask_predictor = MaskRCNNPredictor(
            mask_in_features, mask_hidden_layers, num_classes)

    def forward(self, images, resolutions= None , targets=None):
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
    """
    A PyTorch Dataset class for loading and preprocessing data for Mask R-CNN training.
    Each item in the dataset consists of an image, target dictionary, and resolution value.
    The target dictionary contains bounding boxes, labels, masks, and other relevant information."""

    # remove path checking for time optimisation
    def __init__(self, all_paths, norm_stats, augment=True, min_instance_area=25,):

        self.augment = augment
        self.paths = all_paths
        self.min_instance_area = min_instance_area
        self.norm_stats = norm_stats
        self.seen_resolutions = []
        self.object_sizes = []
        self.real_object_diameters = []
        self.record_stats = True
        self.return_diagnostics = False

    def __len__(self):
        return len(self.paths)

    def _mask_to_instances(self, mask):
        """
        Converts a binary mask into instance masks, bounding boxes, and other relevant information.
        Returns a tuple of (boxes, labels, masks, areas, iscrowd)."""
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

    def _crop_zoom(self, image, mask, res):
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
    def _spatial_augment(self, image, mask, res):
        """
        Apply identical spatial transformations to every channel and the mask.
        """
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

    def handle_outliers(self, image, li, band_indices):
        """
        Handle outliers in the DEM, Slope, RR, and Laplace bands
        by clipping to the 0.5th and 99.5th percentiles.

        Non-finite values are replaced with the median of the
        respective band.
        """
        for band in ['DEM', 'DEM_SLOPE', 'RR', 'LAPLACE']:
            band_index = band_indices.index(li[band])
            band_data = image[band_index]

            valid = np.isfinite(band_data)

            if not valid.any():
                raise ValueError(f"{band} contains no finite pixels")

            valid_data = band_data[valid]

            fill_value = np.median(valid_data)
            lo, hi = np.percentile(valid_data, [1, 99])

            band_data = np.where(valid, band_data, fill_value)
            band_data = np.clip(band_data, lo, hi)

            image[band_index] = band_data

        return image

    @staticmethod
    def _augment_resolution(res_value):

        """
        Augment the resolution value by adding Gaussian noise. resolution in log space prior to augmentation.
        """
        noise = np.random.normal(loc=0.0, scale=0.1)
        resolution_augmented = res_value + noise
        resolution_augmented = np.clip(resolution_augmented, 0.0, 1.0)
        return resolution_augmented
    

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


    def __getitem__(self, idx):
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

        image = self.handle_outliers(image, li, band_indices)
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