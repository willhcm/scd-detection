# Baseline Mask R-CNN models for SCD candidate proposal and classification. These are models used for comparison with the proposed Mask R-CNN model.

import torch
import torch.nn as nn
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
import segmentation_models_pytorch as smp
import torch.nn.functional as F
from scipy import ndimage
import sys
from pathlib import Path
CODE_DIR = Path("../../code").resolve()
sys.path.insert(0, str(CODE_DIR))
from modelling.Trainer import Trainer
from modelling.MaskRCNN import MaskRCNN

class MaskRCNNBaseline(nn.Module):
    backbone_name = "resnet50"
    set_training_stage = MaskRCNN.set_training_stage
    backbone_stage_modules = MaskRCNN.backbone_stage_modules

    def __init__(self, num_classes=2, staged=True, in_channels=4, image_size=800):
        super().__init__()
        self.in_channels = in_channels
        self.staged = staged

        self.model = maskrcnn_resnet50_fpn(
            weights="DEFAULT" if staged else None,
            weights_backbone=None,
            trainable_backbone_layers=5 if staged else None,
            min_size=image_size,
            max_size=image_size,
            # the dataset already normalises
            image_mean=[0.0] * in_channels,
            image_std=[1.0] * in_channels)
        
        self._replace_heads(num_classes)
        self._replace_input_conv(in_channels)
        self.model.backbone.film = nn.Identity()

        print(f'Initialised with weights {"from ImageNet" if staged else "randomly"} and {in_channels} input channels.')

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
        
    def forward(self, images, resolutions=None, targets=None):
        return self.model(images, targets)

# accepts instances and converts to semantic masks for prediction, then 
# converts to instances after prediction to use same dataloader and evaluation logic as the Mask R-CNN to ensure fair comparison.
class UNetBaseline(nn.Module):
    def __init__(self, num_classes=2, in_channels=4):
        super().__init__()
        self.in_channels = in_channels
        self.staged = False
        self.model = smp.Unet("resnet50", encoder_weights=None,
                              in_channels=in_channels, classes=num_classes)
        self.dice = smp.losses.DiceLoss(mode="multiclass")

    def forward(self, images, resolutions=None, targets=None):
        x = torch.stack(list(images))
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % 32, 0, -h % 32))
        logits = self.model(x)[..., :h, :w]

        if not self.training:
            return [self._to_instances(p) for p in logits.softmax(1)]

        y = torch.stack([self._semantic_mask(t, (h, w)) for t in targets])
        return {"loss_ce": F.cross_entropy(logits, y),
                "loss_dice": self.dice(logits, y)}

    def _semantic_mask(self, target, size):
        out = target["labels"].new_zeros(size)
        for mask, label in zip(target["masks"], target["labels"]):
            out[mask.bool()] = label
        return out

    def _to_instances(self, probs):
        pred = probs.argmax(0).cpu().numpy()
        boxes, labels, scores, masks = [], [], [], []

        for c in range(1, probs.shape[0]):
            blobs, _ = ndimage.label(pred == c)
            for i, (ys, xs) in enumerate(ndimage.find_objects(blobs), start=1):
                mask = torch.from_numpy(blobs == i).to(probs.device)
                boxes.append([xs.start, ys.start, xs.stop, ys.stop])
                labels.append(c)
                scores.append(probs[c][mask].mean())
                masks.append((probs[c] * mask)[None])

        return {
            "boxes": probs.new_tensor(boxes).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.long, device=probs.device),
            "scores": torch.stack(scores) if scores else probs.new_zeros(0),
            "masks": torch.stack(masks) if masks else probs.new_zeros((0, 1, *probs.shape[-2:])),
        }


class BaselineTrainer(Trainer):
    def __init__(self, root, device, model_type, image_size=800):
        if model_type not in ("maskrcnn", "unet"):
            raise ValueError(f"Unknown model type: {model_type}")
        super().__init__(root, device, staged=model_type == "maskrcnn", image_size=image_size)
        self.model_type = model_type

    def build_model(self):
        if self.model_type == "unet":
            return UNetBaseline()
        return MaskRCNNBaseline(staged=self.staged, image_size=self.image_size)

    def build_optimizer(self, model, epochs, backbone_lr, head_lr):
        if self.model_type == "maskrcnn":
            return super().build_optimizer(model, epochs, backbone_lr, head_lr)

        optimizer = torch.optim.AdamW(model.parameters(), lr=head_lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        return optimizer, scheduler

    def save_model(self, state, out_path, folded_out_region):
        torch.save({"model_state_dict": state,
                    "norm_stats": self.dset.normalization_stats,
                    "folded_out_region": folded_out_region,
                    "model_type": self.model_type},
                    out_path / f"{self.model_type}_baseline.pt")

def load_baseline(model_type, staged=True):
    if model_type == "unet":
        return UNetBaseline()
    return MaskRCNNBaseline(staged=staged)