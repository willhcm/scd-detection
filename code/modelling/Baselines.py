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
from modelling.MaskRCNN import MaskRCNN
import math
import numpy as np
from tqdm import tqdm
from loaders.DatasetTools import DatasetWrapper
from helpers.MaskRCNNFunctions import (FP_GRID, RECALL_GRID, build_staged_optimizer,
                                       evaluate_maskrcnn_metrics, val_loss)


BASELINE_STAGED_LRS = {
    1: {
        "rpn": 1e-3,
        "roi_heads":1e-3,
        "film": 1e-3,
        "fpn": 0.0,
        "layer4": 0.0,
        "layer3": 0.0,
        "layer2": 0.0,
        "layer1": 0.0,
        "conv1": 1e-4,
    },
    2: {
        "rpn": 5e-4,
        "roi_heads": 5e-4,
        "film": 5e-4,
        "fpn": 1e-4,
        "layer4": 0.0,
        "layer3": 0.0,
        "layer2": 0.0,
        "layer1": 0.0,
        "conv1": 1e-4,
    },
    3: {
        "rpn": 1e-4,
        "roi_heads": 1e-4,
        "film": 1e-4,
        "fpn": 1e-5,
        "layer4": 1e-4,
        "layer3": 0.0,
        "layer2": 0.0,
        "layer1": 0.0,
        "conv1": 1e-5,
    },
    4: {
        "rpn": 1e-5,
        "roi_heads": 1e-5,
        "film": 1e-5,
        "fpn": 1e-6,
        "layer4": 1e-5,
        "layer3": 1e-5,
        "layer2": 0.0,
        "layer1": 0.0,
        "conv1": 1e-5,
    },

    5: {
        "rpn": 1e-5,
        "roi_heads": 1e-5,
        "film": 1e-5,
        "fpn": 1e-6,
        "layer4": 1e-5,
        "layer3": 1e-5,
        "layer2": 1e-5,
        "layer1": 1e-5,
        "conv1": 1e-6,
    }
}


STAGE_STARTS = {1: 0, 2: 35, 3: 60, 4: 80, 5: 100}
METRICS = {"val_precisions": "object_precision", "val_recalls": "object_recall",
           "val_f1s": "object_f1", "val_ious": "pixel_iou",
           "pixel_precisions": "pixel_precision", "pixel_recalls": "pixel_recall",
           "pixel_f1s": "pixel_f1", "bbox_ious": "mean_box_iou", "Mask AP50": "mask_ap50"}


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
            "masks": torch.stack(masks) if masks else probs.new_zeros((0, 1, *probs.shape[-2:]))}


class BaselineTrainer:
    def __init__(self, root, device, model_type, image_size=800):
        if model_type not in ("maskrcnn", "unet"):
            raise ValueError(f"Unknown model type: {model_type}")
        self.dset = DatasetWrapper(root, seed=42)
        self.device = torch.device(device)
        self.model_type = model_type
        self.image_size = image_size
        torch.manual_seed(42)
        np.random.seed(42)

    def _set_stage(self, optimizer, t, epochs):
        """t is the fractional epoch."""
        stage = max(s for s, start in STAGE_STARTS.items() if t >= start)
        start, end = STAGE_STARTS[stage], STAGE_STARTS.get(stage + 1, epochs)
        cos = 0.5 * (1 + math.cos(math.pi * (t - start) / (end - start)))

        for group in optimizer.param_groups:
            lr = BASELINE_STAGED_LRS[stage][group["name"]]
            next_lr = BASELINE_STAGED_LRS.get(stage + 1, {}).get(group["name"], 0.1 * lr)
            group["lr"] = next_lr + (lr - next_lr) * cos if lr else 0.0
            for p in group["params"]:
                p.requires_grad_(lr > 0)

    def report_lrs(self, optimizer):
        return {group["name"]: group["lr"] for group in optimizer.param_groups}

    def train_fold(self, folded_out_region, out_path, epochs=120, batch_size=8,
                   random_train=True, test_size=0.2, num_workers=4):
        train_loader, val_loader = self.dset.get_loaders(
            folded_out_region, batch_size, random_train=random_train, test_size=test_size,
            num_workers=num_workers, pin_memory=self.device.type == "cuda")
        train_loader.dataset.record_stats = False
        val_loader.dataset.record_stats = False

        staged = self.model_type == "maskrcnn"
        if staged:
            model = MaskRCNNBaseline(staged=True, image_size=self.image_size).to(self.device)
            optimizer = build_staged_optimizer(model, weight_decay=1e-4)
        else:
            model = UNetBaseline().to(self.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

        history = {k: [] for k in ["train_losses", "val_losses", *METRICS]}
        best_ap, best_epoch, best_state, best_curves = -1.0, -1, None, {}
        patience = epochs if staged else 30

        for epoch in range(epochs):
            model.train()
            total = 0.0

            if staged and epoch in STAGE_STARTS.values():
                self._set_stage(optimizer, epoch, epochs)
                for g in optimizer.param_groups:
                    n = sum(p.numel() for p in g["params"] if p.requires_grad)
                    print(f"  {g['name']:9s} lr={g['lr']:.2e} trainable={n:,}")

            for i, (images, targets) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")):
                if staged:
                    self._set_stage(optimizer, epoch + i / len(train_loader), epochs)

                images = [img.to(self.device) for img in images]
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

                loss = sum(model(images, targets=targets).values())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total += loss.item()

            if not staged:
                scheduler.step()

            v_loss, _ = val_loss(model, val_loader, self.device)
            metrics = evaluate_maskrcnn_metrics(model, val_loader, self.device)

            history["train_losses"].append(total / len(train_loader))
            history["val_losses"].append(v_loss)
            for key, name in METRICS.items():
                history[key].append(metrics[name])

            print(f"Epoch {epoch+1:03d} | train {history['train_losses'][-1]:.4f} | val {v_loss:.4f} | "
                  f"AP50 {metrics['mask_ap50']:.4f} | IoU {metrics['pixel_iou']:.4f} | "
                  f"F1 {metrics['object_f1']:.4f}", flush=True)

            if metrics["mask_ap50"] > best_ap:
                best_ap, best_epoch = metrics["mask_ap50"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_curves = {k: metrics[k] for k in ("froc_recall", "pr_precision")}
            elif epoch - best_epoch >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

        results = {**history, **best_curves, "best_ap": best_ap, "best_epoch": best_epoch,
                   "fp_grid": FP_GRID, "recall_grid": RECALL_GRID}
        np.savez_compressed(out_path / f"training_metrics_fold_{folded_out_region}.npz", **results)
        torch.save({"model_state_dict": best_state,
                    "norm_stats": self.dset.normalization_stats,
                    "folded_out_region": folded_out_region,
                    "model_type": self.model_type},
                   out_path / f"{self.model_type}_baseline.pt")

        return results, best_state

def load_baseline(model_type, staged=True):
    if model_type == "unet":
        return UNetBaseline()
    return MaskRCNNBaseline(staged=staged)