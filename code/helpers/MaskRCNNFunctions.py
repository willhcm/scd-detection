import numpy as np
import torch
from collections import defaultdict
import math
import sys
import torch.nn as nn
from pathlib import Path
from torch.nn.modules.batchnorm import _BatchNorm
CODE_DIR = Path("../../../code").resolve()
sys.path.insert(0, str(CODE_DIR))
from modelling.ViT import DropPath
from torchvision.ops import box_iou

# AI assistance with:

# collate_fn. (didnt know what this was)
# maskRCNN evaluation metrics (IoU, F1 etc and definition of a 'matched object')
# training functionality (specifically fine-tuning and incremental unfreezing in rcnn_train.)

# Staged Mask R-CNN learning rates, increased 10x from the previous schedule.
STAGE_LRS = {
    1: {
        "rpn": 1e-3,
        "roi_heads":1e-3,
        "film": 1e-3,
        "fpn": 0.0,
        "layer4": 0.0,
        "layer3": 0.0,
        "layer2": 0.0,
        "layer1": 0.0,
        "conv1": 0.0,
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
        "conv1": 0.0,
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
        "conv1": 0.0,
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
        "conv1": 0.0,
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
        "conv1": 1e-5,
    }
}

def collate_fn(batch):
    """
    Custom collate function for PyTorch DataLoader to handle batches of data with varying sizes.
    Mask R-CNN instance segmentation requires a custom collate function to properly handle the variable number of instances per image."""
    return tuple(zip(*batch))

def object_f1_from_boxes(pred_boxes, gt_boxes, iou_thresh=0.5):
    n_pred, n_gt = len(pred_boxes), len(gt_boxes)
    if n_pred == 0 or n_gt == 0:
        return 0, n_pred, n_gt

    ious = box_iou(pred_boxes, gt_boxes)
    taken = torch.zeros(n_gt, dtype=torch.bool)
    tp = 0

    for i in range(n_pred):
        row = ious[i].masked_fill(taken, -1)
        j = row.argmax()
        if row[j] >= iou_thresh:
            taken[j] = True
            tp += 1

    return tp, n_pred - tp, n_gt - tp


def old_object_f1_from_boxes(pred_boxes, gt_boxes, iou_thresh=0.3):
    n_pred, n_gt = len(pred_boxes), len(gt_boxes)
    if n_pred == 0 or n_gt == 0:
        return 0, n_pred, n_gt

    ious = box_iou(pred_boxes, gt_boxes)
    taken = torch.zeros(n_gt, dtype=torch.bool, device=ious.device)
    tp = 0

    for i in range(n_pred):
        row = ious[i].masked_fill(taken, -1)
        j = row.argmax()
        if row[j] >= iou_thresh:
            taken[j] = True
            tp += 1
            continue

        # no IoU match, try centroid inside an unmatched gt box
        x1, y1, x2, y2 = pred_boxes[i]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        inside = (
            (gt_boxes[:, 0] <= cx) & (cx <= gt_boxes[:, 2])
            & (gt_boxes[:, 1] <= cy) & (cy <= gt_boxes[:, 3])
            & ~taken
        )
        if inside.any():
            taken[inside.nonzero()[0, 0]] = True
            tp += 1

    return tp, n_pred - tp, n_gt - tp

def merge_masks(masks, h, w):
    # union of instance masks -> single binary mask
    if masks.shape[0] == 0:
        return torch.zeros((h, w), dtype=torch.bool)
    return masks.any(dim=0)


_MASK_AP_BYTE_POPCOUNT = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, None], axis=1
).sum(axis=1)


def _mask_average_precision_101(scores, true_positives, num_ground_truth):
    if num_ground_truth == 0 or not scores:
        return 0.0

    order = np.argsort(-np.asarray(scores), kind="stable")
    true_positives = np.asarray(true_positives, dtype=np.float64)[order]
    false_positives = 1.0 - true_positives
    cumulative_true_positives = np.cumsum(true_positives)
    cumulative_false_positives = np.cumsum(false_positives)
    recalls = cumulative_true_positives / num_ground_truth
    precisions = cumulative_true_positives / (
        cumulative_true_positives + cumulative_false_positives
    )
    precision_envelope = np.maximum.accumulate(precisions[::-1])[::-1]

    interpolated_precisions = [
        precision_envelope[recalls >= recall].max()
        if np.any(recalls >= recall)
        else 0.0
        for recall in np.linspace(0.0, 1.0, 101)
    ]
    return float(np.mean(interpolated_precisions))


def evaluate_maskrcnn_metrics(model, val_loader, device, mask_thresh=0.5, score_thresh=0.5):
    model.eval()
    non_blocking = torch.device(device).type == "cuda"

    tp = fp = fn = 0           # object level
    ptp = pfp = pfn = 0        # pixel level, global counts
    box_ious = []
    old_tp = old_fp = old_fn = 0   # object level, old definition
    ap_scores = []
    ap_true_positives = []
    ap_num_ground_truth = 0
    roi_heads = model.model.roi_heads
    previous_score_thresh = roi_heads.score_thresh
    roi_heads.score_thresh = 0.0

    try:
        with torch.no_grad():
            for images, targets in val_loader:
                res = torch.stack([t["resolution"] for t in targets]).to(
                    device,
                    non_blocking=non_blocking,
                )
                outputs = model(
                    [
                        im.to(device, non_blocking=non_blocking)
                        for im in images
                    ],
                    resolutions=res,
                )

                for image, out, tgt in zip(images, outputs, targets):
                    h, w = image.shape[-2:]

                    all_pred_scores = out["scores"].detach().cpu()
                    all_pred_masks = out["masks"].detach().cpu()[:, 0] >= mask_thresh
                    gt_masks = tgt["masks"].detach().cpu().bool()

                    pred_masks_flat = all_pred_masks.flatten(1).numpy()
                    gt_masks_flat = gt_masks.flatten(1).numpy()
                    pred_masks_packed = np.packbits(pred_masks_flat, axis=1)
                    gt_masks_packed = np.packbits(gt_masks_flat, axis=1)
                    pred_mask_areas = pred_masks_flat.sum(axis=1)
                    gt_mask_areas = gt_masks_flat.sum(axis=1)
                    matched_gt = np.zeros(len(gt_masks), dtype=bool)
                    ap_num_ground_truth += len(gt_masks)

                    pred_scores_np = all_pred_scores.numpy()
                    for pred_index in np.argsort(-pred_scores_np, kind="stable"):
                        ap_scores.append(float(pred_scores_np[pred_index]))
                        if len(gt_masks) == 0:
                            ap_true_positives.append(False)
                            continue

                        intersections = _MASK_AP_BYTE_POPCOUNT[
                            np.bitwise_and(
                                gt_masks_packed,
                                pred_masks_packed[pred_index],
                            )
                        ].sum(axis=1)
                        unions = pred_mask_areas[pred_index] + gt_mask_areas - intersections
                        mask_ious = np.divide(
                            intersections,
                            unions,
                            out=np.zeros_like(intersections, dtype=np.float64),
                            where=unions > 0,
                        )
                        mask_ious[matched_gt] = -1.0
                        best_gt = int(mask_ious.argmax())
                        is_true_positive = mask_ious[best_gt] >= 0.5
                        ap_true_positives.append(bool(is_true_positive))
                        if is_true_positive:
                            matched_gt[best_gt] = True

                    keep = all_pred_scores >= score_thresh
                    pred_boxes = out["boxes"].detach().cpu()[keep]
                    gt_boxes = tgt["boxes"].detach().cpu()
                    pred_masks = all_pred_masks[keep]

                    if len(pred_boxes) and len(gt_boxes):
                        # best-matching gt for each kept prediction
                        box_ious.extend(box_iou(pred_boxes, gt_boxes).max(dim=1).values.tolist())

                    a, b, c = object_f1_from_boxes(pred_boxes, gt_boxes, iou_thresh=0.5)
                    tp += a
                    fp += b
                    fn += c

                    x, y, z = old_object_f1_from_boxes(pred_boxes, gt_boxes, iou_thresh=0.3)
                    old_tp += x
                    old_fp += y
                    old_fn += z

                    pred = merge_masks(pred_masks, h, w)
                    gt = merge_masks(gt_masks, h, w)

                    ptp += (pred & gt).sum().item()
                    pfp += (pred & ~gt).sum().item()
                    pfn += (~pred & gt).sum().item()
    finally:
        roi_heads.score_thresh = previous_score_thresh

    eps = 1e-8

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * tp / (2 * tp + fp + fn + eps)

    p_precision = ptp / (ptp + pfp + eps)
    p_recall = ptp / (ptp + pfn + eps)
    p_f1 = 2 * ptp / (2 * ptp + pfp + pfn + eps)
    pixel_iou = ptp / (ptp + pfp + pfn + eps)

    old_f1 = 2 * old_tp / (2 * old_tp + old_fp + old_fn + eps)

    mean_box_iou = float(np.mean(box_ious)) if box_ious else 0.0
    mask_ap50 = _mask_average_precision_101(
        ap_scores,
        ap_true_positives,
        ap_num_ground_truth,
    )

    return (
        precision,
        recall,
        f1,
        pixel_iou,
        p_precision,
        p_recall,
        p_f1,
        mean_box_iou,
        old_f1,
        mask_ap50,
    )

# ai assistance with mask rcnn train functionality and helper functions. original code repo from paper is hard to understand
# ChatGPT and Claude Sonnet 5 used - whenever I have said AI is used its these models.


def build_staged_optimizer(model, weight_decay=1e-4):
    """
    Builds an AdamW optimizer with different learning rates for different parts of the Mask R-CNN model.
    This allows for staged training where different components of the model can be fine-tuned at different learning rates.
    """
    stage_modules = model.backbone_stage_modules()
    return torch.optim.AdamW(
        [
            {
                "name": "rpn",
                "params": model.model.rpn.parameters(),
                "lr": 1e-3,
            },
            {
                "name": "film",
                "params": model.model.backbone.film.parameters(),
                "lr": 1e-3,
            },
            {
                "name": "roi_heads",
                "params": model.model.roi_heads.parameters(),
                "lr": 1e-3,
            },
            {
                "name": "fpn",
                "params": model.model.backbone.fpn.parameters(),
                "lr": 0.0,
            },
            {
                "name": "layer4",
                "params": [
                    parameter
                    for module in stage_modules["layer4"]
                    for parameter in module.parameters()
                ],
                "lr": 0.0,
            },
            {
                "name": "layer3",
                "params": [
                    parameter
                    for module in stage_modules["layer3"]
                    for parameter in module.parameters()
                ],
                "lr": 0.0,
            },
            {
                "name": "layer2",
                "params": [
                    parameter
                    for module in stage_modules["layer2"]
                    for parameter in module.parameters()
                ],
                "lr": 0.0,
            },
            {
                "name": "layer1",
                "params": [
                    parameter
                    for module in stage_modules["layer1"]
                    for parameter in module.parameters()
                ],
                "lr": 0.0,
            },
            {
                "name": "conv1",
                "params": [
                    parameter
                    for module in stage_modules["conv1"]
                    for parameter in module.parameters()
                ],
                "lr": 0.0,
            },
        ],
        weight_decay=weight_decay,
    )

def apply_training_stage(model, optimizer, stage):
    """
    Applies a specific training stage to the Mask R-CNN model.
    """
    model.set_training_stage(stage)

    lrs = STAGE_LRS[stage]

    for group in optimizer.param_groups:
        group["lr"] = lrs[group["name"]]

    print(f"Applied training stage {stage}")
    for group in optimizer.param_groups:
        n_trainable = sum(
            parameter.numel()
            for parameter in group["params"]
            if parameter.requires_grad
        )
        print(
            f"  {group['name']:8s} "
            f"lr={group['lr']:.2e}, "
            f"trainable={n_trainable:,}"
        )


_NOISY = (_BatchNorm, nn.Dropout, nn.MultiheadAttention, DropPath)


@torch.no_grad()
def val_loss(model, loader, device):
    """Validation loss, computed in train mode so the detector returns losses.

    BatchNorm, dropout and drop path are switched to eval so validation
    doesn't touch running stats or add noise.
    """
    device = torch.device(device)
    non_blocking = device.type == "cuda"
    was_training = model.training

    model.train()
    for m in model.modules():
        if isinstance(m, _NOISY):
            m.eval()

    fork_devices = [device.index or 0] if device.type == "cuda" else []
    total, n = 0.0, 0
    parts = {}

    try:
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(0)
            for imgs, targets in loader:
                imgs = [i.to(device, non_blocking=non_blocking) for i in imgs]
                resolutions = torch.stack(
                    [t["resolution"] for t in targets]
                ).to(device, non_blocking=non_blocking)
                targets = [
                    {k: v.to(device, non_blocking=non_blocking) for k, v in t.items()}
                    for t in targets
                ]

                losses = model(imgs, resolutions, targets)
                bs = len(imgs)
                total += sum(losses.values()).item() * bs
                n += bs
                for k, v in losses.items():
                    parts[k] = parts.get(k, 0.0) + v.item() * bs
    finally:
        model.train(was_training)

    if n == 0:
        raise RuntimeError("Validation loader is empty")
    return total / n, {k: v / n for k, v in parts.items()}


def stage_lr(stage, name, frac, final_scale=0.1):
    start = STAGE_LRS[stage][name]
    if start == 0.0:
        return 0.0
    # decay toward whatever the next stage uses; last stage just fades out
    end = STAGE_LRS.get(stage + 1, {}).get(name, start * final_scale)
    return end + (start - end) * 0.5 * (1 + math.cos(math.pi * frac))


def set_stage_progress(optimizer, stage, frac):
    for group in optimizer.param_groups:
        group["lr"] = stage_lr(stage, group["name"], frac)