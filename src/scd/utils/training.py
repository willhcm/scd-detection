import numpy as np # pyright: ignore[reportMissingImports]
import torch # pyright: ignore[reportMissingImports]
from collections import defaultdict
import math
import sys
from collections.abc import Sequence
from typing import Any
import torch.nn as nn # pyright: ignore[reportMissingImports]
from pathlib import Path
from torch.nn.modules.batchnorm import _BatchNorm # pyright: ignore[reportMissingImports]
CODE_DIR = Path("../../../code").resolve()
sys.path.insert(0, str(CODE_DIR))
from scd.modelling.vit import DropPath
from torchvision.ops import box_iou # pyright: ignore[reportMissingImports]


# Staged Mask R-CNN learning rates, increased 10x from the previous schedule.
STAGE_LRS = {
    1: {
        "rpn": 1e-3,
        "roi_heads":1e-3,
        "film": 1e-3,
        "fpn": 1e-3,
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
        "fpn": 5e-4,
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
        "fpn": 1e-4,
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
        "fpn": 1e-5,
        "layer4": 1e-5,
        "layer3": 1e-5,
        "layer2": 0.0,
        "layer1": 0.0,
        "conv1": 0.0,
    },

    5: {
        "rpn": 1e-6,
        "roi_heads": 1e-6,
        "film": 1e-6,
        "fpn": 1e-6,
        "layer4": 1e-6,
        "layer3": 1e-6,
        "layer2": 0.0,
        "layer1": 0.0,
        "conv1": 0.0,
    }
}

def collate_fn(
    batch: Sequence[tuple[torch.Tensor, dict[str, torch.Tensor]]]) -> tuple[tuple[torch.Tensor, ...], tuple[dict[str, torch.Tensor], ...]]:
    """Keep variable-size images and targets as tuples.

    Args:
        batch: Image and target pairs from the dataset.

    Returns:
        Tuple of images and tuple of corresponding targets.
    """
    return tuple(zip(*batch))

def object_f1_from_boxes(
    pred_boxes: torch.Tensor, gt_boxes: torch.Tensor, iou_thresh: float = 0.5) -> tuple[int, int, int]:
    """Count true, false-positive, and false-negative box matches.

    Args:
        pred_boxes: Predicted bounding boxes.
        gt_boxes: Ground-truth bounding boxes.
        iou_thresh: Minimum IoU required for a match.

    Returns:
        True-positive, false-positive, and false-negative counts.
    """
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

def merge_masks(masks: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Combine instance masks into one binary mask.

    Args:
        masks: Boolean instance masks.
        h: Output mask height.
        w: Output mask width.

    Returns:
        Union mask, or an all-false mask when no instances are present.
    """
    # union of instance masks -> single binary mask
    if masks.shape[0] == 0:
        return torch.zeros((h, w), dtype=torch.bool)
    return masks.any(dim=0)


_MASK_AP_BYTE_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)
FP_GRID = np.linspace(0, 5, 51) # false positives per image
RECALL_GRID = np.linspace(0, 1, 101)

def detection_curves(
    scores: Sequence[float] | np.ndarray,
    hits: Sequence[bool] | np.ndarray,
    n_gt: int,
    n_images: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Calculate AP, FROC recall, and precision at fixed recall.

    Args:
        scores: Prediction scores in descending or arbitrary order.
        hits: Whether each prediction is a true positive.
        n_gt: Number of ground-truth objects.
        n_images: Number of evaluated images.

    Returns:
        Mean AP-style precision, recall at fixed FP/image, and precision at
        fixed recall.
    """
    if n_gt == 0 or len(scores) == 0:
        return 0.0, np.zeros_like(FP_GRID), np.zeros_like(RECALL_GRID)

    order = np.argsort(-np.asarray(scores), kind="stable")
    hit = np.asarray(hits, dtype=bool)[order]
    tp_cum = np.cumsum(hit)
    fp_cum = np.cumsum(~hit)

    recall = tp_cum / n_gt
    precision = tp_cum / (tp_cum + fp_cum)
    fppi = fp_cum / max(n_images, 1)

    # recall reached without exceeding x false positives per image
    idx = np.searchsorted(fppi, FP_GRID, side="right")
    froc = np.where(idx > 0, recall[np.maximum(idx - 1, 0)], 0.0)

    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALL_GRID, side="left")
    pr = np.where(idx < len(recall), envelope[np.minimum(idx, len(recall) - 1)], 0.0)

    return float(pr.mean()), froc, pr


def evaluate_maskrcnn_metrics(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: str | torch.device,
    mask_thresh: float = 0.5,
    score_thresh: float = 0.5) -> dict[str, Any]:
    """Evaluate object- and pixel-level detector metrics.

    Args:
        model: Detector or segmentation model to evaluate.
        val_loader: Validation batches of images and targets.
        device: Device used for metric computation.
        mask_thresh: Probability threshold used to binarize predicted masks.
        score_thresh: Minimum prediction score included in thresholded metrics.

    Returns:
        Metric scalars and the sampled FROC/precision-recall curves.
    """
    model.eval()
    non_blocking = torch.device(device).type == "cuda"

    ptp = pfp = pfn = 0
    box_ious = []
    scores_all, hits_all = [], []
    n_gt = n_images = 0

    roi_heads = getattr(model.model, "roi_heads", None)  # U-Net has none
    if roi_heads is not None:
        old_thresh = roi_heads.score_thresh
        roi_heads.score_thresh = 0.0

    try:
        with torch.no_grad():
            for images, targets in val_loader:
                res = torch.stack([t["resolution"] for t in targets]).to(
                    device, non_blocking=non_blocking)
                outputs = model(
                    [im.to(device, non_blocking=non_blocking) for im in images],
                    resolutions=res)

                for image, out, tgt in zip(images, outputs, targets):
                    h, w = image.shape[-2:]
                    n_images += 1

                    scores = out["scores"].detach().cpu().numpy()
                    order = np.argsort(-scores, kind="stable")
                    scores = scores[order]
                    pred_masks = (out["masks"].detach().cpu()[:, 0] >= mask_thresh)[order]
                    pred_boxes = out["boxes"].detach().cpu()[order]
                    gt_masks = tgt["masks"].detach().cpu().bool()
                    gt_boxes = tgt["boxes"].detach().cpu()
                    n_gt += len(gt_masks)

                    pf = pred_masks.flatten(1).numpy()
                    gf = gt_masks.flatten(1).numpy()
                    pp = np.packbits(pf, axis=1)
                    gp = np.packbits(gf, axis=1)
                    pa = pf.sum(axis=1)
                    ga = gf.sum(axis=1)
                    taken = np.zeros(len(gf), dtype=bool)

                    for k in range(len(scores)):
                        hit = False
                        if len(gf):
                            inter = _MASK_AP_BYTE_POPCOUNT[
                                np.bitwise_and(gp, pp[k])].sum(axis=1)
                            union = pa[k] + ga - inter
                            iou = np.divide(inter, union,
                                            out=np.zeros(len(gf)), where=union > 0)
                            iou[taken] = -1.0
                            j = int(iou.argmax())
                            if iou[j] >= 0.5:
                                taken[j] = hit = True
                        scores_all.append(float(scores[k]))
                        hits_all.append(hit)

                    keep = torch.from_numpy(scores >= score_thresh)
                    if keep.any() and len(gt_boxes):
                        box_ious.extend(
                            box_iou(pred_boxes[keep], gt_boxes).max(dim=1).values.tolist())

                    pred = merge_masks(pred_masks[keep], h, w)
                    gt = merge_masks(gt_masks, h, w)
                    ptp += (pred & gt).sum().item()
                    pfp += (pred & ~gt).sum().item()
                    pfn += (~pred & gt).sum().item()
    finally:
        if roi_heads is not None:
            roi_heads.score_thresh = old_thresh

    scores_arr = np.asarray(scores_all)
    hits_arr = np.asarray(hits_all, dtype=bool)
    above = scores_arr >= score_thresh
    tp = int(hits_arr[above].sum())
    fp = int(above.sum()) - tp
    fn = n_gt - tp

    eps = 1e-8
    ap50, froc, pr = detection_curves(scores_arr, hits_arr, n_gt, n_images)

    return {
        "object_precision": tp / (tp + fp + eps),
        "object_recall": tp / (tp + fn + eps),
        "object_f1": 2 * tp / (2 * tp + fp + fn + eps),
        "pixel_precision": ptp / (ptp + pfp + eps),
        "pixel_recall": ptp / (ptp + pfn + eps),
        "pixel_f1": 2 * ptp / (2 * ptp + pfp + pfn + eps),
        "pixel_iou": ptp / (ptp + pfp + pfn + eps),
        "mean_box_iou": float(np.mean(box_ious)) if box_ious else 0.0,
        "mask_ap50": ap50,
        "tp": tp, "fp": fp, "fn": fn,
        "froc_recall": froc,
        "pr_precision": pr}

def build_staged_optimizer(
    model: nn.Module, weight_decay: float = 1e-4) -> torch.optim.AdamW:
    """Build AdamW groups for the detector's staged learning-rate schedule.

    Args:
        model: Detector exposing named backbone and head modules.
        weight_decay: Weight decay applied by AdamW.

    Returns:
        Optimizer with one parameter group per model component.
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

def apply_training_stage(
    model: Any, optimizer: torch.optim.Optimizer, stage: int) -> None:
    """Freeze layers and set learning rates for a training stage.

    Args:
        model: Model exposing ``set_training_stage``.
        optimizer: Optimizer containing named parameter groups.
        stage: Stage number from one through five.

    Returns:
        None.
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
def val_loss(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str | torch.device) -> tuple[float, dict[str, float]]:
    """Validation loss, computed in train mode so the detector returns losses.

    BatchNorm, dropout and drop path are switched to eval so validation
    doesn't touch running stats or add noise.

    Args:
        model: Model whose validation losses are measured.
        loader: Validation data loader.
        device: Device used for model inputs.

    Returns:
        Mean validation loss and its named components.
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


def stage_lr(
    stage: int, name: str, frac: float, final_scale: float = 0.1) -> float:
    """Interpolate a parameter group's learning rate within a stage.

    Args:
        stage: Current training stage.
        name: Named optimizer parameter group.
        frac: Progress through the stage, from zero to one.
        final_scale: Fraction of the starting rate used at the final stage end.

    Returns:
        Learning rate for the requested stage progress.
    """
    start = STAGE_LRS[stage][name]
    if start == 0.0:
        return 0.0
    # decay toward whatever the next stage uses; last stage just fades out
    end = STAGE_LRS.get(stage + 1, {}).get(name, start * final_scale)
    return end + (start - end) * 0.5 * (1 + math.cos(math.pi * frac))


def set_stage_progress(
    optimizer: torch.optim.Optimizer, stage: int, frac: float) -> None:
    """Update optimizer learning rates for fractional stage progress.

    Args:
        optimizer: Optimizer with named parameter groups.
        stage: Current training stage.
        frac: Progress through the stage, from zero to one.

    Returns:
        None.
    """
    for group in optimizer.param_groups:
        group["lr"] = stage_lr(stage, group["name"], frac)


def convnext_param_groups(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
    decay: float = 0.9,
    weight_decay: float = 0.1) -> list[dict[str, Any]]:
    """Group trainable ConvNeXt parameters with layer-wise learning rates.

    Args:
        model: Model containing a ConvNeXt backbone and trainable heads.
        backbone_lr: Base learning rate for backbone parameters.
        head_lr: Learning rate for non-backbone parameters.
        decay: Per-stage multiplier applied toward earlier backbone layers.
        weight_decay: Decay for matrix-valued weights.

    Returns:
        Optimizer parameter groups.
    """

    backbone = model.model.backbone.body
    layers = [
        (backbone.stem_0, backbone.stem_1),
        (backbone.stages_0,),
        (backbone.stages_1,),
        (backbone.stages_2,),
        (backbone.stages_3,),
    ]

    layer_for_param = {}
    for layer_index, modules in enumerate(layers):
        for module in modules:
            for parameter in module.parameters():
                layer_for_param[id(parameter)] = layer_index

    groups = {}
    backbone_ids = {id(parameter) for parameter in backbone.parameters()}

    for name, parameter in backbone.named_parameters():
        if not parameter.requires_grad:
            continue

        layer_index = layer_for_param.get(id(parameter))
        if layer_index is None:
            raise ValueError(f"Unmapped ConvNeXt encoder parameter: {name}")

        lr = backbone_lr * decay ** (len(layers) - 1 - layer_index)
        wd = 0.0 if parameter.ndim == 1 or name.endswith(".bias") else weight_decay
        key = (layer_index, wd)
        group = groups.setdefault(
            key,
            {"params": [], "lr": lr, "weight_decay": wd},
        )
        group["params"].append(parameter)

    head_params = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in backbone_ids
    ]
    if head_params:
        groups[("heads", weight_decay)] = {
            "params": head_params,
            "lr": head_lr,
            "weight_decay": weight_decay,
        }

    return list(groups.values())