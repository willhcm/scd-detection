from typing import Any

import pytest
import torch

from scd.utils import training as T


def boxes(*values: Any) -> torch.Tensor:
    """Build a float tensor containing box coordinates."""
    return torch.tensor(values, dtype=torch.float32).reshape(-1, 4)


def test_perfect_detections() -> None:
    """Check detection curves for perfect predictions."""
    ap, froc, pr = T.detection_curves([0.9, 0.8], [True, True], n_gt=2, n_images=1)
    assert ap == 1 and froc.min() == 1 and pr.min() == 1


def test_false_positive_ranked_first() -> None:
    """Check recall curves when a false positive ranks first."""
    ap, froc, _ = T.detection_curves([0.9, 0.8], [False, True], n_gt=1, n_images=1)
    assert ap == pytest.approx(0.5)
    assert froc[0] == 0 and froc[-1] == 1


def test_no_detections() -> None:
    """Check empty predictions produce zero average precision."""
    assert T.detection_curves([], [], n_gt=3, n_images=1)[0] == 0


def test_object_matching_uses_each_label_once() -> None:
    """Check each ground-truth box can match at most one prediction."""
    truth = boxes([0, 0, 10, 10], [50, 50, 60, 60])
    assert T.object_f1_from_boxes(boxes([0, 0, 10, 10], [0, 0, 10, 9]), truth) == (1, 1, 1)
    assert T.object_f1_from_boxes(boxes(), truth) == (0, 0, 2)


def test_merge_masks() -> None:
    """Check instance masks merge into one binary mask."""
    masks = torch.zeros((2, 4, 4), dtype=torch.bool)
    masks[0, 0, 0] = masks[1, 3, 3] = True
    assert T.merge_masks(masks, 4, 4).sum() == 2
    assert T.merge_masks(masks[:0], 4, 4).shape == (4, 4)


@pytest.mark.parametrize("stage", T.STAGE_LRS)
def test_stage_lr_decays_to_the_next_stage(stage: int) -> None:
    """Check staged learning rates interpolate between configured values."""
    for name, start in T.STAGE_LRS[stage].items():
        end = T.STAGE_LRS.get(stage + 1, {}).get(name, 0.1 * start) if start else 0
        assert T.stage_lr(stage, name, 0) == pytest.approx(start)
        assert T.stage_lr(stage, name, 1) == pytest.approx(end)


def test_new_layers_train_from_the_first_stage() -> None:
    """Check newly introduced model parts train in the first stage."""
    assert all(T.STAGE_LRS[1][name] > 0 for name in ("rpn", "roi_heads", "film", "fpn"))
