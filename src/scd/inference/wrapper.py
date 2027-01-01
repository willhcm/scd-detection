import torch
from collections.abc import Mapping
from typing import Any

from scd.modelling.maskrcnn import MaskRCNN
from scd.modelling.baselines import load_baseline
from torch import Tensor

class ModelWrapper:
    """Loads a detector or baseline checkpoint and returns one probability map per tile."""

    def __init__(
        self,
        model_dict: Mapping[str, Tensor],
        score_threshold: float = 0.60,
        mask_threshold: float = 0.0,
        model_type: str | None = None,
        staged: bool = True) -> None:
        """Load a detector or baseline from its state dictionary.

        Args:
            model_dict: Model parameters to load.
            score_threshold: Minimum object score retained by the detector.
            mask_threshold: Minimum pixel probability retained in each mask.
            model_type: Optional baseline model name; ``None`` selects Mask R-CNN.
            staged: Whether the baseline uses staged training configuration.
        """

        if model_type is None:
            self.model = MaskRCNN(mode='eval')
        else:
            self.model = load_baseline(model_type, staged)

        self.model.load_state_dict(model_dict)
        self.model.eval()
        self.score_threshold = score_threshold
        self.mask_threshold = mask_threshold

        # U-Net has no box head
        if hasattr(self.model.model, "roi_heads"):
            self.model.model.roi_heads.score_thresh = score_threshold

    def _pred_mask_rcnn(
        self, images: Tensor, resolutions: Tensor, device: torch.device | str) -> list[Tensor]:
        """Run Mask R-CNN and return one probability map per image."""

        images = images.to(device)
        resolutions = resolutions.to(device)
        height, width = images.shape[-2:]

        image_list = list(images.unbind(0))
        if resolutions.dim() == 1:
            resolutions = resolutions.unsqueeze(1)

        outputs = self.model(image_list, resolutions=resolutions)

        probs = torch.zeros((len(outputs), height, width), device=device)
        for i, output in enumerate(outputs):
            keep = output["scores"] >= self.score_threshold
            if not keep.any():
                continue
            m = output["masks"][keep, 0]
            m = m * (m >= self.mask_threshold)
            probs[i] = m.amax(dim=0)

        return list(probs.cpu().unbind(0))

    def predict(
        self, images: Tensor, resolutions: Tensor, device: torch.device | str) -> list[Tensor]:
        """Predict a probability map for each input tile.

        Args:
            images: Batch of input image tiles.
            resolutions: Resolution value associated with each tile.
            device: Device on which to run inference.

        Returns:
            One probability map per input tile.
        """
        return self._pred_mask_rcnn(images, resolutions, device)