from pathlib import Path
import sys
CODE_DIR = Path("../../code").resolve()
sys.path.insert(0, str(CODE_DIR))
from modelling.MaskRCNN import MaskRCNN
import torch
from modelling.Baselines import load_baseline

class ModelWrapper:
    """
    A wrapper class for the Mask R-CNN model used for prediction.
    """

    def __init__(
        self,
        model_dict,
        score_threshold=0.60,
        mask_threshold=0.40,
        backbone_name="resnet50",
        upgrade_heads=False,
        encode_resolution=True,
        model_type=None,
        staged=True):

        if model_type is None:
            self.model = MaskRCNN(backbone_name=backbone_name, upgrade_heads=upgrade_heads)
        else:
            self.model = load_baseline(model_type, staged)

        self.model.load_state_dict(model_dict)
        self.model.eval()
        self.score_threshold = score_threshold
        self.mask_threshold = mask_threshold

        # U-Net has no box head
        if hasattr(self.model.model, "roi_heads"):
            self.model.model.roi_heads.score_thresh = score_threshold

    def _pred_mask_rcnn(self, images, resolutions, device):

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

    def predict(self, images, resolutions, device):
        return self._pred_mask_rcnn(images, resolutions, device)