
from pathlib import Path
import sys
import argparse
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import torch
from modelling.Trainer import Trainer

REPO_ROOT = Path(__file__).resolve().parent.parent

def main(
    root,
    folded_out_regions=None,
    epochs=50,
    batch_size=8,
    run=None,
    pretrained_encoder=None,
    backbone_name="resnet50",
    vit_patch_size=16,
    vit_embed_dim=192,
    vit_depth=12,
    vit_num_heads=3,
    LORO_CV=False,
    random_split=False,
    device="cuda" if torch.cuda.is_available() else "cpu", 
    test_size=0.2,
    workers=4,
    pretrained=False,
    image_size=800,
    upgrade_heads=False):

    """Train an SCD detection MaskRCNN using the selected training strategy.

    Parameters
    ----------
    root : str
        Root directory of the training dataset.
    folded_out_regions : list of str, optional
        Regions to hold out during training.
    epochs : int, optional
        Number of training epochs.
    batch_size : int, optional
        Number of samples per training batch.
    run : str, optional
        Name of the training run.
    LORO_CV : bool, optional
        Run leave-one-region-out cross-validation.
    random_split : bool, optional
        Use a random train/validation split.
    device : str, optional
        Device to run the model on (e.g., 'cuda' or 'cpu').
    model : str, optional
        Model type to train, such as ``"MaskRCNN"`` or ``"UNET"``.
    pretrained_encoder : str, optional
        Path to a pretrained encoder state dictionary for the Mask R-CNN backbone.
    pretrained : bool, optional
        Initialize the ResNet-50 Mask R-CNN with TorchVision pretrained weights.
        Enables staged learning rates; scratch training uses end-to-end cosine decay.
    upgrade_heads : bool, optional
        Use the deeper, normalized detector heads for ViT and ConvNeXt backbones.
    backbone_name : str, optional
        Detector backbone: ``"resnet50"``, ``"convnextv2_tiny"``, or ``"vit"``.
    workers : int, optional
        Number of DataLoader worker processes.

    Returns
    -------
    None
        Training artifacts are saved under
        ``results/training/<run>``. Mask R-CNN training writes the checkpoint
        ``MaskRCNN.pt`` and compressed NumPy metric or resolution archives.
        Leave-one-region-out training additionally writes
        ``LORO_CV_results.npz`` and per-region subdirectories; random-split
        training writes its artifacts under ``random_split``. The UNet
        training branch writes its artifacts using the selected trainer.
    """

    folded_out_regions = [] if folded_out_regions is None else folded_out_regions
    trainer = Trainer(
        root,
        device=device,
        pretrained_encoder=pretrained_encoder,
        backbone_name=backbone_name,
        pretrained=pretrained,
        vit_patch_size=vit_patch_size,
        vit_embed_dim=vit_embed_dim,
        vit_depth=vit_depth,
        vit_num_heads=vit_num_heads,
        upgrade_heads=upgrade_heads,
        image_size=image_size,
    )
    out_path = REPO_ROOT / "results" / "training" / run
    out_path.mkdir(parents=True, exist_ok=True)

    if LORO_CV:
        regions = folded_out_regions
        trainer.LORO_CV(
            regions,
            out_path,
            epochs=epochs,
            batch_size=batch_size,
            num_workers=workers,
        )

    elif random_split:
        trainer.random_split(
            out_path=out_path,
            epochs=epochs,
            batch_size=batch_size,
            exclude_region=folded_out_regions[0] if folded_out_regions else None,
            test_size=test_size,
            num_workers=workers)

    else:
        trainer.train_fold(
            folded_out_region=folded_out_regions[0],
            epochs=epochs,
            batch_size=batch_size,
            out_path=out_path,
            num_workers=workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a Mask R-CNN model for SCD detection.")
    parser.add_argument("--root", type=str, required=True, help="Root directory of the dataset.")
    parser.add_argument("--folded_out_regions", nargs="+", default=[])
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for training.")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--run", type=str, default=None, help="Name of the run to save the best model and training metrics.")
    parser.add_argument(
        "--image_size",
        type=int,
        default=800,
        help="Mask R-CNN input size; use 800 to preserve native 800x800 tiles.",
    )
    parser.add_argument(
        "--pretrained_encoder",
        type=str,
        default=None,
        help=(
            "Encoder state dict from a compatible pretraining run, such as "
            "scripts/pretrain_mae.py for ConvNeXt V2 or "
            "scripts/pretrain_vit.py for ViT."
        ),
    )
    parser.add_argument(
        "--backbone_name",
        choices=("resnet50", "convnextv2_tiny", "vit"),
        default="resnet50",
        help="Mask R-CNN feature extractor: ResNet-50, ConvNeXt V2 Tiny, or ViT.",
    )
    parser.add_argument("--vit_patch_size", type=int, default=16)
    parser.add_argument("--vit_embed_dim", type=int, default=192)
    parser.add_argument("--vit_depth", type=int, default=12)
    parser.add_argument("--vit_num_heads", type=int, default=3)
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help=(
            "Initialize Mask R-CNN with TorchVision pretrained weights and "
            "use the staged learning-rate schedule (ResNet-50 only)."
        ),
    )
    parser.add_argument(
        "--upgrade_heads",
        action="store_true",
        help="Use deeper, normalized detector heads for ViT and ConvNeXt backbones.",
    )
    parser.add_argument("--LORO_CV", action="store_true", help="Perform Leave-One-Region-Out Cross-Validation.")
    parser.add_argument("--random_split", action="store_true", help="Perform random split training instead of LORO-CV.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run the model on (e.g., 'cuda' or 'cpu').")
    parser.add_argument("--test_size", type=float, default=0.2, help="Proportion of the dataset to include in the validation split when using random split training.")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    if args.image_size < 1:
        parser.error("--image_size must be positive")
    if (
        args.backbone_name == "vit"
        and args.image_size % args.vit_patch_size
    ):
        parser.error("--image_size must be divisible by --vit_patch_size for ViT")

    main(**vars(args))
