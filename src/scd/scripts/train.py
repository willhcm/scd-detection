
from pathlib import Path
import sys
import argparse
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import torch
from scd.modelling.training import Trainer

REPO_ROOT = Path(__file__).resolve().parents[3]

def main(
    root: str | Path,
    run: str | None,
    folded_out_regions: list[str] | None = None,
    epochs: int = 120,
    batch_size: int = 16,
    pretrained_encoder: str | Path | None = None,
    LORO_CV: bool = False,
    random_split: bool = False,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    test_size: float = 0.2,
    workers: int = 12,
    staged: bool = False,
    image_size: int = 800,
    seed: int = 42):

    if run is None:
        raise ValueError("run is required.")

    folded_out_regions = [] if folded_out_regions is None else folded_out_regions
    trainer = Trainer(
        root,
        device=device,
        pretrained_encoder=pretrained_encoder,
        staged = staged,
        image_size=image_size,
        seed=seed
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
            num_workers=workers,)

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
    parser.add_argument("--root", type=str, required=True, help="Directory of .npz training tiles.")
    parser.add_argument("--folded_out_regions", nargs="+", default=[], help="Regions to hold out. Required unless --random_split, where the first one is excluded entirely.")
    parser.add_argument("--epochs", type=int, default=120, help="Maximum number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=16, help="Tiles per batch.")
    parser.add_argument("--workers", type=int, default=12, help="DataLoader worker processes.")
    parser.add_argument("--run", type=str, required=True, help="Run name. Outputs go to results/training/<run>.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--image_size", type=int, default=800, help="Detector input size in pixels. 800 keeps tiles at native size.")
    parser.add_argument("--pretrained_encoder", type=str, default=None, help="ConvNeXt V2 encoder state dict from pretrain_mae.py.")
    parser.add_argument("--staged", action="store_true", help="Unfreeze the backbone in stages, starting at epochs 35, 60, 80 and 100.")
    parser.add_argument("--LORO_CV", action="store_true", help="Leave-one-region-out: train one fold per region in --folded_out_regions.")
    parser.add_argument("--random_split", action="store_true", help="Use a random train/validation split.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run on, e.g. 'cuda' or 'cpu'.")
    parser.add_argument("--test_size", type=float, default=0.2, help="Validation fraction, only used with --random_split.")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    if args.image_size < 1:
        parser.error("--image_size must be positive")

    main(**vars(args))
