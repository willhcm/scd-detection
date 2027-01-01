
from pathlib import Path
import sys
import argparse
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import torch
from scd.modelling.training import VetoTrainer

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "results"

def parse_args() -> argparse.Namespace:
    """Parse command-line options for veto-model training.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Train the veto classifier on candidate tiles."
    )
    parser.add_argument("--root", type=str, required=True, help="Directory of candidate .npz files from generate_veto_dataset.py.")
    parser.add_argument("--folded_out_regions", nargs="+", default=None, help="Regions to hold out, one model each. Omit for a random 80/20 split.")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=8, help="Candidates per batch.")
    parser.add_argument("--workers", type=int, default=12, help="DataLoader worker processes.")
    parser.add_argument("--run", type=str, required=True, help="Run name. Outputs go to results/training/<run>.")
    parser.add_argument("--encoder", type=str, required=True, help="ViT encoder state dict from pretrain_vit.py.")
    parser.add_argument("--resume", type=str, default=None, help="Vetoer_checkpoint.pt to continue from. --epochs is the total, not the number to add.")

    return parser.parse_args()

def validate_args(args: argparse.Namespace) -> None:
    """Validate training paths and worker-count options.

    Args:
        args: Parsed command-line arguments.

    Returns:
        None.
    """
    if args.workers < 0:
        raise ValueError("--workers must be non-negative.")

    root = Path(args.root)
    if not root.exists():
        raise ValueError(f"Root directory {root} does not exist.")

    encoder_path = Path(args.encoder)
    if not encoder_path.exists():
        raise ValueError(f"Encoder checkpoint {encoder_path} does not exist.")

    return

def main():
    args = parse_args()
    validate_args(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = RESULTS_DIR / "training" / args.run

    for region in args.folded_out_regions or [None]:
        out_dir = run_dir / (region or "random")
        out_dir.mkdir(parents=True, exist_ok=True)

        trainer = VetoTrainer(args.root, device, args.encoder)
        trainer.train(region, args.epochs, args.batch_size, out_dir, resume=args.resume, num_workers=args.workers)

if __name__ == "__main__":
    main()