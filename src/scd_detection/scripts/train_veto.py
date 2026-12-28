
from pathlib import Path
import sys
import argparse
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import torch
from modelling.Trainer import VetoTrainer

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the veto classifier on a dataset of DEM tiles."
    )
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--folded_out_regions", nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--run", type=str, required=True, help="Name of the run to save the best model and training metrics.")
    parser.add_argument("--encoder", type=str, required=True, help="Path to the pretrained encoder checkpoint.")
    parser.add_argument("--resume", type=str, default=None, help="Path to a checkpoint to resume training from.")
    parser.add_argument("--resume_from", type=int, default=None, help="Epoch number to resume training from.")

    return parser.parse_args()

def validate_args(args):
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
    run_dir = REPO_ROOT / "runs" / (args.run or "veto")

    for region in args.folded_out_regions or [None]:
        out_dir = run_dir / (region or "random")
        out_dir.mkdir(parents=True, exist_ok=True)

        trainer = VetoTrainer(args.root, device, args.encoder)
        trainer.train(region, args.epochs, args.batch_size, out_dir, resume=args.resume, resume_from=args.resume_from)

if __name__ == "__main__":
    main()