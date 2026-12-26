import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))
from modelling.Baselines import BaselineTrainer


def parse():
    parser = argparse.ArgumentParser(description="Train and evaluate a baseline model.")
    parser.add_argument("--model", required=True, choices=["maskrcnn", "unet"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", type=Path, default=Path("results/baseline"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--staged", action=argparse.BooleanOptionalAction, default=True,
                        help="Mask R-CNN only")
    return parser.parse_args()


def main():
    args = parse()
    out_path = args.output / args.model
    out_path.mkdir(parents=True, exist_ok=True)

    trainer = BaselineTrainer(args.root, args.device, args.model, staged=args.staged)
    trainer.train_fold(None, epochs=args.epochs, out_path=out_path, random_train=True)


if __name__ == "__main__":
    main()






