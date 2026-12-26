import argparse
from html import parser
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
sys.path.insert(0, str(REPO_ROOT / "code"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from modelling.Baselines import BaselineTrainer
from predict import main as predict



def parse():
    parser = argparse.ArgumentParser(description="Train and evaluate a baseline model.")
    parser.add_argument("--model", required=True, choices=["maskrcnn", "unet"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", type=Path, default=Path("results/baseline"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--staged", action="store_true", help="Mask R-CNN only")
    return parser.parse_args()


def main():
    args = parse()
    out_path = args.output / args.model
    out_path.mkdir(parents=True, exist_ok=True)

    trainer = BaselineTrainer(args.root, args.device, args.model)
    trainer.train_fold(None, epochs=args.epochs, out_path=out_path, random_train=True)

    predict(dem_path=REPO_ROOT / "DEMs/TestSet.tif",
            model_state_path=(out_path / f"{args.model}_baseline.pt").resolve(),
            veto_model_state_path="models/BR/BrazilVetoer.pt",
            run_name=f"baseline/{args.model}_predict",
            device=args.device,
            resolutions=[5, 10, 15, 20, 25, 30],
            score_threshold=0.7,
            veto_threshold=0.7,
            keep_threshold=0.5,
            object_threshold=0.5,
            size_sigma=0.6,
            native_res=30,
            stride_frac=0.75,
            merge_band=1600)

if __name__ == "__main__":
    main()






