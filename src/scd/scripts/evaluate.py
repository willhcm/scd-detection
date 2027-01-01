import argparse
from pathlib import Path

import torch

from scd.modelling.baselines import BaselineTrainer
from scd.scripts.predict import main as predict

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "results"

def parse() -> argparse.Namespace:
    """Parse command-line options for baseline training and evaluation.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Train and evaluate a baseline model.")
    parser.add_argument("--model", required=True, choices=["maskrcnn", "unet"], help="Baseline to train.")
    parser.add_argument("--root", required=True, help="Directory of .npz training tiles.")
    parser.add_argument("--output", type=Path, default=Path("results/baseline"), help="Checkpoint and metrics directory, relative to the current directory.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run on, e.g. 'cuda' or 'cpu'.")
    parser.add_argument("--epochs", type=int, default=120, help="Maximum number of training epochs.")
    parser.add_argument("--dem_path", type=Path, default=REPO_ROOT / "DEMs" / "TestSet.tif", help="Test DEM to run the trained baseline on.")
    parser.add_argument("--veto_model_state_path", type=Path, default=Path("models/BR/BrazilVetoer.pt"), help="Veto checkpoint, relative to the repository root.")
    parser.add_argument("--resolutions", type=float, nargs="+", default=[10, 15, 20, 25, 30], help="Resolutions in metres to run at.")
    parser.add_argument("--native_res", type=float, default=30, help="Resolution of the test DEM in metres.")
    return parser.parse_args()


def main():
    args = parse()
    run_name = f"baseline/{args.model}_predict"

    # check these before training, not after
    for path in [args.dem_path, REPO_ROOT / args.veto_model_state_path]:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found.")
    if (RESULTS_DIR / run_name).exists():
        raise FileExistsError(f"{RESULTS_DIR / run_name} already exists, move or delete it first.")

    out_path = args.output / args.model
    out_path.mkdir(parents=True, exist_ok=True)

    trainer = BaselineTrainer(args.root, args.device, args.model)
    trainer.train_fold(None, epochs=args.epochs, out_path=out_path, random_train=True)

    predict(dem_path=args.dem_path,
            model_state_path=(out_path / f"{args.model}_baseline.pt").resolve(),
            veto_model_state_path=args.veto_model_state_path,
            run_name=run_name,
            device=args.device,
            resolutions=args.resolutions,
            score_threshold=0.6,
            veto_threshold=0.6,
            keep_threshold=0.5,
            object_threshold=0.5,
            size_sigma=0.6,
            native_res=args.native_res,
            stride_frac=0.75,
            merge_band=1600)

if __name__ == "__main__":
    main()






