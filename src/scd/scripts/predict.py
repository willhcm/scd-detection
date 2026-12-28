import argparse
import signal
import sys
import cProfile
import pstats
from dataclasses import asdict, fields
from pathlib import Path
import sys

import torch

from scd.inference.config import DeployConfig
import scd.inference.config as config
from scd.inference.inference import SCDModel

# set by their own arguments (or read from the DEM), so no override flag
NOT_OVERRIDABLE = {"dem_path", "resolutions", "device", "nodata", "to_veto", "requested_returns"}
REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "results"


def main(
    dem_path=REPO_ROOT / "tiles",
    model_state_path=REPO_ROOT / "models" / "maskrcnn.pt",
    run_name=None,
    veto_model_state_path=None,
    device="cuda",
    resolutions=None,
    no_veto=False,
    return_unvetoed=False,
    **config_overrides):

    """Run SCD inference and save the outputs to results/<run_name>.

    dem_path: DEM raster or directory of .tif tiles.
    model_state_path: detector checkpoint. Relative paths are resolved from the repository root.
    run_name: output directory name. Must not already exist.
    veto_model_state_path: veto checkpoint, required unless no_veto is True.
    resolutions: resolutions in metres. Defaults to [1.0].
    return_unvetoed: also save the merged map from before the veto.
    config_overrides: overrides for DeployConfig fields. Unknown names are ignored.

    Returns the results dict from SCDModel.predict.
    """
    if run_name is None:
        raise ValueError("run_name is required.")

    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(1))

    profiler = cProfile.Profile()
    profiler.enable()

    resolutions = [1.0] if resolutions is None else resolutions
    names = {f.name for f in fields(DeployConfig)} - NOT_OVERRIDABLE
    overrides = {k: v for k, v in config_overrides.items() if k in names}
    requested_returns = {"predictions", "transform", "crs"}
    if return_unvetoed:
        requested_returns.add("unvetoed")

    out_path = RESULTS_DIR / run_name
    if out_path.exists():
        raise FileExistsError(f"{out_path} already exists, pick a different run name.")

    dem_path = Path(dem_path).resolve()
    if not dem_path.exists():
        raise FileNotFoundError(f"DEM path not found: {dem_path}")

    model_state = torch.load(REPO_ROOT / model_state_path, map_location=device)

    veto_state = None
    if veto_model_state_path:
        veto_state = torch.load(REPO_ROOT / veto_model_state_path, map_location=device)

    out_path.mkdir(parents=True)

    scd_model = SCDModel(
        MaskRCNN_model_state=model_state,
        veto_model_state=veto_state,
        dem_path=dem_path,
        device=device,
        resolutions=resolutions,
        out_path=out_path,
        hyperparams=overrides,
        to_veto=not no_veto,
        requested_returns=requested_returns)

    print("effective config:")
    for k, v in asdict(config.get()).items():
        print(f"  {k} = {v}")

    results = scd_model.predict()

    profiler.disable()

    # Print profiling results
    stats = pstats.Stats(profiler)
    stats.sort_stats(pstats.SortKey.TIME)
    stats.print_stats(100)
    profiler.dump_stats(out_path / "deployment.prof")

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deploy SCD model on DEM data.")
    parser.add_argument("--dem_path", type=Path, default=REPO_ROOT / "tiles", help="DEM raster or directory of .tif tiles.")
    parser.add_argument("--model_state_path", type=Path, default=REPO_ROOT / "models" / "maskrcnn.pt", help="Detector checkpoint, relative to the repository root.")
    parser.add_argument("--run_name", type=str, required=True, help="Run name. Outputs go to results/<run_name>, which must not exist.")
    parser.add_argument("--veto_model_state_path", type=Path, required=False, help="Veto checkpoint, relative to the repository root. Required unless --no_veto.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run on, e.g. 'cuda' or 'cpu'.")
    parser.add_argument("--resolutions", type=float, nargs='+', default=[1.0], help="Resolutions in metres to run at.")
    parser.add_argument("--no_veto", action="store_true", help="Skip the veto classifier.")

    # one flag per DeployConfig field; only flags actually passed end up in args
    cfg_args = parser.add_argument_group("config overrides")
    for f in fields(DeployConfig):
        if f.name in NOT_OVERRIDABLE:
            continue
        flag = f"--{f.name}"
        help_text = f"default: {f.default}"
        if f.type is bool:
            cfg_args.add_argument(flag, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS, help=help_text)
        else:
            cfg_args.add_argument(flag, type=f.type, default=argparse.SUPPRESS, help=help_text)

    request_arggs = parser.add_argument_group("requested outputs")
    request_arggs.add_argument("--return_unvetoed", action="store_true", help="Also save the merged probability map from before the veto, as unvetoed.npy and unvetoed.tif.")

    main(**vars(parser.parse_args()))