from pathlib import Path
import argparse
import shutil

from scd.utils.utils import VetoDatasetMaker
import scd.inference.system as system
system.init()

REGION_MAP = {
    "TARCS": "Texas", 
    "MOORA": "WA_Australia",
    'LAKE_EYRE': "NSW_Australia",}

def parse() -> argparse.Namespace:
    """Parse command-line options for candidate dataset generation.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Generate veto training candidates from DEMs and retain/reject shapefiles."
    )
    parser.add_argument("--root", type=str, required=True, help="Directory with one folder per region, each holding a DEM .tif and reject_predictions.shp, plus optionally retain_predictions.shp.")
    parser.add_argument("--output", type=str, default="results/veto_dataset", help="Output directory for candidate .npz files, relative to the current directory.")
    parser.add_argument("--regions", nargs="+", default=None, help="Region folder names, or 'all'. Required.")

    return parser.parse_args()

def validate_args(
    args: argparse.Namespace) -> tuple[Path, Path, list[str] | None]:
    """Validate input directories and resolve the selected regions.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Root directory, output directory, and selected region names.
    """
    root = Path(args.root)
    output = Path(args.output)
    regions = args.regions

    if not root.exists():
        raise ValueError(f"Root directory {root} does not exist.")

    if isinstance(regions, list) and regions[0].lower() == "all":
        regions = [d.name for d in root.iterdir() if d.is_dir()]

    for region in regions:
        region_path = root / region
        if not region_path.exists():
            raise ValueError(f"Region directory {region_path} does not exist.")

    return root, output, regions

def main():
    args = parse()
    root, output, regions = validate_args(args)

    for region in regions:
        print(f"Generating veto dataset for region {region}...")

        accept_path = root / region / "retain_predictions.shp"
        if accept_path.exists():
            use_accept = True
        else:
            use_accept = False

        dem_path = list((root / region).glob("*.tif"))[0]
        maker = VetoDatasetMaker(reject_path = root / region / "reject_predictions.shp", 
                                 retain_path = root / region / "retain_predictions.shp" if use_accept else None,
                                 dem_path = dem_path,
                                 region = REGION_MAP.get(region, region))

        try:
            maker.export(output)
        finally:
            shutil.rmtree(Path(maker.dem_source.temp_path).parents[1]) # temp/<uuid>


if __name__ == "__main__":
    main()
    




