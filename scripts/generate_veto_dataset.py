import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))
import argparse
from loaders.VetoDataset import VetoDatasetMaker
REGION_MAP = {
    "TARCS": "Texas", 
    "MOORA": "WA_Australia",
    'LAKE_EYRE': "NSW_Australia",}

def parse():
    parser = argparse.ArgumentParser(
        description="Generate a veto training dataset from DEM tiles."
    )
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--output", type=str, default="results/veto_dataset")
    parser.add_argument("--regions", nargs="+", default=None)

    return parser.parse_args()

def validate_args(args):
    raise NotImplementedError("Argument validation not implemented yet.")

def main():
    args = parse()
    root = Path(args.root)
    output = Path(args.output)
    regions = args.regions

    if regions.lower() == "all":
        regions = [d.name for d in root.iterdir() if d.is_dir()]

    for region in regions:
        print(f"Generating veto dataset for region {region}...")

        accept_path = root / region / "retain_predictions.shp"
        if accept_path.exists():
            use_accept = True
        else:
            use_accept = False

        dem_path = (root / region).glob("*.tif")
        maker = VetoDatasetMaker(reject_path = root / region / "reject_predictions.shp", 
                                 retain_path = root / region / "retain_predictions.shp" if use_accept else None,
                                 dem_path = root / region / dem_path,
                                 region = REGION_MAP.get(region, region))

        maker.export(output)


if __name__ == "__main__":
    main()
    




