import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))
import argparse
from loaders.VetoDataset import VetoDatasetMaker
import deployment.system as system

system.init()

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

        maker.export(output)


if __name__ == "__main__":
    main()
    




