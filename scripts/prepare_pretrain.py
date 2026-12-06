# script to generate a dataset directory of tiles for pretraining a model on DEM data.
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm
import sys
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))
from helpers.DEMFeatures import derive_dem_bands
import argparse

PAD = 48 

def prepare_dataset(raster_root, output_dir, tile_size=512, stride_frac=1.0, sigma_px=12, val_frac=0.2):

    raster_root = Path(raster_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raster_paths = list(raster_root.glob("*.tif"))

    for p in raster_paths:
        bounds = rasterio.open(p).bounds
        x_min, y_min, x_max, y_max = bounds.left, bounds.bottom, bounds.right, bounds.top

        # adjust gettable bounds to avoid edge effects from smoothing
        x_min += PAD
        y_min += PAD
        x_max -= PAD
        y_max -= PAD

        x_range = x_max - x_min
        y_range = y_max - y_min
        stride = int(tile_size * stride_frac)

        train_val_split = x_range * val_frac

        for x in range(int(x_min), int(x_max), stride):
            for y in range(int(y_min), int(y_max), stride):

                train_or_val = "train" if x < x_min + train_val_split else "val"

                window = Window(x - x_min, y - y_min, tile_size, tile_size)
                with rasterio.open(p) as src:
                    tile = src.read(1, window=window)

                if np.isnan(tile).all():
                    continue

                tile = derive_dem_bands(tile, sigma_px=sigma_px)

                # cut tile to shape

                out = tile[:, PAD:-PAD, PAD:-PAD]

                # Save the tile
                tile_output_path = output_dir / f"{p.stem}_{x}_{y}.npy"
                np.save(tile_output_path, out,
                        raster = p.name,
                        bounds = (x, y, x + tile_size, y + tile_size),
                        train_or_val = train_or_val)


def main():
    parser = argparse.ArgumentParser(description="Prepare a dataset for pretraining a model on DEM data.")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing input DEM files.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the prepared dataset.")
    parser.add_argument("--tile_size", type=int, default=512, help="Size of the tiles to extract from DEMs.")
    parser.add_argument("--stride_frac", type=float, default=1.0, help="Fraction of tile size to use as stride for tiling.")
    parser.add_argument("--sigma_px", type=int, default=12, help="Sigma in pixels for Gaussian smoothing.")
    parser.add_argument("--val_frac", type=float, default=0.2, help="Fraction of data to use for validation.")
    args = parser.parse_args()

    # Call the function to prepare the dataset
    prepare_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        tile_size=args.tile_size,
        stride_frac=args.stride_frac,
        sigma_px=args.sigma_px,
        val_frac=args.val_frac
    )