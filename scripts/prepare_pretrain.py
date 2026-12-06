import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from rasterio.windows import bounds as win_bounds


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))
from helpers.DEMFeatures import derive_dem_bands

PAD = 48


def read_tile(src, col, row, foot, full, scale):
    win = Window(col, row, foot, foot)
    method = Resampling.average if scale >= 1 else Resampling.cubic
    arr = src.read(1, window=win, out_shape=(full, full),
                   resampling=method, masked=True)
    return arr.astype("float32").filled(np.nan)


def prepare_dataset(input_dir, output_dir, tile_size, stride_frac, sigma_px,
                    val_frac, scales, min_res, max_res):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full = tile_size + 2 * PAD

    with open(out_dir / "index.csv", "w", newline="") as f:

        for p in sorted(Path(input_dir).glob("*.tif")):
            with rasterio.open(p) as src:
                native = src.res[0]
                split_x = src.width * (1 - val_frac)

                for scale in scales:
                    res = native * scale
                    if not (min_res <= res <= max_res):
                        continue

                    foot = full * scale
                    step = tile_size * stride_frac * scale
                    rows = np.arange(0, src.height - foot + 1, step)
                    regions = {
                        "train": np.arange(0, split_x - foot + 1, step),
                        "val": np.arange(split_x, src.width - foot + 1, step),
                    }

                    n = len(rows) * sum(len(c) for c in regions.values())
                    if n == 0:
                        print(f"{p.name} x{scale:g}: raster too small, skipping")
                        continue
                    print(f"{p.name} x{scale:g} ({res:g}m): up to {n} tiles")

                    for split, cols in regions.items():
                        for c in cols:
                            for r in rows:
                                tile = read_tile(src, c, r, foot, full, scale)
                                if np.isnan(tile).any():
                                    continue

                                bands = derive_dem_bands(tile, sigma_px=sigma_px)
                                out = bands[:, PAD:-PAD, PAD:-PAD]

                                name = f"{p.stem}_x{scale:g}_{int(c)}_{int(r)}.npz"
                                inner = Window(c + PAD * scale, r + PAD * scale,
                                            tile_size * scale, tile_size * scale)
                                np.savez(out_dir / name,
                                        data=out,
                                        raster=p.name,
                                        res=res,
                                        scale=scale,
                                        split=split,
                                        bounds=win_bounds(inner, src.transform))
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--tile_size", type=int, default=512)
    ap.add_argument("--stride_frac", type=float, default=1.0)
    ap.add_argument("--sigma_px", type=int, default=12)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--scales", type=float, nargs="+",
                    default=[0.20, 0.35, 0.5, 0.75, 0.9 1, 1.5, 2.0, 2.5])
    ap.add_argument("--min_res", type=float, default=1)
    ap.add_argument("--max_res", type=float, default=25)
    args = ap.parse_args()
    prepare_dataset(**vars(args))


if __name__ == "__main__":
    main()