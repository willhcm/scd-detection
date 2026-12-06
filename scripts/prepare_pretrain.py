import argparse
import math
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, transform
from rasterio.windows import Window
from rasterio.windows import bounds as win_bounds
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))
from helpers.DEMFeatures import derive_dem_bands

PAD = 48

_local = threading.local()


def projected_grid(src):
    if src.crs is None:
        raise ValueError(f"Raster has no CRS: {src.name}")

    center_x, center_y = src.xy(src.height / 2, src.width / 2)
    longitudes, latitudes = transform(
        src.crs, CRS.from_epsg(4326), [center_x], [center_y]
    )
    longitude, latitude = longitudes[0], latitudes[0]
    if not math.isfinite(longitude) or not math.isfinite(latitude):
        raise ValueError(f"Could not determine raster center in WGS 84: {src.name}")
    if not -80 <= latitude <= 84:
        raise ValueError(f"Raster center is outside the UTM latitude range: {src.name}")

    zone = min(60, max(1, int((longitude + 180) // 6) + 1))
    epsg = (32600 if latitude >= 0 else 32700) + zone
    target_crs = CRS.from_epsg(epsg)
    dst_transform, width, height = calculate_default_transform(
        src.crs, target_crs, src.width, src.height, *src.bounds
    )
    return target_crs, dst_transform, width, height


def get_src(path):
    cur = getattr(_local, "cur", None)
    if cur is None or cur[0] != path:
        if cur is not None:
            cur[2].close()
            cur[1].close()
        source = rasterio.open(path)
        try:
            target_crs, dst_transform, width, height = projected_grid(source)
            vrt = WarpedVRT(
                source,
                crs=target_crs,
                transform=dst_transform,
                width=width,
                height=height,
                resampling=Resampling.bilinear,
            )
        except Exception:
            source.close()
            raise
        _local.cur = (path, source, vrt)
    return _local.cur[2]


def read_tile(src, col, row, foot, full, scale):
    win = Window(col, row, foot, foot)
    method = Resampling.average if scale >= 1 else Resampling.cubic
    arr = src.read(1, window=win, out_shape=(full, full),
                   resampling=method, masked=True)
    return arr.astype("float32").filled(np.nan)


def process_tile(job, path, scale, res, foot, full, tile_size, sigma_px, out_dir):
    split, c, r = job
    src = get_src(path)

    tile = read_tile(src, c, r, foot, full, scale)
    if np.isnan(tile).any():
        return False

    bands = derive_dem_bands(tile, sigma_px=sigma_px)
    out = bands[:, PAD:-PAD, PAD:-PAD]

    name = (
        f"{Path(path).stem}_x{scale:g}_res{res:.12g}m_"
        f"{int(c)}_{int(r)}.npz"
    )
    inner = Window(c + PAD * scale, r + PAD * scale,
                   tile_size * scale, tile_size * scale)
    np.savez(out_dir / split / name,
             data=out,
             raster=Path(path).name,
             res=res,
             scale=scale,
             crs=src.crs.to_string(),
             bounds=win_bounds(inner, src.transform))
    return True


def prepare_dataset(input_dir, output_dir, tile_size, stride_frac, sigma_px,
                    val_frac, scales, min_res, max_res, workers, use_threads):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        (out_dir / split).mkdir(parents=True, exist_ok=True)
    full = tile_size + 2 * PAD

    Pool = ThreadPoolExecutor if use_threads else ProcessPoolExecutor
    with Pool(max_workers=workers) as pool:
        for p in sorted(Path(input_dir).glob("*.tif")):
            with rasterio.open(p) as src:
                _, dst_transform, width, height = projected_grid(src)
                native = math.sqrt(abs(dst_transform.a * dst_transform.e))
            split_x = width * (1 - val_frac)

            for scale in scales:
                res = native * scale
                if not (min_res <= res <= max_res):
                    continue

                foot = full * scale
                step = tile_size * stride_frac * scale
                rows = np.arange(0, height - foot + 1, step)
                regions = {
                    "train": np.arange(0, split_x - foot + 1, step),
                    "val": np.arange(split_x, width - foot + 1, step),
                }

                jobs = [(split, float(c), float(r))
                        for split, cols in regions.items()
                        for c, r in product(cols, rows)]
                if not jobs:
                    tqdm.write(f"{p.name} x{scale:g}: raster too small, skipping")
                    continue

                fn = partial(process_tile, path=str(p), scale=scale, res=res,
                             foot=foot, full=full, tile_size=tile_size,
                             sigma_px=sigma_px, out_dir=out_dir)

                kept = 0
                bar = tqdm(total=len(jobs), desc=f"{p.stem} x{scale:g} ({res:g}m)",
                           unit="tile", leave=False)
                for ok in pool.map(fn, jobs, chunksize=8):
                    kept += ok
                    bar.update()
                    bar.set_postfix(kept=kept)
                bar.close()

                tqdm.write(f"{p.name} x{scale:g} ({res:g}m): "
                           f"{kept}/{len(jobs)} tiles saved")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--tile_size", type=int, default=512)
    ap.add_argument("--stride_frac", type=float, default=1.0)
    ap.add_argument("--sigma_px", type=int, default=12)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--scales", type=float, nargs="+",
                    default=[0.2, 0.5, 0.75, 1, 1.5, 2.0, 5.0, 10.0])
    ap.add_argument("--min_res", type=float, default=1)
    ap.add_argument("--max_res", type=float, default=25)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--use_threads", action="store_true")
    args = ap.parse_args()
    prepare_dataset(**vars(args))


if __name__ == "__main__":
    main()