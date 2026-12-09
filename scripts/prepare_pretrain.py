import argparse
import math
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from itertools import accumulate, product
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
MIN_TILES_PER_SCALE = 5
NATIVE_SHARE = 0.5
SCALE_TILT = -1.0
SEED = 0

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


def scale_shares(scales):
    if 1.0 not in scales or len(scales) == 1:
        return {s: 1 / len(scales) for s in scales}

    weights = {s: math.exp(SCALE_TILT * math.log(s))
               for s in scales if s != 1.0}
    total = sum(weights.values())
    shares = {s: (1 - NATIVE_SHARE) * w / total for s, w in weights.items()}
    shares[1.0] = NATIVE_SHARE
    return shares


def grid_jobs(split, x0, x1, y0, y1, foot, step):
    cols = np.arange(x0, x1 - foot + 1, step)
    rows = np.arange(y0, y1 - foot + 1, step)
    return [(split, float(c), float(r)) for c, r in product(cols, rows)]


def tile_quota(available):
    shares = scale_shares(list(available))
    has_native = 1.0 in available and len(available) > 1
    others = [s for s in available if s != 1.0] if has_native else list(available)

    quota = {}
    if has_native:
        total = min(available[1.0] / NATIVE_SHARE,
                    sum(available[s] for s in others) / (1 - NATIVE_SHARE))
        quota[1.0] = int(total * NATIVE_SHARE + 1e-6)
        pool = int(total * (1 - NATIVE_SHARE) + 1e-6)
    else:
        pool = sum(available.values())

    open_scales = set(others)
    while open_scales and pool > 0:
        weight = sum(shares[s] for s in open_scales)
        capped = {s for s in open_scales
                  if available[s] <= pool * shares[s] / weight}
        if not capped:
            for s in open_scales:
                quota[s] = int(pool * shares[s] / weight)
            break
        for s in capped:
            quota[s] = available[s]
            pool -= available[s]
        open_scales -= capped

    return {s: quota.get(s, 0) for s in available}


def band_floor(scale, val_width, full, tile_size, stride_frac):
    foot = full * scale
    step = tile_size * stride_frac * scale
    cols = math.ceil((val_width - foot + 1) / step)
    rows = math.ceil(MIN_TILES_PER_SCALE / cols)
    return foot + (rows - 1) * step


def val_bands(scales, val_width, height, full, tile_size, stride_frac):
    keep = sorted(s for s in scales if val_width >= full * s)
    while keep:
        floors = [band_floor(s, val_width, full, tile_size, stride_frac)
                  for s in keep]
        spare = height - sum(floors)
        if spare >= 0:
            break
        keep.pop()
    if not keep:
        return {}

    shares = scale_shares(keep)
    weights = [shares[s] * s * s for s in keep]
    heights = [f + spare * w / sum(weights) for f, w in zip(floors, weights)]
    edges = list(accumulate(heights, initial=0))
    return {s: (a, b) for s, a, b in zip(keep, edges, edges[1:])}


def prepare_dataset(input_dir, output_dir, tile_size, stride_frac, sigma_px,
                    val_frac, scales, min_res, max_res, workers, use_threads):
    out_dir = Path(output_dir)
    for split in ("train", "val"):
        (out_dir / split).mkdir(parents=True, exist_ok=True)
    full = tile_size + 2 * PAD
    rng = np.random.default_rng(SEED)

    Pool = ThreadPoolExecutor if use_threads else ProcessPoolExecutor
    with Pool(max_workers=workers) as pool:
        for p in sorted(Path(input_dir).glob("*.tif")):
            with rasterio.open(p) as src:
                _, dst_transform, width, height = projected_grid(src)
                native = math.sqrt(abs(dst_transform.a * dst_transform.e))
            split_x = width * (1 - val_frac)

            eligible = [s for s in scales if min_res <= native * s <= max_res]
            bands = val_bands(eligible, width - split_x, height, full,
                              tile_size, stride_frac)

            avail = {"train": {}, "val": {}}
            for scale in eligible:
                foot = full * scale
                step = tile_size * stride_frac * scale

                jobs = grid_jobs("train", 0, split_x, 0, height, foot, step)
                if len(jobs) >= MIN_TILES_PER_SCALE:
                    avail["train"][scale] = jobs

                if scale in bands:
                    y0, y1 = bands[scale]
                    jobs = grid_jobs("val", split_x, width, y0, y1, foot, step)
                    if len(jobs) >= MIN_TILES_PER_SCALE:
                        avail["val"][scale] = jobs

            if not avail["train"] or not avail["val"]:
                tqdm.write(f"{p.name}: fewer than {MIN_TILES_PER_SCALE} tiles per "
                           f"scale in train or val; skipping")
                continue

            chosen = {}
            for split, pools in avail.items():
                if 1.0 not in pools:
                    tqdm.write(f"{p.name}: no native tiles in {split}, splitting evenly")
                quota = tile_quota({s: len(j) for s, j in pools.items()})
                tqdm.write(f"{p.name} {split}: " +
                           ", ".join(f"x{s:g}={n}" for s, n in sorted(quota.items())))
                for scale, n in quota.items():
                    jobs = pools[scale]
                    pick = np.sort(rng.choice(len(jobs), n, replace=False))
                    chosen.setdefault(scale, []).extend(jobs[i] for i in pick)

            for scale, jobs in sorted(chosen.items()):
                res = native * scale
                fn = partial(process_tile, path=str(p), scale=scale, res=res,
                             foot=full * scale, full=full, tile_size=tile_size,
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
                    default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--min_res", type=float, default=1)
    ap.add_argument("--max_res", type=float, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--use_threads", action="store_true")
    args = ap.parse_args()
    prepare_dataset(**vars(args))


if __name__ == "__main__":
    main()