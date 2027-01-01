import argparse
import math
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from collections.abc import Sequence
from functools import partial
from itertools import product
from pathlib import Path
from typing import Any

import geopandas
import pandas as pd
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, transform
from rasterio.windows import Window
from rasterio.windows import bounds as win_bounds
from shapely.geometry import box
from tqdm import tqdm

from scd.utils.features import derive_dem_bands

PAD = 60 # 4 * sigma (15), the full reach of the RR gaussian
MIN_TILES_PER_SCALE = 5
NATIVE_SHARE = 0.5
SCALE_TILT = -0.5
LEVELS = {
    "pretraining": None,
    "raster": ["raster"],
    "raster_split": ["raster", "split"],
    "raster_split_res": ["raster", "split", "scale", "res"],
}

_local = threading.local()


def projected_grid(
    src: rasterio.io.DatasetReader) -> tuple[CRS, Any, int, int]:
    """Calculate a north-up UTM grid covering a source raster.

    Args:
        src: Open source raster.

    Returns:
        Destination CRS, affine transform, width, and height.
    """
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


def get_src(path: str | Path) -> WarpedVRT:
    """Open or reuse the thread-local UTM-warped raster for a path.

    Args:
        path: Source raster path.

    Returns:
        Thread-local warped raster view.
    """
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


def read_tile(
    src: WarpedVRT,
    col: float,
    row: float,
    foot: float,
    full: int,
    scale: float) -> np.ndarray:
    """Read and resample one padded DEM tile, filling nodata with NaN.

    Args:
        src: Warped source raster.
        col: Left pixel coordinate of the requested window.
        row: Top pixel coordinate of the requested window.
        foot: Window width and height in source pixels.
        full: Requested output width and height.
        scale: Output scale relative to native resolution.

    Returns:
        Resampled float32 tile with missing pixels represented by NaN.
    """
    win = Window(col, row, foot, foot)
    method = Resampling.average if scale >= 1 else Resampling.cubic
    arr = src.read(1, window=win, out_shape=(full, full),
                   resampling=method, masked=True)
    return arr.astype("float32").filled(np.nan)

def process_tile(
    job: tuple[str, float, float],
    path: str,
    scale: float,
    res: float,
    foot: float,
    full: int,
    tile_size: int,
    sigma_px: int,
    out_dir: Path,
    max_zero: float = 0.25) -> tuple[float, float, float, float] | None:
    """Derive and save a prepared tile, or skip it when it fails data checks.

    Args:
        job: Split name and source tile origin.
        path: Source raster path.
        scale: Scale relative to native resolution.
        res: Tile resolution in metres.
        foot: Source window size.
        full: Padded output size.
        tile_size: Interior tile size.
        sigma_px: Smoothing scale used for residual relief.
        out_dir: Dataset output directory.
        max_zero: Maximum permitted fraction of zero pixels.

    Returns:
        Geographic tile bounds, or ``None`` if the tile is skipped.
    """
    split, c, r = job
    src = get_src(path)

    tile = read_tile(src, c, r, foot, full, scale)
    if np.isnan(tile).any():
        return None

    if np.mean(tile[PAD:-PAD, PAD:-PAD] == 0) > max_zero:
        return None
    bands = derive_dem_bands(tile, sigma_px=sigma_px)
    out = bands[:, PAD:-PAD, PAD:-PAD]

    name = (
        f"{Path(path).stem}_x{scale:g}_res{res:.12g}m_"
        f"{int(c)}_{int(r)}.npz"
    )
    inner = Window(c + PAD * scale, r + PAD * scale,
                   tile_size * scale, tile_size * scale)
    bounds = win_bounds(inner, src.transform)
    np.savez(out_dir / split / name,
             data=out,
             raster=Path(path).name,
             res=res,
             scale=scale,
             crs=src.crs.to_string(),
             bounds=bounds)
    return bounds


def scale_shares(scales: Sequence[float]) -> dict[float, float]:
    """Allocate sampling shares across native and scaled resolutions.

    Args:
        scales: Resolution multipliers included in the sampling plan.

    Returns:
        Sampling fraction assigned to each scale.
    """
    if 1.0 not in scales or len(scales) == 1:
        return {s: 1 / len(scales) for s in scales}

    weights = {s: math.exp(SCALE_TILT * math.log(s))
               for s in scales if s != 1.0}
    total = sum(weights.values())
    shares = {s: (1 - NATIVE_SHARE) * w / total for s, w in weights.items()}
    shares[1.0] = NATIVE_SHARE
    return shares


def grid_jobs(
    split: str, x0: float, x1: float, y0: float, y1: float, foot: float, step: float) -> list[tuple[str, float, float]]:
    """Generate tile origins on a regular grid within a split rectangle.

    Args:
        split: Dataset split name.
        x0: Left bound.
        x1: Right bound.
        y0: Top bound.
        y1: Bottom bound.
        foot: Tile footprint width and height.
        step: Distance between adjacent tile origins.

    Returns:
        Split and x/y origins for each candidate tile.
    """
    cols = np.arange(x0, x1 - foot + 1, step)
    rows = np.arange(y0, y1 - foot + 1, step)
    return [(split, float(c), float(r)) for c, r in product(cols, rows)]


def partition(
    rect: tuple[float, float, float, float], items: Sequence[tuple[float, float]]) -> dict[float, tuple[float, float, float, float]]:
    """Divide a rectangle among scales in proportion to their weights.

    Args:
        rect: Rectangle as x/y minimum and maximum bounds.
        items: Scales paired with their area weights.

    Returns:
        Bounds assigned to each scale.
    """
    if len(items) == 1:
        return {items[0][0]: rect}

    x0, y0, x1, y1 = rect
    (scale, weight), rest = items[0], items[1:]
    frac = weight / sum(w for _, w in items)
    if x1 - x0 >= y1 - y0:
        cut = x0 + (x1 - x0) * frac
        head, tail = (x0, y0, cut, y1), (cut, y0, x1, y1)
    else:
        cut = y0 + (y1 - y0) * frac
        head, tail = (x0, y0, x1, cut), (x0, cut, x1, y1)
    return {scale: head, **partition(tail, rest)}


def plan_split(
    split: str,
    rect: tuple[float, float, float, float],
    scales: Sequence[float],
    full: int,
    tile_size: int,
    stride_frac: float) -> dict[float, list[tuple[str, float, float]]]:
    """Plan a split while retaining scales with enough candidate tiles.

    Args:
        split: Dataset split name.
        rect: Split bounds in the projected raster.
        scales: Candidate resolution multipliers.
        full: Padded tile width in pixels.
        tile_size: Interior tile width in pixels.
        stride_frac: Tile stride as a fraction of its interior width.

    Returns:
        Tile jobs by scale.
    """
    keep = sorted(set(scales), key=lambda s: (abs(math.log(s)), s))
    while keep:
        shares = scale_shares(keep)
        items = sorted(((s, shares[s] * s * s) for s in keep),
                       key=lambda item: -item[1])

        plan = {}
        for scale, (x0, y0, x1, y1) in partition(rect, items).items():
            foot = full * scale
            step = tile_size * stride_frac * scale
            plan[scale] = grid_jobs(split, x0, x1, y0, y1, foot, step)

        short = [s for s, jobs in plan.items() if len(jobs) < MIN_TILES_PER_SCALE]
        if not short:
            return plan
        keep.remove(max(short, key=lambda s: (abs(math.log(s)), s)))
    return {}


def bounds_to_dms(
    bounds: tuple[float, float, float, float],
    crs: CRS,
    target_crs: CRS = CRS.from_epsg(4326)) -> tuple[float, float, float, float]:
    """Transform raster bounds to geographic longitude and latitude.

    Args:
        bounds: Raster bounds in the source CRS.
        crs: Source coordinate reference system.
        target_crs: Destination coordinate reference system.

    Returns:
        Geographic west, south, east, and north bounds.
    """
    left, bottom, right, top = bounds
    longitudes, latitudes = transform(crs, target_crs, [left, right], [bottom, top])
    return (longitudes[0], latitudes[0], longitudes[1], latitudes[1])


def write_gpkg(
    tiles: geopandas.GeoDataFrame,
    regions: geopandas.GeoDataFrame,
    gpkg: str | Path) -> None:
    """Write tile groupings and source regions to a GeoPackage.

    Args:
        tiles: Tile footprints with grouping metadata.
        regions: Source-region footprints.
        gpkg: Destination GeoPackage path.

    Returns:
        None.
    """
    for layer, keys in LEVELS.items():
        merged = tiles.dissolve(by=keys, aggfunc={"n_tiles": "sum"})
        merged.reset_index(drop=keys is None).to_file(gpkg, layer=layer, driver="GPKG")
    regions.to_file(gpkg, layer="regions", driver="GPKG")


def prepare_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    tile_size: int,
    stride_frac: float,
    sigma_px: int,
    max_zero: float,
    val_frac: float,
    scales: Sequence[float],
    min_res: float,
    max_res: float,
    workers: int,
    use_threads: bool) -> None:
    """Prepare train/validation tiles and spatial summaries from DEM rasters.

    Args:
        input_dir: Directory containing source GeoTIFFs.
        output_dir: Destination for prepared tiles and metadata.
        tile_size: Interior tile width and height in pixels.
        stride_frac: Tile stride as a fraction of the interior size.
        sigma_px: Gaussian scale used to derive residual-relief bands.
        max_zero: Maximum permitted fraction of zero-valued interior pixels.
        val_frac: Fraction of raster width reserved for validation.
        scales: Multipliers applied to each raster's native resolution.
        min_res: Minimum output resolution in metres.
        max_res: Maximum output resolution in metres.
        workers: Number of process or thread workers.
        use_threads: Whether to use threads instead of processes.

    Returns:
        None.
    """
    out_dir = Path(output_dir)
    for split in ("train", "val"):
        (out_dir / split).mkdir(parents=True, exist_ok=True)
    full = tile_size + 2 * PAD

    gpkg = out_dir / "regions.gpkg"
    gpkg.unlink(missing_ok=True)
    regions, all_tiles = [], []

    Pool = ThreadPoolExecutor if use_threads else ProcessPoolExecutor
    with Pool(max_workers=workers) as pool:
        for p in sorted(Path(input_dir).glob("*.tif")):
            with rasterio.open(p) as src:
                target_crs, dst_transform, width, height = projected_grid(src)
                native = np.ceil(math.sqrt(abs(dst_transform.a * dst_transform.e))) # ceil resolution in meters. physical precision not required.
                regions.append(dict(raster=p.name, native_res=native,
                                    geometry=box(*bounds_to_dms(src.bounds, src.crs))))

            split_x = width * (1 - val_frac)
            rects = {"train": (0, 0, split_x, height),
                     "val": (split_x, 0, width, height)}

            eligible = [s for s in scales if min_res <= native * s <= max_res]
            plans = {split: plan_split(split, rect, eligible, full,
                                       tile_size, stride_frac)
                     for split, rect in rects.items()}
            if not all(plans.values()):
                tqdm.write(f"{p.name}: fewer than {MIN_TILES_PER_SCALE} tiles per "
                           f"scale in train or val; skipping")
                continue

            chosen = {}
            for split, plan in plans.items():
                if 1.0 not in plan:
                    tqdm.write(f"{p.name}: no native tiles in {split}, splitting evenly")
                tqdm.write(f"{p.name} {split}: " +
                           ", ".join(f"x{s:g}={len(j)}" for s, j in sorted(plan.items())))
                for scale, jobs in plan.items():
                    chosen.setdefault(scale, []).extend(jobs)

            tiles = []
            for scale, jobs in sorted(chosen.items()):
                res = native * scale
                fn = partial(process_tile, path=str(p), scale=scale, res=res,
                             foot=full * scale, full=full, tile_size=tile_size,
                             max_zero=max_zero, sigma_px=sigma_px, out_dir=out_dir)

                kept = 0
                bar = tqdm(total=len(jobs), desc=f"{p.stem} x{scale:g} ({res:g}m)",
                           unit="tile", leave=False)
                for (split, c, r), b in zip(jobs, pool.map(fn, jobs, chunksize=8)):
                    bar.update()
                    if b is None:
                        continue
                    kept += 1
                    bar.set_postfix(kept=kept)
                    tiles.append(dict(raster=p.name, split=split, scale=scale,
                                      res=res, n_tiles=1, geometry=box(*b)))
                bar.close()

                tqdm.write(f"{p.name} x{scale:g} ({res:g}m): "
                           f"{kept}/{len(jobs)} tiles saved")

            if tiles:
                all_tiles.append(
                    geopandas.GeoDataFrame(tiles, crs=target_crs).to_crs(4326))

    if all_tiles:
        write_gpkg(pd.concat(all_tiles, ignore_index=True),
                   geopandas.GeoDataFrame(regions, crs=CRS.from_epsg(4326)),
                   gpkg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="Directory of DEM .tif files.")
    ap.add_argument("--output_dir", required=True, help="Output directory for train/, val/ and regions.gpkg.")
    ap.add_argument("--tile_size", type=int, default=800, help="Tile size in pixels.")
    ap.add_argument("--stride_frac", type=float, default=1.0, help="Stride as a fraction of tile size.")
    ap.add_argument("--sigma_px", type=int, default=15, help="Gaussian sigma in pixels for residual relief.")
    ap.add_argument("--val_frac", type=float, default=0.2, help="Fraction of each raster's width used for validation.")
    ap.add_argument("--scales", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0], help="Multiples of native resolution to sample.")
    ap.add_argument("--min_res", type=float, default=0.75, help="Minimum tile resolution in metres.")
    ap.add_argument("--max_res", type=float, default=30, help="Maximum tile resolution in metres.")
    ap.add_argument("--workers", type=int, default=8, help="Parallel workers.")
    ap.add_argument("--use_threads", action="store_true", help="Use threads instead of processes.")
    ap.add_argument("--max_zero", type=float, default=0.25, help="Maximum fraction of zero-valued pixels per tile.")
    args = ap.parse_args()
    prepare_dataset(**vars(args))


if __name__ == "__main__":
    main()