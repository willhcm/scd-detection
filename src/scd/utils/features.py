import numpy as np # 
from pathlib import Path
from collections.abc import Sequence
from typing import Any
from scipy.ndimage import gaussian_filter, laplace, sobel
import pyproj
from pyproj import CRS
from scipy.ndimage import distance_transform_edt
from skimage.measure import perimeter


VETO_SCALAR_NAMES = (
    "candidate_mean_slope",
    "annulus_mean_slope",
    "log_diameter",
    "circularity",
    "depth_half_width_ratio")

VETO_BAND_INDEX = {"DEM": 0, "SLOPE": 1, "RR": 2, "LAPLACE": 3, "MASK": 4}
DEFAULT_FEATURES = ["DEM", "DEM_SLOPE", "RR", "LAPLACE"]

def _prepared_tile_resolution(archive: np.lib.npyio.NpzFile) -> float:
    """Read the resolution stored in a prepared tile archive."""
    return float(archive["res"])


def dem_slope(dem: np.ndarray) -> np.ndarray:
    """Calculate the gradient magnitude of a DEM.

    Args:
        dem: Elevation raster.

    Returns:
        Float32 slope-magnitude raster.
    """
    sx = sobel(dem, axis=0)
    sy = sobel(dem, axis=1)
    return np.sqrt(sx ** 2 + sy ** 2).astype(np.float32)


def residual_relief(dem: np.ndarray, sigma_px: float) -> np.ndarray:
    """Subtract a Gaussian-smoothed DEM to derive residual relief.

    Args:
        dem: Elevation raster.
        sigma_px: Gaussian smoothing standard deviation in pixels.

    Returns:
        Float32 residual-relief raster.
    """
    dem = np.asarray(dem, dtype=np.float64)
    smooth = gaussian_filter(dem, sigma=sigma_px)
    return (dem - smooth).astype(np.float32)


def dem_laplacian(dem: np.ndarray) -> np.ndarray:
    """Calculate the Laplacian feature band for a DEM.

    Args:
        dem: Elevation raster.

    Returns:
        Float32 Laplacian raster.
    """
    return laplace(dem).astype(np.float32)


def derive_dem_bands(dem: np.ndarray, sigma_px: float = 15) -> np.ndarray:
    """Stack elevation, slope, residual-relief, and Laplacian bands.

    Args:
        dem: Elevation raster.
        sigma_px: Gaussian smoothing standard deviation for residual relief.

    Returns:
        Four feature bands in the package's standard order.
    """
    dem = np.asarray(dem, dtype=np.float32)
    return np.stack(
        (
            dem,
            dem_slope(dem),
            residual_relief(dem, sigma_px),
            dem_laplacian(dem),
        )
    ).astype(np.float32)


def estimate_normalization_stats(
    paths: Sequence[str | Path],
    n_pixels_per_tile: int = 10000,
    seed: int = 42) -> dict[str, Any]:
    """Median and IQR of each band, plus the maximum resolution, from up to 1000 training tiles.

    DEM is centred on each tile's median and slope is fourth-rooted.
    Values are clipped to the 1st and 99th percentiles.

    Args:
        paths: Prepared tile archives used to estimate statistics.
        n_pixels_per_tile: Maximum number of valid pixels sampled per tile.
        seed: Seed for reproducible tile and pixel sampling.

    Returns:
        Per-band median/IQR statistics and the maximum observed resolution.
    """

    if not paths:
        raise ValueError("Cannot compute statistics without tiles")

    if n_pixels_per_tile < 1:
        raise ValueError("n_pixels_per_tile must be positive")

    rng = np.random.default_rng(seed)

    channels = {
        "DEM": "DEM",
        "SLOPE": "DEM_SLOPE",
        "RR": "RR",
        "LAPLACE": "LAPLACE",
    }

    samples = {
        name: [] for name in channels
    }

    max_res = 0.0

    if len(paths) > 1000:
        paths = rng.choice(paths, size=1000, replace=False)

    for path in paths:
        with np.load(path, allow_pickle=False) as tile:

            resolution = _prepared_tile_resolution(tile)

            if not np.isfinite(resolution) or resolution <= 0:
                raise ValueError(
                    f"Invalid resolution in {path}: {resolution}"
                )

            max_res = max(max_res, resolution)

            names = DEFAULT_FEATURES
            image = tile.get("image") if tile.get("image") is not None else tile.get("data")

            valid = np.isfinite(image).all(axis=0).ravel()
            idx = np.flatnonzero(valid)

            if len(idx) == 0:
                continue

            chosen = rng.choice(
                idx,
                size=min(n_pixels_per_tile, len(idx)),
                replace=False,
            )

            for channel, layer_name in channels.items():

                band = image[names.index(layer_name)].ravel()
                vals = band[chosen].astype(np.float64)

                if channel == "SLOPE":
                    vals = np.power(np.maximum(vals, 0), 0.25)

                elif channel == "DEM":
                    tile_median = np.median(band[valid])
                    vals = vals - tile_median

                samples[channel].append(vals)

    stats = {}

    for channel_name, channel_samples in samples.items():

        if not channel_samples:
            raise RuntimeError(
                f"No valid samples found for {channel_name}"
            )

        values = np.concatenate(channel_samples)

        # Clip outliers
        lower, upper = np.percentile(values, [1, 99])
        values = np.clip(values, lower, upper)

        # Calculate normalization statistics
        median = np.median(values)
        q25, q75 = np.percentile(values, [25, 75])
        iqr = q75 - q25

        if not np.isfinite(iqr) or iqr <= 0:
            raise RuntimeError(
                f"IQR is invalid for {channel_name}: {iqr}"
            )

        stats[channel_name] = {
            "median": float(median),
            "iqr": float(iqr),
            "n_samples": int(len(values)),
        }

    stats["max_res"] = float(max_res)

    return stats

def handle_outliers(
    image: np.ndarray, li: dict[str, int], band_indices: Sequence[int]) -> np.ndarray:
    """Fill and clip feature bands in place.

    Args:
        image: Feature image with bands on its first axis.
        li: Mapping from feature name to image band index.
        band_indices: Indices of bands to process.

    Returns:
        The updated feature image.
    """
    for band in ['DEM', 'SLOPE', 'RR', 'LAPLACE']:

        if band == 'SLOPE':
            try:
                band_index = band_indices.index(li["DEM_SLOPE"])
            except:
                band_index = band_indices.index(li["SLOPE"])
        else:
            band_index = band_indices.index(li[band])
        band_data = image[band_index]

        valid = np.isfinite(band_data)

        if not valid.any():
            raise ValueError(f"{band} contains no finite pixels")

        valid_data = band_data[valid]

        fill_value = np.median(valid_data)
        lo, hi = np.percentile(valid_data, [1, 99])

        band_data = np.where(valid, band_data, fill_value)
        band_data = np.clip(band_data, lo, hi)

        image[band_index] = band_data

    return image


def _make_annulus(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ring around the candidate, sized relative to its equivalent radius.

    Returns the mask (with a centre pixel set if it was empty) and the ring.
    """
    mask = mask.astype(bool)

    if not mask.any():
        mask = mask.copy()
        mask[mask.shape[0] // 2, mask.shape[1] // 2] = True

    radius = max(np.sqrt(mask.sum() / np.pi), 1.0)
    distance = distance_transform_edt(~mask)

    inner = max(1.0, 0.5 * radius)
    outer = max(3.0, 2.5 * radius)
    annulus = (distance >= inner) & (distance <= outer)

    # very small or clipped candidates
    if annulus.sum() < 16:
        annulus = (distance > 0) & (distance <= max(5.0, 4.0 * radius))

    return mask, annulus

def _fill_nodata(dem: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Replace non-finite pixels with the median. None if nothing is finite."""
    dem = np.asarray(dem)
    valid = np.isfinite(dem)
    if not valid.any():
        return None

    filled = np.where(valid, dem, np.median(dem[valid])).astype(np.float32)
    return filled, valid


def _circularity(mask: np.ndarray) -> float:
    """Calculate mask circularity from its area and perimeter."""
    p = perimeter(mask)
    return 4 * np.pi * np.count_nonzero(mask) / p**2 if p else 0.0


def build_veto_data(
    context: np.ndarray,
    context_mask: np.ndarray,
    context_width_m: float,
    candidate_diameter_m: float,
    candidate: np.ndarray,
    candidate_mask: np.ndarray) -> dict[str, np.ndarray] | None:

    """Band images, scalar features and mask for one candidate.

    Returns None if either DEM crop has no finite pixels.

    Args:
        context: Broader DEM crop around the candidate.
        context_mask: Candidate footprint within the context crop.
        context_width_m: Ground width represented by the context crop.
        candidate_diameter_m: Candidate diameter in metres.
        candidate: DEM crop for the candidate.
        candidate_mask: Candidate footprint in its local crop.

    Returns:
        Feature arrays for the candidate, or ``None`` if a crop has no valid data.
    """
    context_data = _fill_nodata(context)
    candidate_data = _fill_nodata(candidate)
    if context_data is None or candidate_data is None:
        return None

    context, context_valid = context_data
    candidate, candidate_valid = candidate_data
    candidate_mask = np.asarray(candidate_mask).astype(bool)
    context_mask, annulus = _make_annulus(np.asarray(context_mask))

    # prefer real DEM pixels, with fallbacks where a region has none
    inside_context = context_mask & context_valid
    if not inside_context.any():
        inside_context = context_mask

    annulus = annulus & context_valid
    if not annulus.any():
        annulus = context_valid & ~context_mask

    inside_candidate = candidate_mask & candidate_valid
    if not inside_candidate.any():
        inside_candidate = np.ones_like(candidate_mask)

    pixel_size_m = float(context_width_m) / context.shape[1]
    grad_y, grad_x = np.gradient(context, pixel_size_m)
    slope = np.hypot(grad_x, grad_y).astype(np.float32)

    depth = np.median(candidate[inside_candidate]) - float(np.mean(context[annulus]))

    scalar_features = np.asarray([
        np.mean(slope[inside_context]),
        np.mean(slope[annulus]),
        np.log1p(candidate_diameter_m),
        _circularity(candidate_mask),
        depth / (candidate_diameter_m / 2.0),
    ], dtype=np.float32)

    return {
        "context_image": derive_dem_bands(context),
        "candidate_image": derive_dem_bands(candidate),
        "scalar_features": scalar_features,
        "candidate_mask": candidate_mask.astype(np.float32),
    }


def x_y_to_long_lat(
    x: float,
    y: float,
    current_crs: str | int | CRS,
    target_crs: str | int | CRS = "EPSG:4326") -> tuple[float, float]:
    """Reproject a point between coordinate systems.

    Args:
        x: Point's horizontal coordinate in the source CRS.
        y: Point's vertical coordinate in the source CRS.
        current_crs: Source coordinate reference system.
        target_crs: Destination coordinate reference system.

    Returns:
        Reprojected coordinates in x/y order.
    """
    transformer = pyproj.Transformer.from_crs(current_crs, target_crs, always_xy=True)
    return transformer.transform(x, y)