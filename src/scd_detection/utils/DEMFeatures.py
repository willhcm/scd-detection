import numpy as np # pyright: ignore[reportMissingImports]
from scipy.ndimage import gaussian_filter, laplace, sobel
DEFAULT_FEATURES = ["DEM", "DEM_SLOPE", "RR", "LAPLACE"]

def dem_slope(dem):
    sx = sobel(dem, axis=0)
    sy = sobel(dem, axis=1)
    return np.sqrt(sx ** 2 + sy ** 2).astype(np.float32)


def residual_relief(dem, sigma_px):
    dem = np.asarray(dem, dtype=np.float64)
    smooth = gaussian_filter(dem, sigma=sigma_px)
    return (dem - smooth).astype(np.float32)


def dem_laplacian(dem):
    return laplace(dem).astype(np.float32)


def derive_dem_bands(dem, sigma_px=15):
    dem = np.asarray(dem, dtype=np.float32)
    return np.stack(
        (
            dem,
            dem_slope(dem),
            residual_relief(dem, sigma_px),
            dem_laplacian(dem),
        )
    ).astype(np.float32)

def _prepared_tile_resolution(archive):
    return float(archive["res"])

def estimate_normalization_stats(
    paths,
    n_pixels_per_tile=10000,
    seed=42):
    """
    Estimate training-set normalization statistics.

    Each training tile contributes approximately the same number
    of randomly sampled valid pixels.

    DEM is centred independently per tile using its median.
    Slope is transformed using a fourth-root transform.
    Outliers are clipped to the 0.5th and 99.5th percentiles.

    Returns:
        dict containing median/IQR and sample counts for:
            DEM, SLOPE, LAPLACE, RR
        Also includes maximum tile resolution.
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

def handle_outliers(image, li, band_indices):
    """
    Handle outliers in the DEM, Slope, RR, and Laplace bands
    by clipping to the 0.5th and 99.5th percentiles.

    Non-finite values are replaced with the median of the
    respective band.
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