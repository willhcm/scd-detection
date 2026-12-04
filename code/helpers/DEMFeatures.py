import numpy as np
from scipy.ndimage import gaussian_filter, laplace, sobel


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


def derive_dem_bands(dem, sigma_px=12):
    dem = np.asarray(dem, dtype=np.float32)
    return np.stack(
        (
            dem,
            dem_slope(dem),
            residual_relief(dem, sigma_px),
            dem_laplacian(dem),
        )
    ).astype(np.float32)
