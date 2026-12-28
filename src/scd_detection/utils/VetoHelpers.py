import numpy as np
import pyproj
from scipy.ndimage import distance_transform_edt
from skimage.measure import perimeter
from helpers.DEMFeatures import derive_dem_bands

# order matches scalar_features, and is used for indexing across the repo
VETO_SCALAR_NAMES = (
    "candidate_mean_slope",
    "annulus_mean_slope",
    "log_diameter",
    "circularity",
    "depth_half_width_ratio",
)

VETO_BAND_INDEX = {"DEM": 0, "SLOPE": 1, "RR": 2, "LAPLACE": 3, "MASK": 4}


# ChatGPT assistance with _make_annulus and dem context functions
def _make_annulus(mask):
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


def _fill_nodata(dem):
    """Replace non-finite pixels with the median. None if nothing is finite."""
    dem = np.asarray(dem)
    valid = np.isfinite(dem)
    if not valid.any():
        return None

    filled = np.where(valid, dem, np.median(dem[valid])).astype(np.float32)
    return filled, valid


def _circularity(mask):
    p = perimeter(mask)
    return 4 * np.pi * np.count_nonzero(mask) / p**2 if p else 0.0


def build_veto_data(
    context,
    context_mask,
    context_width_m,
    candidate_diameter_m,
    candidate,
    candidate_mask):
    
    """Band images, scalar features and mask for one candidate.

    Returns None if either DEM crop has no finite pixels.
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


def x_y_to_long_lat(x, y, current_crs, target_crs="EPSG:4326"):
    """Reproject a point. Returns (lon, lat) for the default target."""
    transformer = pyproj.Transformer.from_crs(current_crs, target_crs, always_xy=True)
    return transformer.transform(x, y)