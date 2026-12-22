from scipy.ndimage import distance_transform_edt
import numpy as np
import pyproj
from skimage.measure import perimeter
import sys
from pathlib import Path
CODE_DIR = Path("../../../code").resolve()
sys.path.insert(0, str(CODE_DIR))
VETO_SCALAR_NAMES = (
    "candidate_mean_slope",
    "annulus_mean_slope",
    "log_diameter",
    "circularity",
    'depth_half_width_ratio')

from helpers.DEMFeatures import derive_dem_bands

VETO_BAND_INDEX = {'DEM': 0, 'SLOPE': 1, 'RR': 2, 'LAPLACE': 3, 'MASK': 4}
PAD = 60


# ChatGPT assistance with _make_annulus and dem context functions
def _make_annulus(candidate_mask):
    """
    Build an object-size-relative annulus outside the candidate.

    The distances are measured from the candidate boundary in pixels.
    """
    candidate_mask = candidate_mask.astype(bool)

    if not candidate_mask.any():
        candidate_mask = candidate_mask.copy()
        cy = candidate_mask.shape[0] // 2
        cx = candidate_mask.shape[1] // 2
        candidate_mask[cy, cx] = True

    # scd approx size
    equivalent_radius_px = max(
        np.sqrt(candidate_mask.sum() / np.pi),
        1.0)

    # distance from background to nearest foreground pixel (distance to SCD)
    distance_from_candidate = distance_transform_edt(
        ~candidate_mask)

    # annulus as a ring around SCD
    inner_distance = max(1.0, 0.5 * equivalent_radius_px)
    outer_distance = max(3.0, 2.5 * equivalent_radius_px)

    annulus = (distance_from_candidate >= inner_distance) & (distance_from_candidate <= outer_distance)

    # a fallback for very small or clipped candidates.
    if annulus.sum() < 16:
        annulus = (distance_from_candidate > 0) & (distance_from_candidate <= max(5.0, 4.0 * equivalent_radius_px))

    return candidate_mask, annulus


def build_veto_data(
    context,
    context_mask,
    context_width_m,
    candidate_diameter_m,
    candidate,
    candidate_mask):
    """
    Docstring
    """
    
    candidate_mask = np.asarray(candidate_mask).astype(bool)
    context_mask = np.asarray(context_mask).astype(bool)

    candidate = np.asarray(candidate)
    context = np.asarray(context)
    valid = np.isfinite(context)

    # generate wider DEM context branch
    if not valid.any():
        return None

    # Fill NODATA values in DEM with the median of valid values to avoid NaNs in calculations (handles very small regions where no data exists at edge of DEM scene)
    fill_value = float(np.nanmedian(context[valid]))
    context = np.where(valid, context, fill_value).astype(np.float32)
    context_mask, annulus = _make_annulus(context_mask)

    # fill for candidate
    candidate_data_valid = np.isfinite(candidate)
    if not candidate_data_valid.any():
        return None 
    candidate_fill = float(np.median(candidate[candidate_data_valid]))
    candidate = np.where(candidate_data_valid, candidate, candidate_fill).astype(np.float32)

    # Ensure that the candidate and annulus are within the valid DEM area
    context_candidate_valid = context_mask & valid
    candidate_valid = candidate_mask & candidate_data_valid
    annulus_valid = annulus & valid

    if not context_candidate_valid.any():
        context_candidate_valid = context_mask
    if not candidate_valid.any():
        candidate_valid = np.ones(candidate.shape, dtype=bool)

    # if no valid pixels in annulus, use all valid pixels outside candidate as annulus
    if not annulus_valid.any():
        annulus_valid = valid & ~context_mask

    # get values from masks 
    candidate_values = candidate[candidate_valid]
    annulus_values = context[annulus_valid]

    # calculate stats from these values.
    annulus_mean = float(np.mean(annulus_values))

    # repeat for slope
    h, width = context.shape
    pixel_size_m = float(context_width_m) / float(width)

    grad_y, grad_x = np.gradient(context, pixel_size_m, pixel_size_m)
    slope = np.hypot(grad_x, grad_y).astype(np.float32)

    candidate_slope = slope[context_candidate_valid]
    annulus_slope = slope[annulus_valid]

    depth = np.median(candidate_values) - annulus_mean
    depth_half_width_ratio = depth / (candidate_diameter_m / 2.0)

    area = np.count_nonzero(candidate_mask)
    p = perimeter(candidate_mask > 0)
    circularity = 4 * np.pi * area / p**2 if p else 0

    context_image = derive_dem_bands(context)
    candidate_image = derive_dem_bands(candidate)

    # same order as VETO_SCALAR_NAMES, used to reference indices throughout repo.
    scalar_features = np.asarray([
            float(np.mean(candidate_slope)), # avg slope in SCD
            float(np.mean(annulus_slope)), # avg slope in surrounding ring
            float(np.log1p(candidate_diameter_m)), # log of candidate diameter
            float(circularity),
            float(depth_half_width_ratio)], dtype=np.float32)

    out = {
        "context_image": context_image,
        "candidate_image": candidate_image,
        "scalar_features": scalar_features,
        "candidate_mask": candidate_mask.astype(np.float32)}

    return out

def x_y_to_long_lat(x, y, current_crs, target_crs="EPSG:4326"):
    """
    Convert x, y coordinates from current_crs to target_crs.
    """

    transformer = pyproj.Transformer.from_crs(current_crs, target_crs, always_xy=True)
    lon, lat = transformer.transform(x, y)
    return lon, lat
