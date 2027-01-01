import numpy as np
import pytest

from scd.inference.deployer import TILE_ORDER, ResPredictor
from scd.modelling.maskrcnn import MaskRCNNDataset
from scd.utils import features as F

BANDS = ["DEM", "SLOPE", "RR", "LAPLACE"]
NORM_STATS = {"DEM": {"median": 0.0, "iqr": 2.0}, "SLOPE": {"median": 0.5, "iqr": 0.3}, "RR": {"median": 0.1, "iqr": 0.01}, "LAPLACE": {"median": 0.0, "iqr": 0.2}, "max_res": 30.0}


def disc(size: int = 101, radius: int = 20) -> np.ndarray:
    """Create a boolean circular mask centered in a square array."""
    rows, cols = np.mgrid[:size, :size] - size // 2
    return rows ** 2 + cols ** 2 <= radius ** 2


def test_flat_dem_has_no_relief() -> None:
    """Check a constant DEM produces zero terrain-derived features."""
    bands = F.derive_dem_bands(np.full((80, 80), 50.0))
    assert bands.shape == (4, 80, 80) and bands.dtype == np.float32
    np.testing.assert_allclose(bands[0], 50)
    np.testing.assert_allclose(bands[1:], 0, atol=1e-4)


def test_slope_of_a_ramp() -> None:
    """Check slope magnitude is consistent for horizontal and vertical ramps."""
    ramp = np.tile(np.arange(50.0), (50, 1))
    np.testing.assert_allclose(F.dem_slope(ramp)[5:-5, 5:-5], 8) # a sobel filter gives 8x the gradient
    np.testing.assert_allclose(F.dem_slope(ramp.T), F.dem_slope(ramp).T)


def test_depression_signs(dem: np.ndarray) -> None:
    """Check depression relief and Laplacian signs."""
    _, _, rr, _ = F.derive_dem_bands(dem)
    assert rr[100, 100] < -1
    assert F.dem_laplacian(np.where(disc(), -1.0, 0.0))[50, 71] < 0 # just outside the rim
    pit = np.zeros((9, 9))
    pit[4, 4] = -1
    assert F.dem_laplacian(pit)[4, 4] == 4


def test_residual_relief_ignores_absolute_height(dem: np.ndarray) -> None:
    """Check residual relief is unchanged by a constant elevation offset."""
    np.testing.assert_allclose(F.residual_relief(dem, 15), F.residual_relief(dem.astype(np.float64) + 1000, 15), atol=1e-4)


def test_handle_outliers_fills_and_clips(dem: np.ndarray) -> None:
    """Check invalid pixels are filled and extreme values are clipped."""
    image = F.derive_dem_bands(dem)
    image[2, 0, 0], image[2, 0, 1] = np.nan, 1e6
    valid = image[2][np.isfinite(image[2])]
    lo, hi = np.percentile(valid, [1, 99])
    out = F.handle_outliers(image, F.VETO_BAND_INDEX, [0, 1, 2, 3])
    assert np.isfinite(out).all()
    assert out[2, 0, 0] == pytest.approx(np.median(valid))
    assert out[2].min() >= lo - 1e-6 and out[2].max() <= hi + 1e-6


def test_handle_outliers_rejects_empty_band() -> None:
    """Check normalization rejects a band with no finite pixels."""
    with pytest.raises(ValueError):
        F.handle_outliers(np.full((4, 8, 8), np.nan), F.VETO_BAND_INDEX, [0, 1, 2, 3])


def test_normalisation_stats(tile_dir: Path) -> None:
    """Check fitted normalization statistics are valid and reproducible."""
    paths = sorted(tile_dir.glob("*.npz"))
    stats = F.estimate_normalization_stats(paths)
    assert set(stats) == {*BANDS, "max_res"}
    assert stats["max_res"] == 12
    assert abs(stats["DEM"]["median"]) < 0.1 # centred per tile, so tile height doesn't matter
    assert all(stats[band]["iqr"] > 0 for band in BANDS)
    assert stats == F.estimate_normalization_stats(paths)


def test_normalisation_stats_need_tiles() -> None:
    """Check normalization rejects an empty tile collection."""
    with pytest.raises(ValueError):
        F.estimate_normalization_stats([])


def test_training_and_inference_normalise_the_same(dem: np.ndarray) -> None:
    """Check training and deployment apply equivalent feature normalization."""
    bands = F.derive_dem_bands(dem)
    index = {name: i for i, name in enumerate(TILE_ORDER)}
    train = MaskRCNNDataset([], NORM_STATS)._normalise(F.handle_outliers(bands.copy(), index, [0, 1, 2, 3]), index, [0, 1, 2, 3])
    predictor = ResPredictor.__new__(ResPredictor) # skips __init__, which needs a full config
    predictor.norm_stats = NORM_STATS
    infer = predictor._prepare_tile(bands.copy())
    np.testing.assert_allclose(train, infer, atol=1e-3)
    assert np.abs(infer).max() == 20 # RR has a tiny IQR here, so the clip is reached


def test_annulus_surrounds_mask() -> None:
    """Check the generated annulus surrounds but does not overlap its mask."""
    mask, ring = F._make_annulus(disc())
    assert ring.any() and not (mask & ring).any()


def test_annulus_handles_empty_mask() -> None:
    """Check empty masks receive a center pixel and a non-empty annulus."""
    mask, ring = F._make_annulus(np.zeros((21, 21)))
    assert mask.sum() == 1 and mask[10, 10] and ring.any()


def test_fill_nodata() -> None:
    """Check nodata filling and the all-invalid case."""
    filled, valid = F._fill_nodata(np.array([[1.0, np.nan], [3.0, 5.0]]))
    np.testing.assert_array_equal(filled, [[1, 3], [3, 5]])
    assert valid.sum() == 3
    assert F._fill_nodata(np.full((2, 2), np.nan)) is None


def test_circularity() -> None:
    """Check circularity distinguishes round, elongated, and empty masks."""
    bar = np.zeros((101, 101), dtype=bool)
    bar[48:53, 10:90] = True
    assert F._circularity(disc()) == pytest.approx(1, abs=0.1)
    assert F._circularity(bar) < 0.4
    assert F._circularity(np.zeros((5, 5), dtype=bool)) == 0


def test_build_veto_data(dem: np.ndarray) -> None:
    """Check candidate bands and scalar features are constructed correctly."""
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[50:151, 50:151] = disc()
    data = F.build_veto_data(dem, mask, 200, 40, dem, mask)
    assert data["context_image"].shape == data["candidate_image"].shape == (4, 200, 200)
    scalars = dict(zip(F.VETO_SCALAR_NAMES, data["scalar_features"], strict=True))
    assert scalars["log_diameter"] == pytest.approx(np.log1p(40))
    assert scalars["depth_half_width_ratio"] < 0 # a depression sits below its surroundings
    assert scalars["candidate_mean_slope"] > scalars["annulus_mean_slope"]


def test_build_veto_data_without_dem() -> None:
    """Check veto feature creation skips crops without finite DEM values."""
    empty = np.full((50, 50), np.nan)
    assert F.build_veto_data(empty, np.ones((50, 50)), 50, 10, empty, np.ones((50, 50))) is None


def test_x_y_to_long_lat() -> None:
    """Check coordinate conversion returns the expected longitude and latitude."""
    lon, lat = F.x_y_to_long_lat(500000, 0, "EPSG:32630")
    assert lon == pytest.approx(-3) and lat == pytest.approx(0, abs=1e-6)
