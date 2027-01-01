from pathlib import Path
from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pytest
from rasterio.crs import CRS
from shapely.geometry import Point, box

from scd.utils import utils as U

BOUNDS = (500000, 4999800, 500200, 5000000) # extent of the dem_path fixture


@pytest.fixture
def labels(tmp_path: Path) -> U.ShapeLabels:
    """Create projected sample labels for tiling tests."""
    path = tmp_path / "labels.gpkg"
    shapes = [Point(500100, 4999900).buffer(15), Point(500140, 4999900).buffer(10), box(500005, 4999805, 500006, 4999806)]
    gpd.GeoDataFrame(geometry=shapes, crs="EPSG:32630").to_file(path)
    return U.ShapeLabels(path)


@pytest.mark.parametrize("crs, bounds, expected", [
    ("EPSG:4326", (-3.5, 51, -2.5, 52), 32630),
    ("EPSG:4326", (-47.5, -16, -46.5, -15), 32723),
    ("EPSG:32630", BOUNDS, 32630)])
def test_utm_epsg(
    crs: str, bounds: Sequence[float], expected: int) -> None:
    """Check UTM zones are selected from geographic and projected bounds."""
    assert U._utm_epsg(CRS.from_string(crs), bounds) == expected


def test_utm_epsg_needs_crs() -> None:
    """Check UTM selection requires a source CRS."""
    with pytest.raises(ValueError):
        U._utm_epsg(None, BOUNDS)


@pytest.mark.parametrize("bounds", [(0, 0, 1), (0, 0, 0, 1), (1, 0, 0, 1), (0, 0, np.nan, 1)])
def test_invalid_bounds(bounds: Sequence[float]) -> None:
    """Check malformed, reversed, and non-finite bounds are rejected."""
    with pytest.raises(ValueError):
        U._validate_bounds(bounds)


def test_centred_bounds() -> None:
    """Check centered square bounds agree across utility helpers."""
    assert U._centred_bounds(10, 20, 100, 0.1) == U.square_bounds(10, 20, 10) == (5, 15, 15, 25)


def test_bounds_inside() -> None:
    """Check containment at interior, equal, and exterior bounds."""
    assert U._bounds_inside((1, 1, 2, 2), (0, 0, 3, 3))
    assert U._bounds_inside((0, 0, 3, 3), (0, 0, 3, 3))
    assert not U._bounds_inside((1, 1, 4, 2), (0, 0, 3, 3))


def test_affine_puts_row_zero_at_the_north() -> None:
    """Check raster row zero maps to the northern edge."""
    np.testing.assert_allclose(U.affine_for((0, 0, 20, 10), np.zeros((4, 5, 10))), [2, 0, 0, 0, -2, 10])


def test_edge_shift_moves_towards_the_label() -> None:
    """Check edge labels shift a tile toward the affected edges."""
    label = np.zeros((10, 10))
    label[0], label[:, -1] = 1, 1 # runs off the north and east edges
    assert U._edge_shift(label, (0, 0, 10, 10), 1, 0.5, shift_px=2) == (2, 2, 12, 12)


def test_union_find() -> None:
    """Check union-find merges and reports connected groups."""
    groups = U.UnionFind(5)
    groups.union(0, 1)
    groups.union(1, 4)
    assert sorted(sorted(g) for g in groups.groups()) == [[0, 1, 4], [2], [3]]


def test_label_objects(labels: U.ShapeLabels) -> None:
    """Check projected object metadata and group geometry helpers."""
    big, small, tiny = labels.objects("EPSG:32630")
    assert big["diameter"] == pytest.approx(30, abs=0.5)
    assert (big["cx"], big["cy"]) == pytest.approx((500100, 4999900))
    assert len(labels.objects("EPSG:32630", min_area_m2=100)) == 2
    assert U._combined_bounds([big, small]) == pytest.approx((500085, 4999885, 500150, 4999915))
    assert U._group_diameter([big, small]) == pytest.approx(65)
    assert 500100 < U._area_weighted_centroid([big, small])[0] < 500120


def test_diameter_uses_the_long_side(tmp_path: Path) -> None:
    """Check elongated objects use their longer bounds dimension."""
    gpd.GeoDataFrame(geometry=[box(0, 0, 100, 10)], crs="EPSG:32630").to_file(tmp_path / "long.gpkg")
    assert U.ShapeLabels(tmp_path / "long.gpkg").objects("EPSG:32630")[0]["diameter"] == 100


def test_rasterise(labels: U.ShapeLabels) -> None:
    """Check label rasterization respects bounds and output resolution."""
    mask = labels.rasterise(BOUNDS, 200, "EPSG:32630")
    assert set(np.unique(mask)) == {0, 1}
    assert mask[100, 100] == 1 and mask[100, 140] == 1 and mask[20, 20] == 0
    assert mask.sum() == pytest.approx(np.pi * (15 ** 2 + 10 ** 2), rel=0.03)
    assert labels.rasterise((0, 0, 10, 10), 16, "EPSG:32630").sum() == 0


def test_reproject_to_shape(dem_path: Path, dem: np.ndarray) -> None:
    """Check reprojection returns the requested shape and preserves nodata."""
    source = U.WindowedDataSource.from_tiff(dem_path)
    out = source.reproject_to_shape(source.crs, BOUNDS, 200, 200)
    assert source.res == 1 and np.isnan(out[:9, :9]).all()
    np.testing.assert_allclose(out[20:, 20:], dem[20:, 20:], atol=1e-3)


def test_from_tiff_utm(dem_path: Path, tmp_path: Path) -> None:
    """Check UTM reprojection stores expected raster dimensions and resolution."""
    source = U.WindowedDataSource.from_tiff_utm(dem_path, resolution=2, dem_dir=tmp_path / "DEM")
    assert (source.width, source.height, source.res) == (100, 100, 2)
    assert Path(source.temp_path).parent == tmp_path / "DEM"


def test_dem_layers(dem_path: Path) -> None:
    """Check feature layers are built and padded edge tiles are skipped."""
    source = U.WindowedDataSource.from_tiff(dem_path)
    layers = U.dem_layers(source, U._centred_bounds(500100, 4999900, 64, 1), 64, 1)
    assert layers.shape == (4, 64, 64) and np.isfinite(layers).all()
    assert layers[2, 32, 32] < -1 # the depression in relief
    assert U.dem_layers(source, (500000, 4999800, 500064, 4999864), 64, 1) is None # padding runs off the DEM


def test_scene_tiler_clusters_neighbours(
    dem_path: Path, labels: U.ShapeLabels) -> None:
    """Check nearby labels cluster only within the configured distance."""
    tiler = U.SceneTiler(U.WindowedDataSource.from_tiff(dem_path), "A", labels)
    objects = labels.objects("EPSG:32630")
    sizes = lambda distance: sorted(len(g) for g in tiler._cluster_objects(objects, cluster_distance_m=distance))
    assert sizes(20) == [1, 2] # the two discs are 15 m apart
    assert sizes(10) == [1, 1, 1]
