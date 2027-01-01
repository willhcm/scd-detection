from pathlib import Path

import numpy as np
import pytest
import rasterio as rio
from rasterio.transform import from_origin

import scd.inference.system as system
from scd.utils.features import derive_dem_bands


@pytest.fixture(scope="session", autouse=True)
def init_system() -> None:
    """Initialize a small deterministic system configuration for tests."""
    system.init(cpu_count=2)


@pytest.fixture
def dem() -> np.ndarray:
    """Gentle slope with noise and a 3 m deep round depression in the middle."""
    rows, cols = np.mgrid[:200, :200]
    noise = np.random.default_rng(0).normal(0, 0.05, (200, 200))
    return (100 + 0.01 * cols + noise - 3 * np.exp(-((rows - 100) ** 2 + (cols - 100) ** 2) / (2 * 12 ** 2))).astype(np.float32)


@pytest.fixture
def dem_path(tmp_path: Path, dem: np.ndarray) -> Path:
    """The same DEM as a 1 m UTM GeoTIFF, with nodata in the top left corner."""
    data = dem.copy()
    data[:10, :10] = -9999
    path = tmp_path / "dem.tif"
    with rio.open(path, "w", driver="GTiff", height=200, width=200, count=1, dtype="float32", crs="EPSG:32630", transform=from_origin(500000, 5000000, 1, 1), nodata=-9999) as dst:
        dst.write(data, 1)
    return path


@pytest.fixture
def tile_dir(tmp_path: Path, dem: np.ndarray) -> Path:
    """Twelve small training tiles over three regions, half of them positive."""
    folder = tmp_path / "tiles"
    folder.mkdir()
    image = derive_dem_bands(dem)[:, 68:132, 68:132]
    for i in range(12):
        labels = np.zeros((64, 64), dtype=np.uint8)
        if i % 2:
            labels[20:30 + i, 20:30 + i] = 1
        np.savez(folder / f"tile_{i:02d}.npz", image=image + i, layer_names=["DEM", "DEM_SLOPE", "RR", "LAPLACE"], labels=labels, res=np.float32(1 + i), region="ABC"[i % 3], positive=bool(i % 2), bounds=[0.0, 0.0, 64.0, 64.0])
    return folder
