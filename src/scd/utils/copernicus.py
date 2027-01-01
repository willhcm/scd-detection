import math
import os
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Iterable
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from osgeo import gdal # pyright: ignore[reportMissingImports]
from pyproj import CRS, Transformer

gdal.UseExceptions()

BUCKET = "copernicus-dem-30m"
NODATA = -9999


def tile_name(lat: float, lon: float) -> str:
    """Build the Copernicus DEM tile name for a latitude and longitude.

    Args:
        lat: Integer-degree latitude.
        lon: Integer-degree longitude.

    Returns:
        Copernicus tile identifier.
    """
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"

class Cop30Loader:
    """Downloads Copernicus 30 m DEM tiles from AWS S3 and warps them to UTM."""
    def __init__(self, tile_dir: str | Path, workers: int = 8) -> None:
        """Initialize the S3 loader and create its local tile directory.

        Args:
            tile_dir: Directory used to cache downloaded tiles.
            workers: Maximum number of concurrent download workers.
        """
        self.tile_dir = tile_dir
        self.workers = workers
        self.s3 = boto3.client(
            "s3", config=Config(signature_version=UNSIGNED, max_pool_connections=workers * 2)
        )
        self._have = None
        os.makedirs(tile_dir, exist_ok=True)

    def _listing(self) -> set[str]:
        """Return the set of tile names available in the public bucket."""
        if self._have is None:
            body = self.s3.get_object(Bucket=BUCKET, Key="tileList.txt")["Body"]
            self._have = set(body.read().decode().split())
        return self._have

    def wanted(
        self, epsg: str | int, lat_range: tuple[float, float] | None = None) -> tuple[list[str], tuple[float, float, float, float]]:
        """Find available tiles intersecting an EPSG area's bounds.

        Args:
            epsg: Coordinate reference system used to select the zone.
            lat_range: Optional minimum and maximum latitude.

        Returns:
            Available tile names and the CRS area's longitude/latitude bounds.
        """
        west, south, east, north = CRS.from_user_input(epsg).area_of_use.bounds
        if lat_range:
            south, north = max(south, lat_range[0]), min(north, lat_range[1])
        lons = range(math.floor(west) - 1, math.ceil(east) +1 )
        lats = range(math.floor(south - 1), math.ceil(north + 1))
        have = self._listing()
        names = [tile_name(la, (lo + 180) % 360 - 180) for la in lats for lo in lons]
        return [n for n in names if n in have], (west, south, east, north)

    def _fetch(self, name: str) -> str:
        """Download a tile unless it is already cached, then return its path."""
        target = os.path.join(self.tile_dir, name + ".tif")
        if os.path.exists(target):
            return target
        for attempt in range(3):
            try:
                self.s3.download_file(BUCKET, f"{name}/{name}.tif", target)
                return target
            except Exception:
                if os.path.exists(target):
                    os.remove(target)
                if attempt == 2:
                    raise

    def download(self, names: Iterable[str]) -> list[str]:
        """Download each requested tile concurrently.

        Args:
            names: Tile names to retrieve.

        Returns:
            Local paths to the downloaded or cached tiles.
        """
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(self._fetch, names))

    def warp_zone(
        self,
        epsg: str | int,
        out_path: str | Path,
        res: float = 30,
        buffer_deg: float = 0.25,
        lat_range: tuple[float, float] | None = None) -> str | Path:
        """Download and mosaic DEM tiles into a buffered projected raster.

        Args:
            epsg: Destination coordinate reference system.
            out_path: Output raster path.
            res: Output pixel size in projected units.
            buffer_deg: Geographic buffer added around the CRS area.
            lat_range: Optional latitude limits for tile selection.

        Returns:
            The output raster path.
        """
        names, (west, south, east, north) = self.wanted(epsg, lat_range)
        if not names:
            raise ValueError(f"no tiles for {epsg}")
        tiles = self.download(names)

        bounds = (
            west - buffer_deg,
            south - buffer_deg,
            east + buffer_deg,
            north + buffer_deg
        )

        to_zone = Transformer.from_crs("EPSG:4326", epsg, always_xy=True)
        out_bounds = to_zone.transform_bounds(*bounds, densify_pts=21)

        gdal.Warp(
            out_path,
            tiles,
            dstSRS=epsg,
            outputBounds=out_bounds,
            xRes=res,
            yRes=res,
            resampleAlg="cubic",
            srcNodata=NODATA,
            dstNodata=NODATA,
            outputType=gdal.GDT_Float32,
            multithread=True,
            warpMemoryLimit=4096,
            warpOptions=["NUM_THREADS=ALL_CPUS"],
            creationOptions=[
                "TILED=YES",
                "BLOCKXSIZE=512",
                "BLOCKYSIZE=512",
                "COMPRESS=DEFLATE",
                "PREDICTOR=3",
                "BIGTIFF=IF_SAFER",
            ],
        )
        return out_path