from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path
import math
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Iterator

import rasterio as rio
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.features import rasterize
import matplotlib.pyplot as plt
from pyproj import CRS as PyCRS, Transformer
import geopandas as gpd
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import qmc
from shapely.geometry import box
from shapely.strtree import STRtree

import scd.inference.system as system
from scd.utils.features import dem_laplacian, dem_slope, VETO_SCALAR_NAMES, build_veto_data, x_y_to_long_lat

DEFAULT_TILE_SIZE = 800
MIN_NATIVE_RES_FACTOR = np.float32(1/3)
MAX_NATIVE_RES_FACTOR = 1.0
MIN_LABEL_NATIVE_PIXELS = 25
MIN_LABEL_AREA_M2 = 300.0
RR_SIGMA_PX = 15
MAX_TILE_ATTEMPTS = 10
OVERLAP_SIGMA_MULTIPLIER = 3
OVERLAP_PX = int(OVERLAP_SIGMA_MULTIPLIER * RR_SIGMA_PX)
DEFAULT_FEATURES = ("DEM", "DEM_SLOPE", "RR", "LAPLACE")
REPO_ROOT = Path(__file__).resolve().parents[3]


def prefetch(
    fn: Callable[[Any], Any], items: Iterable[Any], workers: int = 3) -> Iterator[tuple[Any, Any]]:
    """Yield input items alongside their completed threaded results.

    Args:
        fn: Function applied to each input.
        items: Values to process.
        workers: Maximum queued thread-pool tasks.

    Yields:
        Each input value and its corresponding function result.

    Returns:
        Iterator yielding input/result pairs.
    """
    it = iter(items)
    q = deque()
    with ThreadPoolExecutor(workers) as ex:
        for x in it:
            q.append((x, ex.submit(fn, x)))
            if len(q) >= workers:
                break
        while q:
            x, f = q.popleft()
            nxt = next(it, None)
            if nxt is not None:
                q.append((nxt, ex.submit(fn, nxt)))
            yield x, f.result()


class WindowedDataSource:
    """Reads and reprojects windows of a raster file."""

    def __init__(
        self,
        path: str | Path,
        type: str = "DEM",
        nominal_res: float | None = None,
        temp_path: str | Path | None = None) -> None:
        """Read raster metadata and retain its source and optional temp path."""
        self.path = path
        self.type = type

        # seperate temp path for reprojected raster, to be deleted at the end of the run.
        # will be the same as path when from_tiff class method is used, but saves deleting original raster if not.
        self.temp_path = temp_path

        # only read metadata here
        with rio.open(path) as src:
            self.crs = src.crs
            self.bounds = src.bounds
            self.width = src.width
            self.height = src.height
            self.transform = src.transform
            self.count = src.count

            # set res
            if nominal_res is None:
                self.res = float(abs(src.res[0]))
            else:
                self.res = float(nominal_res)

    @classmethod
    def from_tiff(cls, path: str | Path, type: str = "DEM") -> WindowedDataSource:
        """Create a data source directly from a GeoTIFF.

        Args:
            path: Raster path.
            type: Raster content type used when reading windows.

        Returns:
            Data source wrapping the raster.
        """
        return cls(path=path, type=type)

    @classmethod
    def from_tiff_utm(
        cls,
        path: str | Path,
        resolution: float | None = None,
        type: str = "DEM",
        dem_dir: str | Path | None = None) -> WindowedDataSource:
        """Reproject a GeoTIFF to UTM and create a windowed data source.

        Args:
            path: Source raster path.
            resolution: Optional output pixel size in metres.
            type: Raster content type.
            dem_dir: Optional directory for the temporary projected raster.

        Returns:
            Data source wrapping the projected raster.
        """

        with rio.open(path) as src:
            if src.crs is None:
                raise ValueError(f"Raster has no CRS: {path}")
            bounds = np.asarray(src.bounds, dtype=np.float64)
            if not np.isfinite(bounds).all():
                raise ValueError(
                    f"Raster has non-finite bounds: path={path}, "
                    f"crs={src.crs}, bounds={src.bounds}"
                )
            target_crs = CRS.from_epsg(_utm_epsg(src.crs, src.bounds))
            if resolution is None:
                projected_transform, _, _ = calculate_default_transform(
                    src.crs,
                    target_crs,
                    src.width,
                    src.height,
                    *src.bounds,
                )
                resolution = float(abs(projected_transform.a))

        temp_path = cls.reproject_raster(src_path=path, dst_crs=target_crs, resolution=resolution, dem_dir=dem_dir)
        
        return cls(path=temp_path, type=type, nominal_res=resolution, temp_path=temp_path)

    # add to a helper .py later
    @staticmethod
    def reproject_raster(
        src_path: str | Path,
        dst_crs: CRS | str | int,
        resolution: float | None = None,
        dem_dir: str | Path | None = None) -> str:
        """Reproject a raster into a temporary GeoTIFF.

        Args:
            src_path: Raster to reproject.
            dst_crs: Destination coordinate reference system.
            resolution: Optional output pixel size.
            dem_dir: Optional directory for the temporary raster.

        Returns:
            Temporary raster path, which the caller is responsible for deleting.
        """

        dem_dir = Path(dem_dir or REPO_ROOT / "temp" / uuid.uuid4().hex / "DEM")
        dem_dir.mkdir(parents=True, exist_ok=True)
        fd, dst_path = tempfile.mkstemp(suffix=".tif", dir=dem_dir)
        os.close(fd)

        with rio.open(src_path) as src:
            
            nodata = src.nodata if src.nodata is not None else -9999

            transform, width, height = calculate_default_transform(
                src.crs, dst_crs, src.width, src.height, *src.bounds,
                resolution=resolution)

            profile = src.profile.copy()
            profile.update(
                crs=dst_crs, transform=transform, width=width, height=height,
                dtype="float32", nodata=nodata,
                tiled=True, blockxsize=512, blockysize=512,
                compress="none", BIGTIFF="IF_SAFER")

            n = system.get().gdal_threads
            with rio.Env(GDAL_CACHEMAX=2048):
                with rio.open(dst_path, "w", **profile) as dst:
                    for i in range(1, src.count + 1):
                        reproject(
                            source=rio.band(src, i), destination=rio.band(dst, i),
                            src_nodata=nodata, dst_nodata=nodata,
                            resampling=Resampling.cubic,
                            num_threads=n, warp_mem_limit=1024)

        return dst_path

    def reproject_to_shape(
        self,
        target_crs: CRS | str | int,
        tile_bounds: tuple[float, float, float, float],
        out_width: int,
        out_height: int,
        resampling: Resampling = Resampling.cubic) -> np.ndarray:
        """Reproject a source window to an exact output shape.

        Args:
            target_crs: Coordinate system of the output tile.
            tile_bounds: Output bounds in that coordinate system.
            out_width: Output raster width.
            out_height: Output raster height.
            resampling: Resampling method used during reprojection.

        Returns:
            Reprojected raster array.
        """

        dst_transform = from_bounds(*tile_bounds, out_width, out_height)

        with rio.open(self.path) as src:

            if self.type == "RGB":

                out = np.full((3, out_height, out_width), np.nan, dtype=np.float32)

                for band_index in range(3):

                    reproject(
                        source=rio.band(src, band_index + 1),
                        destination=out[band_index],
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=dst_transform,
                        dst_crs=target_crs,
                        resampling=resampling,
                        dst_nodata=np.nan)
            
            else:
                out = np.full((out_height, out_width), np.nan, dtype=np.float32)

                reproject(
                    source=rio.band(src, 1),
                    destination=out,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=target_crs,
                    resampling=resampling,
                    dst_nodata=np.nan)

        return out

class DatasetRefiner():

    def __init__(self, dir: str | Path, region: str | None = None) -> None:
        """Initialize tile refinement for one directory and optional region."""
        self.dir = Path(dir)
        self.region = region
        self.tiles = self._get_region_tiles()

    def _find_duplicates(self, tile_path: Path) -> list[Path]:
        """Find tiles with more than half of their area overlapping this tile."""
        # find all duplicate tiles based on overlap
        with np.load(tile_path, allow_pickle=True) as tile:
            minx, miny, maxx, maxy = tile["bounds"]

        duplicates = []

        for other_path in self.tiles:

            if other_path == tile_path:
                continue

            if not other_path.exists():
                continue

            with np.load(other_path, allow_pickle=True) as other_tile:
                other_minx, other_miny, other_maxx, other_maxy = other_tile["bounds"]

            overlap_minx = max(minx, other_minx)
            overlap_miny = max(miny, other_miny)
            overlap_maxx = min(maxx, other_maxx)
            overlap_maxy = min(maxy, other_maxy)

            if overlap_minx < overlap_maxx and overlap_miny < overlap_maxy:

                overlap_area = (
                    (overlap_maxx - overlap_minx)
                    * (overlap_maxy - overlap_miny)
                )

                tile_area = (maxx - minx) * (maxy - miny)

                if overlap_area / tile_area > 0.5:
                    duplicates.append(other_path)

        return duplicates

    def _resolve_duplicates(
        self, tile_path: Path, duplicates: list[Path] | None = None) -> None:
        """Interactively retain one tile from an overlapping group."""

        if duplicates is None:
            duplicates = self._find_duplicates(tile_path)

        if not duplicates:
            return

        paths = [tile_path] + duplicates
        n_tiles = len(paths)

        plot_data = []

        for path in paths:
            with np.load(path, allow_pickle=True) as tile:
                image = np.array(tile["image"][0])
                res = tile["res"].item()

            plot_data.append((image, res))

        # if there are more than 5 tiles, plot them in one row
        if n_tiles < 5:

            fig, axs = plt.subplots(
                1,
                n_tiles,
                figsize=(15, 10),
                squeeze=False
            )

        else:

            ncols = int(np.ceil(n_tiles / 2))

            fig, axs = plt.subplots(
                2,
                ncols,
                figsize=(15, 10),
                squeeze=False
            )

        axs = axs.flatten()

        for i, (image, res) in enumerate(plot_data):

            axs[i].imshow(image, cmap='gray')

            if i == 0:
                axs[i].set_title(f"0: Original Tile, res={res:.2f}m")
            else:
                axs[i].set_title(f"{i}: Duplicate, res={res:.2f}m")

        for i in range(n_tiles, len(axs)):
            axs[i].axis("off")

        plt.show()

        choice = input(
            f"Enter the number of the tile to keep (0-{n_tiles - 1}), "
            "or 'd' to delete all: "
        ).strip().lower()

        if choice == 'd':

            for path in paths:
                if path.exists():
                    path.unlink()

            plt.close()
            return

        try:
            choice = int(choice)

            if choice < 0 or choice >= n_tiles:
                print("Invalid input; duplicates not resolved.")
                return

            for i, path in enumerate(paths):

                if i == choice:
                    continue

                if path.exists():
                    path.unlink()

            plt.close()

        except ValueError:
            print("Invalid input; duplicates not resolved.")
            return

    def _has_duplicates(self, tile_path: Path) -> bool:
        """Return whether a tile overlaps another tile substantially."""
        return len(self._find_duplicates(tile_path)) > 0

    def fix_duplicates(self) -> None:
        """Find and interactively resolve duplicate tiles.

        Returns:
            None.
        """
        # check for duplicates and resolve them
        # refresh tiles after each deletion

        while True:

            self.tiles = self._get_region_tiles()
            duplicate_found = False

            for tile_path in self.tiles:

                duplicates = self._find_duplicates(tile_path)

                if duplicates:

                    self._resolve_duplicates(
                        tile_path,
                        duplicates
                    )

                    duplicate_found = True
                    break

            if not duplicate_found:
                break

    def refine(self) -> None:
        """Review tiles interactively and remove rejected examples.

        Returns:
            None.
        """
        # refine dataset by manually accepting or rejecting tiles based on visual inspection
        self.tiles = self._get_region_tiles()

        for path in self.tiles:

            if not path.exists():
                continue

            with np.load(path, allow_pickle=True) as tile:
                self._view_tile(tile)

            answer = input(
                "r=RETAIN, x=REJECT, s=SKIP, q=QUIT: "
            ).strip().lower()

            if answer == "q":
                break

            if answer == "s":
                continue

            if answer == "r":
                continue

            elif answer == "x":

                if path.exists():
                    path.unlink()

            else:
                print("Invalid input; candidate skipped.")
                continue

    def _view_tile(self, tile: np.lib.npyio.NpzFile) -> None:
        """Display image bands and labels for one tile."""
        # view a specific tile
        image = tile['image'][:2]
        labels = tile['labels']

        fig, axs = plt.subplots(1, 3, figsize=(15, 10))

        for i, band in enumerate(image):
            axs[i].imshow(band, cmap='terrain')
            axs[i].set_title(f"Band {i}")

        axs[2].imshow(labels, cmap='gray')
        axs[2].set_title("Labels")

        plt.show()

    def _get_region_tiles(self) -> list[Path]:
        """Return archive paths matching the configured region."""
        # return a list of tiles in the directory that match the region
        tiles = []

        for path in self.dir.glob("*.npz"):

            with np.load(path, allow_pickle=True) as f:

                if self.region is None:
                    tiles.append(path)

                elif f["region"].item() == self.region:
                    tiles.append(path)

        return tiles
    
def _utm_epsg(
    src_crs: CRS | str | int | None,
    bounds: Sequence[float]) -> int:
    """Choose the UTM EPSG code covering the center of raster bounds."""
    if src_crs is None:
        raise ValueError("no source CRS, can't pick a UTM zone")

    crs = PyCRS.from_user_input(src_crs)
    epsg = crs.to_epsg()
    if crs.is_projected and crs.utm_zone is not None and epsg is not None:
        return epsg

    minx, miny, maxx, maxy = bounds
    x, y = (minx + maxx) / 2, (miny + maxy) / 2
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
    if not (np.isfinite(lon) and np.isfinite(lat)):
        raise ValueError(f"bad centre transform: crs={src_crs}, bounds={bounds}")

    zone = int((lon + 180) / 6) + 1
    return (32600 if lat >= 0 else 32700) + zone

def _validate_bounds(
    bounds: Sequence[float]) -> tuple[float, float, float, float]:
    """Validate and normalize finite positive-area bounds."""
    if len(bounds) != 4:
        raise ValueError("Bounds must be (minx, miny, maxx, maxy).")
    minx, miny, maxx, maxy = map(float, bounds)
    if not all(math.isfinite(value) for value in (minx, miny, maxx, maxy)):
        raise ValueError("Bounds must contain only finite values.")
    if minx >= maxx or miny >= maxy:
        raise ValueError("Bounds must have positive width and height.")
    return minx, miny, maxx, maxy


class ShapeLabels:
    """Load vector labels and provide projected objects or raster masks."""

    def __init__(self, path: str | Path) -> None:
        """Load vector label geometries and validate their coordinate system."""
        self.path = Path(path)
        self.gdf = gpd.read_file(self.path)
        if self.gdf.crs is None:
            raise ValueError(f"Label file has no coordinate reference system: {path}")
        self.gdf = self.gdf[self.gdf.geometry.notnull() & ~self.gdf.geometry.is_empty].copy()
        self._proj = None

    def _projected(
        self, crs: CRS | str | int, min_area_m2: float | None = None) -> gpd.GeoDataFrame:
        """Return cached labels projected to a CRS, optionally area-filtered."""
        if self._proj is None or self._proj.crs != crs:
            self._proj = self.gdf.to_crs(crs)
        if min_area_m2 is None:
            return self._proj

        min_area_m2 = float(min_area_m2)
        if not math.isfinite(min_area_m2) or min_area_m2 <= 0:
            raise ValueError("min_area_m2 must be finite and positive.")
        return self._proj.loc[self._proj.geometry.area >= min_area_m2]

    def objects(
        self, target_crs: CRS | str | int, min_area_m2: float | None = None) -> list[dict[str, Any]]:
        """Return projected label objects with placement metadata.

        Args:
            target_crs: Coordinate system used for projected geometry.
            min_area_m2: Optional minimum polygon area.

        Returns:
            Valid objects with geometry, centroid, bounds, area, and diameter.
        """
        gdf = self._projected(target_crs, min_area_m2)
        objects = []
        for object_id, geom in enumerate(gdf.geometry):
            if geom is None or geom.is_empty:
                continue
            area = float(geom.area)
            if not math.isfinite(area) or area <= 0:
                continue

            minx, miny, maxx, maxy = geom.bounds
            equivalent_diameter = 2.0 * math.sqrt(area / math.pi)
            diameter = max(equivalent_diameter, maxx - minx, maxy - miny)
            centroid = geom.centroid
            objects.append(
                {
                    "id": object_id,
                    "geom": geom,
                    "cx": float(centroid.x),
                    "cy": float(centroid.y),
                    "area": area,
                    "diameter": float(diameter),
                    "bounds": (minx, miny, maxx, maxy),
                }
            )
        return objects

    def rasterise(
        self,
        tile_bounds: Sequence[float],
        tile_size: int,
        target_crs: CRS | str | int,
        min_area_m2: float | None = None) -> np.ndarray:
        """Rasterize labels intersecting a tile to a binary mask.

        Args:
            tile_bounds: Output bounds in the target coordinate system.
            tile_size: Width and height of the square output mask.
            target_crs: Coordinate system of the tile bounds.
            min_area_m2: Optional minimum polygon area.

        Returns:
            A uint8 mask with one for labeled pixels.
        """
        minx, miny, maxx, maxy = _validate_bounds(tile_bounds)
        if tile_size < 1:
            raise ValueError("tile_size must be positive.")

        gdf = self._projected(target_crs, min_area_m2)
        if gdf.empty:
            return np.zeros((tile_size, tile_size), dtype=np.uint8)
        hits = gdf.sindex.query(box(minx, miny, maxx, maxy), predicate="intersects")
        shapes = [(geom, 1) for geom in gdf.geometry.iloc[hits] if not geom.is_empty]
        if not shapes:
            return np.zeros((tile_size, tile_size), dtype=np.uint8)

        transform = from_bounds(minx, miny, maxx, maxy, tile_size, tile_size)
        return rasterize(
            shapes, out_shape=(tile_size, tile_size), transform=transform,
            fill=0, dtype=np.uint8, all_touched=False,
        )


def _feature_registry() -> dict[str, Callable[[dict[str, np.ndarray]], np.ndarray]]:
    """Map derived feature names to their DEM transformation functions."""
    return {
        "DEM_SLOPE": lambda available: dem_slope(available["DEM"]),
        "RR": lambda available: (available["DEM"] - gaussian_filter(available["DEM"], sigma=RR_SIGMA_PX)).astype(np.float32),
        "LAPLACE": lambda available: dem_laplacian(available["DEM"]),
    }


def _centred_bounds(
    cx: float, cy: float, tile_size: int, res: float) -> tuple[float, float, float, float]:
    """Return square bounds centered at a coordinate."""
    half_width = tile_size * res / 2
    return cx - half_width, cy - half_width, cx + half_width, cy + half_width


def _bounds_inside(
    inner: Sequence[float], outer: Sequence[float]) -> bool:
    """Return whether one bounds rectangle is contained in another."""
    ix0, iy0, ix1, iy1 = inner
    ox0, oy0, ox1, oy1 = outer
    return ix0 >= ox0 and iy0 >= oy0 and ix1 <= ox1 and iy1 <= oy1


def _combined_bounds(
    objects: Sequence[dict[str, Any]]) -> tuple[float, float, float, float]:
    """Return the union bounds for a non-empty object group."""
    if not objects:
        raise ValueError("Cannot combine bounds for an empty object group.")
    bounds = np.asarray([obj["bounds"] for obj in objects], dtype=float)
    return tuple(map(float, (bounds[:, 0].min(), bounds[:, 1].min(),
                             bounds[:, 2].max(), bounds[:, 3].max())))


def _area_weighted_centroid(
    objects: Sequence[dict[str, Any]]) -> tuple[float, float]:
    """Calculate an area-weighted center for a non-empty object group."""
    if not objects:
        raise ValueError("Cannot find a centroid for an empty object group.")
    areas = np.asarray([max(obj["area"], 1e-6) for obj in objects])
    xs = np.asarray([obj["cx"] for obj in objects])
    ys = np.asarray([obj["cy"] for obj in objects])
    return float(np.dot(xs, areas) / areas.sum()), float(np.dot(ys, areas) / areas.sum())


def _group_diameter(objects: Sequence[dict[str, Any]]) -> float:
    """Return the larger of group bounds and member diameters."""
    minx, miny, maxx, maxy = _combined_bounds(objects)
    bbox_diameter = max(maxx - minx, maxy - miny)
    return float(max(bbox_diameter, max(obj["diameter"] for obj in objects)))


class UnionFind:
    """Disjoint-set structure used to group nearby label objects."""

    def __init__(self, size: int) -> None:
        """Create a disjoint-set structure with ``size`` elements."""
        if size < 0:
            raise ValueError("size cannot be negative.")
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        """Return the representative root for an element.

        Args:
            item: Element index to look up.

        Returns:
            Root index for the element's set.
        """
        if not 0 <= item < len(self.parent):
            raise IndexError("UnionFind index out of range.")
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, first: int, second: int) -> None:
        """Merge the sets containing two elements.

        Args:
            first: Index of the first element.
            second: Index of the second element.

        Returns:
            None.
        """
        a, b = self.find(first), self.find(second)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1

    def groups(self) -> list[list[int]]:
        """Return the current disjoint sets as lists of element indices.

        Returns:
            Groups of connected element indices.
        """
        grouped = {}
        for item in range(len(self.parent)):
            grouped.setdefault(self.find(item), []).append(item)
        return list(grouped.values())


def _edge_shift(
    label: np.ndarray,
    tile_bounds: Sequence[float],
    res: float,
    tolerance: float,
    shift_px: int = 32) -> tuple[float, float, float, float]:
    """Nudge a tile away from the edges that label pixels run off.

    Row 0 is the north edge, column 0 the west edge. A label hitting an edge
    means the object continues past it, so the tile moves towards that edge.
    """
    step = shift_px * res
    north = label[0].mean() > tolerance
    south = label[-1].mean() > tolerance
    west = label[:, 0].mean() > tolerance
    east = label[:, -1].mean() > tolerance
    dx = step * (int(east) - int(west))
    dy = step * (int(north) - int(south))
    minx, miny, maxx, maxy = tile_bounds
    return minx + dx, miny + dy, maxx + dx, maxy + dy


def dem_layers(
    dem_source: WindowedDataSource,
    bounds: Sequence[float],
    tile_size: int,
    res: float,
    skip_edge_tiles: bool = True) -> np.ndarray | None:
    """Build the stacked DEM feature layers for a tile.

    Args:
        dem_source: Projected DEM source.
        bounds: Tile bounds in the DEM coordinate system.
        tile_size: Width and height of the output tile.
        res: Output resolution in metres.
        skip_edge_tiles: Whether to reject tiles extending beyond the raster.

    Returns:
        Feature bands, or ``None`` when the padded tile is outside the DEM.
    """
    minx, miny, maxx, maxy = _validate_bounds(bounds)
    pad_m = OVERLAP_PX * res
    padded = (minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m)
    if skip_edge_tiles and not _bounds_inside(padded, dem_source.bounds):
        return None

    size = tile_size + 2 * OVERLAP_PX
    # averaging avoids aliasing when pulling the DEM down to a coarser grid
    method = Resampling.average if res > dem_source.res else Resampling.cubic
    dem = dem_source.reproject_to_shape(
        dem_source.crs, padded, size, size, method
    ).astype(np.float32)

    feats = {"DEM": dem}
    registry = _feature_registry()
    for name in DEFAULT_FEATURES[1:]:
        feats[name] = registry[name](feats)

    crop = slice(OVERLAP_PX, OVERLAP_PX + tile_size)
    return np.stack([feats[n][crop, crop] for n in DEFAULT_FEATURES]).astype(np.float32)


def georeferencing(
    crs: CRS, request: dict[str, Any]) -> dict[str, np.ndarray]:
    """Build serialized georeferencing fields for a tile request.

    Args:
        crs: Coordinate reference system of the tile.
        request: Tile bounds, resolution, and size.

    Returns:
        Georeferencing values as NumPy arrays for archive storage.
    """
    size = request["tile_size"]
    bounds = np.asarray(request["bounds"], dtype=np.float64)
    transform = from_bounds(*bounds, size, size)
    return {
        "res": np.asarray(request["res"], dtype=np.float32),
        "crs": np.asarray(str(crs)),
        "bounds": bounds,
        # rasterio Affine coefficients: a, b, c, d, e, f
        "transform": np.asarray(tuple(transform)[:6], dtype=np.float64),
        "width": np.asarray(size, dtype=np.int32),
        "height": np.asarray(size, dtype=np.int32),
    }


class SceneTiler:
    """Build and export scale-normalised positive tiles from a DEM and its labels."""

    def __init__(
        self, dem_source: WindowedDataSource, region: str, label_shp: ShapeLabels) -> None:
        """Initialize DEM tiling and label metadata.

        Args:
            dem_source: Projected DEM source.
            region: Region name stored in generated tile files.
            label_shp: Vector labels to rasterize into tiles.
        """
        if not isinstance(dem_source, WindowedDataSource):
            raise TypeError("SceneTiler requires a DEM WindowedDataSource.")
        if dem_source.crs is None:
            raise ValueError("DEM source must have a CRS.")
        if not isinstance(label_shp, ShapeLabels):
            raise TypeError("label_shp must be a ShapeLabels instance.")

        self.dem_source = dem_source
        self.label_shp = label_shp
        self.target_crs = dem_source.crs
        self.region = region
        self.dem_bounds = dem_source.bounds
        self.native_resolution = float(dem_source.res)
        if not math.isfinite(self.native_resolution) or self.native_resolution <= 0:
            raise ValueError("DEM source resolution must be finite and positive.")
        self.min_label_area_m2 = max(
            self.native_resolution ** 2 * MIN_LABEL_NATIVE_PIXELS,
            MIN_LABEL_AREA_M2,
        )
        self.min_tile_res = MIN_NATIVE_RES_FACTOR * self.native_resolution
        self.layer_names = [*DEFAULT_FEATURES, "LABELS"]
        self.layer_index = {name: i for i, name in enumerate(self.layer_names)}

    def _validate_tile_request(self, tile_size: int, res: float) -> None:
        """Validate tile dimensions and resolution against the native DEM."""
        if not isinstance(tile_size, (int, np.integer)) or tile_size < 1:
            raise ValueError("tile_size must be a positive integer.")
        if not math.isfinite(float(res)) or float(res) <= 0:
            raise ValueError("Resolution must be finite and positive.")
        if float(res) < self.min_tile_res:
            raise ValueError(
                f"Resolution cannot be below {MIN_NATIVE_RES_FACTOR:g} times "
                f"native resolution ({self.min_tile_res:g})."
            )

    @staticmethod
    def _validate_fraction(
        value: float, name: str, allow_zero: bool = False) -> float:
        """Validate a finite fraction in the allowed interval."""
        value = float(value)
        minimum_ok = value >= 0 if allow_zero else value > 0
        if not math.isfinite(value) or not minimum_ok or value > 1:
            left = "0" if allow_zero else "0 (exclusive)"
            raise ValueError(f"{name} must be in [{left}, 1].")
        return value

    def tile_and_export(
        self,
        tile_size: int = DEFAULT_TILE_SIZE,
        out_path: str | Path | None = None,
        obj_frac_range: tuple[float, float] = (0.1, 0.20),
        seed: int = 42,
        empty_threshold: float = 0.2,
        min_res: float | None = None,
        max_res: float | None = None,
        cluster: bool = False,
        cluster_distance_m: float | None = None,
        cluster_factor: float = 0.35,
        jitter_frac: float = 0.10,
        edge_tolerance: float = 0.10,
        skip_edge_tiles: bool = True,
        region: str | None = None) -> None:
        """Export one tile per label, or per group of nearby labels if cluster is True.

        Resolution is chosen so the object spans a random fraction of the tile within obj_frac_range.

        Args:
            tile_size: Width and height of each output tile in pixels.
            out_path: Destination directory for tile archives.
            obj_frac_range: Range of object-to-tile size fractions.
            seed: Random seed for tile placement.
            empty_threshold: Maximum permitted empty-pixel fraction.
            min_res: Optional minimum tile resolution.
            max_res: Optional maximum tile resolution.
            cluster: Whether to group nearby labels into one tile.
            cluster_distance_m: Optional fixed maximum grouping distance.
            cluster_factor: Grouping distance as a fraction of object diameter.
            jitter_frac: Maximum placement jitter as a fraction of tile width.
            edge_tolerance: Maximum label fraction allowed along tile edges.
            skip_edge_tiles: Whether to reject tiles outside the DEM bounds.
            region: Optional region name override.

        Returns:
            None.
        """
        if out_path is None:
            raise ValueError("out_path is required.")
        if not isinstance(tile_size, (int, np.integer)) or tile_size < 1:
            raise ValueError("tile_size must be a positive integer.")
        if len(obj_frac_range) != 2:
            raise ValueError("obj_frac_range must contain two fractions.")
        obj_frac_min, obj_frac_max = map(float, obj_frac_range)
        if (
            not 0 < obj_frac_min <= obj_frac_max <= 1
            or not math.isfinite(obj_frac_min)
            or not math.isfinite(obj_frac_max)
        ):
            raise ValueError("obj_frac_range must satisfy 0 < min <= max <= 1.")
        empty_threshold = self._validate_fraction(empty_threshold, "empty_threshold", True)
        edge_tolerance = self._validate_fraction(edge_tolerance, "edge_tolerance", True)
        jitter_frac = float(jitter_frac)
        cluster_factor = float(cluster_factor)
        if not math.isfinite(jitter_frac) or not 0 <= jitter_frac <= 1:
            raise ValueError("jitter_frac must be between 0 and 1.")
        if not math.isfinite(cluster_factor) or cluster_factor < 0:
            raise ValueError("cluster_factor must be finite and non-negative.")
        if cluster_distance_m is not None:
            cluster_distance_m = float(cluster_distance_m)
            if not math.isfinite(cluster_distance_m) or cluster_distance_m < 0:
                raise ValueError("cluster_distance_m must be finite and non-negative.")
        if min_res is not None:
            min_res = float(min_res)
            if not math.isfinite(min_res) or min_res <= 0:
                raise ValueError("min_res must be finite and positive.")
            min_res = max(min_res, self.min_tile_res)
        else:
            min_res = self.min_tile_res
        if max_res is None:
            max_res = MAX_NATIVE_RES_FACTOR * self.native_resolution
        else:
            max_res = float(max_res)
            if not math.isfinite(max_res) or max_res <= 0:
                raise ValueError("max_res must be finite and positive.")
        if max_res < self.min_tile_res:
            raise ValueError(
                f"max_res cannot be below {MIN_NATIVE_RES_FACTOR:g} times "
                f"native resolution ({self.min_tile_res:g})."
            )
        if min_res > max_res:
            raise ValueError("min_res cannot exceed max_res.")

        if region is None:
            region = self.region

        output_dir = Path(out_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        objects = self.label_shp.objects(
            self.target_crs, min_area_m2=self.min_label_area_m2
        )
        object_tree = STRtree([obj["geom"] for obj in objects])
        print(f"Found {len(objects)} labelled objects")

        if cluster:
            groups = self._cluster_objects(
                objects,
                cluster_factor=cluster_factor,
                cluster_distance_m=cluster_distance_m,
            )
        else:
            groups = [[obj] for obj in objects]

        grouped_count = sum(len(group) > 1 for group in groups)
        print(
            f"Using {len(groups)} object groups "
            f"({grouped_count} grouped, {len(groups) - grouped_count} individual)"
        )

        exported_positive = 0
        covered = set()
        failures = Counter()
        tile_counter = 0

        # a group that can't be placed is split and its members retried alone
        queue = deque(groups)
        while queue:
            group = [obj for obj in queue.popleft() if obj["id"] not in covered]
            if not group:
                continue

            tile, request, reason = self._place_group(
                group, tile_size, rng, (obj_frac_min, obj_frac_max), min_res, max_res,
                jitter_frac, edge_tolerance, empty_threshold, skip_edge_tiles,
            )
            if tile is None:
                if len(group) > 1:
                    queue.extend([obj] for obj in group)
                else:
                    failures[reason] += 1
                continue

            in_tile = object_tree.query(box(*request["bounds"]), predicate="intersects")
            request["object_ids"] = np.asarray(
                [objects[i]["id"] for i in in_tile], dtype=np.int32
            )
            # only objects that sit fully inside the tile count as covered
            covered.update(
                objects[i]["id"] for i in in_tile
                if _bounds_inside(objects[i]["bounds"], request["bounds"])
            )
            request["group_size"] = len(group)

            name, tile_counter = self._tile_name(output_dir, tile_counter)
            self._save_tile(tile, request, output_dir, name, positive=True, region=region)
            exported_positive += 1

        print(f"Done. {exported_positive} tiles, {sum(failures.values())} objects failed.")
        if failures:
            print("Failure reasons:", dict(failures))
        print(f"Covered {len(covered)}/{len(objects)} labelled objects.")

    def _place_group(
        self,
        group: Sequence[dict[str, Any]],
        tile_size: int,
        rng: np.random.Generator,
        obj_frac_range: tuple[float, float],
        min_res: float,
        max_res: float,
        jitter_frac: float,
        edge_tolerance: float,
        empty_threshold: float,
        skip_edge_tiles: bool) -> tuple[np.ndarray | None, dict[str, Any] | None, str | None]:
        """Find a valid tile request for an object group."""
        request = None
        reason = "off_dem"
        for _ in range(MAX_TILE_ATTEMPTS):
            if request is None:
                request = self._make_scale_normalised_request(
                    group, tile_size, rng, obj_frac_range, min_res, max_res,
                    jitter_frac, skip_edge_tiles,
                )
                if request is None:
                    reason = "off_dem"
                    continue

            tile = self._build_tile(request["bounds"], tile_size, request["res"],
                                    skip_edge_tiles=skip_edge_tiles)
            if tile is None:
                request, reason = None, "padded_off_dem"
                continue
            if self._is_mostly_empty(tile, empty_threshold):
                request, reason = None, "empty"
                continue

            label = tile[self.layer_index["LABELS"]]
            coverage = float(label.sum()) / label.size
            if coverage <= 0 or coverage > 0.6:
                request, reason = None, "coverage"
                continue

            if self._edge_label_fraction(label) <= edge_tolerance:
                return tile, request, None

            reason = "edge_labels"
            request["bounds"] = _edge_shift(label, request["bounds"], request["res"],
                                            edge_tolerance)
        return None, None, reason

    def _cluster_objects(
        self,
        objects: Sequence[dict[str, Any]],
        cluster_factor: float = 0.35,
        cluster_distance_m: float | None = None) -> list[list[dict[str, Any]]]:
        """Group objects whose edges are within reach of each other.

        Reach is cluster_distance_m if given, otherwise cluster_factor times the
        object's own diameter. The gap is measured between geometries, not centroids.
        """
        if not objects:
            return []
        uf = UnionFind(len(objects))
        tree = STRtree([obj["geom"] for obj in objects])
        for i, obj in enumerate(objects):
            reach = cluster_distance_m
            if reach is None:
                reach = cluster_factor * obj["diameter"]
            for j in tree.query(obj["geom"], predicate="dwithin", distance=reach):
                if j != i:
                    uf.union(i, j)
        return [[objects[k] for k in idx] for idx in uf.groups()]

    def _make_scale_normalised_request(
        self,
        group: Sequence[dict[str, Any]],
        tile_size: int,
        rng: np.random.Generator,
        obj_frac_range: tuple[float, float],
        min_res: float,
        max_res: float,
        jitter_frac: float,
        skip_edge_tiles: bool) -> dict[str, Any] | None:
        """Choose a scale-normalized request for an object group."""

        target_fraction = float(rng.uniform(*obj_frac_range))
        res = _group_diameter(group) / target_fraction / tile_size
        res = min(max(res, min_res), max_res)
        tile_width_m = res * tile_size

        center_x, center_y = _area_weighted_centroid(group)
        gx0, gy0, gx1, gy1 = _combined_bounds(group)
        half_width = tile_width_m / 2
        margin = 0.02 * tile_width_m
        min_cx, max_cx = gx1 + margin - half_width, gx0 - margin + half_width
        min_cy, max_cy = gy1 + margin - half_width, gy0 - margin + half_width

        if min_cx <= max_cx:
            center_x = rng.uniform(min_cx, max_cx)
        if min_cy <= max_cy:
            center_y = rng.uniform(min_cy, max_cy)

        max_jitter = half_width * jitter_frac
        center_x += rng.uniform(-max_jitter, max_jitter)
        center_y += rng.uniform(-max_jitter, max_jitter)
        if min_cx <= max_cx:
            center_x = float(np.clip(center_x, min_cx, max_cx))
        if min_cy <= max_cy:
            center_y = float(np.clip(center_y, min_cy, max_cy))

        bounds = _centred_bounds(center_x, center_y, tile_size, res)
        if skip_edge_tiles and not _bounds_inside(bounds, self.dem_bounds):
            return None
        return {
            "bounds": bounds,
            "res": float(res),
            "tile_size": int(tile_size),
            "group_size": len(group),
            "object_ids": np.asarray([obj["id"] for obj in group], dtype=np.int32),
        }

    def _build_tile(
        self,
        tile_bounds: Sequence[float],
        tile_size: int,
        target_res: float,
        skip_edge_tiles: bool = True) -> np.ndarray | None:
        """Build DEM bands and a label mask for one tile request."""
        self._validate_tile_request(tile_size, target_res)
        layers = dem_layers(self.dem_source, tile_bounds, tile_size, target_res, skip_edge_tiles)
        if layers is None:
            return None
        labels = self.label_shp.rasterise(
            tile_bounds, tile_size, self.target_crs, min_area_m2=self.min_label_area_m2
        )
        return np.concatenate([layers, labels[None]]).astype(np.float32)

    def _save_tile(
        self,
        tile_data: np.ndarray,
        request: dict[str, Any],
        out_path: str | Path,
        name: str,
        positive: bool = True,
        region: str | None = None) -> None:
        """Save a tile's layers, labels, and metadata in a compressed archive."""
        labels = tile_data[self.layer_index["LABELS"]].astype(np.uint8)
        image = tile_data[: self.layer_index["LABELS"]].astype(np.float32)
        np.savez_compressed(
            Path(out_path) / f"{name}.npz",
            image=image,
            layer_names=np.asarray(self.layer_names[:-1]),
            labels=labels,
            scd_pixel_fraction=np.asarray(float(labels.mean())),
            object_ids=np.asarray(request.get("object_ids", []), dtype=np.int32),
            group_size=np.asarray(request.get("group_size", 0), dtype=np.int32),
            region=np.asarray(region or "", dtype=np.str_),
            positive=np.asarray(positive),
            **georeferencing(self.target_crs, request),
        )

    @staticmethod
    def _edge_label_fraction(label: np.ndarray) -> float:
        """Return the largest fraction of labeled pixels along a tile edge."""
        return float(max(
            label[0, :].mean(),
            label[-1, :].mean(),
            label[:, 0].mean(),
            label[:, -1].mean(),
        ))

    def _empty_fraction(self, tile_data: np.ndarray) -> float:
        """Return the proportion of zero or nodata DEM pixels."""
        dem = tile_data[self.layer_index["DEM"]]
        return float(np.mean((dem == 0) | np.isnan(dem)))

    def _is_mostly_empty(self, tile_data: np.ndarray, threshold: float) -> bool:
        """Check whether a tile exceeds its allowed empty-pixel fraction."""
        return self._empty_fraction(tile_data) > threshold

    def _tile_name(self, output_dir: Path, counter: int) -> tuple[str, int]:
        """Find the next unused tile filename and counter."""
        while True:
            name = f"{self.region}_tile_{counter:06d}"
            if not (output_dir / f"{name}.npz").exists():
                return name, counter + 1
            counter += 1


class BackgroundSampler:
    """Negative tiles from a raster with no labels, equal count per resolution bin.

    Positions and scales come from a scrambled Halton sequence, so tiles spread
    over the DEM instead of clumping.
    """

    def __init__(
        self,
        dem_source: WindowedDataSource,
        region: str,
        res_range: tuple[float, float],
        n_bins: int = 5,
        log_bins: bool = True,
        seed: int = 42) -> None:
        """Initialize a sampler for unlabeled background tiles."""
        lo, hi = map(float, res_range)
        floor = float(MIN_NATIVE_RES_FACTOR) * float(dem_source.res)
        if lo < floor * (1 - 1e-6):
            raise ValueError(f"res_range starts below the minimum of {floor:g}.")
        if lo >= hi:
            raise ValueError("res_range must be (low, high) with low < high.")

        self.dem = dem_source
        self.region = region
        self.log_bins = log_bins
        self.seed = seed
        self.edges = (np.geomspace if log_bins else np.linspace)(lo, hi, n_bins + 1)

    def _blocked(self, bounds: Sequence[float]) -> bool:
        """Return whether a candidate bounds rectangle should be rejected."""
        return False

    def run(
        self,
        out_path: str | Path,
        tiles_per_bin: int,
        tile_size: int = DEFAULT_TILE_SIZE,
        empty_threshold: float = 0.2,
        skip_edge_tiles: bool = True,
        max_tries_factor: int = 50) -> None:
        """Sample and save a balanced set of background DEM tiles.

        Args:
            out_path: Destination directory.
            tiles_per_bin: Number of accepted tiles per resolution bin.
            tile_size: Width and height of each output tile in pixels.
            empty_threshold: Maximum permitted empty-pixel fraction.
            skip_edge_tiles: Whether to reject tiles extending past the DEM.
            max_tries_factor: Maximum attempts per bin per requested tile.

        Returns:
            None.
        """
        out = Path(out_path)
        out.mkdir(parents=True, exist_ok=True)
        minx, miny, maxx, maxy = self.dem.bounds
        pad_px = OVERLAP_PX if skip_edge_tiles else 0
        max_tries = tiles_per_bin * max_tries_factor
        seeds = np.random.SeedSequence(self.seed).spawn(len(self.edges) - 1)

        for b, ss in enumerate(seeds):
            lo, hi = self.edges[b], self.edges[b + 1]
            pts = qmc.Halton(d=3, seed=np.random.default_rng(ss)).random(max_tries)
            saved = 0

            for u, v, w in pts:
                res = lo * (hi / lo) ** w if self.log_bins else lo + w * (hi - lo)
                width = tile_size * res
                pad = pad_px * res
                x_span = (maxx - minx) - width - 2 * pad
                y_span = (maxy - miny) - width - 2 * pad
                if x_span <= 0 or y_span <= 0:
                    continue

                x0 = minx + pad + u * x_span
                y0 = miny + pad + v * y_span
                bounds = (x0, y0, x0 + width, y0 + width)
                if self._blocked(bounds):
                    continue

                layers = dem_layers(self.dem, bounds, tile_size, res, skip_edge_tiles)
                if layers is None:
                    continue
                dem = layers[0]
                if np.mean((dem == 0) | np.isnan(dem)) > empty_threshold:
                    continue

                self._save(out / f"{self.region}_bg_{b:02d}_{saved:05d}.npz",
                           layers, bounds, res, tile_size)
                saved += 1
                if saved == tiles_per_bin:
                    break

            short = "" if saved == tiles_per_bin else "  <-- short"
            print(f"bin {b} [{lo:.3f}, {hi:.3f}) m/px: {saved}/{tiles_per_bin}{short}")

    def _save(
        self,
        path: str | Path,
        layers: np.ndarray,
        bounds: Sequence[float],
        res: float,
        tile_size: int) -> None:
        """Save one negative tile and its georeferencing."""
        request = {"bounds": bounds, "res": float(res), "tile_size": int(tile_size)}
        np.savez_compressed(
            path,
            image=layers,
            layer_names=np.asarray(DEFAULT_FEATURES),
            labels=np.zeros(layers.shape[1:], dtype=np.uint8),
            scd_pixel_fraction=np.asarray(0.0),
            object_ids=np.empty(0, dtype=np.int32),
            group_size=np.asarray(0, dtype=np.int32),
            region=np.asarray(self.region, dtype=np.str_),
            positive=np.asarray(False),
            **georeferencing(self.dem.crs, request),
        )


class LabelledBackgroundSampler(BackgroundSampler):
    """Same sampling on a labelled raster, rejecting any tile that touches a label."""

    def __init__(
        self,
        dem_source: WindowedDataSource,
        region: str,
        labels: ShapeLabels,
        **kwargs: Any) -> None:
        """Initialize background sampling while excluding labeled areas."""
        super().__init__(dem_source, region, **kwargs)
        self.label_gdf = labels._projected(dem_source.crs)

    def _blocked(self, bounds: Sequence[float]) -> bool:
        """Return whether bounds intersect any projected label."""
        return len(self.label_gdf.sindex.query(box(*bounds), predicate="intersects")) > 0

def square_bounds(
    cx: float, cy: float, width: float) -> tuple[float, float, float, float]:
    """Return square bounds centered at a coordinate.

    Args:
        cx: Center x-coordinate.
        cy: Center y-coordinate.
        width: Square side length.

    Returns:
        Minimum and maximum x/y bounds.
    """
    half = width / 2
    return (cx - half, cy - half, cx + half, cy + half)


def affine_for(
    bounds: Sequence[float], image: np.ndarray) -> np.ndarray:
    """Return serialized affine coefficients for an image and its bounds.

    Args:
        bounds: Raster bounds in map coordinates.
        image: Image whose final dimensions determine the grid size.

    Returns:
        The first six affine coefficients as a float64 array.
    """
    # use the saved array's size, in case it differs from tile_size
    height, width = image.shape[-2:]
    transform = from_bounds(*bounds, width, height)
    return np.asarray(transform[:6], dtype=np.float64)


class VetoDatasetMaker:

    def __init__(
        self,
        dem_path: str | Path,
        region: str,
        reject_path: str | Path,
        retain_path: str | Path | None = None,
        context_scale: float = 8.0,
        min_width_m: float = 800.0,
        max_width_m: float = 40000.0,
        tile_size: int = 800) -> None:
        """Initialize DEM and retain/reject label sources.

        Args:
            dem_path: DEM raster used to construct candidate crops.
            region: Region label saved with each candidate.
            reject_path: Shapefile containing rejected objects.
            retain_path: Optional shapefile containing retained objects.
            context_scale: Context crop width relative to candidate diameter.
            min_width_m: Minimum context width in metres.
            max_width_m: Maximum context width in metres.
            tile_size: Width and height of generated crops in pixels.
        """

        if retain_path is not None:
            self.retains = ShapeLabels(retain_path)
        else:
            self.retains = None

        self.rejects = ShapeLabels(reject_path)

        self.dem_source = WindowedDataSource.from_tiff_utm(dem_path, type="DEM")
        self.target_crs = self.dem_source.crs

        self.region = region
        self.context_scale = context_scale
        self.min_width_m = min_width_m
        self.max_width_m = max_width_m
        self.tile_size = tile_size
        self.tiles = []

    def _read_dem(
        self, bounds: Sequence[float]) -> np.ndarray | None:
        """Read a finite DEM crop for the requested bounds."""
        dem = self.dem_source.reproject_to_shape(
            target_crs=self.target_crs,
            tile_bounds=bounds,
            out_width=self.tile_size,
            out_height=self.tile_size,
            resampling=Resampling.bilinear,
        )
        if dem is None:
            return None

        dem = np.asarray(dem)
        return dem if np.isfinite(dem).any() else None

    def _rasterize(self, geom: Any, bounds: Sequence[float]) -> np.ndarray:
        """Rasterize one label geometry into the requested crop bounds."""
        shape = (self.tile_size, self.tile_size)
        return rasterize(
            [(geom, 1)],
            out_shape=shape,
            transform=from_bounds(*bounds, self.tile_size, self.tile_size),
            fill=0,
            dtype=np.uint8)

    def _make_tile(self, obj: dict[str, Any]) -> dict[str, Any] | None:
        """Build veto features and metadata for one labeled object."""
        cx, cy = obj["cx"], obj["cy"]
        diameter_m = obj["diameter"]

        context_width_m = float(np.clip(
            self.context_scale * diameter_m,
            self.min_width_m,
            self.max_width_m))
        
        context_bounds = square_bounds(cx, cy, context_width_m)
        candidate_bounds = square_bounds(cx, cy, 2 * float(diameter_m))

        context = self._read_dem(context_bounds)
        candidate = self._read_dem(candidate_bounds)
        if context is None or candidate is None:
            return None

        data = build_veto_data(
            context=context,
            context_mask=self._rasterize(obj["geom"], context_bounds),
            context_width_m=context_width_m,
            candidate_diameter_m=diameter_m,
            candidate=candidate,
            candidate_mask=self._rasterize(obj["geom"], candidate_bounds),
        )

        if data is None:
            return None

        return {
            "context": data["context_image"],
            "candidate": data["candidate_image"],
            "candidate_mask": data["candidate_mask"],
            "scalar_features": data["scalar_features"],
            "id": obj["id"],
            "area": obj["area"],
            "diameter_m": diameter_m,
            "context_width_m": context_width_m,
            "centre_xy": (cx, cy),
            "centre_dms": x_y_to_long_lat(cx, cy, self.target_crs, "EPSG:4326"),
            "context_bounds": context_bounds,
            "candidate_bounds": candidate_bounds,
        }

    def _build_from_shps(self) -> list[dict[str, Any]]:
        """Build candidate data for available retained and rejected labels."""

        if self.retains is None:
            groups = ((self.rejects, 0, "REJECT"),)
        else:
            groups = ((self.retains, 1, "RETAIN"), (self.rejects, 0, "REJECT"),)
        tiles = []

        for shapes, label, name in groups:
            for obj in shapes.objects(self.target_crs):
                tile = self._make_tile(obj)
                if tile is not None:
                    tile.update(label=label, label_name=name)
                    tiles.append(tile)

        return tiles

    def export(self, output_directory: str | Path) -> None:
        """Write generated candidate arrays and metadata to compressed archives.

        Args:
            output_directory: Destination directory for candidate files.

        Returns:
            None.
        """
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        self.tiles = self._build_from_shps()

        for tile in self.tiles:


            min_x, min_y, max_x, max_y = tile["candidate_bounds"]
            name = f"{self.region}_{min_x}_{min_y}_{max_x}_{max_y}.npz"

            np.savez_compressed(
                output_directory / name,
                context=tile["context"],
                candidate=tile["candidate"],
                scalar_features=tile["scalar_features"],
                scalar_names=np.asarray(VETO_SCALAR_NAMES),
                candidate_mask=tile["candidate_mask"],
                label=np.int64(tile["label"]),
                region=str(self.region),
                object_id=tile["id"],
                diameter_m=np.float32(tile["diameter_m"]),
                context_width_m=np.float32(tile["context_width_m"]),
                crs=str(self.target_crs),
                centre_xy=np.asarray(tile["centre_xy"], dtype=np.float64),
                centre_in_dms=tile["centre_dms"],
                context_bounds=np.asarray(tile["context_bounds"], dtype=np.float64),
                candidate_bounds=np.asarray(tile["candidate_bounds"], dtype=np.float64))

        retained = sum(tile["label"] for tile in self.tiles)
        print(
            f"Exported {len(self.tiles)} candidates "
            f"({retained} retain, {len(self.tiles) - retained} reject).")