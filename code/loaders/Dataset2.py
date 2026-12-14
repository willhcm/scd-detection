"""Scale-normalised DEM tile generation for dataset preparation."""

from __future__ import annotations

import math
from collections import Counter, deque
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from scipy.ndimage import gaussian_filter
from scipy.stats import qmc
from shapely.geometry import box
from shapely.strtree import STRtree

from helpers.DEMFeatures import dem_laplacian, dem_slope
from loaders.Cogs import WindowedDataSource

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


def _validate_bounds(bounds):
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

    def __init__(self, path):
        self.path = Path(path)
        self.gdf = gpd.read_file(self.path)
        if self.gdf.crs is None:
            raise ValueError(f"Label file has no coordinate reference system: {path}")
        self.gdf = self.gdf[self.gdf.geometry.notnull() & ~self.gdf.geometry.is_empty].copy()
        self._proj = None

    def _projected(self, crs, min_area_m2=None):
        if self._proj is None or self._proj.crs != crs:
            self._proj = self.gdf.to_crs(crs)
        if min_area_m2 is None:
            return self._proj

        min_area_m2 = float(min_area_m2)
        if not math.isfinite(min_area_m2) or min_area_m2 <= 0:
            raise ValueError("min_area_m2 must be finite and positive.")
        return self._proj.loc[self._proj.geometry.area >= min_area_m2]

    def objects(self, target_crs, min_area_m2=None):
        """Return projected label geometries with metadata for tile placement."""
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

    def rasterise(self, tile_bounds, tile_size, target_crs, min_area_m2=None):
        """Rasterize labels intersecting a tile to a uint8 binary mask."""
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


def _feature_registry():
    return {
        "DEM_SLOPE": lambda available: dem_slope(available["DEM"]),
        "RR": lambda available: (
            gaussian_filter(available["DEM"], sigma=RR_SIGMA_PX) - available["DEM"]
        ).astype(np.float32),
        "LAPLACE": lambda available: dem_laplacian(available["DEM"]),
    }


def _centred_bounds(cx, cy, tile_size, res):
    half_width = tile_size * res / 2
    return cx - half_width, cy - half_width, cx + half_width, cy + half_width


def _bounds_inside(inner, outer):
    ix0, iy0, ix1, iy1 = inner
    ox0, oy0, ox1, oy1 = outer
    return ix0 >= ox0 and iy0 >= oy0 and ix1 <= ox1 and iy1 <= oy1


def _combined_bounds(objects):
    if not objects:
        raise ValueError("Cannot combine bounds for an empty object group.")
    bounds = np.asarray([obj["bounds"] for obj in objects], dtype=float)
    return tuple(map(float, (bounds[:, 0].min(), bounds[:, 1].min(),
                             bounds[:, 2].max(), bounds[:, 3].max())))


def _area_weighted_centroid(objects):
    if not objects:
        raise ValueError("Cannot find a centroid for an empty object group.")
    areas = np.asarray([max(obj["area"], 1e-6) for obj in objects])
    xs = np.asarray([obj["cx"] for obj in objects])
    ys = np.asarray([obj["cy"] for obj in objects])
    return float(np.dot(xs, areas) / areas.sum()), float(np.dot(ys, areas) / areas.sum())


def _group_diameter(objects):
    minx, miny, maxx, maxy = _combined_bounds(objects)
    bbox_diameter = max(maxx - minx, maxy - miny)
    return float(max(bbox_diameter, max(obj["diameter"] for obj in objects)))


class UnionFind:
    """Disjoint-set structure used to group nearby label objects."""

    def __init__(self, size):
        if size < 0:
            raise ValueError("size cannot be negative.")
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item):
        if not 0 <= item < len(self.parent):
            raise IndexError("UnionFind index out of range.")
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, first, second):
        a, b = self.find(first), self.find(second)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1

    def groups(self):
        grouped = {}
        for item in range(len(self.parent)):
            grouped.setdefault(self.find(item), []).append(item)
        return list(grouped.values())


def _edge_shift(label, tile_bounds, res, tolerance, shift_px=32):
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


def dem_layers(dem_source, bounds, tile_size, res, skip_edge_tiles=True):
    """Build the stacked DEM feature layers for one tile, or None if it runs off the DEM."""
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


def georeferencing(crs, request):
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

    def __init__(self, dem_source: WindowedDataSource, region: str, label_shp: ShapeLabels):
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

    def _validate_tile_request(self, tile_size, res):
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
    def _validate_fraction(value, name, allow_zero=False):
        value = float(value)
        minimum_ok = value >= 0 if allow_zero else value > 0
        if not math.isfinite(value) or not minimum_ok or value > 1:
            left = "0" if allow_zero else "0 (exclusive)"
            raise ValueError(f"{name} must be in [{left}, 1].")
        return value

    def tile_and_export(
        self,
        tile_size: int = DEFAULT_TILE_SIZE,
        out_path: str = None,
        obj_frac_range=(0.1, 0.20),
        seed: int = 42,
        empty_threshold: float = 0.2,
        min_res: float = None,
        max_res: float = None,
        cluster: bool = False,
        cluster_distance_m: float = None,
        cluster_factor: float = 0.35,
        jitter_frac: float = 0.10,
        edge_tolerance: float = 0.10,
        skip_edge_tiles: bool = True,
        region: str = None):
        """Export one scale-normalised tile per label or label group."""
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

    def _place_group(self, group, tile_size, rng, obj_frac_range, min_res, max_res,
                     jitter_frac, edge_tolerance, empty_threshold, skip_edge_tiles):
        """Try to find a valid tile for a group. Returns (tile, request, reason)."""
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

    def _cluster_objects(self, objects, cluster_factor=0.35, cluster_distance_m=None):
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
        group,
        tile_size,
        rng,
        obj_frac_range,
        min_res,
        max_res,
        jitter_frac,
        skip_edge_tiles):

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

    def _build_tile(self, tile_bounds, tile_size, target_res, skip_edge_tiles=True):
        self._validate_tile_request(tile_size, target_res)
        layers = dem_layers(self.dem_source, tile_bounds, tile_size, target_res, skip_edge_tiles)
        if layers is None:
            return None
        labels = self.label_shp.rasterise(
            tile_bounds, tile_size, self.target_crs, min_area_m2=self.min_label_area_m2
        )
        return np.concatenate([layers, labels[None]]).astype(np.float32)

    def _save_tile(self, tile_data, request, out_path, name, positive=True, region=None):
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
    def _edge_label_fraction(label):
        return float(max(
            label[0, :].mean(),
            label[-1, :].mean(),
            label[:, 0].mean(),
            label[:, -1].mean(),
        ))

    def _empty_fraction(self, tile_data):
        dem = tile_data[self.layer_index["DEM"]]
        return float(np.mean((dem == 0) | np.isnan(dem)))

    def _is_mostly_empty(self, tile_data, threshold):
        return self._empty_fraction(tile_data) > threshold

    def _tile_name(self, output_dir, counter):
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

    def __init__(self, dem_source, region, res_range, n_bins=5, log_bins=True, seed=42):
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

    def _blocked(self, bounds):
        return False

    def run(self, out_path, tiles_per_bin, tile_size=DEFAULT_TILE_SIZE,
            empty_threshold=0.2, skip_edge_tiles=True, max_tries_factor=50):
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

    def _save(self, path, layers, bounds, res, tile_size):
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

    def __init__(self, dem_source, region, labels, **kwargs):
        super().__init__(dem_source, region, **kwargs)
        self.label_gdf = labels._projected(dem_source.crs)

    def _blocked(self, bounds):
        return len(self.label_gdf.sindex.query(box(*bounds), predicate="intersects")) > 0