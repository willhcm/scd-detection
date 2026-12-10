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
from shapely.geometry import box
from shapely.strtree import STRtree

from helpers.DEMFeatures import dem_laplacian, dem_slope
from loaders.Cogs import WindowedDataSource


DEFAULT_TILE_SIZE = 800
MIN_NATIVE_RES_FACTOR = 0.25
MAX_NATIVE_RES_FACTOR = 1.0
RR_SIGMA_PX = 15
MAX_TILE_ATTEMPTS = 10
OVERLAP_SIGMA_MULTIPLIER = 3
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

    def _projected(self, crs):
        if self._proj is None or self._proj.crs != crs:
            self._proj = self.gdf.to_crs(crs)
        return self._proj

    def objects(self, target_crs):
        """Return projected label geometries with metadata for tile placement."""
        gdf = self._projected(target_crs)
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

    def rasterise(self, tile_bounds, tile_size, target_crs):
        """Rasterize labels intersecting a tile to a uint8 binary mask."""
        minx, miny, maxx, maxy = _validate_bounds(tile_bounds)
        if tile_size < 1:
            raise ValueError("tile_size must be positive.")

        gdf = self._projected(target_crs)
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


class SceneTiler:
    """Build and export scale-normalised tiles from a DEM and optional labels."""

    def __init__(self, dem_source: WindowedDataSource, region: str, label_shp=None):
        if not isinstance(dem_source, WindowedDataSource):
            raise TypeError("SceneTiler requires a DEM WindowedDataSource.")
        if dem_source.crs is None:
            raise ValueError("DEM source must have a CRS.")
        if label_shp is not None and not isinstance(label_shp, ShapeLabels):
            raise TypeError("label_shp must be a ShapeLabels instance or None.")

        self.dem_source = dem_source
        self.label_shp = label_shp
        self.target_crs = dem_source.crs
        self.region = region
        self.dem_bounds = dem_source.bounds
        self.native_resolution = float(dem_source.res)
        if not math.isfinite(self.native_resolution) or self.native_resolution <= 0:
            raise ValueError("DEM source resolution must be finite and positive.")
        self.min_tile_res = MIN_NATIVE_RES_FACTOR * self.native_resolution
        self.layer_names = list(DEFAULT_FEATURES)
        if label_shp is not None:
            self.layer_names.append("LABELS")
        self.layer_index = {name: index for index, name in enumerate(self.layer_names)}

    @property
    def unlabelled(self):
        return self.label_shp is None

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

    def tile_unlabelled(
        self,
        tile_size: int = DEFAULT_TILE_SIZE,
        out_path: str = None,
        res: float = None,
        stride_frac: float = 1.0,
        empty_threshold: float = 0.2,
        skip_edge_tiles: bool = True):
        """Export a regular grid of unlabelled DEM tiles."""
        if not self.unlabelled:
            raise ValueError("tile_unlabelled() requires SceneTiler(..., label_shp=None).")
        if out_path is None:
            raise ValueError("out_path is required.")
        if res is None:
            res = self.native_resolution
        else:
            res = float(res)
            if not math.isfinite(res) or res <= 0:
                raise ValueError("Resolution must be finite and positive.")
            res = max(res, self.min_tile_res)
        self._validate_tile_request(tile_size, res)
        stride_frac = float(stride_frac)
        if not math.isfinite(stride_frac) or stride_frac <= 0:
            raise ValueError("stride_frac must be finite and positive.")
        empty_threshold = self._validate_fraction(empty_threshold, "empty_threshold", True)

        output_dir = Path(out_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        tile_width_m = tile_size * res
        stride_m = tile_width_m * stride_frac
        minx, miny, maxx, maxy = self.dem_bounds
        x_positions = np.arange(minx, maxx - tile_width_m + 1e-9, stride_m)
        y_positions = np.arange(miny, maxy - tile_width_m + 1e-9, stride_m)

        exported = 0
        skipped = 0
        tile_counter = 0
        total = len(x_positions) * len(y_positions)
        print(f"Tiling unlabelled scene at {res:.3f} m/px, {tile_size}x{tile_size} tiles ({total} candidates)")

        for y0 in y_positions:
            for x0 in x_positions:
                bounds = (float(x0), float(y0), float(x0 + tile_width_m), float(y0 + tile_width_m))
                request = {"bounds": bounds, "res": res, "tile_size": int(tile_size)}
                tile = self._build_tile(bounds, tile_size, res, skip_edge_tiles=skip_edge_tiles)
                if tile is None or self._is_mostly_empty(tile, empty_threshold):
                    skipped += 1
                    continue
                name, tile_counter = self._tile_name(output_dir, tile_counter)
                self._save_unlabelled_tile(tile, request, output_dir, name)
                exported += 1

        print(f"Done. Exported {exported} unlabelled tiles; skipped {skipped}.")

    def tile_and_export(
        self,
        tile_size: int = DEFAULT_TILE_SIZE,
        out_path: str = None,
        obj_frac_range=(0.1, 0.20),
        negative: float = 0.15,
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
        if self.unlabelled:
            raise ValueError("tile_and_export() requires SceneTiler(..., label_shp=...).")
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
        negative = float(negative)
        if not math.isfinite(negative) or negative < 0:
            raise ValueError("negative must be finite and non-negative.")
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
        objects = self.label_shp.objects(self.target_crs)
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
        positive_resolutions = []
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
            positive_resolutions.append(request["res"])

        negative_target = 0 if negative == 0 else max(1, int(exported_positive * negative))
        print(f"Sampling {negative_target} negative tiles")
        exported_negative = 0
        attempts = 0
        while exported_negative < negative_target and attempts < negative_target * 100:
            attempts += 1
            res = (
                float(rng.choice(positive_resolutions))
                if positive_resolutions
                else self.native_resolution
            )
            request = self._random_negative_request(tile_size, res, rng)
            if request is None:
                continue

            tile = self._build_tile(request["bounds"], tile_size, request["res"],
                                    skip_edge_tiles=skip_edge_tiles)
            if tile is None or self._is_mostly_empty(tile, empty_threshold):
                continue
            if tile[self.layer_index["LABELS"]].sum() > 0:
                continue

            name, tile_counter = self._tile_name(output_dir, tile_counter)
            self._save_tile(tile, request, output_dir, name, positive=False, region=region)
            exported_negative += 1

        print(
            f"Done. {exported_positive} positive, {exported_negative} negative, "
            f"{sum(failures.values())} objects failed."
        )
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

    def _random_negative_request(self, tile_size, res, rng):
        self._validate_tile_request(tile_size, res)
        tile_width_m = tile_size * res
        minx, miny, maxx, maxy = self.dem_bounds
        if maxx - minx <= tile_width_m or maxy - miny <= tile_width_m:
            return None
        x0 = rng.uniform(minx, maxx - tile_width_m)
        y0 = rng.uniform(miny, maxy - tile_width_m)
        bounds = (x0, y0, x0 + tile_width_m, y0 + tile_width_m)
        return {"bounds": bounds, "res": float(res), "tile_size": int(tile_size),
                "group_size": 0, "object_ids": np.empty(0, dtype=np.int32)}

    def _build_tile(self, tile_bounds, tile_size, target_res, skip_edge_tiles=True):
        self._validate_tile_request(tile_size, target_res)
        minx, miny, maxx, maxy = _validate_bounds(tile_bounds)
        overlap_px = int(OVERLAP_SIGMA_MULTIPLIER * RR_SIGMA_PX)
        padded_size = tile_size + 2 * overlap_px
        overlap_m = overlap_px * target_res
        padded_bounds = (minx - overlap_m, miny - overlap_m,
                         maxx + overlap_m, maxy + overlap_m)

        if skip_edge_tiles and not _bounds_inside(padded_bounds, self.dem_bounds):
            return None

        # averaging avoids aliasing when pulling the DEM down to a coarser grid
        resampling = Resampling.average if target_res > self.native_resolution else Resampling.cubic
        dem_padded = self.dem_source.reproject_to_shape(
            self.target_crs, padded_bounds, padded_size, padded_size, resampling
        ).astype(np.float32)
        available = {"DEM": dem_padded}
        registry = _feature_registry()
        for name in self.layer_names:
            if name in available or name == "LABELS":
                continue
            available[name] = registry[name](available)

        crop = slice(overlap_px, overlap_px + tile_size)
        available = {name: data[crop, crop] for name, data in available.items()}

        if not self.unlabelled:
            available["LABELS"] = self.label_shp.rasterise(tile_bounds, tile_size, self.target_crs)
        return np.stack([available[name] for name in self.layer_names], axis=0).astype(np.float32)

    def _save_unlabelled_tile(self, tile_data, request, out_path, name):
        np.savez_compressed(
            Path(out_path) / f"{name}.npz",
            image=tile_data.astype(np.float32),
            layer_names=np.asarray(self.layer_names),
            positive=np.asarray(False),
            region=np.asarray(self.region or "", dtype=np.str_),
            **self._georeferencing(request),
        )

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
            **self._georeferencing(request),
        )

    def _georeferencing(self, request):
        tile_size = request["tile_size"]
        bounds = np.asarray(request["bounds"], dtype=np.float64)
        transform = from_bounds(*bounds, tile_size, tile_size)
        return {
            "res": np.asarray(request["res"], dtype=np.float32),
            "crs": np.asarray(str(self.target_crs)),
            "bounds": bounds,
            # rasterio Affine coefficients: a, b, c, d, e, f
            "transform": np.asarray(tuple(transform)[:6], dtype=np.float64),
            "width": np.asarray(tile_size, dtype=np.int32),
            "height": np.asarray(tile_size, dtype=np.int32),
        }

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