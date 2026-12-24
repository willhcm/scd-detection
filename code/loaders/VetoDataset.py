import sys
from pathlib import Path
import numpy as np
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds
CODE_DIR = Path("../../code").resolve()
sys.path.insert(0, str(CODE_DIR))
from helpers.VetoHelpers import VETO_SCALAR_NAMES, build_veto_data, x_y_to_long_lat
from loaders.Cogs import ShapeLabels, WindowedDataSource


def square_bounds(cx, cy, width):
    half = width / 2
    return (cx - half, cy - half, cx + half, cy + half)


def affine_for(bounds, image):
    # use the saved array's size, in case it differs from tile_size
    height, width = image.shape[-2:]
    transform = from_bounds(*bounds, width, height)
    return np.asarray(transform[:6], dtype=np.float64)


class VetoDatasetMaker:

    def __init__(
        self,
        dem_path,
        region,
        reject_path,
        retain_path=None,
        context_scale=8.0,
        min_width_m=800.0,
        max_width_m=40000.0,
        tile_size=800):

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

    def _read_dem(self, bounds):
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

    def _rasterize(self, geom, bounds):
        shape = (self.tile_size, self.tile_size)
        return rasterize(
            [(geom, 1)],
            out_shape=shape,
            transform=from_bounds(*bounds, self.tile_size, self.tile_size),
            fill=0,
            dtype=np.uint8)

    def _make_tile(self, obj):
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

    def _build_from_shps(self):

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

    def export(self, output_directory):
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)

        self.tiles = self._build_from_shps()


        for tile in self.tiles:

            i = 0
            while True:
                name = f"{self.region}_{i:05d}.npz"
                path = output_directory / name
                if not path.exists():
                    break
                i += 1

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
            f"({retained} retain, {len(self.tiles) - retained} reject)."
        )