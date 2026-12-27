from __future__ import annotations
import numpy as np
import os
import sys
import tempfile
from pathlib import Path
import rasterio as rio
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, calculate_default_transform, reproject
import matplotlib.pyplot as plt
from pyproj import CRS as PyCRS, Transformer
import deployment.system as system

REPO_ROOT = Path(__file__).resolve().parent.parent

class WindowedDataSource:
    """
    A class to handle windowed reading and reprojection of raster data from a file.
    """

    def __init__(self, path, type="DEM", nominal_res=None, temp_path=None):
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
    def from_tiff(cls, path, type="DEM"):
        return cls(path=path, type=type)

    @classmethod
    def from_tiff_utm(cls, path, resolution=None, type="DEM"):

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

        temp_path = cls.reproject_raster(src_path=path, dst_crs=target_crs, resolution=resolution)
        
        return cls(path=temp_path, type=type, nominal_res=resolution, temp_path=temp_path)

    # add to a helper .py later
    @staticmethod
    def reproject_raster(src_path, dst_crs, resolution=None):
        """
        Reproject a raster file to a new coordinate reference system (CRS).

        Parameters:
        - src_path: Path to the source raster file.
        - dst_crs: Target CRS in the format "EPSG:XXXX".

        Returns:
        - None
        """

        (REPO_ROOT / "temp").mkdir(exist_ok=True)
        fd, dst_path = tempfile.mkstemp(suffix=".tif", dir=REPO_ROOT / "temp")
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
        target_crs,
        tile_bounds,
        out_width,
        out_height,
        resampling=Resampling.cubic):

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

    def __init__(self, dir, region=None):
        self.dir = Path(dir)
        self.region = region
        self.tiles = self._get_region_tiles()

    def _find_duplicates(self, tile_path):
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

    def _resolve_duplicates(self, tile_path, duplicates=None):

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

    def _has_duplicates(self, tile_path):
        return len(self._find_duplicates(tile_path)) > 0

    def fix_duplicates(self):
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

    def refine(self):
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

    def _view_tile(self, tile):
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

    def _get_region_tiles(self):
        # return a list of tiles in the directory that match the region
        tiles = []

        for path in self.dir.glob("*.npz"):

            with np.load(path, allow_pickle=True) as f:

                if self.region is None:
                    tiles.append(path)

                elif f["region"].item() == self.region:
                    tiles.append(path)

        return tiles
    
def _utm_epsg(src_crs, bounds):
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

