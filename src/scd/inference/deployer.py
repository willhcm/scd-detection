import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import logging
from typing import Any

import pandas as pd
import numpy as np 
import torch 
import rasterio as rio
from rasterio.windows import Window
from rasterio.warp import reproject 
from rasterio.enums import Resampling 
from scipy.ndimage import sobel, gaussian_filter, laplace
from tqdm.auto import tqdm 
import geopandas as gpd
from rasterio.features import shapes
from shapely.geometry import shape
from scipy.ndimage import binary_dilation, label
from affine import Affine 

from scd.modelling.veto import Vetoer
import scd.inference.config as config
from scd.inference.wrapper import ModelWrapper
from scd.utils.utils import WindowedDataSource, OVERLAP_SIGMA_MULTIPLIER, prefetch
from scd.inference.postprocess import PostProcessor
import scd.inference.system as system

REPO_ROOT = Path(__file__).resolve().parents[3]
TILE_ORDER = ['DEM', 'DEM_SLOPE', 'RR','LAPLACE']

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO)

log = logging.getLogger(__name__)

class Deployer:
    """Runs detection at each resolution, merges the results, applies the optional veto and exports polygons.

    Settings come from config.DeployConfig, so call config.init(...) first.

    model_state_dict: detector checkpoint with 'model_state_dict' and 'norm_stats'.
    veto_model_dict: veto checkpoint with 'state' and 'norm_stats'. Only used if cfg.to_veto is True.
    """

    def __init__(
        self,
        model_state_dict: dict[str, Any],
        veto_model_dict: dict[str, Any] | None) -> None:
        """Load detector checkpoints and initialize run-specific temporary paths.

        Args:
            model_state_dict: Detector weights and normalization statistics.
            veto_model_dict: Optional veto weights and normalization statistics.
        """

        # snapshot, so changing the config mid-run can't alter this instance
        self.cfg = config.get()
        self.base_res = None
        log.info(f"Initializing Deployer")

        # all temporary files for this run live in temp/<run_id>, so simultaneous runs can't touch each other's
        self.run_id = uuid.uuid4().hex
        self.run_dir = self.cfg.temp_root / self.run_id
        self.deploy_dir = self.run_dir / "deploy"
        self.predict_dir = self.run_dir / "predict"
        self.dem_dir = self.run_dir / "DEM"
        for path in [self.deploy_dir, self.predict_dir, self.dem_dir]:
            path.mkdir(parents=True, exist_ok=True)

        self.norm_stats = model_state_dict['norm_stats'] # Normilisation stats for the Mask R-CNN model, used for normalizing input DEM tiles before prediction. 
        # normalisation stats are calculated in the training script from the training set (see modelling/training.py and utils/features.py).

        self.model = ModelWrapper(
            model_state_dict['model_state_dict'],
            self.cfg.score_threshold,
            self.cfg.mask_threshold,
            model_type=model_state_dict.get("model_type"))

        self.veto_model = None
        if self.cfg.to_veto:
            self.veto_norm_stats = veto_model_dict['norm_stats'] 
            self.veto_model = Vetoer(n_regions=len(self.veto_norm_stats['regions'])) 
            self.veto_model.load_state_dict(veto_model_dict['state'])
            self.veto_model.to(self.cfg.device)
            self.veto_model.eval()
            self.postprocessor = PostProcessor(self.veto_model, self.veto_norm_stats, cfg=self.cfg, dem_dir=self.dem_dir)

    def predict(self) -> dict[float, dict[str, Any]]:
        """Run the detector at each configured resolution.

        Returns:
            Per-resolution probability maps and their georeferencing metadata.
        """

        self.model.model.eval()
        self.model.model.to(self.cfg.device)
        preds = {}

        resolutions = list(self.cfg.resolutions)
        load = lambda r: WindowedDataSource.from_tiff_utm(self.cfg.dem_path, resolution=r, dem_dir=self.dem_dir)

        preds = {}
        with ThreadPoolExecutor(1) as ex:
            pending = ex.submit(load, resolutions[0])
            for i, res in enumerate(resolutions):
                src = pending.result()
                if i + 1 < len(resolutions):
                    pending = ex.submit(load, resolutions[i + 1])
                predictor = ResPredictor(res, self.model, self.norm_stats,
                                        cfg=self.cfg, scratch_dir=self.predict_dir, dem_source=src)
                prob_map, transform, crs, memmap_path = predictor.predict()
                preds[res] = {"prob": prob_map, "transform": transform,
                            "crs": crs, "memmap_path": memmap_path}

        return preds   

    def object_scores(
        self,
        preds: dict[float, dict[str, Any]],
        labels: np.ndarray,
        n_objects: int,
        base_res: float,
        transform: Affine,
        crs: rio.crs.CRS) -> np.ndarray:
        """
        Max probability of each labelled object at each prediction resolution.

        preds: {res: {"prob", "transform", "crs"}}, resolutions sorted ascending
        labels: (h, w) int array of object ids, 0 = background (memmap is fine)
        n_objects: highest object id in labels
        base_res: resolution of the label grid
        transform, crs: georeferencing of the label grid

        Args:
            preds: Predictions keyed by resolution.
            labels: Object-id raster on the base grid.
            n_objects: Largest object id in ``labels``.
            base_res: Resolution of the label grid.
            transform: Affine transform for the label grid.
            crs: Coordinate reference system of the label grid.

        Returns:
            A float32 array of shape (n_objects + 1, n_res). Row i is
        object i, column j is the j-th resolution in sorted order. Row 0 is
        background and stays zero. NaN and out-of-extent pixels count as 0.

        Works in row bands of cfg.merge_band to keep RAM down.
        """

        # max prob per object per resolution -> (n_objects + 1, n_res), row 0 is background
        h, w = labels.shape
        band = self.cfg.merge_band
        items = sorted(preds.items())
        scores = np.zeros((n_objects + 1, len(items)), dtype=np.float32)

        # inverse transforms for same-crs preds, lets us skip reproject
        inv_tf = {res: ~p["transform"] for res, p in items if p["crs"] == crs}

        def do_band(r0: int) -> tuple[np.ndarray, np.ndarray] | None:
            """Compute per-object maximum scores for one row band."""
            r1 = min(r0 + band, h)
            band_labels = np.asarray(labels[r0:r1])

            # only care about pixels that are actually in an object
            rows, cols = np.nonzero(band_labels)
            if rows.size == 0:
                return None

            # sort by object id once, reused for every resolution
            pixel_ids = band_labels[rows, cols]
            sort_idx = np.argsort(pixel_ids)
            ids_sorted = pixel_ids[sort_idx]
            run_starts = np.flatnonzero(np.r_[True, ids_sorted[1:] != ids_sorted[:-1]])
            object_ids = ids_sorted[run_starts]

            # pixel centres in map coords (band is offset by r0 rows)
            map_x, map_y = transform * (cols + 0.5, rows + r0 + 0.5)
            band_tf = transform * Affine.translation(0, r0)

            # this band's own result, merged into scores by the main thread
            band_max = np.zeros((object_ids.size, len(items)), dtype=np.float32)

            for j, (res, pred) in enumerate(items):
                prob = pred["prob"]

                if res == base_res:
                    vals = np.asarray(prob[r0:r1])[rows, cols]

                elif res in inv_tf:
                    # nearest lookup by hand, same as reproject but much cheaper
                    src_col, src_row = inv_tf[res] * (map_x, map_y)
                    src_col = np.floor(src_col).astype(np.intp)
                    src_row = np.floor(src_row).astype(np.intp)
                    inside = ((src_col >= 0) & (src_col < prob.shape[1]) &
                              (src_row >= 0) & (src_row < prob.shape[0]))
                    vals = np.zeros(rows.size, dtype=np.float32)  # outside the source -> 0
                    vals[inside] = prob[src_row[inside], src_col[inside]]

                else:
                    # different crs, no way round the real reproject
                    warped = np.full(band_labels.shape, np.nan, dtype=np.float32)
                    reproject(
                        source=prob, destination=warped,
                        src_transform=pred["transform"], src_crs=pred["crs"],
                        src_nodata=np.nan, dst_transform=band_tf, dst_crs=crs,
                        dst_nodata=np.nan, resampling=Resampling.nearest,
                        init_dest_nodata=True)
                    vals = warped[rows, cols]

                # nan counts as 0, then max within each object's run
                vals_sorted = np.nan_to_num(vals[sort_idx], nan=0.0)
                band_max[:, j] = np.maximum.reduceat(vals_sorted, run_starts)

            return object_ids, band_max

        # threads only compute, the merge below stays on the main thread so there are no races.
        # half the cores since each band holds a few band x w arrays
        workers = max(1, system.get().cpu_count // 2)
        with ThreadPoolExecutor(workers) as ex:
            for res_band in ex.map(do_band, range(0, h, band)):
                if res_band is None:
                    continue
                ids, band_max = res_band
                # ids are unique within a band. max with existing so objects crossing band edges keep their best
                scores[ids] = np.maximum(scores[ids], band_max)

        return scores
    
    def weighted_vote(self, preds: dict[float, dict[str, Any]]) -> dict[str, Any]:
        """Merge the per-resolution maps, one object at a time.

        1. Take the max probability across resolutions and threshold it into objects.
        2. Weight each resolution by how well it suits the object's size.
        3. Keep objects whose best weighted score reaches cfg.keep_threshold.

        The finest resolution is the output grid.

        Args:
            preds: Per-resolution probability maps and georeferencing metadata.

        Returns:
            Merged object labels, georeferencing, and object scores.
        """

        cfg = self.cfg
        band = cfg.merge_band

        # lowest resolution grid in predictions is used as the common grid shape for merged map and object labels. This is the "base" resolution.
        base_res = min(preds)
        self.base_res = base_res

        base = preds[base_res]
        transform, crs = base["transform"], base["crs"]
        h, w = base["prob"].shape


        # get maximum probabilty from all resolutions for each pixel (reprojecting coarser resolutions to common 'base' grid). This is the provisional merged map.
        # this merged map is then thresholded to identify candidate objects, which are then labelled and their sizes estimated.
        # the sizes are used for object-size-aware weighting of the predictions from each resolution, which are then merged to produce the final merged map.
        # an object size is measured in base-grid pixels, and the weighting is based on the resolution interval that an object of that size was trained to be seen at (see cfg.object_fraction, cfg.size_sigma).
        log.info("Calculating provisional merged map")
        merged = self.max_prob(preds, base_res, transform, crs, (h, w), self.deploy_dir / "merged.npy")
        labels_path = self.deploy_dir / "labels.npy"

        log.info("Starting weighted voting across resolutions")
        # Threshold the provisional map to identify candidate objects.
        # For very large rasters, connected-component labeling may need
        # to be replaced with a tiled implementation.
        labels = np.lib.format.open_memmap(
            labels_path, mode="w+", dtype=np.int32, shape=(h, w))

        mask = np.isfinite(merged) & (merged >= cfg.object_threshold)
        n_objects = label(mask, structure=np.ones((3, 3), dtype=np.uint8), output=labels)
        labels.flush()
        del mask

        # banded for RAM.
        counts = np.zeros(n_objects + 1, dtype=np.int64)
        for r0 in range(0, h, band):
            counts += np.bincount(labels[r0:r0 + band].ravel(), minlength=n_objects + 1)

        areas = counts[1:] * (base_res ** 2)
        sizes = 2 * np.sqrt(areas / np.pi) # eq diameter in metres

        resolutions = np.array(sorted(preds), dtype=np.float64) # preds is a dict of {res: {prob, transform, crs}}

        if np.any(resolutions <= 0):
            raise ValueError("Resolution values must be positive.")
        log_res = np.log(resolutions)

        # interval of resolutions an object of this size was trained to be seen at ([0.1, 0.2] object fractions)
        lo = np.log(sizes / (0.20 * cfg.tile_size))[:, None]
        hi = np.log(sizes / (0.10 * cfg.tile_size))[:, None]

        off = np.maximum(lo - log_res[None, :], 0) + np.maximum(log_res[None, :] - hi, 0) # offset of each resolution from the interval for each object
        weights = np.exp(-off ** 2 / (2 * cfg.size_sigma ** 2))   # 1 inside the interval 

        # matrix for max object prob per object per resolution
        log.info("Calculating object scores for each resolution")
        stats = self.object_scores(preds, labels, n_objects, base_res, transform, crs)

        # no longer need dictionary of predictions from each resolution (was of form {res: {prob, transform, crs, memmap_path}}), so delete to free memory and storage
        del base
        for items in preds.values():
            items['prob'] = None
            Path(items["memmap_path"]).unlink(missing_ok=True)

        # compute the weighted max probability for each object across resolutions, then threshold to keep or reject
        log.info("Calculating weighted max probability for each object across resolutions")
        obj_score = (stats[1:] * weights).max(axis=1)
        keep = np.zeros(n_objects + 1, dtype=bool)
        keep[1:] = obj_score >= cfg.keep_threshold

        # write the final merged map and labels to disk, sieving out rejected objects
        log.info("Writing final merged map and labels to disk, sieving out rejected objects")
        for r0 in range(0, h, band):
            r1 = min(r0 + band, h)
            prov = merged[r0:r1]          # view into the file, edits go to disk
            lab = np.asarray(labels[r0:r1])
            kept = keep[lab]
            prov[~kept & ~np.isnan(prov)] = 0
            labels[r0:r1] = np.where(kept, lab, 0)

        merged.flush()
        labels.flush()

        out = {
            "predictions": labels,
            "transform": transform,
            "crs": crs,
            "obj_score": obj_score}

        if "unvetoed" in cfg.requested_returns:
            out["unvetoed"] = merged

        return out

    @staticmethod
    def _nearest_band(
        prob: np.ndarray, src_tf: Affine, band_tf: Affine, nrows: int, w: int) -> np.ndarray:
        """Nearest-neighbour lookup of a coarser north-up grid onto one band of the base grid."""
        # nearest lookup of a coarser north-up grid onto one band of the base grid
        xs = band_tf.c + (np.arange(w) + 0.5) * band_tf.a
        ys = band_tf.f + (np.arange(nrows) + 0.5) * band_tf.e
        inv = ~src_tf
        cols = np.floor(inv.a * xs + inv.c).astype(np.intp)
        rows = np.floor(inv.e * ys + inv.f).astype(np.intp)

        out = np.full((nrows, w), np.nan, dtype=np.float16)
        rin = (rows >= 0) & (rows < prob.shape[0])
        cin = (cols >= 0) & (cols < prob.shape[1])
        if not rin.any() or not cin.any():
            return out

        r_ok, c_ok = rows[rin], cols[cin]
        r_lo = r_ok.min()
        block = prob[r_lo:r_ok.max() + 1]          # only the rows this band needs
        out[np.ix_(rin, cin)] = block[np.ix_(r_ok - r_lo, c_ok)]
        return out

    def max_prob(
        self,
        preds: dict[float, dict[str, Any]],
        base_res: float,
        transform: Affine,
        crs: rio.crs.CRS,
        shape: tuple[int, int],
        path: str | Path) -> np.ndarray:
        """Merge prediction maps into a temporary maximum-probability raster.

        Args:
            preds: Maps and georeferencing keyed by resolution.
            base_res: Output-grid resolution.
            transform: Output-grid affine transform.
            crs: Output-grid coordinate reference system.
            shape: Output raster height and width.
            path: Temporary raster path.

        Returns:
            Memory-mapped maximum-probability raster.
        """
        h, w = shape
        band = self.cfg.merge_band
        out = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float16, shape=(h, w))

        def do_band(r0: int) -> None:
            """Compute the maximum probability for one output band."""
            r1 = min(r0 + band, h)
            band_shape = (r1 - r0, w)
            band_tf = transform * Affine.translation(0, r0)
            best = np.full(band_shape, np.nan, dtype=np.float16)

            for res, pred in preds.items():
                if res == base_res:
                    cur = np.asarray(pred["prob"][r0:r1], dtype=np.float16)
                elif (pred["crs"] == crs and pred["transform"].b == 0
                    and pred["transform"].d == 0):
                    cur = self._nearest_band(
                        pred["prob"], pred["transform"], band_tf, r1 - r0, w)
                else:
                    # different crs or rotated grid: only case that needs the real reproject
                    tmp = np.full(band_shape, np.nan, dtype=np.float32)
                    reproject(
                        source=pred["prob"], destination=tmp,
                        src_transform=pred["transform"], src_crs=pred["crs"],
                        src_nodata=np.nan, dst_transform=band_tf, dst_crs=crs,
                        dst_nodata=np.nan, resampling=Resampling.nearest,
                        init_dest_nodata=True)
                    cur = tmp.astype(np.float16)
                best = np.fmax(best, cur)
            out[r0:r1] = best

        workers = max(1, system.get().cpu_count // 2)
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(do_band, range(0, h, band)))

        out.flush()
        return out

    
    def veto(self, results: dict[str, Any]) -> dict[str, Any]:
        """Apply the configured veto classifier to merged predictions.

        Args:
            results: Merged label raster and georeferencing metadata.

        Returns:
            Results with rejected labels removed and features attached.
        """
        return self.postprocessor.predict(results)

    def sweep(self) -> dict[str, Any]:
        """Run the full pipeline: predict, merge, then veto if cfg.to_veto.

        Returns:
            Requested results, with object scores and available veto features.
            ``predictions`` contains integer object labels, not probabilities.
        """

        log.info("Starting inference sweep")

        requested_returns = self.cfg.requested_returns

        predictions = self.predict()

        results = self.weighted_vote(predictions)

        del predictions
        if self.predict_dir.exists():
            shutil.rmtree(self.predict_dir)

        if 'unvetoed' not in requested_returns:
            results.pop('unvetoed', None)
            (self.deploy_dir / "merged.npy").unlink(missing_ok=True)

        if self.cfg.to_veto:
            print("Applying Veto classifier to merged predictions...", flush=True)
            veto_results = self.veto(results)
            results.update({
                "predictions": veto_results['predictions'],
                "transform": veto_results['transform'],
                "crs": veto_results['crs'],
                "features": veto_results['features']})

        keep_always = {"features", "obj_score"} # for object metadata and scoring!
        return {k: v for k, v in results.items() if k in requested_returns or k in keep_always}

    @staticmethod
    def attach_features(
        gdf: gpd.GeoDataFrame, features: dict[int, dict[str, Any]] | None) -> gpd.GeoDataFrame:
        """Join per-object feature values to a polygon GeoDataFrame.

        Args:
            gdf: Polygon detections keyed by object id.
            features: Feature values keyed by object id.

        Returns:
            GeoDataFrame with available object features joined.
        """
        if gdf.empty or not features:
            return gdf
        table = pd.DataFrame.from_dict(features, orient="index")
        return gdf.join(table, on="object_id")

    # merges all veto-cleaned predictions and then sieves remaining predictions
    # which are too physically small to be reasonably resolvable given the native DEM. 
    def polygonize(
        self,
        array: np.ndarray,
        transform: Affine,
        crs: rio.crs.CRS,
        threshold: float = 0.0,
        band: int = 4096) -> gpd.GeoDataFrame:
        """Convert a labelled array to a GeoDataFrame with one row per object id.

        Only values above threshold are used. Works in strips of ``band`` rows.

        Args:
            array: Labeled raster to polygonize.
            transform: Affine transform for the raster.
            crs: Raster coordinate reference system.
            threshold: Minimum label value included.
            band: Number of rows processed at a time.

        Returns:
            Dissolved polygons with one feature per object id.
        """

        array = np.asarray(array)
        geoms, ids = [], []
        for r0 in range(0, array.shape[0], band):
            chunk = array[r0:r0 + band]
            if chunk.dtype != np.int32:
                chunk = chunk.astype(np.int32)
            band_tf = transform * Affine.translation(0, r0)
            for geom, v in shapes(chunk, mask=chunk > threshold, transform=band_tf, connectivity=8):
                geoms.append(shape(geom))
                ids.append(int(v))

        gdf = gpd.GeoDataFrame({"object_id": ids, "geometry": geoms}, crs=crs)
        return gdf.dissolve(by="object_id", as_index=False)

    def results_to_gdf(self, results: dict[str, Any]) -> gpd.GeoDataFrame:
        """Filter undersized detections and convert labels to polygons.

        Args:
            results: Prediction labels and associated metadata.

        Returns:
            GeoDataFrame containing retained detections.
        """
        # banded bincounts to manage memory usage, then sieve out small objects before polygonizing.

        log.info("Converting results to GeoDataFrame")
        cfg = self.cfg
        min_m2 = (cfg.native_res ** 2) * cfg.min_native_pixels
        min_pixels = int(np.ceil(max(min_m2, cfg.min_object_m2) / (self.base_res ** 2)))

        lab = np.asarray(results["predictions"])
        if lab.dtype != np.int32:
            lab = lab.astype(np.int32)
        band = cfg.merge_band

        del results["predictions"] 

        log.info('Getting object counts and sieving out small objects')
        counts = np.zeros(int(lab.max()) + 1, dtype=np.int64)
        for r0 in range(0, lab.shape[0], band):
            counts += np.bincount(lab[r0:r0 + band].ravel(), minlength=counts.size)

        small = counts < min_pixels
        for r0 in range(0, lab.shape[0], band):
            chunk = lab[r0:r0 + band]   # view, edits in place
            chunk[small[chunk]] = 0

        log.info(f"Polygonizing  objects")
        gdf = self.polygonize(lab, results["transform"], results["crs"])

        score = results.get("obj_score")
        if score is not None and not gdf.empty:
            gdf["score"] = score[gdf["object_id"].to_numpy() - 1]
        if not gdf.empty:
            gdf["area_m2"] = gdf.geometry.area

        log.info(f"Attaching features to GeoDataFrame")
        gdf = self.attach_features(gdf, results.get("features"))

        return gdf

    @staticmethod
    def save_geotiff(
        array: np.ndarray,
        transform: Affine,
        crs: rio.crs.CRS,
        path: str | Path,
        band: int = 4096) -> None:
        """Write a float32 GeoTIFF in strips, using NaN as nodata.

        Args:
            array: Raster values to write.
            transform: Affine transform for the raster.
            crs: Raster coordinate reference system.
            path: Destination GeoTIFF path.
            band: Number of rows written per strip.

        Returns:
            None.
        """
        h, w = array.shape
        with rio.open(path, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32", crs=crs, 
                      transform=transform, nodata=np.nan, tiled=True, compress="deflate", BIGTIFF="IF_SAFER") as dst:
            for r0 in range(0, h, band):
                chunk = np.asarray(array[r0:r0 + band], dtype=np.float32)
                dst.write(chunk, 1, window=Window(0, r0, w, chunk.shape[0]))

    def save_predictions(
        self, results: dict[str, Any], output_path: str | Path) -> gpd.GeoDataFrame:
        """Save polygon predictions and requested probability-map outputs.

        Args:
            results: Prediction products and georeferencing metadata.
            output_path: Directory for generated files.

        Returns:
            Prediction polygons as a GeoDataFrame.
        """

        log.info(f"Saving predictions to {output_path}")
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        gdf = self.results_to_gdf(results)
        gdf.to_file(output_path / "predictions.shp", driver="ESRI Shapefile")
        if "unvetoed" in results:
            np.save(output_path / "unvetoed.npy", results["unvetoed"])
            self.save_geotiff(results["unvetoed"], results["transform"], results["crs"], output_path / "unvetoed.tif")

        return gdf

    def cleanup(self) -> None:
        """Delete this run's temporary directory.

        Returns:
            None.
        """
        def report(func: Any, path: str, exc_info: Any) -> None:
            """Report a failed temporary-file cleanup operation."""
            print(f"cleanup failed on {path}: {exc_info[1]}")

        if self.run_dir.exists():
            shutil.rmtree(self.run_dir, onerror=report)
            print(f"Cleaned up temporary directory: {self.run_dir}")

# self contained res predictor to decrease amount of calculations needed to be made repetitively!
class ResPredictor():
    """Predicts the probability map for one resolution: tiles the DEM, runs the model in batches and blends the overlapping tiles."""

    def __init__(
        self,
        res: float,
        model: ModelWrapper,
        norm_stats: dict[str, Any],
        scratch_dir: str | Path,
        cfg: config.DeployConfig | None = None,
        dem_source: WindowedDataSource | None = None) -> None:
        """Initialize per-resolution tiling, model, and raster resources.

        Args:
            res: Prediction resolution in metres.
            model: Loaded detector wrapper.
            norm_stats: Detector input normalization statistics.
            scratch_dir: Directory for temporary prediction maps.
            cfg: Deployment settings; defaults to the active configuration.
            dem_source: Optional pre-opened DEM data source.
        """

        cfg = cfg or config.get()
        log.info(f"Initializing ResPredictor for resolution {res:g} m")
        self.res = res
        self.model = model
        self.norm_stats = norm_stats

        self.dem_source = dem_source
        self.device = cfg.device
        self.dem_path = cfg.dem_path
        self.tile_size = cfg.tile_size
        self.stride_frac = cfg.stride_frac
        self.batch_size = cfg.batch_size
        self.NODATA = cfg.nodata
        self.sigma_px = cfg.sigma_px
        self.base_res = min(cfg.resolutions)
        self.scratch_dir = Path(scratch_dir)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)

        n = system.get().cpu_count
        self._filt_pool = ThreadPoolExecutor(min(5, n))
        self._norm_pool = ThreadPoolExecutor(n)

        self.overlap_px = max(
            4,
            int(round(
                OVERLAP_SIGMA_MULTIPLIER
                * self.sigma_px
            )),
        )

        self.overlap_m = self.overlap_px * res
        self.padded_size = (
            self.tile_size
            + 2 * self.overlap_px
        )
    # handles edges better than previous x and y position calculations. forces a tile at the edges.
    @staticmethod
    def _axis_positions(
        axis_min: float,
        axis_max: float,
        tile_width_m: float,
        stride_m: float,
        overlap_m: float,
        resolution: float) -> np.ndarray:
        """Place tiles across an axis, including its far valid edge."""
        first = axis_min + overlap_m
        last = axis_max - overlap_m - tile_width_m

        if last < first:
            return np.empty(0, dtype=np.float64)

        positions = np.arange(
            first,
            last + 0.5 * resolution,
            stride_m,
            dtype=np.float64,
        )

        # Force a final tile against the valid far edge.
        if positions.size == 0:
            positions = np.array([first], dtype=np.float64)

        elif last - positions[-1] > 0.5 * resolution:
            positions = np.append(positions, last)

        return positions


    # cache derivaties and dem for entire x-extent of DEM region.
    # overlap is at 50%, so halves the amount of intensive calculations required.
    def _make_row_strip(
        self,
        dem_source: WindowedDataSource,
        y0: float,
        x_positions: np.ndarray,
        tile_w_m: float,
        resolution: float) -> tuple[dict[str, Any], float]:
        """Read a horizontal DEM strip and derive its feature bands."""

        res_value = np.log1p(resolution) / np.log1p(self.norm_stats["max_res"])
        
        minx = x_positions[0] - self.overlap_m
        maxx = x_positions[-1] + tile_w_m + self.overlap_m
        strip_bounds = (minx, y0 - self.overlap_m, maxx, y0 + tile_w_m + self.overlap_m)

        strip_width_px = int(round((maxx - minx) / resolution))

        # target crs is source crs in this case! possibly redundant parameter, as source is reprojected within WindowedDataSource class.
        dem_padded = dem_source.reproject_to_shape(
            dem_source.crs, strip_bounds, strip_width_px, self.padded_size, resampling=Resampling.cubic
        ).astype(np.float32)

        invalid = np.isclose(dem_padded, self.NODATA) | ~np.isfinite(dem_padded)

        fs = [
            self._filt_pool.submit(sobel, dem_padded, axis=0),
            self._filt_pool.submit(sobel, dem_padded, axis=1),
            self._filt_pool.submit(gaussian_filter, dem_padded, sigma=self.sigma_px),
            self._filt_pool.submit(laplace, dem_padded),
            self._filt_pool.submit(binary_dilation, invalid, iterations=int(np.ceil(3 * self.sigma_px))),
        ]
        sx, sy, smoothed, lap, invalid = [f.result() for f in fs]

        slope = np.sqrt(sx ** 2 + sy ** 2)
        rr = dem_padded - smoothed
        invalid |= ~np.isfinite(rr) # the blur reaches further than the dilation, so also skip pixels it turned to NaN

        # cut to size!
        s, e = self.overlap_px, self.overlap_px + self.tile_size

        dem = dem_padded[s:e, :]
        rr = rr[s:e, :]
        slope = slope[s:e, :]
        lap = lap[s:e, :]
        invalid = invalid[s:e, :]

        strip = {'DEM': dem, 'RR': rr, 'DEM_SLOPE': slope, 'LAPLACE': lap, 'RES': res_value, 'INVALID': invalid}
        return strip, minx

    # get next x tile from y-horizontal strip
    def _tile_from_strip(
        self,
        strip: dict[str, Any],
        strip_minx: float,
        x0: float,
        resolution: float) -> np.ndarray | None:
        """Extract a tile from a row strip, skipping tiles with invalid pixels."""
        col0 = int(round((x0 - strip_minx) / resolution))
        col1 = col0 + self.tile_size

        invalid_tile = strip['INVALID'][:, col0:col1]

        if invalid_tile.any():
            return None

        return np.stack(
            [strip[name][:, col0:col1] for name in TILE_ORDER],
            axis=0)
    
    # changed for batching approach for optimisation - takes long time to predict 1000kms^2
    def predict(self) -> tuple[np.ndarray, Affine, rio.crs.CRS, Path]:
        """Predict and blend tiles into a georeferenced probability map.

        Returns:
            Probability map, affine transform, CRS, and temporary map path.
        """

        log.info('creating data source for ResPredictor.predict (includes reprojection of DEM to target resolution)')
        resolution = self.res
        res_value = np.log1p(resolution) / np.log1p(self.norm_stats["max_res"])
        dem_source = self.dem_source or WindowedDataSource.from_tiff_utm(self.dem_path, resolution=resolution)
        progress = None
        log.info(f"Starting inference at {resolution:g} m resolution")

        try:

            h, w = dem_source.height, dem_source.width
            transform = dem_source.transform

            tag = f"{resolution:g}m"
            dtype = np.float16 if resolution == self.base_res else np.float32 # can be f16 for base as it is never reprojected in GDAL. other resolutions are and GDL doesnt support float16
            memmap_path = self.scratch_dir / f"prob_{tag}.npy"
            prob_map = np.lib.format.open_memmap(memmap_path, mode="w+", dtype=dtype, shape=(h, w))
            for r in range(0, h, 1024):
                prob_map[r:r + 1024] = np.nan

            ts = self.tile_size
            acc = wband = None
            band_top = None
            # calculate streides and tile size in meetres

            stride_px = max(1, int(round(self.tile_size * self.stride_frac)))
            stride_m = stride_px * resolution
            tile_w_m = self.tile_size * resolution

            # calculate tile positions (using stride and res)
            minx, miny, maxx, maxy = dem_source.bounds

            x_positions = self._axis_positions(
                            minx,
                            maxx,
                            tile_w_m,
                            stride_m,
                            self.overlap_m,
                            resolution,
                        )

            y_positions = self._axis_positions(
                miny,
                maxy,
                tile_w_m,
                stride_m,
                self.overlap_m,
                resolution,
            )

            # moving valid checks from make_tile to save compute on skips.

            valid_x = (x_positions - self.overlap_m >= minx) & (x_positions + tile_w_m + self.overlap_m <= maxx)
            valid_y = (y_positions - self.overlap_m >= miny) & (y_positions + tile_w_m + self.overlap_m <= maxy)
            x_positions = x_positions[valid_x]
            y_positions = y_positions[valid_y]

            # progress bar
            total_tiles = len(x_positions) * len(y_positions)
            skipped_tiles = 0
            predicted_tiles = 0

            progress = tqdm(total=total_tiles, desc=f"Inference at {resolution:g} m", unit="tile", dynamic_ncols=True)
            weight_kernel = self._tile_weight_kernel()

            # temporary lists to hold input tiles before they are put onto device for prediction
            batch_tiles = []
            
            # corresponding list which stores the pixel-based locations for each tile.
            batch_locs = [] 

            # Claude assistance with this function. optimising and batching by-hand was something i hadnt done before!
            def flush_batch() -> None:
                """Run inference for queued tiles and blend their predictions."""
                # variable declared in nested function (has access to all internal variables.)

                nonlocal predicted_tiles
                if not batch_tiles:
                    return

                tiles = list(self._norm_pool.map(self._prepare_tile, batch_tiles))
                x = torch.from_numpy(np.stack(tiles)).float()
                resolutions = torch.full((len(tiles), 1), res_value, dtype=torch.float32)
                masks = self.model.predict(x, resolutions, self.device)

                for mask, (row0, col0) in zip(masks, batch_locs):
                    pred = mask.numpy() if torch.is_tensor(mask) else np.asarray(mask)
                    r0 = row0 - band_top
                    acc[r0:r0 + ts, col0:col0 + ts] += pred * weight_kernel
                    wband[r0:r0 + ts, col0:col0 + ts] += weight_kernel
                    predicted_tiles += 1

                # clears batch
                batch_tiles.clear()
                batch_locs.clear()

            def finalize(lo: int, hi: int) -> None:
                """Normalize and write completed rows of the blended map."""
                # band rows [lo, hi) are done, so divide and write them out
                top = band_top + lo
                a, b = max(top, 0), min(band_top + hi, h)
                if b <= a:
                    return
                p = acc[a - band_top:b - band_top]
                wt = wband[a - band_top:b - band_top]
                out = np.full(p.shape, np.nan, dtype=np.float32)
                ok = wt > 0
                out[ok] = p[ok] / wt[ok]
                prob_map[a:b] = out

            def advance_band(r: int) -> None:
                """Advance the output accumulator to a new raster row band."""
                # called at the start of each strip, r is its top row in the raster
                nonlocal acc, wband, band_top
                new_acc = np.zeros((ts, w), dtype=np.float32)
                new_w = np.zeros((ts, w), dtype=np.float32)
                if band_top is not None:
                    keep = max(0, min(r + ts, band_top + ts) - band_top)
                    finalize(keep, ts)
                    if keep > 0:
                        d = band_top - r
                        new_acc[d:d + keep] = acc[:keep]
                        new_w[d:d + keep] = wband[:keep]
                acc, wband, band_top = new_acc, new_w, r

            make = lambda y: self._make_row_strip(dem_source, y, x_positions, tile_w_m, resolution)

            with torch.inference_mode():
                    for y0, (strip, strip_minx) in prefetch(make, y_positions):
                        _, strip_row0 = ~transform * (x_positions[0], y0 + tile_w_m)
                        advance_band(int(round(strip_row0)))

                        for x0 in x_positions:

                            tile = self._tile_from_strip(strip, strip_minx, x0, resolution)

                            col0, row0 = ~transform * (x0, y0 + tile_w_m)
                            col0, row0 = int(round(col0)), int(round(row0))
                            row1, col1 = row0 + self.tile_size, col0 + self.tile_size

                            in_bounds = row0 >= 0 and col0 >= 0 and row1 <= h and col1 <= w

                            if tile is None or not in_bounds:
                                skipped_tiles += 1
                            else:
                                batch_tiles.append(tile)
                                batch_locs.append((row0, col0))

                                if len(batch_tiles) >= self.batch_size:
                                    flush_batch()
                                    progress.set_postfix(predicted=predicted_tiles, skipped=skipped_tiles)

                            progress.update(1)

                        flush_batch()

            if band_top is not None:
                finalize(0, ts)
            prob_map.flush()
            
        finally:
            if progress is not None:
                progress.close()
            print('shutting down thread pools and removing temporary DEM file')
            self._filt_pool.shutdown()
            self._norm_pool.shutdown()
            os.remove(dem_source.temp_path)

        log.info(f"Finished inference at {resolution:g} m resolution")
        return prob_map, transform, dem_source.crs, memmap_path

    @staticmethod
    def handle_outliers(band: np.ndarray) -> np.ndarray:
        """Clip a feature band to its finite first and ninety-ninth percentiles.

        Args:
            band: Single raster feature band.

        Returns:
            The clipped band.
        """
        lo, hi = np.nanpercentile(band, [1, 99])
        band = np.clip(band, lo, hi)

        return band
        
    def _normalise_band(self, band: np.ndarray, name: str) -> np.ndarray:
        """Normalize and clip one feature band using training statistics."""
        band = band.astype(np.float32)

        band = self.handle_outliers(band)

        if name == 'DEM_SLOPE':
            band = np.power(np.maximum(band, 0), 0.25)
            name = 'SLOPE'

        if name == 'DEM':
            band = band - np.median(band)
        elif name != 'DEM':
            band = band - self.norm_stats[name]['median']
        band = band / self.norm_stats[name]['iqr']

        return np.clip(band, -20, 20) # same limits as training
    
    def _prepare_tile(self, tile: np.ndarray) -> np.ndarray:
        """Normalize each feature band in a tile in place."""

        for i, name in enumerate(TILE_ORDER):   
            tile[i] = self._normalise_band(tile[i], name)

        return tile
    
    # weight centre of tiles (reduces edge artefacts)
    def _tile_weight_kernel(self) -> np.ndarray:
        """Return the cached 2D window used to blend overlapping tiles."""
        # cached 
        if getattr(self, "_weight_kernel", None) is not None:
            return self._weight_kernel

        w1d = np.hanning(self.tile_size)
        # hanning hits 0 at the edges, which zeros out real predictions there
        # floored so edge pixels are downweighted but not thrown away
        w1d = np.clip(w1d, 0.05, None)
        kernel = np.outer(w1d, w1d).astype(np.float32)

        self._weight_kernel = kernel
        return kernel