# inference at scale x:
# need to tile input DEM, with 4 channels at resolution x
# feed these into the model to generate predictions
# merge tiles back and generate prediction mask (vectorised for memory efficiency probably)

# ChatGPT assistance with these lines for importing whenever used

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
CODE_DIR = Path("../../code").resolve()
sys.path.insert(0, str(CODE_DIR))
import numpy as np
import logging

from rasterio.warp import reproject
import os
import numpy as np
import torch
import deployment.config as config
from loaders.Cogs import OVERLAP_SIGMA_MULTIPLIER, WindowedDataSource
from rasterio.enums import Resampling
from scipy.ndimage import sobel, gaussian_filter, laplace
from deployment.ModelWrapper import ModelWrapper
from modelling.helpers import calculate_hillshade
from tqdm.auto import tqdm
from deployment.PostProcesser import PostProcessor
import geopandas as gpd
from rasterio.features import shapes, sieve
from shapely.geometry import shape
from helpers.VetoHelpers import VETO_SCALAR_NAMES
from modelling.Veto import Vetoer
from scipy.ndimage import binary_dilation, label
from affine import Affine
import rasterio
from scipy import ndimage
import shutil
import uuid
import pandas as pd
import deployment.optimisation as opt
import deployment.system as system

REPO_ROOT = Path(__file__).resolve().parent.parent
TILE_ORDER = ['DEM', 'DEM_SLOPE', 'RR','LAPLACE']

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO)

log = logging.getLogger(__name__)

class Deployer:
    """
    Deployer class for running inference on a DEM using a Mask R-CNN model and a Veto classifier.
    Handles loading the DEM, running predictions at multiple resolutions, merging the predictions,
    and applying the Veto classifier to filter out false positives.

    All run parameters (paths, resolutions, thresholds, tile sizes...) live in config.DeployConfig,
    so config.init(...) must be called before constructing this.

    Parameters
    ----------
    model_state_dict: dict
        Checkpoint of the trained Mask R-CNN model, containing 'model_state_dict' and 'norm_stats'.
    veto_model_dict: dict or None
        State dictionary of the trained Veto classifier model. Only needed if cfg.to_veto is True.
    """

    def __init__(self, model_state_dict, veto_model_dict):

        # snapshot, so changing the config mid-run can't alter this instance
        self.cfg = config.get()
        self.base_res = None
        log.info(f"Initializing Deployer")

        self.norm_stats = model_state_dict['norm_stats'] # Normilisation stats for the Mask R-CNN model, used for normalizing input DEM tiles before prediction. 
        # normalisation stats are calculated in the training script from the training set (see modelling/Trainer.py and loaders/DatasetTools.py).

        self.model = ModelWrapper(
            model_state_dict['model_state_dict'],
            self.cfg.score_threshold,
            self.cfg.mask_threshold,
            model_state_dict.get("backbone_name", "resnet50"),
            upgrade_heads=model_state_dict.get("upgrade_heads", False),
        )

        self.veto_model = None
        if self.cfg.to_veto:
            self.veto_model = Vetoer()
            self.veto_model.load_state_dict(veto_model_dict['state'])
            self.veto_norm_stats = veto_model_dict['norm_stats'] 
            self.veto_model.to(self.cfg.device)
            self.veto_model.eval()
            self.postprocessor = PostProcessor(self.veto_model, self.veto_norm_stats, cfg=self.cfg)

        self.run_id = uuid.uuid4().hex
        self.scratch_root = self.cfg.scratch_root
        self.scratch_dir = self.cfg.deployer_scratch / self.run_id
        self.scratch_dir.mkdir(parents=True, exist_ok=True)

        for path in [self.cfg.merged_path, self.cfg.labels_path]:
            Path(path).parent.mkdir(parents=True, exist_ok=True)

        for path in [self.cfg.deployer_scratch, self.cfg.predictor_scratch]:
            Path(path).mkdir(parents=True, exist_ok=True)


    def predict(self):
        """
        Predicts the probability maps for each resolution in cfg.resolutions using the Mask R-CNN model. Calls ResPredictor for each resolution and returns a dictionary of predictions.
        """

        self.model.model.eval()
        self.model.model.to(self.cfg.device)
        preds = {}

        resolutions = list(self.cfg.resolutions)
        load = lambda r: WindowedDataSource.from_tiff_utm(self.cfg.dem_path, resolution=r)

        preds = {}
        with ThreadPoolExecutor(1) as ex:
            pending = ex.submit(load, resolutions[0])
            for i, res in enumerate(resolutions):
                src = pending.result()
                if i + 1 < len(resolutions):
                    pending = ex.submit(load, resolutions[i + 1])
                predictor = ResPredictor(res, self.model, self.norm_stats,
                                        cfg=self.cfg, run_id=self.run_id, dem_source=src)
                prob_map, transform, crs, memmap_path = predictor.predict()
                preds[res] = {"prob": prob_map, "transform": transform,
                            "crs": crs, "memmap_path": memmap_path}

        return preds   

    def object_scores(self, preds, labels, n_objects, base_res, transform, crs):
        """
        Max probability of each labelled object at each prediction resolution.

        preds: {res: {"prob", "transform", "crs"}}, resolutions sorted ascending
        labels: (h, w) int array of object ids, 0 = background (memmap is fine)
        n_objects: highest object id in labels
        base_res: resolution of the label grid
        transform, crs: georeferencing of the label grid

        Returns a float32 array of shape (n_objects + 1, n_res). Row i is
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

        def do_band(r0):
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
    
    def weighted_vote(self, preds):
        """
        Object-aware weighted voting.

        1. Generate a provisional merged map.
        2. Label candidate objects and estimate their sizes.
        3. Reproject predictions in bands and apply object-specific weights.

        Assumes larger resolution values represent coarser predictions.
        Object size is measured in base-grid pixels.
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
        merged = self.max_prob(preds, base_res, transform, crs, (h, w), self.cfg.merged_path)
        labels_path = self.cfg.labels_path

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

        # interval of resolutions an object of this size was trained to be seen at ([0.1, 0.35] object fractions)
        lo = np.log(sizes / (0.35 * cfg.tile_size))[:, None]
        hi = np.log(sizes / (0.10 * cfg.tile_size))[:, None]

        off = np.maximum(lo - log_res[None, :], 0) + np.maximum(log_res[None, :] - hi, 0) # offset of each resolution from the interval for each object
        weights = np.exp(-off ** 2 / (2 * cfg.size_sigma ** 2))   # 1 inside the interval 

        # matrix for max object prob per object per resolution
        log.info("Calculating object scores for each resolution")
        stats = self.object_scores(preds, labels, n_objects, base_res, transform, crs)

        # no longer need dictionary of predictions from each resolution (was of form {res: {prob, transform, crs, memmap_path}}), so delete to free memory and storage
        if "raw" not in cfg.requested_returns:
            paths = []
            for res, items in preds.items():
                paths.append(items["memmap_path"])
                items['prob'] = None
            del base
            for f in paths:
                Path(f).unlink(missing_ok=True)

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
    def _nearest_band(prob, src_tf, band_tf, nrows, w):
        """
        """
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

    def max_prob(self, preds, base_res, transform, crs, shape, path):
        h, w = shape
        band = self.cfg.merge_band
        out = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float16, shape=(h, w))

        def do_band(r0):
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

    
    def veto(self, results):
        return self.postprocessor.predict(results)

    def sweep(self):
        """
        Runs the full inference pipeline: predicts probability maps at multiple resolutions, merges them, and applies the Veto classifier if enabled.

        Returns
        -------
        dict with keys:
            predictions: np.ndarray
                Merged probability map (Veto-cleaned if cfg.to_veto).
            transform: affine.Affine
            crs: rasterio.crs.CRS

        If cfg.to_veto is True, also:
            rejected: np.ndarray
                Rejected predictions by the Veto classifier.
            veto_probability_map: np.ndarray
                Probability map from the Veto classifier.
        """

        log.info("Starting inference sweep")

        requested_returns = self.cfg.requested_returns

        predictions = self.predict()

        results = self.weighted_vote(predictions)

        if 'raw' not in requested_returns:
            del predictions
            scratch_dir = self.scratch_root / 'predict' / self.run_id
            if scratch_dir.exists():
                shutil.rmtree(scratch_dir)

        if 'unvetoed' not in requested_returns:
            results.pop('unvetoed', None)
            scratch_dir = self.cfg.merged_path
            if scratch_dir.exists():
                scratch_dir.unlink()

        if self.cfg.to_veto:
            print("Applying Veto classifier to merged predictions...", flush=True)
            veto_results = self.veto(results)
            results.update({
                "predictions": veto_results['predictions'],
                "transform": veto_results['transform'],
                "crs": veto_results['crs'],
                "embeddings": veto_results['embeddings'],
                "features": veto_results['features']})
            
            if 'rejected' in veto_results:
                results['rejected'] = veto_results['rejected']

        keep_always = {"features", "obj_score", 'embeddings'} # for object metadata and scoring!
        return {k: v for k, v in results.items() if k in requested_returns or k in keep_always}

    @staticmethod
    def attach_features(gdf, features):
        if gdf.empty or not features:
            return gdf
        table = pd.DataFrame.from_dict(features, orient="index")
        return gdf.join(table, on="object_id")

    @staticmethod
    def attach_embeddings(gdf, embeddings):
        if gdf.empty or not embeddings:
            return gdf
        # skipped objects have a bare nan instead of a vector
        ids = [k for k, v in embeddings.items() if np.ndim(v) > 0]
        if not ids:
            return gdf
        arr = np.stack([np.asarray(embeddings[k], dtype=np.float32).ravel() for k in ids])
        table = pd.DataFrame(arr, index=ids, columns=[f"emb_{i}" for i in range(arr.shape[1])])
        return gdf.join(table, on="object_id")

    # merges all veto-cleaned predictions and then sieves remaining predictions
    # which are too physically small to be reasonably resolvable given the native DEM. 
    def polygonize(self, array, transform, crs, threshold=0.0,  band=4096):
        """
        Converts a binary mask array into a GeoDataFrame of polygons.

        Parameters
        ----------
        array: np.ndarray
            2D binary mask array where non-zero values represent the objects to be polygonized.
        transform: affine.Affine
            Affine transformation for the array.
        crs: rasterio.crs.CRS
            Coordinate reference system for the output GeoDataFrame.
        threshold: float
            The threshold value for the array. Values above this threshold will be considered as part of the objects to be polygonized.

        Returns
        -------
        gdf: geopandas.GeoDataFrame
            GeoDataFrame containing the polygons of the objects in the input array.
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

    def results_to_gdf(self, results):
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

        log.info(f"Attaching features and embeddings to GeoDataFrame")
        gdf = self.attach_features(gdf, results.get("features"))
        gdf = self.attach_embeddings(gdf, results.get("embeddings"))

        return gdf

    def save_predictions(self, results, output_path):
        """
        Saves the merged predictions to disk in the specified format (shapefile, GeoTIFF, or NumPy array) based on the requested returns in the configuration.

        Parameters
        ----------

        results: dict
            Dictionary containing the results from the sweep method, including merged predictions, transform, and CRS.
        output_path: str or Path
            Path to save the merged predictions.

        Returns
        -------
        gdf: geopandas.GeoDataFrame
            GeoDataFrame containing the merged predictions as polygons.
        """

        cfg = self.cfg
        requested_returns = cfg.requested_returns

        log.info(f"Saving predictions to {output_path} with requested returns: {requested_returns}")

        gdf = self.results_to_gdf(results)
        transform, crs = results["transform"], results["crs"]

        # polygonize rejected objects (at veto stage)
        if "rejected" in results:
            rejected = results["rejected"]
            if not np.all(rejected == 0):
                rejected_gdf = self.polygonize(rejected, transform, crs, threshold=0.0)
                rejected_gdf["area_m2"] = rejected_gdf.geometry.area
                rejected_gdf = self.attach_features(rejected_gdf, results.get("features"))
                results["rejected"] = rejected_gdf
    
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)

        NPYS = ["raw", "provisional", "obj_score", 'unvetoed']
        GDFS = ['rejected']
        saved = {}

        for req in requested_returns:
            if req == "predictions":
                out_path = output_path / "predictions.shp"
                gdf.to_file(out_path, driver="ESRI Shapefile")
            elif req in GDFS:
                out_path = output_path / f"{req}.shp"
                results[req].to_file(out_path, driver="ESRI Shapefile")
            elif req in NPYS:
                out_path = output_path / f"{req}.npy"
                np.save(out_path, results[req])
            else:
                continue
            saved[req] = out_path

        print("Saved outputs:")
        for k, v in saved.items():
            print(f" {k} saved to: {v}")

        return gdf

    def cleanup(self):
        def report(func, path, exc_info):
            print(f"cleanup failed on {path}: {exc_info[1]}")

        for p in [self.cfg.deployer_scratch, self.cfg.predictor_scratch]:
            if p.exists():
                shutil.rmtree(p, onerror=report)

        if not self.cfg.to_veto:
            if Path(self.postprocessor.dem_source.temp_path).exists():
                os.unlink(self.postprocessor.dem_source.temp_path) # remove the temporary DEM file created by the PostProcessor's WindowedDataSource

        print(f"Cleaned up scratch directory: {self.scratch_dir}")

# self contained res predictor to decrease amount of calculations needed to be made repetitively!
class ResPredictor():
    """
    Predicts probability maps for a single resolution using the Mask R-CNN model.
    Handles tiling the input DEM, running predictions on each tile, and merging the resullts.
    
    Internally calls ModelWrapper.predict() to run the model on each tile, and merges the results into a single probability map.
    """

    def __init__(self, res, model, norm_stats, run_id, cfg=None, dem_source=None):

        cfg = cfg or config.get()
        log.info(f"Initializing ResPredictor for resolution {res:g} m")
        self.res = res
        self.model = model
        self.norm_stats = norm_stats

        self.run_id = run_id
        self.dem_source = dem_source
        self.device = cfg.device
        self.dem_path = cfg.dem_path
        self.tile_size = cfg.tile_size
        self.stride_frac = cfg.stride_frac
        self.batch_size = cfg.batch_size
        self.NODATA = cfg.nodata
        self.sigma_px = cfg.sigma_px
        self.base_res = min(cfg.resolutions)
        self.scratch_dir = REPO_ROOT / "scratch" / "predict" / self.run_id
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
    def _axis_positions(axis_min, axis_max, tile_width_m, stride_m, overlap_m, resolution):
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
    def _make_row_strip(self, dem_source, y0, x_positions, tile_w_m, resolution):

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
    def _tile_from_strip(self, strip, strip_minx, x0, resolution):
        col0 = int(round((x0 - strip_minx) / resolution))
        col1 = col0 + self.tile_size

        invalid_tile = strip['INVALID'][:, col0:col1]

        if invalid_tile.any():
            return None

        return np.stack(
            [strip[name][:, col0:col1] for name in TILE_ORDER],
            axis=0)
    
    # changed for batching approach for optimisation - takes long time to predict 1000kms^2
    def predict(self):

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
            def flush_batch():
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

            def finalize(lo, hi):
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

            def advance_band(r):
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
                    for y0, (strip, strip_minx) in opt.prefetch(make, y_positions):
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
            self._filt_pool.shutdown()
            self._norm_pool.shutdown()
            os.remove(dem_source.temp_path)

        log.info(f"Finished inference at {resolution:g} m resolution")
        return prob_map, transform, dem_source.crs, memmap_path

    @staticmethod
    def handle_outliers(band):
        lo, hi = np.nanpercentile(band, [1, 99])
        band = np.clip(band, lo, hi)

        return band
        
    def _normalise_band(self, band, name):
        band = band.astype(np.float32)

        band = self.handle_outliers(band)

        if name == "HILLSHADE":
            flat = np.cos(np.radians(45))
            band = flat - band
            band = np.power(band, 0.5)

        if name == 'DEM_SLOPE':
            band = np.power(np.maximum(band, 0), 0.25)
            name = 'SLOPE'

        if name == 'DEM':
            band = band - np.median(band)
        elif name != 'DEM':
            band = band - self.norm_stats[name]['median']
        band = band / self.norm_stats[name]['iqr']

        return band
    
    def _prepare_tile(self, tile):

        for i, name in enumerate(TILE_ORDER):   
            tile[i] = self._normalise_band(tile[i], name)

        return tile
    
    # weight centre of tiles (reduces edge artefacts)
    def _tile_weight_kernel(self):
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