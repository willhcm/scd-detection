import gc
import os
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm
from skimage.measure import regionprops
import numpy as np
import torch
from rasterio.enums import Resampling
from rasterio.transform import from_bounds

import scd.inference.config as config
from scd.utils.utils import WindowedDataSource
from scd.utils.features import build_veto_data, VETO_BAND_INDEX, VETO_SCALAR_NAMES, handle_outliers

_BANDS_TO_LOAD = ["DEM", "SLOPE", "RR", "LAPLACE"]
REPO_ROOT = Path(__file__).resolve().parents[3]

class Object:
    def __init__(self, object: Any) -> None:
        """Wrap a region-properties record with veto-derived measurements."""
        self.object = object
        self.depth_width_ratio = None
        self.depth = None
        self.circularity = (
            4 * np.pi * object.area / object.perimeter**2
            if object.perimeter > 0 else 0.0
        )

    def __getattr__(self, name: str) -> Any:
        """Forward unknown attributes to the wrapped region-properties record."""
        if name == "object":
            raise AttributeError(name)
        return getattr(self.object, name)

    def as_dict(self) -> dict[str, float]:
        """Return shape and veto-derived measurements as scalar values.

        Returns:
            Scalar measurements for the wrapped object.
        """
        return {
            "circ": self.circularity,
            "depth_m": np.nan if self.depth is None else float(self.depth),
            "dw_ratio": np.nan if self.depth_width_ratio is None else float(self.depth_width_ratio),
            "elongation": (
                self.object.axis_major_length / self.object.axis_minor_length
                if self.object.minor_axis_length > 0 else 0.0
            ),
            "eccentricity": self.object.eccentricity,
        }

class PostProcessor:
    """Filters merged predictions with the veto classifier. Settings come from config.DeployConfig.

    model: trained Vetoer.
    norm_stats: normalisation stats from the veto checkpoint.
    dem_dir: folder for the temporary reprojected DEM. Defaults to a new temp/<uuid>/DEM.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        norm_stats: dict[str, Any] | None = None,
        cfg: config.DeployConfig | None = None,
        dem_dir: str | Path | None = None) -> None:
        """Initialize veto inference and its DEM data source.

        Args:
            model: Trained veto classifier.
            norm_stats: Normalization statistics saved with the classifier.
            cfg: Deployment settings; defaults to the active configuration.
            dem_dir: Optional directory for temporary reprojected DEM data.
        """

        cfg = cfg or config.get()
        self.cfg = cfg

        # veto model setup
        self.device = cfg.device
        self.model = model.to(self.device)
        self.model.eval()
        self.norm_stats = norm_stats

        # data origins
        self.dem_path = cfg.dem_path
        self.dem_source = WindowedDataSource.from_tiff_utm(self.dem_path, type="DEM", resolution=cfg.native_res, dem_dir=dem_dir)

        # hyperparameters
        self.context_tile_size = cfg.veto_context_tile_size
        self.batch_size = cfg.veto_batch_size
        self.veto_threshold = cfg.veto_threshold
        self.object_fraction = cfg.veto_object_fraction
        self.context_scale = cfg.context_scale
        self.min_context_width_m = cfg.min_context_width_m
        self.max_context_width_m = cfg.max_context_width_m

    @staticmethod
    def _object_mask_for_bounds(
        obj: Any,
        source_transform: Any,
        bounds: tuple[float, float, float, float],
        output_size: int) -> np.ndarray:
        """Rasterise an object's pixels onto a grid covering the requested bounds."""

        output_transform = from_bounds(*bounds, output_size, output_size)

        source_rows = (
            obj.coords[:, 0].astype(np.float64)
            + 0.5
        )

        source_cols = (
            obj.coords[:, 1].astype(np.float64)
            + 0.5
        )

        # raster indices to map coordinates
        xs, ys = source_transform * (source_cols,source_rows)

        # map coordinares to output raster indices
        output_cols, output_rows = (~output_transform) * (xs, ys)

        # need int indices
        output_rows = np.floor(output_rows).astype(np.int64)
        output_cols = np.floor(output_cols).astype(np.int64)

        # is object in output bounds?
        valid = (
            (output_rows >= 0)
            & (output_rows < output_size)
            & (output_cols >= 0)
            & (output_cols < output_size)
        )

        # build empty mask array
        mask = np.zeros((output_size, output_size),dtype=np.uint8)

        # where object is, stamp with 1
        mask[output_rows[valid], output_cols[valid]] = 1

        return mask

    def _make_tile(
        self, obj: Any, transform: Any, crs: Any) -> dict[str, Any] | None:
        """Create normalized candidate and context inputs for veto scoring."""

        row_c, col_c = obj.centroid
        cx, cy = transform * (col_c, row_c)

        # Candidate diameter in metres.
        prediction_pixel_res = abs(float(transform.a))
        min_row, min_col, max_row, max_col = obj.bbox
        diameter_m = float(max(obj.equivalent_diameter_area, max_row - min_row, max_col - min_col) * prediction_pixel_res)

        # Match VetoDatasetMaker.
        context_width_m = float(np.clip(
            self.context_scale * diameter_m,
            self.min_context_width_m,
            self.max_context_width_m,
        ))

        candidate_width_m = 2.0 * diameter_m

        def square_bounds(
            cx: float, cy: float, width: float) -> tuple[float, float, float, float]:
            """Create square bounds centered at a point."""
            half = width / 2.0
            return (
                cx - half,
                cy - half,
                cx + half,
                cy + half,
            )

        context_bounds = square_bounds(cx, cy, context_width_m)
        candidate_bounds = square_bounds(cx, cy, candidate_width_m)

        # Read DEM crops.
        context = self.dem_source.reproject_to_shape(
            target_crs=crs,
            tile_bounds=context_bounds,
            out_width=self.context_tile_size,
            out_height=self.context_tile_size,
            resampling=Resampling.bilinear,
        )

        candidate_dem = self.dem_source.reproject_to_shape(
            target_crs=crs,
            tile_bounds=candidate_bounds,
            out_width=self.context_tile_size,
            out_height=self.context_tile_size,
            resampling=Resampling.bilinear,
        )

        if context is None or candidate_dem is None:
            return None

        context = np.asarray(context)
        candidate_dem = np.asarray(candidate_dem)

        if not np.isfinite(context).any() or not np.isfinite(candidate_dem).any():
            return None

        # Rasterise candidate into both crops.
        context_mask = self._object_mask_for_bounds(
            obj=obj,
            source_transform=transform,
            bounds=context_bounds,
            output_size=self.context_tile_size,
        )

        candidate_mask = self._object_mask_for_bounds(
            obj=obj,
            source_transform=transform,
            bounds=candidate_bounds,
            output_size=self.context_tile_size,
        )

        # Shared feature construction with VetoDatasetMaker.
        data = build_veto_data(
            context=context,
            context_mask=context_mask,
            context_width_m=context_width_m,
            candidate_diameter_m=diameter_m,
            candidate=candidate_dem,
            candidate_mask=candidate_mask,
        )

        if data is None:
            return None

        # Four-band DEM representations.
        image = self._normalise(data["context_image"])
        candidate_image = self._normalise(data["candidate_image"])

        # Match VetoDataset scalar preprocessing.
        scalar_features = self._prepare_scalars(
            data["scalar_features"]
        )

        # Original candidate metadata.
        candidate = Object(obj)

        # Scalar index 4 = depth_half_width_ratio.
        candidate.depth_width_ratio = float(
            data["scalar_features"][4]
        )
        candidate.depth = (
            candidate.depth_width_ratio * diameter_m / 2.0
        )

        return {
            "context": np.ascontiguousarray(image, dtype=np.float32),
            "candidate": np.ascontiguousarray(
                candidate_image, dtype=np.float32
            ),
            "candidate_mask": np.ascontiguousarray(
                data["candidate_mask"], dtype=np.float32
            ),
            "scalar_features": np.ascontiguousarray(
                scalar_features, dtype=np.float32
            ),
            "obj": candidate,
            "context_bounds": context_bounds,
            "crop_width_m": diameter_m,
            "context_width_m": context_width_m,
            "diameter_m": diameter_m,
        }


    
    def _prepare_scalars(self, scalars: np.ndarray) -> np.ndarray:
        """Normalize scalar features using the checkpoint statistics."""
        prepared = []

        for name, value in zip(VETO_SCALAR_NAMES, scalars):
            if np.isfinite(value):
                median = self.norm_stats[name]["median"]
                iqr = self.norm_stats[name]["iqr"]

                if iqr > 0:
                    value = (value - median) / iqr
                else:
                    value = 0.0
            else:
                value = 0.0

            prepared.append(value)

        return np.asarray(prepared, dtype=np.float32)


    def _normalise(self, image: np.ndarray) -> np.ndarray:
        """Normalize and clip DEM-derived image bands."""
        band_indices = [VETO_BAND_INDEX[b] for b in _BANDS_TO_LOAD]

        # Exactly the same outlier handling as VetoDataset.
        image = handle_outliers(
            image,
            VETO_BAND_INDEX,
            band_indices,
        )

        dem = image[VETO_BAND_INDEX["DEM"]]

        valid = np.isfinite(dem)
        if not valid.any():
            raise ValueError("DEM contains no finite pixels")

        dem_median = np.median(dem[valid])
        dem_rel = np.where(valid, dem, dem_median) - dem_median

        slope = image[VETO_BAND_INDEX["SLOPE"]]
        rr = image[VETO_BAND_INDEX["RR"]]
        laplace = image[VETO_BAND_INDEX["LAPLACE"]]

        # Identical slope transformation to training.
        slope = np.power(np.maximum(slope, 0), 0.25)

        for band in _BANDS_TO_LOAD:
            median = self.norm_stats[band]["median"]
            iqr = self.norm_stats[band]["iqr"]

            if band == "DEM":
                dem_rel = dem_rel / iqr
            elif band == "SLOPE":
                slope = (slope - median) / iqr
            elif band == "RR":
                rr = (rr - median) / iqr
            elif band == "LAPLACE":
                laplace = (laplace - median) / iqr

        out = np.stack(
            [dem_rel, slope, rr, laplace],
            axis=0,
        )

        return np.clip(out, -20, 20).astype(np.float32)


    @staticmethod
    def _apply_lut(
        lut: np.ndarray, labeled: np.ndarray, rows: int = 2048) -> np.ndarray:
        """Apply a label lookup table in row strips to bound memory use."""
        # lookup in strips so the int64 index copy never covers the whole raster
        out = np.empty(labeled.shape, dtype=lut.dtype)
        for i in range(0, labeled.shape[0], rows):
            out[i:i + rows] = lut[labeled[i:i + rows]]
        return out

    def predict(self, results: dict[str, Any]) -> dict[str, Any]:
        """Filter predicted objects with the veto model.

        Objects that cannot be assessed are retained.

        Args:
            results: Prediction labels, transform, and coordinate reference system.

        Returns:
            Results with rejected labels removed and per-object features attached.
        """

        labeled = results["predictions"]
        transform = results["transform"]
        crs = results["crs"]

        # gets region properties (i.e. area, centroid, bbox)
        # cache=False so coords aren't held for every object
        objects = regionprops(labeled, cache=False)

        rejected_ids = []
        features = {}

        # init tracking ints and lists for each batch 
        accepted = 0
        rejected = 0
        skipped = 0
        predicted = 0

        batch_context = []
        batch_candidate = []
        batch_scalars = []
        batch_objs = []
        batch_masks = []

        progress = tqdm(
            total=len(objects),
            desc="Vetoing predictions",
            unit="obj",
            dynamic_ncols=True)

        def flush_batch() -> None:
            """Score the pending candidate batch and update rejection counts."""
            nonlocal accepted
            nonlocal rejected
            nonlocal predicted

            # handles possible empty final batch
            if not batch_objs:
                return

            context_tensor = torch.from_numpy(
                np.stack(batch_context, axis=0)
            ).to(self.device, dtype=torch.float32)

            candidate_tensor = torch.from_numpy(
                np.stack(batch_candidate, axis=0)
            ).to(self.device, dtype=torch.float32)

            mask_tensor = torch.from_numpy(
                np.stack(batch_masks, axis=0)
            ).to(self.device, dtype=torch.float32)

            scalar_tensor = torch.from_numpy(
                np.stack(batch_scalars, axis=0)
            ).to(self.device, dtype=torch.float32)

            with torch.inference_mode():
                logits, _ = self.model(
                    candidate_tensor,
                    mask_tensor,
                    context_tensor,
                    scalar_tensor,
                )

                probabilities = torch.sigmoid(logits.view(-1)).cpu().numpy()

            for obj, probability in zip(batch_objs, probabilities):
                features[obj.label] = obj.as_dict()

                if probability >= self.veto_threshold:
                    accepted += 1
                else:
                    rejected_ids.append(obj.label)
                    rejected += 1

                predicted += 1

            # empty batch lists
            batch_context.clear()
            batch_candidate.clear()
            batch_scalars.clear()
            batch_objs.clear()
            batch_masks.clear()

        # make batches and send to model
        for obj in objects:
            tile = self._make_tile(obj=obj, transform=transform, crs=crs)

            # if cant build tile, just accept
            if tile is None:
                skipped += 1
                accepted += 1

                features[obj.label] = Object(obj).as_dict()

                # update progress
                progress.update(1)
                progress.set_postfix(
                    predicted=predicted,
                    accepted=accepted,
                    rejected=rejected,
                    skipped=skipped)

                continue

            # if can build, add to batch lists
            batch_context.append(tile["context"])
            batch_candidate.append(tile["candidate"])
            batch_scalars.append(tile["scalar_features"])
            batch_objs.append(tile['obj'])
            batch_masks.append(tile["candidate_mask"])

            # when batch lists are full (i.e. at batch_size, send to model and predict)
            if len(batch_objs) >= self.batch_size:
                flush_batch()

                progress.set_postfix(
                    predicted=predicted,
                    accepted=accepted,
                    rejected=rejected,
                    skipped=skipped)

            progress.update(1)

        # Process the final partial batch.
        flush_batch()

        if self.dem_source.temp_path is not None and os.path.exists(self.dem_source.temp_path):
            os.remove(self.dem_source.temp_path)

        progress.set_postfix(
            predicted=predicted,
            accepted=accepted,
            rejected=rejected,
            skipped=skipped)

        progress.close()

        print(
            f"{accepted} objects retained, "
            f"{rejected} objects rejected, "
            f"{skipped} objects could not be assessed.")

        # done with the objects, free them before the big allocations
        del objects
        gc.collect()

        rejected_ids = np.asarray(rejected_ids, dtype=np.int64)

        # look up table (lut) to map old labels to new labels, with rejected objects mapped to 0
        lut = np.arange(labeled.max() + 1, dtype=np.int32)
        lut[rejected_ids] = 0

        out = {"predictions": self._apply_lut(lut, labeled), "transform": transform, "crs": crs, "features": features}

        return out
