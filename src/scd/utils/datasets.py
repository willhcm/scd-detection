"""Splits, sampling and normalisation stats for detector and veto training."""

from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import center_of_mass, label
from shapely.geometry import Point
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, WeightedRandomSampler
import h5py

from scd.utils.features import VETO_BAND_INDEX, VETO_SCALAR_NAMES, estimate_normalization_stats
from scd.utils.training import collate_fn
from scd.modelling.veto import VetoDataset
from scd.modelling.maskrcnn import MaskRCNNDataset


def label_objects(
    labels: np.ndarray, centres: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
    """Split a label raster into connected positive blobs.

    Returns the pixel area of each blob and, unless ``centres`` is False,
    their centres of mass as an (n, 2) array of (row, col).

    Args:
        labels: Raster containing positive object labels.
        centres: Whether to calculate each object's centre of mass.

    Returns:
        Object areas and optional row/column centres.
    """

    if labels.ndim == 0 and labels.item() is None:  # background tile
        labels = np.zeros((2, 2), dtype=np.uint8)

    mask = np.squeeze(labels) > 0
    blobs, n = label(mask)
    if n == 0:
        return np.zeros(0, dtype=int), np.zeros((0, 2))

    areas = np.bincount(blobs.ravel())[1:]
    if not centres:
        return areas, None
    return areas, np.array(center_of_mass(mask, blobs, range(1, n + 1)))


class DatasetWrapper:
    """Builds detector splits, loaders and normalisation stats from .npz tiles.

    Stats come from the training tiles only. Only the training set is augmented.
    """

    def __init__(self, root_dir: str | Path, seed: int = 42) -> None:
        """Initialize dataset paths and split state."""
        self.root_dir = Path(root_dir)
        self.seed = seed
        self.all_paths = []
        self.train_paths = []
        self.val_paths = []
        self.test_paths = []
        self.normalization_stats = {} 

    def get_loaders(
        self,
        folded_out_region: str | None,
        batch_size: int,
        random_train: bool = False,
        test_size: float = 0.2,
        num_workers: int = 12,
        pin_memory: bool = False) -> tuple[DataLoader, DataLoader]:
        """Build the training and validation loaders.

        Args:
            folded_out_region: Region used for validation, or excluded in random mode.
            batch_size: Number of tiles per batch.
            random_train: Whether to split the remaining tiles randomly.
            test_size: Validation fraction used by the random split.
            num_workers: Number of data-loader worker processes.
            pin_memory: Whether to pin batches for accelerator transfer.

        Returns:
            Training and validation data loaders.
        """

        if num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if random_train and not 0.05 <= test_size <= 0.5:
            raise ValueError("test_size must be between 0.05 and 0.5.")

        if random_train:
            train_set, val_set = self.generate_random_split(test_size=test_size, exclude_region=folded_out_region)
        else:
            train_set, val_set = self.generate_dataset(folded_out_region)

        sampler = self._diameter_weighted_sampler(train_set.paths, alpha=0.4)

        loader_args = dict(
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0)
        
        train_loader = DataLoader(train_set, sampler=sampler, **loader_args)
        val_loader = DataLoader(val_set, shuffle=False, **loader_args)
        return train_loader, val_loader

    def generate_random_split(
        self, test_size: float = 0.2, exclude_region: str | None = None) -> tuple[MaskRCNNDataset, MaskRCNNDataset]:
        """Create a random training/validation split.

        Args:
            test_size: Fraction of tiles reserved for validation.
            exclude_region: Optional region excluded from both splits.

        Returns:
            Training and validation datasets.
        """
        paths = sorted(self.root_dir.glob("*.npz"))

        if exclude_region:
            paths = [p for p in paths if self._tile_meta(p)["region"] != exclude_region]
            print(f"Excluding region {exclude_region} from dataset. {len(paths)} tiles remaining.")

        self.all_paths = paths
        train_paths, val_paths = train_test_split(paths, test_size=test_size, random_state=self.seed)
        return self._prepare(train_paths, val_paths)

    def generate_dataset(
        self, folded_out_region: str | None) -> tuple[MaskRCNNDataset, MaskRCNNDataset]:
        """Split tiles by region for training and validation.

        Args:
            folded_out_region: Region used for validation.

        Returns:
            Training and validation datasets.
        """
        paths = sorted(self.root_dir.glob("*.npz"))
        self.all_paths = paths

        train_paths = [p for p in paths if self._tile_meta(p)["region"] != folded_out_region]
        val_paths = [p for p in paths if self._tile_meta(p)["region"] == folded_out_region]

        print(f"Training on {len(train_paths)} tiles from regions other than {folded_out_region}.")
        print(f"Validating on {len(val_paths)} tiles from region {folded_out_region}.")
        return self._prepare(train_paths, val_paths)
    
    def _prepare(
        self, train_paths: list[Path], val_paths: list[Path]) -> tuple[MaskRCNNDataset, MaskRCNNDataset]:
        """Create normalized training and validation datasets."""
        self.train_paths, self.val_paths = train_paths, val_paths
        self.test_paths = val_paths

        self.normalization_stats = estimate_normalization_stats(self.train_paths)
        return (
            MaskRCNNDataset(self.train_paths, self.normalization_stats, augment=True),
            MaskRCNNDataset(self.val_paths, self.normalization_stats, augment=False),
        )

    def _diameter_weighted_sampler(
        self, paths: list[Path], alpha: float = 0.5, neg_frac: float = 0.7) -> WeightedRandomSampler:
        """Sample tiles by the inverse frequency of their largest object's diameter.

        alpha: strength of the balancing, 0 for none.
        neg_frac: fraction of samples that are negative tiles.
        """
        max_d = np.zeros(len(paths))
        for i, path in enumerate(paths):
            with np.load(path, allow_pickle=True) as tile:
                labels, res = tile["labels"], tile["res"].item()
            areas, _ = label_objects(labels, centres=False)
            if len(areas):
                max_d[i] = np.sqrt(areas.max()) * res

        pos = max_d > 0
        edges = np.logspace(np.log10(max_d[pos].min()), np.log10(max_d[pos].max()), 20)
        b = np.digitize(max_d[pos], edges)
        counts = np.bincount(b)

        w = np.zeros(len(paths))
        wp = (1.0 / counts[b]) ** alpha
        wp = np.minimum(wp, np.percentile(wp, 99))
        w[pos] = wp * (1 - neg_frac) / wp.sum()
        w[~pos] = neg_frac / (~pos).sum()

        return WeightedRandomSampler(w, num_samples=len(paths), replacement=True)

    @staticmethod
    def _tile_meta(path: str | Path) -> dict[str, Any]:
        """Read metadata fields from one detector-tile archive."""
        with np.load(path, allow_pickle=True) as tile:
            return {key: tile[key].item() for key in ("res", "region", "positive")}

    def get_depression_centres(
        self, tile: np.lib.npyio.NpzFile) -> list[tuple[float, float]]:
        """Return positive-blob centres in the tile's coordinate system.

        Args:
            tile: Loaded tile archive containing labels and bounds.

        Returns:
            Centre coordinates in x/y order.
        """
        labels = np.squeeze(tile["labels"])
        minx, miny, maxx, maxy = tile["bounds"]
        h, w = labels.shape

        _, centres = label_objects(labels)
        xres = (maxx - minx) / w
        yres = (maxy - miny) / h
        return [(minx + (c + 0.5) * xres, maxy - (r + 0.5) * yres) for r, c in centres]

    def create_hdf5_dataset(self, output_path: str | Path) -> None:
        """Write all tile arrays to an HDF5 dataset.

        Args:
            output_path: Destination HDF5 path.

        Returns:
            None.
        """
        paths = sorted(self.root_dir.glob("*.npz"))

        for path in paths:
            with np.load(path, allow_pickle=True) as tile:
                if tile["labels"].ndim:
                    blank = np.zeros_like(tile["labels"])
                    break

        with h5py.File(output_path, "w") as f:
            for i, path in enumerate(paths):
                with np.load(path, allow_pickle=True) as tile:
                    for key in tile.files:
                        value = tile[key]
                        if key == "labels" and not value.ndim:
                            value = blank

                        dtype = value.dtype
                        if dtype.kind in "OU":
                            value = str(value.item())
                            dtype = h5py.string_dtype()

                        shape = np.shape(value)
                        if key not in f:
                            f.create_dataset(key, (len(paths), *shape), dtype,
                                             chunks=(1, *shape), compression="lzf")
                        f[key][i] = value

    def create_shapefile(self, output_path: str | Path) -> None:
        """Export depression centres from positive tiles for GIS inspection.

        Args:
            output_path: Destination shapefile path.

        Returns:
            None.
        """
        frames = []
        for path in self.all_paths:
            with np.load(path, allow_pickle=True) as tile:
                if not tile["positive"]:
                    continue
                bounds = tile["bounds"]
                crs = tile["crs"].item()
                region = tile["region"].item()
                centres = self.get_depression_centres(tile)

            if not centres:
                continue

            gdf = gpd.GeoDataFrame(
                {
                    "region": region,
                    "crs": str(crs),
                    "minx": bounds[0],
                    "miny": bounds[1],
                    "maxx": bounds[2],
                    "maxy": bounds[3],
                    "path": str(path),
                },
                index=range(len(centres)),
                geometry=[Point(c) for c in centres],
                crs=crs,
            )
            frames.append(gdf.to_crs("EPSG:4326"))

        if not frames:
            raise ValueError("No positive tiles found; generate a dataset split first.")

        out = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs="EPSG:4326")
        out.to_file(output_path, driver="ESRI Shapefile")

class VetoDatasetWrapper():
    """Builds veto splits, loaders and normalisation stats from candidate .npz files."""

    def __init__(self, root: str | Path) -> None:
        """Initialize the veto-candidate dataset wrapper.

        Args:
            root: Directory containing candidate archives.
        """
        self.root = Path(root)
        self.seed = 42
        self.normalization_stats = {}

    def get_loaders(
        self,
        random_train: bool = True,
        folded_out_region: str | None = None,
        batch_size: int = 16,
        num_workers: int = 12) -> tuple[DataLoader, DataLoader]:
        """Build training and validation loaders for veto candidates.

        Args:
            random_train: Whether to use a random 80/20 split.
            folded_out_region: Region held out when using a regional split.
            batch_size: Number of candidates per batch.
            num_workers: Number of data-loader worker processes.

        Returns:
            Training and validation data loaders.
        """
        
        all_paths = list(self.root.glob('*.npz'))

        if random_train:
            self.train_paths, self.val_paths = train_test_split(all_paths, test_size=0.2, random_state=self.seed)
        elif not random_train and folded_out_region is not None:
            self.train_paths = []
            self.val_paths = []

            for p in all_paths:
                if self._get_region(p) != folded_out_region:
                    self.train_paths.append(p)
                else:
                    self.val_paths.append(p)
        else:
            raise ValueError("Either random_train must be True or folded_out_region must be specified.")

        print(f"Train paths: {len(self.train_paths)}, Val paths: {len(self.val_paths)}", flush=True)
        print('Estimating normalization stats...', flush=True)
        self.normalization_stats = self._estimate_normalisation_stats()

        train_set, val_set = VetoDataset(self.train_paths, self.normalization_stats, augment=True), VetoDataset(self.val_paths, self.normalization_stats, augment=False)


        loader_args = dict(batch_size=batch_size, num_workers=num_workers, prefetch_factor=2 if num_workers > 0 else None,
                           persistent_workers=num_workers > 0, pin_memory=True)
        train_loader = DataLoader(train_set, shuffle=True, **loader_args)
        val_loader = DataLoader(val_set, shuffle=False, **loader_args)
        return train_loader, val_loader

    def _get_region(self, path: str | Path) -> str:
        """Read a candidate's region."""
        with np.load(path, allow_pickle=True) as tile:
            return tile["region"].item()

    def create_hdf5_dataset(self, output_path: str | Path) -> None:
        """Write candidate arrays from all archives into HDF5.

        Args:
            output_path: Destination HDF5 path.

        Returns:
            None.
        """
        paths = sorted(self.root.glob("*.npz"))

        with h5py.File(output_path, "w") as f:
            for i, path in enumerate(paths):
                with np.load(path, allow_pickle=True) as sample:
                    for key in sample.files:
                        value = sample[key]
                        dtype = value.dtype
                        if dtype.kind in "OU":
                            value = str(value.item())
                            dtype = h5py.string_dtype()

                        shape = np.shape(value)
                        if key not in f:
                            f.create_dataset(key, (len(paths), *shape), dtype,
                                             chunks=(1, *shape), compression="lzf")
                        f[key][i] = value

    def _estimate_normalisation_stats(
        self, n_samples_per_tile: int = 5000, seed: int = 42) -> dict[str, Any]:
        """Median and IQR of each band and scalar from the training candidates, plus the list of regions."""

        channels = ['DEM', 'SLOPE', 'RR', 'LAPLACE']
        scalar_names = list(VETO_SCALAR_NAMES)
        channels.extend(scalar_names)

        rng = np.random.default_rng(seed)

        # instantiate samples dictionary with name of channel type and empty list, which will be populated by randomly samples values as a flat array.
        samples = {name: [] for name in channels}
        regions = set()

        def get_dem_data(
            s: np.lib.npyio.NpzFile, branch: str) -> dict[str, np.ndarray]:
            """Select DEM-derived bands from one archive branch."""
            return {'DEM': s[branch][VETO_BAND_INDEX['DEM']], 'SLOPE': s[branch][VETO_BAND_INDEX['SLOPE']], 'RR': s[branch][VETO_BAND_INDEX['RR']], 'LAPLACE': s[branch][VETO_BAND_INDEX['LAPLACE']]}

        def get_dem_stats(s: np.lib.npyio.NpzFile, branch: str) -> None:
            """Collect valid image and scalar samples from one crop."""
            img_data = get_dem_data(s, branch)
            scalar_data = s['scalar_features']
            scalars = {name: scalar_data[i] for i, name in enumerate(scalar_names)}

            region = str(s['region'])
            regions.add(region)

            # validity check 
            img = np.stack(list(img_data.values()), axis=0) # to check validity it must be an np array of [channels, height, width]
            valid = np.isfinite(img).all(axis=0).ravel()
            idx = np.flatnonzero(valid)

            chosen = rng.choice(idx, size=min(n_samples_per_tile, len(idx)), replace=False)
        
            for name, data in img_data.items():
                vals = data.ravel()[chosen]
                # collect data on relative DEM.
                if name == 'DEM':
                    tile_median = np.median(img_data['DEM'].ravel()[valid])
                    vals = vals - tile_median
                if name == 'SLOPE':
                    vals = np.power(np.maximum(vals, 0), 0.25) # fourth root of slope values

                samples[name].append(vals)
            for name, value in scalars.items():
                if np.isfinite(value):
                    samples[name].append(value)

        for p in self.train_paths:
            with np.load(p, allow_pickle=True) as sample:

                get_dem_stats(sample, 'context')
                get_dem_stats(sample, 'candidate')

        # calculate stats from sampled values.
        stats = {}

        for channel_name, channel_samples in samples.items():

            if not channel_samples:
                raise RuntimeError(
                    f"No valid samples found for {channel_name}")

            if channel_name in scalar_names:
                values = np.array(channel_samples) # these are already flat
            else:
                values = np.concatenate(channel_samples)
                lower_bound, upper_bound = np.percentile(values, [1, 99])
                values = np.clip(values, lower_bound, upper_bound)

            median = np.median(values)
            q25, q75 = np.percentile(values, [25, 75])
            iqr = q75 - q25

            if iqr == 0:
                raise RuntimeError(
                    f"IQR is zero for {channel_name}")

            stats[channel_name] = {
                "median": float(median),
                "iqr": float(iqr),
                "n_samples": int(len(values))}

        self.normalization_stats = stats
        self.normalization_stats['regions'] = sorted(regions)

        return stats