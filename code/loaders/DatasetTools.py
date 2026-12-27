"""Dataset preparation shared by detector and veto training.

The detector pipeline starts with tiled ``.npz`` files. :class:`DatasetWrapper`
creates train/validation splits, estimates training-only normalization
statistics, and hands both to ``MaskRCNNDataset``. The veto pipeline performs
the analogous preparation with :class:`VetoDataset` for candidate samples
generated from detector predictions. The resulting loaders are consumed by
``Trainer`` and ``VetoTrainer`` respectively.
"""
import sys
from pathlib import Path
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import center_of_mass, label
from shapely.geometry import Point
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, WeightedRandomSampler

CODE_DIR = Path("../../code").resolve()
sys.path.insert(0, str(CODE_DIR))

from helpers.DEMFeatures import estimate_normalization_stats
from helpers.MaskRCNNFunctions import collate_fn
from helpers.VetoHelpers import VETO_BAND_INDEX, VETO_SCALAR_NAMES
from modelling.MaskRCNN import MaskRCNNDataset
from modelling.Veto import VetoDataset


def label_objects(labels, centres=True):
    """Split a label raster into connected positive blobs.

    Returns the pixel area of each blob and, unless ``centres`` is False,
    their centres of mass as an (n, 2) array of (row, col).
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
    """Prepare detector tiles, splits, sampling, and normalization.

    The wrapper keeps the split and preprocessing contract in one place:
    training datasets are augmented, validation datasets are not, and both
    use statistics estimated only from the training paths. ``Trainer`` stores
    :attr:`normalization_stats` in its checkpoint for inference.

    Distributions are reported at two levels: tiles (``report_distribution``,
    ``plot_distribution``, training split only) and individual positive
    objects, i.e. connected blobs in a tile's label mask
    (``report_object_distribution``, ``plot_object_distribution``, both splits).
    """

    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)
        self.all_paths = []
        self.train_paths = []
        self.val_paths = []
        self.test_paths = []
        self.normalization_stats = {}
        self._reset_stats()

    def get_loaders(
        self,
        folded_out_region,
        batch_size,
        random_train=False,
        test_size=0.2,
        num_workers=0,
        pin_memory=False):

        """Build the detector train and validation loaders.

        This is the main handoff to ``Trainer``. It selects a geographic
        holdout or random split, applies a diameter-aware sampler to the
        training dataset, and uses the shared Mask R-CNN collator for
        variable-length instance targets. ``num_workers`` controls parallel
        sample loading, and ``pin_memory`` enables faster host-to-device copies.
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

    def generate_random_split(self, test_size=0.2, exclude_region=None):
        """Create a reproducible random split and normalized datasets.

        Normalization is learned after splitting and therefore excludes
        validation tiles. The returned training dataset enables augmentation;
        validation does not.
        """
        paths = sorted(self.root_dir.glob("*.npz"))

        if exclude_region:
            paths = [p for p in paths if self._tile_meta(p)["region"] != exclude_region]
            print(f"Excluding region {exclude_region} from dataset. {len(paths)} tiles remaining.")

        self.all_paths = paths
        train_paths, val_paths = train_test_split(paths, test_size=test_size, random_state=42)
        np.savez(CODE_DIR / "train_paths.npz", train_paths)
        np.savez(CODE_DIR / "val_paths.npz", val_paths)
        return self._prepare(train_paths, val_paths)

    def generate_dataset(self, test_region=None):
        """Create a geographic holdout or default random detector split.

        When ``test_region`` is provided, all tiles from that region become
        validation data. Otherwise files are split 80/20 using a fixed seed.
        Both paths estimate normalization from training tiles before
        constructing ``MaskRCNNDataset`` instances.
        """
        if test_region is None:
            return self.generate_random_split()

        train_paths, val_paths = [], []
        for path in sorted(self.root_dir.glob("*.npz")):
            if self._tile_meta(path)["region"] == test_region:
                val_paths.append(path)
            else:
                train_paths.append(path)

        self.all_paths = train_paths + val_paths
        return self._prepare(train_paths, val_paths)

    def _prepare(self, train_paths, val_paths):
        self.train_paths, self.val_paths = train_paths, val_paths
        self.test_paths = val_paths

        self._analyze_dataset()
        self.normalization_stats = estimate_normalization_stats(self.train_paths)
        return (
            MaskRCNNDataset(self.train_paths, self.normalization_stats, augment=True),
            MaskRCNNDataset(self.val_paths, self.normalization_stats, augment=False),
        )

    # tile level stats

    def plot_distribution(self):
        """Plot resolution, geography, and positive/negative distributions."""
        fig, axs = plt.subplots(1, 3, figsize=(25, 10))

        bin_width = 2.5
        self.resolution_bins = self._bin_resolution_counts(0, 32.5, bin_width)
        for lower, counts in self.resolution_bins.items():
            pos, neg = counts["positive"], counts["negative"]
            if not pos + neg:
                continue
            mid = lower + bin_width / 2
            axs[0].bar(mid, pos, color="green", width=bin_width)
            axs[0].bar(mid, neg, bottom=pos, color="red", width=bin_width)
            axs[0].text(mid, pos + neg / 2, f"{pos / (pos + neg):.2f}", ha="center", va="center")
        axs[0].set_title("Resolution Distribution")
        axs[0].set_xlabel("Resolution (m)")
        axs[0].set_ylabel("Count")

        for region in self.train_geography_distribution:
            counts = self.geography_positives_distribution.get(region, {})
            pos, neg = counts.get("positive", 0), counts.get("negative", 0)
            axs[1].bar(region, pos, color="green")
            axs[1].bar(region, neg, bottom=pos, color="red")
        axs[1].set_title("Geography Distribution")
        axs[1].set_xlabel("Geography")
        axs[1].set_ylabel("Count")

        axs[2].bar(self.train_positives_distribution.keys(), self.train_positives_distribution.values())
        axs[2].set_title("Positives Distribution")
        axs[2].set_xlabel("Positive/Negative")
        axs[2].set_ylabel("Count")

        plt.show()

    def report_distribution(self):
        """Print split distributions and negative-sampling requirements."""
        if not hasattr(self, "resolution_bins"):
            self.get_required_negative_counts(
                (0, np.nextafter(max(self.resolutions_positive_distribution), np.inf)),
                ratio_tolerance=0,
            )

        print("Region Distribution:")
        print(self._breakdown_frame(
            "Region", self.train_geography_distribution, self.geography_positives_distribution))

        print("Resolution Distribution:")
        print(self._breakdown_frame(
            "Resolution", self.train_resolution_distribution, self.resolutions_positive_distribution))

        target = 0.3
        print(f"Target positive/negative ratio: {target:.2f}")
        for res, counts in self.resolution_bins.items():
            missing = (1 - target) / target * counts["positive"] - counts["negative"]
            print(f"resolution {res} needs {missing:.0f} more negative tiles to reach target ratio of {target:.2f}")

    @staticmethod
    def _breakdown_frame(name, distribution, positives):
        keys = list(distribution)
        return pd.DataFrame({
            name: keys,
            "Count": [distribution[k] for k in keys],
            "Positive": [positives.get(k, {}).get("positive", 0) for k in keys],
            "Negative": [positives.get(k, {}).get("negative", 0) for k in keys],
        })

    def get_required_negative_counts(
        self,
        resolution_range,
        target_positive_ratio=0.30,
        ratio_tolerance=0.05,
        bin_width=2.5,
    ):
        """Return missing-negative counts for each resolution bin in a range.

        Bins use the fixed-width boundaries used by the distribution plot. A
        bin is considered balanced when its positive fraction is within
        ``ratio_tolerance`` of the target.

        The method reads distributions populated by a split method, stores
        the computed bins for the reporting helpers, and does not alter the
        underlying tile split.
        """
        if not 0 < target_positive_ratio < 1:
            raise ValueError("target_positive_ratio must be between 0 and 1.")
        if ratio_tolerance < 0:
            raise ValueError("ratio_tolerance must be non-negative.")
        if bin_width <= 0:
            raise ValueError("bin_width must be positive.")
        if not self.resolutions_positive_distribution:
            raise RuntimeError(
                "Dataset distributions are unavailable; generate a dataset split first."
            )

        if len(resolution_range) != 2:
            raise ValueError("resolution_range must contain (minimum, maximum).")
        minimum, maximum = map(float, resolution_range)
        if minimum > maximum:
            raise ValueError("resolution_range minimum must not exceed its maximum.")

        bins = self._bin_resolution_counts(minimum, maximum, bin_width)

        required = {}
        for lower, counts in bins.items():
            positive = counts["positive"]
            total = positive + counts["negative"]
            positive_ratio = positive / total if total else 0.0
            if total and positive_ratio > target_positive_ratio + ratio_tolerance:
                target_negative_count = (1 - target_positive_ratio) / target_positive_ratio * positive
                required[lower] = max(0, int(np.ceil(target_negative_count - counts["negative"])))
            else:
                required[lower] = 0

        self.resolution_bins = bins
        return required

    def _bin_resolution_counts(self, minimum, maximum, bin_width):
        """Positive/negative tile counts per fixed-width resolution bin, keyed by lower edge."""
        max_resolution = max([maximum, *self.resolutions_positive_distribution])
        first_bin = np.floor(minimum / bin_width) * bin_width
        bin_edges = np.arange(first_bin, max_resolution + bin_width, bin_width)
        if len(bin_edges) < 2:
            bin_edges = np.array([first_bin, first_bin + bin_width])

        bins = {}
        for lower in bin_edges[:-1]:
            upper = lower + bin_width
            if upper <= minimum or lower >= maximum:
                continue
            counts = {"positive": 0, "negative": 0}
            for resolution, dist in self.resolutions_positive_distribution.items():
                if lower <= resolution < upper:
                    counts["positive"] += dist.get("positive", 0)
                    counts["negative"] += dist.get("negative", 0)
            bins[float(lower)] = counts
        return bins

    def _reset_stats(self):
        self.train_resolution_distribution = {}
        self.train_geography_distribution = {}
        self.train_positives_distribution = {"positive": 0, "negative": 0}
        self.geography_positives_distribution = {}
        self.resolutions_positive_distribution = {}
        self._scan = None

    def _analyze_dataset(self):
        """Populate tile-level distributions for the current training paths."""
        self._reset_stats()

        for path in self.train_paths:
            meta = self._tile_meta(path)
            resolution, geography = meta["res"], meta["region"]
            key = "positive" if meta["positive"] == 1 else "negative"

            self.train_resolution_distribution[resolution] = self.train_resolution_distribution.get(resolution, 0) + 1
            self.train_geography_distribution[geography] = self.train_geography_distribution.get(geography, 0) + 1
            self.train_positives_distribution[key] += 1
            self.geography_positives_distribution.setdefault(geography, {"positive": 0, "negative": 0})[key] += 1
            self.resolutions_positive_distribution.setdefault(resolution, {"positive": 0, "negative": 0})[key] += 1

        self.max_res = max(self.train_resolution_distribution)

    # object level stats
    def object_table(self):
        """One row per positive object (connected blob) in the train and val tiles.

        ``diameter_m`` is sqrt(area in px) * resolution, the same measure the
        training sampler bins on. ``row``/``col`` are the centre of mass in
        tile pixel coordinates.
        """
        return self._scan_tiles()[1].copy()

    def report_object_distribution(self, bin_width=2.5):
        """Print object counts and sizes per split, region and resolution bin."""
        tiles, objects = self._scan_tiles()
        if objects.empty:
            print("No positive objects found.")
            return

        tiles = tiles.assign(res_bin=tiles["res"] // bin_width * bin_width)
        objects = objects.assign(res_bin=objects["res"] // bin_width * bin_width)

        for name, by in (("split", ["split"]), ("region", ["split", "region"]), ("resolution bin", ["split", "res_bin"])):
            print(f"Objects by {name}:")
            print(self._object_summary(tiles, objects, by), "\n")

        print("Object diameter (m):")
        print(objects.groupby("split")["diameter_m"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).round(1))

        mismatched = tiles[tiles["positive"] != (tiles["n_objects"] > 0)]
        if len(mismatched):
            print(f"\n{len(mismatched)} tiles have a positive flag that disagrees with their label mask.")

    @staticmethod
    def _object_summary(tiles, objects, by):
        out = tiles.groupby(by).agg(
            tiles=("path", "size"),
            positive_tiles=("positive", "sum"),
            objects=("n_objects", "sum"),
        )
        out["objects_per_positive_tile"] = out["objects"] / out["positive_tiles"].replace(0, np.nan)
        out["median_diameter_m"] = objects.groupby(by)["diameter_m"].median()
        return out.round(2)

    def plot_object_distribution(self):
        """Plot object diameters, objects per region, and objects per positive tile."""
        tiles, objects = self._scan_tiles()
        if objects.empty:
            print("No positive objects found.")
            return

        fig, axs = plt.subplots(1, 3, figsize=(25, 8))

        diameters = objects["diameter_m"]
        edges = np.logspace(np.log10(diameters.min()), np.log10(diameters.max()), 30)
        for split, group in objects.groupby("split"):
            axs[0].hist(group["diameter_m"], bins=edges, alpha=0.6, density=True, label=split)
        axs[0].set_xscale("log")
        axs[0].set_title("Object Diameter")
        axs[0].set_xlabel("Diameter (m)")
        axs[0].set_ylabel("Density")
        axs[0].legend()

        objects.groupby(["region", "split"]).size().unstack(fill_value=0).plot.bar(ax=axs[1])
        axs[1].set_title("Objects per Region")
        axs[1].set_xlabel("Region")
        axs[1].set_ylabel("Count")

        positive = tiles[tiles["n_objects"] > 0]
        edges = np.arange(1, positive["n_objects"].max() + 2) - 0.5
        for split, group in positive.groupby("split"):
            axs[2].hist(group["n_objects"], bins=edges, alpha=0.6, density=True, label=split)
        axs[2].set_title("Objects per Positive Tile")
        axs[2].set_xlabel("Objects")
        axs[2].set_ylabel("Density")
        axs[2].legend()

        plt.show()

    def _scan_tiles(self):
        """Read every train/val tile once and cache a tile table and an object table."""
        if self._scan is not None:
            return self._scan

        tile_rows, object_rows = [], []
        for split, paths in (("train", self.train_paths), ("val", self.val_paths)):
            for path in paths:
                with np.load(path, allow_pickle=True) as tile:
                    labels = tile["labels"]
                    res = tile["res"].item()
                    region = tile["region"].item()
                    positive = bool(tile["positive"].item())

                areas, centres = label_objects(labels)
                tile_rows.append((split, str(path), region, res, positive, len(areas)))
                for area, (row, col) in zip(areas, centres):
                    object_rows.append((split, str(path), region, res, area, np.sqrt(area) * res, row, col))

        self._scan = (
            pd.DataFrame(tile_rows, columns=["split", "path", "region", "res", "positive", "n_objects"]),
            pd.DataFrame(object_rows, columns=["split", "path", "region", "res", "area_px", "diameter_m", "row", "col"]),
        )
        return self._scan

    # sampling and tile metadata

    def _diameter_weighted_sampler(self, paths, alpha=0.5, neg_frac=0.7):
        """Create a sampler balancing object diameter and negative tiles.

        The sampler is passed directly to the training ``DataLoader`` by
        :meth:`get_loaders`. Positive tiles are weighted by the inverse
        frequency of their diameter bin, while unlabeled tiles receive the
        configured negative mass.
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
    def _tile_meta(path):
        with np.load(path, allow_pickle=True) as tile:
            return {key: tile[key].item() for key in ("res", "region", "positive")}

    def get_depression_centres(self, tile):
        """Centres of the positive blobs in a loaded tile, in the tile's CRS."""
        labels = np.squeeze(tile["labels"])
        minx, miny, maxx, maxy = tile["bounds"]
        h, w = labels.shape

        _, centres = label_objects(labels)
        xres = (maxx - minx) / w
        yres = (maxy - miny) / h
        return [(minx + (c + 0.5) * xres, maxy - (r + 0.5) * yres) for r, c in centres]

    def create_hdf5_dataset(self, output_path):
        raise NotImplementedError("HDF5 dataset creation is not implemented yet.")

    def create_shapefile(self, output_path):
        """Export depression centres from every positive tile for inspection in a GIS."""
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
    """Prepare candidate samples for the veto-classifier training stage.

    Candidate files contain context bands, candidate masks, scalar features,
    and labels generated upstream from detector predictions. This wrapper
    creates the split and normalization metadata consumed by ``VetoDataset``
    and, in turn, ``VetoTrainer``.
    """

    def __init__(self, root):
        """Initialize the candidate-data root and statistics container."""
        self.root = Path(root)
        self.normalization_stats = {}

    def get_loaders(self, random_train=True, folded_out_region=None, batch_size=16):
        """Split candidate files and return veto train/validation loaders.

        Random splitting is used when ``random_train`` is true. Otherwise a
        geographic holdout must be supplied. Statistics are learned before
        constructing ``VetoDataset`` instances, so augmented training and
        validation samples share the training partition's normalization.
        """
        
        all_paths = list(self.root.glob('*.npz'))

        if random_train:
            self.train_paths, self.val_paths = train_test_split(all_paths, test_size=0.2, random_state=42)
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


        loader_args = dict(batch_size=batch_size, num_workers=4, prefetch_factor=4,
                           persistent_workers=True, pin_memory=True)
        train_loader = DataLoader(train_set, shuffle=True, **loader_args)
        val_loader = DataLoader(val_set, shuffle=False, **loader_args)
        return train_loader, val_loader

    def _get_region(self, path):
        """Read a candidate sample's geographic region metadata."""
        with np.load(path, allow_pickle=True) as tile:
            return tile["region"].item()

    def create_hdf5_dataset(self, output_path):
        raise NotImplementedError("HDF5 dataset creation is not implemented yet.")


        

    def _estimate_normalisation_stats(self, n_samples_per_tile=5000, seed=42):
        """Estimate robust statistics for veto image and scalar inputs.

        The sampled context, candidate DEM, and scalar values become the
        normalization metadata passed to ``VetoDataset`` and later packaged
        into ``Vetoer.pt`` by ``VetoTrainer``.
        """

        channels = ['DEM', 'SLOPE', 'RR', 'LAPLACE']
        scalar_names = list(VETO_SCALAR_NAMES)
        channels.extend(scalar_names)

        rng = np.random.default_rng(seed)

        # instantiate samples dictionary with name of channel type and empty list, which will be populated by randomly samples values as a flat array.
        samples = {name: [] for name in channels}
        regions = set()

        def get_dem_data(s, branch):
            return {'DEM': s[branch][VETO_BAND_INDEX['DEM']], 'SLOPE': s[branch][VETO_BAND_INDEX['SLOPE']], 'RR': s[branch][VETO_BAND_INDEX['RR']], 'LAPLACE': s[branch][VETO_BAND_INDEX['LAPLACE']]}

        def get_dem_stats(s, branch):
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
                    vals = np.power(np.maximum(vals, 0), 0.25) # sqrt of slope values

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