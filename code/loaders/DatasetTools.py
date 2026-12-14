"""Dataset preparation shared by detector and veto training.

The detector pipeline starts with tiled ``.npz`` files. :class:`DatasetWrapper`
creates train/validation splits, estimates training-only normalization
statistics, and hands both to ``MaskRCNNDataset``. The veto pipeline performs
the analogous preparation with :class:`VetoDataset` for candidate samples
generated from detector predictions. The resulting loaders are consumed by
``Trainer`` and ``VetoTrainer`` respectively.
"""
from os import name
from random import random
import geopandas as gpd
from shapely.geometry import Point

import numpy as np
import glob
from pathlib import Path
import pandas as pd
import sys
CODE_DIR = Path("../../code").resolve()
sys.path.insert(0, str(CODE_DIR))
from modelling.MaskRCNN import MaskRCNNDataset
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import pandas as pd
from scipy.ndimage import label, center_of_mass
from torch.utils.data import WeightedRandomSampler, DataLoader
from helpers.MaskRCNNFunctions import collate_fn
from modelling.Veto import VetoDataset
from helpers.VetoHelpers import VETO_BAND_INDEX, VETO_SCALAR_NAMES, _handle_outliers

class DatasetWrapper():
    """Prepare detector tiles, splits, sampling, and normalization.

    The wrapper keeps the split and preprocessing contract in one place:
    training datasets are augmented, validation datasets are not, and both
    use statistics estimated only from the training paths. ``Trainer`` stores
    :attr:`normalization_stats` in its checkpoint for inference.
    """

    def __init__(self, root_dir):
        """Initialize the detector tile root and split diagnostics."""
        self.root_dir = Path(root_dir)
        self.train_resolution_distribution = {}
        self.train_geography_distribution = {}
        self.train_positives_distribution = {'positive': 0, 'negative': 0}
        self.geography_positives_distribution = {}
        self.resolutions_positive_distribution = {}
        self.normalization_stats = {}

    def get_loaders(
        self,
        folded_out_region,
        batch_size,
        random_train=False,
        test_size=0.2,
        num_workers=0,
        pin_memory=False,
    ):
        """Build the detector train and validation loaders.

        This is the main handoff to ``Trainer``. It selects a geographic
        holdout or random split, applies a diameter-aware sampler to the
        training dataset, and uses the shared Mask R-CNN collator for
        variable-length instance targets. ``num_workers`` controls parallel
        sample loading, and ``pin_memory`` enables faster host-to-device copies.
        """
        if random_train:
            train_set, val_set = self.generate_random_split(test_size=test_size, exclude_region=folded_out_region)
        else:
            train_set, val_set = self.generate_dataset(folded_out_region)

        if num_workers < 0:
            raise ValueError("num_workers must be non-negative")

        sampler = self._diameter_weighted_sampler(train_set.paths, alpha=0.4)

        if 0.05 > test_size > 0.5:
            raise ValueError("test_size must be between 0.05 and 0.5.")
        
        train_loader = DataLoader(train_set,
                    num_workers=num_workers,
                    batch_size=batch_size,
                    collate_fn=collate_fn,
                    sampler=sampler,
                    pin_memory=pin_memory,
                    persistent_workers=num_workers > 0)

        val_loader = DataLoader(val_set,
                    shuffle=False,
                    num_workers=num_workers,
                    batch_size=batch_size,
                    collate_fn=collate_fn,
                    pin_memory=pin_memory,
                    persistent_workers=num_workers > 0)

        return train_loader, val_loader

    def generate_random_split(self, test_size=0.2, exclude_region=None):
        """Create a reproducible random split and normalized datasets.

        Normalization is learned after splitting and therefore excludes
        validation tiles. The returned training dataset enables augmentation;
        validation does not.
        """
        self.all_paths = list(self.root_dir.glob("*.npz"))

        if exclude_region:
            self.all_paths = [p for p in self.all_paths if np.load(p, allow_pickle=True)['region'] != exclude_region]
            print(f"Excluding region {exclude_region} from dataset. {len(self.all_paths)} tiles remaining.")

        self.train_paths, self.val_paths = train_test_split(
            self.all_paths,
            test_size=test_size,
            random_state=42)
            
        self._analyze_dataset()
        self._estimate_normalization_stats(self.train_paths)
        return MaskRCNNDataset(self.train_paths, self.normalization_stats, augment=True), MaskRCNNDataset(self.val_paths, self.normalization_stats, augment=False)


    def generate_dataset(self, test_region=None):
        """Create a geographic holdout or default random detector split.

        When ``test_region`` is provided, all tiles from that region become
        validation data. Otherwise files are split 80/20 using a fixed seed.
        Both paths estimate normalization from training tiles before
        constructing ``MaskRCNNDataset`` instances.
        """

        self.train_paths = []
        self.test_paths = []
        self.all_paths = []

        if test_region is None:
            self.all_paths = list(self.root_dir.glob("*.npz"))

            self.train_paths, self.val_paths = train_test_split(
                self.all_paths,
                test_size=0.2,
                random_state=42)


            self._analyze_dataset()
            self._estimate_normalization_stats(self.train_paths)
            return MaskRCNNDataset(self.train_paths, self.normalization_stats, augment=True), MaskRCNNDataset(self.val_paths, self.normalization_stats, augment=False)

        else:

            for path in self.root_dir.glob("*.npz"):
                tile = np.load(path, allow_pickle=True)
                if tile['region'] != test_region:
                    self.train_paths.append(path)
                else:
                    self.test_paths.append(path)
                
            self._analyze_dataset()
            self._estimate_normalization_stats(self.train_paths)


            return (
                MaskRCNNDataset(self.train_paths, self.normalization_stats, augment=True),
                MaskRCNNDataset(self.test_paths, self.normalization_stats, augment=False))
        
    def plot_distribution(self):
        """Plot resolution, geography, and positive/negative distributions."""

        # plot the distribution of resolutions and geographies in the training set
        # color parts of each hist bar for positive and negative samples in the geography distribution
        fig, axs = plt.subplots(1, 3, figsize=(25, 10))
        bins = np.arange(0, 32.5, 2.5)
        axs[0].hist(list(self.train_resolution_distribution.keys()), bins=bins, weights=list(self.train_resolution_distribution.values()))
        axs[0].set_title("Resolution Distribution")
        axs[0].set_xlabel("Resolution (m)")
        axs[0].set_ylabel("Count")
        # color parts of each hist bar for positive and negative samples in the geography distribution
        # with each resolution binned

        resolution_bins = {bin: {'positive': 0, 'negative': 0} for bin in bins}
        for bin in bins:
            midpoint = (bin + bin + 2.5) / 2
            positive_count = 0
            negative_count = 0
            for resolution, count in self.train_resolution_distribution.items():
                if bin <= resolution < bin + 2.5:
                    positive_count += self.resolutions_positive_distribution.get(resolution, {}).get('positive', 0)
                    negative_count += self.resolutions_positive_distribution.get(resolution, {}).get('negative', 0)
                    resolution_bins[bin]['positive'] += self.resolutions_positive_distribution.get(resolution, {}).get('positive', 0)
                    resolution_bins[bin]['negative'] += self.resolutions_positive_distribution.get(resolution, {}).get('negative', 0)

            axs[0].bar(midpoint, positive_count, color='green', width=2.5, align='center')
            axs[0].bar(midpoint, negative_count, bottom=positive_count, color='red', width=2.5, align='center')
            axs[0].text(midpoint, positive_count + negative_count / 2, f'{(positive_count+0.0001) / (positive_count+negative_count + 0.0001):.2f}', ha='center', va='center')
        # colour bars in two section based on positive/negative distribution
        axs[1].bar(self.train_geography_distribution.keys(), self.train_geography_distribution.values())

        for i, (geography, count) in enumerate(self.train_geography_distribution.items()):
            positive_count = self.geography_positives_distribution.get(geography, {}).get('positive', 0)
            negative_count = self.geography_positives_distribution.get(geography, {}).get('negative', 0)
            axs[1].bar(geography, positive_count, color='green')
            axs[1].bar(geography, negative_count, bottom=positive_count, color='red')
        axs[1].set_title("Geography Distribution")
        axs[1].set_xlabel("Geography")
        axs[1].set_ylabel("Count")

        axs[2].bar(self.train_positives_distribution.keys(), self.train_positives_distribution.values())
        axs[2].set_title("Positives Distribution")
        axs[2].set_xlabel("Positive/Negative")
        axs[2].set_ylabel("Count") 

        self.resolution_bins = resolution_bins

        plt.show()

    def report_distribution(self):
        """Print split distributions and negative-sampling requirements."""
        # report the distribution of resolutions and geographies in the training set

        if not hasattr(self, "resolution_bins"):
            self.get_required_negative_counts(
                (0, max(self.resolutions_positive_distribution)),
                ratio_tolerance=0,
            )

        res_bins = np.arange(0, 30, 2.5)

        region_df = pd.DataFrame({
            "Region": list(self.train_geography_distribution.keys()),
            "Count": list(self.train_geography_distribution.values()),
            "Positive": [self.geography_positives_distribution.get(region, {}).get('positive', 0) for region in self.train_geography_distribution.keys()],
            "Negative": [self.geography_positives_distribution.get(region, {}).get('negative', 0) for region in self.train_geography_distribution.keys()],
        })

        resolution_df = pd.DataFrame({
            "Resolution": list(self.train_resolution_distribution.keys()),
            "Count": list(self.train_resolution_distribution.values()),
            "Positive": [self.resolutions_positive_distribution.get(resolution, {}).get('positive', 0) for resolution in self.train_resolution_distribution.keys()],
            "Negative": [self.resolutions_positive_distribution.get(resolution, {}).get('negative', 0) for resolution in self.train_resolution_distribution.keys()],
        })

        print("Region Distribution:")
        print(region_df)

        print("Resolution Distribution:")
        print(resolution_df)

        target_pos_neg_ratio = 0.3

        print(f"Target positive/negative ratio: {target_pos_neg_ratio:.2f}")
        for res, counts in self.resolution_bins.items():
            pos = counts.get('positive', 0)
            neg = counts.get('negative', 0)
            print(f"resolution n{res} needs {(((1-target_pos_neg_ratio) / target_pos_neg_ratio) * pos) - neg:.0f} more negative tiles to reach target ratio of {target_pos_neg_ratio:.2f}")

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
            raise ValueError(
                "resolution_range minimum must not exceed its maximum."
            )

        max_resolution = max(
            max(self.resolutions_positive_distribution),
            maximum,
        )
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
            for resolution, distribution in self.resolutions_positive_distribution.items():
                if lower <= resolution < upper:
                    counts["positive"] += distribution.get("positive", 0)
                    counts["negative"] += distribution.get("negative", 0)
            bins[float(lower)] = counts

        required = {}
        for lower, counts in bins.items():
            positive = counts["positive"]
            total = positive + counts["negative"]
            positive_ratio = positive / total if total else 0.0
            if total and positive_ratio > target_positive_ratio + ratio_tolerance:
                target_negative_count = (
                    (1 - target_positive_ratio) / target_positive_ratio
                ) * positive
                required[lower] = max(
                    0, int(np.ceil(target_negative_count - counts["negative"]))
                )
            else:
                required[lower] = 0

        self.resolution_bins = bins
        return required

    def _analyze_dataset(self):
        """Populate metadata distributions for the current training paths."""
        # analyze the metadata of the dataset to see distribution of resolutions and geographies

        for path in self.train_paths:
            # extract resolution and geography from metadata
            resolution = self._get_resolution(path)
            geography = self._get_region(path)
            positive = self._get_positive(path)

            # update resolution distribution
            if resolution not in self.train_resolution_distribution:
                self.train_resolution_distribution[resolution] = 0
            self.train_resolution_distribution[resolution] += 1

            # update geography distribution
            if geography not in self.train_geography_distribution:
                self.train_geography_distribution[geography] = 0
            self.train_geography_distribution[geography] += 1

            # update positives distribution
            if positive == 1:
                self.train_positives_distribution['positive'] += 1
                if geography not in self.geography_positives_distribution:
                    self.geography_positives_distribution[geography] = {'positive': 0, 'negative': 0}
                self.geography_positives_distribution[geography]['positive'] += 1
                if resolution not in self.resolutions_positive_distribution:
                    self.resolutions_positive_distribution[resolution] = {'positive': 0, 'negative': 0}
                self.resolutions_positive_distribution[resolution]['positive'] += 1

            else:
                if geography not in self.geography_positives_distribution:
                    self.geography_positives_distribution[geography] = {'positive': 0, 'negative': 0}
                self.train_positives_distribution['negative'] += 1
                self.geography_positives_distribution[geography]['negative'] += 1
                if resolution not in self.resolutions_positive_distribution:
                    self.resolutions_positive_distribution[resolution] = {'positive': 0, 'negative': 0}
                self.resolutions_positive_distribution[resolution]['negative'] += 1

        self.max_res = max(self.train_resolution_distribution.keys())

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
                labels = tile["labels"]
            if not labels.any():
                continue
            labelled, _ = label(labels)
            areas = np.bincount(labelled.ravel())[1:]
            max_d[i] = np.sqrt(areas.max()) * self._get_resolution(path)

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

    def _get_resolution(self, path):
        """Read a tile's scalar resolution metadata."""
        # extract resolution from metadata of the image at path
        with np.load(path) as tile:
            return tile['res'].item()

    def _get_region(self, path):
        """Read a tile's geographic region metadata."""
        with np.load(path, allow_pickle=True) as tile:
            return tile["region"].item()

    def _get_positive(self, path):
        """Read whether a tile contains a positive training object."""
        # extract positive label from metadata of the image at path
        with np.load(path, allow_pickle=True) as tile:
            return tile['positive'].item()

    def handle_outliers(self, vals):
        """
        Clip sampled channel values before normalization statistics are computed.

        The clipped samples are used to derive robust median/IQR statistics
        for the detector input channels.
        """
        for channel in vals:
            channel_vals = np.concatenate(vals[channel])
            lower_bound = np.percentile(channel_vals, 0.5)
            upper_bound = np.percentile(channel_vals, 99.5)
            for i in range(len(vals[channel])):
                vals[channel][i] = np.clip(vals[channel][i], lower_bound, upper_bound)

        return vals

    def _estimate_normalization_stats(
        self,
        paths,
        n_pixels_per_tile=10000,
        seed=42):

        """
        Estimate training-set normalization statistics.

        Each training tile contributes approximately the same number
        of randomly sampled valid pixels.


        Returns:
            dict containing median/IQR for:
                DEM
                SLOPE
                LAPLACE
                RR

        These statistics are stored on the wrapper and later serialized by
        ``Trainer.save_model`` so inference can normalize tiles identically.
        """

        rng = np.random.default_rng(seed)

        channels = {
            "DEM": "DEM",
            "SLOPE": "DEM_SLOPE", 
            "RR": "RR",
            "LAPLACE": "LAPLACE"}

        samples = {
            name: []
            for name in channels.keys()
        }

        for path in paths:
            with np.load(path, allow_pickle=True) as tile:
                names = list(tile["layer_names"])
                image = tile["image"]

                valid = np.isfinite(image).all(axis=0).ravel()
                idx = np.flatnonzero(valid)
                if len(idx) == 0:
                    continue

                chosen = rng.choice(idx, size=min(n_pixels_per_tile, len(idx)), replace=False)

                for channel, layer_name in channels.items():
                    vals = image[names.index(layer_name)].ravel()[chosen]
                    if channel == "SLOPE":
                        vals = np.power(vals, 0.25) 
                    elif channel == "DEM":
                        tile_median = np.median(image[names.index(layer_name)].ravel()[valid])
                        vals = vals - tile_median

                    samples[channel].append(vals)

        self.values = self.handle_outliers(samples)
        
        stats = {}

        for channel_name, channel_samples in samples.items():

            if not channel_samples:
                raise RuntimeError(
                    f"No valid samples found for {channel_name}"
                )

            values = np.concatenate(channel_samples)

            median = np.median(values)
            q25, q75 = np.percentile(values, [25, 75])
            iqr = q75 - q25

            if iqr == 0:
                raise RuntimeError(
                    f"IQR is zero for {channel_name}"
                )

            stats[channel_name] = {
                "median": float(median),
                "iqr": float(iqr),
                "n_samples": int(len(values)),
            }

        self.normalization_stats = stats
        self.normalization_stats['max_res'] = self.max_res

        return stats



    def get_depression_centres(self, tile):
        mask = np.squeeze(tile["labels"]) > 0
        minx, miny, maxx, maxy = tile["bounds"]
        h, w = mask.shape

        blobs, n = label(mask)
        centres = center_of_mass(mask, blobs, range(1, n + 1))

        xres = (maxx - minx) / w
        yres = (maxy - miny) / h
        return [(minx + (c + 0.5) * xres, maxy - (r + 0.5) * yres) for r, c in centres]


    def create_shapefile(self, output_path):
        """Export the training/validation split as a shapefile for inspection."""

        frames = []
        for path in self.all_paths:
            with np.load(path, allow_pickle=True) as tile:

                if not tile["positive"]:
                    continue

                bounds = tile["bounds"]
                crs = tile["crs"].item()
                region = tile["region"].item()
                centres = self.get_depression_centres(tile)

            if len(centres) == 0:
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


        train_loader = DataLoader(train_set, shuffle=True, batch_size=batch_size, num_workers=4, persistent_workers=True, pin_memory=True)
        val_loader = DataLoader(val_set, shuffle=False, batch_size=batch_size, num_workers=4, persistent_workers=True, pin_memory=True)

        return train_loader, val_loader

    def _get_region(self, path):
        """Read a candidate sample's geographic region metadata."""
        with np.load(path, allow_pickle=True) as tile:
            return tile["region"].item()

    def _estimate_normalisation_stats(self, n_samples_per_tile=5000, seed=42):
        """Estimate robust statistics for veto image and scalar inputs.

        The sampled context, candidate DEM, and scalar values become the
        normalization metadata passed to ``VetoDataset`` and later packaged
        into ``Vetoer.pt`` by ``VetoTrainer``.
        """

        channels = ['DEM', 'SLOPE']
        scalar_names = list(VETO_SCALAR_NAMES)
        channels.extend(scalar_names)

        rng = np.random.default_rng(seed)

        # instantiate samples dictionary with name of channel type and empty list, which will be populated by randomly samples values as a flat array.
        samples = {name: [] for name in channels}
        samples['Candidate_DEM'] = []

        for p in self.train_paths:
            with np.load(p, allow_pickle=True) as sample:

                img_data = {'DEM': sample['context'][VETO_BAND_INDEX['DEM']], 'SLOPE': sample['context'][VETO_BAND_INDEX['SLOPE']]}
                scalar_data = sample['scalar_features']
                scalars = {name: scalar_data[i] for i, name in enumerate(scalar_names)}
                candidate_dem = sample['candidate'][0]
                
                # validity check 
                img = np.stack(list(img_data.values()), axis=0) # to check validity it must be an np array of [channels, height, width]
                valid = np.isfinite(img).all(axis=0).ravel()
                idx = np.flatnonzero(valid)
                if len(idx) == 0:
                    continue

                chosen = rng.choice(idx, size=min(n_samples_per_tile, len(idx)), replace=False)
            
                for name, data in img_data.items():
                    vals = data.ravel()[chosen]
                    # collect data on relative DEM.
                    if name == 'DEM':
                        tile_median = np.median(img_data['DEM'].ravel()[valid])
                        vals = vals - tile_median

                    samples[name].append(vals)
                for name, value in scalars.items():
                    if np.isfinite(value):
                        samples[name].append(value)

                samples['Candidate_DEM'].append(candidate_dem.ravel()[chosen] - np.median(candidate_dem.ravel()[valid]))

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
                lower_bound, upper_bound = np.percentile(values, [0.5, 99.5])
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

        return stats