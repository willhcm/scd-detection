import numpy as np
import pytest

from scd.modelling.maskrcnn import MaskRCNNDataset
from scd.utils.datasets import DatasetWrapper, VetoDatasetWrapper, label_objects
from scd.utils.features import VETO_SCALAR_NAMES, derive_dem_bands


def region(path):
    return DatasetWrapper._tile_meta(path)["region"]


def test_blob_areas_and_centres():
    labels = np.zeros((20, 20))
    labels[2:5, 2:5], labels[10:12, 10:16] = 1, 1
    areas, centres = label_objects(labels)
    assert list(areas) == [9, 12]
    np.testing.assert_allclose(centres, [[3, 3], [10.5, 12.5]])
    assert len(label_objects(np.zeros((5, 5)))[0]) == 0


def test_random_split(tile_dir):
    data, again = DatasetWrapper(tile_dir), DatasetWrapper(tile_dir)
    data.generate_random_split(test_size=0.25)
    again.generate_random_split(test_size=0.25)
    assert len(data.train_paths) == 9 and len(data.val_paths) == 3
    assert not set(data.train_paths) & set(data.val_paths)
    assert data.train_paths == again.train_paths


def test_random_split_excludes_region(tile_dir):
    data = DatasetWrapper(tile_dir)
    data.generate_random_split(exclude_region="B")
    assert {region(p) for p in data.train_paths + data.val_paths} == {"A", "C"}


def test_region_holdout(tile_dir):
    data = DatasetWrapper(tile_dir)
    data.generate_dataset("B")
    assert {region(p) for p in data.val_paths} == {"B"}
    assert {region(p) for p in data.train_paths} == {"A", "C"}


def test_loader_batch(tile_dir):
    train, val = DatasetWrapper(tile_dir).get_loaders("B", batch_size=2)
    images, targets = next(iter(train))
    assert len(images) == len(targets) == 2 and images[0].shape == (4, 64, 64)
    assert all(0 <= t["resolution"].item() <= 1 for _, batch in (*train, *val) for t in batch)


def test_tile_target(tile_dir):
    data = DatasetWrapper(tile_dir)
    data.generate_dataset("B")
    paths = [tile_dir / "tile_05.npz", tile_dir / "tile_04.npz"]
    positive, negative = (MaskRCNNDataset(paths, data.normalization_stats, augment=False)[i][1] for i in (0, 1))
    assert positive["boxes"].tolist() == [[20, 20, 35, 35]] and positive["area"].tolist() == [225]
    assert positive["masks"].shape == (1, 64, 64)
    assert negative["boxes"].shape == (0, 4) and negative["masks"].shape == (0, 64, 64)


def test_augmentation_keeps_image_and_mask_aligned():
    dataset = MaskRCNNDataset([], {})
    mask = np.zeros((64, 64), dtype=np.float32)
    mask[8:30, 12:20] = 1
    for _ in range(20):
        image, out, _ = dataset._spatial_augment(np.stack([mask] * 4), mask, 1.0)
        assert image.shape == (4, 64, 64)
        assert np.mean((image[0] > 0.5) != out) < 0.03 # small edge differences from resizing


def test_diameter_sampler_negative_fraction(tile_dir):
    paths = sorted(tile_dir.glob("*.npz"))
    weights = np.asarray(DatasetWrapper(tile_dir)._diameter_weighted_sampler(paths, neg_frac=0.7).weights)
    assert weights[::2].sum() == pytest.approx(0.7) and weights[1::2].sum() == pytest.approx(0.3)


def test_required_negatives(tile_dir):
    data = DatasetWrapper(tile_dir)
    data.resolutions_positive_distribution = {1.0: {"positive": 30, "negative": 10}, 4.0: {"positive": 1, "negative": 99}}
    assert data.get_required_negative_counts((0, 5)) == {0.0: 60, 2.5: 0} # 30 positives need 70 negatives


def test_veto_stats(tmp_path, dem):
    image = derive_dem_bands(dem)
    for i in range(6):
        np.savez(tmp_path / f"{i}.npz", context=image, candidate=image, scalar_features=np.arange(5.0) + i, region="AB"[i % 2])
    data = VetoDatasetWrapper(tmp_path)
    data.train_paths = sorted(tmp_path.glob("*.npz"))
    stats = data._estimate_normalisation_stats()
    assert stats["regions"] == ["A", "B"]
    assert [stats[name]["median"] for name in VETO_SCALAR_NAMES] == [2.5, 3.5, 4.5, 5.5, 6.5]
