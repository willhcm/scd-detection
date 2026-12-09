# Surface Collapse Depression Detection

> **Work in progress:** this is an evolving research codebase, not a packaged
> or operationally validated product.

This repository implements a DEM-based workflow for proposing surface collapse
depressions (SCDs). Its main path is an instance-segmentation detector followed
by object-level merging across map resolutions and, optionally, a learned
false-positive filter.

## System overview

The inference path is orchestrated by `SCDModel` in
[`code/deployment/Inference.py`](code/deployment/Inference.py). It resolves the
DEM input and configures a `Deployer`, whose main stages are:

1. **Raster preparation and tiling** — `WindowedDataSource` reads or reprojects
   the DEM to each requested resolution. `ResPredictor` makes overlapping
   tiles and derives four channels from elevation: DEM, slope, residual relief
   (elevation minus a smoothed surface), and a Laplacian. Training-derived
   normalization statistics are applied to these channels.
2. **Per-tile instance segmentation** — `ModelWrapper` runs Mask R-CNN on
   batches of tiles. The model predicts candidate boxes, classes, masks, and
   scores. Scores and masks are thresholded to produce per-tile probability
   maps, which are combined into a map for each resolution.
3. **Cross-resolution merge** — `Deployer` uses the finest requested
   resolution as the output grid, finds connected candidate objects in a
   provisional maximum-probability map, estimates their sizes, and measures
   each object's support at every evaluated resolution. A size-dependent
   weighting then determines which candidates survive into the merged map.
4. **Optional veto pass** — `PostProcessor` extracts terrain around each
   merged candidate and classifies it. Candidates for which suitable terrain
   context cannot be built are currently retained as unassessed rather than
   rejected.
5. **Geospatial output** — retained objects are polygonized and exported as
   `predictions.shp`, with the input coverage and run metadata. Intermediate
   maps and object attributes can also be requested.

The principal implementation points are
[`Deployer.py`](code/deployment/Deployer.py),
[`ModelWrapper.py`](code/deployment/ModelWrapper.py), and
[`PostProcesser.py`](code/deployment/PostProcesser.py). The deployer's
thresholds, resolutions, tile settings, and output selection are collected in
[`config.py`](code/deployment/config.py).

## Detector architecture

The detector is a two-class Mask R-CNN (background and SCD) implemented in
[`code/modelling/MaskRCNN.py`](code/modelling/MaskRCNN.py). Its region proposal
network and box/mask heads predict individual candidate depressions rather
than only assigning a class to a whole tile. The feature pyramid network (FPN)
combines features at different spatial scales.

The model accepts four DEM-derived channels instead of RGB and receives a
normalized resolution value alongside each tile. A FiLM conditioning layer
uses that value to modulate FPN features, allowing the same detector to operate
at multiple ground resolutions. The supported backbones are:

- **ResNet-50** — default. The `--pretrained` training option can initialize
  this variant from TorchVision detection/backbone weights; otherwise it is
  trained without those weights.
- **ConvNeXt V2 Tiny** — four-channel encoder with an FPN, optionally
  initialized from the repository's ConvNeXt masked-reconstruction experiment.
- **ViT** — custom small Vision Transformer encoder with an FPN, optionally
  initialized from the repository's ViT masked-autoencoder experiment.

The backbone choice and its normalization statistics are recorded in detector
checkpoints for use by deployment. A U-Net implementation is also present, but
it is not part of this main Mask R-CNN inference path.

## Veto classifier

The veto model in [`code/modelling/Veto.py`](code/modelling/Veto.py) is a
second-stage classifier over detector proposals. It has two image branches:

- a wider DEM context represented by normalized DEM, slope, and the candidate
  mask;
- a candidate-scale DEM and candidate mask.

Each branch uses a MobileNetV3-Small encoder initialized with ImageNet weights.
Their learned image features are combined with four scalar features:
candidate slope, surrounding-annulus slope, context width, and a
depth-to-width ratio. The resulting score is used to accept or reject the
candidate. Veto checkpoints include their own normalization statistics.

The veto model is optional in deployment, but the code enables it by default
and expects a compatible checkpoint when enabled.

## Training and pretraining

Supervised detector training uses labeled tile datasets with instance masks
and resolution metadata. `Trainer` supports random train/validation splits and
leave-one-region-out evaluation; it saves the best detector state together
with normalization statistics. The veto classifier has a separate training
path and labeled proposal dataset. Relevant entry points are
[`scripts/train.py`](scripts/train.py) and
[`scripts/train_veto.py`](scripts/train_veto.py).

The self-supervised pretraining experiments use **unlabeled DEM data** and
reconstruct deliberately hidden parts of four-channel terrain tiles:

- **ViT MAE** in [`scripts/pretrain_vit.py`](scripts/pretrain_vit.py) masks
  patches, encodes the visible patches with the ViT, and trains a decoder to
  reconstruct the masked patch values.
- **ConvNeXt masked reconstruction** in
  [`scripts/pretrain_mae.py`](scripts/pretrain_mae.py) masks spatial patches
  and trains a ConvNeXt V2 Tiny encoder/decoder to reconstruct the missing
  terrain values.

These are DEM-specific self-supervised experiments, not pretrained
general-purpose foundation models. Their encoder weights can initialize a
matching detector backbone, which is then fine-tuned on labeled SCD tiles.
Whether that improves detection is an empirical question and remains under
investigation. A CPC-named entry point remains in `scripts/pretrain.py`, but it
is not currently connected to an available CPC model/trainer implementation.

## Environment

The Conda environment is defined in [`environment.yml`](environment.yml). It
targets **Python 3.11** and includes PyTorch/Torchvision, NumPy/SciPy and
scikit-image, plus the geospatial stack (Rasterio, GeoPandas, Shapely, and
PyProj). Other relevant packages include OpenCV, scikit-learn, and `timm`
(`>=1.0.30,<2.0`) for the ConvNeXt encoder. Most dependencies are not
version-pinned in the manifest, so environment resolution can change over
time.

CUDA is optional: training scripts generally select it when PyTorch reports a
CUDA device, and otherwise can run on CPU. The environment file does not pin a
CUDA toolkit/runtime version; GPU use depends on installing a PyTorch build
compatible with the host's driver. When inference is given a directory of DEM
tiles, it mosaics them by invoking the `gdalwarp` command-line tool, which must
be available on `PATH`. A single-raster input does not use this mosaic step.

## Repository map and current limits

- `code/deployment/` — inference orchestration, tiling, merging, vetoing, and
  output export.
- `code/modelling/` — detector and veto architectures, training, and
  experimental models.
- `code/pretraining/` and `scripts/pretrain*.py` — pretraining datasets and
  masked-reconstruction experiments.
- `code/loaders/` and `code/helpers/` — input data handling and shared terrain
  features.
- `code/notebooks/` — exploratory analyses, diagnostics, and figures.
- [`datastore/README.md`](datastore/README.md) — notes on result artifacts and
  access to larger training datasets.

Training datasets and trained model checkpoints are not bundled as a
ready-to-run package. The model variants and thresholds should be considered
experimental, and performance on a new region or DEM source should be checked
before interpreting detections.
