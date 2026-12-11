# Modelling

This directory contains the Mask R-CNN and veto classifier models, associated
helper functions, and training functions.

## ConvNeXt V2 Tiny FCMAE

The detector can use either its default ResNet-50 backbone or a four-channel
ConvNeXt V2 Tiny backbone. The dense FCMAE-style pretrainer saves an encoder
state dictionary that loads strictly into the ConvNeXt detector backbone:

```bash
python scripts/pretrain_mae.py \
  --raster_root /path/to/unlabeled/dems \
  --labeled_root /path/to/labeled/tiles \
  --output results/pretraining/convnextv2_tiny_fcmae_encoder.pt

python scripts/train.py \
  --root /path/to/labeled/tiles \
  --random_split \
  --backbone_name convnextv2_tiny \
  --pretrained_encoder results/pretraining/convnextv2_tiny_fcmae_encoder.pt \
  --run convnextv2_fcmae
```

The pretrainer uses the existing DEM crop, augmentation, and normalization
pipeline. Its normalization statistics are saved alongside the encoder
checkpoint. This is a dense masked-reconstruction experiment; it does not use
the original sparse-convolution FCMAE implementation.

By default, detector training unfreezes the full model and applies one
`1e-3` learning rate with cosine annealing. When an FCMAE encoder is supplied,
the ConvNeXt backbone instead uses layer-wise learning rates starting at
`1e-4`, while the FPN, conditioning layers, and detector heads use `1e-3`.
Pass `--pretrained` to
`scripts/train.py` to initialize the ResNet-50 Mask R-CNN with TorchVision
weights and use the staged learning-rate schedule instead.
Pass `--upgrade_heads` when training a ViT or ConvNeXt model to use deeper,
normalized detector heads. The setting is saved in the checkpoint and applied
automatically during deployment.

## Vision Transformer MAE

The ViT experiment uses the existing four-band DEM crop, augmentation,
normalization, random-split, and LORO training/evaluation paths. Stage one
pretrains a small ViT encoder with masked-patch reconstruction; stage two loads
that encoder into the ViT-backed Mask R-CNN. The detector stores object F1,
pixel F1/IoU, and box IoU metrics alongside the existing training metrics.

To precompute multiresolution tiles, then pretrain on that output directory,
run:

```bash
python scripts/prepare_pretrain.py \
  --input_dir /path/to/dems \
  --output_dir /path/to/pretraining_tiles

python scripts/pretrain_vit.py \
  --prepared_root /path/to/pretraining_tiles \
  --output results/pretraining/vit_mae_encoder.pt
```

The tile preparer reprojects each input in memory to the UTM zone at its
center, preserving its approximate native ground resolution. `--min_res` and
`--max_res` are applied in meters, and each prepared tile stores its UTM CRS
alongside its bounds. Tiles are written under `train/` and `val/` subfolders;
the split is represented by the folder, not NPZ metadata. Filenames include
the source region, scale, and resolution. Pass `--sample` to balance training
tiles by the region and resolution parsed from those filenames.

Within each train/validation area, the preparer assigns separate horizontal
bands to the requested scales, starting with scales closest to native
resolution. If the DEM is too narrow for all bands, it retries with the
nearest-native half of the scales, then native resolution only. A scale is
retained only when its bands can produce at least 5 tile windows
across the train and validation areas combined.

The prepared-tile loader uses the `train/` and `val/` subfolders and can
optionally balance sampling across source regions and resolutions. `pretrain_mae.py`
accepts the same `--prepared_root` option. Both pretraining scripts also retain
their raw raster input options.

```bash
python scripts/pretrain_vit.py \
  --raster_root /path/to/unlabeled/dems \
  --labeled_root /path/to/labeled/tiles \
  --output results/pretraining/vit_mae_encoder.pt

python scripts/train.py \
  --root /path/to/labeled/tiles \
  --random_split \
  --backbone_name vit \
  --pretrained_encoder results/pretraining/vit_mae_encoder.pt \
  --run vit_mae_random
```

For end-to-end ViT fine-tuning with stochastic depth, run:

```bash
python scripts/finetune_vit_maskrcnn.py \
  --root /path/to/labeled/tiles \
  --pretrained_encoder results/pretraining/vit_mae_encoder.pt \
  --random_split \
  --run vit_mae_finetune
```

This runs up to 100 epochs by default, keeps the full ViT backbone trainable,
uses a lower backbone learning rate (`1e-5`) than the detector heads (`1e-4`),
and applies linearly increasing drop-path up to `0.1`. Use
`--folded_out_region <region>` instead of `--random_split` for a geographic
holdout. The ViT architecture options must match the pretraining checkpoint.

Replace `--random_split` with `--LORO_CV --folded_out_regions <regions...>`
to use the existing leave-one-region-out workflow. The ViT MAE checkpoint
contains the encoder state dict; its normalization statistics and pretraining
metrics are saved in adjacent files. If changing `pretrain_vit.py`'s ViT
architecture options, pass the matching `--vit_patch_size`, `--vit_embed_dim`,
`--vit_depth`, and `--vit_num_heads` values to `scripts/train.py`.