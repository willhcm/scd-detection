#!/usr/bin/env python
import argparse
import random
from pathlib import Path

import numpy as np
import torch

from scd.modelling.mae import ConvNeXtV2FCMAE
from scd.modelling.pretraining import run_pretraining

def main():
    parser = argparse.ArgumentParser(
        description="Dense ConvNeXt V2 Tiny FCMAE pretraining on DEM tiles."
    )
    parser.add_argument("--root", type=str, required=True, help="Directory from pretrain_prep.py, containing train/ and val/.")
    parser.add_argument("--output", type=str, default="results/pretraining/convnextv2_tiny_fcmae_encoder.pt", help="Encoder output path, relative to the repository root.")
    parser.add_argument("--sample", action="store_true", help="Balance tiles by region and resolution.")
    parser.add_argument("--epochs", type=int, default=250, help="Number of training epochs.")
    parser.add_argument("--resume", type=Path, help="Full epoch checkpoint to resume from.")
    parser.add_argument("--batch_size", type=int, default=64, help="Tiles per batch.")
    parser.add_argument("--workers", type=int, default=8, help="DataLoader worker processes.")
    parser.add_argument("--warmup_epochs", type=int, default=5, help="Linear warmup epochs.")
    parser.add_argument("--val_split", type=float, default=0.2, help="Unused: the split comes from pretrain_prep.py.")
    parser.add_argument("--patch_size", type=int, choices=(32,), default=32, help="Mask patch size. Only 32 is supported.")
    parser.add_argument("--mask_ratio", type=float, default=0.60, help="Fraction of patches to mask.")
    parser.add_argument("--decoder_embed_dim", type=int, default=800, help="Decoder width.")
    parser.add_argument("--decoder_depth", type=int, default=1, help="Number of decoder blocks.")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Peak learning rate.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument("--scale_min", type=float, default=1.0, help="Unused.")
    parser.add_argument("--scale_max", type=float, default=6.0, help="Unused.")
    parser.add_argument("--max_nodata", type=float, default=0.05, help="Unused.")
    parser.add_argument("--in_channels", type=int, default=4, help="Number of input bands.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--no_augment", action="store_true", help="Disable augmentation.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run on, e.g. 'cuda' or 'cpu'.")
    parser.add_argument("--no_norm_pix_loss", action="store_true", help="Don't normalise each target patch.")
    args = parser.parse_args()

    if args.resume is not None and not args.resume.is_file():
        parser.error(f"Checkpoint not found: {args.resume}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model = ConvNeXtV2FCMAE(
        patch_size=args.patch_size,
        mask_ratio=args.mask_ratio,
        decoder_embed_dim=args.decoder_embed_dim,
        decoder_depth=args.decoder_depth,
        norm_pix_loss=not args.no_norm_pix_loss,
        in_channels=args.in_channels)

    
    run_pretraining(
        model,
        args,
        model_name="FCMAE",
        encoder_name="ConvNeXt V2 encoder",
    )


if __name__ == "__main__":
    main()
