import argparse
import random
from pathlib import Path

import numpy as np
import torch

from scd.modelling.pretraining import run_pretraining
from scd.modelling.vit import ViTMAE


def main():
    parser = argparse.ArgumentParser(
        description="Masked Vision Transformer pretraining on DEM tiles."
    )
    parser.add_argument("--root", type=str, required=True, help="Directory from pretrain_prep.py, containing train/ and val/.")
    parser.add_argument("--output", type=str, default="results/pretraining/vit_mae_encoder.pt", help="Encoder output path, relative to the repository root.")
    parser.add_argument("--epochs", type=int, default=250, help="Number of training epochs.")
    parser.add_argument("--resume", type=Path, help="Full epoch checkpoint to resume from.")
    parser.add_argument("--batch_size", type=int, default=64, help="Tiles per batch.")
    parser.add_argument("--workers", type=int, default=8, help="DataLoader worker processes.")
    parser.add_argument("--val_split", type=float, default=0.2, help="Unused: the split comes from pretrain_prep.py.")
    parser.add_argument("--crop", type=int, default=512, help="Unused: tiles are not cropped.")
    parser.add_argument("--warmup_epochs", type=int, default=5, help="Linear warmup epochs.")
    parser.add_argument("--patch_size", type=int, default=16, help="ViT patch size in pixels.")
    parser.add_argument("--embed_dim", type=int, default=192, help="Encoder width.")
    parser.add_argument("--depth", type=int, default=12, help="Number of encoder blocks. Must be a multiple of 4.")
    parser.add_argument("--num_heads", type=int, default=3, help="Encoder attention heads.")
    parser.add_argument("--drop_path_rate", type=float, default=0.1, help="Maximum drop-path rate.")
    parser.add_argument("--mask_ratio", type=float, default=0.60, help="Fraction of patches to mask.")
    parser.add_argument("--decoder_embed_dim", type=int, default=256, help="Decoder width.")
    parser.add_argument("--decoder_depth", type=int, default=4, help="Number of decoder blocks.")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Peak learning rate.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument("--scale_min", type=float, default=1.0, help="Unused.")
    parser.add_argument("--scale_max", type=float, default=6.0, help="Unused.")
    parser.add_argument("--max_nodata", type=float, default=0.05, help="Unused.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--image_size", type=int, default=800, help="Tile size in pixels, used for the position embeddings.")
    parser.add_argument("--no_augment", action="store_true", help="Disable augmentation.")
    parser.add_argument("--sample", action="store_true", help="Balance tiles by region and resolution.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run on, e.g. 'cuda' or 'cpu'.")
    parser.add_argument("--no_norm_pix_loss", action="store_true", help="Unused: target patches are always normalised.")
    args = parser.parse_args()

    if not 0.0 < args.val_split < 1.0:
        parser.error("--val_split must be greater than 0 and less than 1")
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    if args.patch_size < 1 or args.crop < 2 * args.patch_size:
        parser.error("--crop must be at least twice --patch_size")
    if args.crop % args.patch_size:
        parser.error("--crop must be a multiple of --patch_size")
    if not 0.0 <= args.drop_path_rate < 1.0:
        parser.error("--drop_path_rate must be in [0, 1)")
    if not 0.0 < args.scale_min <= args.scale_max:
        parser.error("Scale bounds must satisfy 0 < --scale_min <= --scale_max")
    if args.resume is not None and not args.resume.is_file():
        parser.error(f"Checkpoint not found: {args.resume}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model = ViTMAE(
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        drop_path_rate=args.drop_path_rate,
        mask_ratio=args.mask_ratio,
        decoder_embed_dim=args.decoder_embed_dim,
        decoder_depth=args.decoder_depth,
        image_size=args.image_size,
        norm_pix_loss=not args.no_norm_pix_loss)
    
    run_pretraining(
        model,
        args,
        model_name="ViT MAE",
        encoder_name="ViT encoder",
        resolution_conditioned=True,
        progress=True,
        require_best_state=True)


if __name__ == "__main__":
    main()
