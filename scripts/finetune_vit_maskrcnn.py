#!/usr/bin/env python
import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))

from modelling.Trainer import Trainer


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune a ViT-backed Mask R-CNN from a pretrained ViT encoder."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pretrained_encoder", type=Path, required=True)
    parser.add_argument("--run", type=str, required=True)
    parser.add_argument("--folded_out_region", type=str)
    parser.add_argument("--random_split", action="store_true")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--backbone_lr", type=float, default=1e-4)
    parser.add_argument("--head_lr", type=float, default=1e-3)
    parser.add_argument("--drop_path_rate", type=float, default=0.1)
    parser.add_argument("--vit_patch_size", type=int, default=16)
    parser.add_argument("--vit_embed_dim", type=int, default=192)
    parser.add_argument("--vit_depth", type=int, default=12)
    parser.add_argument("--vit_num_heads", type=int, default=3)
    parser.add_argument('skip_resolution', action='store_false', help='Whether to encode the resolution of the input image into the FiLM layers.')
    parser.add_argument(
        "--image_size",
        type=int,
        default=800,
        help="Mask R-CNN input size; use 800 to preserve native 800x800 tiles.",
    )
    parser.add_argument(
        "--upgrade_heads",
        action="store_true",
        help="Use deeper, normalized detector heads.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    if args.backbone_lr <= 0 or args.head_lr <= 0:
        parser.error("Learning rates must be positive")
    if args.backbone_lr >= args.head_lr:
        parser.error("--backbone_lr must be lower than --head_lr")
    if not 0.0 <= args.drop_path_rate < 1.0:
        parser.error("--drop_path_rate must be in [0, 1)")
    if args.vit_patch_size < 1:
        parser.error("--vit_patch_size must be positive")
    if args.image_size < args.vit_patch_size or args.image_size % args.vit_patch_size:
        parser.error("--image_size must be positive and divisible by --vit_patch_size")
    if args.random_split == (args.folded_out_region is not None):
        parser.error(
            "Choose exactly one of --random_split or --folded_out_region"
        )
    if args.random_split and not 0.0 < args.test_size < 1.0:
        parser.error("--test_size must be between 0 and 1 for a random split")

    trainer = Trainer(
        args.root,
        device=args.device,
        pretrained_encoder=args.pretrained_encoder,
        backbone_name="vit",
        vit_patch_size=args.vit_patch_size,
        vit_embed_dim=args.vit_embed_dim,
        vit_depth=args.vit_depth,
        vit_num_heads=args.vit_num_heads,
        vit_drop_path_rate=args.drop_path_rate,
        upgrade_heads=args.upgrade_heads,
        image_size=args.image_size,
        encode_resolution=not args.skip_resolution,
    )
    out_path = REPO_ROOT / "results" / "training" / args.run
    out_path.mkdir(parents=True, exist_ok=True)
    trainer.train_fold(
        folded_out_region=args.folded_out_region,
        epochs=args.epochs,
        batch_size=args.batch_size,
        out_path=out_path,
        random_train=args.random_split,
        test_size=args.test_size,
        num_workers=args.workers,
        finetune_vit=True,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
    )


if __name__ == "__main__":
    main()
