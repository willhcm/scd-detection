import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class DropPath(nn.Module):
    def __init__(self, probability=0.0):
        super().__init__()
        if not 0.0 <= probability < 1.0:
            raise ValueError("drop-path probability must be in [0, 1)")
        self.probability = probability

    def forward(self, x):
        if not self.training or self.probability == 0.0:
            return x
        keep_probability = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_probability)
        return x * mask / keep_probability


class DropPathTransformerEncoderLayer(nn.TransformerEncoderLayer):
    def __init__(self, *args, drop_path_rate=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.drop_path_attention = DropPath(drop_path_rate)
        self.drop_path_mlp = DropPath(drop_path_rate)

    def _sa_block(
        self,
        x,
        attn_mask,
        key_padding_mask,
        is_causal=False,
    ):
        output = super()._sa_block(
            x,
            attn_mask,
            key_padding_mask,
            is_causal=is_causal,
        )
        return self.drop_path_attention(output)

    def _ff_block(self, x):
        return self.drop_path_mlp(super()._ff_block(x))


class ViTEncoder(nn.Module):
    """Four-channel Vision Transformer that returns a dense feature map."""

    def __init__(
        self,
        in_channels=4,
        image_size=512,
        patch_size=16,
        embed_dim=192,
        depth=12,
        num_heads=3,
        drop_path_rate=0.0,
    ):
        super().__init__()
        if in_channels < 1 or patch_size < 1 or image_size < 1:
            raise ValueError("in_channels, image_size, and patch_size must be positive")
        if image_size % patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if embed_dim < 1 or num_heads < 1:
            raise ValueError("embed_dim and num_heads must be positive")
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if depth < 1:
            raise ValueError("depth must be at least one")
        if not 0.0 <= drop_path_rate < 1.0:
            raise ValueError("drop_path_rate must be in [0, 1)")

        self.patch_size = patch_size
        self.base_grid_size = image_size // patch_size
        self.embed_dim = embed_dim
        self.patch_embed = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.base_grid_size**2, embed_dim)
        )
        self.blocks = nn.ModuleList(
            DropPathTransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=4 * embed_dim,
                activation="gelu",
                batch_first=True,
                norm_first=True,
                drop_path_rate=drop_path_rate * index / max(depth - 1, 1),
            )
            for index in range(depth)
        )
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def patch_tokens(self, images):
        if images.shape[-2] % self.patch_size or images.shape[-1] % self.patch_size:
            raise ValueError(
                f"Input height and width must be multiples of {self.patch_size}."
            )
        features = self.patch_embed(images)
        grid_size = features.shape[-2:]
        return features.flatten(2).transpose(1, 2), grid_size

    def position_embeddings(self, grid_size, device, dtype):
        position = self.pos_embed.reshape(
            1,
            self.base_grid_size,
            self.base_grid_size,
            self.embed_dim,
        ).permute(0, 3, 1, 2)
        if grid_size != (self.base_grid_size, self.base_grid_size):
            position = F.interpolate(
                position,
                size=grid_size,
                mode="bicubic",
                align_corners=False,
            )
        return position.flatten(2).transpose(1, 2).to(device=device, dtype=dtype)

    def encode_tokens(self, tokens):
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, use_reentrant=False)
            else:
                tokens = block(tokens)
        return self.norm(tokens)

    def forward(self, images):
        tokens, grid_size = self.patch_tokens(images)
        position = self.position_embeddings(
            grid_size,
            device=tokens.device,
            dtype=tokens.dtype,
        )
        features = self.encode_tokens(tokens + position)
        return features.transpose(1, 2).reshape(
            images.shape[0],
            self.embed_dim,
            *grid_size,
        )


class ViTBackboneBody(nn.Module):
    """Build a four-level feature pyramid from the ViT's dense feature map."""

    def __init__(self, encoder=None):
        super().__init__()
        self.encoder = ViTEncoder() if encoder is None else encoder
        channels = self.encoder.embed_dim
        self.levels = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ConvTranspose2d(channels, channels, 4, stride=4),
                    nn.GELU(),
                    nn.Conv2d(channels, channels, 3, padding=1),
                ),
                nn.Sequential(
                    nn.ConvTranspose2d(channels, channels, 2, stride=2),
                    nn.GELU(),
                    nn.Conv2d(channels, channels, 3, padding=1),
                ),
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.Conv2d(channels, channels, 3, stride=2, padding=1),
            ]
        )

    def forward(self, images):
        features = self.encoder(images)
        return {
            str(index): projection(features)
            for index, projection in enumerate(self.levels)
        }
