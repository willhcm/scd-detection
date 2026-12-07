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
        keep = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class DropPathTransformerEncoderLayer(nn.TransformerEncoderLayer):
    def __init__(self, *args, drop_path_rate=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.drop_path_attention = DropPath(drop_path_rate)
        self.drop_path_mlp = DropPath(drop_path_rate)

    def _sa_block(self, x, attn_mask, key_padding_mask, is_causal=False):
        out = super()._sa_block(x, attn_mask, key_padding_mask, is_causal=is_causal)
        return self.drop_path_attention(out)

    def _ff_block(self, x):
        return self.drop_path_mlp(super()._ff_block(x))


def window_partition(x, window):
    # (B, H, W, C) -> (B * num_windows, window * window, C), H and W already padded
    b, h, w, c = x.shape
    x = x.reshape(b, h // window, window, w // window, window, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, window * window, c)


def window_unpartition(x, window, batch, h, w):
    c = x.shape[-1]
    x = x.reshape(batch, h // window, w // window, window, window, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(batch, h, w, c)


def run_windowed(block, tokens, grid_size, window):
    batch, _, channels = tokens.shape
    h, w = grid_size
    pad_h = (-h) % window
    pad_w = (-w) % window
    H, W = h + pad_h, w + pad_w

    x = F.pad(tokens.reshape(batch, h, w, channels), (0, 0, 0, pad_w, 0, pad_h))
    x = window_partition(x, window)

    pad_mask = None
    if pad_h or pad_w:
        real = F.pad(tokens.new_ones(1, h, w, 1), (0, 0, 0, pad_w, 0, pad_h))
        pad_mask = window_partition(real, window).squeeze(-1) == 0
        pad_mask = pad_mask.repeat(batch, 1)

    x = block(x, src_key_padding_mask=pad_mask)
    x = window_unpartition(x, window, batch, H, W)[:, :h, :w]
    return x.reshape(batch, h * w, channels)


class ViTEncoder(nn.Module):
    """Plain ViT. Windowed attention everywhere except the blocks at d/4, d/2, 3d/4, d,
    which attend globally and are the ones whose outputs get returned."""

    def __init__(
        self,
        in_channels=4,
        image_size=512,
        patch_size=16,
        embed_dim=192,
        depth=12,
        num_heads=3,
        window_size=14,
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
        if depth < 4 or depth % 4:
            raise ValueError("depth must be a positive multiple of 4")
        if window_size < 1:
            raise ValueError("window_size must be positive")
        if not 0.0 <= drop_path_rate < 1.0:
            raise ValueError("drop_path_rate must be in [0, 1)")

        self.patch_size = patch_size
        self.base_grid_size = image_size // patch_size
        self.embed_dim = embed_dim
        self.window_size = window_size
        self.global_blocks = {depth // 4 * i - 1 for i in range(1, 5)}

        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, self.base_grid_size**2, embed_dim))
        self.blocks = nn.ModuleList(
            DropPathTransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=4 * embed_dim,
                activation="gelu",
                batch_first=True,
                norm_first=True,
                drop_path_rate=drop_path_rate * i / max(depth - 1, 1),
            )
            for i in range(depth)
        )
        self.norm = nn.LayerNorm(embed_dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def patch_tokens(self, images):
        if images.shape[-2] % self.patch_size or images.shape[-1] % self.patch_size:
            raise ValueError(f"Input height and width must be multiples of {self.patch_size}.")
        features = self.patch_embed(images)
        return features.flatten(2).transpose(1, 2), features.shape[-2:]

    def position_embeddings(self, grid_size, device, dtype):
        n = self.base_grid_size
        pos = self.pos_embed.reshape(1, n, n, self.embed_dim).permute(0, 3, 1, 2)
        if tuple(grid_size) != (n, n):
            pos = F.interpolate(pos, size=grid_size, mode="bicubic", align_corners=False)
        return pos.flatten(2).transpose(1, 2).to(device=device, dtype=dtype)

    def run_block(self, block, tokens, grid_size, window):
        def call(x):
            if window:
                return run_windowed(block, x, grid_size, window)
            return block(x)

        if self.training and torch.is_grad_enabled():
            return checkpoint(call, tokens, use_reentrant=False)
        return call(tokens)

    def to_map(self, tokens, grid_size):
        return tokens.transpose(1, 2).reshape(tokens.shape[0], self.embed_dim, *grid_size)

    def encode_tokens(self, tokens):
        # Masked sequences are not a complete grid, so each block uses global attention.
        for block in self.blocks:
            tokens = self.run_block(block, tokens, grid_size=None, window=0)
        return self.norm(tokens)

    def forward(self, images):
        tokens, grid_size = self.patch_tokens(images)
        tokens = tokens + self.position_embeddings(grid_size, tokens.device, tokens.dtype)

        taps = []
        for i, block in enumerate(self.blocks):
            is_global = i in self.global_blocks
            tokens = self.run_block(block, tokens, grid_size, 0 if is_global else self.window_size)
            if is_global:
                taps.append(tokens)
        taps[-1] = self.norm(taps[-1])
        return [self.to_map(t, grid_size) for t in taps]


class ViTBackboneBody(nn.Module):
    """Takes the four tapped feature maps and rescales them to strides 4/8/16/32
    (for patch size 16) so they can go straight into an FPN."""

    def __init__(self, encoder=None):
        super().__init__()
        self.encoder = ViTEncoder() if encoder is None else encoder
        c = self.encoder.embed_dim
        self.out_channels = c
        self.levels = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ConvTranspose2d(c, c, 2, stride=2),
                    nn.BatchNorm2d(c),
                    nn.GELU(),
                    nn.ConvTranspose2d(c, c, 2, stride=2),
                ),
                nn.ConvTranspose2d(c, c, 2, stride=2),
                nn.Identity(),
                nn.MaxPool2d(2, stride=2),
            ]
        )

    def forward(self, images):
        maps = self.encoder(images)
        return {str(i): level(m) for i, (level, m) in enumerate(zip(self.levels, maps))}