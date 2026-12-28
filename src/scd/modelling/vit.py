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
    def __init__(self, *args, drop_path_rate=0.0, dropout=0.0, **kwargs):
        super().__init__(*args, dropout=dropout, **kwargs)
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
    """Plain ViT with windowed attention, except at the four tap blocks
    (d/4, 2d/4, 3d/4, d) which attend globally and are returned as feature maps."""

    def __init__(
        self,
        in_channels=4,
        image_size=800,
        patch_size=16,
        embed_dim=192,
        depth=12,
        num_heads=3,
        window_size=16,
        drop_path_rate=0.1):

        print(f'image_size: {image_size}')
        super().__init__()
        if image_size % patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if depth < 4 or depth % 4:
            raise ValueError("depth must be a positive multiple of 4")
        if not 0.0 <= drop_path_rate < 1.0:
            raise ValueError("drop_path_rate must be in [0, 1)")

        self.patch_size = patch_size
        self.base_grid_size = image_size // patch_size
        self.embed_dim = embed_dim
        self.window_size = window_size
        self.global_blocks = {depth // 4 * i - 1 for i in range(1, 5)}

        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.base_grid_size**2, embed_dim))
        self.blocks = nn.ModuleList(
            DropPathTransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=4 * embed_dim,
                activation="gelu",
                batch_first=True,
                norm_first=True,
                layer_norm_eps=1e-6,
                drop_path_rate=drop_path_rate * i / max(depth - 1, 1),
            )
            for i in range(depth)
        )

        # self.norm is the final norm used in pretraining.
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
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
        # used by MAE: visible tokens only, so no grid and global attention
        for block in self.blocks:
            tokens = self.run_block(block, tokens, grid_size=None, window=0)
        return self.norm(tokens)

    def forward(self, images):
        tokens, grid_size = self.patch_tokens(images)
        tokens = tokens + self.position_embeddings(grid_size, tokens.device, tokens.dtype)

        for i, block in enumerate(self.blocks):
            window = 0 if i in self.global_blocks else self.window_size
            tokens = self.run_block(block, tokens, grid_size, window)

        map = self.to_map(self.norm(tokens), grid_size)

        return map

class ViTMAE(nn.Module):
    """Masked patch reconstruction pretraining for the detector's ViT encoder."""

    def __init__(
        self,
        in_channels=4,
        image_size=800,
        patch_size=16,
        embed_dim=192,
        depth=12,
        num_heads=3,
        drop_path_rate=0.1,
        mask_ratio=0.75,
        decoder_embed_dim=256,
        decoder_depth=4,
        norm_pix_loss=True):
        
        super().__init__()
        if decoder_embed_dim < 1:
            raise ValueError("decoder_embed_dim must be positive.")
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError("mask_ratio must be greater than 0 and less than 1.")
        if decoder_depth < 1:
            raise ValueError("decoder_depth must be at least one.")
        
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss
        self.encoder = ViTEncoder(
            in_channels=in_channels,
            image_size=image_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            drop_path_rate=drop_path_rate)
        
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(
                1,
                self.encoder.base_grid_size**2,
                decoder_embed_dim))
        
        self.decoder = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=decoder_embed_dim,
                nhead=self._decoder_heads(decoder_embed_dim),
                dim_feedforward=4 * decoder_embed_dim,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(decoder_depth)
        )
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.prediction = nn.Linear(
            decoder_embed_dim,
            in_channels * patch_size * patch_size,
        )
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)

    @staticmethod
    def _decoder_heads(embed_dim):
        for heads in (8, 4, 2, 1):
            if embed_dim % heads == 0:
                return heads
        raise ValueError("decoder_embed_dim must be positive")

    def _decoder_positions(self, grid_size, device, dtype):
        base_grid_size = self.encoder.base_grid_size
        position = self.decoder_pos_embed.reshape(
            1,
            base_grid_size,
            base_grid_size,
            -1,
        ).permute(0, 3, 1, 2)
        if grid_size != (base_grid_size, base_grid_size):
            position = F.interpolate(
                position,
                size=grid_size,
                mode="bicubic",
                align_corners=False,
            )
        return position.flatten(2).transpose(1, 2).to(device=device, dtype=dtype)

    def forward(self, images, resolution, return_details=False):
        patches, grid_size = self.encoder.patch_tokens(images)
        batch_size, num_patches, _ = patches.shape

        visible_count = min(
            num_patches - 1,
            max(1, int(num_patches * (1.0 - self.mask_ratio))),
        )
        noise = torch.rand(batch_size, num_patches, device=images.device)
        shuffled_indices = noise.argsort(dim=1)
        restore_indices = shuffled_indices.argsort(dim=1)
        mask = torch.ones(
            batch_size,
            num_patches,
            dtype=torch.bool,
            device=images.device,
        )
        mask.scatter_(1, shuffled_indices[:, :visible_count], False)

        encoder_positions = self.encoder.position_embeddings(
            grid_size,
            device=patches.device,
            dtype=patches.dtype,
        )
        positioned_patches = patches + encoder_positions
        visible_indices = shuffled_indices[:, :visible_count]
        visible_patches = positioned_patches.gather(
            1,
            visible_indices.unsqueeze(-1).expand(-1, -1, patches.shape[-1]),
        )
        encoded = self.encoder.encode_tokens(visible_patches)

        visible_decoder_tokens = self.decoder_embed(encoded)
        hidden_tokens = self.mask_token.expand(
            batch_size,
            num_patches - visible_count,
            -1,
        )
        decoder_tokens = torch.cat(
            (visible_decoder_tokens, hidden_tokens),
            dim=1,
        ).gather(
            1,
            restore_indices.unsqueeze(-1).expand(
                -1,
                -1,
                visible_decoder_tokens.shape[-1],
            ),
        )
        decoder_tokens = decoder_tokens + self._decoder_positions(
            grid_size,
            device=decoder_tokens.device,
            dtype=decoder_tokens.dtype,
        )
        for block in self.decoder:
            decoder_tokens = block(decoder_tokens)
        prediction = self.prediction(self.decoder_norm(decoder_tokens))

        target_raw = F.unfold(
            images,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        ).transpose(1, 2)

        B, N, _ = target_raw.shape
        t = target_raw.view(B, N, self.in_channels, -1)
        mean = t.mean(-1, keepdim=True)
        std = (t.var(-1, keepdim=True, unbiased=False) + 1e-6).sqrt()
        target = ((t - mean) / std).flatten(2)

        per_patch_loss = (prediction - target).square().mean(dim=-1)
        patch_mask = mask.flatten(1)
        loss_mask = patch_mask.to(dtype=per_patch_loss.dtype)
        loss = (per_patch_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1.0)
        if return_details:
            return {
                "loss": loss,
                "mask": patch_mask,
                "prediction": prediction,
                "target": target,
                "target_raw": target_raw,
                "encoder_features": encoded,
                "visible_indices": visible_indices,
            }
        return loss
