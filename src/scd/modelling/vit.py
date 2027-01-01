from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch import Tensor

class DropPath(nn.Module):
    def __init__(self, probability: float = 0.0) -> None:
        """Initialize stochastic depth with a per-sample drop probability."""
        super().__init__()
        if not 0.0 <= probability < 1.0:
            raise ValueError("drop-path probability must be in [0, 1)")
        self.probability = probability

    def forward(self, x: Tensor) -> Tensor:
        """Apply stochastic depth to a batch of features.

        Args:
            x: Batched feature tensor.

        Returns:
            Features after stochastic-depth scaling.
        """
        if not self.training or self.probability == 0.0:
            return x
        keep = 1.0 - self.probability
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep


class DropPathTransformerEncoderLayer(nn.TransformerEncoderLayer):
    def __init__(
        self,
        *args: Any,
        drop_path_rate: float = 0.0,
        dropout: float = 0.0,
        **kwargs: Any) -> None:
        """Add stochastic depth to a transformer encoder layer."""
        super().__init__(*args, dropout=dropout, **kwargs)
        self.drop_path_attention = DropPath(drop_path_rate)
        self.drop_path_mlp = DropPath(drop_path_rate)

    def _sa_block(
        self,
        x: Tensor,
        attn_mask: Tensor | None,
        key_padding_mask: Tensor | None,
        is_causal: bool = False) -> Tensor:
        """Run self-attention and apply its stochastic-depth layer."""
        out = super()._sa_block(x, attn_mask, key_padding_mask, is_causal=is_causal)
        return self.drop_path_attention(out)

    def _ff_block(self, x: Tensor) -> Tensor:
        """Run the feed-forward block and apply stochastic depth."""
        return self.drop_path_mlp(super()._ff_block(x))


def window_partition(x: Tensor, window: int) -> Tensor:
    """Split a padded feature grid into flattened attention windows.

    Args:
        x: Feature grid in batch/height/width/channel order.
        window: Window width and height in patches.

    Returns:
        Flattened batch of attention windows.
    """
    # (B, H, W, C) -> (B * num_windows, window * window, C), H and W already padded
    b, h, w, c = x.shape
    x = x.reshape(b, h // window, window, w // window, window, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, window * window, c)


def window_unpartition(
    x: Tensor, window: int, batch: int, h: int, w: int) -> Tensor:
    """Restore flattened windows to a batched spatial feature grid.

    Args:
        x: Flattened window features.
        window: Window width and height in patches.
        batch: Original batch size.
        h: Padded grid height.
        w: Padded grid width.

    Returns:
        Reconstructed feature grid.
    """
    c = x.shape[-1]
    x = x.reshape(batch, h // window, w // window, window, window, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(batch, h, w, c)


def run_windowed(
    block: nn.Module, tokens: Tensor, grid_size: tuple[int, int], window: int) -> Tensor:
    """Apply one transformer block independently to padded local windows.

    Args:
        block: Transformer block to run.
        tokens: Input sequence of patch tokens.
        grid_size: Height and width of the token grid.
        window: Local attention window size.

    Returns:
        Transformed patch sequence.
    """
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
    """Plain ViT with windowed attention, except for four evenly spaced blocks that attend globally.

    Returns a single feature map from the last block.
    """

    def __init__(
        self,
        in_channels: int = 4,
        image_size: int = 800,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        window_size: int = 16,
        drop_path_rate: float = 0.1) -> None:
        """Initialize the windowed Vision Transformer encoder.

        Args:
            in_channels: Number of input image bands.
            image_size: Nominal input width and height in pixels.
            patch_size: Side length of each image patch.
            embed_dim: Transformer embedding width.
            depth: Number of transformer blocks.
            num_heads: Number of attention heads per block.
            window_size: Local attention window width.
            drop_path_rate: Maximum stochastic-depth probability.
        """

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

    def patch_tokens(self, images: Tensor) -> tuple[Tensor, tuple[int, int]]:
        """Project images into patch tokens and report their grid dimensions.

        Args:
            images: Batched input images.

        Returns:
            Patch tokens and their two-dimensional grid size.
        """
        if images.shape[-2] % self.patch_size or images.shape[-1] % self.patch_size:
            raise ValueError(f"Input height and width must be multiples of {self.patch_size}.")
        features = self.patch_embed(images)
        return features.flatten(2).transpose(1, 2), features.shape[-2:]

    def position_embeddings(
        self, grid_size: tuple[int, int], device: torch.device, dtype: torch.dtype) -> Tensor:
        """Interpolate and return positional embeddings for a patch grid.

        Args:
            grid_size: Height and width of the patch grid.
            device: Device for the returned tensor.
            dtype: Data type for the returned tensor.

        Returns:
            Position embedding tensor for the requested grid.
        """
        n = self.base_grid_size
        pos = self.pos_embed.reshape(1, n, n, self.embed_dim).permute(0, 3, 1, 2)
        if tuple(grid_size) != (n, n):
            pos = F.interpolate(pos, size=grid_size, mode="bicubic", align_corners=False)
        return pos.flatten(2).transpose(1, 2).to(device=device, dtype=dtype)

    def run_block(
        self,
        block: nn.Module,
        tokens: Tensor,
        grid_size: tuple[int, int] | None,
        window: int) -> Tensor:
        """Run a transformer block, using checkpointing during training.

        Args:
            block: Transformer block to execute.
            tokens: Input sequence of patch tokens.
            grid_size: Optional spatial grid dimensions.
            window: Local attention window size, or zero for global attention.

        Returns:
            Encoded patch tokens.
        """
        def call(x: Tensor) -> Tensor:
            """Apply local-window or global attention to the tokens."""
            if window:
                return run_windowed(block, x, grid_size, window)
            return block(x)

        if self.training and torch.is_grad_enabled():
            return checkpoint(call, tokens, use_reentrant=False)
        return call(tokens)

    def to_map(self, tokens: Tensor, grid_size: tuple[int, int]) -> Tensor:
        """Reshape encoded tokens into a spatial feature map.

        Args:
            tokens: Encoded token sequence.
            grid_size: Height and width of the token grid.

        Returns:
            Feature map with channels before spatial dimensions.
        """
        return tokens.transpose(1, 2).reshape(tokens.shape[0], self.embed_dim, *grid_size)

    def encode_tokens(self, tokens: Tensor) -> Tensor:
        """Encode an existing token sequence with global attention.

        Args:
            tokens: Visible patch tokens.

        Returns:
            Normalized encoded tokens.
        """
        # used by MAE: visible tokens only, so no grid and global attention
        for block in self.blocks:
            tokens = self.run_block(block, tokens, grid_size=None, window=0)
        return self.norm(tokens)

    def forward(self, images: Tensor) -> Tensor:
        """Encode images and return the final spatial feature map.

        Args:
            images: Batched input images.

        Returns:
            Final encoder feature map.
        """
        tokens, grid_size = self.patch_tokens(images)
        tokens = tokens + self.position_embeddings(grid_size, tokens.device, tokens.dtype)

        for i, block in enumerate(self.blocks):
            window = 0 if i in self.global_blocks else self.window_size
            tokens = self.run_block(block, tokens, grid_size, window)

        map = self.to_map(self.norm(tokens), grid_size)

        return map

class ViTMAE(nn.Module):
    """Masked patch reconstruction pretraining for the ViT encoder."""

    def __init__(
        self,
        in_channels: int = 4,
        image_size: int = 800,
        patch_size: int = 16,
        embed_dim: int = 192,
        depth: int = 12,
        num_heads: int = 3,
        drop_path_rate: float = 0.1,
        mask_ratio: float = 0.6,
        decoder_embed_dim: int = 256,
        decoder_depth: int = 4,
        norm_pix_loss: bool = True) -> None:
        """Initialize the masked patch-reconstruction model.

        Args:
            in_channels: Number of input image bands.
            image_size: Nominal input width and height in pixels.
            patch_size: Side length of each image patch.
            embed_dim: Encoder embedding width.
            depth: Number of encoder blocks.
            num_heads: Encoder attention heads.
            drop_path_rate: Maximum encoder stochastic-depth probability.
            mask_ratio: Fraction of patches masked during training.
            decoder_embed_dim: Decoder embedding width.
            decoder_depth: Number of decoder blocks.
            norm_pix_loss: Whether to normalize target patches.
        """
        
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
    def _decoder_heads(embed_dim: int) -> int:
        """Choose the largest supported attention-head count for a width."""
        for heads in (8, 4, 2, 1):
            if embed_dim % heads == 0:
                return heads
        raise ValueError("decoder_embed_dim must be positive")

    def _decoder_positions(
        self, grid_size: tuple[int, int], device: torch.device, dtype: torch.dtype) -> Tensor:
        """Interpolate decoder positional embeddings for a patch grid."""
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

    def forward(
        self, images: Tensor, resolution: Tensor, return_details: bool = False) -> Tensor | dict[str, Tensor]:
        """Compute masked-patch reconstruction loss.

        Args:
            images: Batch of input images.
            resolution: Per-image resolution features supplied by the data loader.
            return_details: Whether to include intermediate tensors in the result.

        Returns:
            The scalar loss or a dictionary of loss and reconstruction tensors.
        """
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
