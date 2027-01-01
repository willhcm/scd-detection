import torch
import torch.nn as nn
import torch.nn.functional as F

def create_convnextv2_encoder(in_channels: int = 4, size: str = 'tiny') -> nn.Module:
    """Create a ConvNeXt V2 feature encoder.

    Args:
        in_channels: Number of input image bands.
        size: ConvNeXt V2 model variant.

    Returns:
        Feature-extracting ConvNeXt V2 model.
    """
    import timm

    return timm.create_model(
        f"convnextv2_{size}",
        pretrained=False,
        in_chans=in_channels,
        features_only=True,
        out_indices=(0, 1, 2, 3),
    )


class ConvNeXtV2DecoderBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        """Build a ConvNeXt V2 decoder block."""
        super().__init__()
        self.dwconv = nn.Conv2d(
            channels,
            channels,
            kernel_size=7,
            padding=3,
            groups=channels)
        
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.pwconv1 = nn.Linear(channels, channels * 4)
        self.act = nn.GELU()
        self.grn_gamma = nn.Parameter(torch.zeros(1, 1, 1, channels * 4))
        self.grn_beta = nn.Parameter(torch.zeros(1, 1, 1, channels * 4))
        self.pwconv2 = nn.Linear(channels * 4, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the decoder block to a feature map.

        Args:
            x: Input feature map.

        Returns:
            Residual feature map after decoder processing.
        """
        residual = x
        x = self.dwconv(x).permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.act(self.pwconv1(x))
        response = torch.linalg.vector_norm(x, ord=2, dim=(1, 2), keepdim=True)
        response = response / (response.mean(dim=-1, keepdim=True) + 1e-6)
        x = x + self.grn_gamma * (x * response) + self.grn_beta
        x = self.pwconv2(x).permute(0, 3, 1, 2)
        return residual + x


class ConvNeXtV2FCMAE(nn.Module):
    """Masked-image reconstruction pretraining for the ConvNeXt V2 encoder. Uses dense, not sparse, convolutions."""

    def __init__(
        self,
        in_channels: int = 4,
        patch_size: int = 32,
        mask_ratio: float = 0.6,
        decoder_embed_dim: int = 512,
        decoder_depth: int = 1,
        norm_pix_loss: bool = True,
        size: str = 'tiny') -> None:
        """Initialize the masked-reconstruction model.

        Args:
            in_channels: Number of input image bands.
            patch_size: Side length of each masked patch.
            mask_ratio: Fraction of patches masked during training.
            decoder_embed_dim: Decoder feature width.
            decoder_depth: Number of decoder blocks.
            norm_pix_loss: Whether to normalize target patches.
            size: ConvNeXt V2 encoder variant.
        """
        
        super().__init__()
        if patch_size != 32:
            raise ValueError("ConvNeXtV2Tiny FCMAE requires patch_size=32.")
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError("mask_ratio must be greater than 0 and less than 1.")
        if decoder_depth < 1:
            raise ValueError("decoder_depth must be at least one.")

        self.in_channels = in_channels
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.norm_pix_loss = norm_pix_loss
        self.encoder = create_convnextv2_encoder(in_channels, size=size)
        encoder_channels = self.encoder.feature_info.channels()[-1]

        self.decoder_proj = nn.Conv2d(
            encoder_channels,
            decoder_embed_dim,
            kernel_size=1)
        
        self.mask_token = nn.Parameter(torch.zeros(1, decoder_embed_dim, 1, 1))
        nn.init.normal_(self.mask_token, std=0.02)
        self.decoder = nn.Sequential(
            *(ConvNeXtV2DecoderBlock(decoder_embed_dim) for _ in range(decoder_depth))
        )
        self.pred = nn.Conv2d(
            decoder_embed_dim,
            in_channels * patch_size * patch_size,
            kernel_size=1,
        )

    def _patch_mask(self, images: torch.Tensor) -> torch.Tensor:
        """Sample a spatial mask for input image patches."""
        batch, _, height, width = images.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"Input height and width must be multiples of {self.patch_size}."
            )
        grid_height = height // self.patch_size
        grid_width = width // self.patch_size
        num_patches = grid_height * grid_width
        if num_patches < 2:
            raise ValueError("Input must contain at least two mask patches.")
        num_visible = min(
            num_patches - 1,
            max(1, int(num_patches * (1.0 - self.mask_ratio))),
        )
        noise = torch.rand(batch, num_patches, device=images.device)
        shuffled_indices = noise.argsort(dim=1)
        mask = torch.ones(
            batch,
            num_patches,
            dtype=torch.bool,
            device=images.device,
        )
        mask.scatter_(1, shuffled_indices[:, :num_visible], False)
        return mask.reshape(batch, 1, grid_height, grid_width)

    def _predict_patches(
        self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Decode feature maps into flattened patch predictions."""
        batch, _, grid_height, grid_width = features.shape
        mask = mask.to(dtype=features.dtype)
        x = self.decoder_proj(features)
        mask_token = self.mask_token.expand(batch, -1, grid_height, grid_width)
        x = x * (1.0 - mask) + mask_token * mask
        x = self.pred(self.decoder(x))
        x = x.reshape(
            batch,
            self.in_channels,
            self.patch_size,
            self.patch_size,
            grid_height,
            grid_width,
        )
        return x.permute(0, 4, 5, 1, 2, 3).reshape(
            batch,
            grid_height * grid_width,
            self.in_channels * self.patch_size * self.patch_size,
        )

    def forward(
        self, images: torch.Tensor, return_details: bool = False) -> torch.Tensor | dict[str, torch.Tensor]:
        """Compute masked-patch reconstruction loss.

        Args:
            images: Batch of input images.
            return_details: Whether to return intermediate tensors with the loss.

        Returns:
            The scalar loss, or a dictionary containing the loss and patch details.
        """
        mask = self._patch_mask(images)
        pixel_mask = mask.repeat_interleave(
            self.patch_size,
            dim=2,
        ).repeat_interleave(self.patch_size, dim=3)
        encoded = self.encoder(
            images * (1.0 - pixel_mask.to(images.dtype))
        )[-1]
        prediction = self._predict_patches(encoded, mask)
        target_raw = F.unfold(
            images,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        ).transpose(1, 2)

        target = target_raw
        if self.norm_pix_loss:
            t = target_raw.unflatten(-1, (self.in_channels, -1))
            var, mean = torch.var_mean(t, dim=-1, correction=0, keepdim=True)
            target = ((t - mean) / (var + 1e-6).sqrt()).flatten(2)
        elif return_details:
            target_mean = torch.zeros_like(target_raw[..., :1])
            target_std = torch.ones_like(target_raw[..., :1])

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
                "target_mean": target_mean,
                "target_std": target_std,
                "encoder_features": encoded}
        
        return loss
