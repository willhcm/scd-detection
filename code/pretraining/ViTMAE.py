import torch
import torch.nn as nn
import torch.nn.functional as F

from modelling.ViT import ViTEncoder


class ViTMAE(nn.Module):
    """Masked patch reconstruction pretraining for the detector's ViT encoder."""

    def __init__(
        self,
        in_channels=4,
        image_size=512,
        patch_size=16,
        embed_dim=192,
        depth=12,
        num_heads=3,
        drop_path_rate=0.0,
        mask_ratio=0.6,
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
                decoder_embed_dim,
            )
        )

        self.resolution_encoder = nn.Sequential(
            nn.Linear(1, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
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

        # Encode spatial resolution.
        resolution = torch.as_tensor(
            resolution,
            device=images.device,
            dtype=images.dtype
        ).reshape(batch_size, 1)
        if not torch.isfinite(resolution).all():
            raise ValueError("Resolution conditioning must contain only finite values.")
        if (resolution < 0).any() or (resolution > 1).any():
            raise ValueError("Resolution conditioning must be normalized to [0, 1].")

        resolution_embedding = self.resolution_encoder(resolution)

        # Add resolution conditioning to every patch.
        patches = patches + resolution_embedding.unsqueeze(1)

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
        target = target_raw
        if self.norm_pix_loss:
            target_mean = target_raw.mean(dim=-1, keepdim=True)
            target_std = torch.sqrt(
                target_raw.var(dim=-1, keepdim=True, unbiased=False) + 1e-6
            )
            target = (target_raw - target_mean) / target_std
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
                "encoder_features": encoded,
                "visible_indices": visible_indices,
            }
        return loss
