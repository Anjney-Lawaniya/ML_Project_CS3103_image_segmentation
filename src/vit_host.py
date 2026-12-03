"""Dense ViT-B host with an explicit block loop and a light upsampling decoder.

Phase 2 host for Shannon-entropy token routing. This module is the dense
baseline only: no token pruning and no training logic live here.

Tensor shapes for a 512x512 input (patch size 16, so a 32x32 grid, N = 1024):

    image                      [B, 3, 512, 512]
    patch embedding            [B, 1024, 768]
    + CLS and positional emb.  [B, 1025, 768]   (CLS at index 0)
    after each of 12 blocks    [B, 1025, 768]
    final encoder LayerNorm    [B, 1025, 768]
    spatial tokens (no CLS)    [B, 1024, 768]
    feature map                [B, 768, 32, 32]
    decoder                    [B, 1, 512, 512]
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

IMAGE_SIZE = 512
PATCH_SIZE = 16
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE  # 32
NUM_PATCHES = GRID_SIZE * GRID_SIZE  # 1024


class DepthwiseSeparableBlock(nn.Module):
    """Depthwise 3x3 conv, pointwise 1x1 conv, BatchNorm, GELU."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            input_channels,
            input_channels,
            kernel_size=3,
            padding=1,
            groups=input_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(
            input_channels, output_channels, kernel_size=1, bias=False
        )
        self.normalization = nn.BatchNorm2d(output_channels)
        self.activation = nn.GELU()

    def forward(self, feature_map: Tensor) -> Tensor:
        # [B, C_in, H, W] -> [B, C_out, H, W]
        feature_map = self.depthwise(feature_map)
        feature_map = self.pointwise(feature_map)
        return self.activation(self.normalization(feature_map))


class UpsampleStage(nn.Module):
    """Bilinear 2x upsample followed by a depthwise-separable block."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.upsample = nn.Upsample(
            scale_factor=2, mode="bilinear", align_corners=False
        )
        self.block = DepthwiseSeparableBlock(input_channels, output_channels)

    def forward(self, feature_map: Tensor) -> Tensor:
        # [B, C_in, H, W] -> [B, C_out, 2H, 2W]
        return self.block(self.upsample(feature_map))


class ProgressiveUpsamplingDecoder(nn.Module):
    """[B, 768, 32, 32] -> [B, 1, 512, 512] with 4 light upsampling stages."""

    def __init__(self, input_channels: int = 768) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(input_channels, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )
        self.stages = nn.Sequential(
            UpsampleStage(256, 128),  # 32  -> 64
            UpsampleStage(128, 64),  # 64  -> 128
            UpsampleStage(64, 32),  # 128 -> 256
            UpsampleStage(32, 32),  # 256 -> 512 (32 channels kept)
        )
        self.output_layer = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, feature_map: Tensor) -> Tensor:
        feature_map = self.projection(feature_map)  # [B, 256, 32, 32]
        feature_map = self.stages(feature_map)  # [B, 32, 512, 512]
        return self.output_layer(feature_map)  # [B, 1, 512, 512] raw logits


class DenseViTSegmenter(nn.Module):
    """Plain ViT-B encoder with an explicit block loop plus a light decoder.

    The CLS token is carried through the blocks (it takes part in attention,
    as in the pretrained model) and is split off after the final LayerNorm,
    so the spatial tokens have shape [B, 1024, 768]. It is kept separate in
    `forward_encoder`'s second return value.
    """

    def __init__(
        self,
        backbone_name: str = "vit_base_patch16_224.mae",
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        import timm  # imported here so the module can be read without timm

        backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            img_size=IMAGE_SIZE,
            num_classes=0,
        )
        self.backbone_name = backbone_name
        self.embed_dim: int = backbone.embed_dim
        self.num_prefix_tokens: int = backbone.num_prefix_tokens

        # Stages of the timm ViT exposed as direct attributes.
        self.patch_embed = backbone.patch_embed
        self.cls_token = backbone.cls_token
        self.pos_embed = backbone.pos_embed
        self.pos_drop = backbone.pos_drop
        self.patch_drop = getattr(backbone, "patch_drop", nn.Identity())
        self.norm_pre = getattr(backbone, "norm_pre", nn.Identity())
        self.blocks = backbone.blocks
        self.norm = self._select_final_norm(backbone)

        self.decoder = ProgressiveUpsamplingDecoder(self.embed_dim)
        self._backbone_for_embedding = backbone  # only used for _pos_embed

    @staticmethod
    def _select_final_norm(backbone: nn.Module) -> nn.Module:
        """Return the encoder's final LayerNorm.

        timm MAE ViTs use `norm=Identity` plus `fc_norm=LayerNorm` (for global
        average pooling). Reuse whichever is a real LayerNorm; if neither is,
        create a fresh one so the encoder always ends in a LayerNorm.
        """
        for name in ("norm", "fc_norm"):
            candidate = getattr(backbone, name, None)
            if isinstance(candidate, nn.LayerNorm):
                return candidate
        return nn.LayerNorm(backbone.embed_dim, eps=1e-6)

    def embed_tokens(self, images: Tensor) -> Tensor:
        """Patch embedding plus CLS and positional embedding.

        [B, 3, 512, 512] -> [B, 1025, 768] with the CLS token at index 0.
        """
        tokens = self.patch_embed(images)  # [B, 32, 32, 768] or [B, 1024, 768]
        tokens = self._backbone_for_embedding._pos_embed(tokens)  # [B, 1025, 768]
        tokens = self.patch_drop(tokens)
        return self.norm_pre(tokens)

    def forward_encoder(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Run all 12 blocks explicitly.

        Returns (spatial_tokens [B, 1024, 768], cls_token [B, 1, 768]).
        """
        tokens = self.embed_tokens(images)  # [B, 1025, 768]
        for block_idx, blk in enumerate(self.blocks):
            # PR #3 can insert entropy token pruning after intermediate
            # blocks here (block_idx is available for that purpose).
            tokens = blk(tokens)  # [B, N_current, 768]
        tokens = self.norm(tokens)  # final encoder LayerNorm
        cls_token = tokens[:, : self.num_prefix_tokens]  # [B, 1, 768]
        spatial_tokens = tokens[:, self.num_prefix_tokens :]  # [B, 1024, 768]
        return spatial_tokens, cls_token

    @staticmethod
    def tokens_to_feature_map(spatial_tokens: Tensor) -> Tensor:
        """[B, 1024, 768] -> [B, 768, 32, 32]."""
        batch_size, num_tokens, channels = spatial_tokens.shape
        grid = int(round(num_tokens**0.5))
        if grid * grid != num_tokens:
            raise ValueError(f"Token count {num_tokens} is not a square grid")
        return spatial_tokens.transpose(1, 2).reshape(
            batch_size, channels, grid, grid
        )

    def forward_decoder(self, spatial_tokens: Tensor) -> Tensor:
        """[B, 1024, 768] -> [B, 1, 512, 512] raw logits."""
        return self.decoder(self.tokens_to_feature_map(spatial_tokens))

    def forward(self, images: Tensor) -> Tensor:
        spatial_tokens, _ = self.forward_encoder(images)
        return self.forward_decoder(spatial_tokens)

    def encoder_parameters(self) -> list[nn.Parameter]:
        """Parameters of the ViT encoder (patch embed, tokens, blocks, norm)."""
        decoder_ids = {id(p) for p in self.decoder.parameters()}
        return [p for p in self.parameters() if id(p) not in decoder_ids]


if __name__ == "__main__":
    model = DenseViTSegmenter(pretrained=False)
    print(tuple(model(torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)).shape))
