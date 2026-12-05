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

Optional convolutional spatial stem (use_spatial_stem=True, the default), run
on the RGB input in parallel with the ViT encoder:

    stem_s1                    [B, 24, 256, 256]
    stem_s2                    [B, 48, 128, 128]

The decoder concatenates stem_s2 when it reaches 128x128 and stem_s1 when it
reaches 256x256. The final 256 -> 512 stage has no skip, so the decoder cannot
bypass the ViT encoder. With use_spatial_stem=False the model is identical to
the earlier stemless host (same parameter names, same state dict keys).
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


def _conv_bn_gelu(input_channels: int, output_channels: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            input_channels, output_channels, kernel_size=3, stride=stride,
            padding=1, bias=False,
        ),
        nn.BatchNorm2d(output_channels),
        nn.GELU(),
    )


class SpatialStem(nn.Module):
    """Light 2-stage convolutional stem giving high-resolution edge features.

    [B, 3, 512, 512] -> (s1 [B, 24, 256, 256], s2 [B, 48, 128, 128]).
    """

    S1_CHANNELS = 24
    S2_CHANNELS = 48

    def __init__(self, input_channels: int = 3) -> None:
        super().__init__()
        self.stem_s1 = nn.Sequential(
            _conv_bn_gelu(input_channels, self.S1_CHANNELS, stride=2),
            _conv_bn_gelu(self.S1_CHANNELS, self.S1_CHANNELS, stride=1),
        )
        self.stem_s2 = nn.Sequential(
            _conv_bn_gelu(self.S1_CHANNELS, self.S2_CHANNELS, stride=2),
            _conv_bn_gelu(self.S2_CHANNELS, self.S2_CHANNELS, stride=1),
        )

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        stem_1 = self.stem_s1(images)  # [B, 24, 256, 256]
        stem_2 = self.stem_s2(stem_1)  # [B, 48, 128, 128]
        return stem_1, stem_2


class UpsampleStage(nn.Module):
    """Bilinear 2x upsample, optional skip concat, depthwise-separable block."""

    def __init__(
        self, input_channels: int, output_channels: int, skip_channels: int = 0
    ) -> None:
        super().__init__()
        self.upsample = nn.Upsample(
            scale_factor=2, mode="bilinear", align_corners=False
        )
        self.block = DepthwiseSeparableBlock(
            input_channels + skip_channels, output_channels
        )

    def forward(self, feature_map: Tensor, skip: Tensor | None = None) -> Tensor:
        # [B, C_in, H, W] (+ skip [B, C_skip, 2H, 2W]) -> [B, C_out, 2H, 2W]
        feature_map = self.upsample(feature_map)
        if skip is not None:
            feature_map = torch.cat((feature_map, skip), dim=1)
        return self.block(feature_map)


class ProgressiveUpsamplingDecoder(nn.Module):
    """[B, 768, 32, 32] -> [B, 1, 512, 512] with 4 light upsampling stages.

    With `use_spatial_stem`, stem_s2 (48 ch) is fused at 128x128 and stem_s1
    (24 ch) at 256x256, each before that stage's refinement block. The last
    stage (256 -> 512) never receives a skip.
    """

    def __init__(self, input_channels: int = 768, use_spatial_stem: bool = False) -> None:
        super().__init__()
        self.use_spatial_stem = use_spatial_stem
        s2 = SpatialStem.S2_CHANNELS if use_spatial_stem else 0
        s1 = SpatialStem.S1_CHANNELS if use_spatial_stem else 0
        self.projection = nn.Sequential(
            nn.Conv2d(input_channels, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
        )
        self.stages = nn.ModuleList(
            [
                UpsampleStage(256, 128),  # 32  -> 64
                UpsampleStage(128, 64, skip_channels=s2),  # 64  -> 128 (+ stem_s2)
                UpsampleStage(64, 32, skip_channels=s1),  # 128 -> 256 (+ stem_s1)
                UpsampleStage(32, 32),  # 256 -> 512, no skip
            ]
        )
        self.output_layer = nn.Conv2d(32, 1, kernel_size=1)

    def forward(
        self,
        feature_map: Tensor,
        stem_features: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        if self.use_spatial_stem and stem_features is None:
            raise ValueError("This decoder was built with the spatial stem and needs stem_features")
        stem_1, stem_2 = stem_features if self.use_spatial_stem else (None, None)
        feature_map = self.projection(feature_map)  # [B, 256, 32, 32]
        feature_map = self.stages[0](feature_map)  # [B, 128, 64, 64]
        feature_map = self.stages[1](feature_map, stem_2)  # [B, 64, 128, 128]
        feature_map = self.stages[2](feature_map, stem_1)  # [B, 32, 256, 256]
        feature_map = self.stages[3](feature_map)  # [B, 32, 512, 512]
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
        drop_path_rate: float = 0.1,
        use_spatial_stem: bool = True,
    ) -> None:
        super().__init__()
        import timm  # imported here so the module can be read without timm

        backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            img_size=IMAGE_SIZE,
            num_classes=0,
            drop_path_rate=drop_path_rate,
        )
        self.backbone_name = backbone_name
        self.drop_path_rate = drop_path_rate
        self.use_spatial_stem = use_spatial_stem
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

        # Distinct submodules, separate from the ViT encoder parameters.
        self.spatial_stem: SpatialStem | None = (
            SpatialStem(input_channels=3) if use_spatial_stem else None
        )
        self.decoder = ProgressiveUpsamplingDecoder(
            self.embed_dim, use_spatial_stem=use_spatial_stem
        )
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

    def forward_stem(self, images: Tensor) -> tuple[Tensor, Tensor] | None:
        """RGB -> (stem_s1 [B,24,256,256], stem_s2 [B,48,128,128]) or None."""
        if self.spatial_stem is None:
            return None
        return self.spatial_stem(images)

    def forward_decoder(
        self,
        spatial_tokens: Tensor,
        stem_features: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """[B, 1024, 768] (+ stem features) -> [B, 1, 512, 512] raw logits."""
        return self.decoder(self.tokens_to_feature_map(spatial_tokens), stem_features)

    def forward(self, images: Tensor) -> Tensor:
        stem_features = self.forward_stem(images)
        spatial_tokens, _ = self.forward_encoder(images)
        return self.forward_decoder(spatial_tokens, stem_features)

    def _head_parameter_ids(self) -> set[int]:
        modules = [self.decoder] + ([self.spatial_stem] if self.spatial_stem is not None else [])
        return {id(p) for module in modules for p in module.parameters()}

    def encoder_parameters(self) -> list[nn.Parameter]:
        """Parameters of the ViT encoder (patch embed, tokens, blocks, norm)."""
        head_ids = self._head_parameter_ids()
        return [p for p in self.parameters() if id(p) not in head_ids]

    def stem_decoder_parameters(self) -> list[nn.Parameter]:
        """Parameters of the spatial stem (if any) and the decoder."""
        head_ids = self._head_parameter_ids()
        return [p for p in self.parameters() if id(p) in head_ids]


if __name__ == "__main__":
    model = DenseViTSegmenter(pretrained=False)
    print(tuple(model(torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)).shape))

