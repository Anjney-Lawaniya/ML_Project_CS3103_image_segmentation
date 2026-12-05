"""Entropy-gated dense ViT-B: multi-stage Shannon-entropy token halting.

`EntropyViTSegmenter` subclasses `DenseViTSegmenter` and reuses its patch
embedding, 12 blocks, final norm, spatial stem and decoder unchanged, so its
state dict is the dense state dict plus `aux_heads.*`. A dense checkpoint
(`checkpoints/dense_vit_best.pt`) loads with `load_dense_checkpoint`; only the
`aux_heads` keys are missing.

Layout (0-indexed blocks 0..11, 512x512 input, 32x32 = 1024 spatial tokens
plus one CLS token at sequence index 0):

    blocks 0..2    dense
    after block 2  gate stage 1 (aux head on tokens, binary Shannon entropy)
    blocks 3..5    only still-active tokens are updated
    after block 5  gate stage 2
    blocks 6..8    ...
    after block 8  gate stage 3
    blocks 9..10   ...
    block 11       dense on all 1024 tokens (Last-Layer Fusion)
    final norm -> [B, 768, 32, 32] -> spatial stem + decoder -> [B, 1, 512, 512]

Gate rule: a token stays active iff entropy H > tau (uncertain tokens keep
being refined; confident tokens halt). Halting is monotonic: once halted, a
token's features stay frozen until Last-Layer Fusion.

Two execution paths with identical math
---------------------------------------
Training path (self.training or physical_pruning=False): full [B, 1025, 768]
sequence, STE-gated masks, a masked attention that hides halted keys, and
`x = m * x_updated + (1 - m) * x` to freeze halted tokens.

Inference path (eval and physical_pruning=True): halted tokens are physically
removed from the sequence ([B, 1 + K_max, 768], padded when batch items keep
different counts), so FLOPs and latency really drop.

The CLS token
-------------
CLS is always a key for active tokens and is updated like an active token, with
one exception: for a sample with ZERO active spatial tokens, CLS is frozen too
(both paths). That is what lets the inference path skip blocks entirely in the
0% case while staying numerically equal to the masked path.

Details worth knowing
---------------------
* STE: forward value of every stage mask is exactly the hard 0/1 decision
  (`hard + (H - H.detach())`); backward flows through the entropy H to the aux
  head. The attention key mask uses `active_mask.detach() > 0.5`.
* aux head input: a parameter-free LayerNorm of the residual-stream tokens
  (`aux_input_norm=True`), then `nn.Linear(768, 1)` (769 params per stage).
* Aux logits / entropies for tokens that halted at an earlier stage are
  recomputed on the training path (frozen features, new head). On the physical
  path they are not recomputed; the value from the stage where the token
  halted is carried forward in the returned maps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import torch
import torch.nn.functional as functional
from torch import Tensor, nn

from src.vit_host import NUM_PATCHES, DenseViTSegmenter

ROUTING_MODES = ("entropy", "random", "inverted_confidence")


def binary_shannon_entropy(logits: Tensor, eps: float = 1e-6) -> Tensor:
    """Binary Shannon entropy in bits of sigmoid(logits). [B, N] -> [B, N].

    Computed in FP32 with p clamped to [eps, 1 - eps], result clamped to [0, 1].
    """
    p = torch.sigmoid(logits.float()).clamp(eps, 1.0 - eps)
    entropy = -(p * torch.log2(p) + (1.0 - p) * torch.log2(1.0 - p))
    return entropy.clamp(0.0, 1.0)


@dataclass
class EntropyViTOutput:
    """Structured output of `EntropyViTSegmenter.forward(..., return_aux=True)`."""

    logits: Tensor  # [B, 1, 512, 512]
    aux_logits: list[Tensor] = field(default_factory=list)  # each [B, 1, 32, 32]
    stage_masks: list[Tensor] = field(default_factory=list)  # each [B, 1024], cumulative, STE on the training path
    stage_entropies: list[Tensor] = field(default_factory=list)  # each [B, 1024]
    active_ratio_per_stage: list[float] = field(default_factory=list)  # after blocks 2, 5, 8
    mean_active_ratio: float = 1.0  # mean over the pruned intermediate blocks (3..10)
    block_active_ratios: list[float] = field(default_factory=list)  # one per pruned intermediate block

    def __getitem__(self, key: str):  # dict-style access
        return getattr(self, key)


class EntropyViTSegmenter(DenseViTSegmenter):
    """Dense ViT-B host with multi-stage parameter-free entropy token halting."""

    def __init__(
        self,
        backbone_name: str = "vit_base_patch16_224.mae",
        pretrained: bool = False,
        drop_path_rate: float = 0.1,
        use_spatial_stem: bool = True,
        prune_after_blocks: Sequence[int] = (2, 5, 8),
        tau: float = 0.0,
        routing_mode: str = "entropy",
        physical_pruning: bool = True,
        last_layer_fusion: bool = True,
        aux_input_norm: bool = True,
    ) -> None:
        super().__init__(
            backbone_name=backbone_name,
            pretrained=pretrained,
            drop_path_rate=drop_path_rate,
            use_spatial_stem=use_spatial_stem,
        )
        depth = len(self.blocks)
        stages = tuple(sorted(int(b) for b in prune_after_blocks))
        if len(set(stages)) != len(stages):
            raise ValueError("prune_after_blocks must not contain duplicates")
        if any(b < 0 or b > depth - 2 for b in stages):
            raise ValueError(f"prune_after_blocks must lie in [0, {depth - 2}], got {stages}")
        if routing_mode not in ROUTING_MODES:
            raise ValueError(f"routing_mode must be one of {ROUTING_MODES}")
        self.prune_after_blocks = stages
        self.tau = float(tau)
        self.routing_mode = routing_mode
        self.physical_pruning = physical_pruning
        self.last_layer_fusion = last_layer_fusion
        self.aux_input_norm = aux_input_norm
        # One tiny linear head per stage: embed_dim + 1 = 769 parameters each.
        self.aux_heads = nn.ModuleList([nn.Linear(self.embed_dim, 1) for _ in stages])

    # ------------------------------------------------------------------ #
    # Warm start
    # ------------------------------------------------------------------ #
    def load_dense_checkpoint(self, checkpoint_path: str, map_location="cpu"):
        """Load a `train_vit.py` dense checkpoint; only `aux_heads.*` may be missing.

        Returns (missing_keys, unexpected_keys). Raises if anything other than
        the aux heads is missing or if there are unexpected keys (for example a
        checkpoint trained with a different --no-spatial-stem setting).
        """
        state = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
        state_dict = state["model_state_dict"] if "model_state_dict" in state else state
        result = self.load_state_dict(state_dict, strict=False)
        missing = list(result.missing_keys)
        unexpected = list(result.unexpected_keys)
        bad_missing = [key for key in missing if not key.startswith("aux_heads.")]
        if bad_missing or unexpected:
            raise RuntimeError(
                "Dense checkpoint does not match this model "
                f"(is use_spatial_stem the same as in training?). "
                f"missing={bad_missing[:6]} unexpected={unexpected[:6]}"
            )
        return missing, unexpected

    # ------------------------------------------------------------------ #
    # Gate helpers
    # ------------------------------------------------------------------ #
    def _aux_logits(self, stage: int, tokens: Tensor) -> Tensor:
        """Auxiliary road logits from spatial tokens. [B, K, C] -> [B, K] (FP32)."""
        features = tokens
        if self.aux_input_norm:
            features = functional.layer_norm(features, (features.shape[-1],))
        return self.aux_heads[stage](features).squeeze(-1).float()

    def _route(
        self,
        entropy: Tensor,
        tau: float,
        valid: Optional[Tensor],
        forced: Optional[Tensor],
    ) -> Tensor:
        """Hard keep decision [B, K] (float 0/1) for the given tokens.

        entropy: keep iff H > tau (tau <= 0 keeps everything, tau >= 1 nothing).
        random: exactly the same per-sample keep count as the entropy rule,
            chosen uniformly at random (not reproducible across the two
            execution paths).
        inverted_confidence: keeps, per sample, the same number of tokens as the
            entropy rule but the LOWEST-entropy (most confident) ones.
        forced: an explicit [B, K] mask that overrides the rule.
        `valid` marks real (non-padding) tokens on the physical path.
        """
        if valid is None:
            valid = torch.ones_like(entropy, dtype=torch.bool)
        if forced is not None:
            return (forced.bool() & valid).float()
        if tau <= 0.0:
            entropy_keep = torch.ones_like(valid)
        elif tau >= 1.0:
            entropy_keep = torch.zeros_like(valid)
        else:
            entropy_keep = entropy > tau
        if self.routing_mode == "entropy":
            keep = entropy_keep
        else:
            # inverted_confidence and random: strictly per-sample budget-matched to the
            # entropy rule. k_b = number of valid tokens the entropy rule keeps for sample b.
            k_b = (entropy_keep & valid).sum(dim=1, keepdim=True)  # [B, 1]
            if self.routing_mode == "inverted_confidence":
                score = entropy.detach().float()  # lowest entropy (most confident) first
            else:
                score = torch.rand_like(entropy, dtype=torch.float32)
            score = score.masked_fill(~valid, 2.0)  # invalid tokens rank last
            rank = score.argsort(dim=1).argsort(dim=1)
            keep = rank < k_b
        return (keep & valid).float()

    @staticmethod
    def _stage_forced(
        forced_keep_masks: Optional[Sequence[Tensor] | Tensor], stage: int
    ) -> Optional[Tensor]:
        """Forced [B, 1024] keep mask for a stage (a single tensor applies to all)."""
        if forced_keep_masks is None:
            return None
        if isinstance(forced_keep_masks, Tensor):
            return forced_keep_masks
        return forced_keep_masks[stage]

    # ------------------------------------------------------------------ #
    # Masked block (training path and padded physical path)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _run_block_masked(blk: nn.Module, x: Tensor, key_keep: Tensor) -> Tensor:
        """One timm ViT block whose attention hides halted tokens as keys.

        x: [B, 1 + N, C] with CLS first. key_keep: [B, N] bool, True for tokens
        that may be attended to (CLS is always a valid key). Every query may
        always attend to itself (diagonal), so a row can never be fully masked
        and softmax cannot produce NaN. The mask is always built on the device,
        so this function never synchronizes with the CPU. The outputs of halted or padded
        queries are meaningless and are discarded by the caller.

        Mirrors timm Block.forward: x + drop_path1(ls1(attn(norm1(x)))), then
        x + drop_path2(ls2(mlp(norm2(x)))). The attention follows
        timm Attention.forward: qkv -> q_norm/k_norm -> SDPA -> optional
        norm -> optional gate -> proj -> proj_drop.
        """
        attention = blk.attn
        batch, length, channels = x.shape
        num_heads = attention.num_heads
        head_dim = getattr(attention, "head_dim", channels // num_heads)
        attn_dim = num_heads * head_dim

        normed = blk.norm1(x)
        gate = None
        if getattr(attention, "gate", None) is not None:
            gate = attention.gate(normed).sigmoid()
        qkv = attention.qkv(normed).reshape(batch, length, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)  # each [B, heads, L, head_dim]
        query = attention.q_norm(query)
        key = attention.k_norm(key)

        # Always build the boolean mask on the device (no .all() check, no CPU sync).
        key_valid = torch.cat((key_keep.new_ones(batch, 1), key_keep), dim=1)  # [B, L]
        eye = torch.eye(length, dtype=torch.bool, device=x.device)
        attn_mask = key_valid[:, None, None, :] | eye[None, None]  # [B, 1, L, L]
        attended = functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=attention.attn_drop.p if blk.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, length, attn_dim)
        attended = getattr(attention, "norm", nn.Identity())(attended)
        if gate is not None:
            attended = attended * gate
        attended = attention.proj_drop(attention.proj(attended))

        x = x + blk.drop_path1(blk.ls1(attended))
        x = x + blk.drop_path2(blk.ls2(blk.mlp(blk.norm2(x))))
        return x

    # ------------------------------------------------------------------ #
    # Encoder: training (masked) path
    # ------------------------------------------------------------------ #
    def _encode_masked(self, images: Tensor, tau: float, forced, keep_aux: bool):
        tokens = self.embed_tokens(images)  # [B, 1025, C]
        batch = tokens.shape[0]
        last = len(self.blocks) - 1
        active_mask = tokens.new_ones(batch, NUM_PATCHES, dtype=torch.float32)
        gated = False
        info = {"aux": [], "masks": [], "entropies": [], "stage_ratio": [], "block_ratio": []}
        stage_index = 0
        for block_idx, blk in enumerate(self.blocks):
            if block_idx == last and self.last_layer_fusion:
                tokens = blk(tokens)  # Last-Layer Fusion: dense on all tokens
            elif gated:
                key_keep = active_mask.detach() > 0.5  # [B, N] bool
                updated = self._run_block_masked(blk, tokens, key_keep)
                cls_active = key_keep.any(dim=1, keepdim=True).to(tokens.dtype)  # [B, 1]
                keep = torch.cat((cls_active, active_mask.to(tokens.dtype)), dim=1).unsqueeze(-1)
                tokens = keep * updated + (1.0 - keep) * tokens  # freeze halted tokens
                info["block_ratio"].append(key_keep.float().mean().detach())
            else:
                tokens = blk(tokens)
            if block_idx in self.prune_after_blocks:
                aux_logits = self._aux_logits(stage_index, tokens[:, 1:])  # [B, 1024]
                entropy = binary_shannon_entropy(aux_logits)
                hard = self._route(entropy, tau, None, self._stage_forced(forced, stage_index))
                stage_ste = hard + (entropy - entropy.detach())  # value == hard, grad via H
                active_mask = active_mask * stage_ste  # monotonic
                gated = True
                if keep_aux:
                    info["aux"].append(aux_logits.reshape(batch, 1, 32, 32))
                    info["masks"].append(active_mask)
                    info["entropies"].append(entropy)
                    info["stage_ratio"].append((active_mask.detach() > 0.5).float().mean())
                stage_index += 1
        return tokens, info

    # ------------------------------------------------------------------ #
    # Encoder: inference (physical slicing) path
    # ------------------------------------------------------------------ #
    @staticmethod
    def _write_buffer(
        buffer: Tensor, spatial: Tensor, indices: Tensor, valid: Optional[Tensor], uniform: bool
    ) -> None:
        """buffer[b, indices[b, k]] = spatial[b, k], without any CPU sync.

        buffer is [B, NUM_PATCHES + 1, C]; slot NUM_PATCHES is a trash slot that
        absorbs padded entries (valid == False) when the batch is not uniform.
        """
        channels = buffer.shape[-1]
        if not uniform and valid is not None:
            indices = torch.where(valid, indices, torch.full_like(indices, NUM_PATCHES))
        buffer.scatter_(1, indices.unsqueeze(-1).expand(-1, -1, channels), spatial.to(buffer.dtype))

    def _encode_physical(self, images: Tensor, tau: float, forced, keep_aux: bool):
        tokens = self.embed_tokens(images)  # [B, 1025, C]
        info = {"aux": [], "masks": [], "entropies": [], "stage_ratio": [], "block_ratio": []}
        # Dense bypass: nothing can be halted, so run the plain block loop.
        if tau <= 0.0 and forced is None and self.routing_mode == "entropy" and not keep_aux:
            for blk in self.blocks:
                tokens = blk(tokens)
            return tokens, info

        batch, _, channels = tokens.shape
        device = tokens.device
        last = len(self.blocks) - 1
        indices: Optional[Tensor] = None  # [B, K] spatial index of each active token
        valid: Optional[Tensor] = None  # [B, K] False for padding; None when uniform
        buffer: Optional[Tensor] = None  # [B, 1024 + 1, C]; last slot is the trash slot
        sliced = False
        uniform, current_ratio = True, 1.0
        aux_buffer = torch.zeros(batch, NUM_PATCHES + 1, device=device) if keep_aux else None
        stage_index = 0

        def restore(sequence: Tensor) -> Tensor:
            """Scatter active tokens into the buffer, return the full [B, 1025, C] sequence."""
            if sequence.shape[1] > 1:
                self._write_buffer(buffer, sequence[:, 1:], indices, valid, uniform)
            return torch.cat((sequence[:, :1], buffer[:, :NUM_PATCHES]), dim=1)

        for block_idx, blk in enumerate(self.blocks):
            if block_idx == last and self.last_layer_fusion:
                if sliced:
                    tokens = restore(tokens)  # LLF: all 1024 tokens back in spatial order
                    sliced = False
                tokens = blk(tokens)
            elif sliced:
                info["block_ratio"].append(current_ratio)
                if tokens.shape[1] == 1:
                    pass  # nothing active: skip the block (CLS stays frozen too)
                elif uniform:
                    tokens = blk(tokens)  # no padding: plain block on the short sequence
                else:
                    updated = self._run_block_masked(blk, tokens, valid)
                    cls_active = valid.any(dim=1, keepdim=True)  # [B, 1]
                    new_cls = torch.where(cls_active, updated[:, 0], tokens[:, 0]).unsqueeze(1)
                    new_spatial = torch.where(valid.unsqueeze(-1), updated[:, 1:], tokens[:, 1:])
                    tokens = torch.cat((new_cls, new_spatial), dim=1)
            else:
                tokens = blk(tokens)
            if block_idx not in self.prune_after_blocks:
                continue

            if not sliced and indices is None:  # first stage: everything is active
                indices = torch.arange(NUM_PATCHES, device=device).expand(batch, NUM_PATCHES)
                valid = None
                buffer = torch.zeros(batch, NUM_PATCHES + 1, channels, device=device, dtype=tokens.dtype)
                sliced = True
            if tokens.shape[1] == 1:
                # Already empty from an earlier stage: no aux head, entropy or slicing.
                info["stage_ratio"].append(0.0)
                if keep_aux:
                    snapshot = aux_buffer[:, :NUM_PATCHES].clone()
                    info["aux"].append(snapshot.reshape(batch, 1, 32, 32))
                    info["entropies"].append(binary_shannon_entropy(snapshot))
                    info["masks"].append(torch.zeros(batch, NUM_PATCHES, device=device))
                stage_index += 1
                continue

            spatial = tokens[:, 1:]  # [B, K, C], active tokens only
            current_k = spatial.shape[1]
            aux_logits = self._aux_logits(stage_index, spatial)  # [B, K]
            entropy = binary_shannon_entropy(aux_logits)
            forced_stage = self._stage_forced(forced, stage_index)
            forced_local = None if forced_stage is None else forced_stage.gather(1, indices)
            keep = self._route(entropy, tau, valid, forced_local).bool()  # [B, K]

            if keep_aux:
                safe = indices if valid is None else torch.where(valid, indices, torch.full_like(indices, NUM_PATCHES))
                aux_buffer.scatter_(1, safe, aux_logits)
                mask_buffer = torch.zeros(batch, NUM_PATCHES + 1, device=device)
                mask_buffer.scatter_(1, safe, keep.float())
                snapshot = aux_buffer[:, :NUM_PATCHES].clone()
                info["aux"].append(snapshot.reshape(batch, 1, 32, 32))
                info["entropies"].append(binary_shannon_entropy(snapshot))
                info["masks"].append(mask_buffer[:, :NUM_PATCHES])

            if batch == 1:
                # One sync: nonzero needs the number of survivors on the host.
                keep_index = keep[0].nonzero(as_tuple=False).squeeze(1)
                k_next = keep_index.shape[0]
                current_ratio = k_next / NUM_PATCHES
                info["stage_ratio"].append(current_ratio)
                if k_next != current_k:  # something halted
                    self._write_buffer(buffer, spatial, indices, valid, True)
                    if k_next == 0:
                        tokens = tokens[:, :1]
                        indices = indices[:, :0]
                    else:
                        tokens = torch.cat((tokens[:, :1], spatial[:, keep_index]), dim=1)
                        indices = indices[:, keep_index]
                uniform, valid = True, None
            else:
                counts = keep.sum(dim=1)
                stats = torch.stack((counts.max(), counts.min(), counts.sum())).tolist()  # one sync
                k_max, k_min, k_total = int(stats[0]), int(stats[1]), int(stats[2])
                current_ratio = k_total / (batch * NUM_PATCHES)
                info["stage_ratio"].append(current_ratio)
                nothing_halted = uniform and k_max == current_k and k_min == k_max
                if not nothing_halted:
                    self._write_buffer(buffer, spatial, indices, valid, uniform)
                    if k_max == 0:
                        tokens = tokens[:, :1]
                        indices = indices[:, :0]
                        valid, uniform = None, True
                    else:
                        # Order inside the sequence is irrelevant: attention is permutation
                        # equivariant and restore() scatters by the exact indices.
                        order = torch.topk(keep.to(torch.int8), k=k_max, dim=1, largest=True, sorted=False).indices
                        gather_index = order.unsqueeze(-1).expand(-1, -1, channels)
                        tokens = torch.cat((tokens[:, :1], torch.gather(spatial, 1, gather_index)), dim=1)
                        indices = torch.gather(indices, 1, order)
                        uniform = k_min == k_max
                        valid = None if uniform else torch.gather(keep, 1, order)
            stage_index += 1
        if sliced:  # last_layer_fusion=False: restore after the final block
            tokens = restore(tokens)
        return tokens, info

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def encode(
        self,
        images: Tensor,
        tau: Optional[float] = None,
        forced_keep_masks=None,
        return_aux: bool = False,
    ):
        """Gated encoder. Returns (spatial_tokens [B,1024,C], cls [B,1,C], info)."""
        tau = self.tau if tau is None else float(tau)
        use_masked = self.training or not self.physical_pruning
        if use_masked:
            tokens, info = self._encode_masked(images, tau, forced_keep_masks, return_aux)
        else:
            tokens, info = self._encode_physical(images, tau, forced_keep_masks, return_aux)
        tokens = self.norm(tokens)
        cls_token = tokens[:, : self.num_prefix_tokens]
        spatial_tokens = tokens[:, self.num_prefix_tokens :]
        return spatial_tokens, cls_token, info

    def forward_encoder(self, images: Tensor, tau: Optional[float] = None, forced_keep_masks=None):
        """Same return as the dense host: (spatial_tokens, cls_token)."""
        spatial_tokens, cls_token, _ = self.encode(images, tau, forced_keep_masks, False)
        return spatial_tokens, cls_token

    def forward(
        self,
        images: Tensor,
        tau: Optional[float] = None,
        return_aux: bool = False,
        forced_keep_masks=None,
    ):
        """[B, 3, 512, 512] -> logits [B, 1, 512, 512], or EntropyViTOutput if return_aux."""
        stem_features = self.forward_stem(images)
        spatial_tokens, _, info = self.encode(images, tau, forced_keep_masks, return_aux)
        logits = self.forward_decoder(spatial_tokens, stem_features)
        if not return_aux:
            return logits
        block_ratios = [float(r) for r in info["block_ratio"]]
        return EntropyViTOutput(
            logits=logits,
            aux_logits=info["aux"],
            stage_masks=info["masks"],
            stage_entropies=info["entropies"],
            active_ratio_per_stage=[float(r) for r in info["stage_ratio"]],
            mean_active_ratio=sum(block_ratios) / len(block_ratios) if block_ratios else 1.0,
            block_active_ratios=block_ratios,
        )


if __name__ == "__main__":
    model = EntropyViTSegmenter(pretrained=False).eval()
    with torch.no_grad():
        print(tuple(model(torch.randn(1, 3, 512, 512), tau=0.5).shape))

