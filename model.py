# model.py
import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MAEConfig:
    # Number of input channels:
    # - PTB / wECG reference_12_lead: 12
    # - wearable wECG (2-lead): 2
    in_channels: int = 12
    patch_size: int = 32           # time samples per patch
    embed_dim: int = 128           # encoder embedding dim
    depth: int = 6                 # encoder depth
    num_heads: int = 8             # encoder heads
    mlp_ratio: float = 4.0
    decoder_embed_dim: int = 64
    decoder_depth: int = 4
    decoder_num_heads: int = 4
    mask_ratio: float = 0.75
    # max_patches must be >= (window_size / patch_size) used in preprocessor.py
    max_patches: int = 512


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim,
                                          num_heads=num_heads,
                                          batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim=dim, hidden_dim=int(dim * mlp_ratio), dropout=dropout)

    def forward(self, x):
        # x: [B, N, D]
        h = x
        x = self.norm1(x)
        x, _ = self.attn(x, x, x, need_weights=False)
        x = x + h

        h = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = x + h
        return x


def get_1d_sincos_pos_embed(dim: int, n_patches: int, device):
    """
    Returns [1, N, dim] sinusoidal positional embeddings for 1D sequence.
    """
    position = torch.arange(n_patches, device=device).float().unsqueeze(1)  # [N, 1]
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim)
    )  # [dim/2]

    pe = torch.zeros(n_patches, dim, device=device)  # [N, dim]
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)  # [1, N, dim]


class ECGMAE(nn.Module):
    """
    MAE-style encoder-decoder for 1D multi-channel ECG.

    Input:  [B, C, L]  (C = in_channels, L = signal length)
    Patch:  patch_size along time -> N = L // patch_size patches
    """
    def __init__(self, cfg: MAEConfig):
        super().__init__()
        self.cfg = cfg
        self.in_channels = cfg.in_channels
        self.patch_size = cfg.patch_size
        self.mask_ratio = cfg.mask_ratio
        self.max_patches = cfg.max_patches

        # Normalize per-sample, per-channel over time
        self.input_norm = nn.InstanceNorm1d(
            num_features=self.in_channels,
            affine=False,
            eps=1e-6,
        )

        # Patch embedding: Deeper tokenizer (Conv1d → GELU → Conv1d → Norm → GELU)
        self.patch_embed = nn.Sequential(
            nn.Conv1d(
                in_channels=self.in_channels,
                out_channels=cfg.embed_dim * 2,
                kernel_size=cfg.patch_size,
                stride=cfg.patch_size
            ),
            nn.GELU(),
            nn.Conv1d(
                in_channels=cfg.embed_dim * 2,
                out_channels=cfg.embed_dim,
                kernel_size=1
            ),
            nn.BatchNorm1d(cfg.embed_dim),
            nn.GELU(),
        )

        # Encoder
        self.encoder_blocks = nn.ModuleList([
            TransformerBlock(dim=cfg.embed_dim,
                             num_heads=cfg.num_heads,
                             mlp_ratio=cfg.mlp_ratio)
            for _ in range(cfg.depth)
        ])
        self.encoder_norm = nn.LayerNorm(cfg.embed_dim)

        # Mask token + decoder
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.decoder_embed_dim))
        self.decoder_embed = nn.Linear(cfg.embed_dim, cfg.decoder_embed_dim)

        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(dim=cfg.decoder_embed_dim,
                             num_heads=cfg.decoder_num_heads,
                             mlp_ratio=cfg.mlp_ratio)
            for _ in range(cfg.decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(cfg.decoder_embed_dim)

        # Project decoder output back to patch space (original signal space)
        patch_dim = self.in_channels * self.patch_size
        self.pred_head = nn.Sequential(
            nn.Linear(cfg.decoder_embed_dim, cfg.decoder_embed_dim * 2),
            nn.GELU(),
            nn.Linear(cfg.decoder_embed_dim * 2, patch_dim)
        )

        self._init_weights()

    def _init_weights(self):
        # Tiny init similar-ish to ViT/MAE style
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # -------- patchify / unpatchify for ECG --------
    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, L] -> patches: [B, N, C*P]
        """
        B, C, L = x.shape
        P = self.patch_size
        assert C == self.in_channels, (
            f"Expected {self.in_channels} channels, but got {C}. "
            "Make sure MAEConfig.in_channels matches the dataset (e.g., 12 for reference_12_lead, 2 for wECG)."
        )
        assert L % P == 0, f"L={L} must be divisible by patch_size={P}"
        N = L // P
        # [B, C, N, P]
        x = x.view(B, C, N, P)
        # [B, N, C, P]
        x = x.permute(0, 2, 1, 3)
        # [B, N, C*P]
        x = x.reshape(B, N, C * P)
        return x

    def unpatchify(self, patches: torch.Tensor, L: int) -> torch.Tensor:
        """
        patches: [B, N, C*P] -> x: [B, C, L]
        """
        B, N, D = patches.shape
        C = self.in_channels
        P = self.patch_size
        assert D == C * P
        assert L == N * P
        # [B, N, C, P]
        x = patches.view(B, N, C, P)
        # [B, C, N, P]
        x = x.permute(0, 2, 1, 3)
        # [B, C, L]
        x = x.reshape(B, C, L)
        return x

    # -------- masking logic (MAE-style random masking) --------
    @staticmethod
    def random_masking(x: torch.Tensor,
                       mask_ratio: float) -> Tuple[torch.Tensor,
                                                   torch.Tensor,
                                                   torch.Tensor]:
        """
        Perform per-sample random masking.

        x: [B, N, D]
        Returns:
            x_masked: [B, N_keep, D]
            mask: [B, N] (0 = keep, 1 = mask) aligned to original patch order
            ids_restore: [B, N] indices to restore original order
        """
        B, N, D = x.shape
        len_keep = int(N * (1 - mask_ratio))

        noise = torch.rand(B, N, device=x.device)  # [B, N]
        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # [B, N]
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        # gather unmasked tokens
        x_masked = torch.gather(
            x,
            dim=1,
            index=ids_keep.unsqueeze(-1).expand(-1, -1, D)
        )

        # build the binary mask: 0 is keep, 1 is remove
        mask = torch.ones(B, N, device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to original order
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    # -------- forward pass --------
    def forward(self, x: torch.Tensor):
        """
        x: [B, C, L] ECG window.

        C must equal cfg.in_channels
        (e.g., 12 for reference_12_lead, 2 for wECG).
        """
        # Sanity check so dataset/model stay in sync
        assert x.shape[1] == self.in_channels, (
            f"Input has {x.shape[1]} channels but model was configured with "
            f"in_channels={self.in_channels}. "
            "Set MAEConfig.in_channels to match your preprocessed data."
        )

        # Normalize input over time per channel
        x = self.input_norm(x)  # [B, C, L]

        B, C, L = x.shape
        P = self.patch_size

        # --- patchify target first (for loss) ---
        target = self.patchify(x)  # [B, N, C*P]
        B, N, _ = target.shape
        assert N <= self.max_patches, (
            f"num patches N={N} exceeds max_patches={self.max_patches}"
        )


        # --- encoder ---
        # conv patch embedding: [B, C, L] -> [B, D, N]
        x_embed = self.patch_embed(x)         # [B, D, N]
        x_embed = x_embed.transpose(1, 2)     # [B, N, D]

        # fixed sinusoidal positional encodings for encoder
        pos = get_1d_sincos_pos_embed(self.cfg.embed_dim, N, x.device)  # [1, N, D]
        x_tokens = x_embed + pos

        x_masked, mask, ids_restore = self.random_masking(
            x_tokens, mask_ratio=self.mask_ratio
        )  # [B, N_keep, D], [B, N], [B, N]

        # Transformer encoder
        for blk in self.encoder_blocks:
            x_masked = blk(x_masked)
        encoded = self.encoder_norm(x_masked)  # [B, N_keep, D]

        # --- decoder ---
        dec_tokens = self.decoder_embed(encoded)  # [B, N_keep, D_dec]
        B, N_keep, D_dec = dec_tokens.shape
        N_mask = N - N_keep

        # mask tokens for masked patches
        mask_tokens = self.mask_token.expand(B, N_mask, -1)  # [B, N_mask, D_dec]

        # concatenate: first all kept tokens, then all mask tokens
        dec_tokens_full = torch.cat([dec_tokens, mask_tokens], dim=1)  # [B, N, D_dec]

        # restore original order
        dec_tokens_full = torch.gather(
            dec_tokens_full,
            dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, D_dec)
        )  # [B, N, D_dec]

        # fixed sinusoidal positional encodings for decoder
        dec_pos = get_1d_sincos_pos_embed(self.cfg.decoder_embed_dim, N, x.device)
        dec_tokens_full = dec_tokens_full + dec_pos

        # pass through decoder blocks
        for blk in self.decoder_blocks:
            dec_tokens_full = blk(dec_tokens_full)
        dec_tokens_full = self.decoder_norm(dec_tokens_full)

        # predict patches in original signal space
        pred = self.pred_head(dec_tokens_full)  # [B, N, C*P]

        # --- reconstruction loss only on masked patches (L1) ---
        # Compute per-patch L1 loss (mean over patch dim C*P), then mask-average over patches
        loss_per_patch = F.l1_loss(pred, target, reduction='none').mean(dim=-1)  # [B, N]
        loss = (loss_per_patch * mask).sum() / mask.sum()

        return loss, pred, mask


def build_model_for_dataset(window_size: int,
                            in_channels: int,
                            patch_size: int = 32,
                            embed_dim: int = 128,
                            depth: int = 6,
                            num_heads: int = 8,
                            mlp_ratio: float = 4.0,
                            decoder_embed_dim: int = 64,
                            decoder_depth: int = 4,
                            decoder_num_heads: int = 4,
                            mask_ratio: float = 0.75) -> ECGMAE:
    """
    Convenience builder to keep model config in sync with the preprocessor
    and the wECG .npy dataset.

    - in_channels: 12 for reference_12_lead, 2 for wECG
    - window_size: must be divisible by patch_size
    - max_patches is set from window_size/patch_size
    """
    assert window_size % patch_size == 0, (
        f"window_size={window_size} must be divisible by patch_size={patch_size}"
    )
    n_patches = window_size // patch_size
    cfg = MAEConfig(
        in_channels=in_channels,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        decoder_embed_dim=decoder_embed_dim,
        decoder_depth=decoder_depth,
        decoder_num_heads=decoder_num_heads,
        mask_ratio=mask_ratio,
        max_patches=n_patches,
    )
    return ECGMAE(cfg)
