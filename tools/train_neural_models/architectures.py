"""Exact PyTorch & FP16-reference architectures for SpatialBoxNet, GlyphEmbedNet, and ShotChapterNet."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

INV_SQRT2 = 0.7071067811865475


def exact_gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact erf GELU matching C++20: 0.5 * x * (1 + erf(x * 0.7071067811865475))."""
    return 0.5 * x * (1.0 + torch.erf(x * INV_SQRT2))


def ste_fp16(w: torch.Tensor, enabled: bool) -> torch.Tensor:
    """Straight-through IEEE-754 FP16 fake-quantization for zero round-trip degradation."""
    if not enabled:
        return w
    w_q = w.to(torch.float16).to(w.dtype)
    return w + (w_q - w).detach()


def _linear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, qat: bool) -> torch.Tensor:
    wq = ste_fp16(w, qat)
    bq = ste_fp16(b, qat) if b is not None else None
    return F.linear(x, wq, bq)


def _layernorm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, qat: bool) -> torch.Tensor:
    return F.layer_norm(x, (w.shape[0],), ste_fp16(w, qat), ste_fp16(b, qat), eps=1e-5)


class ConvNeXtGlobalBlock(nn.Module):
    """7x7 depthwise conv + axial (mean_W row_proj + mean_H col_proj) global context + Pre-LN MLP."""

    def __init__(self, dim: int = 128, mlp_dim: int = 384) -> None:
        super().__init__()
        self.dim = dim
        self.mlp_dim = mlp_dim
        self.dwconv_weight = nn.Parameter(torch.empty(dim, 7, 7))
        self.dwconv_bias = nn.Parameter(torch.zeros(dim))
        self.row_proj_weight = nn.Parameter(torch.empty(dim, dim))
        self.col_proj_weight = nn.Parameter(torch.empty(dim, dim))
        self.norm_weight = nn.Parameter(torch.ones(dim))
        self.norm_bias = nn.Parameter(torch.zeros(dim))
        self.fc1_weight = nn.Parameter(torch.empty(mlp_dim, dim))
        self.fc1_bias = nn.Parameter(torch.zeros(mlp_dim))
        self.fc2_weight = nn.Parameter(torch.empty(dim, mlp_dim))
        self.fc2_bias = nn.Parameter(torch.zeros(dim))
        self.gamma = nn.Parameter(torch.full((dim,), 0.1))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.dwconv_weight, std=0.02)
        nn.init.trunc_normal_(self.row_proj_weight, std=0.02)
        nn.init.trunc_normal_(self.col_proj_weight, std=0.02)
        nn.init.trunc_normal_(self.fc1_weight, std=0.02)
        nn.init.trunc_normal_(self.fc2_weight, std=0.02)

    def forward(self, x: torch.Tensor, gh: int, gw: int, qat: bool = False) -> torch.Tensor:
        # x: [B, gh * gw, C]
        bsz, _, c = x.shape
        x_nchw = x.view(bsz, gh, gw, c).permute(0, 3, 1, 2).contiguous()
        dw_w = ste_fp16(self.dwconv_weight, qat).view(c, 1, 7, 7)
        dw_b = ste_fp16(self.dwconv_bias, qat)
        dw = F.conv2d(x_nchw, dw_w, dw_b, padding=3, groups=c).permute(0, 2, 3, 1)  # [B, gh, gw, C]

        mean_w = dw.mean(dim=2, keepdim=True)  # [B, gh, 1, C]
        mean_h = dw.mean(dim=1, keepdim=True)  # [B, 1, gw, C]
        h = dw + _linear(mean_w, self.row_proj_weight, None, qat) + _linear(mean_h, self.col_proj_weight, None, qat)
        h_flat = h.reshape(bsz, gh * gw, c)

        u = _layernorm(h_flat, self.norm_weight, self.norm_bias, qat)
        mlp = _linear(exact_gelu(_linear(u, self.fc1_weight, self.fc1_bias, qat)), self.fc2_weight, self.fc2_bias, qat)
        return x + ste_fp16(self.gamma, qat) * mlp

    def export_tensors(self, prefix: str, out: dict[str, np.ndarray]) -> None:
        out[f"{prefix}.dwconv.weight"] = self.dwconv_weight.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.dwconv.bias"] = self.dwconv_bias.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.row_proj.weight"] = self.row_proj_weight.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.col_proj.weight"] = self.col_proj_weight.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.norm.weight"] = self.norm_weight.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.norm.bias"] = self.norm_bias.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.fc1.weight"] = self.fc1_weight.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.fc1.bias"] = self.fc1_bias.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.fc2.weight"] = self.fc2_weight.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.fc2.bias"] = self.fc2_bias.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.gamma"] = self.gamma.detach().cpu().to(torch.float16).numpy()

    def load_exported_tensors(self, prefix: str, src: dict[str, np.ndarray]) -> None:
        dev = self.dwconv_weight.device
        dt = self.dwconv_weight.dtype
        with torch.no_grad():
            self.dwconv_weight.copy_(torch.from_numpy(src[f"{prefix}.dwconv.weight"]).to(dev, dt))
            self.dwconv_bias.copy_(torch.from_numpy(src[f"{prefix}.dwconv.bias"]).to(dev, dt))
            self.row_proj_weight.copy_(torch.from_numpy(src[f"{prefix}.row_proj.weight"]).to(dev, dt))
            self.col_proj_weight.copy_(torch.from_numpy(src[f"{prefix}.col_proj.weight"]).to(dev, dt))
            self.norm_weight.copy_(torch.from_numpy(src[f"{prefix}.norm.weight"]).to(dev, dt))
            self.norm_bias.copy_(torch.from_numpy(src[f"{prefix}.norm.bias"]).to(dev, dt))
            self.fc1_weight.copy_(torch.from_numpy(src[f"{prefix}.fc1.weight"]).to(dev, dt))
            self.fc1_bias.copy_(torch.from_numpy(src[f"{prefix}.fc1.bias"]).to(dev, dt))
            self.fc2_weight.copy_(torch.from_numpy(src[f"{prefix}.fc2.weight"]).to(dev, dt))
            self.fc2_bias.copy_(torch.from_numpy(src[f"{prefix}.fc2.bias"]).to(dev, dt))
            self.gamma.copy_(torch.from_numpy(src[f"{prefix}.gamma"]).to(dev, dt))


class SpatialBoxNet(nn.Module):
    """Model 1 (`spatial.*`): 384x640 RGB -> [4, 96, 160] (text_core, text_full, face, chat_hud)."""

    GH = 48
    GW = 80
    N_TOKENS = 3840

    def __init__(self, dim: int = 128, mlp_dim: int = 384, n_blocks: int = 6) -> None:
        super().__init__()
        self.stem_weight = nn.Parameter(torch.empty(dim, 192))
        self.stem_bias = nn.Parameter(torch.zeros(dim))
        self.pos_embed = nn.Parameter(torch.zeros(self.N_TOKENS, dim))
        self.blocks = nn.ModuleList([ConvNeXtGlobalBlock(dim, mlp_dim) for _ in range(n_blocks)])
        self.head_norm_weight = nn.Parameter(torch.ones(dim))
        self.head_norm_bias = nn.Parameter(torch.zeros(dim))
        self.head_weight = nn.Parameter(torch.empty(16, dim))
        self.head_bias = nn.Parameter(torch.full((16,), -2.2))
        nn.init.trunc_normal_(self.stem_weight, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.head_weight, std=0.02)

    def forward_logits(self, x_m11: torch.Tensor, qat: bool = False) -> torch.Tensor:
        # x_m11: [B, 3, 384, 640] in [-1, 1]
        bsz = x_m11.shape[0]
        patches = (
            x_m11.view(bsz, 3, self.GH, 8, self.GW, 8)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(bsz, self.N_TOKENS, 192)
        )
        tok = _linear(patches, self.stem_weight, self.stem_bias, qat) + ste_fp16(self.pos_embed, qat)
        for blk in self.blocks:
            tok = blk(tok, self.GH, self.GW, qat=qat)
        u = _layernorm(tok, self.head_norm_weight, self.head_norm_bias, qat)
        logits_tok = _linear(u, self.head_weight, self.head_bias, qat)  # [B, 3840, 16]
        logits_map = (
            logits_tok.view(bsz, self.GH, self.GW, 4, 2, 2)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(bsz, 4, 96, 160)
        )
        return logits_map

    def forward(self, x_m11: torch.Tensor, qat: bool = False) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x_m11, qat=qat))

    def export_tensors(self, out: dict[str, np.ndarray]) -> None:
        out["spatial.stem.weight"] = self.stem_weight.detach().cpu().to(torch.float16).numpy()
        out["spatial.stem.bias"] = self.stem_bias.detach().cpu().to(torch.float16).numpy()
        out["spatial.pos_embed"] = self.pos_embed.detach().cpu().to(torch.float16).numpy()
        for i, blk in enumerate(self.blocks):
            blk.export_tensors(f"spatial.blocks.{i}", out)
        out["spatial.head_norm.weight"] = self.head_norm_weight.detach().cpu().to(torch.float16).numpy()
        out["spatial.head_norm.bias"] = self.head_norm_bias.detach().cpu().to(torch.float16).numpy()
        out["spatial.head.weight"] = self.head_weight.detach().cpu().to(torch.float16).numpy()
        out["spatial.head.bias"] = self.head_bias.detach().cpu().to(torch.float16).numpy()

    def load_exported_tensors(self, src: dict[str, np.ndarray]) -> None:
        dev = self.stem_weight.device
        dt = self.stem_weight.dtype
        with torch.no_grad():
            self.stem_weight.copy_(torch.from_numpy(src["spatial.stem.weight"]).to(dev, dt))
            self.stem_bias.copy_(torch.from_numpy(src["spatial.stem.bias"]).to(dev, dt))
            self.pos_embed.copy_(torch.from_numpy(src["spatial.pos_embed"]).to(dev, dt))
            for i, blk in enumerate(self.blocks):
                blk.load_exported_tensors(f"spatial.blocks.{i}", src)
            self.head_norm_weight.copy_(torch.from_numpy(src["spatial.head_norm.weight"]).to(dev, dt))
            self.head_norm_bias.copy_(torch.from_numpy(src["spatial.head_norm.bias"]).to(dev, dt))
            self.head_weight.copy_(torch.from_numpy(src["spatial.head.weight"]).to(dev, dt))
            self.head_bias.copy_(torch.from_numpy(src["spatial.head.bias"]).to(dev, dt))


class GlyphEmbedNet(nn.Module):
    """Model 2 (`glyph.*`): canonicalized 48x192 crop -> (text_prob, 128-D L2-normalized glyph embedding)."""

    GH = 6
    GW = 24
    N_TOKENS = 144

    def __init__(self, dim: int = 128, mlp_dim: int = 384, n_blocks: int = 4) -> None:
        super().__init__()
        self.stem_weight = nn.Parameter(torch.empty(dim, 192))
        self.stem_bias = nn.Parameter(torch.zeros(dim))
        self.pos_embed = nn.Parameter(torch.zeros(self.N_TOKENS, dim))
        self.blocks = nn.ModuleList([ConvNeXtGlobalBlock(dim, mlp_dim) for _ in range(n_blocks)])
        self.head_norm_weight = nn.Parameter(torch.ones(dim))
        self.head_norm_bias = nn.Parameter(torch.zeros(dim))
        self.attn_pool_weight = nn.Parameter(torch.empty(1, dim))
        self.attn_pool_bias = nn.Parameter(torch.zeros(1))
        self.cls_head_weight = nn.Parameter(torch.empty(1, dim))
        self.cls_head_bias = nn.Parameter(torch.zeros(1))
        self.emb_head_weight = nn.Parameter(torch.empty(dim, dim))
        self.emb_head_bias = nn.Parameter(torch.zeros(dim))
        nn.init.trunc_normal_(self.stem_weight, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.attn_pool_weight, std=0.02)
        nn.init.trunc_normal_(self.cls_head_weight, std=0.02)
        nn.init.orthogonal_(self.emb_head_weight)

    def forward_logits_and_embed(self, x_m11_pad: torch.Tensor, qat: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        # x_m11_pad: [B, 3, 48, 192] (x = rgb_01 * 2 - 1 on valid width, right-padded with 0.0)
        bsz = x_m11_pad.shape[0]
        patches = (
            x_m11_pad.view(bsz, 3, self.GH, 8, self.GW, 8)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(bsz, self.N_TOKENS, 192)
        )
        tok = _linear(patches, self.stem_weight, self.stem_bias, qat) + ste_fp16(self.pos_embed, qat)
        for blk in self.blocks:
            tok = blk(tok, self.GH, self.GW, qat=qat)
        u = _layernorm(tok, self.head_norm_weight, self.head_norm_bias, qat)
        attn_scores = _linear(u, self.attn_pool_weight, self.attn_pool_bias, qat).squeeze(-1)  # [B, 144]
        w = torch.softmax(attn_scores, dim=-1)
        p = torch.sum(w.unsqueeze(-1) * u, dim=1)  # [B, 128]
        cls_logit = _linear(p, self.cls_head_weight, self.cls_head_bias, qat).squeeze(-1)  # [B]
        emb_raw = _linear(p, self.emb_head_weight, self.emb_head_bias, qat)  # [B, 128]
        embed = F.normalize(emb_raw, p=2.0, dim=-1, eps=1e-6)
        return cls_logit, embed

    def forward(self, x_m11_pad: torch.Tensor, qat: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        cls_logit, embed = self.forward_logits_and_embed(x_m11_pad, qat=qat)
        return torch.sigmoid(cls_logit), embed

    def export_tensors(self, out: dict[str, np.ndarray]) -> None:
        out["glyph.stem.weight"] = self.stem_weight.detach().cpu().to(torch.float16).numpy()
        out["glyph.stem.bias"] = self.stem_bias.detach().cpu().to(torch.float16).numpy()
        out["glyph.pos_embed"] = self.pos_embed.detach().cpu().to(torch.float16).numpy()
        for i, blk in enumerate(self.blocks):
            blk.export_tensors(f"glyph.blocks.{i}", out)
        out["glyph.head_norm.weight"] = self.head_norm_weight.detach().cpu().to(torch.float16).numpy()
        out["glyph.head_norm.bias"] = self.head_norm_bias.detach().cpu().to(torch.float16).numpy()
        out["glyph.attn_pool.weight"] = self.attn_pool_weight.detach().cpu().to(torch.float16).numpy()
        out["glyph.attn_pool.bias"] = self.attn_pool_bias.detach().cpu().to(torch.float16).numpy()
        out["glyph.cls_head.weight"] = self.cls_head_weight.detach().cpu().to(torch.float16).numpy()
        out["glyph.cls_head.bias"] = self.cls_head_bias.detach().cpu().to(torch.float16).numpy()
        out["glyph.emb_head.weight"] = self.emb_head_weight.detach().cpu().to(torch.float16).numpy()
        out["glyph.emb_head.bias"] = self.emb_head_bias.detach().cpu().to(torch.float16).numpy()

    def load_exported_tensors(self, src: dict[str, np.ndarray]) -> None:
        dev = self.stem_weight.device
        dt = self.stem_weight.dtype
        with torch.no_grad():
            self.stem_weight.copy_(torch.from_numpy(src["glyph.stem.weight"]).to(dev, dt))
            self.stem_bias.copy_(torch.from_numpy(src["glyph.stem.bias"]).to(dev, dt))
            self.pos_embed.copy_(torch.from_numpy(src["glyph.pos_embed"]).to(dev, dt))
            for i, blk in enumerate(self.blocks):
                blk.load_exported_tensors(f"glyph.blocks.{i}", src)
            self.head_norm_weight.copy_(torch.from_numpy(src["glyph.head_norm.weight"]).to(dev, dt))
            self.head_norm_bias.copy_(torch.from_numpy(src["glyph.head_norm.bias"]).to(dev, dt))
            self.attn_pool_weight.copy_(torch.from_numpy(src["glyph.attn_pool.weight"]).to(dev, dt))
            self.attn_pool_bias.copy_(torch.from_numpy(src["glyph.attn_pool.bias"]).to(dev, dt))
            self.cls_head_weight.copy_(torch.from_numpy(src["glyph.cls_head.weight"]).to(dev, dt))
            self.cls_head_bias.copy_(torch.from_numpy(src["glyph.cls_head.bias"]).to(dev, dt))
            self.emb_head_weight.copy_(torch.from_numpy(src["glyph.emb_head.weight"]).to(dev, dt))
            self.emb_head_bias.copy_(torch.from_numpy(src["glyph.emb_head.bias"]).to(dev, dt))


class TemporalDilatedBlock(nn.Module):
    """Dilated 1D-conv block (kernel=5, dilation=d_l, zero-pad=2*d_l) + Pre-LN MLP."""

    def __init__(self, dilation: int, dim: int = 128, mlp_dim: int = 256) -> None:
        super().__init__()
        self.dilation = dilation
        self.conv_w = nn.Parameter(torch.empty(5, dim, dim))  # [k=0..4, out=128, in=128]
        self.conv_b = nn.Parameter(torch.zeros(dim))
        self.norm_weight = nn.Parameter(torch.ones(dim))
        self.norm_bias = nn.Parameter(torch.zeros(dim))
        self.fc1_weight = nn.Parameter(torch.empty(mlp_dim, dim))
        self.fc1_bias = nn.Parameter(torch.zeros(mlp_dim))
        self.fc2_weight = nn.Parameter(torch.empty(dim, mlp_dim))
        self.fc2_bias = nn.Parameter(torch.zeros(dim))
        self.gamma = nn.Parameter(torch.full((dim,), 0.1))
        nn.init.trunc_normal_(self.conv_w, std=0.02 / math.sqrt(5.0))
        nn.init.trunc_normal_(self.fc1_weight, std=0.02)
        nn.init.trunc_normal_(self.fc2_weight, std=0.02)

    def forward(self, z: torch.Tensor, qat: bool = False) -> torch.Tensor:
        # z: [B, T, 128]
        cw = ste_fp16(self.conv_w, qat).permute(1, 2, 0).contiguous()  # [out=128, in=128, k=5]
        cb = ste_fp16(self.conv_b, qat)
        pad = 2 * self.dilation
        c = F.conv1d(z.permute(0, 2, 1), cw, cb, padding=pad, dilation=self.dilation).permute(0, 2, 1)
        u = _layernorm(c, self.norm_weight, self.norm_bias, qat)
        mlp = _linear(exact_gelu(_linear(u, self.fc1_weight, self.fc1_bias, qat)), self.fc2_weight, self.fc2_bias, qat)
        return z + ste_fp16(self.gamma, qat) * mlp

    def export_tensors(self, prefix: str, out: dict[str, np.ndarray]) -> None:
        out[f"{prefix}.conv_w"] = self.conv_w.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.conv_b"] = self.conv_b.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.norm.weight"] = self.norm_weight.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.norm.bias"] = self.norm_bias.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.fc1.weight"] = self.fc1_weight.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.fc1.bias"] = self.fc1_bias.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.fc2.weight"] = self.fc2_weight.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.fc2.bias"] = self.fc2_bias.detach().cpu().to(torch.float16).numpy()
        out[f"{prefix}.gamma"] = self.gamma.detach().cpu().to(torch.float16).numpy()

    def load_exported_tensors(self, prefix: str, src: dict[str, np.ndarray]) -> None:
        dev = self.conv_w.device
        dt = self.conv_w.dtype
        with torch.no_grad():
            self.conv_w.copy_(torch.from_numpy(src[f"{prefix}.conv_w"]).to(dev, dt))
            self.conv_b.copy_(torch.from_numpy(src[f"{prefix}.conv_b"]).to(dev, dt))
            self.norm_weight.copy_(torch.from_numpy(src[f"{prefix}.norm.weight"]).to(dev, dt))
            self.norm_bias.copy_(torch.from_numpy(src[f"{prefix}.norm.bias"]).to(dev, dt))
            self.fc1_weight.copy_(torch.from_numpy(src[f"{prefix}.fc1.weight"]).to(dev, dt))
            self.fc1_bias.copy_(torch.from_numpy(src[f"{prefix}.fc1.bias"]).to(dev, dt))
            self.fc2_weight.copy_(torch.from_numpy(src[f"{prefix}.fc2.weight"]).to(dev, dt))
            self.fc2_bias.copy_(torch.from_numpy(src[f"{prefix}.fc2.bias"]).to(dev, dt))
            self.gamma.copy_(torch.from_numpy(src[f"{prefix}.gamma"]).to(dev, dt))


def compute_temporal_stats_16(rgb_01: torch.Tensor, v_vis: torch.Tensor) -> torch.Tensor:
    """Compute exact 16-D temporal & photometric statistics on [B, T, 3, 36, 64] rgb_01 + [B, T, 96] v_vis.

    Order:
      [0]  mean_luma            (BT.601: 0.299*R + 0.587*G + 0.114*B)
      [1]  std_luma             (population std over 36x64, eps=1e-8)
      [2]  mean(luma < 0.06)
      [3]  mean(luma > 0.94)
      [4]  edge_l1_xy           (0.5 * (mean |dluma_dx| + mean |dluma_dy|))
      [5]  l1_prev1             (mean |rgb_t - rgb_{max(0, t-1)}|)
      [6]  l1_next1             (mean |rgb_{min(T-1, t+1)} - rgb_t|)
      [7]  l1_span2             (mean |rgb_{min(T-1, t+1)} - rgb_{max(0, t-1)}|)
      [8]  mean_R
      [9]  mean_G
      [10] mean_B
      [11] std_R                (population std over 36x64, eps=1e-8)
      [12] std_G
      [13] std_B
      [14] cos_dist_prev1       (1 - cos(v_vis_t, v_vis_{max(0, t-1)}), 0 at t=0)
      [15] cos_dist_next1       (1 - cos(v_vis_t, v_vis_{min(T-1, t+1)}), 0 at t=T-1)
    """
    r = rgb_01[:, :, 0]
    g = rgb_01[:, :, 1]
    b = rgb_01[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b  # [B, T, 36, 64]

    mean_luma = luma.mean(dim=(-2, -1))
    std_luma = torch.sqrt((luma - mean_luma.unsqueeze(-1).unsqueeze(-1)).square().mean(dim=(-2, -1)) + 1e-8)
    dark_frac = (luma < 0.06).to(rgb_01.dtype).mean(dim=(-2, -1))
    bright_frac = (luma > 0.94).to(rgb_01.dtype).mean(dim=(-2, -1))
    edge_dx = (luma[:, :, :, 1:] - luma[:, :, :, :-1]).abs().mean(dim=(-2, -1))
    edge_dy = (luma[:, :, 1:, :] - luma[:, :, :-1, :]).abs().mean(dim=(-2, -1))
    edge_l1_xy = 0.5 * (edge_dx + edge_dy)

    prev_rgb = torch.cat([rgb_01[:, :1], rgb_01[:, :-1]], dim=1)
    next_rgb = torch.cat([rgb_01[:, 1:], rgb_01[:, -1:]], dim=1)
    l1_prev1 = (rgb_01 - prev_rgb).abs().mean(dim=(-3, -2, -1))
    l1_next1 = (next_rgb - rgb_01).abs().mean(dim=(-3, -2, -1))
    l1_span2 = (next_rgb - prev_rgb).abs().mean(dim=(-3, -2, -1))

    mean_r = r.mean(dim=(-2, -1))
    mean_g = g.mean(dim=(-2, -1))
    mean_b = b.mean(dim=(-2, -1))
    std_r = torch.sqrt((r - mean_r.unsqueeze(-1).unsqueeze(-1)).square().mean(dim=(-2, -1)) + 1e-8)
    std_g = torch.sqrt((g - mean_g.unsqueeze(-1).unsqueeze(-1)).square().mean(dim=(-2, -1)) + 1e-8)
    std_b = torch.sqrt((b - mean_b.unsqueeze(-1).unsqueeze(-1)).square().mean(dim=(-2, -1)) + 1e-8)

    v_unit = F.normalize(v_vis, p=2.0, dim=-1, eps=1e-6)
    prev_v = torch.cat([v_unit[:, :1], v_unit[:, :-1]], dim=1)
    next_v = torch.cat([v_unit[:, 1:], v_unit[:, -1:]], dim=1)
    cos_dist_prev1 = (1.0 - (v_unit * prev_v).sum(dim=-1)).clamp(min=0.0)
    cos_dist_next1 = (1.0 - (v_unit * next_v).sum(dim=-1)).clamp(min=0.0)
    cos_dist_prev1[:, 0] = 0.0
    cos_dist_next1[:, -1] = 0.0

    return torch.stack(
        [
            mean_luma,
            std_luma,
            dark_frac,
            bright_frac,
            edge_l1_xy,
            l1_prev1,
            l1_next1,
            l1_span2,
            mean_r,
            mean_g,
            mean_b,
            std_r,
            std_g,
            std_b,
            cos_dist_prev1,
            cos_dist_next1,
        ],
        dim=-1,
    )


class ShotChapterNet(nn.Module):
    """Model 3 (`temporal.*`): T x 36x64 RGB @ 4fps -> [T, 3] (shot_cut_prob, chapter_prob, dead_air_prob)."""

    def __init__(self) -> None:
        super().__init__()
        self.patch_proj_weight = nn.Parameter(torch.empty(96, 144))
        self.patch_proj_bias = nn.Parameter(torch.zeros(96))
        self.patch_attn_weight = nn.Parameter(torch.empty(1, 96))
        self.patch_attn_bias = nn.Parameter(torch.zeros(1))
        self.frame_proj_weight = nn.Parameter(torch.empty(128, 112))
        self.frame_proj_bias = nn.Parameter(torch.zeros(128))
        self.frame_norm_weight = nn.Parameter(torch.ones(128))
        self.frame_norm_bias = nn.Parameter(torch.zeros(128))
        self.blocks = nn.ModuleList([TemporalDilatedBlock(dilation=d) for d in (1, 2, 4, 8)])
        self.head_norm_weight = nn.Parameter(torch.ones(128))
        self.head_norm_bias = nn.Parameter(torch.zeros(128))
        self.head_weight = nn.Parameter(torch.empty(3, 128))
        self.head_bias = nn.Parameter(torch.full((3,), -2.2))
        nn.init.trunc_normal_(self.patch_proj_weight, std=0.02)
        nn.init.trunc_normal_(self.patch_attn_weight, std=0.02)
        nn.init.trunc_normal_(self.frame_proj_weight, std=0.02)
        nn.init.trunc_normal_(self.head_weight, std=0.02)

    def forward_logits_and_features(
        self,
        rgb_01: torch.Tensor,
        qat: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # rgb_01: [B, T, 3, 36, 64] in [0, 1]
        bsz, seq_t, _, _, _ = rgb_01.shape
        x_m11 = rgb_01 * 2.0 - 1.0
        patches = (
            x_m11.view(bsz, seq_t, 3, 6, 6, 8, 8)
            .permute(0, 1, 3, 5, 2, 4, 6)
            .reshape(bsz, seq_t, 48, 144)
        )
        h_p = exact_gelu(_linear(patches, self.patch_proj_weight, self.patch_proj_bias, qat))  # [B, T, 48, 96]
        w_p = torch.softmax(_linear(h_p, self.patch_attn_weight, self.patch_attn_bias, qat).squeeze(-1), dim=-1)
        v_vis = torch.sum(w_p.unsqueeze(-1) * h_p, dim=2)  # [B, T, 96]

        stats_16 = compute_temporal_stats_16(rgb_01, v_vis)  # [B, T, 16]
        v_112 = torch.cat([v_vis, stats_16], dim=-1)  # [B, T, 112]
        z = _layernorm(
            exact_gelu(_linear(v_112, self.frame_proj_weight, self.frame_proj_bias, qat)),
            self.frame_norm_weight,
            self.frame_norm_bias,
            qat,
        )
        for blk in self.blocks:
            z = blk(z, qat=qat)
        logits = _linear(_layernorm(z, self.head_norm_weight, self.head_norm_bias, qat), self.head_weight, self.head_bias, qat)
        return logits, stats_16, v_vis

    def forward(self, rgb_01: torch.Tensor, qat: bool = False) -> torch.Tensor:
        logits, _, _ = self.forward_logits_and_features(rgb_01, qat=qat)
        return torch.sigmoid(logits)

    def export_tensors(self, out: dict[str, np.ndarray]) -> None:
        out["temporal.patch_proj.weight"] = self.patch_proj_weight.detach().cpu().to(torch.float16).numpy()
        out["temporal.patch_proj.bias"] = self.patch_proj_bias.detach().cpu().to(torch.float16).numpy()
        out["temporal.patch_attn.weight"] = self.patch_attn_weight.detach().cpu().to(torch.float16).numpy()
        out["temporal.patch_attn.bias"] = self.patch_attn_bias.detach().cpu().to(torch.float16).numpy()
        out["temporal.frame_proj.weight"] = self.frame_proj_weight.detach().cpu().to(torch.float16).numpy()
        out["temporal.frame_proj.bias"] = self.frame_proj_bias.detach().cpu().to(torch.float16).numpy()
        out["temporal.frame_norm.weight"] = self.frame_norm_weight.detach().cpu().to(torch.float16).numpy()
        out["temporal.frame_norm.bias"] = self.frame_norm_bias.detach().cpu().to(torch.float16).numpy()
        for i, blk in enumerate(self.blocks):
            blk.export_tensors(f"temporal.blocks.{i}", out)
        out["temporal.head_norm.weight"] = self.head_norm_weight.detach().cpu().to(torch.float16).numpy()
        out["temporal.head_norm.bias"] = self.head_norm_bias.detach().cpu().to(torch.float16).numpy()
        out["temporal.head.weight"] = self.head_weight.detach().cpu().to(torch.float16).numpy()
        out["temporal.head.bias"] = self.head_bias.detach().cpu().to(torch.float16).numpy()

    def load_exported_tensors(self, src: dict[str, np.ndarray]) -> None:
        dev = self.patch_proj_weight.device
        dt = self.patch_proj_weight.dtype
        with torch.no_grad():
            self.patch_proj_weight.copy_(torch.from_numpy(src["temporal.patch_proj.weight"]).to(dev, dt))
            self.patch_proj_bias.copy_(torch.from_numpy(src["temporal.patch_proj.bias"]).to(dev, dt))
            self.patch_attn_weight.copy_(torch.from_numpy(src["temporal.patch_attn.weight"]).to(dev, dt))
            self.patch_attn_bias.copy_(torch.from_numpy(src["temporal.patch_attn.bias"]).to(dev, dt))
            self.frame_proj_weight.copy_(torch.from_numpy(src["temporal.frame_proj.weight"]).to(dev, dt))
            self.frame_proj_bias.copy_(torch.from_numpy(src["temporal.frame_proj.bias"]).to(dev, dt))
            self.frame_norm_weight.copy_(torch.from_numpy(src["temporal.frame_norm.weight"]).to(dev, dt))
            self.frame_norm_bias.copy_(torch.from_numpy(src["temporal.frame_norm.bias"]).to(dev, dt))
            for i, blk in enumerate(self.blocks):
                blk.load_exported_tensors(f"temporal.blocks.{i}", src)
            self.head_norm_weight.copy_(torch.from_numpy(src["temporal.head_norm.weight"]).to(dev, dt))
            self.head_norm_bias.copy_(torch.from_numpy(src["temporal.head_norm.bias"]).to(dev, dt))
            self.head_weight.copy_(torch.from_numpy(src["temporal.head.weight"]).to(dev, dt))
            self.head_bias.copy_(torch.from_numpy(src["temporal.head.bias"]).to(dev, dt))
