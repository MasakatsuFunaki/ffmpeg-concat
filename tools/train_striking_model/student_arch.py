"""StrikeMamba-XL multimodal AnyRes + Foveated ViT + Cross-Attention + Bi-Mamba SSM architecture."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ffms_container import EOS_ID, PAD_ID, StrikeMambaConfig


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """Exact fused tanh-approximated GELU matching CUDA PTX kernel math."""
    return F.gelu(x, approximate="tanh")


def luma_gradient_energy(luma: torch.Tensor) -> torch.Tensor:
    """Compute G(L) over [..., H, W] with clamped right/bottom boundary differences."""
    dx = torch.zeros_like(luma)
    dy = torch.zeros_like(luma)
    dx[..., :, :-1] = (luma[..., :, 1:] - luma[..., :, :-1]).abs()
    dy[..., :-1, :] = (luma[..., 1:, :] - luma[..., :-1, :]).abs()
    return (dx + dy).mean(dim=(-2, -1))


@torch.no_grad()
def preprocess_anyres_frame(
    rgb_01: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert single RGB [0,1] tensor [3, H, W] into exact StrikeMamba-XL visual features.

    Returns:
      global_patches: [144, 768] float32 in [-1, 1]
      fov_patches:    [48, 768]  float32 in [-1, 1]
      fov_indices:    [48]       int64 ascending cell indices in 0..575
      luma_lo:        [144, 256] float32 luma on 256x144 canvas for temporal motion 4-vectors
    """
    _, h, w = rgb_01.shape
    device = rgb_01.device
    scale = min(512.0 / float(w), 288.0 / float(h))
    new_w = max(1, min(512, int(round(w * scale))))
    new_h = max(1, min(288, int(round(h * scale))))
    pad_x = (512 - new_w) // 2
    pad_y = (288 - new_h) // 2

    resized = F.interpolate(
        rgb_01.unsqueeze(0).to(torch.float32),
        size=(new_h, new_w),
        mode="bilinear",
        align_corners=False,
    )[0].clamp_(0.0, 1.0)

    canvas_hi = torch.zeros((3, 288, 512), dtype=torch.float32, device=device)
    canvas_hi[:, pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    canvas_lo = F.avg_pool2d(canvas_hi.unsqueeze(0), kernel_size=2, stride=2)[0]  # [3, 144, 256]

    # 32x18 = 576 high-res 16x16 cells
    cells = canvas_hi.view(3, 18, 16, 32, 16).permute(1, 3, 0, 2, 4).reshape(576, 3, 16, 16)
    cell_luma = 0.299 * cells[:, 0] + 0.587 * cells[:, 1] + 0.114 * cells[:, 2]
    dx = torch.zeros_like(cell_luma)
    dy = torch.zeros_like(cell_luma)
    dx[:, :, :-1] = (cell_luma[:, :, 1:] - cell_luma[:, :, :-1]).abs()
    dy[:, :-1, :] = (cell_luma[:, 1:, :] - cell_luma[:, :-1, :]).abs()
    sat = 0.5 * (cells.amax(dim=1) - cells.amin(dim=1))
    scores = (dx + dy + sat).mean(dim=(1, 2))  # [576]

    # Deterministic descending top-48 with smaller-idx tie-break, then ascending idx order
    tie_adjusted = scores.to(torch.float64) - (
        torch.arange(576, device=device, dtype=torch.float64) * 1e-12
    )
    top48_unsorted = torch.topk(tie_adjusted, k=48, largest=True).indices
    fov_indices = torch.sort(top48_unsorted).values.to(torch.int64)

    global_norm = canvas_lo * 2.0 - 1.0
    global_patches = (
        global_norm.view(3, 9, 16, 16, 16).permute(1, 3, 0, 2, 4).reshape(144, 768).contiguous()
    )
    fov_patches = (cells[fov_indices] * 2.0 - 1.0).reshape(48, 768).contiguous()
    luma_lo = (0.299 * canvas_lo[0] + 0.587 * canvas_lo[1] + 0.114 * canvas_lo[2]).contiguous()
    return global_patches, fov_patches, fov_indices, luma_lo


@torch.no_grad()
def compute_motion_4vec(
    luma_seq: torch.Tensor,
    is_single_image: bool = False,
    zero_all_on_single: bool = False,
) -> torch.Tensor:
    """Compute motion 4-vectors [T, 4] over sequence of 256x144 luma maps [T, 144, 256]."""
    t_len = luma_seq.shape[0]
    if is_single_image and zero_all_on_single:
        return torch.zeros((t_len, 4), dtype=torch.float32, device=luma_seq.device)

    g_all = luma_gradient_energy(luma_seq)  # [T]
    if is_single_image or t_len == 1:
        zeros = torch.zeros_like(g_all)
        return torch.stack([zeros, zeros, zeros, g_all], dim=-1)

    l_prev = torch.cat([luma_seq[:1], luma_seq[:-1]], dim=0)
    l_next = torch.cat([luma_seq[1:], luma_seq[-1:]], dim=0)
    g_prev = torch.cat([g_all[:1], g_all[:-1]], dim=0)
    g_next = torch.cat([g_all[1:], g_all[-1:]], dim=0)

    m0 = (luma_seq - l_prev).abs().mean(dim=(-2, -1))
    m1 = (l_next - luma_seq).abs().mean(dim=(-2, -1))
    m2 = g_all - 0.5 * (g_prev + g_next)
    m3 = g_all
    return torch.stack([m0, m1, m2, m3], dim=-1)


class _TransformerBlock(nn.Module):
    """Pre-LN Transformer block with fused QKV and tanh-GELU MLP."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.out = nn.Linear(d_model, d_model, bias=True)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.fc1 = nn.Linear(d_model, d_ff, bias=True)
        self.fc2 = nn.Linear(d_ff, d_model, bias=True)

    def forward(self, x: torch.Tensor, key_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h)
        q, k, v = qkv.split(self.d_model, dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if key_pad_mask is not None:
            attn_mask = torch.zeros(
                (bsz, 1, 1, seq_len), dtype=q.dtype, device=q.device
            ).masked_fill(key_pad_mask[:, None, None, :], -1e4)
        ctx = (
            F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, seq_len, self.d_model)
        )
        x = x + self.out(ctx)
        x = x + self.fc2(gelu_tanh(self.fc1(self.ln2(x))))
        return x


class _MambaDirectionalBranch(nn.Module):
    """Single directional selective state-space scan branch (d_in = 2*d_model, d_state = 16)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_in = 2 * d_model
        self.d_state = 16
        self.in_proj = nn.Linear(d_model, 2 * self.d_in, bias=True)
        self.conv1d_w = nn.Parameter(torch.empty(self.d_in, 3))
        self.conv1d_b = nn.Parameter(torch.zeros(self.d_in))
        self.ssm_proj = nn.Linear(self.d_in, self.d_in + 32, bias=True)
        # Initialize A_log to log(1..16) as in Mamba S4D-Real
        a_init = torch.arange(1, 17, dtype=torch.float32).unsqueeze(0).repeat(self.d_in, 1).log()
        self.A_log = nn.Parameter(a_init)
        self.D = nn.Parameter(torch.ones(self.d_in))
        nn.init.kaiming_uniform_(self.conv1d_w, a=math.sqrt(5))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, T, d_model]
        bsz, t_len, _ = h.shape
        xz = self.in_proj(h)
        x, z = xz.split(self.d_in, dim=-1)  # [B, T, d_in]

        # Symmetric pad=1 depthwise 1D conv over time T
        x_t = x.transpose(1, 2)  # [B, d_in, T]
        conv_out = F.conv1d(
            x_t,
            self.conv1d_w.unsqueeze(1),
            bias=self.conv1d_b,
            padding=1,
            groups=self.d_in,
        )
        x_c = F.silu(conv_out.transpose(1, 2))  # [B, T, d_in]

        ssm_raw = self.ssm_proj(x_c)
        dt_raw, b_mat, c_mat = torch.split(ssm_raw, [self.d_in, 16, 16], dim=-1)
        dt = F.softplus(dt_raw)  # [B, T, d_in]
        a_neg = -torch.exp(self.A_log.to(x_c.dtype))  # [d_in, 16]

        state = torch.zeros((bsz, self.d_in, 16), dtype=x_c.dtype, device=x_c.device)
        ys: list[torch.Tensor] = []
        for t in range(t_len):
            dt_t = dt[:, t, :].unsqueeze(-1)  # [B, d_in, 1]
            da = torch.exp(dt_t * a_neg.unsqueeze(0))  # [B, d_in, 16]
            db_x = (dt_t * b_mat[:, t, :].unsqueeze(1)) * x_c[:, t, :].unsqueeze(-1)
            state = da * state + db_x
            y_t = (state * c_mat[:, t, :].unsqueeze(1)).sum(dim=-1) + self.D.to(x_c.dtype) * x_c[:, t, :]
            ys.append(y_t)

        y_ssm = torch.stack(ys, dim=1)  # [B, T, d_in]
        return y_ssm * F.silu(z)


class _BiMambaLayer(nn.Module):
    """Bidirectional Mamba block averaging forward and time-reversed scans."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model, eps=1e-5)
        self.fwd = _MambaDirectionalBranch(d_model)
        self.bwd = _MambaDirectionalBranch(d_model)
        self.out_proj = nn.Linear(2 * d_model, d_model, bias=True)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        h = self.ln(u)
        y_fwd = self.fwd(h)
        y_bwd = torch.flip(self.bwd(torch.flip(h, dims=[1])), dims=[1])
        return u + self.out_proj(0.5 * (y_fwd + y_bwd))


class StrikeMambaXL(nn.Module):
    """Exact StrikeMamba-XL implementation matching FFMS v2 canonical parameter order."""

    def __init__(self, config: StrikeMambaConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        d = config.d_model

        # 1. Vision stem
        self.cls_strike = nn.Parameter(torch.randn(d) * 0.02)
        self.cls_sem = nn.Parameter(torch.randn(d) * 0.02)
        self.motion_proj = nn.Linear(4, d, bias=True)
        self.patch_proj = nn.Linear(768, d, bias=True)
        self.global_pos = nn.Parameter(torch.randn(144, d) * 0.02)
        self.fov_proj = nn.Linear(768, d, bias=True)
        self.fov_pos = nn.Parameter(torch.randn(576, d) * 0.02)

        # 2-3. Vision Transformer + final norm/projection
        self.vis_layers = nn.ModuleList(
            [_TransformerBlock(d, config.n_heads, config.d_ff) for _ in range(config.n_vis_layers)]
        )
        self.vis_final_ln = nn.LayerNorm(d, eps=1e-5)
        self.vis_sem_proj = nn.Linear(d, config.embed_dim, bias=False)

        # 4. Text Transformer + final norm/projection
        self.tok_embed = nn.Embedding(config.vocab_size, d)
        self.txt_pos = nn.Parameter(torch.randn(config.max_seq_len, d) * 0.02)
        self.txt_layers = nn.ModuleList(
            [_TransformerBlock(d, config.n_heads, config.d_ff) for _ in range(config.n_txt_layers)]
        )
        self.txt_final_ln = nn.LayerNorm(d, eps=1e-5)
        self.txt_sem_proj = nn.Linear(d, config.embed_dim, bias=False)

        # 5. Cross-Attention Grounding
        self.cross_q = nn.Linear(d, d, bias=True)
        self.cross_k = nn.Linear(d, d, bias=True)
        self.cross_v = nn.Linear(d, d, bias=True)
        self.cross_out = nn.Linear(d, d, bias=True)
        self.cross_score = nn.Linear(d, 1, bias=True)

        # 6. Bi-Mamba Temporal SSM + Attribute Head
        self.delta_tau_proj = nn.Linear(2, d, bias=True)
        self.mamba_layers = nn.ModuleList([_BiMambaLayer(d) for _ in range(config.n_mamba_layers)])
        self.mamba_final_ln = nn.LayerNorm(d, eps=1e-5)
        self.attr_head = nn.Linear(d, 3, bias=True)

        nn.init.normal_(self.tok_embed.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def warm_start_vision_from_timm(
        self,
        model_name: str = "vit_medium_patch16_gap_256.sw_in12k_ft_in1k",
    ) -> bool:
        """Warm-start Vision Tower from an exact d=512, 8-head, 12-layer, d_ff=2048 pretrained ViT."""
        cfg = self.config
        if (cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.n_vis_layers) != (512, 8, 2048, 12):
            return False
        try:
            import timm
        except ImportError:
            return False

        import os as _os
        import time as _time

        src = None
        last_exc: Exception | None = None
        for attempt in range(5):
            prev_xet = _os.environ.pop("HF_HUB_DISABLE_XET", None) if attempt >= 2 else None
            try:
                src = timm.create_model(model_name, pretrained=True).eval().cpu()
                break
            except Exception as exc:
                last_exc = exc
                _time.sleep(1.5 * (attempt + 1))
            finally:
                if prev_xet is not None:
                    _os.environ["HF_HUB_DISABLE_XET"] = prev_xet
        if src is None:
            raise RuntimeError(f"Failed to download {model_name} after 5 attempts") from last_exc
        dev = self.cls_strike.device
        dt = self.cls_strike.dtype

        # Fold ImageNet normalization ((rgb - mean)/std) vs StrikeMamba (x_sm = 2*rgb - 1 => rgb = 0.5*x_sm + 0.5)
        mean_c = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        std_c = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        scale_c = 0.5 / std_c
        shift_c = (0.5 - mean_c) / std_c

        w_conv = src.patch_embed.proj.weight.detach().to(torch.float32)  # [512, 3, 16, 16]
        b_conv = (
            src.patch_embed.proj.bias.detach().to(torch.float32)
            if src.patch_embed.proj.bias is not None
            else torch.zeros(512, dtype=torch.float32)
        )
        w_folded = (w_conv * scale_c).reshape(512, 768)
        b_folded = b_conv + (w_conv * shift_c).sum(dim=(1, 2, 3))

        self.patch_proj.weight.copy_(w_folded.to(dev, dtype=dt))
        self.patch_proj.bias.copy_(b_folded.to(dev, dtype=dt))
        self.fov_proj.weight.copy_(w_folded.to(dev, dtype=dt))
        self.fov_proj.bias.copy_(b_folded.to(dev, dtype=dt))

        # Bicubic 2D interpolation of [1, 256, 512] (16x16) pos_embed -> 9x16 (144) and 18x32 (576)
        pos_src = src.pos_embed.detach().to(torch.float32)
        if pos_src.shape[1] > 256:
            pos_src = pos_src[:, -256:, :]
        grid_16 = pos_src.view(1, 16, 16, 512).permute(0, 3, 1, 2)  # [1, 512, 16, 16]
        pos_glob = F.interpolate(grid_16, size=(9, 16), mode="bicubic", align_corners=False)
        pos_fov = F.interpolate(grid_16, size=(18, 32), mode="bicubic", align_corners=False)
        self.global_pos.copy_(pos_glob[0].permute(1, 2, 0).reshape(144, 512).to(dev, dtype=dt))
        self.fov_pos.copy_(pos_fov[0].permute(1, 2, 0).reshape(576, 512).to(dev, dtype=dt))

        # Copy all 12 Pre-LN Transformer blocks, folding LayerScale gamma cleanly into out / fc2
        for dst_blk, src_blk in zip(self.vis_layers, src.blocks):
            dst_blk.ln1.weight.copy_(src_blk.norm1.weight.detach().to(dev, dtype=dt))
            dst_blk.ln1.bias.copy_(src_blk.norm1.bias.detach().to(dev, dtype=dt))
            dst_blk.qkv.weight.copy_(src_blk.attn.qkv.weight.detach().to(dev, dtype=dt))
            if src_blk.attn.qkv.bias is not None:
                dst_blk.qkv.bias.copy_(src_blk.attn.qkv.bias.detach().to(dev, dtype=dt))
            else:
                dst_blk.qkv.bias.zero_()

            g1 = (
                src_blk.ls1.gamma.detach().to(torch.float32)
                if hasattr(src_blk, "ls1") and hasattr(src_blk.ls1, "gamma")
                else torch.ones(512, dtype=torch.float32)
            )
            out_w = src_blk.attn.proj.weight.detach().to(torch.float32) * g1.unsqueeze(1)
            out_b = src_blk.attn.proj.bias.detach().to(torch.float32) * g1
            dst_blk.out.weight.copy_(out_w.to(dev, dtype=dt))
            dst_blk.out.bias.copy_(out_b.to(dev, dtype=dt))

            dst_blk.ln2.weight.copy_(src_blk.norm2.weight.detach().to(dev, dtype=dt))
            dst_blk.ln2.bias.copy_(src_blk.norm2.bias.detach().to(dev, dtype=dt))
            dst_blk.fc1.weight.copy_(src_blk.mlp.fc1.weight.detach().to(dev, dtype=dt))
            dst_blk.fc1.bias.copy_(src_blk.mlp.fc1.bias.detach().to(dev, dtype=dt))

            g2 = (
                src_blk.ls2.gamma.detach().to(torch.float32)
                if hasattr(src_blk, "ls2") and hasattr(src_blk.ls2, "gamma")
                else torch.ones(512, dtype=torch.float32)
            )
            fc2_w = src_blk.mlp.fc2.weight.detach().to(torch.float32) * g2.unsqueeze(1)
            fc2_b = src_blk.mlp.fc2.bias.detach().to(torch.float32) * g2
            dst_blk.fc2.weight.copy_(fc2_w.to(dev, dtype=dt))
            dst_blk.fc2.bias.copy_(fc2_b.to(dev, dtype=dt))

        if hasattr(src, "norm") and hasattr(src.norm, "weight") and src.norm.weight is not None:
            self.vis_final_ln.weight.copy_(src.norm.weight.detach().to(dev, dtype=dt))
            self.vis_final_ln.bias.copy_(src.norm.bias.detach().to(dev, dtype=dt))

        del src
        return True

    def encode_vision_frames(
        self,
        global_patches: torch.Tensor,  # [N, 144, 768]
        fov_patches: torch.Tensor,     # [N, 48, 768]
        fov_indices: torch.Tensor,     # [N, 48] int64
        motion_vec: torch.Tensor,      # [N, 4]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (v_strike [N, d], v_sem [N, 512], vis_patches [N, 192, d])."""
        bsz = global_patches.shape[0]
        tok_strike = (self.cls_strike.unsqueeze(0) + self.motion_proj(motion_vec)).unsqueeze(1)
        tok_sem = self.cls_sem.view(1, 1, -1).expand(bsz, 1, -1)
        tok_glob = self.patch_proj(global_patches) + self.global_pos.unsqueeze(0)
        tok_fov = self.fov_proj(fov_patches) + self.fov_pos[fov_indices]

        x = torch.cat([tok_strike, tok_sem, tok_glob, tok_fov], dim=1)  # [N, 194, d]
        for blk in self.vis_layers:
            x = blk(x)
        x = self.vis_final_ln(x)

        v_strike = x[:, 0, :]
        v_sem = F.normalize(self.vis_sem_proj(x[:, 1, :]), p=2.0, dim=-1, eps=1e-6)
        vis_patches = x[:, 2:, :]
        return v_strike, v_sem, vis_patches

    def encode_text(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (t_eos [B, d], t_sem [B, 512]) from [B, max_seq_len] int64 token IDs."""
        pad_mask = token_ids.eq(PAD_ID)
        x = self.tok_embed(token_ids) + self.txt_pos.unsqueeze(0)
        for blk in self.txt_layers:
            x = blk(x, key_pad_mask=pad_mask)
        x = self.txt_final_ln(x)

        # Locate [EOS]==3 per sequence (fallback to last token if absent)
        eos_mask = token_ids.eq(EOS_ID)
        has_eos = eos_mask.any(dim=1)
        eos_idx = torch.where(
            has_eos,
            eos_mask.to(torch.int64).argmax(dim=1),
            torch.full((token_ids.shape[0],), token_ids.shape[1] - 1, device=token_ids.device),
        )
        batch_idx = torch.arange(token_ids.shape[0], device=token_ids.device)
        t_eos = x[batch_idx, eos_idx]
        t_sem = F.normalize(self.txt_sem_proj(t_eos), p=2.0, dim=-1, eps=1e-6)
        return t_eos, t_sem

    def score_cross_grounding(
        self,
        t_eos: torch.Tensor,        # [B, d]
        vis_patches: torch.Tensor,  # [B, 192, d]
    ) -> torch.Tensor:
        """Compute prompt_patch_score in [0, 1] of shape [B] via 8-head cross-attention."""
        bsz, n_patches, d = vis_patches.shape
        n_heads = self.config.n_heads
        head_dim = d // n_heads

        q = self.cross_q(t_eos).view(bsz, 1, n_heads, head_dim).transpose(1, 2)
        k = self.cross_k(vis_patches).view(bsz, n_patches, n_heads, head_dim).transpose(1, 2)
        v = self.cross_v(vis_patches).view(bsz, n_patches, n_heads, head_dim).transpose(1, 2)

        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim), dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, d)
        out = self.cross_out(ctx)
        return torch.sigmoid(self.cross_score(out)).squeeze(-1)

    def predict_temporal_attributes(
        self,
        v_strike_seq: torch.Tensor,   # [B, T, d]
        delta_tau_sec: torch.Tensor,  # [B, T, 2] -> [dt_prev_sec, dt_next_sec]
    ) -> torch.Tensor:
        """Run Bi-Mamba temporal stack returning [B, T, 3] sigmoid [aesthetic, climax, junk_prob]."""
        u = v_strike_seq + self.delta_tau_proj(torch.log1p(delta_tau_sec.clamp_min(0.0)))
        for layer in self.mamba_layers:
            u = layer(u)
        u = self.mamba_final_ln(u)
        return torch.sigmoid(self.attr_head(u))

    def canonical_parameter_map(self) -> dict[str, torch.Tensor]:
        """Map exact FFMS v2 canonical names to live module parameters."""
        params: dict[str, torch.Tensor] = {
            "cls_strike": self.cls_strike,
            "cls_sem": self.cls_sem,
            "motion_proj.w": self.motion_proj.weight,
            "motion_proj.b": self.motion_proj.bias,
            "patch_proj.w": self.patch_proj.weight,
            "patch_proj.b": self.patch_proj.bias,
            "global_pos": self.global_pos,
            "fov_proj.w": self.fov_proj.weight,
            "fov_proj.b": self.fov_proj.bias,
            "fov_pos": self.fov_pos,
        }
        for i, blk in enumerate(self.vis_layers):
            p = f"vis.{i}"
            params.update({
                f"{p}.ln1.w": blk.ln1.weight,
                f"{p}.ln1.b": blk.ln1.bias,
                f"{p}.qkv.w": blk.qkv.weight,
                f"{p}.qkv.b": blk.qkv.bias,
                f"{p}.out.w": blk.out.weight,
                f"{p}.out.b": blk.out.bias,
                f"{p}.ln2.w": blk.ln2.weight,
                f"{p}.ln2.b": blk.ln2.bias,
                f"{p}.fc1.w": blk.fc1.weight,
                f"{p}.fc1.b": blk.fc1.bias,
                f"{p}.fc2.w": blk.fc2.weight,
                f"{p}.fc2.b": blk.fc2.bias,
            })
        params.update({
            "vis_final_ln.w": self.vis_final_ln.weight,
            "vis_final_ln.b": self.vis_final_ln.bias,
            "vis_sem_proj.w": self.vis_sem_proj.weight,
            "tok_embed": self.tok_embed.weight,
            "txt_pos": self.txt_pos,
        })
        for i, blk in enumerate(self.txt_layers):
            p = f"txt.{i}"
            params.update({
                f"{p}.ln1.w": blk.ln1.weight,
                f"{p}.ln1.b": blk.ln1.bias,
                f"{p}.qkv.w": blk.qkv.weight,
                f"{p}.qkv.b": blk.qkv.bias,
                f"{p}.out.w": blk.out.weight,
                f"{p}.out.b": blk.out.bias,
                f"{p}.ln2.w": blk.ln2.weight,
                f"{p}.ln2.b": blk.ln2.bias,
                f"{p}.fc1.w": blk.fc1.weight,
                f"{p}.fc1.b": blk.fc1.bias,
                f"{p}.fc2.w": blk.fc2.weight,
                f"{p}.fc2.b": blk.fc2.bias,
            })
        params.update({
            "txt_final_ln.w": self.txt_final_ln.weight,
            "txt_final_ln.b": self.txt_final_ln.bias,
            "txt_sem_proj.w": self.txt_sem_proj.weight,
            "cross_q.w": self.cross_q.weight,
            "cross_q.b": self.cross_q.bias,
            "cross_k.w": self.cross_k.weight,
            "cross_k.b": self.cross_k.bias,
            "cross_v.w": self.cross_v.weight,
            "cross_v.b": self.cross_v.bias,
            "cross_out.w": self.cross_out.weight,
            "cross_out.b": self.cross_out.bias,
            "cross_score.w": self.cross_score.weight,
            "cross_score.b": self.cross_score.bias,
            "delta_tau_proj.w": self.delta_tau_proj.weight,
            "delta_tau_proj.b": self.delta_tau_proj.bias,
        })
        for i, layer in enumerate(self.mamba_layers):
            p = f"mamba.{i}"
            params[f"{p}.ln.w"] = layer.ln.weight
            params[f"{p}.ln.b"] = layer.ln.bias
            for direction, branch in (("fwd", layer.fwd), ("bwd", layer.bwd)):
                b = f"{p}.{direction}"
                params.update({
                    f"{b}.in_proj.w": branch.in_proj.weight,
                    f"{b}.in_proj.b": branch.in_proj.bias,
                    f"{b}.conv1d.w": branch.conv1d_w,
                    f"{b}.conv1d.b": branch.conv1d_b,
                    f"{b}.ssm_proj.w": branch.ssm_proj.weight,
                    f"{b}.ssm_proj.b": branch.ssm_proj.bias,
                    f"{b}.A_log": branch.A_log,
                    f"{b}.D": branch.D,
                })
            params[f"{p}.out_proj.w"] = layer.out_proj.weight
            params[f"{p}.out_proj.b"] = layer.out_proj.bias
        params.update({
            "mamba_final_ln.w": self.mamba_final_ln.weight,
            "mamba_final_ln.b": self.mamba_final_ln.bias,
            "attr_head.w": self.attr_head.weight,
            "attr_head.b": self.attr_head.bias,
        })
        return params

    @torch.no_grad()
    def export_canonical_fp16(self) -> np.ndarray:
        """Flatten all model parameters into exact FFMS v2 IEEE-754 little-endian float16 order."""
        pmap = self.canonical_parameter_map()
        specs = self.config.canonical_tensor_specs()
        if len(pmap) != len(specs):
            raise RuntimeError(f"Parameter count mismatch: {len(pmap)} != {len(specs)}")
        arrays: list[np.ndarray] = []
        for name, expected_shape in specs:
            tensor = pmap[name]
            if tuple(tensor.shape) != expected_shape:
                raise RuntimeError(f"Shape mismatch on {name}: {tuple(tensor.shape)} != {expected_shape}")
            arr = tensor.detach().to(torch.float16).cpu().numpy().astype("<f2", copy=False).ravel()
            arrays.append(arr)
        return np.concatenate(arrays, axis=0)

    @torch.no_grad()
    def load_canonical_fp16(self, flat_fp16: np.ndarray) -> None:
        """Load flat FFMS v2 float16 weights back into model parameters."""
        pmap = self.canonical_parameter_map()
        offset = 0
        for name, expected_shape in self.config.canonical_tensor_specs():
            count = 1
            for dim in expected_shape:
                count *= dim
            sl = flat_fp16[offset : offset + count].astype(np.float32).reshape(expected_shape)
            pmap[name].copy_(torch.from_numpy(sl).to(pmap[name].device, dtype=pmap[name].dtype))
            offset += count


def compute_final_strike_score(
    aesthetic: torch.Tensor,
    climax: torch.Tensor,
    junk_prob: torch.Tensor,
    v_sem: torch.Tensor | None = None,
    t_pos: torch.Tensor | None = None,
    pos_patch_score: torch.Tensor | None = None,
    t_neg: torch.Tensor | None = None,
    neg_patch_score: torch.Tensor | None = None,
    pos_cos_midpoint: float = 0.14,
) -> torch.Tensor:
    """Exact [0, 100] StrikeMamba-XL composite scoring formula shared with C++ FrameScorer."""
    clean_gate = 1.0 - 0.90 * junk_prob.clamp(0.0, 1.0)
    visual_appeal = 0.65 * aesthetic.clamp(0.0, 1.0) + 0.35 * climax.clamp(0.0, 1.0)
    if v_sem is not None and t_pos is not None and pos_patch_score is not None:
        dot_pos = (v_sem * t_pos).sum(dim=-1)
        s_cos = torch.sigmoid(((dot_pos - pos_cos_midpoint) * 18.0).clamp(-60.0, 60.0))
        s_patch = pos_patch_score.clamp(0.0, 1.0)
        pos_match = 0.75 * s_cos + 0.25 * s_patch
        rel = pos_match * (0.82 + 0.18 * visual_appeal)
    else:
        rel = visual_appeal

    if v_sem is not None and t_neg is not None and neg_patch_score is not None:
        dot_neg = (v_sem * t_neg).sum(dim=-1)
        s_neg_cos = torch.sigmoid(((dot_neg - 0.16) * 18.0).clamp(-60.0, 60.0))
        s_neg_patch = neg_patch_score.clamp(0.0, 1.0)
        s_neg = s_neg_cos * (0.75 + 0.25 * s_neg_patch)
        neg_gate = 1.0 - 0.85 * s_neg
    else:
        neg_gate = torch.ones_like(clean_gate)

    return (100.0 * clean_gate * rel * neg_gate).clamp(0.0, 100.0)
