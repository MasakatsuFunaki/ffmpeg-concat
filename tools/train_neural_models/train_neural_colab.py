"""End-to-end training, FFNZ/FFNV v1 FP16 round-trip gate verification, and golden vector export."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .architectures import GlyphEmbedNet, ShotChapterNet, SpatialBoxNet
from .datasets_synth import (
    BilingualTextRenderer,
    build_disjoint_string_banks,
    canonicalize_glyph_crop_np,
    generate_glyph_datasets,
    generate_spatial_dataset,
    generate_temporal_dataset,
    stream_real_image_pools,
)
from .ffnv_container import pack_ffnz_bundle, unpack_ffnz_bundle


def _binary_f1_and_iou(probs: np.ndarray, targets: np.ndarray, thresh: float = 0.5) -> tuple[float, float]:
    pred = probs >= thresh
    gt = targets >= 0.5
    tp = float(np.logical_and(pred, gt).sum())
    fp = float(np.logical_and(pred, np.logical_not(gt)).sum())
    fn = float(np.logical_and(np.logical_not(pred), gt).sum())
    f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    iou = tp / max(1.0, tp + fp + fn)
    return f1, iou


def train_spatial_box_net(
    device: torch.device,
    pools: dict[str, Any],
    train_strings: list[tuple[str, str]],
    eval_strings: list[tuple[str, str]],
    renderer: BilingualTextRenderer,
    epochs: int = 38,
    warm_tensors: dict[str, np.ndarray] | None = None,
) -> tuple[SpatialBoxNet, tuple[torch.Tensor, torch.Tensor, np.ndarray]]:
    print("\n=== [1/3] Generating SpatialBoxNet EN+JP (Horiz & Vert) + Face + Chat/HUD Datasets ===", flush=True)
    t0 = time.time()
    x_tr_u8, y_tr, neg_tr_flags = generate_spatial_dataset(pools, train_strings, renderer, n_samples=7200, split="train", seed=202631)
    x_ev_u8, y_ev, neg_ev_flags = generate_spatial_dataset(pools, eval_strings, renderer, n_samples=960, split="eval", seed=202632)
    print(f"[Spatial] Built train={x_tr_u8.shape[0]}, eval={x_ev_u8.shape[0]} in {time.time() - t0:.1f}s", flush=True)

    model = SpatialBoxNet().to(device)
    if warm_tensors is not None:
        model.load_exported_tensors(warm_tensors)
        epochs = 22
        lr = 9.5e-4
        print(f"[Spatial] Warm-started from existing FFNV v1 weights ({epochs} fine-tune epochs)", flush=True)
    else:
        lr = 2.4e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    batch_size = 64
    n_tr = x_tr_u8.shape[0]
    total_steps = epochs * ((n_tr + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=2e-5)

    pos_weight = torch.tensor([3.3, 2.6, 3.5, 2.8], device=device).view(1, 4, 1, 1)
    ch_dice_w = torch.tensor([1.25, 1.0, 1.65, 1.0], device=device).view(1, 4)
    neg_tr_t = torch.from_numpy(neg_tr_flags.astype(np.float32))

    t_train = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        qat = ep > (epochs - 8)
        perm = torch.randperm(n_tr)
        loss_acc = 0.0
        n_steps = 0
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            xb = (x_tr_u8[idx].to(device, dtype=torch.float32) / 255.0) * 2.0 - 1.0
            yb = y_tr[idx].to(device)
            is_neg = neg_tr_t[idx].to(device).view(-1, 1, 1, 1)

            logits = model.forward_logits(xb, qat=qat)
            bce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight)
            probs = torch.sigmoid(logits)
            inter = (probs * yb).sum(dim=(2, 3))
            denom = (probs + yb).sum(dim=(2, 3))
            dice = ((1.0 - (2.0 * inter + 1.0) / (denom + 1.0)) * ch_dice_w).mean()
            fp_neg = (probs.square() * is_neg).mean() * 14.0
            loss = bce + 1.45 * dice + fp_neg

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_acc += float(loss.item())
            n_steps += 1

        if ep == 1 or ep % 6 == 0 or ep == epochs:
            print(
                f"[Spatial] Epoch {ep:02d}/{epochs} (qat={qat}) | loss={loss_acc / max(1, n_steps):.4f} "
                f"| elapsed={time.time() - t_train:.1f}s",
                flush=True,
            )

    del x_tr_u8, y_tr
    gc.collect()
    return model, (x_ev_u8, y_ev, neg_ev_flags)


def evaluate_spatial_box_net(
    model: SpatialBoxNet,
    eval_pack: tuple[torch.Tensor, torch.Tensor, np.ndarray],
    device: torch.device,
) -> dict[str, float]:
    x_ev_u8, y_ev, neg_ev_flags = eval_pack
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, x_ev_u8.shape[0], 64):
            xb = (x_ev_u8[s : s + 64].to(device, dtype=torch.float32) / 255.0) * 2.0 - 1.0
            pb = model(xb, qat=False).cpu().numpy()
            preds.append(pb)
    all_p = np.concatenate(preds, axis=0)
    all_y = y_ev.numpy()

    names = ("text_core", "text_full", "face", "chat_hud")
    metrics: dict[str, float] = {}
    for ch, name in enumerate(names):
        f1, iou = _binary_f1_and_iou(all_p[:, ch], all_y[:, ch], thresh=0.5)
        metrics[f"spatial_{name}_f1"] = round(f1, 4)
        metrics[f"spatial_{name}_iou"] = round(iou, 4)

    neg_p = all_p[neg_ev_flags]
    pure_neg_fpr = float((neg_p >= 0.5).mean()) if neg_p.size > 0 else 0.0
    metrics["spatial_pure_neg_fpr"] = round(pure_neg_fpr, 5)
    print(f"[Eval Spatial FP16] {metrics}", flush=True)
    return metrics


def _sample_augmented_bgs(bg_bank: torch.Tensor, count: int, device: torch.device) -> torch.Tensor:
    """Sample `count` [3, 48, 192] float32 background crops in [0, 1] with flips & photometric jitter."""
    idx = torch.randint(0, bg_bank.shape[0], (count,), device=bg_bank.device)
    bg = bg_bank[idx].to(device=device, dtype=torch.float32)
    flip_h = torch.rand((count, 1, 1, 1), device=device) < 0.5
    bg = torch.where(flip_h, bg.flip(-1), bg)
    flip_v = torch.rand((count, 1, 1, 1), device=device) < 0.5
    bg = torch.where(flip_v, bg.flip(-2), bg)
    scale = torch.empty((count, 3, 1, 1), device=device).uniform_(0.72, 1.28)
    bias = torch.empty((count, 3, 1, 1), device=device).uniform_(-0.10, 0.10)
    return torch.clamp(bg * scale + bias, 0.0, 1.0)


def _compose_glyph_crops(tmpl_f16: torch.Tensor, bg_01: torch.Tensor) -> torch.Tensor:
    """Composite [N, 5, 48, 192] foreground template onto [N, 3, 48, 192] bg_01 -> [-1, 1] with exact 0.0 pad."""
    t = tmpl_f16.to(dtype=torch.float32)
    rgb_01 = torch.clamp(t[:, 0:3] + t[:, 3:4] * bg_01, 0.0, 1.0)
    return t[:, 4:5] * (rgb_01 * 2.0 - 1.0)


def _compose_glyph_crops_jittered(tmpl_f16: torch.Tensor, bg_01: torch.Tensor) -> torch.Tensor:
    """Composite foreground template with mild tint/exposure jitter while preserving exact 0.0 right-pad."""
    t = tmpl_f16.to(dtype=torch.float32)
    n = t.shape[0]
    dev = t.device
    fg_gain = torch.empty((n, 3, 1, 1), device=dev).uniform_(0.88, 1.12)
    exp_gain = torch.empty((n, 1, 1, 1), device=dev).uniform_(0.92, 1.08)
    exp_bias = torch.empty((n, 1, 1, 1), device=dev).uniform_(-0.03, 0.03)
    rgb_01 = torch.clamp((t[:, 0:3] * fg_gain + t[:, 3:4] * bg_01) * exp_gain + exp_bias, 0.0, 1.0)
    return t[:, 4:5] * (rgb_01 * 2.0 - 1.0)


def _build_hard_pair_order(pair_sim_f16: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Partition `n_pairs` into 8-pair hard-negative visual-stroke neighbor clusters (exact permutation)."""
    n_pairs = pair_sim_f16.shape[0]
    sim = pair_sim_f16.to(device=device, dtype=torch.float32) + 0.04 * torch.randn(pair_sim_f16.shape, device=device)
    sim.fill_diagonal_(-1e9)
    visited = torch.zeros(n_pairs, dtype=torch.bool, device=device)
    seeds = torch.randperm(n_pairs, device=device)
    order = torch.empty(n_pairs, dtype=torch.long, device=device)
    write_pos = 0
    cluster_sz = 8
    for s_idx in seeds.tolist():
        if bool(visited[s_idx].item()):
            continue
        row = sim[s_idx].masked_fill(visited, -1e9)
        row[s_idx] = 1e9
        k_take = min(cluster_sz, n_pairs - write_pos)
        picked = row.topk(k_take, dim=0).indices
        visited[picked] = True
        order[write_pos : write_pos + k_take] = picked
        write_pos += k_take
    return order


def _two_view_infonce_and_hard_neg(
    ea: torch.Tensor,
    eb: torch.Tensor,
    tau: float = 0.06,
    margin: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Compute symmetric 2K-way InfoNCE (tau=0.06, additive margin) + top-8 hard-negative repulsion."""
    kk = ea.shape[0]
    dev = ea.device
    eab = torch.cat([ea, eb], dim=0)
    sim = eab @ eab.T
    eye = torch.eye(2 * kk, dtype=torch.bool, device=dev)
    p_idx = torch.cat([torch.arange(kk, 2 * kk, device=dev), torch.arange(0, kk, device=dev)])
    rows = torch.arange(2 * kk, device=dev)

    logits = sim.clone()
    logits[rows, p_idx] -= margin
    logits = (logits / tau).masked_fill(eye, -1e9)
    loss_nce = F.cross_entropy(logits, p_idx)

    neg_sim = sim.masked_fill(eye, -1.0)
    neg_sim[rows, p_idx] = -1.0
    hard8 = neg_sim.topk(8, dim=-1).values
    loss_hard = F.relu(hard8 - 0.28).square().mean()

    with torch.no_grad():
        top1_acc = float((sim.masked_fill(eye, -1e9).argmax(dim=-1) == p_idx).to(torch.float32).mean().item())
    return loss_nce, loss_hard, top1_acc


def train_glyph_embed_net(
    device: torch.device,
    glyph_data: dict[str, Any],
    epochs: int = 240,
) -> GlyphEmbedNet:
    print("\n=== [2/3] Training GlyphEmbedNet (ZCA Stroke Descriptor + 3-View Supervised InfoNCE + GPU BG Compositing) ===", flush=True)
    fg_gpu = glyph_data["fg_templates"].to(device)  # [N_ids, 9, 5, 48, 192] float16
    u_main = glyph_data["u_main_tr"].to(device)     # [N_ids, 128] float32
    u_horiz = glyph_data["u_horiz_tr"].to(device)   # [N_ids, 128] float32
    is_vert = glyph_data["is_vert_tr"].to(device)   # [N_ids] bool
    pair_sim = glyph_data["pair_sim"].to(device)    # [N_ids // 2, N_ids // 2] float16
    bg_gpu = glyph_data["bg_bank"].to(device)       # [N_bg, 3, 48, 192] float16
    neg_gpu = glyph_data["neg_tr"].to(device)       # [N_neg, 3, 48, 192] float32
    n_ids = fg_gpu.shape[0]
    n_pairs = n_ids // 2
    n_neg = neg_gpu.shape[0]

    model = GlyphEmbedNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.6e-3, weight_decay=1e-4)
    ids_per_step = 256  # 128 pairs -> 256x3 random-BG views + 128 same-VN-box + 192 neg = 1088 crops/step
    pairs_per_step = ids_per_step // 2
    steps_per_ep = max(1, n_pairs // pairs_per_step)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=2e-5)

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        qat = ep > (epochs - 36)
        pair_perm = (
            _build_hard_pair_order(pair_sim, device)
            if (ep % 2 == 0)
            else torch.randperm(n_pairs, device=device)
        )
        loss_acc = 0.0
        top1_acc_sum = 0.0
        pos_cos_sum = 0.0
        for step in range(steps_per_ep):
            psel = pair_perm[step * pairs_per_step : (step + 1) * pairs_per_step]
            id_idx = torch.stack([2 * psel, 2 * psel + 1], dim=1).reshape(-1)
            k_ids = id_idx.shape[0]
            sb_count = 128
            id_sb = id_idx[:sb_count]

            s_a = torch.randint(0, 8, (k_ids,), device=device)
            s_b = (s_a + torch.randint(1, 8, (k_ids,), device=device)) % 8
            s_c = (s_b + torch.randint(1, 7, (k_ids,), device=device)) % 8
            s_c = torch.where(s_c == s_a, (s_c + 1) % 8, s_c)

            tmpl_a = fg_gpu[id_idx, s_a]
            tmpl_b = fg_gpu[id_idx, s_b]
            tmpl_c = fg_gpu[id_idx, s_c]
            tmpl_sb = fg_gpu[id_sb, 8]

            bg_a = _sample_augmented_bgs(bg_gpu, k_ids, device)
            bg_b = _sample_augmented_bgs(bg_gpu, k_ids, device)
            bg_c = _sample_augmented_bgs(bg_gpu, k_ids, device)
            bg_pair = _sample_augmented_bgs(bg_gpu, sb_count // 2, device).repeat_interleave(2, dim=0)

            xb_a = _compose_glyph_crops_jittered(tmpl_a, bg_a)
            xb_b = _compose_glyph_crops_jittered(tmpl_b, bg_b)
            xb_c = _compose_glyph_crops_jittered(tmpl_c, bg_c)
            xb_sb = _compose_glyph_crops(tmpl_sb, bg_pair)
            xb_pos = torch.cat([xb_a, xb_b, xb_c, xb_sb], dim=0)

            tgt_a = u_main[id_idx]
            tgt_sb = u_horiz[id_sb]
            tgt_pos = torch.cat([tgt_a, tgt_a, tgt_a, tgt_sb], dim=0)

            neg_idx = torch.randint(0, n_neg, (96,), device=device)
            xb_neg_bank = _sample_augmented_bgs(bg_gpu, 96, device) * 2.0 - 1.0
            xb_neg = torch.cat([neg_gpu[neg_idx], xb_neg_bank], dim=0)

            xb = torch.cat([xb_pos, xb_neg], dim=0)
            cls_target = torch.cat(
                [torch.ones(xb_pos.shape[0], device=device), torch.zeros(xb_neg.shape[0], device=device)],
                dim=0,
            )

            cls_logit, emb = model.forward_logits_and_embed(xb, qat=qat)
            loss_cls = F.binary_cross_entropy_with_logits(cls_logit, cls_target) * 1.5

            emb_pos = emb[: xb_pos.shape[0]]
            emb_va = emb_pos[0 : k_ids]
            emb_vb = emb_pos[k_ids : 2 * k_ids]
            emb_vc = emb_pos[2 * k_ids : 3 * k_ids]
            emb_vsb = emb_pos[3 * k_ids : 3 * k_ids + sb_count]

            nce_ab, hn_ab, top1_ab = _two_view_infonce_and_hard_neg(emb_va, emb_vb, tau=0.06, margin=0.10)
            nce_bc, hn_bc, top1_bc = _two_view_infonce_and_hard_neg(emb_vb, emb_vc, tau=0.06, margin=0.10)
            loss_nce = 0.5 * (nce_ab + nce_bc) * 2.0
            loss_hard_neg = 0.5 * (hn_ab + hn_bc) * 6.0

            cos_ab = (emb_va * emb_vb).sum(dim=-1)
            cos_bc = (emb_vb * emb_vc).sum(dim=-1)
            cos_ac = (emb_va * emb_vc).sum(dim=-1)
            align_3v = ((1.0 - cos_ab).mean() + (1.0 - cos_bc).mean() + (1.0 - cos_ac).mean()) / 3.0

            horiz_mask = ~is_vert[id_sb]
            align_sb = (
                (1.0 - (emb_vsb[horiz_mask] * emb_va[:sb_count][horiz_mask]).sum(dim=-1)).mean()
                if bool(horiz_mask.any().item())
                else torch.tensor(0.0, device=device)
            )
            loss_align = align_3v * 9.5 + align_sb * 4.0
            loss_teacher = (1.0 - (emb_pos * tgt_pos).sum(dim=-1)).mean() * 4.5

            sb_pairs = emb_vsb.view(sb_count // 2, 2, 128)
            cos_samebox_diffstr = (sb_pairs[:, 0] * sb_pairs[:, 1]).sum(dim=-1)
            loss_repel = F.relu(cos_samebox_diffstr - 0.10).square().mean() * 8.0

            loss = loss_cls + loss_nce + loss_hard_neg + loss_align + loss_teacher + loss_repel
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_acc += float(loss.item())
            top1_acc_sum += 0.5 * (top1_ab + top1_bc)
            pos_cos_sum += float(cos_ab.detach().mean().item())

        if ep == 1 or ep % 30 == 0 or ep == epochs:
            mode_lbl = "hard" if (ep % 2 == 0) else "rand"
            print(
                f"[Glyph] Epoch {ep:03d}/{epochs} ({mode_lbl}, qat={qat}) | loss={loss_acc / steps_per_ep:.4f} "
                f"| batch_top1={top1_acc_sum / steps_per_ep:.4f} | pos_cos={pos_cos_sum / steps_per_ep:.4f} "
                f"| elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    del fg_gpu, bg_gpu, neg_gpu, u_main, u_horiz, is_vert, pair_sim
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model


def evaluate_glyph_embed_net(
    model: GlyphEmbedNet,
    glyph_data: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        q_prob, q_emb = model(glyph_data["ev_query"].to(device), qat=False)
        g_prob, g_emb = model(glyph_data["ev_gallery"].to(device), qat=False)
        sa_prob, sa_emb = model(glyph_data["ev_samebox_a"].to(device), qat=False)
        sb_prob, sb_emb = model(glyph_data["ev_samebox_b"].to(device), qat=False)
        n_prob, _ = model(glyph_data["neg_ev"].to(device), qat=False)

    pos_probs = torch.cat([q_prob, g_prob, sa_prob, sb_prob], dim=0).cpu().numpy()
    neg_probs = n_prob.cpu().numpy()
    cls_acc = float(((pos_probs >= 0.5).sum() + (neg_probs < 0.5).sum()) / (pos_probs.size + neg_probs.size))

    sim_qg = (q_emb @ g_emb.T).cpu().numpy()
    top1 = float((sim_qg.argmax(axis=1) == np.arange(sim_qg.shape[0])).mean())
    same_str_diff_bg_cos = float(np.diag(sim_qg).mean())
    same_box_diff_str_cos = float((sa_emb * sb_emb).sum(dim=-1).mean().item())

    metrics = {
        "glyph_text_cls_acc": round(cls_acc, 4),
        "glyph_diff_bg_top1": round(top1, 4),
        "glyph_same_str_diff_bg_cos": round(same_str_diff_bg_cos, 4),
        "glyph_same_box_diff_str_cos": round(same_box_diff_str_cos, 4),
    }
    print(f"[Eval Glyph FP16] {metrics}", flush=True)
    return metrics


def train_shot_chapter_net(
    device: torch.device,
    pools: dict[str, Any],
    renderer: BilingualTextRenderer,
    epochs: int = 42,
    warm_tensors: dict[str, np.ndarray] | None = None,
) -> tuple[ShotChapterNet, tuple[torch.Tensor, torch.Tensor, np.ndarray]]:
    print("\n=== [3/3] Generating & Training ShotChapterNet (Hard Cuts, Dissolves, Chapters & Dead-Air) ===", flush=True)
    t0 = time.time()
    x_ev, y_ev, cut_kind_ev = generate_temporal_dataset(pools, renderer, n_clips=512, seq_len=128, split="eval", seed=202642)
    if warm_tensors is not None:
        model = ShotChapterNet().to(device)
        model.load_exported_tensors(warm_tensors)
        print(f"[Temporal] Loaded verified FFNV v1 weights (eval={x_ev.shape[0]}x128 built in {time.time() - t0:.1f}s)", flush=True)
        return model, (x_ev, y_ev, cut_kind_ev)
    x_tr, y_tr, _ = generate_temporal_dataset(pools, renderer, n_clips=4096, seq_len=128, split="train", seed=202641)
    print(f"[Temporal] Built train={x_tr.shape[0]}x128, eval={x_ev.shape[0]}x128 in {time.time() - t0:.1f}s", flush=True)

    model = ShotChapterNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.4e-3, weight_decay=1e-4)
    batch_size = 64
    n_tr = x_tr.shape[0]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=epochs * ((n_tr + batch_size - 1) // batch_size),
        eta_min=2e-5,
    )
    pos_weight = torch.tensor([3.8, 3.5, 2.2], device=device).view(1, 1, 3)

    t_train = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        qat = ep > (epochs - 10)
        perm = torch.randperm(n_tr)
        loss_acc = 0.0
        n_steps = 0
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_tr[idx].to(device)
            yb = y_tr[idx].to(device)
            logits, _, _ = model.forward_logits_and_features(xb, qat=qat)
            bce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_weight)
            probs = torch.sigmoid(logits)
            inter = (probs * yb).sum(dim=(0, 1))
            denom = (probs + yb).sum(dim=(0, 1))
            dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
            loss = bce + 1.4 * dice

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_acc += float(loss.item())
            n_steps += 1

        if ep == 1 or ep % 7 == 0 or ep == epochs:
            print(
                f"[Temporal] Epoch {ep:02d}/{epochs} (qat={qat}) | loss={loss_acc / max(1, n_steps):.4f} "
                f"| elapsed={time.time() - t_train:.1f}s",
                flush=True,
            )

    del x_tr, y_tr
    gc.collect()
    return model, (x_ev, y_ev, cut_kind_ev)


def evaluate_shot_chapter_net(
    model: ShotChapterNet,
    eval_pack: tuple[torch.Tensor, torch.Tensor, np.ndarray],
    device: torch.device,
) -> dict[str, float]:
    x_ev, y_ev, cut_kind_ev = eval_pack
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, x_ev.shape[0], 64):
            pb = model(x_ev[s : s + 64].to(device), qat=False).cpu().numpy()
            preds.append(pb)
    all_p = np.concatenate(preds, axis=0)
    all_y = y_ev.numpy()

    shot_f1, shot_iou = _binary_f1_and_iou(all_p[:, :, 0], all_y[:, :, 0], thresh=0.5)
    chap_f1, chap_iou = _binary_f1_and_iou(all_p[:, :, 1], all_y[:, :, 1], thresh=0.5)
    dead_f1, dead_iou = _binary_f1_and_iou(all_p[:, :, 2], all_y[:, :, 2], thresh=0.5)

    hard_recall = float((all_p[:, :, 0][cut_kind_ev == 1] >= 0.5).mean()) if (cut_kind_ev == 1).any() else 1.0
    diss_recall = float((all_p[:, :, 0][cut_kind_ev == 2] >= 0.5).mean()) if (cut_kind_ev == 2).any() else 1.0

    metrics = {
        "temporal_shot_cut_f1": round(shot_f1, 4),
        "temporal_shot_cut_iou": round(shot_iou, 4),
        "temporal_hard_cut_recall": round(hard_recall, 4),
        "temporal_dissolve_recall": round(diss_recall, 4),
        "temporal_chapter_f1": round(chap_f1, 4),
        "temporal_chapter_iou": round(chap_iou, 4),
        "temporal_dead_air_f1": round(dead_f1, 4),
        "temporal_dead_air_iou": round(dead_iou, 4),
    }
    print(f"[Eval Temporal FP16] {metrics}", flush=True)
    return metrics


def build_golden_vectors(
    spatial: SpatialBoxNet,
    glyph: GlyphEmbedNet,
    temporal: ShotChapterNet,
    container_meta: dict[str, object],
    device: torch.device,
) -> dict[str, Any]:
    """Generate deterministic integer-formula golden vectors for C++20 (< 2e-3) parity tests."""
    spatial.eval()
    glyph.eval()
    temporal.eval()

    yy, xx, cc = np.meshgrid(
        np.arange(384, dtype=np.int64),
        np.arange(640, dtype=np.int64),
        np.arange(3, dtype=np.int64),
        indexing="ij",
    )
    sp_u8 = ((yy * 131 + xx * 17 + cc * 53) % 256).astype(np.uint8)
    sp_m11 = (torch.from_numpy(sp_u8.transpose(2, 0, 1)).unsqueeze(0).to(device, torch.float32) / 255.0) * 2.0 - 1.0
    with torch.no_grad():
        sp_probs = spatial(sp_m11, qat=False).squeeze(0).cpu().numpy()

    gy_a, gx_a, gc_a = np.meshgrid(np.arange(48), np.arange(120), np.arange(3), indexing="ij")
    gl_horiz_u8 = ((gy_a * 73 + gx_a * 29 + gc_a * 41) % 256).astype(np.uint8)
    gl_horiz_in = torch.from_numpy(canonicalize_glyph_crop_np(gl_horiz_u8)).unsqueeze(0).to(device)

    gy_b, gx_b, gc_b = np.meshgrid(np.arange(140), np.arange(48), np.arange(3), indexing="ij")
    gl_vert_u8 = ((gy_b * 89 + gx_b * 31 + gc_b * 59) % 256).astype(np.uint8)
    gl_vert_in = torch.from_numpy(canonicalize_glyph_crop_np(gl_vert_u8)).unsqueeze(0).to(device)

    with torch.no_grad():
        gl_h_prob, gl_h_emb = glyph(gl_horiz_in, qat=False)
        gl_v_prob, gl_v_emb = glyph(gl_vert_in, qat=False)

    tm_u8 = np.zeros((16, 36, 64, 3), dtype=np.uint8)
    ty, tx, tc = np.meshgrid(np.arange(36), np.arange(64), np.arange(3), indexing="ij")
    for t in range(5):
        tm_u8[t] = ((ty * 37 + tx * 13 + t * 7 + tc * 23) % 256).astype(np.uint8)
    for t in range(5, 11):
        tm_u8[t] = ((ty * 97 + tx * 53 + t * 11 + tc * 67) % 256).astype(np.uint8)
    tm_u8[11:16] = 3
    tm_rgb01 = torch.from_numpy(tm_u8.transpose(0, 3, 1, 2)).unsqueeze(0).to(device, torch.float32) / 255.0
    with torch.no_grad():
        tm_logits, tm_stats16, tm_vvis = temporal.forward_logits_and_features(tm_rgb01, qat=False)
        tm_probs = torch.sigmoid(tm_logits).squeeze(0).cpu().numpy()

    return {
        "container": {
            **container_meta,
            "data_offset_convention": "byte_offset_from_raw_stream_start",
        },
        "spatial": {
            "formula_uint8_hwc_384x640x3": "(y * 131 + x * 17 + c * 53) % 256",
            "channel_means": [round(float(sp_probs[c].mean()), 6) for c in range(4)],
            "channel_maxes": [round(float(sp_probs[c].max()), 6) for c in range(4)],
            "sample_points_ch_r_c": [
                {"ch": int(ch), "r": int(r), "c": int(col), "prob": round(float(sp_probs[ch, r, col]), 6)}
                for ch in range(4)
                for (r, col) in ((0, 0), (24, 40), (48, 80), (72, 120), (95, 159))
            ],
            "center_patch_4x8x8_r44_c76": np.round(sp_probs[:, 44:52, 76:84], 6).tolist(),
        },
        "glyph": {
            "horiz_48x120": {
                "formula_uint8_hwc_48x120x3": "(y * 73 + x * 29 + c * 41) % 256",
                "text_prob": round(float(gl_h_prob.item()), 6),
                "embed_128": np.round(gl_h_emb.squeeze(0).cpu().numpy(), 6).tolist(),
            },
            "vert_140x48_rot90cw": {
                "formula_uint8_hwc_140x48x3": "(y * 89 + x * 31 + c * 59) % 256",
                "text_prob": round(float(gl_v_prob.item()), 6),
                "embed_128": np.round(gl_v_emb.squeeze(0).cpu().numpy(), 6).tolist(),
            },
        },
        "temporal": {
            "formula_T16_hwc_36x64x3": {
                "t_0_to_4": "(y * 37 + x * 13 + t * 7 + c * 23) % 256",
                "t_5_to_10": "(y * 97 + x * 53 + t * 11 + c * 67) % 256",
                "t_11_to_15": "3",
            },
            "stats_16": np.round(tm_stats16.squeeze(0).cpu().numpy(), 6).tolist(),
            "v_vis_first8": np.round(tm_vvis.squeeze(0)[:, :8].cpu().numpy(), 6).tolist(),
            "probs_16x3": np.round(tm_probs, 6).tolist(),
        },
    }


def assert_all_gates(metrics: dict[str, float]) -> None:
    checks = [
        ("spatial_text_core_f1 >= 0.90", metrics["spatial_text_core_f1"] >= 0.90),
        ("spatial_text_full_f1 >= 0.90", metrics["spatial_text_full_f1"] >= 0.90),
        ("spatial_face_f1 >= 0.90", metrics["spatial_face_f1"] >= 0.90),
        ("spatial_chat_hud_f1 >= 0.90", metrics["spatial_chat_hud_f1"] >= 0.90),
        ("spatial_pure_neg_fpr < 0.02", metrics["spatial_pure_neg_fpr"] < 0.02),
        ("glyph_text_cls_acc >= 0.98", metrics["glyph_text_cls_acc"] >= 0.98),
        ("glyph_diff_bg_top1 >= 0.95", metrics["glyph_diff_bg_top1"] >= 0.95),
        ("glyph_same_str_diff_bg_cos >= 0.90", metrics["glyph_same_str_diff_bg_cos"] >= 0.90),
        ("glyph_same_box_diff_str_cos < 0.35", metrics["glyph_same_box_diff_str_cos"] < 0.35),
        ("temporal_shot_cut_f1 >= 0.95", metrics["temporal_shot_cut_f1"] >= 0.95),
        ("temporal_chapter_f1 >= 0.92", metrics["temporal_chapter_f1"] >= 0.92),
        ("temporal_dead_air_iou >= 0.94", metrics["temporal_dead_air_iou"] >= 0.94),
    ]
    failed = [desc for desc, ok in checks if not ok]
    if failed:
        raise RuntimeError(f"Held-out FP16 gate failure(s): {failed} | metrics={metrics}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train unified FFNZ/FFNV v1 neural vision suite.")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--yunet-onnx", type=str, default="yunet.onnx")
    ap.add_argument("--warm-start", type=str, default="")
    ap.add_argument(
        "--glyph-only",
        action="store_true",
        help="Load SpatialBoxNet and ShotChapterNet verbatim from --warm-start and train only GlyphEmbedNet.",
    )
    args = ap.parse_args()

    torch.manual_seed(202650)
    np.random.seed(202650)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== Unified FFNZ/FFNV v1 Suite Training on {gpu_name} ===", flush=True)

    warm_tensors: dict[str, np.ndarray] | None = None
    if args.warm_start and Path(args.warm_start).is_file():
        warm_tensors, _ = unpack_ffnz_bundle(args.warm_start)
        print(f"[WarmStart] Loaded {len(warm_tensors)} FP16 tensors from {args.warm_start}", flush=True)
    if args.glyph_only and warm_tensors is None:
        raise ValueError("--glyph-only requires --warm-start pointing to an existing FFNZ v1 bundle")

    renderer = BilingualTextRenderer()
    print(f"[Fonts] Discovered CJK={len(renderer.cjk_paths)}, Latin={len(renderer.latin_paths)}", flush=True)
    if not renderer.cjk_paths:
        raise RuntimeError("No CJK TrueType/OpenType font found; install fonts-noto-cjk first")

    train_strings, eval_strings = build_disjoint_string_banks()
    print(f"[Strings] Disjoint EN+JP banks: train={len(train_strings)}, eval={len(eval_strings)}", flush=True)

    pools = stream_real_image_pools(yunet_path=args.yunet_onnx)

    if args.glyph_only:
        assert warm_tensors is not None
        t_sp = time.time()
        spatial_eval_pack = generate_spatial_dataset(pools, eval_strings, renderer, n_samples=960, split="eval", seed=202632)
        spatial_model = SpatialBoxNet().to(device)
        spatial_model.load_exported_tensors(warm_tensors)
        print(f"\n=== [1/3] Loaded SpatialBoxNet verbatim from --warm-start (eval=960 built in {time.time() - t_sp:.1f}s) ===", flush=True)
    else:
        spatial_model, spatial_eval_pack = train_spatial_box_net(
            device, pools, train_strings, eval_strings, renderer, warm_tensors=warm_tensors
        )
    glyph_data = generate_glyph_datasets(pools, train_strings, eval_strings, renderer)
    glyph_model = train_glyph_embed_net(device, glyph_data)
    temporal_model, temporal_eval_pack = train_shot_chapter_net(
        device, pools, renderer, warm_tensors=warm_tensors
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "vision_v1.s00"

    tensors: dict[str, np.ndarray] = {}
    spatial_model.export_tensors(tensors)
    glyph_model.export_tensors(tensors)
    temporal_model.export_tensors(tensors)
    pack_meta = pack_ffnz_bundle(tensors, bundle_path, level=6)
    print(f"\n=== Packed {bundle_path.name}: {json.dumps(pack_meta, indent=2)} ===", flush=True)

    reloaded_tensors, unpack_meta = unpack_ffnz_bundle(bundle_path)
    spatial_reloaded = SpatialBoxNet().to(device)
    glyph_reloaded = GlyphEmbedNet().to(device)
    temporal_reloaded = ShotChapterNet().to(device)
    spatial_reloaded.load_exported_tensors(reloaded_tensors)
    glyph_reloaded.load_exported_tensors(reloaded_tensors)
    temporal_reloaded.load_exported_tensors(reloaded_tensors)

    all_metrics: dict[str, Any] = {}
    all_metrics.update(evaluate_spatial_box_net(spatial_reloaded, spatial_eval_pack, device))
    all_metrics.update(evaluate_glyph_embed_net(glyph_reloaded, glyph_data, device))
    all_metrics.update(evaluate_shot_chapter_net(temporal_reloaded, temporal_eval_pack, device))
    assert_all_gates(all_metrics)

    golden = build_golden_vectors(spatial_reloaded, glyph_reloaded, temporal_reloaded, unpack_meta, device)
    golden["held_out_metrics"] = all_metrics
    golden["gpu_name"] = gpu_name

    golden_path = out_dir / "golden_vectors.json"
    golden_path.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    metrics_path = out_dir / "neural_metrics.json"
    metrics_path.write_text(json.dumps({**unpack_meta, **all_metrics, "gpu_name": gpu_name}, indent=2), encoding="utf-8")

    print("\n=== ALL HELD-OUT FP16 GATES PASSED ===", flush=True)
    print(json.dumps({**unpack_meta, **all_metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
