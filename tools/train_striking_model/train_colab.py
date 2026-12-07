"""End-to-end open-vocabulary StrikeMamba-XL distillation, anti-collapse gates, and FFMS v2 sharding."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor

from .augmentations import (
    HARD_NEGATIVE_KINDS,
    apply_positive_hud_overlay,
    build_climax_microburst_triplet,
    synthesize_hard_negative,
)
from .distill_teachers import (
    UNSEEN_OPEN_VOCAB_SHORT_QUERIES,
    build_100k_prompt_corpus,
    run_openvocab_clip_teacher,
    run_qwen_vl_critic,
    stream_multimodal_frames,
)
from .ffms_container import (
    DEFAULT_MAX_SHARD_BYTES,
    FfmsV2Bundle,
    StrikeMambaConfig,
    WordPieceTokenizer,
    build_wordpiece_vocab,
    pack_ffms_v2,
    unpack_ffms_v2,
    write_ffms_shards,
)
from .student_arch import (
    StrikeMambaXL,
    compute_final_strike_score,
    compute_motion_4vec,
    preprocess_anyres_frame,
)


def _select_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
    return torch.float16


def _crop_16_9(img: Image.Image) -> Image.Image:
    """Center-crop image to 16:9 widescreen aspect ratio (512x288) matching 1280x720 / 1920x1080 video."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    target_aspect = 16.0 / 9.0
    src_aspect = w / max(1, h)
    if src_aspect > target_aspect:
        cw = max(16, int(round(h * target_aspect)))
        x0 = (w - cw) // 2
        rgb = rgb.crop((x0, 0, x0 + cw, h))
    else:
        ch = max(16, int(round(w / target_aspect)))
        y0 = (h - ch) // 2
        rgb = rgb.crop((0, y0, w, y0 + ch))
    return rgb.resize((512, 288), Image.Resampling.BILINEAR)


@torch.no_grad()
def _precompute_anyres_dataset(
    images: list[Image.Image],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU precomputation of AnyRes + Top-48 Foveated patches stored compactly in CPU FP16."""
    n = len(images)
    glob_all = torch.empty((n, 144, 768), dtype=torch.float16)
    fov_all = torch.empty((n, 48, 768), dtype=torch.float16)
    idx_all = torch.empty((n, 48), dtype=torch.int64)
    motion_single = torch.empty((n, 4), dtype=torch.float32)

    t0 = time.time()
    for i, img in enumerate(images):
        rgb = to_tensor(img).to(device)
        gp, fp, fi, luma = preprocess_anyres_frame(rgb)
        m4 = compute_motion_4vec(luma.unsqueeze(0), is_single_image=True)[0]
        glob_all[i] = gp.to(torch.float16).cpu()
        fov_all[i] = fp.to(torch.float16).cpu()
        idx_all[i] = fi.cpu()
        motion_single[i] = m4.cpu()
        if (i + 1) % 1500 == 0 or (i + 1) == n:
            print(
                f"[Preproc] AnyRes+Foveated {i + 1}/{n} frames ({(i + 1) / max(1e-3, time.time() - t0):.0f} fps)",
                flush=True,
            )
    return glob_all, fov_all, idx_all, motion_single


@torch.no_grad()
def _precompute_temporal_bursts(
    bursts: list[tuple[list[Image.Image], float, np.ndarray]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute [N_burst, 3, ...] AnyRes + true temporal motion 4-vectors + delta_tau_sec."""
    nb = len(bursts)
    glob_b = torch.empty((nb, 3, 144, 768), dtype=torch.float16)
    fov_b = torch.empty((nb, 3, 48, 768), dtype=torch.float16)
    idx_b = torch.empty((nb, 3, 48), dtype=torch.int64)
    mot_b = torch.empty((nb, 3, 4), dtype=torch.float32)
    dt_b = torch.empty((nb, 3, 2), dtype=torch.float32)
    tgt_b = torch.empty((nb, 3, 3), dtype=torch.float32)

    for b, (frames, dt_sec, targets) in enumerate(bursts):
        lumas: list[torch.Tensor] = []
        for t, frm in enumerate(frames):
            gp, fp, fi, luma = preprocess_anyres_frame(to_tensor(frm).to(device))
            glob_b[b, t] = gp.to(torch.float16).cpu()
            fov_b[b, t] = fp.to(torch.float16).cpu()
            idx_b[b, t] = fi.cpu()
            lumas.append(luma)
        luma_seq = torch.stack(lumas, dim=0)
        mot_b[b] = compute_motion_4vec(luma_seq, is_single_image=False).cpu()
        dt_b[b] = torch.tensor([[0.0, dt_sec], [dt_sec, dt_sec], [dt_sec, 0.0]], dtype=torch.float32)
        tgt_b[b] = torch.from_numpy(targets)
    return glob_b, fov_b, idx_b, mot_b, dt_b, tgt_b


def run_training_pipeline(
    output_dir: Path,
    clean_frame_budget: int = 0,
    prompt_budget: int = 110_000,
    epochs: int = 14,
    seed: int = 2026,
    cache_file: Path | None = None,
) -> dict[str, object]:
    """Execute open-vocabulary Dual-Foundation Distillation and write validated FFMS v2 shards."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for StrikeMamba-XL distillation")

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    vram_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
    amp_dtype = _select_amp_dtype(device)

    if clean_frame_budget <= 0:
        clean_frame_budget = 9000 if vram_gb >= 70.0 else (6400 if vram_gb >= 22.0 else 3000)

    print(
        f"=== Open-Vocab StrikeMamba-XL Distillation on {gpu_name} ({vram_gb:.1f} GB VRAM, dtype={amp_dtype}) ===",
        flush=True,
    )

    if cache_file is not None and cache_file.exists():
        print(f"[Cache] Reloading precomputed open-vocab teacher & AnyRes tensors from {cache_file}...", flush=True)
        cached = torch.load(cache_file, map_location="cpu", weights_only=False)
        vocab = cached["vocab"]
        corpus_stats = cached.get("corpus_stats", {})
        txt_512_corpus = cached["txt_512_corpus"]
        cap_512_all = cached["cap_512_all"]
        short_512_all = cached["short_512_all"]
        unseen_ov_512 = cached["unseen_ov_512"]
        n_tr = cached["n_tr"]
        tr_kind = cached["tr_kind"]
        ev_kind = cached["ev_kind"]
        tr_hud_pairs = cached["tr_hud_pairs"]
        ev_hud_pairs = cached["ev_hud_pairs"]
        tr_attr_np = cached["tr_attr_np"]
        ev_attr_np = cached["ev_attr_np"]
        tr_vis_512_np = cached["tr_vis_512_np"]
        ev_vis_512_np = cached["ev_vis_512_np"]
        corpus_tok_ids = cached["corpus_tok_ids"]
        tr_cap_ids = cached["tr_cap_ids"]
        ev_cap_ids = cached["ev_cap_ids"]
        tr_short_ids = cached["tr_short_ids"]
        ev_short_ids = cached["ev_short_ids"]
        unseen_ov_ids = cached["unseen_ov_ids"]
        tr_glob, tr_fov, tr_fidx, tr_mot = cached["tr_anyres"]
        ev_glob, ev_fov, ev_fidx, ev_mot = cached["ev_anyres"]
        tr_b_glob, tr_b_fov, tr_b_idx, tr_b_mot, tr_b_dt, tr_b_tgt = cached["tr_bursts"]
        ev_b_glob, ev_b_fov, ev_b_idx, ev_b_mot, ev_b_dt, ev_b_tgt = cached["ev_bursts"]
        del cached
        gc.collect()
    else:
        # 1. Stream diverse open-vocabulary frames across 9 shard-shuffled HF datasets + multi-domain YouTube clips
        base_imgs, base_caps, _, _ = stream_multimodal_frames(target_clean_frames=clean_frame_budget)
        n_base = len(base_imgs)
        perm = rng.permutation(n_base)
        n_eval_base = max(320, int(n_base * 0.12))
        eval_base_idx = perm[:n_eval_base]
        train_base_idx = perm[n_eval_base:]

        train_seed_caps = [base_caps[int(i)] for i in train_base_idx if len(base_caps[int(i)].split()) >= 4]
        eval_excl_caps = {base_caps[int(i)] for i in eval_base_idx if len(base_caps[int(i)].split()) >= 3}

        # 2. Score stratified anchor subset with Qwen2.5-VL next-token critic
        qwen_idx, qwen_scores = run_qwen_vl_critic(
            base_imgs,
            device=device,
            max_direct_samples=1400 if vram_gb >= 70.0 else (960 if vram_gb >= 22.0 else 480),
            batch_size=40 if vram_gb >= 70.0 else (24 if vram_gb >= 22.0 else 12),
        )

        # 3. Build 110k+ natural-English open-vocabulary prompt corpus (>=85% real captions + extracted CLI phrases)
        corpus_stats: dict[str, object] = {}
        prompt_corpus = build_100k_prompt_corpus(
            train_seed_caps,
            target_count=prompt_budget,
            exclude_captions=eval_excl_caps,
            stats_out=corpus_stats,
        )
        if prompt_budget >= 100_000:
            auth_frac = float(corpus_stats.get("authentic_fraction", 0.0))
            if auth_frac < 0.85:
                raise RuntimeError(f"Prompt corpus authentic fraction {auth_frac:.4f} < 0.85")
        print(f"[Vocab] Building 16,384-token WordPiece vocab over {len(prompt_corpus):,} prompts...", flush=True)
        vocab = build_wordpiece_vocab(prompt_corpus, vocab_size=16384)
        tokenizer = WordPieceTokenizer(vocab, max_seq_len=64)

        # 4. Expand train/eval splits (50% 16:9 widescreen + 50% native aspect so 1280x720 & 4:3 both excel)
        def _expand_split(indices: np.ndarray, hud_ratio: float, neg_ratio: float):
            split_imgs: list[Image.Image] = []
            split_caps: list[str] = []
            split_kind: list[int] = []  # 0=clean, 1=hud_pair, 2=hard_neg
            clean_to_hud_pairs: list[tuple[int, int]] = []
            neg_cap_targets: list[float] = []
            base_ref: list[int] = []

            for k_ord, b_idx in enumerate(indices):
                src_im = base_imgs[int(b_idx)]
                clean_im = _crop_16_9(src_im) if (k_ord % 2 == 1) else src_im
                clean_slot = len(split_imgs)
                split_imgs.append(clean_im)
                split_caps.append(base_caps[int(b_idx)])
                split_kind.append(0)
                neg_cap_targets.append(0.0)
                base_ref.append(int(b_idx))

                if rng.random() < hud_ratio:
                    hud_slot = len(split_imgs)
                    split_imgs.append(apply_positive_hud_overlay(src_im, rng))
                    split_caps.append(base_caps[int(b_idx)])
                    split_kind.append(1)
                    neg_cap_targets.append(0.0)
                    base_ref.append(int(b_idx))
                    clean_to_hud_pairs.append((clean_slot, hud_slot))

                if rng.random() < neg_ratio:
                    kind = HARD_NEGATIVE_KINDS[int(rng.integers(0, len(HARD_NEGATIVE_KINDS)))]
                    neg_im, neg_cap, cap_score = synthesize_hard_negative(src_im, kind, rng)
                    split_imgs.append(neg_im)
                    split_caps.append(neg_cap)
                    split_kind.append(2)
                    neg_cap_targets.append(cap_score)
                    base_ref.append(-1)

            return (
                split_imgs,
                split_caps,
                np.asarray(split_kind),
                clean_to_hud_pairs,
                np.asarray(neg_cap_targets, dtype=np.float32),
                np.asarray(base_ref),
            )

        tr_imgs, tr_caps, tr_kind, tr_hud_pairs, tr_neg_cap, tr_bref = _expand_split(
            train_base_idx, hud_ratio=0.34, neg_ratio=0.36
        )
        ev_imgs, ev_caps, ev_kind, ev_hud_pairs, ev_neg_cap, ev_bref = _expand_split(
            eval_base_idx, hud_ratio=0.60, neg_ratio=0.60
        )
        n_tr = len(tr_imgs)

        # 5. Run native 512-D CLIP-ViT-B/16 teacher across base + train + eval + short queries + 110k+ prompts
        combined_imgs = base_imgs + tr_imgs + ev_imgs
        combined_caps = base_caps + tr_caps + ev_caps
        print(
            f"[Distill] Total split frames={n_tr + len(ev_imgs):,} (train={n_tr:,}, eval={len(ev_imgs):,}), "
            f"prompts={len(prompt_corpus):,}",
            flush=True,
        )
        (
            vis_512_split,
            txt_512_corpus,
            cap_512_split,
            short_512_split,
            resolved_split_caps,
            resolved_short_caps,
            unseen_ov_512,
            base_calibrated,
        ) = run_openvocab_clip_teacher(
            images=combined_imgs,
            prompt_corpus=prompt_corpus,
            frame_captions=combined_caps,
            natural_ref_captions=train_seed_caps,
            qwen_anchor_idx=qwen_idx,
            qwen_anchor_scores=qwen_scores,
            train_base_idx=train_base_idx,
            n_base_clean=n_base,
            n_train_frames=n_tr,
            device=device,
            img_batch_size=256 if vram_gb >= 70.0 else (192 if vram_gb >= 38.0 else (128 if vram_gb >= 22.0 else 64)),
            txt_batch_size=2048 if vram_gb >= 70.0 else (1024 if vram_gb >= 38.0 else 512),
        )
        del combined_imgs, combined_caps
        gc.collect()

        tr_caps = resolved_split_caps[:n_tr]
        ev_caps = resolved_split_caps[n_tr:]
        tr_short_caps = resolved_short_caps[:n_tr]
        ev_short_caps = resolved_short_caps[n_tr:]
        cap_512_all = cap_512_split
        short_512_all = short_512_split

        def _build_split_targets(
            kinds: np.ndarray,
            brefs: np.ndarray,
            neg_caps: np.ndarray,
            vis_emb: np.ndarray,
            hud_pairs: list[tuple[int, int]],
            cap_offset_idx: int,
            caps_list: list[str],
            short_caps_list: list[str],
        ) -> tuple[np.ndarray, np.ndarray]:
            n_s = len(kinds)
            attr = np.zeros((n_s, 3), dtype=np.float32)
            v_tgt = vis_emb.copy()
            for i in range(n_s):
                if kinds[i] == 2:
                    attr[i, 0] = neg_caps[i]
                    attr[i, 1] = 0.02
                    attr[i, 2] = 1.00
                else:
                    aes, cli, _ = base_calibrated[brefs[i]]
                    attr[i] = (aes, cli, 0.0)

            for c_idx, h_idx in hud_pairs:
                attr[h_idx] = attr[c_idx]
                attr[h_idx, 2] = 0.0
                v_tgt[h_idx] = v_tgt[c_idx]
                caps_list[h_idx] = caps_list[c_idx]
                short_caps_list[h_idx] = short_caps_list[c_idx]
                cap_512_all[cap_offset_idx + h_idx] = cap_512_all[cap_offset_idx + c_idx]
                short_512_all[cap_offset_idx + h_idx] = short_512_all[cap_offset_idx + c_idx]
            return attr, v_tgt

        tr_attr_np, tr_vis_512_np = _build_split_targets(
            tr_kind, tr_bref, tr_neg_cap, vis_512_split[:n_tr], tr_hud_pairs, 0, tr_caps, tr_short_caps
        )
        ev_attr_np, ev_vis_512_np = _build_split_targets(
            ev_kind, ev_bref, ev_neg_cap, vis_512_split[n_tr:], ev_hud_pairs, n_tr, ev_caps, ev_short_caps
        )

        # Build >= 240 train and >= 72 eval 3-frame temporal climax micro-bursts
        def _make_bursts(indices: np.ndarray, max_bursts: int):
            out = []
            for b_idx in indices:
                aes0, cli0, jnk0 = base_calibrated[int(b_idx)]
                if jnk0 <= 0.30 and aes0 >= 0.50:
                    out.append(build_climax_microburst_triplet(base_imgs[int(b_idx)], float(aes0), float(cli0), rng))
                    if len(out) >= max_bursts:
                        break
            return out

        tr_bursts = _make_bursts(train_base_idx, max_bursts=640 if vram_gb >= 70.0 else 320)
        ev_bursts = _make_bursts(eval_base_idx, max_bursts=160 if vram_gb >= 70.0 else 96)
        print(f"[Bursts] Built 3-frame Bi-Mamba climax bursts: train={len(tr_bursts)}, eval={len(ev_bursts)}", flush=True)
        if len(tr_bursts) < 240 or len(ev_bursts) < 72:
            raise RuntimeError(f"Insufficient climax micro-bursts: train={len(tr_bursts)}, eval={len(ev_bursts)}")
        del base_imgs
        gc.collect()

        print("[Tokenize] Encoding prompt bank + full captions + short 2-5w CLI queries with WordPiece...", flush=True)
        corpus_tok_ids = torch.from_numpy(tokenizer.encode_batch(prompt_corpus))
        tr_cap_ids = torch.from_numpy(tokenizer.encode_batch(tr_caps))
        ev_cap_ids = torch.from_numpy(tokenizer.encode_batch(ev_caps))
        tr_short_ids = torch.from_numpy(tokenizer.encode_batch(tr_short_caps))
        ev_short_ids = torch.from_numpy(tokenizer.encode_batch(ev_short_caps))
        unseen_ov_ids = torch.from_numpy(tokenizer.encode_batch(list(UNSEEN_OPEN_VOCAB_SHORT_QUERIES)))
        del (
            prompt_corpus,
            tr_caps,
            ev_caps,
            tr_short_caps,
            ev_short_caps,
            resolved_split_caps,
            resolved_short_caps,
            vis_512_split,
        )
        gc.collect()

        tr_glob, tr_fov, tr_fidx, tr_mot = _precompute_anyres_dataset(tr_imgs, device)
        del tr_imgs
        gc.collect()
        ev_glob, ev_fov, ev_fidx, ev_mot = _precompute_anyres_dataset(ev_imgs, device)
        del ev_imgs
        gc.collect()
        tr_b_glob, tr_b_fov, tr_b_idx, tr_b_mot, tr_b_dt, tr_b_tgt = _precompute_temporal_bursts(tr_bursts, device)
        del tr_bursts
        gc.collect()
        ev_b_glob, ev_b_fov, ev_b_idx, ev_b_mot, ev_b_dt, ev_b_tgt = _precompute_temporal_bursts(ev_bursts, device)
        del ev_bursts
        gc.collect()
        torch.cuda.empty_cache()

        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "vocab": vocab,
                    "corpus_stats": corpus_stats,
                    "txt_512_corpus": txt_512_corpus,
                    "cap_512_all": cap_512_all,
                    "short_512_all": short_512_all,
                    "unseen_ov_512": unseen_ov_512,
                    "n_tr": n_tr,
                    "tr_kind": tr_kind,
                    "ev_kind": ev_kind,
                    "tr_hud_pairs": tr_hud_pairs,
                    "ev_hud_pairs": ev_hud_pairs,
                    "tr_attr_np": tr_attr_np,
                    "ev_attr_np": ev_attr_np,
                    "tr_vis_512_np": tr_vis_512_np,
                    "ev_vis_512_np": ev_vis_512_np,
                    "corpus_tok_ids": corpus_tok_ids,
                    "tr_cap_ids": tr_cap_ids,
                    "ev_cap_ids": ev_cap_ids,
                    "tr_short_ids": tr_short_ids,
                    "ev_short_ids": ev_short_ids,
                    "unseen_ov_ids": unseen_ov_ids,
                    "tr_anyres": (tr_glob, tr_fov, tr_fidx, tr_mot),
                    "ev_anyres": (ev_glob, ev_fov, ev_fidx, ev_mot),
                    "tr_bursts": (tr_b_glob, tr_b_fov, tr_b_idx, tr_b_mot, tr_b_dt, tr_b_tgt),
                    "ev_bursts": (ev_b_glob, ev_b_fov, ev_b_idx, ev_b_mot, ev_b_dt, ev_b_tgt),
                },
                cache_file,
                _use_new_zipfile_serialization=False,
            )
            gc.collect()
            print(f"[Cache] Saved open-vocab teacher & AnyRes cache to {cache_file}", flush=True)

    ev_short_512_np = short_512_all[n_tr:].copy()

    # 7. Instantiate StrikeMamba-XL + warm-start 12M-image ViT backbone
    cfg = StrikeMambaConfig()
    model = StrikeMambaXL(cfg).to(device)
    warmed = model.warm_start_vision_from_timm()
    if not warmed:
        raise RuntimeError("timm ViT warm-start failed; ensure `timm` is installed on the training host")
    total_params = cfg.total_elements()
    print(
        f"[Model] Initialized StrikeMamba-XL: {total_params:,} canonical FP16 parameters "
        f"({total_params * 2 / 1e6:.2f} MB uncompressed, pretrained_vit_warmstart={warmed})",
        flush=True,
    )

    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # Phase A: Open-Vocabulary 110k-Prompt Text Tower Distillation (6 epochs, cosine + Gram + KL + Q2V + InfoNCE)
    tr_attr_t = torch.from_numpy(tr_attr_np)
    tr_vis_tgt_t = torch.from_numpy(tr_vis_512_np)
    tr_cap_tgt_t = torch.from_numpy(cap_512_all[:n_tr])
    tr_short_tgt_t = torch.from_numpy(short_512_all[:n_tr])
    tr_is_clean_t = torch.from_numpy(tr_kind != 2)
    tr_clean_vis_bank = tr_vis_tgt_t[tr_is_clean_t]

    corpus_tgt_t = torch.from_numpy(txt_512_corpus)
    n_corp = corpus_tok_ids.shape[0]
    mu_txt_anchor = corpus_tgt_t.mean(dim=0, keepdim=True).to(device, dtype=torch.float32)

    # Warm-start WordPiece token embeddings from discriminative (mean-removed) training CLIP prompt centroids
    with torch.no_grad():
        tok_sum = torch.zeros((cfg.vocab_size, cfg.embed_dim), dtype=torch.float32, device=device)
        tok_cnt = torch.zeros((cfg.vocab_size, 1), dtype=torch.float32, device=device)
        for s_i in range(0, n_corp, 4096):
            ids_c = corpus_tok_ids[s_i : s_i + 4096].to(device)
            emb_c = F.normalize(corpus_tgt_t[s_i : s_i + 4096].to(device) - mu_txt_anchor, p=2.0, dim=-1, eps=1e-6)
            valid_m = (ids_c >= 4).to(torch.float32)
            denom_c = valid_m.sum(dim=1, keepdim=True).clamp_min(1.0)
            w_emb = (emb_c / denom_c).unsqueeze(1).expand(-1, ids_c.shape[1], -1)
            flat_ids = ids_c.reshape(-1)
            flat_m = valid_m.reshape(-1, 1)
            tok_sum.index_add_(0, flat_ids, w_emb.reshape(-1, cfg.embed_dim) * flat_m)
            tok_cnt.index_add_(0, flat_ids, flat_m)
        has_tok = tok_cnt.squeeze(-1) > 0
        has_tok[:4] = False
        normed_tok = F.normalize(tok_sum[has_tok], p=2.0, dim=-1, eps=1e-6) * 0.22
        model.tok_embed.weight[has_tok] = normed_tok.to(model.tok_embed.weight.dtype)
        torch.nn.init.eye_(model.txt_sem_proj.weight)
        model.txt_sem_proj.weight.add_(torch.randn_like(model.txt_sem_proj.weight) * 0.01)
        del tok_sum, tok_cnt, normed_tok

    txt_params = (
        [model.tok_embed.weight, model.txt_pos, model.txt_sem_proj.weight]
        + list(model.txt_layers.parameters())
        + list(model.txt_final_ln.parameters())
    )
    phase_a_ids = torch.cat([corpus_tok_ids, tr_cap_ids, tr_short_ids], dim=0)
    phase_a_tgt = torch.cat([corpus_tgt_t, tr_cap_tgt_t, tr_short_tgt_t], dim=0)
    n_phase_a = phase_a_ids.shape[0]

    opt_txt = torch.optim.AdamW(
        [
            {"params": [model.tok_embed.weight], "lr": 2.4e-3, "weight_decay": 0.005},
            {
                "params": [model.txt_pos, model.txt_sem_proj.weight]
                + list(model.txt_layers.parameters())
                + list(model.txt_final_ln.parameters()),
                "lr": 1.4e-3,
                "weight_decay": 0.01,
            },
        ]
    )
    txt_epochs = 6
    txt_bs = 1024
    total_txt_steps = txt_epochs * ((n_phase_a + txt_bs - 1) // txt_bs)
    sched_txt = torch.optim.lr_scheduler.CosineAnnealingLR(opt_txt, T_max=max(1, total_txt_steps), eta_min=5e-5)

    print(
        f"[Phase A] Distilling Text Tower over {n_phase_a:,} open-vocab prompts & short queries "
        f"({txt_epochs} epochs, bs={txt_bs})...",
        flush=True,
    )
    t_a0 = time.time()
    n_clean_tr_vis = tr_clean_vis_bank.shape[0]
    for ep in range(1, txt_epochs + 1):
        model.train()
        order = torch.randperm(n_phase_a)
        cos_acc = 0.0
        nb = 0
        for s in range(0, n_phase_a, txt_bs):
            idx = order[s : s + txt_bs]
            bs_a = idx.numel()
            if bs_a < 16:
                continue
            ids_b = phase_a_ids[idx].to(device, non_blocking=True)
            tgt_b = phase_a_tgt[idx].to(device, non_blocking=True)
            v_sub_idx = torch.randint(0, n_clean_tr_vis, (min(512, n_clean_tr_vis),))
            v_tr_b = tr_clean_vis_bank[v_sub_idx].to(device, non_blocking=True)

            opt_txt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, pred_sem = model.encode_text(ids_b)

            with torch.amp.autocast("cuda", enabled=False):
                pred_f = pred_sem.to(torch.float32)
                cos_sim = (pred_f * tgt_b).sum(dim=-1)
                loss_cos = (1.0 - cos_sim).mean()

                # Discriminative residual alignment (removes shared mode mu_txt_anchor so Pearson r converges directly)
                delta_s = F.normalize(pred_f - mu_txt_anchor, p=2.0, dim=-1, eps=1e-6)
                delta_t = F.normalize(tgt_b - mu_txt_anchor, p=2.0, dim=-1, eps=1e-6)
                loss_delta_cos = (1.0 - (delta_s * delta_t).sum(dim=-1)).mean()

                sim_s_self = pred_f @ pred_f.T
                sim_t_self = tgt_b @ tgt_b.T
                loss_gram = F.mse_loss(sim_s_self, sim_t_self) + F.mse_loss(delta_s @ delta_s.T, delta_t @ delta_t.T)
                eye_a = torch.eye(bs_a, dtype=torch.bool, device=device)
                s_off = sim_s_self.masked_select(~eye_a)
                t_off = sim_t_self.masked_select(~eye_a)
                s_off_n = F.normalize(s_off - s_off.mean(), p=2.0, dim=0, eps=1e-6)
                t_off_n = F.normalize(t_off - t_off.mean(), p=2.0, dim=0, eps=1e-6)
                loss_txt_pearson = 1.0 - (s_off_n * t_off_n).sum()

                logits_s_kl = (sim_s_self * 16.0).masked_fill(eye_a, -1e4)
                logits_t_kl = (sim_t_self * 16.0).masked_fill(eye_a, -1e4)
                loss_kl = F.kl_div(
                    F.log_softmax(logits_s_kl, dim=-1),
                    F.softmax(logits_t_kl, dim=-1),
                    reduction="batchmean",
                )

                sim_q2v_s = pred_f @ v_tr_b.T
                sim_q2v_t = tgt_b @ v_tr_b.T
                q2v_s0 = F.normalize(sim_q2v_s - sim_q2v_s.mean(dim=-1, keepdim=True), p=2.0, dim=-1, eps=1e-6)
                q2v_t0 = F.normalize(sim_q2v_t - sim_q2v_t.mean(dim=-1, keepdim=True), p=2.0, dim=-1, eps=1e-6)
                loss_q2v = (
                    (1.0 - (q2v_s0 * q2v_t0).sum(dim=-1)).mean() * 1.5
                    + F.mse_loss(sim_q2v_s, sim_q2v_t) * 14.0
                    + 0.35 * F.kl_div(
                        F.log_softmax(sim_q2v_s * 18.0, dim=-1),
                        F.softmax(sim_q2v_t * 18.0, dim=-1),
                        reduction="batchmean",
                    )
                )
                labels_a = torch.arange(bs_a, device=device)
                loss_nce = 0.5 * (
                    F.cross_entropy((pred_f @ tgt_b.T) * 16.0, labels_a)
                    + F.cross_entropy((delta_s @ delta_t.T) * 18.0, labels_a)
                )
                loss = (
                    1.8 * loss_cos
                    + 2.4 * loss_delta_cos
                    + 1.0 * loss_gram
                    + 1.2 * loss_txt_pearson
                    + 0.30 * loss_kl
                    + loss_q2v
                    + 0.20 * loss_nce
                )

            old_sc = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt_txt)
            torch.nn.utils.clip_grad_norm_(txt_params, 1.0)
            scaler.step(opt_txt)
            scaler.update()
            if scaler.get_scale() >= old_sc:
                sched_txt.step()

            cos_acc += float(cos_sim.mean().item())
            nb += 1
        print(
            f"[Phase A] Epoch {ep}/{txt_epochs} | mean_text_cos={cos_acc / max(1, nb):.4f} "
            f"| elapsed={time.time() - t_a0:.1f}s",
            flush=True,
        )

    with torch.no_grad():
        model.eval()
        _, u_sem_a = model.encode_text(unseen_ov_ids.to(device))
        u_np_a = u_sem_a.to(torch.float32).cpu().numpy()
        u_cos_a = float((u_np_a * unseen_ov_512).sum(axis=1).mean())
        u_off = ~np.eye(u_np_a.shape[0], dtype=bool)
        txt_r_a = _pearson_r_1d((u_np_a @ u_np_a.T)[u_off], (unseen_ov_512 @ unseen_ov_512.T)[u_off])
        ev_clean_clip = ev_vis_512_np[ev_kind == 0]
        r_a = _mean_rowwise_pearson_r(u_np_a @ ev_clean_clip.T, unseen_ov_512 @ ev_clean_clip.T)
        print(
            f"[Phase A] Unseen 64-query open-vocab check: mean_clip_cos={u_cos_a:.4f}, "
            f"txt_clip_r={txt_r_a:.4f}, query2img_clip_pearson_r={r_a:.4f}",
            flush=True,
        )

    del opt_txt, sched_txt, phase_a_ids, phase_a_tgt
    gc.collect()
    torch.cuda.empty_cache()

    # Phase B: Locked-Bottom 12M-ViT + Dual Full/Short-CLI-Query Cross-Modal & Grounding + Pure-CLIP Text Refinement
    n_frozen_vit = 2 if (vram_gb >= 70.0 and n_tr >= 10000) else 4
    frozen_vis_modules = [model.patch_proj, model.fov_proj, *list(model.vis_layers[:n_frozen_vit])]
    for mod in frozen_vis_modules:
        for p in mod.parameters():
            p.requires_grad_(False)

    vit_top_ids = {
        id(p)
        for p in (
            [model.global_pos, model.fov_pos]
            + list(model.vis_layers[n_frozen_vit:].parameters())
            + list(model.vis_final_ln.parameters())
        )
        if p.requires_grad
    }
    txt_param_ids = {id(p) for p in txt_params if p.requires_grad}
    vit_backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) in vit_top_ids]
    txt_tower_params = [p for p in model.parameters() if p.requires_grad and id(p) in txt_param_ids]
    head_and_seq_params = [
        p for p in model.parameters()
        if p.requires_grad and id(p) not in vit_top_ids and id(p) not in txt_param_ids
    ]

    batch_size = 128 if vram_gb >= 70.0 else (112 if vram_gb >= 38.0 else (96 if vram_gb >= 22.0 else 64))
    vit_lr = 7.5e-5 if batch_size >= 128 else (7.0e-5 if batch_size >= 96 else 6.5e-5)
    txt_b_lr = 3.2e-4
    head_lr = 3.8e-4 if batch_size >= 128 else (3.6e-4 if batch_size >= 96 else 3.4e-4)

    optimizer = torch.optim.AdamW(
        [
            {"params": vit_backbone_params, "lr": vit_lr, "weight_decay": 0.06},
            {"params": txt_tower_params, "lr": txt_b_lr, "weight_decay": 0.008},
            {"params": head_and_seq_params, "lr": head_lr, "weight_decay": 0.02},
        ]
    )
    hud_pair_tensor = torch.tensor(tr_hud_pairs, dtype=torch.long) if tr_hud_pairs else torch.zeros((0, 2), dtype=torch.long)
    striking_indices = torch.from_numpy(np.where((tr_kind != 2) & (tr_attr_np[:, 0] >= 0.68) & (tr_attr_np[:, 2] < 0.15))[0])
    hard_neg_indices = torch.from_numpy(np.where(tr_kind == 2)[0])

    steps_per_epoch = max(1, (n_tr + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[vit_lr, txt_b_lr, head_lr],
        total_steps=total_steps,
        pct_start=0.12,
        anneal_strategy="cos",
    )

    print(
        f"[Phase B] Open-Vocab Joint StrikeMamba-XL training: {epochs} epochs x {steps_per_epoch} steps "
        f"(batch={batch_size}, train_frames={n_tr:,}, frozen_bottom_vit_layers={n_frozen_vit})...",
        flush=True,
    )
    best_gate_score = -1.0
    best_flat_fp16: np.ndarray | None = None
    t_b0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n_tr)
        ep_loss = 0.0
        ep_vcos = 0.0

        for s in range(0, n_tr, batch_size):
            b_idx = order[s : s + batch_size]
            bsz_cur = b_idx.numel()
            if bsz_cur < 12:
                continue

            gp = tr_glob[b_idx].to(device, dtype=torch.float32, non_blocking=True)
            fp = tr_fov[b_idx].to(device, dtype=torch.float32, non_blocking=True)
            fi = tr_fidx[b_idx].to(device, non_blocking=True)
            mv = tr_mot[b_idx].to(device, non_blocking=True)
            c_ids = tr_cap_ids[b_idx].to(device, non_blocking=True)
            s_ids = tr_short_ids[b_idx].to(device, non_blocking=True)
            attr_tgt = tr_attr_t[b_idx].to(device, non_blocking=True)
            v_tgt = tr_vis_tgt_t[b_idx].to(device, non_blocking=True)
            t_tgt = tr_cap_tgt_t[b_idx].to(device, non_blocking=True)
            s_tgt = tr_short_tgt_t[b_idx].to(device, non_blocking=True)
            clean_m = tr_is_clean_t[b_idx].to(device, non_blocking=True)

            # Apply photometric jitter on 50% of samples (zero masked-patch bias shortcut!)
            aug_m = (torch.rand((bsz_cur, 1, 1), device=device) < 0.5).to(torch.float32)
            gain = 1.0 + aug_m * torch.empty((bsz_cur, 1, 1), device=device).uniform_(-0.07, 0.07)
            bias = aug_m * torch.empty((bsz_cur, 1, 1), device=device).normal_(0.0, 0.02)
            gp_aug = (gp * gain + bias).clamp(-1.0, 1.0)
            fp_aug = (fp * gain + bias).clamp(-1.0, 1.0)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                v_strike, v_sem, vis_patches = model.encode_vision_frames(gp_aug, fp_aug, fi, mv)
                # Batched dual pass over BOTH full captions and short 2-5 word CLI queries
                t_eos_both, t_sem_both = model.encode_text(torch.cat([c_ids, s_ids], dim=0))
                t_eos_full, t_eos_short = t_eos_both.split(bsz_cur, dim=0)
                t_sem_full, t_sem_short = t_sem_both.split(bsz_cur, dim=0)

                # 1. Open-Vocab Vision->Teacher-Vision + Dual Full/Short Text + Isotropic Gram & Center Regularization
                v_sem_f = v_sem.to(torch.float32)
                t_sem_full_f = t_sem_full.to(torch.float32)
                t_sem_short_f = t_sem_short.to(torch.float32)
                loss_v_cos = (1.0 - (v_sem_f * v_tgt).sum(dim=-1)).mean()
                df_s = F.normalize(t_sem_full_f - mu_txt_anchor, p=2.0, dim=-1, eps=1e-6)
                df_t = F.normalize(t_tgt - mu_txt_anchor, p=2.0, dim=-1, eps=1e-6)
                ds_s = F.normalize(t_sem_short_f - mu_txt_anchor, p=2.0, dim=-1, eps=1e-6)
                ds_t = F.normalize(s_tgt - mu_txt_anchor, p=2.0, dim=-1, eps=1e-6)
                loss_t_cos = 0.5 * (
                    (1.0 - (t_sem_full_f * t_tgt).sum(dim=-1)).mean()
                    + (1.0 - (t_sem_short_f * s_tgt).sum(dim=-1)).mean()
                ) + (
                    (1.0 - (df_s * df_t).sum(dim=-1)).mean()
                    + (1.0 - (ds_s * ds_t).sum(dim=-1)).mean()
                )
                eye_b_mask = torch.eye(bsz_cur, dtype=torch.bool, device=device)
                sim_ss = t_sem_short_f @ t_sem_short_f.T
                sim_st = s_tgt @ s_tgt.T
                ss_off = sim_ss.masked_select(~eye_b_mask)
                st_off = sim_st.masked_select(~eye_b_mask)
                ss_n = F.normalize(ss_off - ss_off.mean(), p=2.0, dim=0, eps=1e-6)
                st_n = F.normalize(st_off - st_off.mean(), p=2.0, dim=0, eps=1e-6)
                loss_t_short_geom = (
                    6.0 * F.mse_loss(sim_ss, sim_st)
                    + 3.0 * F.mse_loss(t_sem_full_f @ t_sem_full_f.T, t_tgt @ t_tgt.T)
                    + 1.5 * (1.0 - (ss_n * st_n).sum())
                )
                loss_t_cos = loss_t_cos + loss_t_short_geom
                loss_v_gram = F.mse_loss(v_sem_f @ v_sem_f.T, v_tgt @ v_tgt.T)
                loss_v_center = (v_sem_f.mean(dim=0) - v_tgt.mean(dim=0)).pow(2).sum()

                nce_labels = torch.arange(bsz_cur, device=device)
                eye_mask = torch.eye(bsz_cur, dtype=torch.bool, device=device)

                # Detach text embeddings in cross-modal NCE & patch grounding so early vision noise never distorts CLIP text geometry
                logits_vt_full = (v_sem_f @ t_sem_full_f.detach().T) * 18.0
                logits_vt_short = (v_sem_f @ t_sem_short_f.detach().T) * 18.0
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                    dup_full = ((t_tgt @ t_tgt.T) > 0.95) & (~eye_mask)
                    dup_short = ((s_tgt @ s_tgt.T) > 0.94) & (~eye_mask)
                loss_nce_full = 0.5 * (
                    F.cross_entropy(logits_vt_full.masked_fill(dup_full, -1e4), nce_labels)
                    + F.cross_entropy(logits_vt_full.T.masked_fill(dup_full.T, -1e4), nce_labels)
                )
                loss_nce_short = 0.5 * (
                    F.cross_entropy(logits_vt_short.masked_fill(dup_short, -1e4), nce_labels)
                    + F.cross_entropy(logits_vt_short.T.masked_fill(dup_short.T, -1e4), nce_labels)
                )
                loss_nce = 0.5 * (loss_nce_full + loss_nce_short)

                # 2. Calibrated Cross-Attention Grounding on BOTH full captions & short CLI queries (midpoint=0.14, scale=18.0)
                t_eos_full_d = t_eos_full.detach()
                t_eos_short_d = t_eos_short.detach()
                patch_pos_full = model.score_cross_grounding(t_eos_full_d, vis_patches).to(torch.float32)
                patch_pos_short = model.score_cross_grounding(t_eos_short_d, vis_patches).to(torch.float32)
                patch_pos_pred = torch.cat([patch_pos_full, patch_pos_short], dim=0)
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                    sim_pos_full = (v_tgt * t_tgt).sum(dim=-1)
                    sim_pos_short = (v_tgt * s_tgt).sum(dim=-1)
                    patch_pos_tgt = torch.sigmoid(
                        (torch.cat([sim_pos_full, sim_pos_short], dim=0) - 0.14) * 18.0
                    )

                neg_preds_list: list[torch.Tensor] = []
                neg_tgts_list: list[torch.Tensor] = []
                for sh in (1, 5, 13):
                    if bsz_cur > sh:
                        neg_preds_list.append(
                            model.score_cross_grounding(torch.roll(t_eos_full_d, shifts=sh, dims=0), vis_patches).to(torch.float32)
                        )
                        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                            rolled_sim_f = (v_tgt * torch.roll(t_tgt, shifts=sh, dims=0)).sum(dim=-1)
                            neg_tgts_list.append(torch.sigmoid((rolled_sim_f - 0.14) * 18.0))
                for sh in (2, 7, 17):
                    if bsz_cur > sh:
                        neg_preds_list.append(
                            model.score_cross_grounding(torch.roll(t_eos_short_d, shifts=sh, dims=0), vis_patches).to(torch.float32)
                        )
                        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                            rolled_sim_s = (v_tgt * torch.roll(s_tgt, shifts=sh, dims=0)).sum(dim=-1)
                            neg_tgts_list.append(torch.sigmoid((rolled_sim_s - 0.14) * 18.0))

                pred_patch_neg = torch.cat(neg_preds_list, dim=0) if neg_preds_list else patch_pos_pred
                tgt_patch_neg = torch.cat(neg_tgts_list, dim=0) if neg_tgts_list else patch_pos_tgt

                # 3. Single-frame Bi-Mamba attribute prediction + Wasserstein-2 Variance & Pairwise Spread
                dt_zero = torch.zeros((bsz_cur, 1, 2), dtype=torch.float32, device=device)
                pred_attr = model.predict_temporal_attributes(v_strike.unsqueeze(1), dt_zero)[:, 0, :].to(torch.float32)

            with torch.amp.autocast("cuda", enabled=False):
                loss_cross_pos = F.mse_loss(patch_pos_pred, patch_pos_tgt) * 2.5 + F.binary_cross_entropy(
                    patch_pos_pred.clamp(1e-5, 1.0 - 1e-5), patch_pos_tgt.clamp(1e-4, 1.0 - 1e-4)
                ) * 0.6
                loss_cross_neg = F.mse_loss(pred_patch_neg, tgt_patch_neg) * 2.5 + F.binary_cross_entropy(
                    pred_patch_neg.clamp(1e-5, 1.0 - 1e-5), tgt_patch_neg.clamp(1e-4, 1.0 - 1e-4)
                ) * 0.6
                loss_cross = 0.5 * (loss_cross_pos + loss_cross_neg)

                loss_attr_base = F.smooth_l1_loss(pred_attr[:, :2], attr_tgt[:, :2], beta=0.04) * 3.0 + F.binary_cross_entropy(
                    pred_attr[:, 2].clamp(1e-5, 1.0 - 1e-5), attr_tgt[:, 2]
                )
                clean_pred = pred_attr[clean_m, :2]
                clean_tgt = attr_tgt[clean_m, :2]
                if clean_pred.shape[0] >= 8:
                    diff_pred = clean_pred - torch.roll(clean_pred, shifts=1, dims=0)
                    diff_tgt = clean_tgt - torch.roll(clean_tgt, shifts=1, dims=0)
                    std_pred = torch.sqrt(clean_pred.var(dim=0, unbiased=False) + 1e-6)
                    std_tgt = torch.sqrt(clean_tgt.var(dim=0, unbiased=False) + 1e-6)
                    loss_spread = (
                        F.mse_loss(diff_pred, diff_tgt) * 6.0
                        + (std_pred - std_tgt).pow(2).sum() * 16.0
                    )
                else:
                    loss_spread = torch.tensor(0.0, device=device)

            main_loss = (
                2.8 * loss_v_cos
                + 5.0 * loss_v_gram
                + 10.0 * loss_v_center
                + 1.0 * loss_t_cos
                + 0.80 * loss_nce
                + 1.3 * loss_cross
                + loss_attr_base
                + loss_spread
            )
            scaler.scale(main_loss).backward()

            # Stage 2 auxiliary losses: Target-Anchored HUD invariance + Hard-Negative Rank + Temporal Apex + 512-Prompt Anchor
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss_hud = torch.tensor(0.0, device=device)
                if hud_pair_tensor.shape[0] >= 12:
                    hp_sel = hud_pair_tensor[torch.randint(0, hud_pair_tensor.shape[0], (12,))]
                    cat_i = torch.cat([hp_sel[:, 0], hp_sel[:, 1]], dim=0)
                    vs_h, vsem_h, _ = model.encode_vision_frames(
                        tr_glob[cat_i].to(device, dtype=torch.float32),
                        tr_fov[cat_i].to(device, dtype=torch.float32),
                        tr_fidx[cat_i].to(device),
                        tr_mot[cat_i].to(device),
                    )
                    pa_h = model.predict_temporal_attributes(
                        vs_h.unsqueeze(1), torch.zeros((24, 1, 2), device=device)
                    )[:, 0, :].to(torch.float32)
                    vsem_h_f = vsem_h.to(torch.float32)
                    vtgt_h = tr_vis_tgt_t[cat_i].to(device)
                    atgt_h = tr_attr_t[cat_i].to(device)
                    loss_hud = (
                        (pa_h[:12] - pa_h[12:]).abs().mean() * 3.0
                        + F.smooth_l1_loss(pa_h[:, :2], atgt_h[:, :2], beta=0.04) * 2.0
                        + pa_h[12:, 2].mean() * 1.5
                        + (1.0 - (vsem_h_f * vtgt_h).sum(dim=-1)).mean() * 1.8
                        + F.mse_loss(vsem_h_f @ vsem_h_f.T, vtgt_h @ vtgt_h.T) * 2.5
                    )

                loss_rank = torch.tensor(0.0, device=device)
                if striking_indices.numel() >= 12 and hard_neg_indices.numel() >= 12:
                    pos_i = striking_indices[torch.randint(0, striking_indices.numel(), (12,))]
                    neg_i = hard_neg_indices[torch.randint(0, hard_neg_indices.numel(), (12,))]
                    rnk_i = torch.cat([pos_i, neg_i], dim=0)
                    vs_r, _, _ = model.encode_vision_frames(
                        tr_glob[rnk_i].to(device, dtype=torch.float32),
                        tr_fov[rnk_i].to(device, dtype=torch.float32),
                        tr_fidx[rnk_i].to(device),
                        tr_mot[rnk_i].to(device),
                    )
                    pa_r = model.predict_temporal_attributes(
                        vs_r.unsqueeze(1), torch.zeros((24, 1, 2), device=device)
                    )[:, 0, :].to(torch.float32)
                    sc_r = compute_final_strike_score(pa_r[:, 0], pa_r[:, 1], pa_r[:, 2]) / 100.0
                    loss_rank = F.relu(0.50 - (sc_r[:12] - sc_r[12:])).mean() * 2.0

                loss_temporal = torch.tensor(0.0, device=device)
                if tr_b_glob.shape[0] >= 8:
                    tb_i = torch.randint(0, tr_b_glob.shape[0], (8,))
                    bg = tr_b_glob[tb_i].view(24, 144, 768).to(device, dtype=torch.float32)
                    bf = tr_b_fov[tb_i].view(24, 48, 768).to(device, dtype=torch.float32)
                    bi = tr_b_idx[tb_i].view(24, 48).to(device)
                    bm = tr_b_mot[tb_i].view(24, 4).to(device)
                    vs_seq, _, _ = model.encode_vision_frames(bg, bf, bi, bm)
                    pa_seq = model.predict_temporal_attributes(
                        vs_seq.view(8, 3, -1), tr_b_dt[tb_i].to(device)
                    ).to(torch.float32)
                    btgt = tr_b_tgt[tb_i].to(device)
                    loss_temporal = (
                        F.smooth_l1_loss(pa_seq, btgt, beta=0.04) * 2.0
                        + F.relu(0.38 - (pa_seq[:, 1, 1] - pa_seq[:, 0, 1])).mean() * 1.2
                        + F.relu(0.38 - (pa_seq[:, 1, 1] - pa_seq[:, 2, 1])).mean() * 1.2
                    )

                p_rand = torch.randint(0, n_corp, (1024,))
                _, p_sem = model.encode_text(corpus_tok_ids[p_rand].to(device))

            with torch.amp.autocast("cuda", enabled=False):
                p_sem_f = p_sem.to(torch.float32)
                p_tgt_f = corpus_tgt_t[p_rand].to(device, dtype=torch.float32)
                p_ds = F.normalize(p_sem_f - mu_txt_anchor, p=2.0, dim=-1, eps=1e-6)
                p_dt = F.normalize(p_tgt_f - mu_txt_anchor, p=2.0, dim=-1, eps=1e-6)
                p_sim_s = p_sem_f @ p_sem_f.T
                p_sim_t = p_tgt_f @ p_tgt_f.T
                eye_p = torch.eye(p_sem_f.shape[0], dtype=torch.bool, device=device)
                ps_off = p_sim_s.masked_select(~eye_p)
                pt_off = p_sim_t.masked_select(~eye_p)
                ps_n = F.normalize(ps_off - ps_off.mean(), p=2.0, dim=0, eps=1e-6)
                pt_n = F.normalize(pt_off - pt_off.mean(), p=2.0, dim=0, eps=1e-6)
                loss_p_txt_r = 1.0 - (ps_n * pt_n).sum()
                loss_p_kl = F.kl_div(
                    F.log_softmax((p_sim_s * 16.0).masked_fill(eye_p, -1e4), dim=-1),
                    F.softmax((p_sim_t * 16.0).masked_fill(eye_p, -1e4), dim=-1),
                    reduction="batchmean",
                )
                v_p_idx = torch.randint(0, n_clean_tr_vis, (min(512, n_clean_tr_vis),))
                v_p_bank = tr_clean_vis_bank[v_p_idx].to(device, dtype=torch.float32)
                p_q2v_s = p_sem_f @ v_p_bank.T
                p_q2v_t = p_tgt_f @ v_p_bank.T
                pq_s0 = F.normalize(p_q2v_s - p_q2v_s.mean(dim=-1, keepdim=True), p=2.0, dim=-1, eps=1e-6)
                pq_t0 = F.normalize(p_q2v_t - p_q2v_t.mean(dim=-1, keepdim=True), p=2.0, dim=-1, eps=1e-6)
                loss_p_q2v = (
                    (1.0 - (pq_s0 * pq_t0).sum(dim=-1)).mean() * 1.5
                    + F.mse_loss(p_q2v_s, p_q2v_t) * 14.0
                    + 0.35 * F.kl_div(
                        F.log_softmax(p_q2v_s * 18.0, dim=-1),
                        F.softmax(p_q2v_t * 18.0, dim=-1),
                        reduction="batchmean",
                    )
                )
                labels_p = torch.arange(p_sem_f.shape[0], device=device)
                loss_p_nce = F.cross_entropy((p_ds @ p_dt.T) * 18.0, labels_p)
                loss_prompt_anchor = (
                    1.5 * (1.0 - (p_sem_f * p_tgt_f).sum(dim=-1)).mean()
                    + 2.2 * (1.0 - (p_ds * p_dt).sum(dim=-1)).mean()
                    + 1.0 * F.mse_loss(p_sim_s, p_sim_t)
                    + 1.0 * loss_p_txt_r
                    + 0.25 * loss_p_kl
                    + 0.18 * loss_p_nce
                    + loss_p_q2v
                )
                aux_loss = loss_hud.to(torch.float32) + loss_rank.to(torch.float32) + loss_temporal.to(torch.float32) + 1.2 * loss_prompt_anchor

            scaler.scale(aux_loss).backward()
            trainable_params = vit_backbone_params + txt_tower_params + head_and_seq_params
            total_loss_val = float(main_loss.detach().item() + aux_loss.detach().item())
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()

            ep_loss += total_loss_val
            ep_vcos += float((v_sem_f * v_tgt).sum(dim=-1).mean().item())

        print(
            f"[Phase B] Epoch {ep:02d}/{epochs:02d} | loss={ep_loss / steps_per_epoch:.4f} "
            f"| vis_clip_cos={ep_vcos / steps_per_epoch:.4f} "
            f"| lr={scheduler.get_last_lr()[-1]:.2e} | elapsed={time.time() - t_b0:.1f}s",
            flush=True,
        )

        if (ep >= 4 and ep % 2 == 0) or ep == epochs:
            model.eval()
            mid_m = evaluate_held_out_gates(
                model,
                device=device,
                ev_glob=ev_glob,
                ev_fov=ev_fov,
                ev_fidx=ev_fidx,
                ev_mot=ev_mot,
                ev_cap_ids=ev_cap_ids,
                ev_short_ids=ev_short_ids,
                ev_kind=ev_kind,
                ev_attr_np=ev_attr_np,
                ev_vis_512_np=ev_vis_512_np,
                ev_short_512_np=ev_short_512_np,
                unseen_ov_ids=unseen_ov_ids,
                unseen_ov_512=unseen_ov_512,
                ev_hud_pairs=ev_hud_pairs,
                ev_b_glob=ev_b_glob,
                ev_b_fov=ev_b_fov,
                ev_b_idx=ev_b_idx,
                ev_b_mot=ev_b_mot,
                ev_b_dt=ev_b_dt,
            )
            print(
                f"[Eval @ Ep {ep:02d}] strike={mid_m['striking_vs_junk_pairwise_acc']:.4f} "
                f"hud_drop={mid_m['hud_score_drop_01']:.4f} climax={mid_m['climax_apex_vs_neighbor_acc']:.4f} "
                f"ret_top1={mid_m['prompt_retrieval_top1_acc']:.4f} ret_top3={mid_m['prompt_retrieval_top3_acc']:.4f} "
                f"short_top1={mid_m['short_query_retrieval_top1_acc']:.4f} short_top3={mid_m['short_query_retrieval_top3_acc']:.4f} "
                f"txt_r={mid_m['openvocab_text_clip_pearson_r']:.4f} q2i_r={mid_m['openvocab_query2img_clip_pearson_r']:.4f} "
                f"off_cos={mid_m['mean_off_diag_vis_cos']:.4f} clean_std={mid_m['clean_score_std_100']:.2f}",
                flush=True,
            )
            composite = (
                mid_m["prompt_retrieval_top1_acc"]
                + 0.5 * mid_m["prompt_retrieval_top3_acc"]
                + 0.8 * mid_m["short_query_retrieval_top1_acc"]
                + 0.4 * mid_m["openvocab_query2img_clip_pearson_r"]
            )
            if (
                mid_m["striking_vs_junk_pairwise_acc"] >= 0.95
                and mid_m["hud_score_drop_01"] < 0.04
                and mid_m["climax_apex_vs_neighbor_acc"] >= 0.92
                and mid_m["prompt_retrieval_top3_acc"] >= 0.88
                and mid_m["prompt_retrieval_top1_acc"] >= 0.65
                and mid_m["mean_off_diag_vis_cos"] < 0.25
                and mid_m["clean_score_std_100"] >= 8.0
                and mid_m["openvocab_text_clip_pearson_r"] >= 0.85
                and mid_m["openvocab_query2img_clip_pearson_r"] >= 0.85
                and composite > best_gate_score
            ):
                best_gate_score = composite
                best_flat_fp16 = model.export_canonical_fp16()

    # 8. Free training tensors before FFMS v2 zlib packing so 12 GB Swap=0 VMs stay well under RAM ceiling
    model.eval()
    flat_fp16 = best_flat_fp16 if best_flat_fp16 is not None else model.export_canonical_fp16()
    del (
        optimizer,
        scheduler,
        best_flat_fp16,
        tr_glob,
        tr_fov,
        tr_fidx,
        tr_mot,
        tr_b_glob,
        tr_b_fov,
        tr_b_idx,
        tr_b_mot,
        tr_b_dt,
        tr_b_tgt,
        txt_512_corpus,
        corpus_tgt_t,
        corpus_tok_ids,
        cap_512_all,
        short_512_all,
        tr_cap_ids,
        tr_short_ids,
        tr_cap_tgt_t,
        tr_short_tgt_t,
        tr_clean_vis_bank,
        tr_vis_512_np,
        tr_vis_tgt_t,
    )
    gc.collect()
    torch.cuda.empty_cache()

    bundle = FfmsV2Bundle(config=cfg, vocab=tuple(vocab), tensors_fp16=flat_fp16)
    ffms_bytes = pack_ffms_v2(bundle, compress_zlib=True, zlib_level=6)
    ffms_total_bytes = len(ffms_bytes)
    ffms_uncompressed_tensor_bytes = int(flat_fp16.nbytes)
    full_sha256 = hashlib.sha256(ffms_bytes).hexdigest()
    del bundle, flat_fp16
    gc.collect()

    shards = write_ffms_shards(ffms_bytes, output_dir, stem="striking_v1", max_shard_bytes=DEFAULT_MAX_SHARD_BYTES)
    ordered_shards = sorted(shards, key=lambda p: p.name)
    reassembled = b"".join(p.read_bytes() for p in ordered_shards)
    assert reassembled == ffms_bytes, "Shard reassembly mismatch"
    del ffms_bytes
    gc.collect()

    unpacked = unpack_ffms_v2(reassembled)
    del reassembled
    gc.collect()
    model.load_canonical_fp16(unpacked.tensors_fp16)
    del unpacked
    gc.collect()

    metrics = evaluate_held_out_gates(
        model,
        device=device,
        ev_glob=ev_glob,
        ev_fov=ev_fov,
        ev_fidx=ev_fidx,
        ev_mot=ev_mot,
        ev_cap_ids=ev_cap_ids,
        ev_short_ids=ev_short_ids,
        ev_kind=ev_kind,
        ev_attr_np=ev_attr_np,
        ev_vis_512_np=ev_vis_512_np,
        ev_short_512_np=ev_short_512_np,
        unseen_ov_ids=unseen_ov_ids,
        unseen_ov_512=unseen_ov_512,
        ev_hud_pairs=ev_hud_pairs,
        ev_b_glob=ev_b_glob,
        ev_b_fov=ev_b_fov,
        ev_b_idx=ev_b_idx,
        ev_b_mot=ev_b_mot,
        ev_b_dt=ev_b_dt,
    )
    metrics.update({
        "corpus_stats": corpus_stats,
        "ffms_total_bytes": ffms_total_bytes,
        "ffms_uncompressed_tensor_bytes": ffms_uncompressed_tensor_bytes,
        "ffms_sha256": full_sha256,
        "num_shards": len(shards),
        "shard_files": [
            {"name": p.name, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in shards
        ],
        "gpu_name": gpu_name,
    })

    print("=== HELD-OUT EVALUATION & SHARD SUMMARY ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)

    if metrics["striking_vs_junk_pairwise_acc"] < 0.95:
        raise RuntimeError(f"Gate A failed: {metrics['striking_vs_junk_pairwise_acc']:.4f} < 0.95")
    if metrics["hud_score_drop_01"] >= 0.04:
        raise RuntimeError(f"Gate B failed: HUD drop {metrics['hud_score_drop_01']:.4f} >= 0.04")
    if metrics["climax_apex_vs_neighbor_acc"] < 0.92:
        raise RuntimeError(f"Gate C failed: climax apex {metrics['climax_apex_vs_neighbor_acc']:.4f} < 0.92")
    if metrics["prompt_retrieval_top3_acc"] < 0.88:
        raise RuntimeError(f"Gate D1 failed: prompt retrieval Top-3 {metrics['prompt_retrieval_top3_acc']:.4f} < 0.88")
    if metrics["prompt_retrieval_top1_acc"] < 0.65:
        raise RuntimeError(f"Gate D2 failed: prompt retrieval Top-1 {metrics['prompt_retrieval_top1_acc']:.4f} < 0.65")
    if metrics["mean_off_diag_vis_cos"] >= 0.25:
        raise RuntimeError(f"Gate E failed: collapsed off-diag vis cos {metrics['mean_off_diag_vis_cos']:.4f} >= 0.25")
    if metrics["clean_score_std_100"] < 8.0:
        raise RuntimeError(f"Gate F failed: saturated clean score std {metrics['clean_score_std_100']:.2f} < 8.0")
    if metrics["openvocab_text_clip_pearson_r"] < 0.85:
        raise RuntimeError(f"Gate G1 failed: openvocab text CLIP Pearson r {metrics['openvocab_text_clip_pearson_r']:.4f} < 0.85")
    if metrics["openvocab_query2img_clip_pearson_r"] < 0.85:
        raise RuntimeError(f"Gate G2 failed: openvocab query2img CLIP Pearson r {metrics['openvocab_query2img_clip_pearson_r']:.4f} < 0.85")
    if metrics["short_query_retrieval_top3_acc"] < 0.80:
        raise RuntimeError(f"Gate H failed: short-query retrieval Top-3 {metrics['short_query_retrieval_top3_acc']:.4f} < 0.80")

    return metrics


def _pearson_r_1d(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a.astype(np.float64) - float(a.mean())
    b0 = b.astype(np.float64) - float(b.mean())
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    return float(np.dot(a0, b0) / denom) if denom > 1e-12 else 0.0


def _mean_rowwise_pearson_r(mat_a: np.ndarray, mat_b: np.ndarray) -> float:
    rs = [_pearson_r_1d(mat_a[i], mat_b[i]) for i in range(mat_a.shape[0])]
    return float(np.mean(rs)) if rs else 0.0


@torch.no_grad()
def evaluate_held_out_gates(
    model: StrikeMambaXL,
    device: torch.device,
    ev_glob: torch.Tensor,
    ev_fov: torch.Tensor,
    ev_fidx: torch.Tensor,
    ev_mot: torch.Tensor,
    ev_cap_ids: torch.Tensor,
    ev_short_ids: torch.Tensor,
    ev_kind: np.ndarray,
    ev_attr_np: np.ndarray,
    ev_vis_512_np: np.ndarray,
    ev_short_512_np: np.ndarray,
    unseen_ov_ids: torch.Tensor,
    unseen_ov_512: np.ndarray,
    ev_hud_pairs: list[tuple[int, int]],
    ev_b_glob: torch.Tensor,
    ev_b_fov: torch.Tensor,
    ev_b_idx: torch.Tensor,
    ev_b_mot: torch.Tensor,
    ev_b_dt: torch.Tensor,
) -> dict[str, float]:
    """Evaluate all held-out gates (including short-query retrieval & open-vocab CLIP correlation) on quantized weights."""
    n = ev_glob.shape[0]
    v_sems: list[torch.Tensor] = []
    t_sems: list[torch.Tensor] = []
    t_eoss: list[torch.Tensor] = []
    s_sems: list[torch.Tensor] = []
    s_eoss: list[torch.Tensor] = []
    v_pat_all = torch.empty((n, 192, 512), dtype=torch.float16)
    attrs_list: list[torch.Tensor] = []

    for s in range(0, n, 64):
        e = min(n, s + 64)
        vs, vsem, vp = model.encode_vision_frames(
            ev_glob[s:e].to(device, dtype=torch.float32),
            ev_fov[s:e].to(device, dtype=torch.float32),
            ev_fidx[s:e].to(device),
            ev_mot[s:e].to(device),
        )
        teos, tsem = model.encode_text(ev_cap_ids[s:e].to(device))
        seos, ssem = model.encode_text(ev_short_ids[s:e].to(device))
        pa = model.predict_temporal_attributes(
            vs.unsqueeze(1), torch.zeros((e - s, 1, 2), device=device)
        )[:, 0, :]
        v_sems.append(vsem.cpu())
        t_sems.append(tsem.cpu())
        t_eoss.append(teos.cpu())
        s_sems.append(ssem.cpu())
        s_eoss.append(seos.cpu())
        v_pat_all[s:e] = vp.to(torch.float16).cpu()
        attrs_list.append(pa.cpu())

    v_sem_all = torch.cat(v_sems, dim=0)
    t_sem_all = torch.cat(t_sems, dim=0)
    t_eos_all = torch.cat(t_eoss, dim=0)
    s_sem_all = torch.cat(s_sems, dim=0)
    s_eos_all = torch.cat(s_eoss, dim=0)
    attr_all = torch.cat(attrs_list, dim=0)
    scores_100 = compute_final_strike_score(attr_all[:, 0], attr_all[:, 1], attr_all[:, 2])
    scores_01 = scores_100 / 100.0

    # Gate E & F: Anti-collapse off-diagonal cosine & clean dynamic range std
    raw_clean = np.where(ev_kind == 0)[0]
    v_clean = v_sem_all[torch.from_numpy(raw_clean)]
    sim_cc = (v_clean @ v_clean.T).numpy()
    np.fill_diagonal(sim_cc, 0.0)
    mean_off_cos = float(np.abs(sim_cc).sum() / max(1, sim_cc.size - len(v_clean)))
    clean_std_100 = float(scores_100[torch.from_numpy(raw_clean)].std().item())

    # Gate A: Striking clean/HUD frames outrank hard-negative UI/menu/blur/fade frames
    pos_mask = (ev_kind != 2) & (ev_attr_np[:, 0] >= 0.55) & (ev_attr_np[:, 2] < 0.20)
    neg_mask = ev_kind == 2
    pos_scores = scores_01[torch.from_numpy(pos_mask)]
    neg_scores = scores_01[torch.from_numpy(neg_mask)]
    pairwise_acc = float((pos_scores.unsqueeze(1) > neg_scores.unsqueeze(0)).to(torch.float32).mean().item())

    # Gate B: Corner-HUD / subtitle score drop
    drops = [max(0.0, float(scores_01[c_i].item() - scores_01[h_i].item())) for c_i, h_i in ev_hud_pairs]
    mean_hud_drop = float(np.mean(drops)) if drops else 0.0

    # Gate C: Temporal climax apex > blurred pre/post neighbors
    nb = ev_b_glob.shape[0]
    apex_wins = 0
    if nb > 0:
        bg = ev_b_glob.view(nb * 3, 144, 768).to(device, dtype=torch.float32)
        bf = ev_b_fov.view(nb * 3, 48, 768).to(device, dtype=torch.float32)
        bi = ev_b_idx.view(nb * 3, 48).to(device)
        bm = ev_b_mot.view(nb * 3, 4).to(device)
        vs_b, _, _ = model.encode_vision_frames(bg, bf, bi, bm)
        pa_b = model.predict_temporal_attributes(vs_b.view(nb, 3, -1), ev_b_dt.to(device)).cpu()
        apex_wins = int(((pa_b[:, 1, 1] > pa_b[:, 0, 1]) & (pa_b[:, 1, 1] > pa_b[:, 2, 1])).sum().item())
    climax_acc = float(apex_wins / max(1, nb))

    # Gate D & Gate H: Held-out 24-way diverse scene open-vocabulary retrieval (full captions & short 2-5w CLI queries)
    def _eval_24way_retrieval(
        tok_ids: torch.Tensor,
        eos_bank: torch.Tensor,
        sem_bank: torch.Tensor,
        seed_val: int,
    ) -> tuple[float, float, np.ndarray]:
        seen_sigs: set[tuple[int, ...]] = set()
        unique_list: list[int] = []
        for idx_c in raw_clean:
            sig = tuple(int(x) for x in tok_ids[idx_c].tolist())
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                unique_list.append(int(idx_c))
        unique_clean = np.asarray(unique_list, dtype=np.int64)
        local_rng = np.random.default_rng(seed_val)
        pool_size = min(24, len(unique_clean))
        trials = 40
        t1_hits = 0
        t3_hits = 0
        tot_q = 0
        if pool_size >= 8:
            for _ in range(trials):
                cand = unique_clean[local_rng.choice(len(unique_clean), size=pool_size, replace=False)]
                cand_t = torch.from_numpy(cand)
                v_pool = v_sem_all[cand_t].to(device)
                vp_pool = v_pat_all[cand_t].to(device, dtype=torch.float32)
                a_pool = attr_all[cand_t].to(device)
                for q_local in range(pool_size):
                    q_teos = eos_bank[cand_t[q_local]].unsqueeze(0).expand(pool_size, -1).to(device)
                    q_tsem = sem_bank[cand_t[q_local]].unsqueeze(0).expand(pool_size, -1).to(device)
                    patch_sc = model.score_cross_grounding(q_teos, vp_pool)
                    rel_sc = compute_final_strike_score(
                        a_pool[:, 0],
                        a_pool[:, 1],
                        a_pool[:, 2],
                        v_sem=v_pool,
                        t_pos=q_tsem,
                        pos_patch_score=patch_sc,
                    )
                    topk = torch.topk(rel_sc, k=3).indices.tolist()
                    if topk[0] == q_local:
                        t1_hits += 1
                    if q_local in topk:
                        t3_hits += 1
                    tot_q += 1
        return t1_hits / max(1, tot_q), t3_hits / max(1, tot_q), unique_clean

    full_top1, full_top3, _ = _eval_24way_retrieval(ev_cap_ids, t_eos_all, t_sem_all, seed_val=777)
    short_top1, short_top3, unique_short_clean = _eval_24way_retrieval(ev_short_ids, s_eos_all, s_sem_all, seed_val=778)

    # Gate G: Open-Vocab Text-Tower Correlation vs CLIP-ViT-B/16 on Unseen Diverse Short Queries
    _, u_sem_stu_t = model.encode_text(unseen_ov_ids.to(device))
    u_sem_stu = u_sem_stu_t.to(torch.float32).cpu().numpy()
    u_sem_clip = unseen_ov_512

    sub_short_idx = unique_short_clean[: min(192, len(unique_short_clean))]
    q_stu = np.concatenate([u_sem_stu, s_sem_all[torch.from_numpy(sub_short_idx)].to(torch.float32).numpy()], axis=0)
    q_clip = np.concatenate([u_sem_clip, ev_short_512_np[sub_short_idx]], axis=0)

    short_text_mean_cos = float((q_stu * q_clip).sum(axis=1).mean())
    sim_q_stu = q_stu @ q_stu.T
    sim_q_clip = q_clip @ q_clip.T
    off_mask = ~np.eye(q_stu.shape[0], dtype=bool)
    text_clip_pearson_r = _pearson_r_1d(sim_q_stu[off_mask], sim_q_clip[off_mask])

    v_clean_clip = ev_vis_512_np[raw_clean]
    v_clean_stu = v_clean.to(torch.float32).numpy()
    query2img_clip_r = _mean_rowwise_pearson_r(q_stu @ v_clean_clip.T, q_clip @ v_clean_clip.T)
    bench_query2img_clip_r = _mean_rowwise_pearson_r(u_sem_stu @ v_clean_clip.T, u_sem_clip @ v_clean_clip.T)
    end2end_clip_r = _mean_rowwise_pearson_r(q_stu @ v_clean_stu.T, q_clip @ v_clean_clip.T)

    return {
        "striking_vs_junk_pairwise_acc": round(pairwise_acc, 4),
        "hud_score_drop_01": round(mean_hud_drop, 4),
        "climax_apex_vs_neighbor_acc": round(climax_acc, 4),
        "prompt_retrieval_top1_acc": round(full_top1, 4),
        "prompt_retrieval_top3_acc": round(full_top3, 4),
        "short_query_retrieval_top1_acc": round(short_top1, 4),
        "short_query_retrieval_top3_acc": round(short_top3, 4),
        "openvocab_short_text_mean_cos": round(short_text_mean_cos, 4),
        "openvocab_text_clip_pearson_r": round(text_clip_pearson_r, 4),
        "openvocab_query2img_clip_pearson_r": round(query2img_clip_r, 4),
        "unseen_bench_query2img_clip_pearson_r": round(bench_query2img_clip_r, 4),
        "openvocab_end2end_clip_pearson_r": round(end2end_clip_r, 4),
        "mean_off_diag_vis_cos": round(mean_off_cos, 4),
        "clean_score_std_100": round(clean_std_100, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and shard open-vocabulary StrikeMamba-XL (FFMS v2).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("src/extract/model_assets"),
        help="Output directory for striking_v1.s00..sNN shards",
    )
    parser.add_argument("--clean-frames", type=int, default=0)
    parser.add_argument("--prompts", type=int, default=110_000)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--cache-file", type=Path, default=None)
    args = parser.parse_args()

    metrics = run_training_pipeline(
        output_dir=args.output_dir,
        clean_frame_budget=args.clean_frames,
        prompt_budget=args.prompts,
        epochs=args.epochs,
        seed=args.seed,
        cache_file=args.cache_file,
    )
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
