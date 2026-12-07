# StrikeMamba-XL Training & Distillation (`FFMS v2`)

Reproducible GPU distillation and binary packaging pipeline producing the sharded `FFMS v2` weights (`<repo_root>/src/extract/model_assets/striking_v1.s00..sNN`) consumed by the `extract` CUDA PTX engine (`SM >= 8.0`).

## Architecture (`StrikeMamba-XL`, `~87.2M` FP16 Parameters)

* **AnyRes + Saliency-Foveated Vision Tower (`12` Pre-LN layers, `d=512`, `8` heads, `d_ff=2048`):**
  Letterboxes frames to `512x288`, box-pools global context to `256x144` (`144` patches), and selects the top `48` high-detail `16x16` cells from `512x288` (`32x18` grid) plus `[CLS_strike + motion_4vec, CLS_sem]` (`194` tokens total).
* **WordPiece Text Tower (`6` Pre-LN layers, `vocab=16384`, `max_seq=64`):**
  Greedy longest-prefix ASCII WordPiece (`[PAD]=0, [UNK]=1, [BOS]=2, [EOS]=3`) producing unit `512-D` semantic embeddings aligned with `CLS_sem` and `[EOS]` hidden states for patch grounding.
* **8-Head Cross-Attention Grounding:** Scores localized patch-query alignment (`prompt_patch_score` in `[0, 1]`) over the `192` spatial vision tokens.
* **4-Layer Bidirectional Mamba Temporal SSM (`d_inner=1024`, `d_state=16`):**
  Scans forward and backward over `CLS_strike + delta_tau_proj` sequences to predict `[aesthetic, climax, junk_prob]` in `[0, 1]`.

## Dual-Foundation Teacher Distillation

1. **Multimodal & Counterfactual Streams:** Streams shuffled photography, people/street, fine art, food, cinema, anime, wildlife, and gameplay frames across 9 Hugging Face datasets, synthesizing peripheral HUD/subtitle overlays (`junk_prob=0` invariance), 8 UI/menu/blur/fade hard negatives (`junk_prob=1`), and 3-frame temporal apex micro-bursts.
2. **Teachers:** Combines `Qwen2.5-VL` (`7B-Instruct` on `>=22 GB` VRAM, `3B-Instruct` on `16 GB` GPUs) single-pass next-token digit logprob critics with native `512-D` `openai/clip-vit-base-patch16` open-vocabulary vision & text alignment across `110,000+` multi-domain prompts.
3. **`FFMS v2` Container & Sharding:** Packs the 80-byte little-endian header + `zlib`-compressed (`flags=1`) vocabulary and canonical `IEEE-754` FP16 parameter stream, verified by SHA-256 prefix and split into `<= 40 MiB` `.s00..sNN` shards.

## `FFMS v2` 80-Byte Little-Endian Header

| Byte Offset | Type | Field | Production Value |
|---|---|---|---|
| `0..3` | `char[4]` | Magic | `"FFMS"` |
| `4..7` | `uint32` | Version | `2` |
| `8..43` | `uint32[9]` | `d_model, embed_dim, n_heads, d_ff, n_vis, n_txt, n_mamba, vocab_size, max_seq` | `512, 512, 8, 2048, 12, 6, 4, 16384, 64` |
| `44..47` | `uint32` | `vocab_blob_bytes` | UTF-8 `\n`-joined token list length |
| `48..55` | `uint64` | `tensor_blob_bytes` | `2 * 87,245,060 = 174,490,120` |
| `56..63` | `uint32[2]` | `flags, reserved` | `flags=1` (`uint64` size + `zlib`), `reserved=0` |
| `64..79` | `uint8[16]` | `sha256_prefix16` | `SHA256(bytes[80..end))[:16]` |

## Package Layout

```text
<repo_root>/tools/train_striking_model/
├── ffms_container.py    # FFMS v2 80-byte header codec, zlib framing, sharding & WordPiece
├── student_arch.py      # Exact StrikeMamba-XL PyTorch reference & canonical FP16 layout
├── augmentations.py     # Peripheral HUD invariance overlays, UI/blur negatives & climax bursts
├── distill_teachers.py  # Qwen2.5-VL critic + CLIP-ViT-B/16 512-D teacher + 110k+ prompt bank
└── train_colab.py       # End-to-end training, held-out gate evaluation & shard exporter
```

## Running Training on CUDA GPU / Google Colab

```bash
pip install torch torchvision timm transformers datasets accelerate pillow numpy
python -u -m tools.train_striking_model.train_colab \
    --output-dir <repo_root>/src/extract/model_assets \
    --prompts 110000 \
    --epochs 14
```

`train_colab.py` enforces six held-out quality gates on the quantized reassembled `FFMS v2` weights:
* Striking vs. menu/blur/fade/black pairwise accuracy `>= 95%`
* Peripheral HUD / subtitle score drop `< 0.04`
* Temporal climax apex vs. blurred neighbor accuracy `>= 92%`
* Held-out 24-way open-vocabulary prompt retrieval Top-3 `>= 88%` (`Top-1 >= 65%`), off-diagonal `v_sem` cosine `< 0.25`, and clean score std `>= 8.0`
