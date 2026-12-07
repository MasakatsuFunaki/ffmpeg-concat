# Unified Vision Suite Training (`FFNZ` / `FFNV v1`)

Reproducible GPU training, FP16 quantization-aware packaging, and parity-vector suite producing `<repo_root>/src/neural/model_assets/vision_v1.s00` for `extract`, `cut`, and `split`.

## Models Bundled in `vision_v1.s00` (`~2.58M` FP16 Parameters, `176` Tensors)

1. **`SpatialBoxNet` (`spatial.*`, `384x640` RGB -> `[4, 96, 160]` at `4px` stride):**
   * `8x8` non-overlapping patch stem (`gh=48, gw=80`, `3,840` tokens) + `6` `ConvNeXtGlobalBlock`s (`7x7` depthwise conv + `mean_W`/`mean_H` axial projections + Pre-LN MLP) + `2x` pixel-shuffle head.
   * Predicts `[text_core, text_full, face, chat_hud]` covering horizontal and vertical (`tategaki`) English/Japanese text, real + 2D anime faces, and stream chat / Discord / game HUD panels.
2. **`GlyphEmbedNet` (`glyph.*`, canonicalized `48x192` crop -> `text_prob`, `128-D` L2 unit embedding):**
   * Rotates vertical crops (`h > 1.35 * w`) 90° clockwise, aspect-resizes to `H=48, W<=192` (`0.0` right-pad), runs `4` `ConvNeXtGlobalBlock`s (`gh=6, gw=24`), attention pooling, binary text verification, and background-invariant glyph embeddings trained with 3-view Supervised InfoNCE (`tau=0.06`), hard-negative margin repulsion, ZCA-whitened fine-grid visual stroke descriptors, and dynamic GPU background compositing.
3. **`ShotChapterNet` (`temporal.*`, `T x 36x64` RGB @ `4 fps` -> `[T, 3]`):**
   * Combines `48` `6x8` attention-pooled visual patches (`96-D`) with `16-D` frame/temporal statistics (`[mean_luma, std_luma, dark_frac, bright_frac, edge_l1_xy, l1_prev1, l1_next1, l1_span2, mean_RGB, std_RGB, cos_dist_prev1, cos_dist_next1]`) and `4` dilated 1D-conv blocks (`d = 1, 2, 4, 8`, kernel `5`) to predict `[shot_cut_prob, chapter_prob, dead_air_prob]`.

## `FFNZ` / `FFNV v1` Binary Container Layout

| Envelope | Byte Layout (Little-Endian) | Notes |
|---|---|---|
| Outer `FFNZ` | `b"FFNZ"` + `uint32(1)` + `uint64(uncomp_bytes)` + `sha256[32]` + `zlib` | `48`-byte header + `zlib(level=6)` |
| Inner `FFNV` | `b"FFNV"` + `uint32(1)` + `uint32(tensor_count)` + directory + `16B` pad + `float16` blob | `data_offset` (`16B`-aligned) from `raw_stream[0]` |
| Directory Entry | `uint16(name_len)` + `utf8` + `uint8(ndim)` + `uint32[ndim]` + `uint64(offset)` + `uint64(nbytes)` | IEEE-754 `<f2` payload |

## Package Layout

```text
<repo_root>/tools/train_neural_models/
├── __init__.py            # Package marker
├── ffnv_container.py      # FFNZ/FFNV v1 16B-aligned FP16 packer, unpacker & SHA-256 verifier
├── architectures.py       # SpatialBoxNet, GlyphEmbedNet, ShotChapterNet & 16-D stats
├── datasets_synth.py      # HF scenes, YuNet faces, Noto CJK EN+JP (horiz/vert) & shot clips
└── train_neural_colab.py  # QAT training, FP16 round-trip gate checks & golden_vectors.json
```

## Running Training on CUDA GPU

```bash
apt-get update && apt-get install -y fonts-noto-cjk fonts-dejavu-core
pip install torch torchvision datasets scikit-learn opencv-python-headless pillow numpy
python -u -m tools.train_neural_models.train_neural_colab \
    --output-dir <repo_root>/src/neural/model_assets \
    --yunet-onnx <repo_root>/yunet.onnx
```

To fine-tune from an existing `FFNZ` bundle (or pass `--glyph-only` to keep `SpatialBoxNet` + `ShotChapterNet` verbatim while retraining `GlyphEmbedNet`):

```bash
python -u -m tools.train_neural_models.train_neural_colab \
    --output-dir <repo_root>/src/neural/model_assets \
    --yunet-onnx <repo_root>/yunet.onnx \
    --warm-start <repo_root>/src/neural/model_assets/vision_v1.s00 \
    --glyph-only
```

## Held-Out FP16 Round-Trip Quality Gates

* **`SpatialBoxNet`:** `text_core`, `text_full`, `face`, and `chat_hud` F1 `>= 0.90`; pure foliage/brick/fence/stripe/starfield false-positive rate `< 2%`.
* **`GlyphEmbedNet`:** Text vs. texture accuracy `>= 98%`, unseen EN+JP diff-background retrieval Top-1 `>= 95%` (`cos >= 0.90`), same-VN-box diff-string cosine `< 0.35`.
* **`ShotChapterNet`:** Hard + dissolve `shot_cut_f1 >= 0.95`, `chapter_f1 >= 0.92`, `dead_air_iou >= 0.94`.
