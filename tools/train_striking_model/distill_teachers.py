"""Open-vocabulary dual-foundation teachers: Qwen2.5-VL critic + native 512-D CLIP-ViT-B/16 alignment."""

from __future__ import annotations

import gc
import os
import signal
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .augmentations import synthesize_celestial_night_scene
from .ffms_container import EMBED_DIM

# Balanced 9-source public HF Parquet stream covering Everyday, Street, Cinema/Art, Food, Paintings, Anime, Gameplay, Animals
HF_STREAM_SOURCES: tuple[tuple[str, str, str, int], ...] = (
    ("jxie/coco_captions", "train", "everyday_photo", 1550),
    ("Mozilla/flickr30k-transformed-captions", "test", "people_street", 950),
    ("playgroundai/MJHQ-30K", "test", "cinema_art", 700),
    ("ethz/food101", "train", "food_dessert", 380),
    ("huggan/wikiart", "train", "fine_art_painting", 550),
    ("diffusers/pokemon-gpt4-captions", "train", "anime_2d", 400),
    ("lambdalabs/naruto-blip-captions", "train", "anime_scene", 360),
    ("Bingsu/Gameplay_Images", "train", "gameplay", 380),
    ("timm/oxford-iiit-pet", "train", "animals", 430),
)

# Concise open-vocabulary CLI-style noun phrases across astronomy, anime, food, cafes, nature & gameplay
_CONCISE_CLI_QUERIES: tuple[str, ...] = (
    "full moon",
    "crescent moon",
    "glowing moon in night sky",
    "glowing full moon in night sky",
    "moonlight over clouds",
    "moonlight over trees",
    "moonlight over water",
    "starry night",
    "starry night sky",
    "milky way night sky",
    "cherry blossoms at night",
    "strawberry shortcake",
    "strawberry shortcake dessert",
    "chocolate cake slice",
    "fresh fruit bowl",
    "ramen noodle bowl",
    "black hat and red scarf",
    "masked character in black hat",
    "pink haired anime girl",
    "anime school uniform",
    "visual novel character portrait",
    "outdoor cafe",
    "sunny outdoor cafe",
    "modern glass building",
    "monarch butterfly on flower",
    "golden retriever dog",
    "tabby cat by window",
    "snowy pine tree at night",
    "red sports car",
    "dragon boss battle",
)

# Balanced open-vocabulary subjects spanning astronomy/sky, anime/outfits, food/desserts, architecture, nature & gameplay
_OPEN_VOCAB_SUBJECTS: tuple[str, ...] = (
    # Astronomy, moon phases & night sky
    "glowing full moon in night sky above dark clouds",
    "bright crescent moon shining in twilight night sky with stars",
    "silver moonlight over clouds trees and calm water at night",
    "glowing full moon with falling pink cherry blossom petals at night",
    "starry night sky oil painting over quiet village with swirling moon",
    "milky way galaxy arch and shooting stars over mountain ridge",
    "snowy pine tree illuminated under dark winter night sky",
    "golden sunset sunbeams breaking through dramatic storm clouds",
    # Anime, visual-novel characters, expressions & outfits
    "masked character wearing black hat and red scarf",
    "pink haired anime girl with blue eyes and star hairpins",
    "anime girl in school uniform standing by sunlit classroom window",
    "visual novel heroine in winter coat and warm scarf under streetlamp",
    "anime swordswoman unleashing glowing lightning slash",
    "expressive anime close up portrait with windblown hair",
    "mysterious detective in dark coat and hat walking on night street",
    "anime festival night scene with glowing paper lanterns and yukata",
    "cel shaded mage casting glowing arcane magic circle",
    "concert violinist performing under warm stage spotlight",
    # Food, desserts & fruits
    "strawberry shortcake dessert with red berries and whipped cream on plate",
    "chocolate layer cake slice on ceramic cafe plate",
    "fresh colorful orange banana apple and grapes fruit bowl",
    "steaming ramen noodle soup bowl with egg and green onions",
    "artisan sushi platter on wooden board",
    "latte coffee cup beside croissant pastry on sunlit table",
    "freshly baked pepperoni pizza with melted cheese",
    "berry pancakes drizzled with maple syrup",
    # Architecture, cafes, interiors, vehicles & street scenes
    "sunny outdoor cafe entrance with potted flowers and bus stop sign",
    "cozy European street cafe terrace with umbrella tables in daylight",
    "modern city building glass architecture facade against blue sky",
    "sunlit room with vintage film camera on wooden desk",
    "night railway train tracks glowing under streetlamps",
    "historic gothic stone cathedral spire at sunset",
    "neon rain street reflection in city alley at night",
    "classic red sports car parked along coastal highway",
    "cozy library bookshelf interior with warm reading lamp",
    "steel suspension bridge spanning wide river harbor",
    "busy street market stall with hanging lanterns",
    # Nature, wildlife & insects
    "orange and black monarch butterfly resting on purple flower",
    "black and white swallowtail butterfly resting on green leaf",
    "colorful butterfly perched on garden leaf and blossom",
    "golden retriever dog running across green meadow",
    "striped tabby cat sitting by sunny window",
    "bald eagle soaring above misty mountain canyon",
    "colorful coral reef with tropical fish underwater",
    "crimson autumn maple forest path with fallen leaves",
    "dramatic ocean waves crashing against rocky lighthouse cliff",
    "emerald waterfall cascading over mossy forest rocks",
    # Gameplay, cinema & action
    "armored knight facing colossal dragon boss in dark arena",
    "tactical shooter firefight inside industrial hangar",
    "mecha robot firing laser barrage in space battle",
    "rally car drifting through snowy mountain hairpin turn",
    "samurai duel among falling autumn leaves at dusk",
    "high speed jet fighter breaking cloud deck at dawn",
    "astronaut floating above curved earth horizon in space",
)

_OPEN_VOCAB_STYLES: tuple[str, ...] = (
    "sharp detailed photograph",
    "vibrant anime episode keyframe",
    "cinematic movie still",
    "oil painting artwork",
    "cel shaded 2d illustration",
    "golden hour natural lighting",
    "soft morning sunlight",
    "moody night atmosphere",
    "crisp close up composition",
    "wide establishing shot",
    "high contrast dramatic lighting",
    "vivid colorful palette",
    "clean unobstructed view",
    "video game gameplay scene",
    "studio portrait lighting",
    "snowy winter atmosphere",
    "serene moonlight reflection",
    "bright sunny daytime scene",
)

_OPEN_VOCAB_SETTINGS: tuple[str, ...] = (
    "indoors",
    "outdoors",
    "at sunset",
    "at night",
    "in bright daylight",
    "under starry night sky",
    "under glowing moonlight",
    "in cozy cafe",
    "in city street",
    "in quiet village",
    "in nature",
    "on wooden table",
    "with bokeh background",
    "with dramatic clouds",
    "over calm water",
)

_NEGATIVE_TEMPLATES: tuple[str, ...] = (
    "menu black screen blurry",
    "pause menu black screen motion blur",
    "ui menu loading screen text",
    "plain black screen fade transition",
    "blurry out of focus smear",
    "full screen video game pause menu settings list",
    "rpg inventory item grid equipment menu UI",
    "dark loading screen with progress bar and tip text",
    "multiplayer match scoreboard statistics table",
    "plain black fade out transition screen",
    "washed out blank white flash frame",
    "movie end credits text scrolling on black background",
    "chapter title card typography on flat background",
    "severely motion blurred camera whip pan smear",
    "out of focus blurry defocused video frame",
    "heavy blocky compression artifacts and banding",
    "audio and graphics options slider menu screen",
)


def build_100k_prompt_corpus(seed_captions: list[str], target_count: int = 110_000) -> list[str]:
    """Assemble >= 105k balanced open-vocabulary prompts (astronomy + anime + food + architecture + nature + gameplay)."""
    prompts: list[str] = []
    seen: set[str] = set()

    def _push(text: str) -> None:
        cleaned = " ".join(text.strip().split())
        if len(cleaned) >= 4 and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            prompts.append(cleaned)

    for cap in seed_captions:
        _push(cap)
    for q in _CONCISE_CLI_QUERIES:
        _push(q)
    for neg in _NEGATIVE_TEMPLATES:
        _push(neg)
    for subj in _OPEN_VOCAB_SUBJECTS:
        _push(subj)

    for q in _CONCISE_CLI_QUERIES:
        for setting in _OPEN_VOCAB_SETTINGS:
            _push(f"{q} {setting}")
        for style in _OPEN_VOCAB_STYLES:
            _push(f"{q}, {style}")

    for subj in _OPEN_VOCAB_SUBJECTS:
        for style in _OPEN_VOCAB_STYLES:
            _push(f"{subj}, {style}")
            for setting in _OPEN_VOCAB_SETTINGS:
                _push(f"{subj} {setting}, {style}")
                if len(prompts) >= target_count:
                    return prompts

    framings = (
        "close up view of",
        "wide angle shot of",
        "detailed scene showing",
        "clear frame of",
        "artistic depiction of",
        "vibrant shot of",
        "dramatic framing of",
        "sharp capture of",
        "panoramic view of",
        "high resolution image of",
    )
    for prefix in framings:
        for subj in _OPEN_VOCAB_SUBJECTS:
            for setting in _OPEN_VOCAB_SETTINGS:
                for style in _OPEN_VOCAB_STYLES:
                    _push(f"{prefix} {subj} {setting}, {style}")
                    if len(prompts) >= target_count:
                        return prompts

    return prompts


def _extract_image_and_caption(
    row: dict[str, Any],
    features: Any,
    domain: str,
) -> tuple[Image.Image | None, str]:
    img_obj = None
    for key in ("image", "jpg", "png", "img"):
        if key in row and isinstance(row[key], Image.Image):
            img_obj = row[key]
            break
    if img_obj is None:
        for val in row.values():
            if isinstance(val, Image.Image):
                img_obj = val
                break
    if img_obj is None:
        return None, ""

    caption = ""
    for ckey in (
        "caption",
        "captions",
        "text",
        "prompt",
        "Prompt",
        "alt_text",
        "original_alt_text",
        "sentence",
        "description",
    ):
        val = row.get(ckey)
        if isinstance(val, str) and len(val.strip()) >= 6:
            caption = val.strip()
            break
        if isinstance(val, list) and val:
            first_valid = next((s.strip() for s in val if isinstance(s, str) and len(s.strip()) >= 6), "")
            if first_valid:
                caption = first_valid
                break

    if not caption and features is not None:
        parts: list[str] = []
        for lkey in ("label", "fine_label", "genre", "style", "artist", "category"):
            if lkey in row and lkey in features and hasattr(features[lkey], "int2str"):
                try:
                    raw_lbl = str(features[lkey].int2str(int(row[lkey]))).replace("_", " ").replace("-", " ").strip()
                    if raw_lbl and raw_lbl.lower() not in ("unknown", "other"):
                        parts.append(raw_lbl)
                except Exception:
                    pass
        if parts:
            joined = " ".join(parts)
            if domain == "food_dessert":
                caption = f"delicious {joined} food dish on plate"
            elif domain == "fine_art_painting":
                caption = f"{joined} fine art painting"
            elif domain == "animals":
                caption = f"clear photo of a {joined} animal"
            else:
                caption = f"{joined} {domain.replace('_', ' ')}"

    return img_obj.convert("RGB"), caption


def stream_multimodal_frames(
    target_clean_frames: int = 6000,
) -> tuple[list[Image.Image], list[str], list[str], list[str]]:
    """Stream shard-shuffled balanced open-vocabulary images + natural captions from Hugging Face."""
    import datasets

    datasets.config.STREAMING_READ_MAX_RETRIES = 2
    datasets.config.STREAMING_READ_RETRY_INTERVAL = 1
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "25")

    images: list[Image.Image] = []
    captions: list[str] = []
    domains: list[str] = []
    extra_natural_captions: list[str] = [
        "glowing full moon shining in dark night sky above clouds",
        "bright crescent moon and stars over quiet night landscape",
        "moonlight reflecting on calm dark water and pine trees",
        "strawberry shortcake slice with red berries and whipped cream on plate",
        "sunny outdoor cafe terrace with potted flowers and tables",
        "masked anime character wearing black hat and red scarf",
        "starry night sky over village and silhouetted hills",
    ]

    total_base_quota = float(sum(q for _, _, _, q in HF_STREAM_SOURCES))
    scale_factor = max(0.4, float(target_clean_frames) / total_base_quota)
    print(f"[Data] Streaming ~{target_clean_frames} diverse open-vocabulary frames across 9 HF datasets...", flush=True)

    class _StreamShardTimeout(BaseException):
        pass

    has_sigalrm = hasattr(signal, "SIGALRM")
    prev_handler = None
    if has_sigalrm:
        def _on_stream_timeout(signum: int, frame: Any) -> None:
            raise _StreamShardTimeout("HF Parquet stream shard timed out")
        prev_handler = signal.signal(signal.SIGALRM, _on_stream_timeout)

    try:
        for repo_id, split, domain, base_quota in HF_STREAM_SOURCES:
            if len(images) >= target_clean_frames:
                break
            quota = max(160, int(round(base_quota * scale_factor)))
            t0 = time.time()
            collected = 0
            try:
                if has_sigalrm:
                    signal.alarm(12)
                ds_raw = datasets.load_dataset(repo_id, split=split, streaming=True)
                feats = getattr(ds_raw, "features", None)
                ds = ds_raw.shuffle(seed=2026, buffer_size=384)
                for idx, row in enumerate(ds):
                    if idx == 0 and has_sigalrm:
                        signal.alarm(30)
                    if idx > quota * 5:
                        break
                    img, cap = _extract_image_and_caption(row, feats, domain)
                    if img is None:
                        continue
                    w, h = img.size
                    if w < 96 or h < 96:
                        continue
                    if max(w, h) > 512:
                        sc = 512.0 / float(max(w, h))
                        img = img.resize((max(64, int(w * sc)), max(64, int(h * sc))), Image.Resampling.BILINEAR)
                    cap_clean = " ".join(cap.split()) if cap else ""
                    images.append(img)
                    captions.append(cap_clean)
                    domains.append(domain)
                    if len(cap_clean.split()) >= 4:
                        extra_natural_captions.append(cap_clean)
                    collected += 1
                    if collected >= quota or len(images) >= target_clean_frames:
                        break
                if has_sigalrm:
                    signal.alarm(0)
                print(
                    f"[Data]   + {repo_id} [{domain}]: {collected} frames in {time.time() - t0:.1f}s "
                    f"(total={len(images)})",
                    flush=True,
                )
            except (Exception, _StreamShardTimeout) as exc:
                if has_sigalrm:
                    signal.alarm(0)
                print(f"[Data]   ~ skipped {repo_id}: {type(exc).__name__}: {str(exc)[:80]}", flush=True)
    finally:
        if has_sigalrm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev_handler)

    if len(images) < int(target_clean_frames * 0.96):
        deficit = target_clean_frames - len(images)
        for repo_id, split, domain in (
            ("huggan/wikiart", "train", "fine_art_painting"),
            ("jxie/coco_captions", "train", "everyday_photo"),
        ):
            if deficit <= 0:
                break
            take_n = min(deficit, max(200, (target_clean_frames - len(images) + 1) // 2 if repo_id == "huggan/wikiart" else deficit))
            t0 = time.time()
            got = 0
            try:
                ds_raw = datasets.load_dataset(repo_id, split=split, streaming=True)
                feats = getattr(ds_raw, "features", None)
                for idx, row in enumerate(ds_raw.shuffle(seed=9027, buffer_size=512)):
                    if idx > take_n * 4:
                        break
                    img, cap = _extract_image_and_caption(row, feats, domain)
                    if img is None or img.size[0] < 96 or img.size[1] < 96:
                        continue
                    if max(img.size) > 512:
                        sc = 512.0 / float(max(img.size))
                        img = img.resize((max(64, int(img.size[0] * sc)), max(64, int(img.size[1] * sc))), Image.Resampling.BILINEAR)
                    cap_clean = " ".join(cap.split()) if cap else ""
                    images.append(img)
                    captions.append(cap_clean)
                    domains.append(domain)
                    if len(cap_clean.split()) >= 4:
                        extra_natural_captions.append(cap_clean)
                    got += 1
                    deficit -= 1
                    if got >= take_n or deficit <= 0:
                        break
                print(f"[Data]   + {repo_id} [topup_{domain}]: {got} frames in {time.time() - t0:.1f}s (total={len(images)})", flush=True)
            except Exception as exc:
                print(f"[Data]   ~ skipped topup {repo_id}: {type(exc).__name__}: {str(exc)[:80]}", flush=True)

    if len(images) < 400:
        raise RuntimeError(f"Insufficient streamed HF frames ({len(images)})")

    # Ensure astronomy / full moon / crescent moon / starry night scenes are well-covered alongside daytime HF datasets
    celestial_quota = max(128, int(round(target_clean_frames * 0.036)))
    cel_rng = np.random.default_rng(202607)
    for k in range(celestial_quota):
        cel_im, cel_cap = synthesize_celestial_night_scene(cel_rng, k)
        images.append(cel_im)
        captions.append(cel_cap)
        domains.append("astronomy_night")
        extra_natural_captions.append(cel_cap)
    print(f"[Data]   + celestial_night_scenes [astronomy_night]: {celestial_quota} frames (total={len(images)})", flush=True)

    return images, captions, domains, extra_natural_captions


def _preferred_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            return torch.bfloat16
    return torch.float16


def _compute_perceptual_features(images: list[Image.Image]) -> np.ndarray:
    """Compute [sharpness, contrast, colorfulness] in [0, 1] for wide-range aesthetic calibration."""
    feats = np.zeros((len(images), 3), dtype=np.float32)
    for i, im in enumerate(images):
        arr = np.asarray(im.resize((160, 90), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        dx = np.abs(luma[:, 1:] - luma[:, :-1]).mean()
        dy = np.abs(luma[1:, :] - luma[:-1, :]).mean()
        sharpness = float(np.clip((dx + dy) * 7.5, 0.0, 1.0))
        contrast = float(np.clip(luma.std() * 3.6, 0.0, 1.0))
        rg = arr[:, :, 0] - arr[:, :, 1]
        yb = 0.5 * (arr[:, :, 0] + arr[:, :, 1]) - arr[:, :, 2]
        colorfulness = float(
            np.clip((np.sqrt(rg.var() + yb.var()) + 0.3 * np.hypot(rg.mean(), yb.mean())) * 2.4, 0.0, 1.0)
        )
        feats[i] = (sharpness, contrast, colorfulness)
    return feats


@torch.no_grad()
def run_qwen_vl_critic(
    images: list[Image.Image],
    device: torch.device,
    max_direct_samples: int = 800,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Qwen2.5-VL next-token digit logprob critic on a stratified anchor subset."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    amp_dtype = _preferred_amp_dtype(device)
    vram_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
    model_id = "Qwen/Qwen2.5-VL-7B-Instruct" if vram_gb >= 22.0 else "Qwen/Qwen2.5-VL-3B-Instruct"

    n_total = len(images)
    if n_total <= max_direct_samples:
        sample_idx = np.arange(n_total, dtype=np.int64)
    else:
        sample_idx = np.linspace(0, n_total - 1, num=max_direct_samples, dtype=np.int64)

    print(
        f"[Teacher 1/2] Loading {model_id} (VRAM={vram_gb:.1f}GB, dtype={amp_dtype}) for {len(sample_idx)} anchor frames...",
        flush=True,
    )
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=84 * 28 * 28,
        max_pixels=168 * 28 * 28,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        torch_dtype=amp_dtype,
        device_map={"": device.index if device.index is not None else 0},
    ).eval()
    print(f"[Teacher 1/2] Loaded {model_id} in {time.time() - t0:.1f}s", flush=True)

    tokenizer = processor.tokenizer
    digit_ids = [tokenizer.encode(str(d), add_special_tokens=False)[-1] for d in range(10)]
    digit_tensor = torch.tensor(digit_ids, device=device, dtype=torch.long)
    digit_weights = torch.linspace(0.0, 1.0, steps=10, device=device, dtype=torch.float32)

    prompt_aes = (
        "Rate visual strikingness, lighting, and composition (0-1=menu, inventory, loading screen, "
        "credits, fade, or blurry smear; 2-4=plain ordinary shot; 5-9=sharp striking gameplay, anime, "
        "painting, night sky, or cinema shot; ignore small corner HUD). Reply with one digit 0-9:"
    )
    prompt_cli = (
        "Rate dramatic action intensity or visual impact (0=static menu/text/idle, 9=peak action "
        "climax or vivid dramatic focal moment). Reply with one digit 0-9:"
    )

    def _score_digit_dist_batch(thumbs: list[Image.Image], question: str) -> torch.Tensor:
        messages_batch = [
            [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": question}]}]
            for im in thumbs
        ]
        texts = [
            processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in messages_batch
        ]
        inputs = processor(text=texts, images=thumbs, padding=True, return_tensors="pt").to(device)
        attn_mask = inputs["attention_mask"]
        last_pos = attn_mask.sum(dim=1) - 1
        if getattr(tokenizer, "padding_side", "right") == "left":
            logits_last = model(**inputs).logits[:, -1, :].to(torch.float32)
        else:
            all_logits = model(**inputs).logits
            b_idx = torch.arange(all_logits.shape[0], device=device)
            logits_last = all_logits[b_idx, last_pos, :].to(torch.float32)
        return torch.softmax(logits_last[:, digit_tensor], dim=-1)

    n_sub = len(sample_idx)
    scores = np.zeros((n_sub, 3), dtype=np.float32)
    t_start = time.time()
    for start in range(0, n_sub, batch_size):
        end = min(n_sub, start + batch_size)
        thumbs = [images[int(sample_idx[k])].resize((280, 168), Image.Resampling.BILINEAR) for k in range(start, end)]
        probs_aes = _score_digit_dist_batch(thumbs, prompt_aes)
        probs_cli = _score_digit_dist_batch(thumbs, prompt_cli)
        scores[start:end, 0] = (probs_aes * digit_weights.unsqueeze(0)).sum(dim=-1).cpu().numpy()
        scores[start:end, 1] = (probs_cli * digit_weights.unsqueeze(0)).sum(dim=-1).cpu().numpy()
        scores[start:end, 2] = (probs_aes[:, 0] + 0.75 * probs_aes[:, 1]).clamp(0.0, 1.0).cpu().numpy()
        if (start // batch_size) % 10 == 0 or end == n_sub:
            elapsed = max(1e-3, time.time() - t_start)
            print(
                f"[Teacher 1/2] Qwen2.5-VL scored {end}/{n_sub} anchor frames ({end / elapsed:.1f} img/s)",
                flush=True,
            )

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return sample_idx, scores


@torch.no_grad()
def run_openvocab_clip_teacher(
    images: list[Image.Image],
    prompt_corpus: list[str],
    frame_captions: list[str],
    natural_ref_captions: list[str],
    qwen_anchor_idx: np.ndarray,
    qwen_anchor_scores: np.ndarray,
    train_base_idx: np.ndarray,
    n_base_clean: int,
    n_train_frames: int,
    device: torch.device,
    img_batch_size: int = 128,
    txt_batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Encode all images & 110k+ prompts with native 512-D openai/clip-vit-base-patch16 + Qwen2.5-VL calibration.

    Guarantees:
      - Direct native 512-D CLIP-ViT-B/16 vision & text embeddings (zero projection loss)
      - Train-only Winsorized z-score calibration with clean score std >= 15 pts on [0, 100] and junk_prob = 0.0
      - Balanced natural-distribution isotropic centering (zero synthetic-template mean skew)
    """
    from transformers import CLIPModel, CLIPProcessor

    candidates = (
        "openai/clip-vit-base-patch16",
        "openai/clip-vit-base-patch32",
    )
    amp_dtype = _preferred_amp_dtype(device)
    model = None
    processor = None
    chosen_id = ""
    for cid in candidates:
        try:
            print(f"[Teacher 2/2] Loading native 512-D open-vocabulary teacher {cid}...", flush=True)
            processor = CLIPProcessor.from_pretrained(cid)
            model = CLIPModel.from_pretrained(cid, torch_dtype=amp_dtype).to(device).eval()
            chosen_id = cid
            break
        except Exception as exc:
            print(f"[Teacher 2/2]   ~ {cid} unavailable ({exc}), trying fallback...", flush=True)

    if model is None or processor is None:
        raise RuntimeError("Failed to load 512-D CLIP teacher")
    print(f"[Teacher 2/2] Active 512-D open-vocabulary teacher: {chosen_id}", flush=True)

    def _encode_images(batch_imgs: list[Image.Image]) -> torch.Tensor:
        inp = processor(images=batch_imgs, return_tensors="pt").to(device)
        inp["pixel_values"] = inp["pixel_values"].to(amp_dtype)
        feats = model.get_image_features(**inp)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output if hasattr(feats, "pooler_output") and feats.pooler_output is not None else feats[0]
        return F.normalize(feats.to(torch.float32), p=2.0, dim=-1)

    def _encode_texts(batch_txts: list[str]) -> torch.Tensor:
        inp = processor(
            text=batch_txts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(device)
        feats = model.get_text_features(**inp)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output if hasattr(feats, "pooler_output") and feats.pooler_output is not None else feats[0]
        return F.normalize(feats.to(torch.float32), p=2.0, dim=-1)

    # 1. Encode all images (base + augmented train + augmented eval)
    vis_chunks: list[torch.Tensor] = []
    t0 = time.time()
    for s in range(0, len(images), img_batch_size):
        e = min(len(images), s + img_batch_size)
        vis_chunks.append(_encode_images(images[s:e]).cpu())
        if (s // img_batch_size) % 15 == 0 or e == len(images):
            print(
                f"[Teacher 2/2] CLIP-ViT-B/16 vision encoded {e}/{len(images)} "
                f"({e / max(1e-3, time.time() - t0):.0f} img/s)",
                flush=True,
            )
    vis_raw = torch.cat(vis_chunks, dim=0)  # [N_img, 512]
    assert vis_raw.shape[1] == EMBED_DIM, f"Expected 512-D CLIP features, got {vis_raw.shape}"

    # 2. Multi-anchor Aesthetic, Climax, and Junk probes + Qwen2.5-VL Ridge propagation + Winsorized z-score stretch
    pos_aes = _encode_texts([
        "breathtaking masterpiece photography or cinema shot with dramatic lighting and vivid colors",
        "stunning detailed anime illustration, night sky moon scene, or fine art painting with rich composition",
        "vibrant visually striking landscape, character portrait, or gourmet dish",
    ]).mean(dim=0, keepdim=True)
    neg_aes = _encode_texts([
        "dull mundane plain ordinary snapshot with flat lighting and cluttered background",
        "blurry out of focus low quality compression artifact frame",
        "video game menu table, text screen, or blank dark frame",
    ]).mean(dim=0, keepdim=True)

    pos_cli = _encode_texts([
        "explosive dynamic action climax, dramatic battle impact, intense motion and energy",
        "dramatic emotional focal moment with intense expression and vivid lighting",
    ]).mean(dim=0, keepdim=True)
    neg_cli = _encode_texts([
        "calm static everyday still life, empty room, or stationary menu screen",
        "uneventful static background shot",
    ]).mean(dim=0, keepdim=True)

    pos_junk = _encode_texts([
        "video game pause menu settings dialog, inventory item grid, or match scoreboard",
        "dark loading screen progress bar, title credits text card, or solid black fade",
        "severely motion blurred smear or heavy blocky pixelation",
    ]).mean(dim=0, keepdim=True)
    neg_junk = _encode_texts([
        "clear sharp photograph, anime scene, artwork, night sky, or clean gameplay action",
    ]).mean(dim=0, keepdim=True)

    vis_gpu = vis_raw.to(device)
    aes_m = (vis_gpu @ F.normalize(pos_aes, dim=-1).T - vis_gpu @ F.normalize(neg_aes, dim=-1).T).squeeze(-1)
    cli_m = (vis_gpu @ F.normalize(pos_cli, dim=-1).T - vis_gpu @ F.normalize(neg_cli, dim=-1).T).squeeze(-1)
    jnk_m = (vis_gpu @ F.normalize(pos_junk, dim=-1).T - vis_gpu @ F.normalize(neg_junk, dim=-1).T).squeeze(-1)
    clip_probes = torch.stack([aes_m, cli_m, jnk_m], dim=-1).cpu().numpy()
    del vis_gpu

    percep_base = _compute_perceptual_features(images[:n_base_clean])
    x_base = np.concatenate([vis_raw[:n_base_clean].numpy(), clip_probes[:n_base_clean], percep_base], axis=1)
    x_anc = torch.from_numpy(x_base[qwen_anchor_idx]).to(device, dtype=torch.float32)
    x_anc_aug = torch.cat([x_anc, torch.ones((x_anc.shape[0], 1), device=device)], dim=1)
    y_anc = torch.from_numpy(qwen_anchor_scores).to(device, dtype=torch.float32)
    reg_q = 8.0 * torch.eye(x_anc_aug.shape[1], device=device)
    reg_q[-1, -1] = 0.0
    w_qwen = torch.linalg.solve(x_anc_aug.T @ x_anc_aug + reg_q, x_anc_aug.T @ y_anc)

    x_all_base = torch.cat(
        [torch.from_numpy(x_base).to(device, dtype=torch.float32), torch.ones((n_base_clean, 1), device=device)],
        dim=1,
    )
    qwen_pred_base = (x_all_base @ w_qwen).clamp(0.02, 0.98).cpu().numpy()
    qwen_pred_base[qwen_anchor_idx] = qwen_anchor_scores

    raw_aes = 0.45 * qwen_pred_base[:, 0] + 0.35 * clip_probes[:n_base_clean, 0] * 3.0 + 0.20 * (
        0.45 * percep_base[:, 0] + 0.30 * percep_base[:, 1] + 0.25 * percep_base[:, 2]
    )
    raw_cli = 0.45 * qwen_pred_base[:, 1] + 0.40 * clip_probes[:n_base_clean, 1] * 3.0 + 0.15 * percep_base[:, 0]

    # Winsorized train-only z-score calibration -> wide [15..96] score range (std >= 15 pts) & junk_prob = 0.0
    p2_a, p98_a = np.percentile(raw_aes[train_base_idx], [2.0, 98.0])
    p2_c, p98_c = np.percentile(raw_cli[train_base_idx], [2.0, 98.0])
    aes_cl = np.clip(raw_aes, p2_a, p98_a)
    cli_cl = np.clip(raw_cli, p2_c, p98_c)
    mu_a = float(aes_cl[train_base_idx].mean())
    sd_a = float(aes_cl[train_base_idx].std() + 1e-5)
    mu_c = float(cli_cl[train_base_idx].mean())
    sd_c = float(cli_cl[train_base_idx].std() + 1e-5)
    z_aes = (aes_cl - mu_a) / sd_a
    z_cli = (cli_cl - mu_c) / sd_c

    base_calibrated = np.zeros((n_base_clean, 3), dtype=np.float32)
    base_calibrated[:, 0] = np.clip(0.58 + 0.35 * np.tanh(1.20 * z_aes), 0.16, 0.96)
    base_calibrated[:, 1] = np.clip(0.52 + 0.36 * np.tanh(1.20 * z_cli), 0.12, 0.96)
    base_calibrated[:, 2] = 0.0

    clean_scores_100 = 100.0 * (0.65 * base_calibrated[:, 0] + 0.35 * base_calibrated[:, 1])
    print(
        f"[Teacher 2/2] Clean target score_100 range=[{clean_scores_100.min():.1f}, {clean_scores_100.max():.1f}] "
        f"std={clean_scores_100.std():.2f} (aes_std={base_calibrated[:,0].std():.3f}, cli_std={base_calibrated[:,1].std():.3f})",
        flush=True,
    )
    if clean_scores_100.std() < 15.0:
        raise RuntimeError(f"Clean target calibration std too narrow: {clean_scores_100.std():.2f} < 15.0")

    # 3. Encode 110k+ open-vocabulary prompt corpus
    txt_chunks: list[torch.Tensor] = []
    t1 = time.time()
    for s in range(0, len(prompt_corpus), txt_batch_size):
        e = min(len(prompt_corpus), s + txt_batch_size)
        txt_chunks.append(_encode_texts(prompt_corpus[s:e]).cpu())
        if (s // txt_batch_size) % 35 == 0 or e == len(prompt_corpus):
            print(
                f"[Teacher 2/2] CLIP-ViT-B/16 text encoded {e}/{len(prompt_corpus)} prompts "
                f"({e / max(1e-3, time.time() - t1):.0f} txt/s)",
                flush=True,
            )
    txt_raw = torch.cat(txt_chunks, dim=0)  # [N_txt, 512]

    # 4. Auto-caption any uncaptioned frames (e.g. Gameplay_Images) from prompt_corpus
    resolved_captions = list(frame_captions)
    missing_idx = [i for i, c in enumerate(resolved_captions) if len(c.split()) < 3]
    if missing_idx:
        print(f"[Teacher 2/2] Auto-captioning {len(missing_idx)} uncaptioned frames via CLIP-ViT-B/16...", flush=True)
        miss_vis = vis_raw[missing_idx].to(device)
        best_sc = torch.full((len(missing_idx),), -1e9, device=device)
        best_id = torch.zeros((len(missing_idx),), dtype=torch.long, device=device)
        for s in range(0, txt_raw.shape[0], 16384):
            e = min(txt_raw.shape[0], s + 16384)
            sims = miss_vis @ txt_raw[s:e].to(device).T
            b_max, b_arg = sims.max(dim=1)
            upd = b_max > best_sc
            best_sc = torch.where(upd, b_max, best_sc)
            best_id = torch.where(upd, b_arg + s, best_id)
        for k, img_i in enumerate(missing_idx):
            resolved_captions[img_i] = prompt_corpus[int(best_id[k].item())]
        del miss_vis, best_sc, best_id

    cap_chunks: list[torch.Tensor] = []
    for s in range(0, len(resolved_captions), txt_batch_size):
        e = min(len(resolved_captions), s + txt_batch_size)
        cap_chunks.append(_encode_texts(resolved_captions[s:e]).cpu())
    cap_raw = torch.cat(cap_chunks, dim=0)  # [N_img, 512]

    # 5. Balanced Natural-Distribution Isotropic Centering (train-only clean frames & real natural captions)
    nat_sample = (
        natural_ref_captions[:8000]
        if len(natural_ref_captions) >= 200
        else resolved_captions[n_base_clean : n_base_clean + n_train_frames]
    )
    nat_chunks = [
        _encode_texts(nat_sample[s : s + txt_batch_size]).cpu() for s in range(0, len(nat_sample), txt_batch_size)
    ]
    nat_raw = torch.cat(nat_chunks, dim=0)

    mu_vis = vis_raw[torch.from_numpy(train_base_idx)].mean(dim=0, keepdim=True)
    mu_txt = nat_raw.mean(dim=0, keepdim=True)
    alpha_center = 0.82

    vis_512 = F.normalize(vis_raw - alpha_center * mu_vis, p=2.0, dim=-1).numpy().astype(np.float32)
    cap_512 = F.normalize(cap_raw - alpha_center * mu_txt, p=2.0, dim=-1).numpy().astype(np.float32)
    txt_512 = F.normalize(txt_raw - alpha_center * mu_txt, p=2.0, dim=-1).numpy().astype(np.float32)

    sub_v = vis_512[torch.from_numpy(train_base_idx[: min(256, len(train_base_idx))]).numpy()]
    off_diag = sub_v @ sub_v.T
    np.fill_diagonal(off_diag, 0.0)
    mean_off_cos = float(np.abs(off_diag).sum() / max(1, off_diag.size - len(sub_v)))
    paired_cos = float((vis_512[n_base_clean:] * cap_512[n_base_clean:]).sum(axis=1).mean())
    print(
        f"[Teacher 2/2] Isotropic 512-D check: mean_|off_diag_vis_cos|={mean_off_cos:.4f} (<0.25), "
        f"mean_paired_v2t_cos={paired_cos:.4f}",
        flush=True,
    )

    del model, processor, vis_raw, txt_raw, cap_raw, nat_raw
    gc.collect()
    torch.cuda.empty_cache()
    return vis_512[n_base_clean:], txt_512, cap_512[n_base_clean:], resolved_captions[n_base_clean:], base_calibrated
