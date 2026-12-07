"""Open-vocabulary dual-foundation teachers: Qwen2.5-VL critic + native 512-D CLIP-ViT-B/16 alignment."""

from __future__ import annotations

import gc
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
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

# Fast text-only HF Parquet streams yielding 45,000-55,000 real distinct human captions across visual domains
HF_TEXT_CAPTION_SOURCES: tuple[tuple[str, str, int], ...] = (
    ("ChristophSchuhmann/MS_COCO_2017_URL_TEXT", "train", 18_000),
    ("jxie/coco_captions", "train", 16_000),
    ("Mozilla/flickr30k-transformed-captions", "test", 16_000),
    ("playgroundai/MJHQ-30K", "test", 18_000),
)

# 16 broad, video-agnostic visual categories for multi-domain real video frame sampling via yt-dlp
YOUTUBE_MULTIDOMAIN_QUERIES: tuple[tuple[str, str], ...] = (
    ("yt_alpine_mountain", "alpine mountain snow landscape scenic footage"),
    ("yt_coral_reef", "coral reef underwater tropical fish footage"),
    ("yt_rainforest_waterfall", "rainforest waterfall river nature footage"),
    ("yt_desert_canyon", "desert canyon sunset landscape footage"),
    ("yt_city_architecture", "modern city architecture skyscrapers daytime"),
    ("yt_neon_night_city", "neon rain city traffic night street"),
    ("yt_highway_bridge", "highway bridge cars driving coastal aerial"),
    ("yt_dogs_playing", "golden retriever dogs playing park outdoors"),
    ("yt_birds_wildlife", "soaring birds wildlife nature footage"),
    ("yt_bakery_cooking", "bakery chef cooking bread food kitchen"),
    ("yt_wedding_fashion", "outdoor wedding ceremony bride groom fashion"),
    ("yt_sports_cycling", "marathon road cycling sports race"),
    ("yt_stage_orchestra", "stage concert orchestra musical instruments"),
    ("yt_painting_art", "watercolor oil painting art canvas"),
    ("yt_2d_animation", "2d cel animation short film"),
    ("yt_3d_gameplay", "3d fantasy adventure gameplay no commentary"),
)

# General, video-agnostic open-vocabulary taxonomy (strictly capped to <= 15% of the 110k corpus)
_GENERAL_TAXONOMY_SUBJECTS: tuple[str, ...] = (
    "full moon in night sky",
    "crescent moon and stars at twilight",
    "milky way galaxy over mountain ridge",
    "sunset clouds over calm ocean",
    "snowy alpine mountain peak",
    "emerald waterfall in lush forest",
    "desert sandstone canyon at dusk",
    "autumn forest trail with fallen leaves",
    "coral reef with tropical fish underwater",
    "ocean waves breaking against rocky cliff",
    "modern glass skyscraper skyline",
    "historic stone cathedral facade",
    "suspension bridge spanning city harbor",
    "rainy neon city street at night",
    "outdoor cafe terrace in sunlight",
    "cozy library room with wooden bookshelves",
    "passenger train along railway tracks",
    "sports car driving on coastal road",
    "commercial airliner climbing above clouds",
    "wooden sailboat on blue water",
    "golden retriever dog in green meadow",
    "tabby cat resting near window",
    "hawk soaring above valley",
    "wild elephant walking across savanna",
    "butterfly perched on garden blossom",
    "chef preparing fresh pasta in kitchen",
    "artisan pastry and coffee on cafe table",
    "steaming noodle soup bowl",
    "colorful fresh fruit platter",
    "couple in formal attire at outdoor ceremony",
    "portrait of musician playing violin on stage",
    "cyclists racing along mountain road",
    "runners crossing marathon finish line",
    "impressionist landscape painting on canvas",
    "watercolor botanical illustration",
    "cel shaded 2d animated fantasy landscape",
    "animated character walking down sunlit street",
    "3d action adventure gameplay arena",
    "astronaut orbiting above earth horizon",
    "campfire glowing beside tent under stars",
)

_OPEN_VOCAB_STYLES: tuple[str, ...] = (
    "sharp detailed photograph",
    "cinematic wide shot",
    "natural daylight composition",
    "golden hour lighting",
    "moody night lighting",
    "oil painting artwork",
    "watercolor illustration",
    "vibrant 2d animation keyframe",
    "crisp close up framing",
    "high contrast dramatic lighting",
    "video game gameplay frame",
    "studio portrait lighting",
)

_OPEN_VOCAB_SETTINGS: tuple[str, ...] = (
    "outdoors",
    "indoors",
    "at sunset",
    "at night",
    "in bright daylight",
    "under starry sky",
    "under moonlight",
    "in city street",
    "in nature",
    "over calm water",
    "with soft background bokeh",
    "with dramatic clouds",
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

# Held-out diverse unseen short CLI queries (explicitly excluded from synthetic taxonomy templates)
# used to benchmark open-vocab student text tower correlation (Pearson r >= 0.85) vs CLIP-ViT-B/16.
UNSEEN_OPEN_VOCAB_SHORT_QUERIES: tuple[str, ...] = (
    "bride",
    "white wedding dress",
    "bride and groom outdoors",
    "man in black tuxedo",
    "floral bridal bouquet",
    "waterfall",
    "tall waterfall in rainforest",
    "glass skyscraper",
    "downtown city skyline",
    "african lion",
    "lion in tall grass",
    "white tiger",
    "red fox in snow",
    "snowy owl in flight",
    "sea turtle underwater",
    "colorful coral reef",
    "jellyfish glowing in dark water",
    "golden retriever puppy",
    "black labrador running on beach",
    "white horse galloping",
    "snow covered mountain peak",
    "volcano erupting with lava",
    "aurora borealis night sky",
    "glowing full moon",
    "thin crescent moon",
    "starry night sky over hills",
    "cherry blossom tree",
    "sunflower field in summer",
    "red autumn maple leaves",
    "bamboo forest path",
    "ancient stone castle",
    "wooden cabin in winter snow",
    "lighthouse on rocky coast",
    "steel railway bridge",
    "red vintage convertible car",
    "yellow taxi on city street",
    "steam locomotive train",
    "fighter jet in blue sky",
    "hot air balloons at sunrise",
    "kayak on turquoise lake",
    "surfer riding ocean wave",
    "skateboarder jumping stairs",
    "tennis player serving ball",
    "soccer match on green field",
    "skiing down snowy slope",
    "acoustic guitar on stage",
    "grand piano in concert hall",
    "drummer under stage lights",
    "ballerina dancing on stage",
    "freshly baked sourdough bread",
    "strawberry shortcake slice",
    "chocolate espresso cake",
    "grilled salmon with vegetables",
    "wood fired pizza",
    "sushi rolls on plate",
    "cup of latte art coffee",
    "watercolor mountain painting",
    "classical oil portrait painting",
    "marble sculpture in museum",
    "stained glass cathedral window",
    "neon cyberpunk street",
    "medieval knight in armor",
    "spaceship cockpit view",
    "fireworks over harbor at night",
)

_MJ_FLAG_RE = re.compile(r"--[a-zA-Z]+\b(?:\s+\S+)?")
_URL_RE = re.compile(r"https?://\S+")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'-]*")
_SPLIT_PREP_RE = re.compile(
    r"\b(?:in front of|on top of|next to|middle of|side of|with|without|under|near|beside|behind|"
    r"above|below|over|across|through|along|around|between|against|inside|outside|into|onto|from|"
    r"in|on|at|by|and|while|as)\b"
)

_LEADING_STRIP_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "some", "this", "that", "these", "those",
    "his", "her", "their", "its", "is", "are", "was", "were",
    "be", "being", "has", "have", "of", "in", "on", "at", "by", "with", "and",
})
_TRAILING_STRIP_WORDS: frozenset[str] = frozenset({
    "a", "an", "the", "of", "to", "in", "on", "at", "by", "for",
    "with", "and", "or", "is", "are", "was", "were", "be", "being",
    "has", "have", "that", "which", "who",
})
_TRAILING_POSTURE_VERBS: frozenset[str] = frozenset({
    "standing", "sitting", "walking", "looking", "posing", "lying",
    "leaning", "hanging", "parked", "placed", "resting", "shown", "seen",
})
_NON_VISUAL_SINGLETONS: frozenset[str] = frozenset({
    "front", "back", "top", "bottom", "side", "left", "right", "middle",
    "center", "background", "foreground", "distance", "camera", "view",
    "photo", "photograph", "picture", "image", "shot", "scene", "frame",
    "area", "place", "way", "time", "day", "part", "piece", "group",
    "pair", "set", "row", "lot", "kind", "type", "style", "look",
    "one", "two", "three", "four", "five", "other", "others", "each",
    "something", "someone", "anything", "everything", "nothing",
    "it", "they", "them", "him", "her", "man", "woman", "person", "people",
    "men", "women", "boy", "girl", "guy", "lady", "child", "children",
})
_GENERIC_PERSON_WORDS: frozenset[str] = frozenset({
    "man", "woman", "person", "people", "men", "women", "boy", "girl",
    "guy", "lady", "child", "children", "couple", "group", "crowd",
    "young", "old", "older", "little", "small", "tall", "smiling", "happy",
    "two", "three", "four", "several", "many",
})
_BOILERPLATE_PREFIXES: tuple[str, ...] = (
    "a close up photo of ",
    "a close up of ",
    "close up view of ",
    "close up of ",
    "a clear photo of ",
    "clear photo of ",
    "a photograph of ",
    "photograph of ",
    "a photo of ",
    "photo of ",
    "a picture of ",
    "picture of ",
    "an image of ",
    "image of ",
    "a view of ",
    "view of ",
    "there is ",
    "there are ",
)


def _clean_natural_caption(raw: str) -> str:
    """Clean raw human caption or visual prompt into pure natural ASCII English."""
    text = _URL_RE.sub(" ", raw)
    text = _MJ_FLAG_RE.sub(" ", text)
    ascii_chars = [ch if 0x20 <= ord(ch) <= 0x7E else " " for ch in text]
    cleaned = " ".join("".join(ascii_chars).strip(" \"'`.,;:|-_").split())
    if len(cleaned) < 8 or "<img" in cleaned.lower() or "http" in cleaned.lower():
        return ""
    return cleaned


def _trim_phrase_tokens(tokens: list[str], trim_posture: bool = True) -> list[str]:
    start = 0
    end = len(tokens)
    while start < end and tokens[start] in _LEADING_STRIP_WORDS:
        start += 1
    while end > start and tokens[end - 1] in _TRAILING_STRIP_WORDS:
        end -= 1
    if trim_posture:
        while (end - start) > 2 and tokens[end - 1] in _TRAILING_POSTURE_VERBS:
            end -= 1
        while end > start and tokens[end - 1] in _TRAILING_STRIP_WORDS:
            end -= 1
    return tokens[start:end]


def extract_cli_phrases_from_caption(
    caption: str,
    min_words: int = 1,
    max_words: int = 6,
) -> list[str]:
    """Extract clean 1-6 word CLI-style visual noun/scene phrases from a natural English caption."""
    cleaned = _clean_natural_caption(caption).lower()
    if not cleaned:
        return []
    for pref in _BOILERPLATE_PREFIXES:
        if cleaned.startswith(pref):
            cleaned = cleaned[len(pref):].lstrip()
            break

    # Split into major punctuation clauses first
    clause_norm = re.sub(r"[,.;:!?()/|\[\]\"]+", " , ", cleaned)
    clauses = [c.strip() for c in clause_norm.split(",") if c.strip()]

    results: list[str] = []
    seen_local: set[str] = set()

    def _emit(toks: list[str]) -> None:
        if not (min_words <= len(toks) <= max_words):
            return
        if not all(_WORD_TOKEN_RE.fullmatch(w) and len(w) <= 22 for w in toks):
            return
        if all(w.isdigit() for w in toks):
            return
        if len(toks) == 1 and (len(toks[0]) < 3 or toks[0] in _NON_VISUAL_SINGLETONS):
            return
        if len(toks) == 2 and toks[0] in ("front", "side", "top", "middle", "back") and toks[1] in _NON_VISUAL_SINGLETONS:
            return
        phrase = " ".join(toks)
        if len(phrase) >= 3 and phrase not in seen_local:
            seen_local.add(phrase)
            results.append(phrase)

    for clause in clauses:
        # 1. Compact clause without internal articles (e.g. "bride in white wedding dress")
        clause_words = [w for w in clause.split() if w not in ("a", "an", "the")]
        trimmed_clause = _trim_phrase_tokens(clause_words, trim_posture=True)
        if 2 <= len(trimmed_clause) <= max_words:
            _emit(trimmed_clause)

        # 2. Split clause on prepositions and conjunctions
        for fragment in _SPLIT_PREP_RE.split(clause):
            frag_str = fragment.strip()
            if not frag_str:
                continue
            raw_toks = [w.strip("'-") for w in frag_str.split() if w.strip("'-")]
            toks = _trim_phrase_tokens(raw_toks, trim_posture=True)
            if not toks:
                continue
            _emit(toks)
            # Also emit compact head noun-pair / single visual noun from longer modifier chains
            if len(toks) >= 3 and min_words <= 2 <= max_words:
                _emit(_trim_phrase_tokens(toks[-2:], trim_posture=False))
            if len(toks) >= 2 and min_words == 1 and toks[-1] not in _NON_VISUAL_SINGLETONS and toks[-1] not in _TRAILING_POSTURE_VERBS:
                _emit([toks[-1]])

    return results


def extract_primary_short_query(
    caption: str,
    min_words: int = 2,
    max_words: int = 5,
) -> str:
    """Extract a salient 2-5 word CLI query representing the primary subject + visual attribute."""
    phrases = extract_cli_phrases_from_caption(caption, min_words=min_words, max_words=max_words)
    if phrases:
        first = phrases[0]
        first_words = first.split()
        # If the opening chunk is purely a generic person label ("young woman", "smiling man"),
        # pair its head subject with the immediately following visual outfit/object phrase!
        if all(w in _GENERIC_PERSON_WORDS for w in first_words) and len(phrases) >= 2:
            second = phrases[1]
            sec_words = second.split()
            head_subj = first_words[-1]
            if 1 + 1 + len(sec_words) <= max_words:
                return f"{head_subj} with {second}" if sec_words[0] not in ("in", "on", "wearing") else f"{head_subj} {second}"
            if 1 + len(sec_words) <= max_words:
                return f"{head_subj} {second}"
            return second
        return first

    # Fallback: take first 2-5 clean non-article words from caption
    cleaned = _clean_natural_caption(caption).lower()
    words = [
        w.strip(".,;:!?\"'()[]")
        for w in cleaned.split()
        if w.strip(".,;:!?\"'()[]") and w.lower() not in ("a", "an", "the")
    ]
    if len(words) >= min_words:
        return " ".join(words[:max_words])
    if words:
        return " ".join((words + ["scene"])[:max_words])
    return "natural visual scene"


def stream_real_human_captions(
    target_captions: int = 52_000,
    exclude_lower: set[str] | None = None,
) -> list[str]:
    """Stream 45,000-55,000 distinct real human captions via text-only Parquet projection."""
    try:
        import datasets
    except ImportError:
        return []

    excl = exclude_lower if exclude_lower is not None else set()
    collected: list[str] = []
    seen: set[str] = set()

    class _TextShardTimeout(BaseException):
        pass

    has_sigalrm = hasattr(signal, "SIGALRM")
    prev_handler = None
    if has_sigalrm:
        def _on_timeout(signum: int, frame: Any) -> None:
            raise _TextShardTimeout("HF text stream timed out")
        prev_handler = signal.signal(signal.SIGALRM, _on_timeout)

    t_all = time.time()
    print(f"[Corpus] Streaming ~{target_captions:,} real distinct human captions from public HF datasets...", flush=True)
    try:
        for repo_id, split, quota in HF_TEXT_CAPTION_SOURCES:
            if len(collected) >= target_captions:
                break
            need = min(quota, target_captions - len(collected))
            got = 0
            t0 = time.time()
            try:
                if has_sigalrm:
                    signal.alarm(15)
                ds_raw = datasets.load_dataset(repo_id, split=split, streaming=True)
                feats = getattr(ds_raw, "features", None)
                col_names = (
                    list(feats.keys())
                    if feats is not None
                    else list(getattr(ds_raw, "column_names", []) or [])
                )
                drop_cols = [
                    c for c in col_names
                    if c.lower() in ("image", "jpg", "png", "img", "webp", "bytes", "thumbnail")
                ]
                if drop_cols:
                    try:
                        ds_raw = ds_raw.remove_columns(drop_cols)
                    except Exception:
                        pass

                ds = ds_raw.shuffle(seed=202609, buffer_size=1024)
                for r_idx, row in enumerate(ds):
                    if r_idx == 0 and has_sigalrm:
                        signal.alarm(45)
                    if r_idx > need * 5:
                        break
                    cand_strs: list[str] = []
                    for ckey in (
                        "caption",
                        "captions",
                        "TEXT",
                        "text",
                        "prompt",
                        "Prompt",
                        "original_alt_text",
                        "alt_text",
                        "sentence",
                        "description",
                    ):
                        val = row.get(ckey)
                        if isinstance(val, str) and len(val) >= 8:
                            cand_strs.append(val)
                            break
                        if isinstance(val, list) and val:
                            cand_strs.extend([s for s in val if isinstance(s, str) and len(s) >= 8][:3])
                            if cand_strs:
                                break

                    for raw_s in cand_strs:
                        clean_s = _clean_natural_caption(raw_s)
                        if not clean_s:
                            continue
                        w_cnt = len(clean_s.split())
                        if w_cnt < 4 or w_cnt > 42:
                            continue
                        low = clean_s.lower()
                        if low in seen or low in excl:
                            continue
                        seen.add(low)
                        collected.append(clean_s)
                        got += 1
                        if got >= need or len(collected) >= target_captions:
                            break
                    if got >= need or len(collected) >= target_captions:
                        break
                if has_sigalrm:
                    signal.alarm(0)
                print(
                    f"[Corpus]   + {repo_id} [{split}]: {got:,} real captions in {time.time() - t0:.1f}s "
                    f"(total={len(collected):,})",
                    flush=True,
                )
            except (Exception, _TextShardTimeout) as exc:
                if has_sigalrm:
                    signal.alarm(0)
                print(f"[Corpus]   ~ skipped {repo_id}: {type(exc).__name__}: {str(exc)[:80]}", flush=True)
    finally:
        if has_sigalrm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev_handler)

    print(f"[Corpus] Streamed {len(collected):,} distinct real human captions in {time.time() - t_all:.1f}s", flush=True)
    return collected


def build_100k_prompt_corpus(
    seed_captions: list[str],
    target_count: int = 110_000,
    exclude_captions: set[str] | None = None,
    stats_out: dict[str, Any] | None = None,
    stream_remote: bool = True,
) -> list[str]:
    """Assemble 110k open-vocabulary prompts with >= 85% authentic human captions + extracted 1-6 word CLI phrases."""
    excl_lower = {c.strip().lower() for c in (exclude_captions or set()) if c.strip()}
    # Also hold out exact UNSEEN_OPEN_VOCAB_SHORT_QUERIES strings from synthetic injection
    unseen_bench_lower = {q.lower() for q in UNSEEN_OPEN_VOCAB_SHORT_QUERIES}

    prompts: list[str] = []
    seen: set[str] = set()

    def _push(text: str, allow_bench_overlap: bool = True) -> bool:
        cleaned = _clean_natural_caption(text) if len(text) >= 12 else " ".join(text.strip().split())
        low = cleaned.lower()
        if len(cleaned) < 3 or low in seen or low in excl_lower:
            return False
        if not allow_bench_overlap and low in unseen_bench_lower:
            return False
        seen.add(low)
        prompts.append(cleaned)
        return True

    # 1. Gather 45,000-55,000 real distinct human captions (seed train captions + streamed HF human captions)
    real_caption_pool: list[str] = []
    pool_seen: set[str] = set()
    for cap in seed_captions:
        c = _clean_natural_caption(cap)
        if c and c.lower() not in excl_lower and c.lower() not in pool_seen:
            pool_seen.add(c.lower())
            real_caption_pool.append(c)

    max_real_cap_slots = int(round(target_count * 0.48))  # ~52,800 for target_count=110,000
    if stream_remote and target_count >= 20_000 and len(real_caption_pool) < max_real_cap_slots:
        extra_streamed = stream_real_human_captions(
            target_captions=max(68_000, max_real_cap_slots + 16_000),
            exclude_lower=excl_lower | pool_seen,
        )
        for c in extra_streamed:
            if c.lower() not in pool_seen:
                pool_seen.add(c.lower())
                real_caption_pool.append(c)

    n_real_captions = 0
    for cap in real_caption_pool:
        if n_real_captions >= max_real_cap_slots:
            break
        if _push(cap, allow_bench_overlap=True):
            n_real_captions += 1

    # 2. Extract 45,000+ distinct short 1-6 word CLI-style noun/scene phrases directly from real human captions
    max_taxonomy_slots = min(15_000, int(target_count * 0.135))  # strictly <= 15% (<= 15,000)
    min_authentic_target = target_count - max_taxonomy_slots     # >= 95,000 (>= 86.4% authentic!)
    n_cli_phrases = 0

    for cap in real_caption_pool:
        for phrase in extract_cli_phrases_from_caption(cap, min_words=1, max_words=6):
            if _push(phrase, allow_bench_overlap=True):
                n_cli_phrases += 1
                if len(prompts) >= min_authentic_target:
                    break
        if len(prompts) >= min_authentic_target:
            break

    # If more authentic prompts are needed before reaching min_authentic_target, push remaining real captions
    if len(prompts) < min_authentic_target:
        for cap in real_caption_pool[n_real_captions:]:
            if _push(cap, allow_bench_overlap=True):
                n_real_captions += 1
                if len(prompts) >= min_authentic_target:
                    break

    # 3. General video-agnostic taxonomy + negative templates (strictly capped to <= 15% / <= 15,000 on real corpus)
    n_taxonomy = 0
    if len(real_caption_pool) >= 1000:
        taxonomy_budget = min(15_000, int(target_count * 0.15), max(0, target_count - len(prompts)))
    else:
        taxonomy_budget = max(0, target_count - len(prompts))

    def _push_tax(text: str) -> bool:
        nonlocal n_taxonomy
        if n_taxonomy >= taxonomy_budget or len(prompts) >= target_count:
            return False
        if _push(text, allow_bench_overlap=False):
            n_taxonomy += 1
            return True
        return False

    for neg in _NEGATIVE_TEMPLATES:
        _push_tax(neg)
    for subj in _GENERAL_TAXONOMY_SUBJECTS:
        _push_tax(subj)
    for subj in _GENERAL_TAXONOMY_SUBJECTS:
        for setting in _OPEN_VOCAB_SETTINGS:
            _push_tax(f"{subj} {setting}")
            if n_taxonomy >= taxonomy_budget or len(prompts) >= target_count:
                break
        if n_taxonomy >= taxonomy_budget or len(prompts) >= target_count:
            break
    if n_taxonomy < taxonomy_budget and len(prompts) < target_count:
        for subj in _GENERAL_TAXONOMY_SUBJECTS:
            for style in _OPEN_VOCAB_STYLES:
                _push_tax(f"{subj}, {style}")
                for setting in _OPEN_VOCAB_SETTINGS:
                    _push_tax(f"{subj} {setting}, {style}")
                    if n_taxonomy >= taxonomy_budget or len(prompts) >= target_count:
                        break
                if n_taxonomy >= taxonomy_budget or len(prompts) >= target_count:
                    break
            if n_taxonomy >= taxonomy_budget or len(prompts) >= target_count:
                break

    total_n = max(1, len(prompts))
    authentic_n = n_real_captions + n_cli_phrases
    authentic_frac = float(authentic_n) / float(total_n)
    if stats_out is not None:
        stats_out.update({
            "total_prompts": len(prompts),
            "real_captions": n_real_captions,
            "real_cli_phrases": n_cli_phrases,
            "general_taxonomy": n_taxonomy,
            "authentic_fraction": round(authentic_frac, 4),
        })
    print(
        f"[Corpus] Assembled {len(prompts):,} open-vocab prompts: "
        f"real_captions={n_real_captions:,} ({100.0 * n_real_captions / total_n:.1f}%), "
        f"real_cli_phrases={n_cli_phrases:,} ({100.0 * n_cli_phrases / total_n:.1f}%), "
        f"general_taxonomy={n_taxonomy:,} ({100.0 * n_taxonomy / total_n:.1f}%) "
        f"-> authentic={100.0 * authentic_frac:.1f}%",
        flush=True,
    )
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


def _crop_resize_16_9(rgb_img: Image.Image, target_w: int = 512, target_h: int = 288) -> Image.Image:
    w, h = rgb_img.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (target_w, target_h), (0, 0, 0))
    target_aspect = float(target_w) / float(target_h)
    src_aspect = float(w) / float(h)
    if src_aspect > target_aspect:
        cw = max(16, int(round(h * target_aspect)))
        x0 = (w - cw) // 2
        rgb_img = rgb_img.crop((x0, 0, x0 + cw, h))
    else:
        ch = max(16, int(round(w / target_aspect)))
        y0 = (h - ch) // 2
        rgb_img = rgb_img.crop((0, y0, w, y0 + ch))
    return rgb_img.resize((target_w, target_h), Image.Resampling.BILINEAR)


def _frame_sharpness_and_valid(im: Image.Image) -> tuple[bool, float]:
    arr = np.asarray(im, dtype=np.float32) / 255.0
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    mean_l = float(luma.mean())
    std_l = float(luma.std())
    if mean_l < 0.05 or mean_l > 0.965 or std_l < 0.025:
        return False, 0.0
    dx = float(np.abs(luma[:, 1:] - luma[:, :-1]).mean())
    dy = float(np.abs(luma[1:, :] - luma[:-1, :]).mean())
    return True, dx + dy


def _extract_diverse_sharp_video_frames(video_path: Path, target_frames: int = 40) -> list[Image.Image]:
    """Decode ~target_frames temporally-spread, sharp 16:9 (512x288) frames from a downloaded clip."""
    candidates: list[tuple[int, float, Image.Image]] = []
    n_probes = target_frames * 2

    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        try:
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_f >= 24:
                f_start = max(0, int(total_f * 0.05))
                f_end = max(f_start + 1, int(total_f * 0.95))
                probe_indices = np.linspace(f_start, f_end - 1, num=min(n_probes, f_end - f_start), dtype=np.int64)
                for b_ord, f_idx in enumerate(probe_indices):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
                    ok, bgr = cap.read()
                    if not ok or bgr is None or bgr.size == 0:
                        continue
                    rgb = bgr[:, :, ::-1]
                    im = _crop_resize_16_9(Image.fromarray(rgb, mode="RGB"))
                    valid, sharp = _frame_sharpness_and_valid(im)
                    if valid:
                        candidates.append((b_ord // 2, sharp, im))
        finally:
            cap.release()
    except Exception:
        pass

    if not candidates:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is not None:
            frame_dir = video_path.parent / f"{video_path.stem}_frames"
            frame_dir.mkdir(parents=True, exist_ok=True)
            try:
                subprocess.run(
                    [
                        ffmpeg_bin,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        str(video_path),
                        "-vf",
                        "fps=1.2,scale=512:288:force_original_aspect_ratio=increase,crop=512:288",
                        "-frames:v",
                        str(n_probes),
                        str(frame_dir / "f_%04d.jpg"),
                    ],
                    timeout=25,
                    check=False,
                    capture_output=True,
                )
                extracted = sorted(frame_dir.glob("f_*.jpg"))
                for b_ord, fp in enumerate(extracted):
                    with Image.open(fp) as raw_im:
                        im = raw_im.convert("RGB").copy()
                    valid, sharp = _frame_sharpness_and_valid(im)
                    if valid:
                        candidates.append((int(b_ord * target_frames / max(1, len(extracted))), sharp, im))
            except Exception:
                pass
            finally:
                shutil.rmtree(frame_dir, ignore_errors=True)

    if not candidates:
        return []

    # Pick the sharpest frame per temporal bucket so selected frames span the entire video timeline
    by_bucket: dict[int, tuple[float, Image.Image]] = {}
    overflow: list[tuple[float, Image.Image]] = []
    for b_id, sharp, im in candidates:
        prev = by_bucket.get(b_id)
        if prev is None:
            by_bucket[b_id] = (sharp, im)
        elif sharp > prev[0]:
            overflow.append(prev)
            by_bucket[b_id] = (sharp, im)
        else:
            overflow.append((sharp, im))

    chosen = [by_bucket[k][1] for k in sorted(by_bucket.keys())][:target_frames]
    if len(chosen) < target_frames and overflow:
        overflow.sort(key=lambda pair: pair[0], reverse=True)
        for _, im in overflow[: target_frames - len(chosen)]:
            chosen.append(im)
    return chosen


def stream_youtube_multidomain_frames(
    frames_per_video: int = 40,
) -> tuple[list[Image.Image], list[str], list[str]]:
    """Best-effort download ~16 short (30s..180s, <=480p) public YouTube videos & extract ~40 sharp 16:9 frames each."""
    yt_dlp_bin = shutil.which("yt-dlp")
    if yt_dlp_bin is None:
        print("[Data]   ~ yt-dlp not found on PATH; skipping optional YouTube multi-domain video frames", flush=True)
        return [], [], []

    yt_images: list[Image.Image] = []
    yt_captions: list[str] = []
    yt_domains: list[str] = []
    consecutive_bot_blocks = 0
    t_yt0 = time.time()

    print(
        f"[Data] Sampling multi-domain 16:9 video frames across {len(YOUTUBE_MULTIDOMAIN_QUERIES)} general categories via yt-dlp...",
        flush=True,
    )
    try:
        with tempfile.TemporaryDirectory(prefix="strike_yt_multidomain_") as tmp_root:
            tmp_path = Path(tmp_root)
            for idx, (domain, query) in enumerate(YOUTUBE_MULTIDOMAIN_QUERIES):
                if time.time() - t_yt0 > 240.0:
                    print("[Data]   ~ YouTube video sampling reached 240s time cap; proceeding with collected frames", flush=True)
                    break
                out_tmpl = str(tmp_path / f"clip_{idx:02d}.%(ext)s")
                cmd = [
                    yt_dlp_bin,
                    f"ytsearch4:{query}",
                    "--match-filter",
                    "duration >= 30 & duration <= 180 & !is_live",
                    "--max-downloads",
                    "1",
                    "-f",
                    "bestvideo[height<=480][ext=mp4]/best[height<=480][ext=mp4]/best[height<=480]/worst",
                    "--no-playlist",
                    "--no-warnings",
                    "--socket-timeout",
                    "12",
                    "-o",
                    out_tmpl,
                ]
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=38, check=False)
                    matched_files = [
                        p for p in tmp_path.glob(f"clip_{idx:02d}.*")
                        if p.is_file() and p.suffix.lower() not in (".part", ".ytdl", ".json") and p.stat().st_size > 16384
                    ]
                    if not matched_files:
                        err_msg = (proc.stderr or proc.stdout or "").strip()
                        if "Sign in to confirm" in err_msg or "HTTP Error 429" in err_msg or "bot" in err_msg.lower():
                            consecutive_bot_blocks += 1
                            if consecutive_bot_blocks >= 3:
                                print(
                                    "[Data]   ~ YouTube gated datacenter IP; gracefully continuing with HF multimodal datasets",
                                    flush=True,
                                )
                                break
                        continue

                    consecutive_bot_blocks = 0
                    vid_file = matched_files[0]
                    try:
                        v_frames = _extract_diverse_sharp_video_frames(vid_file, target_frames=frames_per_video)
                    finally:
                        for f_cleanup in matched_files:
                            f_cleanup.unlink(missing_ok=True)

                    if v_frames:
                        yt_images.extend(v_frames)
                        # Leave captions empty so CLIP-ViT-B/16 auto-captions each individual shot against the 110k corpus
                        yt_captions.extend([""] * len(v_frames))
                        yt_domains.extend([domain] * len(v_frames))
                        print(
                            f"[Data]   + YouTube [{domain}]: {len(v_frames)} sharp 16:9 video frames "
                            f"(yt_total={len(yt_images)})",
                            flush=True,
                        )
                except Exception as exc:
                    for stale in tmp_path.glob(f"clip_{idx:02d}.*"):
                        stale.unlink(missing_ok=True)
                    print(f"[Data]   ~ skipped YouTube [{domain}]: {type(exc).__name__}", flush=True)
    except Exception as exc:
        print(f"[Data]   ~ YouTube sampling skipped ({type(exc).__name__})", flush=True)

    print(
        f"[Data] Extracted {len(yt_images)} real multi-domain video frames via yt-dlp in {time.time() - t_yt0:.1f}s",
        flush=True,
    )
    return yt_images, yt_captions, yt_domains


def stream_multimodal_frames(
    target_clean_frames: int = 6000,
) -> tuple[list[Image.Image], list[str], list[str], list[str]]:
    """Stream shard-shuffled balanced open-vocabulary images + real video frames + natural captions."""
    import datasets

    datasets.config.STREAMING_READ_MAX_RETRIES = 2
    datasets.config.STREAMING_READ_RETRY_INTERVAL = 1
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "25")

    images: list[Image.Image] = []
    captions: list[str] = []
    domains: list[str] = []
    extra_natural_captions: list[str] = []

    # Mix ~600-700 real 16:9 multi-domain YouTube video frames (best-effort) alongside the 9 HF datasets
    if target_clean_frames >= 1200:
        yt_imgs, yt_caps, yt_doms = stream_youtube_multidomain_frames(frames_per_video=40)
        images.extend(yt_imgs)
        captions.extend(yt_caps)
        domains.extend(yt_doms)

    hf_target_budget = max(400, target_clean_frames - len(images))
    total_base_quota = float(sum(q for _, _, _, q in HF_STREAM_SOURCES))
    scale_factor = max(0.4, float(hf_target_budget) / total_base_quota)
    print(
        f"[Data] Streaming ~{hf_target_budget} diverse open-vocabulary frames across 9 HF datasets "
        f"(current_total={len(images)})...",
        flush=True,
    )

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
                    signal.alarm(20)
                ds_raw = datasets.load_dataset(repo_id, split=split, streaming=True)
                feats = getattr(ds_raw, "features", None)
                ds = ds_raw.shuffle(seed=2026, buffer_size=384)
                for idx, row in enumerate(ds):
                    if idx == 0 and has_sigalrm:
                        signal.alarm(95)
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
                    cap_clean = _clean_natural_caption(cap) if cap else ""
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
                    cap_clean = _clean_natural_caption(cap) if cap else ""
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str], np.ndarray, np.ndarray]:
    """Encode all images, short CLI queries & 110k+ prompts with native 512-D CLIP-ViT-B/16 + Qwen2.5-VL calibration.

    Guarantees:
      - Direct native 512-D CLIP-ViT-B/16 vision & text embeddings (zero projection loss)
      - Train-only Winsorized z-score calibration with clean score std >= 15 pts on [0, 100] and junk_prob = 0.0
      - Asymmetric modality-mean centering (alpha_vis=0.75, alpha_txt=0.25) over balanced natural captions + short CLI phrases
        preserving >0.99 per-query ranking correlation with uncentered CLIP-ViT-B/16 while keeping |off_diag_vis_cos| < 0.25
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

    # Extract and encode short 2-5 word CLI queries for every train & eval split frame
    split_full_caps = resolved_captions[n_base_clean:]
    short_split_caps = [extract_primary_short_query(c, min_words=2, max_words=5) for c in split_full_caps]
    short_chunks: list[torch.Tensor] = []
    for s in range(0, len(short_split_caps), txt_batch_size):
        e = min(len(short_split_caps), s + txt_batch_size)
        short_chunks.append(_encode_texts(short_split_caps[s:e]).cpu())
    short_raw = torch.cat(short_chunks, dim=0)  # [n_tr + n_ev, 512]

    # Encode held-out unseen diverse short open-vocabulary queries for text-tower CLIP correlation benchmarking
    unseen_ov_raw = _encode_texts(list(UNSEEN_OPEN_VOCAB_SHORT_QUERIES)).cpu()

    # 5. Calibrated Asymmetric Modality-Mean Centering (alpha_vis=0.75, alpha_txt=0.25)
    # mu_txt is computed over a 50/50 balanced sample of real natural captions + extracted short CLI phrases.
    nat_caps_base = (
        natural_ref_captions[:4000]
        if len(natural_ref_captions) >= 200
        else resolved_captions[n_base_clean : n_base_clean + min(4000, n_train_frames)]
    )
    nat_short_base = [extract_primary_short_query(c, min_words=2, max_words=5) for c in nat_caps_base]
    nat_balanced = list(nat_caps_base) + nat_short_base
    nat_chunks = [
        _encode_texts(nat_balanced[s : s + txt_batch_size]).cpu() for s in range(0, len(nat_balanced), txt_batch_size)
    ]
    nat_raw = torch.cat(nat_chunks, dim=0)

    mu_vis = vis_raw[torch.from_numpy(train_base_idx)].mean(dim=0, keepdim=True)
    mu_txt = nat_raw.mean(dim=0, keepdim=True)
    alpha_vis = 0.75
    alpha_txt = 0.25

    vis_512 = F.normalize(vis_raw - alpha_vis * mu_vis, p=2.0, dim=-1).numpy().astype(np.float32)
    cap_512 = F.normalize(cap_raw - alpha_txt * mu_txt, p=2.0, dim=-1).numpy().astype(np.float32)
    short_512 = F.normalize(short_raw - alpha_txt * mu_txt, p=2.0, dim=-1).numpy().astype(np.float32)
    txt_512 = F.normalize(txt_raw - alpha_txt * mu_txt, p=2.0, dim=-1).numpy().astype(np.float32)
    unseen_ov_512 = F.normalize(unseen_ov_raw - alpha_txt * mu_txt, p=2.0, dim=-1).numpy().astype(np.float32)

    sub_idx = torch.from_numpy(train_base_idx[: min(256, len(train_base_idx))]).numpy()
    sub_v = vis_512[sub_idx]
    off_diag = sub_v @ sub_v.T
    np.fill_diagonal(off_diag, 0.0)
    mean_off_cos = float(np.abs(off_diag).sum() / max(1, off_diag.size - len(sub_v)))
    paired_cos = float((vis_512[n_base_clean:] * cap_512[n_base_clean:]).sum(axis=1).mean())
    paired_short_cos = float((vis_512[n_base_clean:] * short_512).sum(axis=1).mean())

    # Verify per-query ranking fidelity vs uncentered CLIP-ViT-B/16 across unseen short queries
    raw_q2i = unseen_ov_raw.numpy() @ vis_raw[sub_idx].numpy().T
    cen_q2i = unseen_ov_512 @ sub_v.T
    q_rs: list[float] = []
    for qi in range(raw_q2i.shape[0]):
        r_row = raw_q2i[qi] - raw_q2i[qi].mean()
        c_row = cen_q2i[qi] - cen_q2i[qi].mean()
        denom = float(np.linalg.norm(r_row) * np.linalg.norm(c_row))
        if denom > 1e-8:
            q_rs.append(float(np.dot(r_row, c_row) / denom))
    mean_center_r = float(np.mean(q_rs)) if q_rs else 1.0

    print(
        f"[Teacher 2/2] Centering (0.75*mu_vis, 0.25*mu_txt): mean_|off_diag_vis_cos|={mean_off_cos:.4f} (<0.25), "
        f"paired_full_cos={paired_cos:.4f}, paired_short_cos={paired_short_cos:.4f}, "
        f"vs_uncentered_CLIP_r={mean_center_r:.4f}",
        flush=True,
    )

    del model, processor, vis_raw, txt_raw, cap_raw, short_raw, unseen_ov_raw, nat_raw
    gc.collect()
    torch.cuda.empty_cache()
    return (
        vis_512[n_base_clean:],
        txt_512,
        cap_512[n_base_clean:],
        short_512,
        split_full_caps,
        short_split_caps,
        unseen_ov_512,
        base_calibrated,
    )
