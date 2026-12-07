"""Multilingual EN+JP (horizontal & vertical tategaki), human+anime face, chat/HUD, and shot/dead-air datasets."""

from __future__ import annotations

import math
import os
import re
import signal
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
import torch.nn.functional as F

# Fast public Parquet sources
FAST_HF_SOURCES: tuple[tuple[str, str, str, int], ...] = (
    ("jxie/coco_captions", "train", "photo", 1800),
    ("ethz/food101", "train", "nonhuman_food", 450),
    ("diffusers/pokemon-gpt4-captions", "train", "anime_char", 450),
    ("Mozilla/flickr30k-transformed-captions", "test", "portrait_street", 1200),
    ("huggan/wikiart", "train", "art_landscape", 550),
    ("timm/oxford-iiit-pet", "train", "nonhuman_pet", 450),
    ("lambdalabs/naruto-blip-captions", "train", "anime_scene", 450),
    ("huggan/anime-faces", "train", "anime_face_crop", 500),
)

_PERSON_WORDS = frozenset(
    {
        "person", "persons", "people", "human", "humans", "man", "men", "woman", "women",
        "girl", "girls", "boy", "boys", "child", "children", "kid", "kids", "baby", "babies",
        "adult", "adults", "teen", "teens", "face", "faces", "portrait", "selfie", "headshot",
        "crowd", "player", "players", "skater", "skaters", "skateboarder", "skier", "skiers",
        "snowboarder", "surfer", "surfers", "baseball", "tennis", "pitcher", "batter", "catcher",
        "umpire", "rider", "riders", "biker", "cyclist", "driver", "lady", "ladies", "gentleman",
        "worker", "workers", "police", "officer", "soldier", "chef", "cook", "waiter",
        "bride", "groom", "couple", "student", "students", "speaker", "singer", "character",
    }
)

_EN_WORDS_A = (
    "Silver", "Quiet", "Hidden", "Crimson", "Golden", "Frozen", "Distant", "Ancient",
    "Broken", "Bright", "Shadow", "Rapid", "Secret", "Gentle", "Final", "Upper",
    "Northern", "Midnight", "Harbor", "Station", "System", "Signal", "Memory", "Chapter",
    "Target", "Archive", "Balcony", "Rooftop", "Curtain", "Lantern", "Bridge", "Sunset",
)

_EN_WORDS_B = (
    "moon", "wind", "rain", "star", "path", "gate", "bell", "echo",
    "wave", "leaf", "bird", "fire", "snow", "dawn", "dusk", "cloud",
    "tower", "river", "clock", "train", "light", "voice", "dream", "stone",
    "cafe", "coast", "ridge", "field", "haven", "quest", "alert", "ready",
)

_EN_WORDS_C = (
    "now", "here", "soon", "fast", "left", "open", "lost", "safe",
    "01", "02", "03", "04", "07", "12", "24", "99",
    "east", "west", "high", "deep", "near", "back", "next", "done",
)

_JP_WORDS_A = (
    "満月", "星空", "夜風", "朝霧", "夕暮", "桜花", "春風", "秋雨",
    "駅前の", "屋根の", "静かな", "遠い", "青い", "白い", "紅い", "銀の",
    "秘密の", "約束の", "最後の", "最初の", "北側の", "海辺の", "森の", "街の",
    "第壱話", "第弐話", "第参話", "第四章", "第五章", "最終章", "現在地", "目標",
)

_JP_WORDS_B = (
    "記憶", "約束", "坂道", "改札", "教室", "珈琲", "時計", "踏切",
    "図書館", "展望台", "広場", "港町", "灯台", "列車", "手紙", "足音",
    "光る", "揺れる", "響く", "始まる", "開く", "待つ", "走る", "探す",
    "綺麗だ", "冷たい", "静かだ", "不思議", "注意", "完了", "準備", "確認",
)

_JP_TAILS_SHORT = (
    "ね", "よ", "か", "な", "へ", "で", "から", "まで",
    "01", "05", "12", "24", "！", "？", "…", "。",
)


def _boxes_overlap(
    cand: tuple[float, float, float, float],
    occupied: list[tuple[float, float, float, float]],
    pad: float = 6.0,
) -> bool:
    """Return True iff `cand` expanded by `pad` intersects any box in `occupied`."""
    cx0, cy0, cx1, cy1 = cand[0] - pad, cand[1] - pad, cand[2] + pad, cand[3] + pad
    for ox0, oy0, ox1, oy1 in occupied:
        if cx0 < ox1 and cx1 > ox0 and cy0 < oy1 and cy1 > oy0:
            return True
    return False


def compute_string_jl_sketch(text: str, dim: int = 128, vertical: bool = False) -> np.ndarray:
    """Deterministic 128-D L2-normalized coarse-zone character sketch."""
    s = "".join(text.split())
    if not s:
        s = "?"
    seq = s[::-1] if vertical else s
    acc = np.zeros(dim, dtype=np.float64)
    n = len(seq)
    idx_arr = np.arange(dim, dtype=np.uint64)

    def _rademacher(seed_val: int) -> np.ndarray:
        z = (idx_arr * np.uint64(0x9E3779B97F4A7C15) + np.uint64(seed_val & 0xFFFFFFFFFFFFFFFF)) & np.uint64(0xFFFFFFFFFFFFFFFF)
        z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
        z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
        z = z ^ (z >> np.uint64(31))
        return np.where((z & np.uint64(1)) == 0, 1.0, -1.0)

    for i, ch in enumerate(seq):
        code = ord(ch)
        pos = 2.0 * (float(i) / float(max(1, n - 1))) if n > 1 else 0.0
        b0 = min(2, int(math.floor(pos)))
        b1 = min(2, b0 + 1)
        frac = pos - float(b0)
        acc += (1.0 - frac) * _rademacher(code * 1315423911 + b0 * 2654435761 + 17)
        if frac > 1e-6:
            acc += frac * _rademacher(code * 1315423911 + b1 * 2654435761 + 17)
        acc += 0.75 * _rademacher(code * 2246822519 + 97)

    acc -= acc.mean()
    norm = float(np.linalg.norm(acc))
    if norm < 1e-8:
        acc[0] = 1.0
        norm = 1.0
    return (acc / norm).astype(np.float32)


def build_disjoint_string_banks() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return strictly non-colliding, short (zero-truncation) disjoint (train_strings, eval_strings)."""
    rng = np.random.default_rng(202609)
    seen: set[str] = set()
    en_all: list[tuple[str, str]] = []
    jp_all: list[tuple[str, str]] = []

    for a in _EN_WORDS_A:
        a_c = a.strip()
        for b in _EN_WORDS_B:
            c = _EN_WORDS_C[int(rng.integers(0, len(_EN_WORDS_C)))]
            cand = f"{a_c} {b} {c}"[:22].strip()
            key = "".join(cand.split()).lower()
            if len(cand) >= 6 and key not in seen:
                seen.add(key)
                en_all.append((cand, "en"))

    for a in _JP_WORDS_A:
        for b in _JP_WORDS_B:
            t = _JP_TAILS_SHORT[int(rng.integers(0, len(_JP_TAILS_SHORT)))]
            cand = f"{a}{b}{t}"[:10]
            key = "".join(cand.split())
            if len(cand) >= 4 and key not in seen:
                seen.add(key)
                jp_all.append((cand, "ja"))

    for _ in range(2600):
        w1 = _EN_WORDS_A[int(rng.integers(0, len(_EN_WORDS_A)))].strip()
        w2 = _EN_WORDS_B[int(rng.integers(0, len(_EN_WORDS_B)))]
        w3 = _EN_WORDS_C[int(rng.integers(0, len(_EN_WORDS_C)))]
        cand = f"{w3} {w1} {w2}"[:22].strip()
        key = "".join(cand.split()).lower()
        if key not in seen:
            seen.add(key)
            en_all.append((cand, "en"))

    for _ in range(2600):
        j1 = _JP_WORDS_B[int(rng.integers(0, len(_JP_WORDS_B)))]
        j2 = _JP_WORDS_A[int(rng.integers(0, len(_JP_WORDS_A)))]
        jt = _JP_TAILS_SHORT[int(rng.integers(0, len(_JP_TAILS_SHORT)))]
        cand = f"「{j1}{j2[:3]}」{jt}"[:10]
        key = "".join(cand.split())
        if key not in seen:
            seen.add(key)
            jp_all.append((cand, "ja"))

    en_perm = rng.permutation(len(en_all))
    jp_perm = rng.permutation(len(jp_all))
    n_en_eval = 160
    n_jp_eval = 160

    eval_bank: list[tuple[str, str]] = []
    for i in range(n_en_eval):
        eval_bank.append(en_all[int(en_perm[i])])
    for i in range(n_jp_eval):
        eval_bank.append(jp_all[int(jp_perm[i])])

    train_bank: list[tuple[str, str]] = []
    rem_en = [en_all[int(i)] for i in en_perm[n_en_eval:]]
    rem_jp = [jp_all[int(i)] for i in jp_perm[n_jp_eval:]]
    n_pairs = min(len(rem_en), len(rem_jp), 1920)
    for i in range(n_pairs):
        train_bank.append(rem_en[i])
    for i in range(n_pairs):
        train_bank.append(rem_jp[i])
    return train_bank, eval_bank


def discover_fonts() -> dict[str, list[str]]:
    """Discover installed CJK and Latin TrueType/OpenType font files."""
    cjk: list[str] = []
    latin: list[str] = []
    search_roots = ["/usr/share/fonts", "/usr/local/share/fonts"]
    windir = os.environ.get("WINDIR", "")
    if windir:
        search_roots.append(os.path.join(windir, "Fonts"))
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in filenames:
                low = fn.lower()
                if not low.endswith((".ttc", ".ttf", ".otf")):
                    continue
                full = os.path.join(dirpath, fn)
                if any(k in low for k in ("notosanscjk", "notoserifcjk", "msgothic", "yugoth", "meiryo", "droidsansfallback")):
                    cjk.append(full)
                elif any(k in low for k in ("dejavu", "liberation", "arial", "segoe", "calibri", "freesans")):
                    latin.append(full)
    if not latin and cjk:
        latin = list(cjk)
    return {"cjk": sorted(set(cjk)), "latin": sorted(set(latin))}


class BilingualTextRenderer:
    """Renders horizontal EN/JP and vertical tategaki JP text with exact core/full bounding boxes."""

    def __init__(self) -> None:
        paths = discover_fonts()
        self.cjk_paths = paths["cjk"]
        self.latin_paths = paths["latin"] if paths["latin"] else paths["cjk"]
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

    def get_font(
        self,
        lang: str,
        size: int,
        rng: np.random.Generator | None = None,
        canonical: bool = False,
    ) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        pool = self.cjk_paths if lang == "ja" and self.cjk_paths else self.latin_paths
        if not pool:
            return ImageFont.load_default()
        path = pool[0] if (canonical or rng is None) else pool[int(rng.integers(0, len(pool)))]
        key = (path, size)
        if key not in self._cache:
            try:
                self._cache[key] = ImageFont.truetype(path, size=size, index=0)
            except Exception:
                self._cache[key] = ImageFont.load_default()
        return self._cache[key]

    def draw_horizontal_block(
        self,
        canvas: Image.Image,
        lines: list[tuple[str, str]],
        x: int,
        y: int,
        font_size: int,
        rng: np.random.Generator,
        with_vn_box: bool = False,
        style_seed: dict[str, Any] | None = None,
        occupied_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> tuple[list[tuple[float, float, float, float]], tuple[float, float, float, float] | None]:
        """Draw 1..3 horizontal lines; returns list of per-line tight ink boxes [x0,y0,x1,y1] and optional box."""
        w_img, h_img = canvas.size
        lang0 = lines[0][1]
        font = (
            style_seed["font"]
            if style_seed and "font" in style_seed
            else self.get_font(lang0, font_size, rng)
        )
        fill = (
            style_seed["fill"]
            if style_seed and "fill" in style_seed
            else random_bright_text_color(rng)
        )
        stroke_fill = (
            style_seed["stroke_fill"]
            if style_seed and "stroke_fill" in style_seed
            else (int(rng.integers(0, 35)), int(rng.integers(0, 35)), int(rng.integers(0, 45)), 255)
        )
        stroke_w = int(style_seed["stroke_w"]) if style_seed and "stroke_w" in style_seed else int(rng.integers(1, 3))
        line_gap = int(style_seed["line_gap"]) if style_seed and "line_gap" in style_seed else max(3, int(font_size * float(rng.uniform(0.18, 0.34))))

        dummy = ImageDraw.Draw(canvas)
        measured: list[tuple[str, tuple[int, int, int, int], int, int]] = []
        max_w = 0
        total_h = 0
        for txt, _ in lines:
            bb = dummy.textbbox((0, 0), txt, font=font, stroke_width=stroke_w)
            lw = max(4, bb[2] - bb[0])
            lh = max(6, bb[3] - bb[1])
            measured.append((txt, bb, lw, lh))
            max_w = max(max_w, lw)
            total_h += lh
        total_h += line_gap * max(0, len(measured) - 1)

        pad_x = int(font_size * 0.6) if with_vn_box else 3
        pad_y = int(font_size * 0.45) if with_vn_box else 3
        max_valid_x = max(7, w_img - max_w - 8)
        max_valid_y = max(7, h_img - total_h - 8)
        x = int(np.clip(x, 6, max_valid_x))
        y = int(np.clip(y, 6, max_valid_y))

        if occupied_boxes is not None:
            placed = False
            for attempt in range(20):
                cx = x if attempt == 0 else int(rng.integers(6, max_valid_x + 1))
                cy = y if attempt == 0 else int(rng.integers(6, max_valid_y + 1))
                cand = (
                    float(max(0, cx - pad_x)),
                    float(max(0, cy - pad_y)),
                    float(min(w_img, cx + max_w + pad_x)),
                    float(min(h_img, cy + total_h + pad_y)),
                )
                if not _boxes_overlap(cand, occupied_boxes, pad=5.0):
                    x, y = cx, cy
                    occupied_boxes.append(cand)
                    placed = True
                    break
            if not placed:
                return [], None

        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        vn_rect = None
        if with_vn_box:
            bx0 = max(0, x - pad_x)
            by0 = max(0, y - pad_y)
            bx1 = min(w_img, x + max_w + pad_x)
            by1 = min(h_img, y + total_h + pad_y)
            alpha = int(style_seed["box_alpha"]) if style_seed and "box_alpha" in style_seed else int(rng.integers(135, 215))
            bg_col = style_seed["box_rgb"] if style_seed and "box_rgb" in style_seed else (16, 20, 32)
            odraw.rounded_rectangle([bx0, by0, bx1, by1], radius=6, fill=(*bg_col, alpha), outline=(210, 220, 245, alpha), width=1)
            vn_rect = (float(bx0), float(by0), float(bx1), float(by1))

        line_boxes: list[tuple[float, float, float, float]] = []
        cur_y = y
        for txt, bb, lw, lh in measured:
            draw_x = x - bb[0]
            draw_y = cur_y - bb[1]
            odraw.text((draw_x, draw_y), txt, font=font, fill=fill, stroke_width=stroke_w, stroke_fill=stroke_fill)
            tb = odraw.textbbox((draw_x, draw_y), txt, font=font, stroke_width=stroke_w)
            x0 = float(np.clip(tb[0], 0, w_img - 1))
            y0 = float(np.clip(tb[1], 0, h_img - 1))
            x1 = float(np.clip(tb[2], x0 + 2.0, w_img))
            y1 = float(np.clip(tb[3], y0 + 2.0, h_img))
            line_boxes.append((x0, y0, x1, y1))
            cur_y += lh + line_gap

        comp_rgba = Image.alpha_composite(canvas.convert("RGBA"), overlay)
        canvas.paste(comp_rgba if canvas.mode == "RGBA" else comp_rgba.convert("RGB"))
        return line_boxes, vn_rect

    def draw_vertical_tategaki(
        self,
        canvas: Image.Image,
        columns: list[str],
        x_right: int,
        y_top: int,
        font_size: int,
        rng: np.random.Generator,
        with_bubble: bool = False,
        style_seed: dict[str, Any] | None = None,
        occupied_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> list[tuple[float, float, float, float]]:
        """Draw 1..3 vertical Japanese columns (top-to-bottom, right-to-left) and return per-column boxes."""
        w_img, h_img = canvas.size
        font = (
            style_seed["font"]
            if style_seed and "font" in style_seed
            else self.get_font("ja", font_size, rng)
        )
        stroke_w = int(style_seed["stroke_w"]) if style_seed and "stroke_w" in style_seed else int(rng.integers(1, 3))
        fill = (
            style_seed["fill"]
            if style_seed and "fill" in style_seed
            else ((25, 25, 30, 255) if with_bubble else random_bright_text_color(rng))
        )
        stroke_fill = (
            style_seed["stroke_fill"]
            if style_seed and "stroke_fill" in style_seed
            else ((255, 255, 255, 255) if with_bubble else (15, 15, 22, 255))
        )

        char_step = max(8, int(font_size * 1.04))
        col_gap = max(6, int(font_size * 0.42))
        max_chars = max(len(c) for c in columns)
        total_h = max_chars * char_step + 4
        total_w = len(columns) * font_size + max(0, len(columns) - 1) * col_gap + 6

        pad = int(font_size * 0.45) if with_bubble else 3
        max_valid_xl = max(7, w_img - total_w - 6)
        max_valid_yt = max(7, h_img - total_h - 6)
        x_left = int(np.clip(x_right - total_w, 6, max_valid_xl))
        y_top = int(np.clip(y_top, 6, max_valid_yt))

        if occupied_boxes is not None:
            placed = False
            for attempt in range(20):
                cxl = x_left if attempt == 0 else int(rng.integers(6, max_valid_xl + 1))
                cyt = y_top if attempt == 0 else int(rng.integers(6, max_valid_yt + 1))
                cand = (
                    float(max(0, cxl - pad)),
                    float(max(0, cyt - pad)),
                    float(min(w_img, cxl + total_w + pad)),
                    float(min(h_img, cyt + total_h + pad)),
                )
                if not _boxes_overlap(cand, occupied_boxes, pad=5.0):
                    x_left, y_top = cxl, cyt
                    occupied_boxes.append(cand)
                    placed = True
                    break
            if not placed:
                return []

        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        if with_bubble:
            bx0 = max(0, x_left - pad)
            by0 = max(0, y_top - pad)
            bx1 = min(w_img, x_left + total_w + pad)
            by1 = min(h_img, y_top + total_h + pad)
            odraw.rounded_rectangle([bx0, by0, bx1, by1], radius=12, fill=(248, 248, 245, 232), outline=(30, 30, 35, 245), width=2)

        col_boxes: list[tuple[float, float, float, float]] = []
        for c_idx, col_txt in enumerate(columns):
            cx_col = x_left + total_w - (c_idx + 1) * font_size - c_idx * col_gap
            cy = y_top
            min_x, min_y = float(w_img), float(h_img)
            max_x, max_y = 0.0, 0.0
            for ch in col_txt:
                disp_ch = "｜" if ch in ("ー", "—", "-") else ch
                bb = odraw.textbbox((0, 0), disp_ch, font=font, stroke_width=stroke_w)
                cw = bb[2] - bb[0]
                dx = cx_col + (font_size - cw) // 2 - bb[0]
                dy = cy - bb[1]
                odraw.text((dx, dy), disp_ch, font=font, fill=fill, stroke_width=stroke_w, stroke_fill=stroke_fill)
                tb = odraw.textbbox((dx, dy), disp_ch, font=font, stroke_width=stroke_w)
                min_x = min(min_x, float(tb[0]))
                min_y = min(min_y, float(tb[1]))
                max_x = max(max_x, float(tb[2]))
                max_y = max(max_y, float(tb[3]))
                cy += char_step
            if max_x > min_x and max_y > min_y:
                col_boxes.append(
                    (
                        float(np.clip(min_x, 0, w_img - 1)),
                        float(np.clip(min_y, 0, h_img - 1)),
                        float(np.clip(max_x, 1, w_img)),
                        float(np.clip(max_y, 1, h_img)),
                    )
                )

        comp_rgba = Image.alpha_composite(canvas.convert("RGBA"), overlay)
        canvas.paste(comp_rgba if canvas.mode == "RGBA" else comp_rgba.convert("RGB"))
        return col_boxes


def random_bright_text_color(rng: np.random.Generator) -> tuple[int, int, int, int]:
    palettes = (
        (252, 252, 252, 255),
        (255, 238, 120, 255),
        (175, 240, 255, 255),
        (255, 210, 225, 255),
        (220, 255, 195, 255),
    )
    return palettes[int(rng.integers(0, len(palettes)))]


def synthesize_hard_negative_texture(rng: np.random.Generator, kind: int, width: int = 640, height: int = 384) -> Image.Image:
    """Synthesize hard-negative non-text textures: 0=foliage, 1=brick, 2=fence, 3=stripes, 4=starfield."""
    k = kind % 5
    if k == 0:
        base = np.zeros((height, width, 3), dtype=np.uint8)
        base[:, :, 0] = rng.integers(18, 55)
        base[:, :, 1] = rng.integers(55, 115)
        base[:, :, 2] = rng.integers(15, 48)
        im = Image.fromarray(base)
        dr = ImageDraw.Draw(im)
        for _ in range(420):
            x0 = int(rng.integers(-20, width))
            y0 = int(rng.integers(-20, height))
            w = int(rng.integers(8, 34))
            h = int(rng.integers(5, 22))
            col = (int(rng.integers(25, 130)), int(rng.integers(80, 205)), int(rng.integers(18, 90)))
            dr.ellipse([x0, y0, x0 + w, y0 + h], fill=col)
        for _ in range(45):
            x0 = int(rng.integers(0, width))
            y0 = int(rng.integers(0, height))
            dr.line([x0, y0, x0 + int(rng.integers(-35, 35)), y0 + int(rng.integers(15, 60))], fill=(58, 42, 26), width=2)
        return im

    if k == 1:
        mortar = (int(rng.integers(165, 215)), int(rng.integers(160, 208)), int(rng.integers(150, 200)))
        im = Image.new("RGB", (width, height), mortar)
        dr = ImageDraw.Draw(im)
        bh = int(rng.integers(14, 28))
        bw = int(rng.integers(36, 68))
        gap = int(rng.integers(2, 4))
        base_r = int(rng.integers(115, 185))
        base_g = int(rng.integers(52, 105))
        base_b = int(rng.integers(42, 88))
        row_idx = 0
        for y in range(0, height, bh + gap):
            offset = (bw // 2) if (row_idx % 2 == 1) else 0
            for x in range(-offset, width, bw + gap):
                col = (
                    int(np.clip(base_r + rng.integers(-28, 29), 30, 235)),
                    int(np.clip(base_g + rng.integers(-20, 21), 20, 210)),
                    int(np.clip(base_b + rng.integers(-18, 19), 20, 200)),
                )
                dr.rectangle([x, y, x + bw, y + bh], fill=col)
            row_idx += 1
        arr = np.asarray(im, dtype=np.int16) + rng.integers(-10, 11, size=(height, width, 3), dtype=np.int16)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    if k == 2:
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        split_y = int(height * rng.uniform(0.42, 0.65))
        arr[:split_y] = (int(rng.integers(110, 175)), int(rng.integers(155, 215)), int(rng.integers(210, 250)))
        arr[split_y:] = (int(rng.integers(45, 90)), int(rng.integers(95, 155)), int(rng.integers(38, 78)))
        im = Image.fromarray(arr)
        dr = ImageDraw.Draw(im)
        if rng.random() < 0.5:
            step = int(rng.integers(16, 32))
            pw = max(6, step // 2)
            col = (int(rng.integers(170, 235)), int(rng.integers(160, 225)), int(rng.integers(140, 210)))
            dr.rectangle([0, int(height * 0.38), width, int(height * 0.43)], fill=col)
            dr.rectangle([0, int(height * 0.78), width, int(height * 0.83)], fill=col)
            for x in range(4, width, step):
                dr.rectangle([x, int(height * 0.25), x + pw, height], fill=col, outline=(90, 85, 80))
        else:
            step = int(rng.integers(18, 30))
            wire = (int(rng.integers(150, 210)), int(rng.integers(155, 215)), int(rng.integers(160, 220)))
            for x in range(-height, width + height, step):
                dr.line([x, 0, x + height, height], fill=wire, width=2)
                dr.line([x + height, 0, x, height], fill=wire, width=2)
        return im

    if k == 3:
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        angle = float(rng.choice([0.0, math.pi * 0.5, float(rng.uniform(-0.35, 0.35))]))
        freq = float(rng.uniform(0.18, 0.52))
        wave = np.sin((xx * math.cos(angle) + yy * math.sin(angle)) * freq + 2.5 * np.sin(yy * 0.03))
        stripe = (wave > 0.0).astype(np.float32)[..., None]
        c1 = rng.uniform(15, 75, size=(1, 1, 3)).astype(np.float32)
        c2 = rng.uniform(175, 245, size=(1, 1, 3)).astype(np.float32)
        shade = (0.82 + 0.18 * np.cos(xx * 0.025))[..., None].astype(np.float32)
        rgb = np.clip((stripe * c2 + (1.0 - stripe) * c1) * shade, 0, 255).astype(np.uint8)
        return Image.fromarray(rgb)

    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    bg = np.zeros((height, width, 3), dtype=np.float32)
    bg[:, :, 0] = 8.0 + 18.0 * yy
    bg[:, :, 1] = 12.0 + 26.0 * yy
    bg[:, :, 2] = 28.0 + 52.0 * yy
    im = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for _ in range(320):
        sx = int(rng.integers(0, width))
        sy = int(rng.integers(0, height))
        r = 1 if rng.random() < 0.85 else 2
        b = int(rng.integers(175, 255))
        dr.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(b, b, min(255, b + 15)))
    return im


def synthesize_stylized_anime_face(rng: np.random.Generator, size: int = 128) -> Image.Image:
    """Synthesize a crisp RGBA 2D anime/visual-novel face portrait for multi-scale compositing."""
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)

    hair_palettes = (
        (45, 38, 58), (235, 130, 165), (70, 120, 215), (235, 200, 105),
        (145, 75, 65), (185, 185, 210), (65, 165, 140), (160, 95, 205),
    )
    eye_palettes = (
        (55, 125, 230), (210, 65, 95), (65, 175, 110), (195, 140, 45), (145, 80, 210),
    )
    skin = (int(rng.integers(242, 255)), int(rng.integers(215, 234)), int(rng.integers(198, 218)), 255)
    hair = (*hair_palettes[int(rng.integers(0, len(hair_palettes)))], 255)
    iris = (*eye_palettes[int(rng.integers(0, len(eye_palettes)))], 255)
    outline = (32, 24, 30, 255)

    # Full hair crown & side locks filling [0.04..0.96] cleanly
    dr.rounded_rectangle([int(size * 0.06), int(size * 0.04), int(size * 0.94), int(size * 0.96)], radius=int(size * 0.24), fill=hair)
    dr.polygon(
        [
            (int(size * 0.14), int(size * 0.30)),
            (int(size * 0.18), int(size * 0.74)),
            (int(size * 0.50), int(size * 0.95)),
            (int(size * 0.82), int(size * 0.74)),
            (int(size * 0.86), int(size * 0.30)),
        ],
        fill=skin,
    )
    dr.ellipse([int(size * 0.14), int(size * 0.12), int(size * 0.86), int(size * 0.82)], fill=skin)

    ew = int(size * rng.uniform(0.13, 0.16))
    eh = int(size * rng.uniform(0.14, 0.19))
    ey = int(size * 0.48)
    for ex in (int(size * 0.35), int(size * 0.65)):
        dr.ellipse([ex - ew // 2, ey - eh // 2, ex + ew // 2, ey + eh // 2], fill=(250, 250, 252, 255))
        iw = int(ew * 0.72)
        ih = int(eh * 0.82)
        dr.ellipse([ex - iw // 2, ey - ih // 2 + 1, ex + iw // 2, ey + ih // 2], fill=iris)
        pw = max(2, iw // 2)
        dr.ellipse([ex - pw // 2, ey - pw // 2 + 1, ex + pw // 2, ey + pw // 2 + 1], fill=(22, 20, 32, 255))
        hl = max(2, iw // 4)
        dr.ellipse([ex - iw // 3, ey - ih // 3, ex - iw // 3 + hl, ey - ih // 3 + hl], fill=(255, 255, 255, 255))
        dr.arc([ex - ew // 2 - 1, ey - eh // 2 - 2, ex + ew // 2 + 1, ey + eh // 2], start=190, end=350, fill=outline, width=max(2, size // 42))

    dr.line([int(size * 0.49), int(size * 0.63), int(size * 0.51), int(size * 0.66)], fill=(175, 130, 120, 255), width=1)
    dr.arc([int(size * 0.44), int(size * 0.72), int(size * 0.56), int(size * 0.79)], start=10, end=170, fill=(195, 95, 105, 255), width=max(1, size // 56))

    dr.pieslice([int(size * 0.14), int(size * 0.04), int(size * 0.86), int(size * 0.62)], start=180, end=360, fill=hair)
    for bx in np.linspace(size * 0.22, size * 0.74, 5):
        bxi = int(bx)
        dr.polygon(
            [(bxi - int(size * 0.07), int(size * 0.28)), (bxi + int(size * 0.07), int(size * 0.28)), (bxi, int(size * rng.uniform(0.40, 0.50)))],
            fill=hair,
        )
    return im


def _pick_non_overlapping_rect(
    w_img: int,
    h_img: int,
    pw: int,
    ph: int,
    candidates: list[tuple[int, int]],
    occupied_boxes: list[tuple[float, float, float, float]] | None,
) -> tuple[int, int] | None:
    for px0, py0 in candidates:
        cx0 = int(np.clip(px0, 4, max(5, w_img - pw - 4)))
        cy0 = int(np.clip(py0, 4, max(5, h_img - ph - 4)))
        rect = (float(cx0), float(cy0), float(cx0 + pw), float(cy0 + ph))
        if occupied_boxes is None or not _boxes_overlap(rect, occupied_boxes, pad=6.0):
            if occupied_boxes is not None:
                occupied_boxes.append(rect)
            return cx0, cy0
    return None


def render_chat_or_hud_panel(
    canvas: Image.Image,
    renderer: BilingualTextRenderer,
    string_pool: list[tuple[str, str]],
    rng: np.random.Generator,
    occupied_boxes: list[tuple[float, float, float, float]] | None = None,
) -> tuple[list[tuple[float, float, float, float]], list[tuple[float, float, float, float]]]:
    """Render stream chat, Discord overlay, or RPG/FPS HUD panel without occluding prior objects."""
    w_img, h_img = canvas.size
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    hud_boxes: list[tuple[float, float, float, float]] = []
    text_boxes: list[tuple[float, float, float, float]] = []

    mode = int(rng.integers(0, 3))
    if mode == 0:
        pw = int(rng.integers(180, 255))
        n_rows = int(rng.integers(4, 7))
        fsize = int(rng.integers(14, 17))
        ph = n_rows * (fsize + 6) + 16
        cands = [
            (
                int(rng.choice([int(rng.integers(8, 28)), int(rng.integers(w_img - pw - 28, w_img - pw - 8))])),
                int(rng.integers(12, max(16, h_img - ph - 12))),
            )
            for _ in range(20)
        ]
        slot = _pick_non_overlapping_rect(w_img, h_img, pw, ph, cands, occupied_boxes)
        if slot is None:
            return [], []
        px0, py0 = slot
        px1, py1 = px0 + pw, py0 + ph
        alpha = int(rng.integers(145, 215))
        odraw.rounded_rectangle([px0, py0, px1, py1], radius=6, fill=(14, 16, 24, alpha), outline=(80, 95, 120, alpha), width=1)
        hud_boxes.append((float(px0), float(py0), float(px1), float(py1)))

        comp = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
        canvas.paste(comp)

        cur_y = py0 + 8
        for _ in range(n_rows):
            raw_txt, lang = string_pool[int(rng.integers(0, len(string_pool)))]
            msg = f"user{int(rng.integers(10, 99))}: {raw_txt[:14]}"
            font = renderer.get_font(lang, fsize, rng)
            lboxes, _ = renderer.draw_horizontal_block(
                canvas,
                [(msg, lang)],
                px0 + 7,
                cur_y,
                fsize,
                rng,
                with_vn_box=False,
                style_seed={
                    "font": font,
                    "fill": random_bright_text_color(rng),
                    "stroke_fill": (8, 8, 12, 255),
                    "stroke_w": 1,
                },
            )
            text_boxes.extend(lboxes)
            cur_y += fsize + 6
        return hud_boxes, text_boxes

    if mode == 1:
        n_users = int(rng.integers(2, 5))
        pw = int(rng.integers(130, 185))
        row_h = 24
        ph = n_users * (row_h + 4) + 8
        cands = [
            (int(rng.choice([10, w_img - pw - 10])), int(rng.integers(10, max(14, h_img - ph - 10))))
            for _ in range(20)
        ]
        slot = _pick_non_overlapping_rect(w_img, h_img, pw, ph, cands, occupied_boxes)
        if slot is None:
            return [], []
        px0, py0 = slot
        odraw.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=8, fill=(24, 26, 31, 195))
        for u in range(n_users):
            uy = py0 + 5 + u * (row_h + 4)
            ring = (67, 181, 129, 255) if u == 0 else (95, 102, 115, 220)
            odraw.ellipse([px0 + 6, uy + 2, px0 + 24, uy + 20], fill=(72, 85, 140, 255), outline=ring, width=2)
        hud_boxes.append((float(px0), float(py0), float(px0 + pw), float(py0 + ph)))
        comp = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
        canvas.paste(comp)

        for u in range(n_users):
            uy = py0 + 7 + u * (row_h + 4)
            uname = f"Player_{int(rng.integers(100, 999))}"
            lboxes, _ = renderer.draw_horizontal_block(
                canvas,
                [(uname, "en")],
                px0 + 30,
                uy,
                12,
                rng,
                with_vn_box=False,
                style_seed={"fill": (235, 238, 242, 255), "stroke_fill": (15, 16, 20, 255), "stroke_w": 1},
            )
            text_boxes.extend(lboxes)
        return hud_boxes, text_boxes

    pw = int(rng.integers(170, 240))
    ph = int(rng.integers(46, 68))
    cands = [
        (int(rng.choice([12, w_img - pw - 12])), int(rng.choice([12, h_img - ph - 12])))
        for _ in range(10)
    ] + [
        (int(rng.integers(10, w_img - pw - 10)), int(rng.choice([10, h_img - ph - 10])))
        for _ in range(12)
    ]
    slot = _pick_non_overlapping_rect(w_img, h_img, pw, ph, cands, occupied_boxes)
    if slot is None:
        return [], []
    px0, py0 = slot
    odraw.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=5, fill=(18, 22, 30, 205), outline=(140, 160, 190, 215), width=1)
    hp_w = int((pw - 20) * float(rng.uniform(0.35, 0.95)))
    mp_w = int((pw - 20) * float(rng.uniform(0.25, 0.90)))
    odraw.rectangle([px0 + 10, py0 + ph - 24, px0 + pw - 10, py0 + ph - 16], fill=(55, 25, 28, 230))
    odraw.rectangle([px0 + 10, py0 + ph - 24, px0 + 10 + hp_w, py0 + ph - 16], fill=(230, 68, 72, 245))
    odraw.rectangle([px0 + 10, py0 + ph - 13, px0 + pw - 10, py0 + ph - 6], fill=(22, 35, 62, 230))
    odraw.rectangle([px0 + 10, py0 + ph - 13, px0 + 10 + mp_w, py0 + ph - 6], fill=(68, 155, 245, 245))
    hud_boxes.append((float(px0), float(py0), float(px0 + pw), float(py0 + ph)))
    comp = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
    canvas.paste(comp)

    lbl = f"HP {int(rng.integers(400, 2400))} / 2400" if rng.random() < 0.5 else f"体力 {int(rng.integers(400, 2400))}"
    lang = "ja" if "体" in lbl else "en"
    lboxes, _ = renderer.draw_horizontal_block(
        canvas,
        [(lbl, lang)],
        px0 + 10,
        py0 + 6,
        13,
        rng,
        with_vn_box=False,
        style_seed={"fill": (245, 248, 252, 255), "stroke_fill": (10, 12, 18, 255), "stroke_w": 1},
    )
    text_boxes.extend(lboxes)
    return hud_boxes, text_boxes


def stream_real_image_pools(yunet_path: str | None = None) -> dict[str, Any]:
    """Stream HF real images, detect human faces via OpenCV YuNet, and split disjoint Train/Eval pools."""
    import cv2
    import datasets

    datasets.config.STREAMING_READ_MAX_RETRIES = 1
    datasets.config.STREAMING_READ_RETRY_INTERVAL = 1

    class _ShardTimeout(BaseException):
        pass

    has_sigalrm = hasattr(signal, "SIGALRM")
    prev_handler = None
    if has_sigalrm:
        def _handler(signum: int, frame: Any) -> None:
            raise _ShardTimeout("HF stream timeout")
        prev_handler = signal.signal(signal.SIGALRM, _handler)

    raw_items: list[tuple[Image.Image, str, str]] = []
    anime_face_crops: list[Image.Image] = []

    try:
        for repo_id, split, domain, quota in FAST_HF_SOURCES:
            t0 = time.time()
            got = 0
            try:
                if has_sigalrm:
                    signal.alarm(15)
                ds = datasets.load_dataset(repo_id, split=split, streaming=True).shuffle(seed=202611, buffer_size=256)
                for idx, row in enumerate(ds):
                    if idx == 0 and has_sigalrm:
                        signal.alarm(50)
                    if idx > quota * 4:
                        break
                    img_obj = None
                    for k in ("image", "jpg", "png", "img"):
                        if k in row and row[k] is not None:
                            v = row[k]
                            if isinstance(v, Image.Image):
                                img_obj = v.convert("RGB")
                            break
                    if img_obj is None:
                        continue
                    w, h = img_obj.size
                    if w < 64 or h < 64:
                        continue
                    if domain == "anime_face_crop":
                        anime_face_crops.append(img_obj.resize((128, 128), Image.Resampling.BILINEAR))
                        got += 1
                    else:
                        if max(w, h) > 640:
                            sc = 640.0 / float(max(w, h))
                            img_obj = img_obj.resize((max(64, int(w * sc)), max(64, int(h * sc))), Image.Resampling.BILINEAR)
                        cap = ""
                        for ck in ("caption", "text", "captions"):
                            if ck in row and row[ck]:
                                cv = row[ck]
                                cap = str(cv[0] if isinstance(cv, list) else cv)
                                break
                        raw_items.append((img_obj, domain, cap.lower()))
                        got += 1
                    if got >= quota:
                        break
                if has_sigalrm:
                    signal.alarm(0)
                print(f"[Pool]   + {repo_id} [{domain}]: {got} images in {time.time() - t0:.1f}s", flush=True)
            except (Exception, _ShardTimeout) as exc:
                if has_sigalrm:
                    signal.alarm(0)
                print(f"[Pool]   ~ skipped {repo_id}: {type(exc).__name__}: {str(exc)[:70]}", flush=True)
    finally:
        if has_sigalrm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, prev_handler)

    detector = None
    if yunet_path and os.path.isfile(yunet_path):
        detector = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), 0.25, 0.3, 50)

    rng = np.random.default_rng(202612)
    perm = rng.permutation(len(raw_items))
    n_eval = max(200, len(raw_items) // 6)
    eval_set = set(int(i) for i in perm[:n_eval])

    pools: dict[str, Any] = {
        "train_clean_bg": [],
        "eval_clean_bg": [],
        "train_all_scenes": [],
        "eval_all_scenes": [],
        "train_insitu_faces": [],
        "eval_insitu_faces": [],
        "train_face_crops": [],
        "eval_face_crops": [],
    }

    for idx, (im, domain, cap) in enumerate(raw_items):
        is_eval = idx in eval_set
        prefix = "eval" if is_eval else "train"
        pools[f"{prefix}_all_scenes"].append(im)

        boxes_hi: list[tuple[float, float, float, float]] = []
        any_low_face = False
        any_unlabeled_face = False
        if detector is not None:
            bgr = np.asarray(im, dtype=np.uint8)[:, :, ::-1].copy()
            h_im, w_im = bgr.shape[:2]
            detector.setInputSize((w_im, h_im))
            _, faces = detector.detect(bgr)
            if faces is not None:
                for f in faces:
                    score = float(f[-1])
                    fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                    if score >= 0.25:
                        any_low_face = True
                    if score >= 0.86 and fw >= 28.0 and fh >= 28.0:
                        x0 = max(0.0, fx)
                        y0 = max(0.0, fy)
                        x1 = min(float(w_im), fx + fw)
                        y1 = min(float(h_im), fy + fh)
                        boxes_hi.append((x0, y0, x1, y1))
                        if fw >= 36.0 and fh >= 36.0:
                            pad = int(0.04 * max(fw, fh))
                            cx0 = max(0, int(x0) - pad)
                            cy0 = max(0, int(y0) - pad)
                            cx1 = min(w_im, int(x1) + pad)
                            cy1 = min(h_im, int(y1) + pad)
                            pools[f"{prefix}_face_crops"].append(im.crop((cx0, cy0, cx1, cy1)))
                    elif score >= 0.25:
                        any_unlabeled_face = True

        if 1 <= len(boxes_hi) <= 3 and not any_unlabeled_face and domain in ("portrait_street", "photo"):
            pools[f"{prefix}_insitu_faces"].append((im, boxes_hi))

        cap_words = set(re.findall(r"[a-z]+", cap))
        has_person_word = bool(cap_words & _PERSON_WORDS)
        if domain in ("nonhuman_food", "nonhuman_pet", "photo", "art_landscape") and not any_low_face and not has_person_word:
            pools[f"{prefix}_clean_bg"].append(im)

    if anime_face_crops:
        n_af_eval = max(40, len(anime_face_crops) // 6)
        for im in anime_face_crops[:n_af_eval]:
            pools["eval_face_crops"].append(im)
        for im in anime_face_crops[n_af_eval:]:
            pools["train_face_crops"].append(im)

    # Supplement real human face crops via LFW full-head portraits + YuNet tight bbox alignment
    try:
        from sklearn.datasets import fetch_lfw_people

        lfw = fetch_lfw_people(
            color=True,
            resize=1.0,
            slice_=(slice(45, 205), slice(45, 205)),
            funneled=True,
            download_if_missing=True,
        )
        lfw_imgs = lfw.images
        if lfw_imgs.max() <= 1.05:
            lfw_imgs = (lfw_imgs * 255.0).astype(np.uint8)
        else:
            lfw_imgs = lfw_imgs.astype(np.uint8)
        n_take = min(750, len(lfw_imgs))
        added_lfw = 0
        for k in range(n_take):
            arr_f = lfw_imgs[k]
            hf, wf = arr_f.shape[:2]
            pil_f = Image.fromarray(arr_f)
            fim = None
            if detector is not None:
                bgr_f = arr_f[:, :, ::-1].copy()
                detector.setInputSize((wf, hf))
                _, dfaces = detector.detect(bgr_f)
                if dfaces is not None and len(dfaces) > 0:
                    best = dfaces[int(np.argmax(dfaces[:, -1]))]
                    if float(best[-1]) >= 0.78 and float(best[2]) >= 36.0 and float(best[3]) >= 36.0:
                        fx, fy, fw, fh = float(best[0]), float(best[1]), float(best[2]), float(best[3])
                        pad = int(0.04 * max(fw, fh))
                        cx0 = max(0, int(fx) - pad)
                        cy0 = max(0, int(fy) - pad)
                        cx1 = min(wf, int(fx + fw) + pad)
                        cy1 = min(hf, int(fy + fh) + pad)
                        fim = pil_f.crop((cx0, cy0, cx1, cy1))
            if fim is None:
                fim = pil_f.crop((int(wf * 0.22), int(hf * 0.18), int(wf * 0.78), int(hf * 0.84)))
            if k < n_take // 6:
                pools["eval_face_crops"].append(fim)
            else:
                pools["train_face_crops"].append(fim)
            added_lfw += 1
        print(f"[Pool]   + sklearn LFW real human faces: {added_lfw} crops", flush=True)
    except Exception as exc:
        print(f"[Pool]   ~ LFW optional supplement skipped: {type(exc).__name__}", flush=True)

    for k in range(480):
        af = synthesize_stylized_anime_face(rng, size=128)
        if k < 80:
            pools["eval_face_crops"].append(af)
        else:
            pools["train_face_crops"].append(af)

    print(
        f"[Pool] Split summary: clean_bg={len(pools['train_clean_bg'])}/{len(pools['eval_clean_bg'])}, "
        f"insitu_faces={len(pools['train_insitu_faces'])}/{len(pools['eval_insitu_faces'])}, "
        f"face_crops={len(pools['train_face_crops'])}/{len(pools['eval_face_crops'])}, "
        f"all_scenes={len(pools['train_all_scenes'])}/{len(pools['eval_all_scenes'])}",
        flush=True,
    )
    return pools


def _fill_box_mask(
    mask: np.ndarray,
    ch: int,
    box_xyxy: tuple[float, float, float, float],
    shrink: float = 1.0,
) -> None:
    """Rasterize [x0, y0, x1, y1] (in 640x384 image coords) into [4, 96, 160] mask (4px stride)."""
    x0, y0, x1, y1 = box_xyxy
    if shrink < 1.0:
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        hw = 0.5 * (x1 - x0) * shrink
        hh = 0.5 * (y1 - y0) * shrink
        x0, x1 = cx - hw, cx + hw
        y0, y1 = cy - hh, cy + hh
    mx0 = int(np.clip(math.floor(x0 / 4.0), 0, 159))
    my0 = int(np.clip(math.floor(y0 / 4.0), 0, 95))
    mx1 = int(np.clip(math.ceil(x1 / 4.0), mx0 + 1, 160))
    my1 = int(np.clip(math.ceil(y1 / 4.0), my0 + 1, 96))
    mask[ch, my0:my1, mx0:mx1] = 1.0


def generate_spatial_dataset(
    pools: dict[str, Any],
    string_bank: list[tuple[str, str]],
    renderer: BilingualTextRenderer,
    n_samples: int,
    split: str,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Generate non-occluding (x_uint8 [N, 3, 384, 640], y_mask [N, 4, 96, 160], is_pure_neg [N])."""
    rng = np.random.default_rng(seed)
    clean_bgs = pools[f"{split}_clean_bg"]
    insitu_faces = pools[f"{split}_insitu_faces"]
    face_crops = pools[f"{split}_face_crops"]

    x_u8 = np.empty((n_samples, 3, 384, 640), dtype=np.uint8)
    y_mask = np.zeros((n_samples, 4, 96, 160), dtype=np.float32)
    is_pure_neg = np.zeros(n_samples, dtype=bool)

    for i in range(n_samples):
        if i % 9 in (0, 4):
            is_pure_neg[i] = True
            if rng.random() < 0.65 or not clean_bgs:
                canvas = synthesize_hard_negative_texture(rng, int(rng.integers(0, 5)), 640, 384)
            else:
                bg = clean_bgs[int(rng.integers(0, len(clean_bgs)))]
                canvas = bg.resize((640, 384), Image.Resampling.BILINEAR)
            x_u8[i] = np.asarray(canvas, dtype=np.uint8).transpose(2, 0, 1)
            continue

        face_boxes: list[tuple[float, float, float, float]] = []
        occupied_boxes: list[tuple[float, float, float, float]] = []

        roll_bg = rng.random()
        if roll_bg < 0.22 and insitu_faces:
            src_im, src_fboxes = insitu_faces[int(rng.integers(0, len(insitu_faces)))]
            sw, sh = src_im.size
            canvas = src_im.resize((640, 384), Image.Resampling.BILINEAR)
            sx, sy = 640.0 / float(sw), 384.0 / float(sh)
            for bx0, by0, bx1, by1 in src_fboxes:
                frect = (bx0 * sx, by0 * sy, bx1 * sx, by1 * sy)
                face_boxes.append(frect)
                occupied_boxes.append(frect)
        elif roll_bg < 0.46 or not clean_bgs:
            canvas = synthesize_hard_negative_texture(rng, int(rng.integers(0, 5)), 640, 384)
        else:
            bg = clean_bgs[int(rng.integers(0, len(clean_bgs)))]
            canvas = bg.resize((640, 384), Image.Resampling.BILINEAR)

        # Paste 1..3 non-overlapping human or 2D anime faces on ~68% of non-insitu scenes
        if not face_boxes and face_crops and rng.random() < 0.68:
            n_faces = int(rng.integers(1, 4))
            for _ in range(n_faces):
                fc = face_crops[int(rng.integers(0, len(face_crops)))]
                target_h = int(rng.integers(48, 164))
                aspect = float(fc.size[0]) / max(1.0, float(fc.size[1]))
                target_w = max(36, int(round(target_h * np.clip(aspect, 0.75, 1.22))))
                fc_res = fc.resize((target_w, target_h), Image.Resampling.BILINEAR)

                placed_pos: tuple[int, int] | None = None
                for _ in range(18):
                    cand_x = int(rng.integers(8, max(10, 640 - target_w - 8)))
                    cand_y = int(rng.integers(8, max(10, 384 - target_h - 8)))
                    cand_rect = (float(cand_x), float(cand_y), float(cand_x + target_w), float(cand_y + target_h))
                    if not _boxes_overlap(cand_rect, occupied_boxes, pad=6.0):
                        placed_pos = (cand_x, cand_y)
                        occupied_boxes.append(cand_rect)
                        break
                if placed_pos is None:
                    continue

                px, py = placed_pos
                if fc_res.mode == "RGBA":
                    alpha_ch = fc_res.split()[3]
                    canvas.paste(fc_res.convert("RGB"), (px, py), alpha_ch)
                    abb = alpha_ch.getbbox()
                    if abb is not None:
                        face_boxes.append((float(px + abb[0]), float(py + abb[1]), float(px + abb[2]), float(py + abb[3])))
                    else:
                        face_boxes.append((float(px + 0.05 * target_w), float(py + 0.05 * target_h), float(px + 0.95 * target_w), float(py + 0.95 * target_h)))
                else:
                    mask_l = Image.new("L", (target_w, target_h), 0)
                    mdr = ImageDraw.Draw(mask_l)
                    rad = max(4, min(target_w, target_h) // 7)
                    mdr.rounded_rectangle([1, 1, target_w - 2, target_h - 2], radius=rad, fill=255)
                    mask_l = mask_l.filter(ImageFilter.GaussianBlur(radius=1.2))
                    canvas.paste(fc_res, (px, py), mask_l)
                    face_boxes.append(
                        (
                            float(px + 0.03 * target_w),
                            float(py + 0.03 * target_h),
                            float(px + 0.97 * target_w),
                            float(py + 0.97 * target_h),
                        )
                    )

        text_boxes: list[tuple[float, float, float, float]] = []
        hud_boxes: list[tuple[float, float, float, float]] = []

        if rng.random() < 0.45:
            hb, tb = render_chat_or_hud_panel(canvas, renderer, string_bank, rng, occupied_boxes=occupied_boxes)
            hud_boxes.extend(hb)
            text_boxes.extend(tb)

        if rng.random() < 0.72:
            n_blocks = int(rng.integers(1, 3))
            for b_idx in range(n_blocks):
                n_lines = int(rng.integers(1, 4))
                chosen = [string_bank[int(rng.integers(0, len(string_bank)))] for _ in range(n_lines)]
                lang0 = chosen[0][1]
                same_lang_pool = [p for p in string_bank if p[1] == lang0]
                if len(same_lang_pool) >= n_lines:
                    chosen = [same_lang_pool[int(rng.integers(0, len(same_lang_pool)))] for _ in range(n_lines)]
                chosen = [(t[:26], lg) for t, lg in chosen]
                fsize = int(rng.integers(15, 29))
                with_vn = bool(b_idx == 0 and rng.random() < 0.38)
                tx = int(rng.integers(24, 380))
                ty = int(rng.integers(250, 340)) if with_vn else int(rng.integers(16, 330))
                lboxes, _ = renderer.draw_horizontal_block(
                    canvas,
                    chosen,
                    tx,
                    ty,
                    fsize,
                    rng,
                    with_vn_box=with_vn,
                    occupied_boxes=occupied_boxes,
                )
                text_boxes.extend(lboxes)

        if rng.random() < 0.38:
            jp_pool = [t for t, lg in string_bank if lg == "ja"]
            if jp_pool:
                n_cols = int(rng.integers(1, 4))
                cols = [jp_pool[int(rng.integers(0, len(jp_pool)))][: int(rng.integers(5, 11))] for _ in range(n_cols)]
                fsize = int(rng.integers(16, 26))
                xr = int(rng.integers(160, 625))
                yt = int(rng.integers(14, 150))
                cboxes = renderer.draw_vertical_tategaki(
                    canvas,
                    cols,
                    xr,
                    yt,
                    fsize,
                    rng,
                    with_bubble=bool(rng.random() < 0.45),
                    occupied_boxes=occupied_boxes,
                )
                text_boxes.extend(cboxes)

        for bx in text_boxes:
            _fill_box_mask(y_mask[i], 0, bx, shrink=0.65)
            _fill_box_mask(y_mask[i], 1, bx, shrink=1.00)
        for bx in face_boxes:
            _fill_box_mask(y_mask[i], 2, bx, shrink=1.00)
        for bx in hud_boxes:
            _fill_box_mask(y_mask[i], 3, bx, shrink=1.00)

        x_u8[i] = np.asarray(canvas, dtype=np.uint8).transpose(2, 0, 1)

    return torch.from_numpy(x_u8), torch.from_numpy(y_mask), is_pure_neg


def canonicalize_glyph_crop_np(rgb_u8: np.ndarray) -> np.ndarray:
    """Exact C++20-matching crop canonicalizer: if h > 1.35*w rotate 90° CW, resize to 48x(<=192), pad 0.0."""
    h, w, _ = rgb_u8.shape
    if float(h) > 1.35 * float(w):
        rgb_u8 = np.rot90(rgb_u8, k=3)
        h, w, _ = rgb_u8.shape
    new_w = min(192, max(1, int(round(float(w) * (48.0 / max(1.0, float(h)))))))
    rgb_f32 = np.array(rgb_u8, dtype=np.float32, copy=True).transpose(2, 0, 1) / 255.0
    t_chw = torch.from_numpy(rgb_f32).unsqueeze(0)
    res = F.interpolate(t_chw, size=(48, new_w), mode="bilinear", align_corners=False).squeeze(0)
    out = np.zeros((3, 48, 192), dtype=np.float32)
    out[:, :, :new_w] = (res.numpy() * 2.0) - 1.0
    return out


def extract_clean_glyph_descriptor(
    text: str,
    lang: str,
    vertical: bool,
    renderer: BilingualTextRenderer,
) -> np.ndarray:
    """Render canonical clean-ink glyph mask & extract 2144-D fine character-cell + 4-angle stroke descriptor."""
    dummy_rng = np.random.default_rng(202699)
    is_v = bool(vertical and lang == "ja")
    w_c, h_c = (128, 320) if is_v else (440, 96)
    canvas = Image.new("RGB", (w_c, h_c), (0, 0, 0))
    font = renderer.get_font("ja" if lang == "ja" else "en", 22, canonical=True)
    seed_style = {
        "font": font,
        "fill": (255, 255, 255, 255),
        "stroke_fill": (96, 96, 96, 255),
        "stroke_w": 1,
        "line_gap": 4,
    }
    if is_v:
        cboxes = renderer.draw_vertical_tategaki(
            canvas,
            [text[:12]],
            w_c - 14,
            10,
            22,
            dummy_rng,
            with_bubble=False,
            style_seed=seed_style,
        )
        bx = cboxes[0] if cboxes else (8.0, 8.0, 64.0, 180.0)
    else:
        lboxes, _ = renderer.draw_horizontal_block(
            canvas,
            [(text[:28], lang)],
            12,
            12,
            22,
            dummy_rng,
            with_vn_box=False,
            style_seed=seed_style,
        )
        bx = lboxes[0] if lboxes else (8.0, 8.0, 180.0, 44.0)

    x0 = max(0, int(bx[0]) - 2)
    y0 = max(0, int(bx[1]) - 2)
    x1 = min(w_c, max(x0 + 8, int(bx[2]) + 2))
    y1 = min(h_c, max(y0 + 8, int(bx[3]) + 2))
    crop_gray = np.array(canvas.crop((x0, y0, x1, y1)), dtype=np.float32)[:, :, 0] / 255.0

    h, w = crop_gray.shape
    if float(h) > 1.35 * float(w):
        crop_gray = np.rot90(crop_gray, k=3).copy()
        h, w = crop_gray.shape

    t_g = torch.from_numpy(crop_gray).view(1, 1, h, w)

    # Frame A: Width-normalized [48, 160] character-cell grid + 4-orientation stroke derivatives
    g_norm = F.interpolate(t_g, size=(48, 160), mode="bilinear", align_corners=False)
    g_n = F.avg_pool2d(g_norm, kernel_size=3, stride=1, padding=1)
    g_hp = g_n - F.avg_pool2d(g_n, kernel_size=9, stride=1, padding=4)
    f_hp = F.adaptive_avg_pool2d(g_hp, (8, 32)).reshape(-1)
    f_in = F.adaptive_avg_pool2d(g_n, (6, 24)).reshape(-1)

    nx = g_n[:, :, :, 1:] - g_n[:, :, :, :-1]
    ny = g_n[:, :, 1:, :] - g_n[:, :, :-1, :]
    nd1 = g_n[:, :, 1:, 1:] - g_n[:, :, :-1, :-1]
    nd2 = g_n[:, :, 1:, :-1] - g_n[:, :, :-1, 1:]
    nx_p = F.adaptive_avg_pool2d(F.relu(nx), (6, 28)).reshape(-1)
    nx_n = F.adaptive_avg_pool2d(F.relu(-nx), (6, 28)).reshape(-1)
    ny_p = F.adaptive_avg_pool2d(F.relu(ny), (6, 28)).reshape(-1)
    ny_n = F.adaptive_avg_pool2d(F.relu(-ny), (6, 28)).reshape(-1)
    nd1_p = F.adaptive_avg_pool2d(F.relu(nd1), (6, 28)).reshape(-1)
    nd1_n = F.adaptive_avg_pool2d(F.relu(-nd1), (6, 28)).reshape(-1)
    nd2_p = F.adaptive_avg_pool2d(F.relu(nd2), (6, 28)).reshape(-1)
    nd2_n = F.adaptive_avg_pool2d(F.relu(-nd2), (6, 28)).reshape(-1)

    # Frame B: Aspect-preserving [48, 192] padded canonical crop grid
    new_w = min(192, max(1, int(round(float(w) * (48.0 / max(1.0, float(h)))))))
    res_g = F.interpolate(t_g, size=(48, new_w), mode="bilinear", align_corners=False)
    pad_g = torch.zeros((1, 1, 48, 192), dtype=torch.float32)
    pad_g[:, :, :, :new_w] = res_g
    g_s = F.avg_pool2d(pad_g, kernel_size=3, stride=1, padding=1)
    p_in = F.adaptive_avg_pool2d(g_s, (6, 24)).reshape(-1)
    px = g_s[:, :, :, 1:] - g_s[:, :, :, :-1]
    py = g_s[:, :, 1:, :] - g_s[:, :, :-1, :]
    px_p = F.adaptive_avg_pool2d(F.relu(px), (4, 16)).reshape(-1)
    px_n = F.adaptive_avg_pool2d(F.relu(-px), (4, 16)).reshape(-1)
    py_p = F.adaptive_avg_pool2d(F.relu(py), (4, 16)).reshape(-1)
    py_n = F.adaptive_avg_pool2d(F.relu(-py), (4, 16)).reshape(-1)

    return torch.cat(
        [
            f_hp, f_in,
            nx_p, nx_n, ny_p, ny_n, nd1_p, nd1_n, nd2_p, nd2_n,
            p_in, px_p, px_n, py_p, py_n,
        ],
        dim=0,
    ).numpy().astype(np.float32)


def _lift_zca_poly_features(
    feats_t: torch.Tensor,
    mean_f: torch.Tensor,
    w_zca: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    r3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ZCA-whitened linear stroke vector + smooth degree-3 cross-slot polynomial lift."""
    z_lin = F.normalize((feats_t - mean_f.unsqueeze(0)) @ w_zca, p=2.0, dim=-1, eps=1e-6)
    a1 = z_lin @ r1
    a2 = z_lin @ r2
    a3 = z_lin @ r3
    scale_k = 1.0 / math.sqrt(float(r1.shape[1]))
    p1 = 0.45 * z_lin
    p2 = (0.60 * scale_k) * (a1 * a2)
    p3 = (0.66 * scale_k) * (a1 * a2 * a3)
    psi = F.normalize(torch.cat([p1, p2, p3], dim=-1), p=2.0, dim=-1, eps=1e-6)
    return z_lin, psi


def _fit_zca_stroke_projector(
    fit_feats: np.ndarray,
    tr_main_feats: np.ndarray,
    out_dim: int = 128,
) -> dict[str, torch.Tensor]:
    """Fit full-rank ZCA-whitened visual stroke + cross-slot coherence-reduced projector on train strings."""
    proj_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f_fit = torch.from_numpy(fit_feats).to(proj_dev, dtype=torch.float32)
    mean_f = f_fit.mean(dim=0)
    centered = f_fit - mean_f.unsqueeze(0)
    std_f = torch.sqrt(centered.square().mean(dim=0) + 1e-5)
    normed = centered / std_f.unsqueeze(0)

    _, s_vals, vh = torch.linalg.svd(normed / math.sqrt(max(1, f_fit.shape[0] - 1)), full_matrices=False)
    eps_zca = 5e-4 * float(s_vals.square().mean().item()) + 1e-6
    inv_sqrt = 1.0 / torch.sqrt(s_vals.square() + eps_zca)
    w_zca = (1.0 / std_f).unsqueeze(1) * ((vh.T * inv_sqrt.unsqueeze(0)) @ vh)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(202677)
    d_in = f_fit.shape[1]
    k_sketch = 1024
    r1 = torch.randn((d_in, k_sketch), generator=gen, dtype=torch.float32).to(proj_dev)
    r2 = torch.randn((d_in, k_sketch), generator=gen, dtype=torch.float32).to(proj_dev)
    r3 = torch.randn((d_in, k_sketch), generator=gen, dtype=torch.float32).to(proj_dev)

    _, psi_fit = _lift_zca_poly_features(f_fit, mean_f, w_zca, r1, r2, r3)
    mean_psi = psi_fit.mean(dim=0)
    psi_c = psi_fit - mean_psi.unsqueeze(0)

    _, s_p, vh_p = torch.linalg.svd(psi_c / math.sqrt(max(1, psi_c.shape[0] - 1)), full_matrices=False)
    eps_p = 2e-3 * float(s_p.square().mean().item()) + 1e-6
    inv_p = 1.0 / torch.sqrt(s_p.square() + eps_p)
    w_psi = (vh_p.T * inv_p.unsqueeze(0)) @ vh_p
    q_orth, _ = torch.linalg.qr(torch.randn((psi_c.shape[1], out_dim), generator=gen, dtype=torch.float32))
    p_init = (w_psi @ q_orth.to(proj_dev)).detach()

    f_tr = torch.from_numpy(tr_main_feats).to(proj_dev, dtype=torch.float32)
    z_lin_tr, psi_tr = _lift_zca_poly_features(f_tr, mean_f, w_zca, r1, r2, r3)
    psi_tr_c = (psi_tr - mean_psi.unsqueeze(0)).detach()

    p_param = torch.nn.Parameter(p_init.clone())
    opt_p = torch.optim.Adam([p_param], lr=4e-3)
    eye_tr = torch.eye(psi_tr_c.shape[0], dtype=torch.bool, device=proj_dev)
    for _ in range(90):
        u_cur = F.normalize(psi_tr_c @ p_param, p=2.0, dim=-1, eps=1e-6)
        sim_cur = (u_cur @ u_cur.T).masked_fill(eye_tr, -1e9)
        loss_lse = torch.logsumexp(sim_cur / 0.032, dim=-1).mean() * 0.032
        loss_reg = (p_param - p_init).square().mean() * 6.0
        loss_p = loss_lse + loss_reg
        opt_p.zero_grad(set_to_none=True)
        loss_p.backward()
        opt_p.step()

    return {
        "mean_f": mean_f.detach().cpu(),
        "w_zca": w_zca.detach().cpu(),
        "r1": r1.detach().cpu(),
        "r2": r2.detach().cpu(),
        "r3": r3.detach().cpu(),
        "mean_psi": mean_psi.detach().cpu(),
        "proj_p": p_param.detach().cpu(),
        "z_lin_tr": z_lin_tr.detach().cpu(),
    }


def _project_zca_stroke_targets(feats: np.ndarray, proj: dict[str, torch.Tensor]) -> np.ndarray:
    proj_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f_t = torch.from_numpy(feats).to(proj_dev, dtype=torch.float32)
    with torch.no_grad():
        _, psi = _lift_zca_poly_features(
            f_t,
            proj["mean_f"].to(proj_dev),
            proj["w_zca"].to(proj_dev),
            proj["r1"].to(proj_dev),
            proj["r2"].to(proj_dev),
            proj["r3"].to(proj_dev),
        )
        u = F.normalize((psi - proj["mean_psi"].to(proj_dev).unsqueeze(0)) @ proj["proj_p"].to(proj_dev), p=2.0, dim=-1, eps=1e-6)
    return u.cpu().numpy().astype(np.float32)


def render_foreground_template(
    text: str,
    lang: str,
    renderer: BilingualTextRenderer,
    rng: np.random.Generator,
    vertical: bool = False,
    fixed_style: dict[str, Any] | None = None,
    force_bubble: bool | None = None,
    force_vn: bool | None = None,
) -> np.ndarray:
    """Render straight-RGBA foreground crop and pack canonicalized [5, 48, 192] float16 (premul_rgb, 1-alpha, valid)."""
    is_v = bool(vertical and lang == "ja")
    w_bg, h_bg = (128, 320) if is_v else (440, 96)
    canvas = Image.new("RGBA", (w_bg, h_bg), (0, 0, 0, 0))
    if is_v:
        fsize = int(fixed_style["fsize"]) if fixed_style and "fsize" in fixed_style else int(rng.integers(18, 26))
        use_bubble = bool(rng.random() < 0.35) if force_bubble is None else force_bubble
        cboxes = renderer.draw_vertical_tategaki(
            canvas,
            [text[:12]],
            w_bg - 14,
            10,
            fsize,
            rng,
            with_bubble=use_bubble,
            style_seed=fixed_style,
        )
        bx = cboxes[0] if cboxes else (8.0, 8.0, float(w_bg - 8), float(h_bg - 8))
    else:
        fsize = int(fixed_style["fsize"]) if fixed_style and "fsize" in fixed_style else int(rng.integers(17, 28))
        if fixed_style and "with_vn" in fixed_style:
            with_vn = bool(fixed_style["with_vn"])
        elif force_vn is not None:
            with_vn = force_vn
        else:
            with_vn = bool(rng.random() < 0.45)
        lboxes, _ = renderer.draw_horizontal_block(
            canvas,
            [(text[:28], lang)],
            12,
            12,
            fsize,
            rng,
            with_vn_box=with_vn,
            style_seed=fixed_style,
        )
        bx = lboxes[0] if lboxes else (8.0, 8.0, float(w_bg - 8), float(h_bg - 8))

    jit = int(rng.integers(1, 5))
    x0 = max(0, int(bx[0]) - jit)
    y0 = max(0, int(bx[1]) - jit)
    x1 = min(w_bg, max(x0 + 8, int(bx[2]) + jit))
    y1 = min(h_bg, max(y0 + 8, int(bx[3]) + jit))
    rgba = np.array(canvas.crop((x0, y0, x1, y1)), dtype=np.uint8, copy=True)

    h, w, _ = rgba.shape
    if float(h) > 1.35 * float(w):
        rgba = np.rot90(rgba, k=3).copy()
        h, w, _ = rgba.shape
    new_w = min(192, max(1, int(round(float(w) * (48.0 / max(1.0, float(h)))))))

    rgba_f = rgba.astype(np.float32) / 255.0
    alpha = rgba_f[:, :, 3:4]
    premul_rgb = rgba_f[:, :, :3] * alpha
    pack4 = np.concatenate([premul_rgb, 1.0 - alpha], axis=2).transpose(2, 0, 1)  # [4, h, w]
    res4 = F.interpolate(torch.from_numpy(pack4).unsqueeze(0), size=(48, new_w), mode="bilinear", align_corners=False).squeeze(0).numpy()

    out = np.zeros((5, 48, 192), dtype=np.float16)
    out[0:4, :, :new_w] = res4.astype(np.float16)
    out[4, :, :new_w] = np.float16(1.0)
    return out


def render_single_text_crop(
    text: str,
    lang: str,
    bg_patch: Image.Image,
    renderer: BilingualTextRenderer,
    rng: np.random.Generator,
    vertical: bool = False,
    fixed_style: dict[str, Any] | None = None,
) -> np.ndarray:
    """Render a text crop (horizontal or vertical tategaki) onto bg_patch and canonicalize to [3, 48, 192]."""
    canvas = bg_patch.copy()
    w_bg, h_bg = canvas.size
    if vertical and lang == "ja":
        fsize = int(fixed_style["fsize"]) if fixed_style and "fsize" in fixed_style else int(rng.integers(18, 26))
        cboxes = renderer.draw_vertical_tategaki(
            canvas,
            [text[:12]],
            w_bg - 14,
            10,
            fsize,
            rng,
            with_bubble=bool(rng.random() < 0.35),
        )
        bx = cboxes[0] if cboxes else (8.0, 8.0, float(w_bg - 8), float(h_bg - 8))
    else:
        fsize = int(fixed_style["fsize"]) if fixed_style and "fsize" in fixed_style else int(rng.integers(17, 28))
        with_vn = bool(fixed_style["with_vn"]) if fixed_style and "with_vn" in fixed_style else bool(rng.random() < 0.45)
        lboxes, _ = renderer.draw_horizontal_block(
            canvas,
            [(text[:28], lang)],
            12,
            12,
            fsize,
            rng,
            with_vn_box=with_vn,
            style_seed=fixed_style,
        )
        bx = lboxes[0] if lboxes else (8.0, 8.0, float(w_bg - 8), float(h_bg - 8))

    jit = int(rng.integers(1, 5))
    x0 = max(0, int(bx[0]) - jit)
    y0 = max(0, int(bx[1]) - jit)
    x1 = min(w_bg, max(x0 + 8, int(bx[2]) + jit))
    y1 = min(h_bg, max(y0 + 8, int(bx[3]) + jit))
    crop_rgb = np.array(canvas.crop((x0, y0, x1, y1)), dtype=np.uint8, copy=True)
    return canonicalize_glyph_crop_np(crop_rgb)


def generate_glyph_datasets(
    pools: dict[str, Any],
    train_strings: list[tuple[str, str]],
    eval_strings: list[tuple[str, str]],
    renderer: BilingualTextRenderer,
) -> dict[str, Any]:
    """Generate ZCA-whitened clean-ink glyph targets, RGBA templates + GPU bg bank, and held-out eval tensors."""
    t0 = time.time()
    rng = np.random.default_rng(202621)
    tr_bgs = pools["train_clean_bg"] if pools["train_clean_bg"] else pools["train_all_scenes"]
    ev_bgs = pools["eval_clean_bg"] if pools["eval_clean_bg"] else pools["eval_all_scenes"]

    def _random_bg(bg_pool: list[Image.Image], w: int = 520, h: int = 320) -> Image.Image:
        if rng.random() < 0.35 or not bg_pool:
            return synthesize_hard_negative_texture(rng, int(rng.integers(0, 5)), w, h)
        im = bg_pool[int(rng.integers(0, len(bg_pool)))]
        return im.resize((w, h), Image.Resampling.BILINEAR)

    n_tr_ids = min(3840, (len(train_strings) // 2) * 2)
    raw_dim = 2144
    feats_horiz = np.empty((n_tr_ids, raw_dim), dtype=np.float32)
    feats_main = np.empty((n_tr_ids, raw_dim), dtype=np.float32)
    is_vert_tr = np.zeros(n_tr_ids, dtype=bool)
    zca_fit_rows: list[np.ndarray] = []

    for sid in range(n_tr_ids):
        txt, lang = train_strings[sid]
        fh = extract_clean_glyph_descriptor(txt, lang, vertical=False, renderer=renderer)
        feats_horiz[sid] = fh
        zca_fit_rows.append(fh)
        is_vert = bool(lang == "ja" and (sid % 4 == 0))
        is_vert_tr[sid] = is_vert
        if is_vert:
            fv = extract_clean_glyph_descriptor(txt, lang, vertical=True, renderer=renderer)
            feats_main[sid] = fv
            zca_fit_rows.append(fv)
        else:
            feats_main[sid] = fh

    proj_state = _fit_zca_stroke_projector(np.stack(zca_fit_rows, axis=0), feats_main, out_dim=128)
    u_main_tr = _project_zca_stroke_targets(feats_main, proj_state)
    u_horiz_tr = _project_zca_stroke_targets(feats_horiz, proj_state)

    sim_tr = u_main_tr @ u_main_tr.T
    np.fill_diagonal(sim_tr, -1.0)
    tr_max_offdiag = float(sim_tr.max())
    if tr_max_offdiag >= 0.45:
        raise RuntimeError(f"ZCA glyph teacher train max_offdiag_cos={tr_max_offdiag:.4f} >= 0.45")

    z_lin_tr = proj_state["z_lin_tr"]
    n_pairs = n_tr_ids // 2
    pair_sim = (z_lin_tr @ z_lin_tr.T).view(n_pairs, 2, n_pairs, 2).amax(dim=(1, 3)).to(torch.float16)

    # 9 RGBA foreground templates per train string: [0..7] stratified random styles at `is_vert`, [8] shared VN-box style
    fg_templates = np.empty((n_tr_ids, 9, 5, 48, 192), dtype=np.float16)
    shared_styles: dict[int, dict[str, Any]] = {}
    for pair_base in range(0, n_tr_ids, 2):
        lang_a = train_strings[pair_base][1]
        font_shared = renderer.get_font("ja" if lang_a == "ja" else "en", 22, rng)
        shared_styles[pair_base] = {
            "font": font_shared,
            "fill": (250, 250, 252, 255),
            "stroke_fill": (12, 14, 22, 255),
            "stroke_w": 2,
            "with_vn": True,
            "fsize": 22,
            "box_alpha": 190,
            "box_rgb": (16, 20, 34),
        }

    for sid in range(n_tr_ids):
        txt, lang = train_strings[sid]
        is_vert = bool(is_vert_tr[sid])
        for k in range(8):
            fg_templates[sid, k] = render_foreground_template(
                txt,
                lang,
                renderer,
                rng,
                vertical=is_vert,
                force_bubble=(k < 3) if is_vert else None,
                force_vn=(k < 4) if not is_vert else None,
            )
        st_sh = shared_styles[(sid // 2) * 2]
        fg_templates[sid, 8] = render_foreground_template(txt, lang, renderer, rng, vertical=False, fixed_style=st_sh)

    # Background bank [2560, 3, 48, 192] float16 in [0, 1] for dynamic GPU compositing
    n_bg_bank = 2560
    bg_bank = np.empty((n_bg_bank, 3, 48, 192), dtype=np.float16)
    for i in range(n_bg_bank):
        src = (
            synthesize_hard_negative_texture(rng, i % 5, 420, 260)
            if (i % 2 == 0 or not tr_bgs)
            else tr_bgs[int(rng.integers(0, len(tr_bgs)))].resize((420, 260), Image.Resampling.BILINEAR)
        )
        cw = int(rng.integers(80, 320))
        ch = int(rng.integers(24, 96))
        cx = int(rng.integers(0, max(1, 420 - cw)))
        cy = int(rng.integers(0, max(1, 260 - ch)))
        patch_01 = np.array(src.crop((cx, cy, cx + cw, cy + ch)), dtype=np.float32) / 255.0
        t_p = torch.from_numpy(patch_01.transpose(2, 0, 1)).unsqueeze(0)
        bg_bank[i] = F.interpolate(t_p, size=(48, 192), mode="bilinear", align_corners=False).squeeze(0).numpy().astype(np.float16)

    def _build_neg_crops(bg_pool: list[Image.Image], count: int) -> np.ndarray:
        out = np.empty((count, 3, 48, 192), dtype=np.float32)
        for i in range(count):
            src = (
                synthesize_hard_negative_texture(rng, i % 5, 400, 260)
                if (i % 3 != 0 or not bg_pool)
                else bg_pool[int(rng.integers(0, len(bg_pool)))].resize((400, 260), Image.Resampling.BILINEAR)
            )
            if i % 6 == 0:
                dr = ImageDraw.Draw(src)
                dr.rounded_rectangle([30, 80, 340, 128], radius=6, fill=(22, 26, 36), outline=(210, 220, 240), width=2)
                dr.rectangle([42, 96, 240, 112], fill=(75, 175, 245))
                crop = np.array(src.crop((26, 76, 344, 132)), dtype=np.uint8, copy=True)
            else:
                cw = int(rng.integers(32, 260))
                ch = int(rng.integers(20, 160))
                cx = int(rng.integers(0, max(1, 400 - cw)))
                cy = int(rng.integers(0, max(1, 260 - ch)))
                crop = np.array(src.crop((cx, cy, cx + cw, cy + ch)), dtype=np.uint8, copy=True)
            out[i] = canonicalize_glyph_crop_np(crop)
        return out

    neg_tr = _build_neg_crops(tr_bgs, 2560)
    neg_ev = _build_neg_crops(ev_bgs, 480)

    # Held-out Eval: 256 unseen strings (EN + JP horiz + JP vert) + 128 same-VN-box diff-string pairs
    n_ev_ids = min(256, (len(eval_strings) // 2) * 2)
    ev_query = np.empty((n_ev_ids, 3, 48, 192), dtype=np.float32)
    ev_gallery = np.empty((n_ev_ids, 3, 48, 192), dtype=np.float32)
    ev_samebox_a = np.empty((n_ev_ids // 2, 3, 48, 192), dtype=np.float32)
    ev_samebox_b = np.empty((n_ev_ids // 2, 3, 48, 192), dtype=np.float32)

    ev_feats = np.empty((n_ev_ids, raw_dim), dtype=np.float32)
    for sid in range(n_ev_ids):
        txt, lang = eval_strings[sid]
        is_vert = bool(lang == "ja" and (sid % 4 == 0))
        ev_query[sid] = render_single_text_crop(txt, lang, _random_bg(ev_bgs), renderer, rng, vertical=is_vert)
        ev_gallery[sid] = render_single_text_crop(txt, lang, _random_bg(ev_bgs), renderer, rng, vertical=is_vert)
        ev_feats[sid] = extract_clean_glyph_descriptor(txt, lang, vertical=is_vert, renderer=renderer)

    u_ev = _project_zca_stroke_targets(ev_feats, proj_state)
    sim_oracle = u_ev @ u_ev.T
    off_mask = ~np.eye(n_ev_ids, dtype=bool)
    print(
        f"[Glyph Data] Built {n_tr_ids}x9 RGBA templates + {n_bg_bank} bg patches + {n_ev_ids} eval IDs in {time.time() - t0:.1f}s "
        f"(ZCA teacher tr_max_offdiag={tr_max_offdiag:.4f}, ev_mean_offdiag={float(sim_oracle[off_mask].mean()):.4f}, "
        f"ev_max_offdiag={float(sim_oracle[off_mask].max()):.4f})",
        flush=True,
    )

    for p in range(n_ev_ids // 2):
        txt_a, lang_a = eval_strings[2 * p]
        txt_b, lang_b = eval_strings[2 * p + 1]
        bg_same = _random_bg(ev_bgs)
        use_cjk = lang_a == "ja" or lang_b == "ja"
        fnt = renderer.get_font("ja" if use_cjk else "en", 22, rng)
        st = {
            "font": fnt,
            "fill": (252, 252, 252, 255),
            "stroke_fill": (10, 12, 20, 255),
            "stroke_w": 2,
            "with_vn": True,
            "fsize": 22,
            "box_alpha": 195,
            "box_rgb": (18, 22, 36),
        }
        ev_samebox_a[p] = render_single_text_crop(txt_a, lang_a, bg_same, renderer, rng, vertical=False, fixed_style=st)
        ev_samebox_b[p] = render_single_text_crop(txt_b, lang_b, bg_same, renderer, rng, vertical=False, fixed_style=st)

    return {
        "fg_templates": torch.from_numpy(fg_templates),
        "u_main_tr": torch.from_numpy(u_main_tr),
        "u_horiz_tr": torch.from_numpy(u_horiz_tr),
        "is_vert_tr": torch.from_numpy(is_vert_tr),
        "pair_sim": pair_sim,
        "bg_bank": torch.from_numpy(bg_bank),
        "neg_tr": torch.from_numpy(neg_tr),
        "ev_query": torch.from_numpy(ev_query),
        "ev_gallery": torch.from_numpy(ev_gallery),
        "ev_samebox_a": torch.from_numpy(ev_samebox_a),
        "ev_samebox_b": torch.from_numpy(ev_samebox_b),
        "neg_ev": torch.from_numpy(neg_ev),
    }


def _render_moving_shot(src_im: Image.Image, length: int, rng: np.random.Generator) -> np.ndarray:
    """Render `length` frames [length, 3, 36, 64] float32 in [0, 1] with realistic smooth camera motion."""
    big = src_im.resize((112, 68), Image.Resampling.BILINEAR)
    arr = np.asarray(big, dtype=np.float32) / 255.0
    x0_start = float(rng.uniform(0.0, 28.0))
    y0_start = float(rng.uniform(0.0, 16.0))
    x0_end = float(np.clip(x0_start + rng.uniform(-22.0, 22.0), 0.0, 44.0))
    y0_end = float(np.clip(y0_start + rng.uniform(-12.0, 12.0), 0.0, 28.0))
    w_crop = float(rng.uniform(66.0, 84.0))
    h_crop = w_crop * (36.0 / 64.0)

    t_chw = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    out = np.empty((length, 3, 36, 64), dtype=np.float32)
    for t in range(length):
        u = float(t) / max(1.0, float(length - 1))
        cx0 = x0_start * (1.0 - u) + x0_end * u
        cy0 = y0_start * (1.0 - u) + y0_end * u
        ix0 = int(np.clip(round(cx0), 0, 112 - 32))
        iy0 = int(np.clip(round(cy0), 0, 68 - 20))
        ix1 = min(112, max(ix0 + 32, int(round(cx0 + w_crop))))
        iy1 = min(68, max(iy0 + 20, int(round(cy0 + h_crop))))
        sub = F.interpolate(t_chw[:, :, iy0:iy1, ix0:ix1], size=(36, 64), mode="bilinear", align_corners=False)
        gain = float(1.0 + 0.02 * math.sin(0.6 * t))
        out[t] = np.clip(sub.squeeze(0).numpy() * gain, 0.0, 1.0)
    return out


def _render_chapter_card(renderer: BilingualTextRenderer, rng: np.random.Generator) -> np.ndarray:
    """Render a [3, 36, 64] chapter/title card in [0, 1]."""
    bg_col = (12, 14, 22) if rng.random() < 0.75 else (238, 236, 230)
    txt_col = (245, 245, 250, 255) if bg_col[0] < 100 else (24, 24, 30, 255)
    im = Image.new("RGB", (320, 180), bg_col)
    title = f"CHAPTER {int(rng.integers(1, 12))}" if rng.random() < 0.5 else f"第{int(rng.integers(1, 9))}章　月の記憶"
    lang = "ja" if "第" in title else "en"
    renderer.draw_horizontal_block(
        im,
        [(title, lang)],
        65,
        72,
        24,
        rng,
        with_vn_box=False,
        style_seed={"fill": txt_col, "stroke_fill": (0, 0, 0, 255) if bg_col[0] < 100 else (255, 255, 255, 255), "stroke_w": 1},
    )
    t_chw = torch.from_numpy(np.asarray(im, dtype=np.float32).transpose(2, 0, 1)).unsqueeze(0) / 255.0
    small = F.interpolate(t_chw, size=(36, 64), mode="bilinear", align_corners=False).squeeze(0).numpy()
    return small


def _render_dead_air_segment(
    src_im: Image.Image,
    length: int,
    kind: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render dead-air segment [length, 3, 36, 64]: 0=black, 1=loading_bar, 2=pause_menu, 3=frozen_hold."""
    k = kind % 4
    out = np.empty((length, 3, 36, 64), dtype=np.float32)
    if k == 0:
        level = float(rng.uniform(0.0, 0.032))
        noise = rng.uniform(0.0, 0.012, size=(length, 3, 36, 64)).astype(np.float32)
        return np.clip(level + noise, 0.0, 1.0)

    if k == 1:
        bg = float(rng.uniform(0.02, 0.08))
        for t in range(length):
            frm = np.full((3, 36, 64), bg, dtype=np.float32)
            frm[:, 28:31, 10:54] = 0.20
            prog = int(10 + 44 * ((t + 1) / float(length)))
            frm[0, 28:31, 10:prog] = 0.25
            frm[1, 28:31, 10:prog] = 0.72
            frm[2, 28:31, 10:prog] = 0.95
            out[t] = frm
        return out

    if k == 2:
        frm = np.full((3, 36, 64), 0.11, dtype=np.float32)
        frm[:, 4:32, 14:50] = 0.18
        for r in range(4):
            ry = 7 + r * 6
            frm[:, ry : ry + 3, 18:46] = 0.58 if r == 0 else 0.36
        for t in range(length):
            out[t] = frm
        return out

    t_chw = torch.from_numpy(np.asarray(src_im, dtype=np.float32).transpose(2, 0, 1)).unsqueeze(0) / 255.0
    frozen = F.interpolate(t_chw, size=(36, 64), mode="bilinear", align_corners=False).squeeze(0).numpy()
    for t in range(length):
        out[t] = frozen + rng.uniform(-0.0015, 0.0015, size=(3, 36, 64)).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


def generate_temporal_dataset(
    pools: dict[str, Any],
    renderer: BilingualTextRenderer,
    n_clips: int,
    seq_len: int,
    split: str,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Generate [N, T, 3, 36, 64] clips + [N, T, 3] labels + transition_type_map [N, T] (1=hard, 2=dissolve)."""
    rng = np.random.default_rng(seed)
    scenes = pools[f"{split}_all_scenes"]

    clips = np.zeros((n_clips, seq_len, 3, 36, 64), dtype=np.float32)
    labels = np.zeros((n_clips, seq_len, 3), dtype=np.float32)
    cut_kind = np.zeros((n_clips, seq_len), dtype=np.uint8)

    for c in range(n_clips):
        pos = 0
        prev_shot: np.ndarray | None = None
        while pos < seq_len:
            rem = seq_len - pos
            if rem <= 8:
                im = scenes[int(rng.integers(0, len(scenes)))]
                seg = _render_moving_shot(im, rem, rng)
                if prev_shot is not None and pos > 0:
                    labels[c, pos, 0] = 1.0
                    cut_kind[c, pos] = 1
                clips[c, pos : pos + rem] = seg
                break

            event_roll = rng.random()
            if prev_shot is not None and rem >= 18 and event_roll < 0.20:
                fade_out = 2
                hold_len = int(rng.integers(4, 7))
                fade_in = 2
                next_len = min(rem - (fade_out + hold_len + fade_in), int(rng.integers(8, 20)))
                im_next = scenes[int(rng.integers(0, len(scenes)))]
                next_shot = _render_moving_shot(im_next, next_len + fade_in, rng)
                use_card = rng.random() < 0.55
                card = _render_chapter_card(renderer, rng) if use_card else np.full((3, 36, 64), 0.01, dtype=np.float32)

                for k in range(fade_out):
                    a = float(k + 1) / float(fade_out + 1)
                    clips[c, pos + k] = (1.0 - a) * prev_shot[-1] + a * card
                    labels[c, pos + k, 0] = 1.0
                    labels[c, pos + k, 1] = 1.0
                    cut_kind[c, pos + k] = 2

                h_start = pos + fade_out
                for k in range(hold_len):
                    clips[c, h_start + k] = card
                    labels[c, h_start + k, 1] = 1.0
                    if not use_card:
                        labels[c, h_start + k, 2] = 1.0

                fi_start = h_start + hold_len
                for k in range(fade_in):
                    a = float(k + 1) / float(fade_in + 1)
                    clips[c, fi_start + k] = (1.0 - a) * card + a * next_shot[k]
                    labels[c, fi_start + k, 0] = 1.0
                    labels[c, fi_start + k, 1] = 1.0
                    cut_kind[c, fi_start + k] = 2

                s_start = fi_start + fade_in
                clips[c, s_start : s_start + next_len] = next_shot[fade_in : fade_in + next_len]
                prev_shot = next_shot[fade_in : fade_in + next_len]
                pos = s_start + next_len
                continue

            if rem >= 10 and event_roll < 0.42:
                kind = int(rng.integers(0, 4))
                d_len = int(rng.integers(7, min(16, rem - 2))) if kind == 3 else int(rng.integers(5, min(15, rem - 2)))
                im_freeze = scenes[int(rng.integers(0, len(scenes)))]
                d_seg = _render_dead_air_segment(im_freeze, d_len, kind, rng)
                if prev_shot is not None and pos > 0:
                    labels[c, pos, 0] = 1.0
                    cut_kind[c, pos] = 1
                clips[c, pos : pos + d_len] = d_seg
                labels[c, pos : pos + d_len, 2] = 1.0
                prev_shot = d_seg
                pos += d_len
                continue

            im = scenes[int(rng.integers(0, len(scenes)))]
            s_len = int(rng.integers(9, min(26, rem + 1)))
            shot = _render_moving_shot(im, s_len, rng)
            if prev_shot is not None and pos > 0:
                if rng.random() < 0.45 and s_len >= 10:
                    diss_len = int(rng.integers(3, 6))
                    use_wipe = rng.random() < 0.28
                    last_frame = prev_shot[-1]
                    for k in range(diss_len):
                        a = float(k + 1) / float(diss_len + 1)
                        lead_frm = np.clip(last_frame * (1.0 - 0.01 * k), 0.0, 1.0)
                        if use_wipe:
                            split_x = max(1, min(63, int(round(a * 64))))
                            blended = lead_frm.copy()
                            blended[:, :, :split_x] = shot[k, :, :, :split_x]
                        else:
                            blended = (1.0 - a) * lead_frm + a * shot[k]
                        shot[k] = blended
                        labels[c, pos + k, 0] = 1.0
                        cut_kind[c, pos + k] = 2
                else:
                    labels[c, pos, 0] = 1.0
                    cut_kind[c, pos] = 1

            clips[c, pos : pos + s_len] = shot
            prev_shot = shot
            pos += s_len

    return torch.from_numpy(clips), torch.from_numpy(labels), cut_kind
