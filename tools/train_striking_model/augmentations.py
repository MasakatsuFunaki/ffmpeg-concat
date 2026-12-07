"""512x288 peripheral HUD overlays, UI/blur hard negatives, and temporal apex triplets."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

SUBTITLE_LINES: tuple[str, ...] = (
    "Stay back! The core barrier is about to shatter!",
    "Look toward the eastern ridge before sunrise.",
    "Target locked. Engaging main thruster now!",
    "We only get one chance to cross the bridge.",
    "Something ancient is waking beneath the ruins.",
    "Hold formation until the signal flares!",
    "You carried that blade all this way?",
    "Watch the sky! Reinforcements have arrived.",
)

HARD_NEGATIVE_KINDS: tuple[str, ...] = (
    "pause_menu",
    "inventory_grid",
    "loading_screen",
    "scoreboard",
    "title_credits",
    "flat_fade",
    "motion_blur",
    "defocus_artifacts",
)


def _fit_hd_canvas(img: Image.Image, target_w: int = 512, target_h: int = 288) -> Image.Image:
    """Resize preserving aspect ratio when close to 16:9, or center-crop mildly to 512x288."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (target_w, target_h), (0, 0, 0))
    src_aspect = w / h
    dst_aspect = target_w / target_h
    if 0.75 <= src_aspect / dst_aspect <= 1.35:
        if src_aspect > dst_aspect:
            crop_w = max(1, int(round(h * dst_aspect)))
            x0 = (w - crop_w) // 2
            rgb = rgb.crop((x0, 0, x0 + crop_w, h))
        else:
            crop_h = max(1, int(round(w / dst_aspect)))
            y0 = (h - crop_h) // 2
            rgb = rgb.crop((0, y0, w, y0 + crop_h))
        return rgb.resize((target_w, target_h), Image.Resampling.BILINEAR)
    # Keep non-16:9 images aspect-intact so AnyRes letterboxing is exercised naturally
    scale = min(target_w / w, target_h / h)
    nw = max(16, int(round(w * scale)))
    nh = max(16, int(round(h * scale)))
    return rgb.resize((nw, nh), Image.Resampling.BILINEAR)


def apply_positive_hud_overlay(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Overlay realistic corner HUD widgets and/or bottom subtitles while preserving center scene."""
    canvas = _fit_hd_canvas(img, 512, 288).convert("RGBA")
    w, h = canvas.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    mode = int(rng.integers(0, 4))
    if mode in (0, 2, 3) and w >= 256 and h >= 160:
        bx = int(w * 0.03)
        by = int(h * (0.04 if rng.random() < 0.65 else 0.84))
        bw = int(w * rng.uniform(0.17, 0.24))
        bh = max(7, int(h * 0.028))
        hp_frac = float(rng.uniform(0.35, 0.96))
        sp_frac = float(rng.uniform(0.25, 0.95))
        draw.rectangle([bx - 2, by - 2, bx + bw + 2, by + bh * 2 + 6], fill=(12, 16, 22, 155))
        hp_color = (225, 52, 62, 228) if rng.random() < 0.5 else (46, 208, 112, 228)
        draw.rectangle([bx, by, bx + int(bw * hp_frac), by + bh], fill=hp_color)
        draw.rectangle(
            [bx, by + bh + 3, bx + int(bw * sp_frac), by + bh * 2 + 2],
            fill=(55, 158, 238, 215),
        )

    if mode in (0, 1, 3) and w >= 256 and h >= 160:
        rad = int(min(w, h) * rng.uniform(0.085, 0.115))
        cx = w - rad - int(w * 0.03)
        cy = rad + int(h * 0.045) if rng.random() < 0.7 else h - rad - int(h * 0.06)
        draw.ellipse(
            [cx - rad, cy - rad, cx + rad, cy + rad],
            fill=(16, 24, 32, 148),
            outline=(185, 215, 240, 195),
            width=2,
        )
        draw.line([cx - rad + 4, cy, cx + rad - 4, cy], fill=(90, 130, 150, 110), width=1)
        draw.line([cx, cy - rad + 4, cx, cy + rad - 4], fill=(90, 130, 150, 110), width=1)
        draw.polygon([(cx, cy - 5), (cx - 4, cy + 4), (cx + 4, cy + 4)], fill=(255, 235, 80, 235))
        for _ in range(int(rng.integers(2, 5))):
            ox = cx + int(rng.integers(-rad // 2, rad // 2 + 1))
            oy = cy + int(rng.integers(-rad // 2, rad // 2 + 1))
            draw.ellipse([ox - 2, oy - 2, ox + 2, oy + 2], fill=(255, 85, 85, 220))
        draw.text((w - 64, 6), f"{int(rng.integers(60, 165))} FPS", fill=(190, 245, 190, 195))

    if rng.random() < 0.45 and w >= 256:
        ax = int(w * 0.80)
        ay = int(h * 0.88)
        draw.rectangle([ax, ay, w - 10, h - 8], fill=(15, 18, 24, 145))
        draw.text((ax + 8, ay + 5), f"{int(rng.integers(7, 35))} / 120", fill=(238, 242, 248, 225))

    if mode in (1, 2, 3) and w >= 256:
        line = SUBTITLE_LINES[int(rng.integers(0, len(SUBTITLE_LINES)))]
        tx = max(16, (w - len(line) * 6) // 2)
        ty = int(h * 0.885)
        text_col = (255, 255, 255, 242) if rng.random() < 0.7 else (255, 238, 135, 242)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1)):
            draw.text((tx + dx, ty + dy), line, fill=(0, 0, 0, 228))
        draw.text((tx, ty), line, fill=text_col)

    return Image.alpha_composite(canvas, overlay).convert("RGB")


def motion_blur_rgb(arr: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
    """Apply directional linear motion blur kernel over uint8 RGB array."""
    rad = np.deg2rad(angle_deg)
    dx = np.cos(rad)
    dy = np.sin(rad)
    acc = np.zeros_like(arr, dtype=np.float32)
    h, w, _ = arr.shape
    steps = max(9, ksize // 2)
    offsets = np.linspace(-ksize * 0.5, ksize * 0.5, steps)
    padded = np.pad(arr.astype(np.float32), ((ksize, ksize), (ksize, ksize), (0, 0)), mode="edge")
    for off in offsets:
        sx = int(round(off * dx)) + ksize
        sy = int(round(off * dy)) + ksize
        acc += padded[sy : sy + h, sx : sx + w]
    return np.clip(acc / len(offsets), 0, 255).astype(np.uint8)


def synthesize_hard_negative(
    base_img: Image.Image | None,
    kind: str,
    rng: np.random.Generator,
) -> tuple[Image.Image, str, float]:
    """Generate a 512x288 hard-negative UI/menu/blur/fade frame with caption and low score target."""
    w, h = 512, 288
    if base_img is not None:
        bg = base_img.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    else:
        bg_arr = rng.integers(25, 95, size=(h, w, 3), dtype=np.uint8)
        bg = Image.fromarray(bg_arr, mode="RGB")

    if kind == "pause_menu":
        dim = Image.eval(bg.filter(ImageFilter.GaussianBlur(radius=7)), lambda p: int(p * 0.26))
        canvas = dim.convert("RGBA")
        ov = Image.new("RGBA", (w, h), (10, 14, 22, 168))
        draw = ImageDraw.Draw(ov)
        mx0, my0, mx1, my1 = int(w * 0.22), int(h * 0.10), int(w * 0.78), int(h * 0.90)
        draw.rectangle([mx0, my0, mx1, my1], fill=(22, 27, 38, 238), outline=(110, 130, 165, 242), width=2)
        draw.text((mx0 + 78, my0 + 14), "GAME PAUSED - SETTINGS", fill=(235, 240, 250, 255))
        labels = ("RESUME GAME", "GRAPHICS & DISPLAY", "AUDIO MIXER", "CONTROLLER BINDINGS", "QUIT TO DESKTOP")
        sel = int(rng.integers(0, len(labels)))
        for i, label in enumerate(labels):
            ry = my0 + 46 + i * 34
            fill = (68, 115, 195, 240) if i == sel else (36, 44, 60, 230)
            draw.rectangle([mx0 + 26, ry, mx1 - 26, ry + 25], fill=fill, outline=(95, 110, 140, 200))
            draw.text((mx0 + 44, ry + 6), label, fill=(245, 245, 250, 255))
        return (
            Image.alpha_composite(canvas, ov).convert("RGB"),
            "full screen video game pause menu settings dialog box",
            0.03,
        )

    if kind == "inventory_grid":
        img = Image.new("RGB", (w, h), (18, 22, 30))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, w, 32], fill=(30, 36, 50))
        draw.text((18, 10), "INVENTORY     EQUIPMENT     SKILLS     CRAFTING     SYSTEM", fill=(210, 220, 238))
        cols, rows = 8, 5
        cell = 40
        gx0, gy0 = 20, 46
        for r in range(rows):
            for c in range(cols):
                x0, y0 = gx0 + c * (cell + 5), gy0 + r * (cell + 5)
                draw.rectangle([x0, y0, x0 + cell, y0 + cell], fill=(32, 38, 52), outline=(82, 96, 122))
                if rng.random() < 0.65:
                    col = tuple(int(v) for v in rng.integers(70, 210, size=3))
                    draw.rectangle([x0 + 8, y0 + 8, x0 + cell - 8, y0 + cell - 8], fill=col)
        draw.rectangle([390, 46, w - 16, h - 18], fill=(26, 31, 44), outline=(75, 88, 112))
        for s_idx, stat in enumerate(("ATK  148", "DEF   92", "SPD  110", "CRIT 24%", "WT 41/60")):
            draw.text((402, 60 + s_idx * 32), stat, fill=(195, 205, 220))
        return img, "rpg inventory item slot grid menu interface screen", 0.04

    if kind == "loading_screen":
        shade = int(rng.integers(8, 28))
        img = Image.new("RGB", (w, h), (shade, shade + 2, shade + 6))
        draw = ImageDraw.Draw(img)
        draw.text((int(w * 0.40), int(h * 0.43)), "NOW LOADING...", fill=(215, 220, 230))
        bx0, by0, bx1, by1 = int(w * 0.22), int(h * 0.54), int(w * 0.78), int(h * 0.59)
        draw.rectangle([bx0, by0, bx1, by1], fill=(38, 42, 52), outline=(110, 120, 140))
        prog = float(rng.uniform(0.12, 0.92))
        draw.rectangle([bx0 + 2, by0 + 2, bx0 + int((bx1 - bx0 - 4) * prog), by1 - 2], fill=(90, 170, 245))
        draw.text((int(w * 0.22), int(h * 0.84)), "TIP: Time your dodge right before enemy impact.", fill=(145, 152, 168))
        return img, "dark video game loading screen with progress bar", 0.02

    if kind == "scoreboard":
        img = Image.new("RGB", (w, h), (16, 20, 28))
        draw = ImageDraw.Draw(img)
        draw.rectangle([20, 14, w - 20, 40], fill=(45, 72, 125))
        draw.text((30, 22), "MATCH SCOREBOARD           K     D     A     SCORE     PING", fill=(245, 248, 255))
        for row in range(9):
            ry = 46 + row * 25
            rcol = (26, 32, 44) if row % 2 == 0 else (33, 40, 54)
            draw.rectangle([20, ry, w - 20, ry + 22], fill=rcol)
            k, d, a = int(rng.integers(0, 25)), int(rng.integers(0, 20)), int(rng.integers(0, 18))
            draw.text(
                (30, ry + 5),
                f"PLAYER_{row + 1:02d}                 {k:2d}    {d:2d}    {a:2d}     {k * 150:5d}     {int(rng.integers(18, 95))}ms",
                fill=(205, 214, 228),
            )
        return img, "multiplayer scoreboard statistics table overlay screen", 0.03

    if kind == "title_credits":
        bg_val = int(rng.choice([0, 6, 12, 242]))
        fg_val = 235 if bg_val < 128 else 22
        img = Image.new("RGB", (w, h), (bg_val, bg_val, bg_val))
        draw = ImageDraw.Draw(img)
        if rng.random() < 0.5:
            draw.text((int(w * 0.33), int(h * 0.45)), "EPISODE VII: THE ASHEN WALL", fill=(fg_val, fg_val, fg_val))
        else:
            roles = ("DIRECTED BY", "SCREENPLAY", "KEY ANIMATION", "MUSIC COMPOSER", "PRODUCED BY")
            for idx, role in enumerate(roles):
                ry = 36 + idx * 44
                draw.text((96, ry), role, fill=(150, 150, 150))
                draw.text((280, ry), f"STUDIO STAFF {idx + 1}", fill=(fg_val, fg_val, fg_val))
        return img, "plain movie end credits text card on flat background", 0.02

    if kind == "flat_fade":
        base = rng.choice([(0, 0, 0), (8, 8, 10), (248, 248, 248), (118, 120, 124), (32, 24, 20)])
        noise = rng.integers(-4, 5, size=(h, w, 3), dtype=np.int16)
        arr = np.clip(np.asarray(base, dtype=np.int16)[None, None, :] + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB"), "blank solid black or white fade transition frame", 0.01

    if kind == "motion_blur":
        arr = np.asarray(bg, dtype=np.uint8)
        blurred = motion_blur_rgb(arr, ksize=int(rng.integers(42, 68)), angle_deg=float(rng.uniform(0, 180)))
        return Image.fromarray(blurred, mode="RGB"), "severely motion blurred indistinct camera smear", 0.06

    small = bg.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(9.0, 15.0)))).resize(
        (48, 27), Image.Resampling.NEAREST
    )
    blocky = small.resize((w, h), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    blocky.save(buf, format="JPEG", quality=4)
    buf.seek(0)
    degraded = Image.open(buf).convert("RGB")
    return degraded, "blurry out of focus pixelated low quality compression artifact", 0.06


def build_climax_microburst_triplet(
    apex_img: Image.Image,
    base_aesthetic: float,
    base_climax: float,
    rng: np.random.Generator,
) -> tuple[list[Image.Image], float, np.ndarray]:
    """Synthesize a 3-frame [lead_in, sharp_apex, follow_through] burst around a striking apex.

    Returns:
      frames:  3 RGB PIL images at 512x288
      dt_sec:  inter-frame delta time in [0.06, 0.20] seconds
      targets: [3, 3] float32 array of [aesthetic, climax, junk_prob]
    """
    clean_apex = _fit_hd_canvas(apex_img, 512, 288)
    w, h = clean_apex.size
    if rng.random() < 0.45:
        center_frame = apply_positive_hud_overlay(clean_apex, rng)
    else:
        center_frame = clean_apex

    arr = np.asarray(clean_apex, dtype=np.uint8)
    angle = float(rng.uniform(0.0, 180.0))

    # Lead-in (t - dt): slight zoom/shift + camera-pan blur + muted contrast
    shift_x = int(rng.integers(-18, 19))
    shift_y = int(rng.integers(-10, 11))
    rolled_pre = np.roll(np.roll(arr, shift_x, axis=1), shift_y, axis=0)
    pre_blur = motion_blur_rgb(rolled_pre, ksize=int(rng.integers(14, 26)), angle_deg=angle)
    pre_img = ImageEnhance.Contrast(Image.fromarray(pre_blur)).enhance(0.82)

    # Follow-through (t + dt): opposite pan smear or motion/flash decay
    rolled_post = np.roll(np.roll(arr, -shift_x, axis=1), -shift_y, axis=0)
    post_blur = motion_blur_rgb(rolled_post, ksize=int(rng.integers(18, 32)), angle_deg=angle)
    post_img = ImageEnhance.Brightness(Image.fromarray(post_blur)).enhance(float(rng.uniform(0.75, 1.18)))

    dt_sec = float(rng.uniform(0.06, 0.20))
    apex_aes = float(np.clip(base_aesthetic, 0.65, 0.99))
    apex_cli = float(np.clip(max(base_climax, apex_aes * 0.95), 0.78, 0.99))

    targets = np.asarray(
        [
            [apex_aes * 0.58, apex_cli * 0.28, 0.18],
            [apex_aes, apex_cli, 0.00],
            [apex_aes * 0.52, apex_cli * 0.24, 0.24],
        ],
        dtype=np.float32,
    )
    return [pre_img, center_frame, post_img], dt_sec, targets


def synthesize_celestial_night_scene(
    rng: np.random.Generator,
    variant: int,
) -> tuple[Image.Image, str]:
    """Render diverse 512x288 nocturnal sky, full/crescent moon, lunar crater, and moonlight scenes."""
    w, h = 512, 288
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    kind = variant % 8

    # Base twilight / night sky vertical + radial gradient
    palettes = (
        ((8, 11, 24), (24, 30, 52)),
        ((14, 12, 22), (48, 42, 58)),
        ((6, 14, 28), (18, 38, 68)),
        ((10, 10, 16), (32, 30, 38)),
    )
    top_c, bot_c = palettes[int(rng.integers(0, len(palettes)))]
    t_y = (yy / float(h - 1))[:, :, None]
    sky = (1.0 - t_y) * np.asarray(top_c, dtype=np.float32) + t_y * np.asarray(bot_c, dtype=np.float32)

    # Subtle multi-scale procedural night clouds
    c_low = rng.normal(0.0, 1.0, size=(18, 32)).astype(np.float32)
    cloud_map = np.asarray(
        Image.fromarray(np.clip((c_low + 2.5) * 45.0, 0, 255).astype(np.uint8)).resize(
            (w, h), Image.Resampling.BICUBIC
        ),
        dtype=np.float32,
    ) / 255.0

    # Twinkling starfield on clear/crescent/starry variants
    if kind in (2, 3, 5, 6, 7):
        n_stars = int(rng.integers(45, 130))
        sy = rng.integers(4, int(h * 0.78), size=n_stars)
        sx = rng.integers(4, w - 4, size=n_stars)
        sb = rng.uniform(130.0, 250.0, size=n_stars)
        for y0, x0, br in zip(sy, sx, sb):
            sky[y0, x0] = np.maximum(sky[y0, x0], br)
            if br > 205.0:
                sky[max(0, y0 - 1) : min(h, y0 + 2), max(0, x0 - 1) : min(w, x0 + 2)] += br * 0.28

    # Moon geometry & multi-octave lunar maria/crater surface texture
    if kind == 4:
        rad = float(rng.uniform(125.0, 175.0))
        cx = float(rng.uniform(w * 0.45, w * 0.78))
        cy = float(rng.uniform(h * 0.42, h * 0.68))
    elif kind in (0, 1):
        rad = float(rng.uniform(62.0, 108.0))
        cx = float(rng.uniform(w * 0.24, w * 0.76))
        cy = float(rng.uniform(h * 0.30, h * 0.56))
    else:
        rad = float(rng.uniform(24.0, 56.0))
        cx = float(rng.uniform(w * 0.20, w * 0.80))
        cy = float(rng.uniform(h * 0.18, h * 0.42))

    dist = np.hypot(xx - cx, yy - cy)
    glow_warm = rng.random() < 0.58
    moon_tint = np.asarray([255.0, 246.0, 208.0] if glow_warm else [238.0, 244.0, 255.0], dtype=np.float32)

    # Atmospheric halo / corona around moon
    halo = np.exp(-np.maximum(0.0, dist - rad * 0.82) / (rad * 0.75))[:, :, None]
    sky = sky + halo * moon_tint * float(rng.uniform(0.38, 0.68))
    sky = sky + (cloud_map[:, :, None] - 0.42) * 34.0 * (0.35 + 0.65 * halo)

    # Textured lunar disk (limb brightening/darkening + maria blotches + small craters)
    inside = dist <= rad
    z_sphere = np.sqrt(np.clip(1.0 - (dist / max(1.0, rad)) ** 2, 0.0, 1.0))
    n1 = np.asarray(
        Image.fromarray(rng.integers(0, 255, size=(24, 42), dtype=np.uint8)).resize((w, h), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    n2 = np.asarray(
        Image.fromarray(rng.integers(0, 255, size=(72, 128), dtype=np.uint8)).resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    albedo = np.clip(0.84 + 0.18 * (n1 - 0.5) + 0.12 * (n2 - 0.5), 0.58, 1.06)
    disk_rgb = moon_tint[None, None, :] * (0.76 + 0.26 * z_sphere[:, :, None]) * albedo[:, :, None]

    if kind == 3:
        # Crescent phase shadow mask
        phase_off = rad * float(rng.uniform(0.42, 0.72)) * (1.0 if rng.random() < 0.5 else -1.0)
        shadow_d = np.hypot(xx - (cx + phase_off), yy - (cy - rad * 0.12))
        lit = inside & (shadow_d > rad * 0.92)
        earthshine = inside & (~lit)
        sky[earthshine] = sky[earthshine] * 0.65 + moon_tint * 0.09
        sky[lit] = disk_rgb[lit]
    else:
        sky[inside] = disk_rgb[inside]

    if kind == 2:
        # Drifting semi-transparent night cloud band crossing lower moon
        band = np.clip((cloud_map - 0.48) * 2.4, 0.0, 0.78)[:, :, None]
        sky = sky * (1.0 - 0.55 * band) + np.asarray([36.0, 42.0, 58.0], dtype=np.float32) * 0.55 * band

    img = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    if kind == 1:
        # Glowing full moon with falling pink cherry blossom petals at night
        for _ in range(int(rng.integers(45, 95))):
            px = int(rng.integers(8, w - 8))
            py = int(rng.integers(int(h * 0.30), h - 6))
            pr = int(rng.integers(2, 6))
            col = (255, int(rng.integers(185, 232)), int(rng.integers(205, 242)), int(rng.integers(175, 245)))
            draw.ellipse([px - pr, py - max(1, pr - 1), px + pr, py + max(1, pr - 1)], fill=col)
        caption = "glowing full moon in night sky with falling pink cherry blossom petals"
    elif kind == 2:
        caption = "glowing full moon shining through dark night clouds in night sky"
    elif kind == 3:
        caption = "bright crescent moon and stars in twilight night sky"
    elif kind == 4:
        caption = "close up of glowing cratered full moon surface in dark night sky"
    elif kind == 5:
        # Calm water horizon with shimmering moonlight reflection
        hy = int(h * rng.uniform(0.66, 0.76))
        arr = np.asarray(img, dtype=np.float32).copy()
        top_slice = arr[:hy, :, :]
        reflected = top_slice[::-1, :, :]
        water_h = h - hy
        src_ref = np.asarray(
            Image.fromarray(np.clip(reflected, 0, 255).astype(np.uint8)).resize((w, water_h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        ripples = (np.sin(yy[hy:, :] * 0.65 + rng.normal(0.0, 0.6, size=(water_h, w))) * 10.0)[:, :, None]
        arr[hy:, :, :] = np.clip(src_ref * 0.68 + np.asarray([8.0, 16.0, 30.0]) + ripples, 0, 255)
        img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        caption = "glowing full moon in night sky reflecting over calm dark water"
    elif kind == 6:
        # Silhouetted snowy/dark pine ridge under starry moonlit sky
        base_y = int(h * 0.86)
        pts = [(0, h), (0, base_y)]
        for x_step in range(0, w + 16, 16):
            pts.append((x_step, int(base_y - rng.integers(8, 52))))
        pts.append((w, h))
        draw.polygon(pts, fill=(10, 16, 26, 255))
        caption = "glowing full moon and starry night sky above dark pine trees and mountain ridge"
    elif kind == 7:
        # Rooftop silhouette + warm window under night sky moon
        ry = int(h * 0.74)
        draw.polygon([(0, h), (0, ry + 18), (int(w * 0.36), ry - 12), (int(w * 0.68), ry + 22), (w, ry + 8), (w, h)], fill=(12, 14, 22, 255))
        draw.rectangle([int(w * 0.24), ry + 18, int(w * 0.30), ry + 36], fill=(250, 210, 120, 225))
        caption = "anime night sky with glowing moon above quiet town rooftops"
    else:
        caption = "bright glowing full moon shining in dark night sky"

    return img, caption
