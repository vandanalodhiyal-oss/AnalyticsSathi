"""
AnalyticsSathi Promotional Vertical Video Generator (1080x1920, 30fps, 20s MP4).
Generates crisp SaaS UI motion graphics using Pillow and imageio[ffmpeg].
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def ensure_dependencies() -> None:
    """Install Pillow, numpy, and imageio[ffmpeg] automatically if missing."""
    required = [
        ("PIL", "Pillow"),
        ("numpy", "numpy"),
        ("imageio", "imageio[ffmpeg]"),
        ("imageio_ffmpeg", "imageio[ffmpeg]"),
    ]
    to_install: List[str] = []
    for mod, pkg in required:
        try:
            __import__(mod)
        except ImportError:
            if pkg not in to_install:
                to_install.append(pkg)
    if to_install:
        print(f"Installing missing dependencies: {', '.join(to_install)} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *to_install])


ensure_dependencies()

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration & Palette
# ---------------------------------------------------------------------------
WIDTH = 1080
HEIGHT = 1920
FPS = 30
DURATION = 20.0
TOTAL_FRAMES = int(FPS * DURATION)  # 600 frames

BASE_DIR = Path(r"C:\analystsathi")
OUTPUT_PATH = BASE_DIR / "analytics_sathi_ad.mp4"
LOGO_CLEAN_PATH = BASE_DIR / "logo_clean.png"
LOGO_FALLBACK_PATH = BASE_DIR / "logo.jpeg"

BLACK = (0, 0, 0)
NAVY = (11, 17, 32)          # #0b1120
CARD = (17, 24, 39)          # #111827
CARD_INNER = (15, 23, 42)    # #0f172a
CODE_BG = (9, 13, 22)        # #090d16
CARD_ELEVATED = (30, 41, 59) # #1e293b
BORDER = (51, 65, 85)        # #334155
BLUE = (37, 99, 235)         # #2563eb
BLUE_MID = (59, 130, 246)    # #3b82f6
BLUE_LIGHT = (96, 165, 250)  # #60a5fa
BLUE_DARK = (30, 58, 138)    # #1e3a8a
TEXT_WHITE = (248, 250, 252) # #f8fafc
TEXT_SUB = (203, 213, 225)   # #cbd5e1
TEXT_MUTED = (148, 163, 184) # #94a3b8
TEXT_DIM = (100, 116, 139)   # #64748b
GREEN = (16, 185, 129)       # #10b981
GREEN_DARK = (6, 78, 59)     # #064e3b
CYAN = (56, 189, 248)        # #38bdf8
AMBER = (251, 191, 36)       # #fbbf24

# Scene boundaries (start_s, end_s)
SCENES = [
    (0.0, 3.0),   # Scene 1: Intro
    (3.0, 6.0),   # Scene 2: Upload Your Data
    (6.0, 10.0),  # Scene 3: 12-Step Guided Workflow
    (10.0, 14.0), # Scene 4: Split Output (SQL + Bar Chart + Badges)
    (14.0, 17.0), # Scene 5: Mode & Honest Mentor Cards
    (17.0, 20.0), # Scene 6: Outro
]
TRANSITION_S = 0.25


# ---------------------------------------------------------------------------
# Easing & Math Helpers
# ---------------------------------------------------------------------------
def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = clamp(t)
    if t < 0.5:
        return 4.0 * t * t * t
    return 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = clamp(t)
    return (
        int(round(lerp(c1[0], c2[0], t))),
        int(round(lerp(c1[1], c2[1], t))),
        int(round(lerp(c1[2], c2[2], t))),
    )


def apply_alpha(color: Tuple[int, int, int], alpha: float) -> Tuple[int, int, int, int]:
    return (color[0], color[1], color[2], int(round(clamp(alpha) * 255)))


# ---------------------------------------------------------------------------
# Fonts & Pre-rendered Assets
# ---------------------------------------------------------------------------
class AssetCache:
    def __init__(self) -> None:
        self.fonts: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
        self.font_paths = self._discover_fonts()
        self.logo_rgba = self._load_logo()
        self.logo_cache: Dict[int, Image.Image] = {}
        self.glow_blue_lg = self._make_radial_glow(920, BLUE, 0.34)
        self.glow_blue_md = self._make_radial_glow(660, BLUE_MID, 0.26)
        self.navy_bg = self._make_navy_backdrop()
        self.black_bg = Image.new("RGBA", (WIDTH, HEIGHT), (*BLACK, 255))

    @staticmethod
    def _discover_fonts() -> Dict[str, str]:
        win_fonts = Path(r"C:\Windows\Fonts")
        candidates = {
            "bold": [win_fonts / "segoeuib.ttf", win_fonts / "arialbd.ttf"],
            "semibold": [win_fonts / "seguisb.ttf", win_fonts / "segoeuib.ttf", win_fonts / "arialbd.ttf"],
            "regular": [win_fonts / "segoeui.ttf", win_fonts / "arial.ttf"],
            "light": [win_fonts / "segoeuisl.ttf", win_fonts / "segoeui.ttf"],
            "mono": [win_fonts / "consolab.ttf", win_fonts / "consola.ttf"],
            "symbol": [win_fonts / "seguisym.ttf", win_fonts / "segoeui.ttf"],
        }
        resolved: Dict[str, str] = {}
        for key, paths in candidates.items():
            for p in paths:
                if p.exists():
                    resolved[key] = str(p)
                    break
        return resolved

    def font(self, weight: str, size: int) -> ImageFont.FreeTypeFont:
        key = (weight, size)
        if key not in self.fonts:
            path = self.font_paths.get(weight) or self.font_paths.get("regular")
            if path:
                self.fonts[key] = ImageFont.truetype(path, size)
            else:
                self.fonts[key] = ImageFont.load_default()
        return self.fonts[key]

    @staticmethod
    def _load_logo() -> Image.Image:
        path = LOGO_CLEAN_PATH if LOGO_CLEAN_PATH.exists() else LOGO_FALLBACK_PATH
        if not path.exists():
            # Fallback geometric vector logo if neither file exists
            img = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            d.ellipse((16, 16, 496, 496), outline=(248, 250, 252, 255), width=22)
            d.rounded_rectangle((128, 260, 196, 370), radius=14, outline=(248, 250, 252, 255), width=14)
            d.rounded_rectangle((222, 200, 290, 370), radius=14, outline=(248, 250, 252, 255), width=14)
            d.rounded_rectangle((316, 140, 384, 370), radius=14, outline=(248, 250, 252, 255), width=14)
            return img

        img = Image.open(path).convert("RGBA")
        if path.suffix.lower() in {".jpg", ".jpeg"}:
            # Make dark background transparent for jpeg fallback
            arr = np.array(img)
            lum = arr[..., :3].max(axis=2)
            alpha = np.clip((lum.astype(np.float32) - 20.0) * 3.0, 0, 255).astype(np.uint8)
            arr[..., 3] = alpha
            img = Image.fromarray(arr, mode="RGBA")
            # Circular mask
            mask = Image.new("L", img.size, 0)
            ImageDraw.Draw(mask).ellipse((0, 0, img.width, img.height), fill=255)
            img.putalpha(mask)
        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)
        return img

    def get_logo(self, size_px: int) -> Image.Image:
        size_px = max(16, int(round(size_px)))
        if size_px not in self.logo_cache:
            # Square fit maintaining aspect ratio
            w, h = self.logo_rgba.size
            scale = size_px / max(w, h)
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            resized = self.logo_rgba.resize((nw, nh), Image.Resampling.LANCZOS)
            canvas = Image.new("RGBA", (size_px, size_px), (0, 0, 0, 0))
            canvas.paste(resized, ((size_px - nw) // 2, (size_px - nh) // 2), resized)
            self.logo_cache[size_px] = canvas
        return self.logo_cache[size_px]

    @staticmethod
    def _make_radial_glow(diameter: int, color: Tuple[int, int, int], max_alpha: float) -> Image.Image:
        r = diameter / 2.0
        y, x = np.ogrid[:diameter, :diameter]
        dist = np.sqrt((x - r + 0.5) ** 2 + (y - r + 0.5) ** 2) / r
        falloff = np.exp(-3.4 * (dist ** 2)) * np.clip(1.0 - dist, 0.0, 1.0)
        alpha = np.clip(falloff * max_alpha * 255.0, 0, 255).astype(np.uint8)
        arr = np.zeros((diameter, diameter, 4), dtype=np.uint8)
        arr[..., 0] = color[0]
        arr[..., 1] = color[1]
        arr[..., 2] = color[2]
        arr[..., 3] = alpha
        return Image.fromarray(arr, mode="RGBA")

    def _make_navy_backdrop(self) -> Image.Image:
        bg = Image.new("RGBA", (WIDTH, HEIGHT), (*NAVY, 255))
        # Subtle top ambient SaaS blue glow + subtle bottom glow
        top_glow = self._make_radial_glow(1300, BLUE, 0.16)
        bot_glow = self._make_radial_glow(1100, BLUE_DARK, 0.22)
        bg.alpha_composite(top_glow, (WIDTH // 2 - 650, -340))
        bg.alpha_composite(bot_glow, (WIDTH // 2 - 550, HEIGHT - 620))
        # Crisp subtle dot grid on navy background
        d = ImageDraw.Draw(bg)
        dot_color = (30, 41, 59, 120)
        for gx in range(54, WIDTH, 72):
            for gy in range(210, HEIGHT - 120, 72):
                d.ellipse((gx - 1, gy - 1, gx + 1, gy + 1), fill=dot_color)
        return bg


# ---------------------------------------------------------------------------
# Crisp UI Drawing Primitives (RGBA-aware)
# ---------------------------------------------------------------------------
def paste_centered(base: Image.Image, overlay: Image.Image, cx: int, cy: int, alpha: float = 1.0) -> None:
    if alpha <= 0.005:
        return
    if alpha < 0.999:
        ov = overlay.copy()
        r, g, b, a = ov.split()
        a = a.point(lambda p: int(p * alpha))
        ov = Image.merge("RGBA", (r, g, b, a))
    else:
        ov = overlay
    x = int(round(cx - ov.width / 2))
    y = int(round(cy - ov.height / 2))
    base.alpha_composite(ov, (x, y))


def draw_text_centered(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int, int],
) -> Tuple[int, int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    tx = cx - tw / 2 - bbox[0]
    ty = y - bbox[1]
    draw.text((tx, ty), text, font=font, fill=fill)
    return (int(tx), int(y), int(tw), int(bbox[3] - bbox[1]))


def draw_text_with_symbol(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    segments: List[Tuple[str, ImageFont.FreeTypeFont, Tuple[int, int, int, int]]],
    centered_x: float | None = None,
) -> None:
    """Draw multi-segment text (switching font cleanly for ✓ or colored tokens)."""
    widths = []
    min_top = 0
    for txt, fnt, _ in segments:
        b = draw.textbbox((0, 0), txt, font=fnt)
        widths.append(b[2] - b[0])
        min_top = min(min_top, b[1])
    total_w = sum(widths)
    cur_x = (centered_x - total_w / 2.0) if centered_x is not None else x
    for (txt, fnt, col), w in zip(segments, widths):
        b = draw.textbbox((0, 0), txt, font=fnt)
        draw.text((cur_x - b[0], y), txt, font=fnt, fill=col)
        cur_x += w + 2


def draw_dashed_rounded_rect(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int, int, int],
    radius: int,
    color: Tuple[int, int, int, int],
    width: int = 3,
    dash_len: int = 16,
    gap_len: int = 12,
) -> None:
    x0, y0, x1, y1 = xy
    step = dash_len + gap_len
    # Top and bottom edges
    for x in range(x0 + radius, x1 - radius, step):
        ex = min(x + dash_len, x1 - radius)
        draw.line((x, y0, ex, y0), fill=color, width=width)
        draw.line((x, y1, ex, y1), fill=color, width=width)
    # Left and right edges
    for y in range(y0 + radius, y1 - radius, step):
        ey = min(y + dash_len, y1 - radius)
        draw.line((x0, y, x0, ey), fill=color, width=width)
        draw.line((x1, y, x1, ey), fill=color, width=width)
    # Corner arcs
    d = radius * 2
    draw.arc((x0, y0, x0 + d, y0 + d), 180, 270, fill=color, width=width)
    draw.arc((x1 - d, y0, x1, y0 + d), 270, 360, fill=color, width=width)
    draw.arc((x0, y1 - d, x0 + d, y1), 90, 180, fill=color, width=width)
    draw.arc((x1 - d, y1 - d, x1, y1), 0, 90, fill=color, width=width)


def draw_vector_check(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    size: float,
    color: Tuple[int, int, int, int],
    width: int = 5,
) -> None:
    p1 = (cx - size * 0.42, cy + size * 0.04)
    p2 = (cx - size * 0.10, cy + size * 0.36)
    p3 = (cx + size * 0.46, cy - size * 0.32)
    draw.line([p1, p2, p3], fill=color, width=width, joint="curve")


def draw_pill(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    bg_color: Tuple[int, int, int, int],
    text_color: Tuple[int, int, int, int],
    border_color: Tuple[int, int, int, int] | None = None,
    pad_x: int = 28,
    pad_y: int = 12,
    centered: bool = True,
) -> Tuple[int, int, int, int]:
    b = draw.textbbox((0, 0), text, font=font)
    tw, th = b[2] - b[0], b[3] - b[1]
    pw, ph = tw + pad_x * 2, th + pad_y * 2 + 4
    x0 = int(round(cx - pw / 2)) if centered else int(round(cx))
    y0 = int(round(y))
    x1, y1 = x0 + pw, y0 + ph
    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=ph // 2,
        fill=bg_color,
        outline=border_color,
        width=2 if border_color else 0,
    )
    tx = x0 + pad_x - b[0]
    ty = y0 + (ph - th) / 2 - b[1]
    draw.text((tx, ty), text, font=font, fill=text_color)
    return (x0, y0, x1, y1)


def draw_card(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int, int, int],
    alpha: float,
    radius: int = 32,
    fill: Tuple[int, int, int] = CARD,
    border: Tuple[int, int, int] = CARD_ELEVATED,
    top_accent: bool = True,
) -> None:
    x0, y0, x1, y1 = xy
    # Subtle drop shadow
    draw.rounded_rectangle(
        (x0 + 4, y0 + 14, x1 + 4, y1 + 18),
        radius=radius,
        fill=(0, 0, 0, int(130 * alpha)),
    )
    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=radius,
        fill=apply_alpha(fill, 0.96 * alpha),
        outline=apply_alpha(border, alpha),
        width=2,
    )
    if top_accent:
        draw.rounded_rectangle(
            (x0 + 48, y0, x1 - 48, y0 + 5),
            radius=3,
            fill=apply_alpha(BLUE, alpha),
        )


def draw_chrome_header(
    frame: Image.Image,
    assets: AssetCache,
    global_t: float,
    badge_text: str,
    alpha: float = 1.0,
) -> None:
    """Consistent sleek SaaS top bar for UI scenes 2-5."""
    d = ImageDraw.Draw(frame)
    # Top progress bar
    prog = clamp(global_t / DURATION)
    d.rectangle((0, 0, WIDTH, 6), fill=apply_alpha(CARD_ELEVATED, 0.9))
    d.rectangle((0, 0, int(WIDTH * prog), 6), fill=apply_alpha(BLUE, 1.0))

    # Mini brand mark on top-left (safe zone y=110)
    mini_logo = assets.get_logo(58)
    paste_centered(frame, mini_logo, 102, 134, alpha=alpha)
    d = ImageDraw.Draw(frame)
    d.text((146, 111), "AnalyticsSathi", font=assets.font("bold", 34), fill=apply_alpha(TEXT_WHITE, alpha))

    # Right pill
    f_pill = assets.font("semibold", 22)
    b = d.textbbox((0, 0), badge_text, font=f_pill)
    pw = (b[2] - b[0]) + 40
    draw_pill(
        d,
        WIDTH - 70 - pw,
        109,
        badge_text,
        f_pill,
        bg_color=apply_alpha(CARD_ELEVATED, 0.9 * alpha),
        text_color=apply_alpha(BLUE_LIGHT, alpha),
        border_color=apply_alpha(BORDER, 0.8 * alpha),
        pad_x=20,
        pad_y=10,
        centered=False,
    )


# ---------------------------------------------------------------------------
# Scene Renderers
# ---------------------------------------------------------------------------
def render_scene_1(assets: AssetCache, t_local: float, global_t: float) -> Image.Image:
    """Scene 1 (0-3s): Pure black, glowing zooming logo + AnalyticsSathi + subtitle."""
    frame = assets.black_bg.copy()

    # Smooth zoom-in & breathe
    zoom_p = ease_out_cubic(t_local / 1.15)
    breathe = 1.0 + 0.03 * math.sin(clamp((t_local - 1.0) / 2.0) * math.pi * 0.5)
    scale = lerp(0.76, 1.0, zoom_p) * breathe
    logo_size = int(round(360 * scale))
    logo_alpha = ease_out_cubic(t_local / 0.55)

    # Glow behind logo
    glow_alpha = ease_out_cubic(t_local / 0.8) * (0.85 + 0.15 * math.sin(t_local * 3.0))
    paste_centered(frame, assets.glow_blue_lg, WIDTH // 2, 740, alpha=glow_alpha)
    paste_centered(frame, assets.get_logo(logo_size), WIDTH // 2, 740, alpha=logo_alpha)

    d = ImageDraw.Draw(frame)
    # Bold "AnalyticsSathi"
    title_p = ease_out_cubic((t_local - 0.35) / 0.7)
    title_y = lerp(1070, 1015, title_p)
    draw_text_centered(
        d,
        WIDTH // 2,
        title_y,
        "AnalyticsSathi",
        assets.font("bold", 94),
        apply_alpha(TEXT_WHITE, title_p),
    )

    # Subtitle "Your AI Data Analyst Mentor"
    sub_p = ease_out_cubic((t_local - 0.70) / 0.7)
    sub_y = lerp(1185, 1142, sub_p)
    draw_text_centered(
        d,
        WIDTH // 2,
        sub_y,
        "Your AI Data Analyst Mentor",
        assets.font("semibold", 42),
        apply_alpha(BLUE_LIGHT, sub_p),
    )

    # Expanding crisp blue accent line
    line_p = ease_out_cubic((t_local - 0.95) / 0.65)
    half_w = int(round(160 * line_p))
    if half_w > 2:
        d.rounded_rectangle(
            (WIDTH // 2 - half_w, 1235, WIDTH // 2 + half_w, 1241),
            radius=3,
            fill=apply_alpha(BLUE, line_p),
        )
    return frame


def render_scene_2(assets: AssetCache, t_local: float, global_t: float) -> Image.Image:
    """Scene 2 (3-6s): Dark navy UI card '1. Upload Your Data' + DuckDB dropzone."""
    frame = assets.navy_bg.copy()
    draw_chrome_header(frame, assets, global_t, "STEP 01  •  INGESTION")

    card_p = ease_out_cubic(t_local / 0.55)
    offset_y = int(round(lerp(100, 0, card_p)))

    d = ImageDraw.Draw(frame)
    cx0, cy0, cx1, cy1 = 76, 360 + offset_y, 1004, 1520 + offset_y
    draw_card(d, (cx0, cy0, cx1, cy1), alpha=card_p, radius=36)

    # Step Eyebrow Pill
    draw_pill(
        d,
        cx0 + 56,
        cy0 + 56,
        "DATA INGESTION",
        assets.font("bold", 23),
        bg_color=apply_alpha(BLUE_DARK, 0.75 * card_p),
        text_color=apply_alpha(BLUE_LIGHT, card_p),
        border_color=apply_alpha(BLUE, 0.65 * card_p),
        pad_x=22,
        pad_y=9,
        centered=False,
    )

    # Headline: 1. Upload Your Data
    d.text(
        (cx0 + 56, cy0 + 132),
        "1. Upload Your Data",
        font=assets.font("bold", 60),
        fill=apply_alpha(TEXT_WHITE, card_p),
    )
    d.text(
        (cx0 + 56, cy0 + 216),
        "Drop CSV, Excel, or Parquet for instant SQL profiling",
        font=assets.font("regular", 30),
        fill=apply_alpha(TEXT_MUTED, card_p),
    )

    # Dropzone Card
    dz_p = ease_out_cubic((t_local - 0.20) / 0.50)
    dx0, dy0, dx1, dy1 = cx0 + 56, cy0 + 310, cx1 - 56, cy0 + 820
    d.rounded_rectangle(
        (dx0, dy0, dx1, dy1),
        radius=26,
        fill=apply_alpha(CARD_INNER, 0.95 * dz_p),
    )
    # Progress transitions border from blue to emerald once loaded
    load_p = ease_in_out_cubic((t_local - 0.55) / 1.05)
    loaded = load_p >= 0.99
    dz_border_col = lerp_color(BLUE, GREEN, clamp((load_p - 0.85) / 0.15))
    draw_dashed_rounded_rect(
        d,
        (dx0, dy0, dx1, dy1),
        radius=26,
        color=apply_alpha(dz_border_col, 0.85 * dz_p),
        width=3,
    )

    # File Badge Icon in center of dropzone
    icon_cx, icon_cy = WIDTH // 2, dy0 + 145
    icon_col = GREEN if loaded else BLUE
    d.rounded_rectangle(
        (icon_cx - 64, icon_cy - 64, icon_cx + 64, icon_cy + 64),
        radius=24,
        fill=apply_alpha(icon_col, 0.18 * dz_p),
        outline=apply_alpha(icon_col, 0.75 * dz_p),
        width=3,
    )
    if loaded:
        draw_vector_check(d, icon_cx, icon_cy, 54, apply_alpha(GREEN, dz_p), width=7)
    else:
        # Clean upload arrow + tray
        d.line((icon_cx, icon_cy + 22, icon_cx, icon_cy - 24), fill=apply_alpha(BLUE_LIGHT, dz_p), width=6)
        d.line(
            [(icon_cx - 18, icon_cy - 6), (icon_cx, icon_cy - 24), (icon_cx + 18, icon_cy - 6)],
            fill=apply_alpha(BLUE_LIGHT, dz_p),
            width=6,
            joint="curve",
        )
        d.line((icon_cx - 24, icon_cy + 28, icon_cx + 24, icon_cy + 28), fill=apply_alpha(BLUE_LIGHT, dz_p), width=6)

    # Filename badge
    draw_text_centered(
        d,
        WIDTH // 2,
        dy0 + 240,
        "sales_data.csv",
        assets.font("bold", 42),
        apply_alpha(TEXT_WHITE, dz_p),
    )

    # Animated Progress Bar inside dropzone
    bar_x0, bar_y0, bar_x1, bar_y1 = dx0 + 70, dy0 + 318, dx1 - 70, dy0 + 336
    d.rounded_rectangle((bar_x0, bar_y0, bar_x1, bar_y1), radius=9, fill=apply_alpha(CARD_ELEVATED, dz_p))
    fill_w = int(round((bar_x1 - bar_x0) * load_p))
    if fill_w > 12:
        bar_col = lerp_color(BLUE, GREEN, clamp((load_p - 0.88) / 0.12))
        d.rounded_rectangle((bar_x0, bar_y0, bar_x0 + fill_w, bar_y1), radius=9, fill=apply_alpha(bar_col, dz_p))

    # Required status text: "sales_data.csv • Loaded into DuckDB ✓"
    status_p = ease_out_cubic((t_local - 1.45) / 0.45)
    if status_p > 0.01:
        draw_text_with_symbol(
            d,
            0,
            dy0 + 388,
            [
                ("sales_data.csv • Loaded into DuckDB ", assets.font("semibold", 32), apply_alpha(TEXT_WHITE, status_p)),
                ("✓", assets.font("symbol", 34), apply_alpha(GREEN, status_p)),
            ],
            centered_x=WIDTH // 2,
        )
    else:
        pct = int(round(load_p * 100))
        draw_text_centered(
            d,
            WIDTH // 2,
            dy0 + 388,
            f"Ingesting into DuckDB... {pct}%",
            assets.font("semibold", 30),
            apply_alpha(BLUE_LIGHT, dz_p),
        )

    # Bottom Stats Strip inside Card
    stats_p = ease_out_cubic((t_local - 1.65) / 0.45)
    stats = [("12,480", "Rows Indexed"), ("9", "Schema Columns"), ("96 / 100", "Data Health")]
    box_w = 248
    gap = 22
    start_sx = WIDTH // 2 - (box_w * 3 + gap * 2) // 2
    sy0, sy1 = cy0 + 880, cy0 + 1055
    for idx, (val, lbl) in enumerate(stats):
        bx0 = start_sx + idx * (box_w + gap)
        bx1 = bx0 + box_w
        d.rounded_rectangle(
            (bx0, sy0, bx1, sy1),
            radius=22,
            fill=apply_alpha(CARD_INNER, 0.9 * stats_p),
            outline=apply_alpha(CARD_ELEVATED, stats_p),
            width=2,
        )
        val_col = GREEN if idx == 2 else TEXT_WHITE
        draw_text_centered(d, (bx0 + bx1) / 2, sy0 + 36, val, assets.font("bold", 38), apply_alpha(val_col, stats_p))
        draw_text_centered(d, (bx0 + bx1) / 2, sy0 + 100, lbl, assets.font("regular", 23), apply_alpha(TEXT_MUTED, stats_p))

    return frame


def render_scene_3(assets: AssetCache, t_local: float, global_t: float) -> Image.Image:
    """Scene 3 (6-10s): '2. 12-Step Guided Workflow' + Step 7 highlight + 'Run This Step'."""
    frame = assets.navy_bg.copy()
    draw_chrome_header(frame, assets, global_t, "STEP 02  •  GUIDED FLOW")

    card_p = ease_out_cubic(t_local / 0.55)
    offset_y = int(round(lerp(90, 0, card_p)))

    d = ImageDraw.Draw(frame)
    cx0, cy0, cx1, cy1 = 76, 270 + offset_y, 1004, 1650 + offset_y
    draw_card(d, (cx0, cy0, cx1, cy1), alpha=card_p, radius=36)

    # Header inside card
    draw_pill(
        d,
        cx0 + 52,
        cy0 + 48,
        "STRUCTURED ROADMAP",
        assets.font("bold", 22),
        bg_color=apply_alpha(BLUE_DARK, 0.75 * card_p),
        text_color=apply_alpha(BLUE_LIGHT, card_p),
        border_color=apply_alpha(BLUE, 0.65 * card_p),
        pad_x=22,
        pad_y=8,
        centered=False,
    )
    d.text((cx0 + 52, cy0 + 116), "2. 12-Step Guided Workflow", font=assets.font("bold", 54), fill=apply_alpha(TEXT_WHITE, card_p))

    # Progress bar: Step 7 of 12
    d.text((cx0 + 52, cy0 + 196), "Workflow Progress", font=assets.font("regular", 26), fill=apply_alpha(TEXT_MUTED, card_p))
    d.text((cx1 - 155, cy0 + 196), "7 / 12 Steps", font=assets.font("bold", 26), fill=apply_alpha(BLUE_LIGHT, card_p))
    pb_x0, pb_y0, pb_x1, pb_y1 = cx0 + 52, cy0 + 238, cx1 - 52, cy0 + 252
    d.rounded_rectangle((pb_x0, pb_y0, pb_x1, pb_y1), radius=7, fill=apply_alpha(CARD_ELEVATED, card_p))
    pb_prog = ease_out_cubic((t_local - 0.15) / 0.9) * (7.0 / 12.0)
    d.rounded_rectangle(
        (pb_x0, pb_y0, pb_x0 + int((pb_x1 - pb_x0) * pb_prog), pb_y1),
        radius=7,
        fill=apply_alpha(BLUE, card_p),
    )

    # Step List (Steps 4 to 9)
    steps = [
        (4, "Step 4: Tool Selection", "done"),
        (5, "Step 5: Data Cleaning", "done"),
        (6, "Step 6: Feature Creation", "done"),
        (7, "Step 7: Exploratory Data Analysis", "active"),
        (8, "Step 8: Visualization & Charts", "pending"),
        (9, "Step 9: Key Insights", "pending"),
    ]

    # Highlight animation sweeps in around 0.8s..1.4s
    hl_p = ease_out_cubic((t_local - 0.75) / 0.65)
    pulse = 0.5 + 0.5 * math.sin(max(0.0, t_local - 1.3) * 4.5)

    list_y = cy0 + 290
    row_h = 122
    row_gap = 18

    for idx, (num, label, state) in enumerate(steps):
        item_p = ease_out_cubic((t_local - 0.15 - idx * 0.08) / 0.45)
        ry0 = list_y + idx * (row_h + row_gap) + int(round(lerp(24, 0, item_p)))
        ry1 = ry0 + row_h
        rx0, rx1 = cx0 + 52, cx1 - 52

        if state == "active":
            bg_col = lerp_color(CARD_INNER, (23, 37, 84), hl_p)
            border_col = lerp_color(CARD_ELEVATED, BLUE_MID, hl_p)
            border_w = 3 if hl_p > 0.3 else 2
            # Subtle outer glow for Step 7
            if hl_p > 0.1:
                glow_a = (0.28 + 0.14 * pulse) * hl_p * item_p
                d.rounded_rectangle(
                    (rx0 - 6, ry0 - 6, rx1 + 6, ry1 + 6),
                    radius=26,
                    outline=apply_alpha(BLUE_LIGHT, glow_a),
                    width=5,
                )
        else:
            bg_col = CARD_INNER
            border_col = CARD_ELEVATED
            border_w = 2

        d.rounded_rectangle(
            (rx0, ry0, rx1, ry1),
            radius=22,
            fill=apply_alpha(bg_col, 0.96 * item_p),
            outline=apply_alpha(border_col, item_p),
            width=border_w,
        )

        if state == "active" and hl_p > 0.05:
            # Left vertical blue accent bar
            d.rounded_rectangle(
                (rx0, ry0 + 16, rx0 + 8, ry1 - 16),
                radius=4,
                fill=apply_alpha(BLUE_LIGHT, hl_p * item_p),
            )

        # Status circle on left
        scx, scy = rx0 + 52, (ry0 + ry1) // 2
        if state == "done":
            d.ellipse((scx - 22, scy - 22, scx + 22, scy + 22), fill=apply_alpha(GREEN_DARK, item_p), outline=apply_alpha(GREEN, item_p), width=2)
            draw_vector_check(d, scx, scy, 24, apply_alpha(GREEN, item_p), width=4)
            txt_col = TEXT_SUB
        elif state == "active":
            circ_col = lerp_color(CARD_ELEVATED, BLUE, hl_p)
            d.ellipse((scx - 24, scy - 24, scx + 24, scy + 24), fill=apply_alpha(circ_col, item_p))
            draw_text_centered(d, scx, scy - 17, "7", assets.font("bold", 26), apply_alpha(TEXT_WHITE, item_p))
            txt_col = TEXT_WHITE
        else:
            d.ellipse((scx - 22, scy - 22, scx + 22, scy + 22), outline=apply_alpha(BORDER, item_p), width=2)
            draw_text_centered(d, scx, scy - 16, str(num), assets.font("semibold", 24), apply_alpha(TEXT_DIM, item_p))
            txt_col = TEXT_MUTED

        # Step title text
        f_step = assets.font("bold" if state == "active" else "semibold", 30 if state == "active" else 28)
        d.text((rx0 + 96, ry0 + (42 if state != "active" else 28)), label, font=f_step, fill=apply_alpha(txt_col, item_p))

        if state == "active":
            sub_col = lerp_color(TEXT_MUTED, BLUE_LIGHT, hl_p)
            d.text((rx0 + 96, ry0 + 68), "Distributions, trends & segment anomalies", font=assets.font("regular", 23), fill=apply_alpha(sub_col, item_p))
            if hl_p > 0.4:
                draw_pill(
                    d,
                    rx1 - 140,
                    ry0 + 39,
                    "ACTIVE",
                    assets.font("bold", 19),
                    bg_color=apply_alpha(BLUE, 0.9 * hl_p * item_p),
                    text_color=apply_alpha(TEXT_WHITE, hl_p * item_p),
                    pad_x=18,
                    pad_y=7,
                    centered=False,
                )

    # Blue CTA Button: "Run This Step"
    btn_p = ease_out_cubic((t_local - 1.15) / 0.5)
    # Subtle press/click animation around t_local=2.8..3.3
    click_t = clamp((t_local - 2.75) / 0.25)
    click_rel = clamp((t_local - 3.00) / 0.25)
    press_scale = 1.0 - 0.03 * math.sin(click_t * math.pi) if t_local < 3.15 else 1.0
    btn_bright = 0.35 * (1.0 - click_rel) if t_local >= 2.75 else 0.0

    bw = int(round(780 * press_scale))
    bh = int(round(104 * press_scale))
    bx0 = WIDTH // 2 - bw // 2
    by0 = cy1 - 156 + int(round((104 - bh) / 2))
    bx1, by1 = bx0 + bw, by0 + bh

    btn_col = lerp_color(BLUE, BLUE_MID, clamp(0.25 * pulse + btn_bright))
    if btn_p > 0.05:
        # Subtle glow behind button
        d.rounded_rectangle(
            (bx0 - 6, by0 - 6, bx1 + 6, by1 + 6),
            radius=28,
            outline=apply_alpha(BLUE_LIGHT, 0.35 * btn_p),
            width=4,
        )
        d.rounded_rectangle((bx0, by0, bx1, by1), radius=24, fill=apply_alpha(btn_col, btn_p))
        draw_text_centered(
            d,
            WIDTH // 2,
            by0 + 28,
            "Run This Step",
            assets.font("bold", 38),
            apply_alpha(TEXT_WHITE, btn_p),
        )

    return frame


def render_scene_4(assets: AssetCache, t_local: float, global_t: float) -> Image.Image:
    """Scene 4 (10-14s): Split output card (SQL query box + growing blue bar chart + tool badges)."""
    frame = assets.navy_bg.copy()
    draw_chrome_header(frame, assets, global_t, "LIVE EXECUTION")

    top_p = ease_out_cubic(t_local / 0.50)
    bot_p = ease_out_cubic((t_local - 0.25) / 0.55)
    d = ImageDraw.Draw(frame)

    # ---- TOP CARD: Crisp SQL Query Box ----
    ty0 = 260 + int(round(lerp(60, 0, top_p)))
    ty1 = ty0 + 470
    tx0, tx1 = 72, 1008
    draw_card(d, (tx0, ty0, tx1, ty1), alpha=top_p, radius=32)

    # SQL Header Row
    draw_pill(
        d,
        tx0 + 44,
        ty0 + 38,
        "DUCKDB SQL",
        assets.font("bold", 21),
        bg_color=apply_alpha(BLUE_DARK, 0.85 * top_p),
        text_color=apply_alpha(BLUE_LIGHT, top_p),
        border_color=apply_alpha(BLUE, 0.65 * top_p),
        pad_x=20,
        pad_y=8,
        centered=False,
    )
    draw_text_with_symbol(
        d,
        tx1 - 265,
        ty0 + 44,
        [
            ("Executed in 12ms ", assets.font("semibold", 24), apply_alpha(GREEN, top_p)),
            ("✓", assets.font("symbol", 26), apply_alpha(GREEN, top_p)),
        ],
    )

    # Code Box
    cx0, cy0, cx1, cy1 = tx0 + 44, ty0 + 114, tx1 - 44, ty0 + 422
    d.rounded_rectangle(
        (cx0, cy0, cx1, cy1),
        radius=20,
        fill=apply_alpha(CODE_BG, 0.98 * top_p),
        outline=apply_alpha(CARD_ELEVATED, top_p),
        width=2,
    )

    f_code = assets.font("mono", 28)
    sql_lines = [
        [("SELECT ", BLUE_LIGHT), ("region, ", TEXT_WHITE), ("SUM", CYAN), ("(sales) ", TEXT_WHITE), ("AS ", BLUE_LIGHT), ("revenue", TEXT_SUB)],
        [("FROM ", BLUE_LIGHT), ("sales_data", AMBER)],
        [("GROUP BY ", BLUE_LIGHT), ("region", TEXT_WHITE)],
        [("ORDER BY ", BLUE_LIGHT), ("revenue ", TEXT_WHITE), ("DESC", BLUE_LIGHT), (";", TEXT_MUTED)],
    ]
    for li, tokens in enumerate(sql_lines):
        line_p = ease_out_cubic((t_local - 0.20 - li * 0.14) / 0.35)
        if line_p <= 0.01:
            continue
        ly = cy0 + 44 + li * 62
        # Line number
        d.text((cx0 + 26, ly), str(li + 1), font=f_code, fill=apply_alpha(TEXT_DIM, line_p * top_p))
        cur_x = cx0 + 72
        for tok_txt, tok_col in tokens:
            d.text((cur_x, ly), tok_txt, font=f_code, fill=apply_alpha(tok_col, line_p * top_p))
            tb = d.textbbox((0, 0), tok_txt, font=f_code)
            cur_x += tb[2] - tb[0]

    # ---- BOTTOM CARD: Animated Growing Blue Bar Chart ----
    by0 = 775 + int(round(lerp(80, 0, bot_p)))
    by1 = by0 + 675
    draw_card(d, (tx0, by0, tx1, by1), alpha=bot_p, radius=32)

    d.text((tx0 + 44, by0 + 40), "Revenue by Region", font=assets.font("bold", 40), fill=apply_alpha(TEXT_WHITE, bot_p))
    d.text((tx0 + 44, by0 + 96), "Live DuckDB aggregation  •  Q1–Q4 Sales", font=assets.font("regular", 24), fill=apply_alpha(TEXT_MUTED, bot_p))

    # Chart Plot Area
    px0, py0, px1, py1 = tx0 + 130, by0 + 175, tx1 - 56, by1 - 95
    f_axis = assets.font("regular", 22)
    for frac, lbl in [(0.0, "$0"), (0.333, "$100K"), (0.666, "$200K"), (1.0, "$300K")]:
        gy = int(round(py1 - frac * (py1 - py0)))
        d.line((px0, gy, px1, gy), fill=apply_alpha(CARD_ELEVATED, 0.9 * bot_p), width=2)
        b_lbl = d.textbbox((0, 0), lbl, font=f_axis)
        d.text((px0 - 18 - (b_lbl[2] - b_lbl[0]), gy - 14), lbl, font=f_axis, fill=apply_alpha(TEXT_DIM, bot_p))

    bars = [
        ("North", 284, 284 / 300.0),
        ("West", 238, 238 / 300.0),
        ("East", 192, 192 / 300.0),
        ("South", 148, 148 / 300.0),
    ]
    bar_w = 112
    slot_w = (px1 - px0) / len(bars)

    for bi, (region, val_k, ratio) in enumerate(bars):
        grow_p = ease_out_cubic((t_local - 0.70 - bi * 0.16) / 1.05)
        bar_cx = px0 + slot_w * (bi + 0.5)
        bx_left = int(round(bar_cx - bar_w / 2))
        bx_right = bx_left + bar_w
        max_h = (py1 - py0) * ratio
        cur_h = max_h * grow_p
        top_y = int(round(py1 - cur_h))

        if cur_h > 10:
            # Crisp blue bar + brighter top edge highlight
            bar_col = BLUE if bi > 0 else BLUE_MID
            d.rounded_rectangle((bx_left, top_y, bx_right, py1), radius=14, fill=apply_alpha(bar_col, bot_p))
            # Flat bottom mask so bar sits flush on baseline
            d.rectangle((bx_left, py1 - 14, bx_right, py1), fill=apply_alpha(bar_col, bot_p))
            # Crisp light-blue highlight cap
            d.rounded_rectangle((bx_left + 10, top_y + 4, bx_right - 10, min(top_y + 10, py1)), radius=3, fill=apply_alpha(BLUE_LIGHT, 0.75 * bot_p))

        # Value label above bar
        if grow_p > 0.25:
            val_alpha = clamp((grow_p - 0.25) / 0.4) * bot_p
            cur_val = int(round(val_k * grow_p))
            draw_text_centered(
                d,
                bar_cx,
                top_y - 42,
                f"${cur_val}K",
                assets.font("bold", 26),
                apply_alpha(TEXT_WHITE, val_alpha),
            )

        # Region label below baseline
        draw_text_centered(d, bar_cx, py1 + 20, region, assets.font("semibold", 26), apply_alpha(TEXT_SUB, bot_p))

    # ---- CLEAN BADGES STRIP: Python • SQL • Excel • Power BI DAX ----
    badge_p = ease_out_cubic((t_local - 1.15) / 0.55)
    badge_y = 1495 + int(round(lerp(35, 0, badge_p)))
    d.rounded_rectangle(
        (tx0, badge_y, tx1, badge_y + 100),
        radius=24,
        fill=apply_alpha(CARD, 0.95 * badge_p),
        outline=apply_alpha(BLUE, 0.65 * badge_p),
        width=2,
    )
    draw_text_with_symbol(
        d,
        0,
        badge_y + 30,
        [
            ("Python", assets.font("bold", 33), apply_alpha(TEXT_WHITE, badge_p)),
            ("   •   ", assets.font("bold", 33), apply_alpha(BLUE_LIGHT, badge_p)),
            ("SQL", assets.font("bold", 33), apply_alpha(TEXT_WHITE, badge_p)),
            ("   •   ", assets.font("bold", 33), apply_alpha(BLUE_LIGHT, badge_p)),
            ("Excel", assets.font("bold", 33), apply_alpha(TEXT_WHITE, badge_p)),
            ("   •   ", assets.font("bold", 33), apply_alpha(BLUE_LIGHT, badge_p)),
            ("Power BI DAX", assets.font("bold", 33), apply_alpha(TEXT_WHITE, badge_p)),
        ],
        centered_x=WIDTH // 2,
    )

    return frame


def render_scene_5(assets: AssetCache, t_local: float, global_t: float) -> Image.Image:
    """Scene 5 (14-17s): Two sleek feature cards sliding in."""
    frame = assets.navy_bg.copy()
    draw_chrome_header(frame, assets, global_t, "BUILT FOR ACCURACY")

    d = ImageDraw.Draw(frame)
    head_p = ease_out_cubic(t_local / 0.45)
    draw_text_centered(d, WIDTH // 2, 265, "DESIGNED FOR REAL ANALYSTS", assets.font("bold", 24), apply_alpha(BLUE_LIGHT, head_p))
    draw_text_centered(d, WIDTH // 2, 312, "Smart, Grounded Coaching", assets.font("bold", 54), apply_alpha(TEXT_WHITE, head_p))

    # Card 1: Project Mode vs Conversation Mode (Isolated Histories)
    c1_p = ease_out_cubic((t_local - 0.12) / 0.55)
    c1_dx = int(round(lerp(-140, 0, c1_p)))
    c1x0, c1y0, c1x1, c1y1 = 76 + c1_dx, 440, 1004 + c1_dx, 990
    draw_card(d, (c1x0, c1y0, c1x1, c1y1), alpha=c1_p, radius=34)

    # Split-pane icon badge
    ix0, iy0 = c1x0 + 52, c1y0 + 54
    d.rounded_rectangle((ix0, iy0, ix0 + 84, iy0 + 84), radius=20, fill=apply_alpha(BLUE_DARK, 0.85 * c1_p), outline=apply_alpha(BLUE, c1_p), width=2)
    d.rounded_rectangle((ix0 + 18, iy0 + 22, ix0 + 40, iy0 + 62), radius=5, fill=apply_alpha(BLUE_LIGHT, c1_p))
    d.rounded_rectangle((ix0 + 46, iy0 + 22, ix0 + 68, iy0 + 62), radius=5, fill=apply_alpha(TEXT_WHITE, 0.85 * c1_p))

    d.text((ix0 + 112, iy0 + 4), "DUAL WORKSPACES", font=assets.font("bold", 22), fill=apply_alpha(BLUE_LIGHT, c1_p))
    d.text((ix0 + 112, iy0 + 38), "Isolated Histories", font=assets.font("bold", 34), fill=apply_alpha(TEXT_SUB, c1_p))

    d.text(
        (c1x0 + 52, c1y0 + 182),
        "Project Mode vs Conversation Mode",
        font=assets.font("bold", 45),
        fill=apply_alpha(TEXT_WHITE, c1_p),
    )
    d.text(
        (c1x0 + 52, c1y0 + 252),
        "Keep client datasets, SQL contexts, and chats cleanly separated.",
        font=assets.font("regular", 27),
        fill=apply_alpha(TEXT_MUTED, c1_p),
    )

    # Mini workspace comparison pills inside Card 1
    p_w = 396
    d.rounded_rectangle((c1x0 + 52, c1y0 + 336, c1x0 + 52 + p_w, c1y0 + 480), radius=20, fill=apply_alpha(CARD_INNER, c1_p), outline=apply_alpha(BLUE, 0.7 * c1_p), width=2)
    d.text((c1x0 + 80, c1y0 + 362), "Project Mode", font=assets.font("bold", 28), fill=apply_alpha(BLUE_LIGHT, c1_p))
    d.text((c1x0 + 80, c1y0 + 406), "Dedicated DB + 12-Step State", font=assets.font("regular", 23), fill=apply_alpha(TEXT_SUB, c1_p))

    d.rounded_rectangle((c1x1 - 52 - p_w, c1y0 + 336, c1x1 - 52, c1y0 + 480), radius=20, fill=apply_alpha(CARD_INNER, c1_p), outline=apply_alpha(BORDER, c1_p), width=2)
    d.text((c1x1 - 52 - p_w + 28, c1y0 + 362), "Conversation Mode", font=assets.font("bold", 28), fill=apply_alpha(TEXT_WHITE, c1_p))
    d.text((c1x1 - 52 - p_w + 28, c1y0 + 406), "Fast Ad-hoc Q&A + Practice", font=assets.font("regular", 23), fill=apply_alpha(TEXT_SUB, c1_p))

    # Card 2: Honest Mentor (Corrects wrong logic, zero hallucinations)
    c2_p = ease_out_cubic((t_local - 0.45) / 0.55)
    c2_dx = int(round(lerp(140, 0, c2_p)))
    c2x0, c2y0, c2x1, c2y1 = 76 + c2_dx, 1045, 1004 + c2_dx, 1595
    draw_card(d, (c2x0, c2y0, c2x1, c2y1), alpha=c2_p, radius=34)

    ix2, iy2 = c2x0 + 52, c2y0 + 54
    d.rounded_rectangle((ix2, iy2, ix2 + 84, iy2 + 84), radius=20, fill=apply_alpha(GREEN_DARK, 0.85 * c2_p), outline=apply_alpha(GREEN, c2_p), width=2)
    draw_vector_check(d, ix2 + 42, iy2 + 42, 38, apply_alpha(GREEN, c2_p), width=6)

    d.text((ix2 + 112, iy2 + 4), "SCHEMA-GROUNDED AI", font=assets.font("bold", 22), fill=apply_alpha(GREEN, c2_p))
    d.text((ix2 + 112, iy2 + 38), "Zero Hallucinations", font=assets.font("bold", 34), fill=apply_alpha(TEXT_SUB, c2_p))

    d.text(
        (c2x0 + 52, c2y0 + 182),
        "Honest Mentor",
        font=assets.font("bold", 50),
        fill=apply_alpha(TEXT_WHITE, c2_p),
    )
    d.text(
        (c2x0 + 52, c2y0 + 256),
        "Corrects wrong logic, zero hallucinations",
        font=assets.font("semibold", 34),
        fill=apply_alpha(BLUE_LIGHT, c2_p),
    )

    # Verification callout strip inside Card 2
    d.rounded_rectangle(
        (c2x0 + 52, c2y0 + 340, c2x1 - 52, c2y0 + 482),
        radius=20,
        fill=apply_alpha(CARD_INNER, c2_p),
        outline=apply_alpha(GREEN, 0.55 * c2_p),
        width=2,
    )
    draw_text_with_symbol(
        d,
        c2x0 + 82,
        c2y0 + 368,
        [
            ("✓ ", assets.font("symbol", 28), apply_alpha(GREEN, c2_p)),
            ("Challenges flawed assumptions before revealing SQL", assets.font("regular", 26), apply_alpha(TEXT_WHITE, c2_p)),
        ],
    )
    draw_text_with_symbol(
        d,
        c2x0 + 82,
        c2y0 + 420,
        [
            ("✓ ", assets.font("symbol", 28), apply_alpha(GREEN, c2_p)),
            ("Every metric verified directly against live DuckDB results", assets.font("regular", 26), apply_alpha(TEXT_MUTED, c2_p)),
        ],
    )

    return frame


def render_scene_6(assets: AssetCache, t_local: float, global_t: float) -> Image.Image:
    """Scene 6 (17-20s): Pure black outro with logo, AnalyticsSathi, CTA & URL."""
    frame = assets.black_bg.copy()

    logo_p = ease_out_cubic(t_local / 0.65)
    logo_size = int(round(lerp(240, 290, logo_p)))
    pulse = 0.85 + 0.15 * math.sin(t_local * 3.2)

    paste_centered(frame, assets.glow_blue_lg, WIDTH // 2, 570, alpha=0.9 * logo_p * pulse)
    paste_centered(frame, assets.get_logo(logo_size), WIDTH // 2, 570, alpha=logo_p)

    d = ImageDraw.Draw(frame)

    brand_p = ease_out_cubic((t_local - 0.18) / 0.60)
    draw_text_centered(
        d,
        WIDTH // 2,
        lerp(820, 785, brand_p),
        "AnalyticsSathi",
        assets.font("bold", 86),
        apply_alpha(TEXT_WHITE, brand_p),
    )

    cta_p = ease_out_cubic((t_local - 0.42) / 0.60)
    draw_text_centered(
        d,
        WIDTH // 2,
        lerp(960, 920, cta_p),
        "Ready to explore your data?",
        assets.font("semibold", 48),
        apply_alpha(TEXT_SUB, cta_p),
    )

    # Glowing URL Pill Button
    url_p = ease_out_cubic((t_local - 0.68) / 0.60)
    ux0, uy0, ux1, uy1 = 130, int(round(lerp(1110, 1065, url_p))), 950, int(round(lerp(1235, 1190, url_p)))
    if url_p > 0.02:
        d.rounded_rectangle(
            (ux0 - 8, uy0 - 8, ux1 + 8, uy1 + 8),
            radius=68,
            outline=apply_alpha(BLUE_LIGHT, 0.35 * url_p * pulse),
            width=5,
        )
        d.rounded_rectangle(
            (ux0, uy0, ux1, uy1),
            radius=62,
            fill=apply_alpha(BLUE, url_p),
        )
        draw_text_centered(
            d,
            WIDTH // 2,
            uy0 + 36,
            "analytics-sathi.streamlit.app",
            assets.font("bold", 42),
            apply_alpha(TEXT_WHITE, url_p),
        )

    foot_p = ease_out_cubic((t_local - 0.95) / 0.60)
    draw_text_centered(
        d,
        WIDTH // 2,
        1275,
        "Upload  •  Query  •  Learn  •  Ship",
        assets.font("semibold", 30),
        apply_alpha(TEXT_DIM, foot_p),
    )

    return frame


RENDERERS = [
    render_scene_1,
    render_scene_2,
    render_scene_3,
    render_scene_4,
    render_scene_5,
    render_scene_6,
]


def render_frame(assets: AssetCache, frame_idx: int) -> np.ndarray:
    t = frame_idx / FPS
    # Determine primary scene
    scene_idx = len(SCENES) - 1
    for i, (s, e) in enumerate(SCENES):
        if s <= t < e:
            scene_idx = i
            break

    s_start, s_end = SCENES[scene_idx]
    img = RENDERERS[scene_idx](assets, t - s_start, t)

    # Smooth crossfade at scene boundaries
    if scene_idx > 0 and (t - s_start) < TRANSITION_S:
        prev_idx = scene_idx - 1
        prev_start, _ = SCENES[prev_idx]
        prev_img = RENDERERS[prev_idx](assets, t - prev_start, t)
        blend_t = ease_in_out_cubic((t - s_start) / TRANSITION_S)
        img = Image.blend(prev_img, img, blend_t)

    # Subtle fade-in on very first 0.2s
    if t < 0.20:
        fade = ease_out_cubic(t / 0.20)
        img = Image.blend(assets.black_bg, img, fade)

    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def main() -> None:
    print(f"Initializing assets for {WIDTH}x{HEIGHT} @ {FPS}fps ({TOTAL_FRAMES} frames)...")
    assets = AssetCache()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    writer = imageio.get_writer(
        str(OUTPUT_PATH),
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
        quality=9,
        macro_block_size=1,
        ffmpeg_params=["-movflags", "+faststart", "-preset", "medium"],
    )

    try:
        for i in range(TOTAL_FRAMES):
            frame_rgb = render_frame(assets, i)
            writer.append_data(frame_rgb)
            if (i + 1) % 60 == 0 or i == TOTAL_FRAMES - 1:
                pct = int(round(((i + 1) / TOTAL_FRAMES) * 100))
                print(f"Rendered {i + 1}/{TOTAL_FRAMES} frames ({pct}%)")
    finally:
        writer.close()

    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved MP4 successfully: {OUTPUT_PATH} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
