
import colorsys
import io
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.cluster import KMeans

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
TEMPLATE_DIR = ASSETS_DIR / "templates"
FONT_DIR = ASSETS_DIR / "fonts"

TEMPLATE_MAP = {
    "red": TEMPLATE_DIR / "red.png",
    "yellow": TEMPLATE_DIR / "yellow.png",
    "green": TEMPLATE_DIR / "green.png",
    "blue": TEMPLATE_DIR / "blue.png",
}

# 최종 배경 PNG는 1122x1402 기준.
CARD_W, CARD_H = 1122, 1402

# 배경에서 윤곽선을 없앴기 때문에, 이제 코드를 기준으로 사진/팔레트를 예쁘게 얹는다.
# 4장의 사진은 중앙 빈 공간에 2x2로 배치한다.
PHOTO_BOXES = [
    (185, 450, 356, 278),
    (581, 450, 356, 278),
    (185, 760, 356, 278),
    (581, 760, 356, 278),
]

# 5색 팔레트 + 컬러 이름 위치.
SWATCH_BOXES = [
    (155, 1092, 116, 98),
    (323, 1092, 116, 98),
    (491, 1092, 116, 98),
    (659, 1092, 116, 98),
    (827, 1092, 116, 98),
]
NAME_BOXES = [
    (120, 1202, 185, 34),
    (288, 1202, 185, 34),
    (456, 1202, 185, 34),
    (624, 1202, 185, 34),
    (792, 1202, 185, 34),
]

COLOR_TYPES: Dict[str, Dict] = {
    "red": {
        "display": "Red Seoul",
        "kr": "붉은색 계열의 서울",
        "hashtags": ["#MySeoulColorPalette", "#TasteWalkCollect", "#RedSeoul"],
        "accent": "#D94A42",
        "hue_centers": [350, 0, 10, 325, 305],
        "ui_chip": "rgba(217, 74, 66, 0.12)",
    },
    "yellow": {
        "display": "Yellow Seoul",
        "kr": "노란색 계열의 서울",
        "hashtags": ["#MySeoulColorPalette", "#TasteWalkCollect", "#YellowSeoul"],
        "accent": "#D9A319",
        "hue_centers": [22, 34, 44, 52, 60],
        "ui_chip": "rgba(217, 163, 25, 0.12)",
    },
    "green": {
        "display": "Green Seoul",
        "kr": "초록색 계열의 서울",
        "hashtags": ["#MySeoulColorPalette", "#TasteWalkCollect", "#GreenSeoul"],
        "accent": "#73985C",
        "hue_centers": [56, 72, 92, 118, 142],
        "ui_chip": "rgba(115, 152, 92, 0.12)",
    },
    "blue": {
        "display": "Blue Seoul",
        "kr": "푸른색 계열의 서울",
        "hashtags": ["#MySeoulColorPalette", "#TasteWalkCollect", "#BlueSeoul"],
        "accent": "#5D8FEF",
        "hue_centers": [180, 200, 220, 235, 250],
        "ui_chip": "rgba(93, 143, 239, 0.12)",
    },
}


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.strip().lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def rgb_to_hsv_components(rgb: Tuple[int, int, int]) -> Tuple[float, float, float]:
    r, g, b = [x / 255.0 for x in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return h * 360.0, s, v


def circular_hue_distance(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def load_image(uploaded_file) -> Image.Image:
    return Image.open(io.BytesIO(uploaded_file.getvalue())).convert("RGB")


def resize_for_analysis(image: Image.Image, max_side: int = 560) -> Image.Image:
    img = image.copy()
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


def filter_pixels(image: Image.Image, max_pixels: int = 70000) -> Tuple[np.ndarray, bool]:
    img = resize_for_analysis(image)
    pixels = np.asarray(img).reshape(-1, 3).astype(np.float32)

    if len(pixels) > max_pixels:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(pixels), size=max_pixels, replace=False)
        pixels = pixels[idx]

    rgb01 = pixels / 255.0
    maxc = rgb01.max(axis=1)
    minc = rgb01.min(axis=1)
    value = maxc
    saturation = np.where(maxc == 0, 0, (maxc - minc) / np.maximum(maxc, 1e-6))

    # 흰색/검정/완전 무채색을 줄이고, 색이 있는 픽셀 위주로 분석한다.
    not_too_dark = value > 0.10
    not_pure_white = ~((value > 0.985) & (saturation < 0.04))
    slightly_colorful = saturation > 0.06
    mask = not_too_dark & not_pure_white & slightly_colorful
    filtered = pixels[mask].astype(np.uint8)

    if len(filtered) < 220:
        fallback_mask = (value > 0.08) & ~((value > 0.992) & (saturation < 0.02))
        fallback = pixels[fallback_mask].astype(np.uint8)
        if len(fallback) < 120:
            fallback = pixels.astype(np.uint8)
        return fallback, True
    return filtered, False


def extract_dominant_colors(image: Image.Image, n_colors: int = 8) -> Tuple[List[Tuple[Tuple[int, int, int], float]], bool]:
    pixels, used_fallback = filter_pixels(image)
    unique_count = len(np.unique(pixels, axis=0))
    k = min(n_colors, unique_count, len(pixels))
    if k <= 1:
        mean_color = tuple(np.mean(pixels, axis=0).astype(int))
        return [(mean_color, 1.0)], True

    try:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels)
        centers = kmeans.cluster_centers_.astype(int)
        counts = np.bincount(labels, minlength=k).astype(np.float32)
        weights = counts / counts.sum()

        color_weights = []
        for center, weight in zip(centers, weights):
            rgb = tuple(int(x) for x in center)
            _, s, v = rgb_to_hsv_components(rgb)
            # 눈에 띄는 색을 우선하되, 네이비/황토처럼 어두운 유효색도 살린다.
            colorfulness = 0.45 + 1.15 * (s ** 0.9)
            brightness = 0.70 + 0.30 * v
            adjusted = float(weight * colorfulness * brightness)
            color_weights.append((rgb, adjusted))

        color_weights.sort(key=lambda item: item[1], reverse=True)
        return color_weights, used_fallback
    except Exception:
        mean_color = tuple(np.mean(pixels, axis=0).astype(int))
        return [(mean_color, 1.0)], True


def hue_membership_score(h: float, centers: List[float], softness: float = 42.0) -> float:
    min_dist = min(circular_hue_distance(h, c) for c in centers)
    return max(0.0, 1.0 - (min_dist / softness))


def family_color_score(rgb: Tuple[int, int, int], base_weight: float, family: str) -> float:
    h, s, v = rgb_to_hsv_components(rgb)
    r, g, b = rgb
    centers = COLOR_TYPES[family]["hue_centers"]
    hue_score = hue_membership_score(h, centers, softness=50.0)
    if hue_score <= 0:
        return 0.0

    vividness = 0.22 + 1.08 * s
    brightness = 0.58 + 0.42 * v
    score = base_weight * hue_score * vividness * brightness

    if family == "red":
        # 핑크/자주/빨강/와인
        if h >= 300 or h <= 16:
            score *= 1.25
        if s >= 0.30:
            score *= 1.08
        if v < 0.45:
            score *= 1.08

    elif family == "yellow":
        # 황토/노랑/빛바랜 누런색/상아색. 단, 연두/카키는 green으로 밀어준다.
        if 18 <= h <= 50:
            score *= 1.18
        if v > 0.82 and s < 0.25:
            score *= 1.22
        # hue 50도 이상은 실제 사진에서 연두/카키로 자주 잡히므로 yellow 영향 축소
        if 50 < h <= 82:
            score *= 0.24 if s >= 0.23 else 0.55
        # 탁한 갈색/그림자는 yellow 점수 과대 방지
        if h < 45 and v < 0.45:
            score *= 0.75

    elif family == "green":
        # 연두색, 녹색, 카키색. 파김치/녹차/공원처럼 노랑-초록 경계도 green으로 잡는다.
        if 45 <= h <= 170:
            score *= 1.22
        if 50 <= h <= 112:
            score *= 1.65
        if 54 <= h <= 92:
            score *= 1.55
        if s < 0.38 and 48 <= h <= 100:
            score *= 1.35
        if v < 0.82 and 45 <= h <= 95:
            score *= 1.28
        # RGB 기준으로 초록 채널이 눈에 띄면 추가 보정
        if g >= r * 0.86 and g >= b * 1.05 and 38 <= h <= 120:
            score *= 1.35

    elif family == "blue":
        # 하늘색/파란색/남색/네이비
        if 175 <= h <= 265:
            score *= 1.16
        if 205 <= h <= 250 and v < 0.48:
            score *= 1.18
        if 185 <= h <= 220 and v > 0.72:
            score *= 1.10

    return max(score, 0.0)

def nearest_family(rgb: Tuple[int, int, int], base_weight: float) -> Tuple[str, float, Dict[str, float]]:
    scores = {family: family_color_score(rgb, base_weight, family) for family in COLOR_TYPES}
    best_family = max(scores, key=scores.get)
    return best_family, scores[best_family], scores


def classify_from_image_results(image_color_results: List[List[Tuple[Tuple[int, int, int], float]]]) -> Tuple[str, Dict[str, float]]:
    overall = {family: 0.0 for family in COLOR_TYPES}

    for colors in image_color_results:
        per_image = {family: 0.0 for family in COLOR_TYPES}
        for rgb, weight in colors[:8]:
            family, best_score, all_scores = nearest_family(rgb, weight)
            if best_score <= 0:
                continue
            per_image[family] += best_score

            # 주황/청록처럼 경계색은 2위 family에도 일부 반영
            sorted_scores = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
            if len(sorted_scores) > 1 and sorted_scores[1][1] > 0:
                second_family, second_score = sorted_scores[1]
                if second_score >= best_score * 0.72:
                    per_image[second_family] += second_score * 0.35

        total = sum(per_image.values())
        if total <= 0:
            continue

        normalized = {family: score / total for family, score in per_image.items()}
        for family, score in normalized.items():
            overall[family] += score

        top_family = max(normalized, key=normalized.get)
        top_score = normalized[top_family]
        second_score = sorted(normalized.values(), reverse=True)[1]
        confidence_gap = max(0.0, top_score - second_score)
        overall[top_family] += 0.42 + confidence_gap * 0.55

    # blue/green, red/yellow 경계 보정
    if overall["blue"] >= overall["green"] * 0.92:
        blue_bonus = 0.0
        for colors in image_color_results:
            for rgb, weight in colors[:5]:
                h, _, _ = rgb_to_hsv_components(rgb)
                if 170 <= h <= 265:
                    blue_bonus += weight * 0.10
        overall["blue"] += blue_bonus

    if overall["red"] >= overall["yellow"] * 0.92:
        red_bonus = 0.0
        for colors in image_color_results:
            for rgb, weight in colors[:5]:
                h, s, _ = rgb_to_hsv_components(rgb)
                if (h >= 300 or h <= 16) and s >= 0.28:
                    red_bonus += weight * 0.10
        overall["red"] += red_bonus

    # 여러 장에서 green 후보가 반복적으로 보이면 최종 결과를 green 쪽으로 보정한다.
    # 예: 녹색 지하철 표지, 숲/고궁, 녹차 디저트, 초록 음식 사진 조합.
    green_image_hits = 0
    for colors in image_color_results:
        g_score = 0.0
        y_score = 0.0
        for rgb, weight in colors[:8]:
            g_score += family_color_score(rgb, weight, "green")
            y_score += family_color_score(rgb, weight, "yellow")
        if g_score > 0 and g_score >= y_score * 0.55:
            green_image_hits += 1
    if green_image_hits >= 2:
        overall["green"] += 0.75 * green_image_hits

    best = max(overall, key=overall.get)
    return best, overall


def build_type_focused_palette(image_color_results, type_key: str, n_colors: int = 5) -> List[Tuple[int, int, int]]:
    candidates = []
    weights = []

    for colors in image_color_results:
        for rgb, weight in colors:
            score = family_color_score(rgb, weight, type_key)
            if score <= 0:
                continue
            candidates.append(rgb)
            weights.append(score)

    fallback_refs = {
        "red": ["#F44336", "#C62828", "#C2185B", "#8E244D", "#B55E66"],
        "yellow": ["#F2C94C", "#F0B429", "#D9A441", "#B98A2E", "#E6D1A8"],
        "green": ["#74B26A", "#4E8F57", "#A1C98B", "#6B8E55", "#B9D7A8"],
        "blue": ["#6FA3E2", "#3D67A3", "#5E88BF", "#97B6D9", "#243B5C"],
    }

    if len(candidates) < 2:
        return [hex_to_rgb(h) for h in fallback_refs[type_key][:n_colors]]

    X = np.array(candidates, dtype=np.float32)
    sample_weight = np.array(weights, dtype=np.float32)
    unique_count = len(np.unique(X.astype(int), axis=0))
    k = min(max(n_colors, 4), unique_count, len(X))

    try:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X, sample_weight=sample_weight)
        centers = kmeans.cluster_centers_.astype(int)
        cluster_weights = [sample_weight[labels == i].sum() for i in range(k)]
        order = np.argsort(cluster_weights)[::-1]
        palette = [tuple(int(v) for v in centers[i]) for i in order]
    except Exception:
        order = np.argsort(sample_weight)[::-1]
        palette = [tuple(int(v) for v in X[i]) for i in order[:k]]

    palette = sorted(
        palette,
        key=lambda rgb: family_color_score(rgb, 1.0, type_key),
        reverse=True,
    )

    deduped = []
    for rgb in palette:
        if rgb not in deduped:
            deduped.append(rgb)
    palette = deduped[:n_colors]

    for ref in fallback_refs[type_key]:
        rgb = hex_to_rgb(ref)
        if len(palette) >= n_colors:
            break
        if rgb not in palette:
            palette.append(rgb)
    return palette[:n_colors]


def image_score_for_type(image_colors: List[Tuple[Tuple[int, int, int], float]], type_key: str) -> float:
    weighted_sum = 0.0
    total_weight = 0.0
    for rgb, weight in image_colors:
        score = family_color_score(rgb, weight, type_key)
        if score <= 0:
            continue
        weighted_sum += score
        total_weight += max(weight, 1e-6)
    if total_weight <= 0:
        return 0.0
    return weighted_sum / total_weight


def select_representative_images(images: List[Image.Image], image_color_results: List[List[Tuple[Tuple[int, int, int], float]]], type_key: str, n_images: int = 4) -> List[Image.Image]:
    scored = []
    for i, colors in enumerate(image_color_results):
        score = image_score_for_type(colors, type_key)
        scored.append((score, i))
    scored.sort(key=lambda x: x[0], reverse=True)
    selected = [images[i] for _, i in scored[:n_images]]
    if selected:
        while len(selected) < n_images:
            selected.append(selected[len(selected) % len(selected)])
    else:
        selected = images[:n_images]
    return selected[:n_images]


def color_code_label(rgb: Tuple[int, int, int]) -> str:
    return "#%02X%02X%02X" % rgb

def find_font(size: int, bold: bool = False):
    custom_candidates = [
        FONT_DIR / ("font_bold.ttf" if bold else "font.ttf"),
        FONT_DIR / ("font_bold.otf" if bold else "font.otf"),
    ]
    for path in custom_candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except Exception:
                pass

    candidates = [
        "C:/Windows/Fonts/malgunbd.ttf" if bold else "C:/Windows/Fonts/malgun.ttf",
        "C:/Windows/Fonts/NanumGothicBold.ttf" if bold else "C:/Windows/Fonts/NanumGothic.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if path and Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_centered_text(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], text: str, font, fill):
    x, y, w, h = box
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text((x + (w - tw) / 2, y + (h - th) / 2 - 2), text, font=font, fill=fill)


def paste_rounded(base: Image.Image, img: Image.Image, box: Tuple[int, int, int, int], radius: int = 30, border_color=(255, 255, 255, 220)):
    x, y, w, h = box
    fitted = ImageOps.fit(img.convert("RGB"), (w, h), method=Image.Resampling.LANCZOS)

    shadow = Image.new("RGBA", base.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle([x + 4, y + 5, x + w + 4, y + h + 5], radius=radius, fill=(0, 0, 0, 34))
    base.alpha_composite(shadow)

    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle([0, 0, w, h], radius=radius, fill=255)
    base.paste(fitted, (x, y), mask)

    draw = ImageDraw.Draw(base)
    draw.rounded_rectangle([x, y, x + w, y + h], radius=radius, outline=border_color, width=3)


def load_template(type_key: str) -> Image.Image:
    template_path = TEMPLATE_MAP.get(type_key)
    if template_path and template_path.exists():
        return Image.open(template_path).convert("RGBA")
    return Image.new("RGBA", (CARD_W, CARD_H), (255, 255, 255, 255))


def create_result_card(type_key: str, palette: List[Tuple[int, int, int]], representative_images: List[Image.Image]) -> Image.Image:
    template = load_template(type_key)
    card = template.resize((CARD_W, CARD_H), Image.Resampling.LANCZOS).convert("RGBA")
    accent = hex_to_rgb(COLOR_TYPES[type_key]["accent"])

    # 사진 4장
    for img, box in zip(representative_images[:4], PHOTO_BOXES):
        paste_rounded(card, img, box, radius=30, border_color=(*accent, 185))

    draw = ImageDraw.Draw(card)
    name_font = find_font(18, bold=True)

    # 5색 컬러칩 + 컬러 이름
    for rgb, swatch_box, name_box in zip(palette[:5], SWATCH_BOXES, NAME_BOXES):
        x, y, w, h = swatch_box

        shadow = Image.new("RGBA", card.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow)
        sd.rounded_rectangle([x + 3, y + 4, x + w + 3, y + h + 4], radius=24, fill=(0, 0, 0, 30))
        card.alpha_composite(shadow)

        swatch = Image.new("RGBA", (w, h), (*rgb, 255))
        mask = Image.new("L", (w, h), 0)
        md = ImageDraw.Draw(mask)
        md.rounded_rectangle([0, 0, w, h], radius=24, fill=255)
        card.paste(swatch, (x, y), mask)

        draw.rounded_rectangle([x, y, x + w, y + h], radius=24, outline=(255, 255, 255, 230), width=3)

        label = color_code_label(rgb)
        draw_centered_text(draw, name_box, label, name_font, (*accent, 245))

    return card.convert("RGB")


def pil_to_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def inject_css():
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 12% 10%, rgba(217,74,66,.16), transparent 18%),
                radial-gradient(circle at 84% 10%, rgba(217,163,25,.16), transparent 18%),
                radial-gradient(circle at 20% 88%, rgba(115,152,92,.16), transparent 20%),
                radial-gradient(circle at 85% 84%, rgba(93,143,239,.16), transparent 20%),
                linear-gradient(180deg, #FCFDFE 0%, #F6F8FB 100%);
        }
        .block-container { max-width: 980px; padding-top: 1.2rem; padding-bottom: 3.2rem; }
        .hero-card {
            border-radius: 30px; padding: 32px 34px;
            background: rgba(255,255,255,.88);
            border: 1px solid rgba(15,23,42,.06);
            box-shadow: 0 20px 48px rgba(15,23,42,.07);
            margin-bottom: 1rem;
            backdrop-filter: blur(12px);
        }
        .hero-grid {
            display:grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap:12px; margin-top:18px;
        }
        .theme-card {
            border-radius: 20px; padding: 14px 14px 12px 14px; background: rgba(255,255,255,.95);
            border: 1px solid rgba(15,23,42,.06); box-shadow: 0 8px 22px rgba(15,23,42,.05);
        }
        .theme-top { display:flex; gap:8px; margin-bottom:10px; }
        .chip { height:16px; border-radius:999px; flex:1; }
        .theme-title { font-size:13px; font-weight:800; margin-bottom:4px; }
        .theme-sub { font-size:12px; color:#64748B; line-height:1.5; }
        .soft-panel {
            border-radius: 26px; padding: 20px 22px; background: rgba(255,255,255,.90);
            border: 1px solid rgba(15,23,42,.06); box-shadow: 0 14px 34px rgba(15,23,42,.05);
        }
        .stButton > button, .stDownloadButton > button, .stLinkButton a {
            border-radius:999px !important; font-weight:800 !important; padding:.78rem 1.25rem !important;
            border:1px solid rgba(15,23,42,.08) !important; box-shadow:0 10px 22px rgba(15,23,42,.07) !important;
        }
        .stFileUploader > div {
            border-radius:22px !important; border:1.4px dashed rgba(15,23,42,.16) !important;
            background:rgba(255,255,255,.78);
        }
        .stAlert { border-radius:20px; }
        @media (max-width: 850px) {
            .hero-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(page_title="Create Your Seoul Palette", page_icon="🎨", layout="centered")
    inject_css()

    st.markdown(
        """
        <div class="hero-card">
            <div style="font-size:13px; font-weight:800; color:#64748B; margin-bottom:8px; letter-spacing:.12em;">MY SEOUL COLOR PALETTE</div>
            <div style="font-size:40px; font-weight:900; color:#0F172A; line-height:1.12; margin-bottom:10px;">
                Create Your Seoul Palette
            </div>
            <div style="font-size:16px; color:#475569; line-height:1.75;">
                Upload 4 or more photos of the colors you collected.<br>
                We analyze the colors in your photos and create one <b>Red · Yellow · Green · Blue Seoul</b> color palette collection result card.
            </div>
            <div class="hero-grid">
                <div class="theme-card">
                    <div class="theme-top">
                        <span class="chip" style="background:#F15B52"></span>
                        <span class="chip" style="background:#D23535"></span>
                        <span class="chip" style="background:#B72452"></span>
                    </div>
                    <div class="theme-title" style="color:#D94A42;">Red Seoul</div>
                    <div class="theme-sub">붉은색 계열의 서울</div>
                </div>
                <div class="theme-card">
                    <div class="theme-top">
                        <span class="chip" style="background:#F7CA43"></span>
                        <span class="chip" style="background:#D9A441"></span>
                        <span class="chip" style="background:#E9D4A2"></span>
                    </div>
                    <div class="theme-title" style="color:#D9A319;">Yellow Seoul</div>
                    <div class="theme-sub">노란색 계열의 서울</div>
                </div>
                <div class="theme-card">
                    <div class="theme-top">
                        <span class="chip" style="background:#89C26B"></span>
                        <span class="chip" style="background:#5A9A4E"></span>
                        <span class="chip" style="background:#7B8661"></span>
                    </div>
                    <div class="theme-title" style="color:#73985C;">Green Seoul</div>
                    <div class="theme-sub">초록색 계열의 서울</div>
                </div>
                <div class="theme-card">
                    <div class="theme-top">
                        <span class="chip" style="background:#77A9EC"></span>
                        <span class="chip" style="background:#3B6AAF"></span>
                        <span class="chip" style="background:#253D64"></span>
                    </div>
                    <div class="theme-title" style="color:#5D8FEF;">Blue Seoul</div>
                    <div class="theme-sub">푸른색 계열의 서울</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="soft-panel">', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "사진 업로드",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        help="4~10장의 사진을 업로드해 주세요.",
    )
    analyze = st.button("팔레트 만들기", type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if analyze:
        if not uploaded_files or len(uploaded_files) < 4:
            st.error("사진을 최소 4장 이상 업로드해 주세요. 4~10장을 추천합니다.")
            return
        if len(uploaded_files) > 10:
            uploaded_files = uploaded_files[:10]

        try:
            images = [load_image(f) for f in uploaded_files]
        except Exception as e:
            st.error(f"이미지를 불러오는 중 오류가 발생했어요: {e}")
            return

        with st.spinner("서울의 대표 색감을 분석하는 중..."):
            image_color_results = []
            for img in images:
                colors, _ = extract_dominant_colors(img, n_colors=8)
                image_color_results.append(colors)

            type_key, scores = classify_from_image_results(image_color_results)
            display_palette = build_type_focused_palette(image_color_results, type_key, n_colors=5)
            representative_images = select_representative_images(images, image_color_results, type_key, n_images=4)
            result_card = create_result_card(type_key, display_palette, representative_images)
            card_bytes = pil_to_bytes(result_card)
            st.session_state["result"] = {
                "type_key": type_key,
                "palette": display_palette,
                "scores": scores,
                "card_bytes": card_bytes,
                "hashtags": " ".join(COLOR_TYPES[type_key]["hashtags"]),
            }

    if "result" in st.session_state:
        result = st.session_state["result"]
        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
        st.image(result["card_bytes"], use_container_width=True)

        col1, col2 = st.columns([1, 1])
        with col1:
            st.download_button(
                label="결과 카드 다운로드",
                data=result["card_bytes"],
                file_name=f"my_seoul_palette_{result['type_key']}.png",
                mime="image/png",
                type="primary",
                use_container_width=True,
            )
        with col2:
            if st.button("공유하기", use_container_width=True):
                st.session_state["show_share_buttons"] = True

        if st.session_state.get("show_share_buttons", False):
            st.caption("브라우저에서는 결과 이미지를 SNS에 자동 첨부할 수 없어서, 카드를 다운로드한 뒤 원하는 SNS에 업로드해 주세요.")
            share_cols = st.columns(4)
            with share_cols[0]:
                st.link_button("Instagram", "https://www.instagram.com/", use_container_width=True)
            with share_cols[1]:
                st.link_button("Facebook", "https://www.facebook.com/", use_container_width=True)
            with share_cols[2]:
                st.link_button("KakaoTalk", "https://www.kakaocorp.com/page/service/service/KakaoTalk", use_container_width=True)
            with share_cols[3]:
                st.link_button("X", "https://x.com/", use_container_width=True)


if __name__ == "__main__":
    main()
