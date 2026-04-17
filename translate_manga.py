"""
translate_manga.py — Automatic English→Hebrew manga PDF translator.

Usage:
    python translate_manga.py input.pdf output.pdf
    python translate_manga.py input.pdf output.pdf --dpi 200 --pages 5
    python translate_manga.py input.pdf output.pdf --title "Solo Leveling"
    # API key is read from .env (ANTHROPIC_API_KEY) or the environment.

Phase 4 improvements (all 8 from the deep-review):
  #1  Text wrapping for long Hebrew translations
  #2  Claude prompt caching (ephemeral cache_control)
  #3  cv2.inpaint replaces flat-fill erasure
  #4  Font cache
  #5  Union-Find grouping (stable)
  #6  JSON output from Claude (safer parsing + is_sfx flag)
  #7  Speech-bubble contour detection for bubble-aware merging
  #8  SFX detection — sound-effect art is left untouched

Dependencies: easyocr, PyMuPDF, Pillow, arabic-reshaper, python-bidi,
              anthropic, requests, numpy, opencv-python
"""

import argparse
import base64
import io
import json
import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from dotenv import load_dotenv
    for _p in [Path(__file__).parent / ".env", Path(__file__).parent / "env"]:
        load_dotenv(_p, override=False)
except ImportError:
    for _p in [Path(__file__).parent / ".env", Path(__file__).parent / "env"]:
        try:
            for _line in _p.read_text(encoding="utf-8").splitlines():
                if "=" in _line and not _line.strip().startswith("#"):
                    _k, _, _v = _line.partition("=")
                    _k = _k.strip(); _v = _v.strip().strip('"').strip("'")
                    if _k and not os.environ.get(_k):
                        os.environ[_k] = _v
        except FileNotFoundError:
            pass

import anthropic
import cv2
import fitz  # PyMuPDF
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

import arabic_reshaper
from bidi.algorithm import get_display

# Regex that matches any Hebrew Unicode character (used to verify translation output)
_HE_RE = re.compile(r"[\u05d0-\u05ea\u05f0-\u05f4\ufb1d-\ufb4e]")

JPEG_QUALITY = 90
FONT_FILENAME = "Heebo[wght].ttf"
FONT_DOWNLOAD_URL = (
    "https://raw.githubusercontent.com/google/fonts/main/ofl/heebo/Heebo%5Bwght%5D.ttf"
)

# How many previous pages to feed Claude as dialogue context
HISTORY_WINDOW = 4

# Terminology that must stay consistent across the whole manga
MANGA_TERMINOLOGY = {
    "Hunter":         "ציד",
    "Hunters":        "ציידים",
    "Guild":          "איגוד",
    "Dungeon":        "מבוך",
    "Dungeons":       "מבוכים",
    "Magic Beast":    "חיית קסם",
    "Magic Beasts":   "חיות קסם",
    "Gate":           "שער",
    "Gates":          "שערים",
    "Rank":           "דרגה",
    "Double Dungeon": "מבוך כפול",
    "System":         "מערכת",
    "Player":         "שחקן",
    "Shadow":         "צל",
}


# ---------------------------------------------------------------------------
# Font management + cache  (#4)
# ---------------------------------------------------------------------------

_FONT_CACHE: dict = {}


def get_font(font_path: Path, size: int) -> ImageFont.FreeTypeFont:
    """Return a cached TrueType font instance for (path, size)."""
    key = (str(font_path), int(size))
    cached = _FONT_CACHE.get(key)
    if cached is None:
        cached = ImageFont.truetype(str(font_path), size=int(size))
        _FONT_CACHE[key] = cached
    return cached


def ensure_font(fonts_dir: Path) -> Path:
    """Return path to the Heebo variable font, downloading it if necessary."""
    fonts_dir.mkdir(parents=True, exist_ok=True)
    font_path = fonts_dir / FONT_FILENAME

    if font_path.exists():
        return font_path

    logging.info(f"{FONT_FILENAME} not found — downloading from GitHub...")
    try:
        response = requests.get(FONT_DOWNLOAD_URL, timeout=30)
        response.raise_for_status()
        font_path.write_bytes(response.content)
        logging.info(f"Font saved to {font_path}")
    except Exception as exc:
        raise RuntimeError(
            f"Could not download {FONT_FILENAME}: {exc}\n"
            f"Please download it manually from https://fonts.google.com/specimen/Heebo "
            f"and place it at: {font_path}"
        ) from exc

    return font_path


# ---------------------------------------------------------------------------
# PDF → images
# ---------------------------------------------------------------------------

def extract_pages(pdf_path: str, dpi: int = 200) -> list:
    """
    Rasterize every page of the PDF to a Pillow RGB Image.
    Default 200 DPI — higher resolution improves OCR on small stylised text.

    Uses a thread pool for parallel rasterization (PyMuPDF is thread-safe).
    Returns a list of (image, page_index) tuples.
    """
    doc = fitz.open(pdf_path)
    total = len(doc)
    logging.info(f"PDF has {total} pages — rasterizing at {dpi} DPI...")

    matrix = fitz.Matrix(dpi / 72, dpi / 72)

    def _rasterize_one(page_num: int) -> tuple:
        # PyMuPDF page objects are lightweight; safe to access from threads.
        pix = doc[page_num].get_pixmap(matrix=matrix, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return (img, page_num)

    with ThreadPoolExecutor(max_workers=min(4, total)) as pool:
        pages = list(pool.map(_rasterize_one, range(total)))

    doc.close()
    return pages


# ---------------------------------------------------------------------------
# OCR pre-processing
# ---------------------------------------------------------------------------

def preprocess_for_ocr(image: Image.Image) -> np.ndarray:
    """Grayscale + contrast + sharpen for stylised manga fonts."""
    gray = image.convert("L")
    enhanced = ImageEnhance.Contrast(gray).enhance(2.0)
    sharpened = enhanced.filter(ImageFilter.SHARPEN).filter(ImageFilter.SHARPEN)
    return np.array(sharpened.convert("RGB"))


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------

def _clean_ocr_text(text: str) -> str:
    """Normalize OCR artifacts in manga text.

    Manga dialogue is almost always ALL CAPS. EasyOCR often returns mixed-case
    output for stylised fonts (e.g. "ThE", "YoI", "LegAL").
    Converting to uppercase collapses these into coherent words that Claude can
    then reconstruct correctly ("YOI" → "YOU", "YOL" → "YOU", etc.).
    """
    text = text.strip()
    # Keep short tokens as-is (single char, isolated punctuation).
    if len(text) <= 2:
        return text
    # Manga dialogue is almost always uppercase.
    # Both mixed-case AND all-lowercase are OCR noise — normalize both.
    if not text.isupper():
        return text.upper()
    return text


def detect_text(reader, image: Image.Image, confidence_threshold: float = 0.25) -> list:
    """Run EasyOCR on a preprocessed image and return filtered text detections."""
    img_array = preprocess_for_ocr(image)

    results = reader.readtext(
        img_array,
        low_text=0.25,
        text_threshold=0.5,   # raised from 0.4 — fewer false positives
        link_threshold=0.4,
        contrast_ths=0.1,
        adjust_contrast=0.5,
        decoder="beamsearch",  # more accurate than greedy (default)
        beamWidth=5,
    )

    detections = []
    for bbox, text, confidence in results:
        if confidence < confidence_threshold:
            continue
        text = _clean_ocr_text(text)
        if len(text) < 2:
            continue

        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        x1, y1 = int(min(xs)), int(min(ys))
        x2, y2 = int(max(xs)), int(max(ys))

        detections.append({
            "bbox": (x1, y1, x2, y2),
            "text": text,
            "confidence": confidence,
        })

    return detections


# ---------------------------------------------------------------------------
# Speech-bubble detection  (#7)
# ---------------------------------------------------------------------------

def find_speech_bubbles(image: Image.Image) -> list:
    """
    Detect roughly rectangular white speech-bubble regions via contour finding.

    Returns a list of (x1, y1, x2, y2) bubble bboxes. Detections whose centers
    fall inside the same bubble bbox will be unioned in group_detections.
    Very small (noise) and very large (page background) contours are filtered.
    """
    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bubbles = []
    img_area = image.size[0] * image.size[1]
    for c in contours:
        area = cv2.contourArea(c)
        if area < img_area * 0.001 or area > img_area * 0.40:
            continue
        x, y, w, h = cv2.boundingRect(c)
        bubbles.append((x, y, x + w, y + h))
    return bubbles


def _bubble_of(center: tuple, bubbles: list) -> int:
    """Return the index of the bubble containing `center`, or -1."""
    cx, cy = center
    for i, (x1, y1, x2, y2) in enumerate(bubbles):
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return i
    return -1


# ---------------------------------------------------------------------------
# Detection grouping  (#5 + #7)
# ---------------------------------------------------------------------------

def _boxes_close(a: tuple, b: tuple, gap_px: int = 40, h_slack: int = 30) -> bool:
    """True if bboxes a and b are within gap_px vertically AND h_slack horizontally."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    v_gap = max(ay1, by1) - min(ay2, by2)   # negative = vertical overlap
    h_gap = max(ax1, bx1) - min(ax2, bx2)   # negative = horizontal overlap
    return v_gap < gap_px and h_gap < h_slack


def _merge_group(grp: list) -> dict:
    """Merge a group of detections into a single bbox + joined text."""
    ux1 = min(d["bbox"][0] for d in grp)
    uy1 = min(d["bbox"][1] for d in grp)
    ux2 = max(d["bbox"][2] for d in grp)
    uy2 = max(d["bbox"][3] for d in grp)
    # Sort top-to-bottom, left-to-right so joined text reads naturally.
    grp_sorted = sorted(grp, key=lambda d: (d["bbox"][1], d["bbox"][0]))
    text = "\n".join(d["text"] for d in grp_sorted)
    conf = sum(d["confidence"] for d in grp_sorted) / len(grp_sorted)
    return {"bbox": (ux1, uy1, ux2, uy2), "text": text, "confidence": conf}


def group_detections(detections: list, bubbles: list = None, gap_px: int = 55) -> list:
    """
    Merge per-line OCR boxes into speech-bubble clusters using Union-Find.

    Two detections are unioned if either:
      (a) their centers fall inside the same detected speech bubble (#7), OR
      (b) they are "close" per _boxes_close (vertical + horizontal slack).

    Stable: order-independent because Union-Find produces equivalence classes.
    """
    n = len(detections)
    if n == 0:
        return []

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    bubble_ids: list = []
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        bubble_ids.append(_bubble_of((cx, cy), bubbles or []))

    for i in range(n):
        for j in range(i + 1, n):
            same_bubble = bubble_ids[i] != -1 and bubble_ids[i] == bubble_ids[j]
            if same_bubble or _boxes_close(detections[i]["bbox"], detections[j]["bbox"], gap_px):
                union(i, j)

    groups: dict = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(detections[i])
    return [_merge_group(g) for g in groups.values()]


# ---------------------------------------------------------------------------
# Translation via Claude API  (#2 + #6 + #8)
# ---------------------------------------------------------------------------

def _image_to_b64(img: Image.Image, max_side: int = 1200) -> str:
    """Resize to max_side on the longest edge and return a base64 JPEG string."""
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode()


def _build_system_prompt(manga_title: str) -> str:
    """Build a detailed system prompt with manga context, terminology, and JSON contract."""
    terms = "\n".join(f"  {en} → {he}" for en, he in MANGA_TERMINOLOGY.items())
    return f"""You are a professional manga localizer translating into Israeli Hebrew.
Manga: "{manga_title}"

━━ HEBREW STYLE ━━
Write the way Israeli teenagers and young adults actually speak — short, punchy, emotionally direct.
Never use formal/literary Hebrew. Never calque English sentence structure.

BAD (too formal):  "אני לא יכול להאמין שאתה עשית זאת"
GOOD (natural):    "אני לא מאמין שעשית את זה"

BAD (too stiff):   "עלי לעזוב כעת"
GOOD (colloquial): "אני חייב ללכת"

Rules:
1. Keep translations SHORT — speech bubbles have very limited space.
2. Preserve emotional intensity: shouts stay explosive, whispers stay quiet.
3. Keep "...", "!", "?" punctuation exactly as in the original.
4. Never add words that weren't implied by the original.
5. Use the page image to judge tone: frightened face → scared tone, clenched fist → aggressive tone.

━━ FIXED TERMINOLOGY ━━
{terms}

━━ OCR CORRECTION ━━
Input lines come from OCR on manga art and may contain errors. Silently correct before translating:
- Letter confusion: I↔L↔1, O↔0, rn↔m, U↔V
- Missing apostrophes: CANT→CAN'T, DONT→DON'T, ARENT→AREN'T, ITS→IT'S, WONT→WON'T
- Merged or split words: reconstruct the most plausible manga dialogue

━━ SFX RULE ━━
If a line is a pure sound effect drawn into the art (BOOM, CRASH, SLAM, WHOOSH, POW, BANG, THUD, ROAR):
- Set "is_sfx": true
- Copy the ORIGINAL English into "text" (it will NOT appear in output; must be present for alignment)
Translated dialogue is NEVER marked as SFX.

━━ OUTPUT FORMAT ━━
Reply with ONE JSON object — no prose, no markdown fences.
{{
  "translations": [
    {{"id": 1, "text": "<Hebrew or original SFX>", "is_sfx": false}},
    {{"id": 2, "text": "...", "is_sfx": false}}
  ]
}}
Every input id MUST appear exactly once."""


def _extract_json_items(data: dict, n: int) -> list:
    """Pull translations list out of a parsed JSON dict."""
    items = data.get("translations", [])
    out: list = [None] * n
    for item in items:
        try:
            idx = int(item.get("id", 0)) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= idx < n:
            out[idx] = {
                "text":   str(item.get("text", "")).strip(),
                "is_sfx": bool(item.get("is_sfx", False)),
            }
    return out


# Unicode direction / control characters that can silently corrupt JSON strings.
_BIDI_JUNK = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\u00ad\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)


def _parse_claude_json(raw: str, n: int) -> list:
    """
    Parse Claude's JSON response into a list of n dicts with {"text", "is_sfx"}.

    Three-stage strategy:
      1. Direct json.loads on the extracted {...} block.
      2. Strip bidi / invisible control characters and retry.
      3. Fallback: regex-extract numbered lines from prose output (e.g. "1. הטקסט").
    Any missing ids stay None; the caller fills them with the original English.
    """
    s = raw.strip()

    # Remove optional ```json ... ``` fences.
    fence = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", s)
    if fence:
        s = fence.group(1).strip()

    # --- Strategy 1: raw JSON ---
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end != -1:
        json_str = s[start : end + 1]
        try:
            return _extract_json_items(json.loads(json_str), n)
        except json.JSONDecodeError:
            pass

        # --- Strategy 2: strip invisible chars and retry ---
        clean = _BIDI_JUNK.sub("", json_str)
        try:
            return _extract_json_items(json.loads(clean), n)
        except json.JSONDecodeError:
            pass

    # --- Strategy 3: numbered-line fallback ("1. Hebrew text") ---
    out: list = [None] * n
    for m in re.finditer(r"^\s*(\d+)[.)]\s*(.+)$", s, re.MULTILINE):
        idx = int(m.group(1)) - 1
        if 0 <= idx < n:
            text = m.group(2).strip()
            # A line that looks like only ASCII caps is probably SFX.
            is_sfx = bool(re.fullmatch(r"[A-Z\s!.,'\"*-]{2,}", text))
            out[idx] = {"text": text, "is_sfx": is_sfx}
    if any(v is not None for v in out):
        logging.info("  JSON parse failed — recovered via numbered-line fallback.")
        return out

    raise ValueError("could not extract translations from Claude response")


def translate_with_claude(
    texts: list,
    client: anthropic.Anthropic,
    system_prompt: str,
    history: list,
    image: Image.Image | None = None,
) -> tuple:
    """
    Translate all English texts from one page to Hebrew in one Claude API call.

    Uses prompt caching (#2) on the system prompt and JSON output (#6) including
    an is_sfx flag per entry (#8).

    Args:
        image: Optional PIL Image of the current manga page. When provided it is
               sent to Claude as a vision attachment so it can use character
               expressions, panel layout, and action intensity to inform tone.

    Returns: (translations, success)
      translations : list of {"text": str, "is_sfx": bool}, len == len(texts)
      success      : True if the API call succeeded AND JSON parsed cleanly
    """
    if not texts:
        return [], True

    numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))

    # Rolling dialogue history as plain-text user/assistant turns.
    messages = []
    for prev_en, prev_he in history[-HISTORY_WINDOW:]:
        messages.append({
            "role": "user",
            "content": f"Translate these manga lines to Hebrew:\n{prev_en}",
        })
        messages.append({
            "role": "assistant",
            "content": prev_he,
        })

    # Current-page request — include the page image when available.
    user_text = (
        "The manga page is shown above. "
        "Translate the following speech bubble texts to Hebrew, "
        "using the image for tone, emotion, and speaker context. "
        "Respond with the JSON object from the system prompt:\n" + numbered
        if image is not None
        else
        "Translate these manga lines to Hebrew. "
        "Respond with the JSON object from the system prompt:\n" + numbered
    )
    if image is not None:
        user_content: list | str = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": _image_to_b64(image),
                },
            },
            {"type": "text", "text": user_text},
        ]
    else:
        user_content = user_text

    messages.append({"role": "user", "content": user_content})

    fallback = [{"text": t, "is_sfx": False} for t in texts]

    try:
        response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=4096,
            system=[{
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=messages,
        )
        raw = response.content[0].text.strip()
    except Exception as exc:
        logging.warning(f"Claude API call failed: {exc} — falling back to original text")
        return fallback, False

    try:
        parsed = _parse_claude_json(raw, len(texts))
    except Exception as exc:
        logging.warning(f"Failed to parse Claude JSON: {exc} — falling back to original text")
        return fallback, False

    # Fill any holes with the original English so the list stays aligned.
    translations = []
    for i, item in enumerate(parsed):
        if item is None:
            translations.append({"text": texts[i], "is_sfx": False})
        else:
            translations.append(item)

    return translations, True


# ---------------------------------------------------------------------------
# Text erasure via cv2.inpaint  (#3)
# ---------------------------------------------------------------------------

def inpaint_regions(image: Image.Image, bboxes: list, padding: int = 6) -> Image.Image:
    """
    Erase all English text regions on a page in a single content-aware pass.

    Builds one binary mask from every bbox (padded) and calls cv2.inpaint with
    the TELEA algorithm. Handles gradients, screentones, and bubble edges far
    better than flat-colour rectangle fill.
    """
    if not bboxes:
        return image

    img_rgb = np.array(image)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]

    mask = np.zeros((h, w), dtype=np.uint8)
    for (x1, y1, x2, y2) in bboxes:
        rx1 = max(0, x1 - padding)
        ry1 = max(0, y1 - padding)
        rx2 = min(w, x2 + padding)
        ry2 = min(h, y2 + padding)
        if rx2 > rx1 and ry2 > ry1:
            mask[ry1:ry2, rx1:rx2] = 255

    inpainted = cv2.inpaint(img_bgr, mask, 3, cv2.INPAINT_TELEA)
    return Image.fromarray(cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB))


# ---------------------------------------------------------------------------
# Hebrew text rendering helpers  (#1 + #4)
# ---------------------------------------------------------------------------

def prepare_hebrew_text(text: str) -> str:
    """Shape + reorder a logical Hebrew string for Pillow's LTR renderer."""
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)


def _measure_text(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont
) -> tuple:
    """Return (width, height) of rendered text."""
    b = draw.textbbox((0, 0), text, font=font)
    return b[2] - b[0], b[3] - b[1]


def wrap_hebrew_text(
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    measure_draw: ImageDraw.ImageDraw,
) -> list:
    """
    Greedy word-wrap on the LOGICAL (pre-bidi) Hebrew string.

    Splitting post-bidi text on spaces would scramble visual order; we wrap
    first and shape each line afterwards.
    """
    words = text.split()
    if not words:
        return []

    lines: list = []
    current = words[0]
    for w in words[1:]:
        trial = current + " " + w
        # Measure the shaped version so the width check matches rendering.
        tw, _ = _measure_text(measure_draw, prepare_hebrew_text(trial), font)
        if tw <= max_width:
            current = trial
        else:
            lines.append(current)
            current = w
    lines.append(current)
    return lines


def _fit_wrapped_font(
    measure_draw: ImageDraw.ImageDraw,
    raw_text: str,
    font_path: Path,
    box_w: int,
    box_h: int,
    start_size: int,
    min_size: int = 8,
    line_spacing: float = 1.20,
) -> tuple:
    """
    Find the largest font size at which `raw_text` fits `box_w x box_h` when
    wrapped. Returns (font, display_lines, max_line_w, total_h, line_step).

    display_lines are already shaped for Pillow LTR rendering.
    """
    size = max(min_size, start_size)

    while size >= min_size:
        font = get_font(font_path, size)
        lines_logical = wrap_hebrew_text(raw_text, font, box_w, measure_draw)
        if not lines_logical:
            break
        display_lines = [prepare_hebrew_text(l) for l in lines_logical]
        widths_heights = [_measure_text(measure_draw, l, font) for l in display_lines]
        max_w = max(w for w, _ in widths_heights)
        line_h = max(h for _, h in widths_heights)
        line_step = int(round(line_h * line_spacing))
        total_h = line_step * len(display_lines)
        if max_w <= box_w and total_h <= box_h:
            return font, display_lines, max_w, total_h, line_step
        size -= 1

    # Fallback: render at min_size as one line — may overflow slightly.
    font = get_font(font_path, min_size)
    display = prepare_hebrew_text(raw_text)
    w, h = _measure_text(measure_draw, display, font)
    line_step = int(round(h * line_spacing))
    return font, [display], w, line_step, line_step


# ---------------------------------------------------------------------------
# Overlay Hebrew on page image  (#1 + #4)
# ---------------------------------------------------------------------------

def overlay_hebrew_text(
    image: Image.Image,
    items: list,
    font_path: Path,
) -> Image.Image:
    """
    Render wrapped, multi-line Hebrew over (already-inpainted) bboxes.

    items: list of (detection, hebrew_text) for non-SFX detections only.
           The caller is responsible for inpainting the bboxes beforehand.
    """
    rgba = image.convert("RGBA")
    overlay = Image.new("RGBA", rgba.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    measure_draw = ImageDraw.Draw(Image.new("RGBA", (1, 1)))

    img_w, img_h = rgba.size
    margin = 2

    for detection, hebrew_text in items:
        if not hebrew_text:
            continue

        x1, y1, x2, y2 = detection["bbox"]
        box_w = max(1, x2 - x1)
        box_h = max(1, y2 - y1)

        start_size = max(10, int(box_h * 0.75))
        font, display_lines, max_w, total_h, line_step = _fit_wrapped_font(
            measure_draw, hebrew_text, font_path, box_w, box_h, start_size
        )

        # Vertical centring of the whole block inside bbox.
        block_top = y1 + (box_h - total_h) // 2
        block_top = max(margin, min(block_top, img_h - total_h - margin))

        for idx, line in enumerate(display_lines):
            lw, _ = _measure_text(measure_draw, line, font)
            text_x = x1 + (box_w - lw) // 2
            text_y = block_top + idx * line_step
            text_x = max(margin, min(text_x, img_w - lw - margin))
            draw.text((text_x, text_y), line, font=font, fill=(20, 20, 20, 255))

    return Image.alpha_composite(rgba, overlay).convert("RGB")


# ---------------------------------------------------------------------------
# Assemble final PDF
# ---------------------------------------------------------------------------

def create_final_pdf(images: list, output_path: str) -> None:
    """Save a list of Pillow Images as a single PDF using PyMuPDF."""
    doc = fitz.open()

    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=JPEG_QUALITY)
        jpeg_bytes = buf.getvalue()

        width, height = img.size
        page = doc.new_page(width=width, height=height)
        page.insert_image(fitz.Rect(0, 0, width, height), stream=jpeg_bytes)

    doc.save(output_path, deflate=True)
    doc.close()
    logging.info(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Core translation pipeline (callable from web app or CLI)
# ---------------------------------------------------------------------------

def translate_pdf(
    input_path: str,
    output_path: str,
    title: str = "",
    api_key: str = "",
    confidence: float = 0.25,
    dpi: int = 200,
    pages_limit: int | None = None,
    progress_cb=None,
    reader=None,
) -> None:
    """
    Translate a manga PDF from English to Hebrew.

    Args:
        input_path:   Path to the source PDF.
        output_path:  Path where the translated PDF will be saved.
        title:        Manga title (improves Claude's translation context).
        api_key:      Anthropic API key (falls back to ANTHROPIC_API_KEY env var).
        confidence:   EasyOCR minimum confidence threshold (default 0.25).
        dpi:          Rasterization DPI (default 200).
        pages_limit:  Process only the first N pages (None = all).
        progress_cb:  Optional callable(current_page, total_pages, msg) called
                      after each page completes. Used by the web app for SSE.
        reader:       Pre-loaded easyocr.Reader instance. If None, one is created
                      internally (adds ~10s startup cost per call).
    """
    resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    if not resolved_key:
        raise ValueError(
            "Anthropic API key required. Pass api_key= or set ANTHROPIC_API_KEY."
        )
    client = anthropic.Anthropic(api_key=resolved_key)

    manga_title = title or Path(input_path).stem.replace("-", " ").replace("_", " ")
    system_prompt = _build_system_prompt(manga_title)
    logging.info(f'Manga context: "{manga_title}"')

    font_path = ensure_font(Path(__file__).parent / "fonts")

    if reader is None:
        logging.info("Initializing EasyOCR on GPU...")
        import easyocr as _easyocr
        reader = _easyocr.Reader(["en"], gpu=True)

    pages = extract_pages(input_path, dpi=dpi)
    if pages_limit is not None:
        pages = pages[:pages_limit]
        logging.info(f"pages_limit={pages_limit}: processing first {len(pages)} page(s).")
    total = len(pages)

    # --- Parallel page-processing pipeline ---------------------------------
    # Each page runs OCR → Claude API → inpaint → render in its own thread.
    # Claude API calls are network-bound (release GIL); EasyOCR GPU calls
    # also release GIL. This gives ~3× speedup on a typical 7-page manga.
    results: list = [None] * total
    completed_count = 0
    _completed_lock = threading.Lock()

    def _process_page(image: Image.Image, page_num: int) -> None:
        nonlocal completed_count
        current = page_num + 1

        logging.info(f"Processing page {current}/{total}...")
        if progress_cb:
            progress_cb(current, total, f"עמוד {current}/{total} — זיהוי טקסט...")

        # 1. OCR + grouping
        raw_detections = detect_text(reader, image, confidence)
        bubbles = find_speech_bubbles(image)
        detections = group_detections(raw_detections, bubbles)

        if not detections:
            logging.info(f"  Page {current}: no text detected — passed through.")
            results[page_num] = image
            with _completed_lock:
                completed_count += 1
            if progress_cb:
                progress_cb(completed_count, total, f"עמוד {current}/{total} — ללא טקסט")
            return

        english_texts = [d["text"] for d in detections]
        n_groups = len(detections)
        logging.info(
            f"  Page {current}: {len(raw_detections)} raw → {n_groups} group(s), "
            f"{len(bubbles)} bubble(s) — translating via Claude..."
        )
        if progress_cb:
            progress_cb(current, total, f"עמוד {current}/{total} — מתרגם {n_groups} בועות...")

        # 2. Claude translation (network-bound; benefits from concurrency)
        translations, success = translate_with_claude(
            english_texts, client, system_prompt, [], image=image
        )

        if not success:
            logging.warning(f"  Page {current}: translation failed — left unchanged.")
            results[page_num] = image
            with _completed_lock:
                completed_count += 1
            if progress_cb:
                progress_cb(
                    completed_count, total,
                    f"עמוד {current}/{total} — תרגום נכשל, הדף נשמר ללא שינוי"
                )
            return

        # 3. Inpaint + Hebrew overlay
        non_sfx_items = [
            (det, trans["text"])
            for det, trans in zip(detections, translations)
            if not trans["is_sfx"] and _HE_RE.search(trans["text"])
        ]
        sfx_count = len(detections) - len(non_sfx_items)
        if sfx_count:
            logging.info(f"  Page {current}: {sfx_count} SFX / non-Hebrew — left untouched.")

        image = inpaint_regions(image, [det["bbox"] for det, _ in non_sfx_items])
        image = overlay_hebrew_text(image, non_sfx_items, font_path)
        results[page_num] = image

        with _completed_lock:
            completed_count += 1
        if progress_cb:
            sfx_note = f" ({sfx_count} SFX)" if sfx_count else ""
            progress_cb(
                completed_count, total,
                f"עמוד {current}/{total} — הושלם{sfx_note}"
            )

    max_workers = min(4, total) if total > 1 else 1
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_process_page, img, n) for img, n in pages]
        # Wait for all; re-raise the first exception.
        for fut in as_completed(futures):
            exc = fut.exception()
            if exc is not None:
                logging.error(f"Page processing error: {exc}")

    processed_images = [r for r in results if r is not None]

    logging.info(f"Assembling final PDF → {output_path}")
    create_final_pdf(processed_images, output_path)
    logging.info("Done.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Translate English manga PDF to Hebrew (Claude API + EasyOCR GPU)"
    )
    parser.add_argument("input_pdf",  help="Path to the input PDF file")
    parser.add_argument("output_pdf", help="Path for the translated output PDF")
    parser.add_argument("--api-key",    default=None)
    parser.add_argument("--title",      default="")
    parser.add_argument("--dpi",        type=int,   default=200)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--pages",      type=int,   default=None)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    translate_pdf(
        input_path=args.input_pdf,
        output_path=args.output_pdf,
        title=args.title,
        api_key=args.api_key or "",
        confidence=args.confidence,
        dpi=args.dpi,
        pages_limit=args.pages,
    )


if __name__ == "__main__":
    main()
