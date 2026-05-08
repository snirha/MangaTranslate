# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project does

Automatically translates English manga PDFs to Hebrew. Offers two entry points:
- **Web app** (`app.py`) — Flask server with drag-and-drop UI, SSE progress streaming, and job history
- **CLI** (`translate_manga.py`) — direct script for batch/scripted use

Pipeline per page:

1. **EasyOCR** (GPU) detects English text → raw bboxes
2. **`find_speech_bubbles`** (cv2 contours) finds white bubble regions
3. **`group_detections`** (Union-Find) merges per-line bboxes into speech-bubble clusters using both contour membership and proximity
4. **Claude API** (`claude-opus-4-5`) translates all texts from the page in one call, returning JSON `{"translations": [{id, text, is_sfx}]}`; the system prompt is cached with `cache_control: ephemeral`
5. SFX entries (sound effects) are skipped entirely — art is preserved
6. **`inpaint_regions`** (cv2 TELEA) erases English text regions in a single content-aware pass
7. **`overlay_hebrew_text`** renders wrapped multi-line Hebrew (Heebo variable font, bidi-shaped) centred inside each bbox
8. **PyMuPDF** assembles translated pages into the output PDF

## Running

### Web server (primary)

```bash
# Install deps (one-time)
pip install -r requirements.txt

# GPU support for RTX 5090 (Blackwell, sm_120) — requires CUDA 12.8+
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Create API key file
echo ANTHROPIC_API_KEY=sk-ant-... > env

# Start server
python app.py
# Open http://localhost:5000
```

EasyOCR is pre-loaded in a background thread at startup (~10s warm-up). The server is `threaded=True`, so jobs run without blocking other requests.

### CLI (direct)

```bash
# Quick test (first 3 pages)
python translate_manga.py "input.pdf" test_out.pdf --pages 3 --title "Solo Leveling"

# Full run
python translate_manga.py input.pdf output.pdf \
  --api-key sk-ant-...   # or set ANTHROPIC_API_KEY env var
  --title "Manga Name"
  --dpi 200              # rasterization DPI (default: 200)
  --confidence 0.25      # EasyOCR min confidence (default: 0.25)
  --pages N              # process only first N pages
```

## Key constants to tune

| Constant | Location | Effect |
|---|---|---|
| `HISTORY_WINDOW` | module top | How many prior pages Claude sees as dialogue context (default 4) |
| `JPEG_QUALITY` | module top | Output PDF image quality (default 90) |
| `MANGA_TERMINOLOGY` | module top | Fixed EN→HE term mapping enforced in every Claude call |
| `gap_px` in `group_detections` | function default | Max vertical gap (px) to merge OCR lines into one bubble |
| `padding` in `inpaint_regions` | function default | Extra pixels erased around each bbox (default 6) |
| bubble area filter | `find_speech_bubbles` | `0.002–0.25` of page area; adjust if bubbles are misdetected |

## Architecture notes

### Web app (`app.py`)

- **Job registry** — `_jobs` dict (in-memory) keyed by UUID hex, protected by `_jobs_lock`. Persisted as `history.json` (top-level) after each completed job.
- **Progress streaming** — `/status/<job_id>` is an SSE endpoint. The background thread pushes `{"page", "total", "msg", "status"}` events into a `queue.Queue`; the SSE generator drains it. `/job/<job_id>` is a plain JSON fallback for polling.
- **File lifecycle** — uploaded PDFs saved to `uploads/`, outputs to `outputs/`. Input is deleted after the job finishes. Outputs persist until the user deletes the history entry.
- **API key** — read from `env` or `.env` in the project root (no dot form is intentional for Windows). `app.py` validates the key format at startup and logs warnings.
- **EasyOCR singleton** — `get_reader()` loads the model once; subsequent jobs reuse it. Pre-warmed in a daemon thread at startup.

### `translate_manga.py`

**Single-module design** — no packages, no config files.

**Translation output format** — Claude must return strict JSON:
```json
{"translations": [{"id": 1, "text": "...", "is_sfx": false}]}
```
`_parse_claude_json` has a 3-stage fallback: direct parse → strip bidi/control chars → numbered-line regex extraction. Returning `is_sfx: true` causes the detection to be silently skipped (no erasure, no overlay).

**Hebrew rendering pipeline** — Hebrew must go through `prepare_hebrew_text` (arabic_reshaper → bidi reorder) *before* Pillow draws it. Text wrapping happens in *logical* order (pre-bidi) via `wrap_hebrew_text`, then each line is shaped individually. Wrapping post-bidi would scramble word order.

**Font cache** — `_FONT_CACHE` dict keyed by `(path, size)` avoids repeated TTF parsing. Always use `get_font(font_path, size)` instead of `ImageFont.truetype` directly.

**Inpainting order** — Translation must complete *before* inpainting so SFX detections can be excluded from the mask. Do not erase before translating.

**GPU requirement** — `easyocr.Reader(["en"], gpu=True)`. On RTX 5090 (Blackwell, sm_120), requires `torch` built for CUDA 12.8+ from `https://download.pytorch.org/whl/cu128`.

**Font auto-download** — `ensure_font()` downloads Heebo variable font from GitHub into `./fonts/` on first run; called at module import time in `app.py`.
