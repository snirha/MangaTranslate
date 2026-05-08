"""
app.py — Flask web server for the Manga Translator.

Run:
    python app.py
The server reads ANTHROPIC_API_KEY from the .env file in the project root.
Then open http://localhost:5000
"""

import json
import logging
import os
import queue
import threading
import uuid
from datetime import datetime
from pathlib import Path

def _load_env_file(path: Path) -> None:
    """Load key=value pairs from a .env file into os.environ (no overwrite).
    Handles UTF-8 with or without BOM, and files without a trailing newline.
    """
    try:
        # utf-8-sig strips the BOM if present; works identically to utf-8 otherwise.
        text = path.read_bytes().decode("utf-8-sig")
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            # Overwrite if the key is missing OR currently empty.
            if key and not os.environ.get(key):
                os.environ[key] = value
    except FileNotFoundError:
        pass

# Candidate .env paths — tries both ".env" and "env" (no dot) in project root and cwd.
_ENV_CANDIDATES = [
    Path(__file__).parent / ".env",
    Path(__file__).parent / "env",
    Path.cwd() / ".env",
    Path.cwd() / "env",
]

try:
    from dotenv import load_dotenv
    for _p in _ENV_CANDIDATES:
        load_dotenv(_p, override=False)
except ImportError:
    for _p in _ENV_CANDIDATES:
        _load_env_file(_p)

from flask import Flask, Response, jsonify, render_template, request, send_file

from translate_manga import ensure_font, translate_pdf

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)

# Log API key status at startup so the user knows immediately.
_api_key = os.environ.get("ANTHROPIC_API_KEY", "")
if _api_key and _api_key.startswith("sk-ant-api03-sk-ant-"):
    logging.error(
        "ANTHROPIC_API_KEY has a DUPLICATE prefix (sk-ant-api03- appears twice). "
        "Open the env file and paste a fresh key from https://console.anthropic.com/settings/keys"
    )
elif _api_key and not _api_key.startswith("sk-ant-"):
    logging.warning(
        "ANTHROPIC_API_KEY does not start with 'sk-ant-' — it may be invalid."
    )
elif _api_key:
    logging.info("ANTHROPIC_API_KEY loaded OK.")
else:
    logging.warning(
        "ANTHROPIC_API_KEY not found! "
        "Create a .env file in the project folder with:\n"
        "  ANTHROPIC_API_KEY=sk-ant-..."
    )

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500 MB upload limit

BASE_DIR   = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
HISTORY_FILE = BASE_DIR / "history.json"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# In-memory job registry.
# { job_id: { "status": "running"|"done"|"error", "queue": Queue, ... } }
_jobs: dict = {}
_jobs_lock = threading.Lock()

# Global EasyOCR reader — loaded once at startup (slow, ~10s).
_reader = None
_reader_lock = threading.Lock()


def get_reader():
    global _reader
    with _reader_lock:
        if _reader is None:
            logging.info("Loading EasyOCR (GPU)...")
            import easyocr
            _reader = easyocr.Reader(["en"], gpu=True)
            logging.info("EasyOCR ready.")
    return _reader


# Pre-download the Heebo font at startup so it's ready immediately.
ensure_font(BASE_DIR / "fonts")


# ---------------------------------------------------------------------------
# History helpers
# ---------------------------------------------------------------------------

def _load_history() -> list:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def _save_history_entry(entry: dict) -> None:
    history = _load_history()
    history.insert(0, entry)
    HISTORY_FILE.write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _remove_history_entry(job_id: str) -> None:
    history = [h for h in _load_history() if h.get("job_id") != job_id]
    HISTORY_FILE.write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Background job
# ---------------------------------------------------------------------------

def _run_job(job_id: str, input_path: Path, output_path: Path, title: str, api_key: str) -> None:
    q = _jobs[job_id]["queue"]

    def progress_cb(current: int, total: int, msg: str) -> None:
        event = {"page": current, "total": total, "msg": msg, "status": "running"}
        with _jobs_lock:
            _jobs[job_id].update({"page": current, "total": total, "msg": msg})
        q.put(event)

    try:
        translate_pdf(
            input_path=str(input_path),
            output_path=str(output_path),
            title=title,
            api_key=api_key,
            progress_cb=progress_cb,
            reader=get_reader(),
        )
        with _jobs_lock:
            _jobs[job_id]["status"] = "done"
        q.put({"status": "done", "job_id": job_id})

        # Persist to history.
        _save_history_entry({
            "job_id":    job_id,
            "title":     title or input_path.stem.replace("-", " ").replace("_", " "),
            "filename":  input_path.name,
            "output":    str(output_path),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        })

    except Exception as exc:
        logging.exception(f"Job {job_id} failed: {exc}")
        with _jobs_lock:
            _jobs[job_id]["status"] = "error"
            _jobs[job_id]["msg"] = str(exc)
        q.put({"status": "error", "msg": str(exc)})
    finally:
        # Clean up the uploaded input file.
        try:
            input_path.unlink(missing_ok=True)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/static/fonts/<path:filename>")
def serve_font(filename):
    """Serve font files from the project-level fonts/ directory."""
    return send_file(str(BASE_DIR / "fonts" / filename))

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/job/<job_id>")
def job_info(job_id: str):
    """Simple JSON (non-SSE) status endpoint for the JS fallback."""
    if job_id not in _jobs:
        return jsonify({"status": "unknown"}), 404
    job = _jobs[job_id]
    resp = {
        "status": job.get("status", "unknown"),
        "page":   job.get("page", 0),
        "total":  job.get("total", 0),
    }
    if job.get("status") == "error":
        resp["msg"] = job.get("msg", "שגיאה לא ידועה")
    return jsonify(resp)


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "לא נשלח קובץ"}), 400

    f = request.files["file"]
    if not f.filename or not f.filename.lower().endswith(".pdf"):
        return jsonify({"error": "יש להעלות קובץ PDF"}), 400

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return jsonify({"error": "מפתח API חסר — צור קובץ .env בתיקיית הפרויקט עם השורה: ANTHROPIC_API_KEY=sk-ant-..."}), 400

    title = ""
    job_id   = uuid.uuid4().hex
    safe_name = Path(f.filename).name  # strip directory traversal

    input_path  = UPLOAD_DIR / f"{job_id}_{safe_name}"
    output_path = OUTPUT_DIR / f"{job_id}_hebrew.pdf"

    f.save(str(input_path))

    q = queue.Queue()
    with _jobs_lock:
        _jobs[job_id] = {
            "status":   "running",
            "queue":    q,
            "page":     0,
            "total":    0,
            "filename": safe_name,
            "title":    title,
            "output":   str(output_path),
        }

    t = threading.Thread(
        target=_run_job,
        args=(job_id, input_path, output_path, title, api_key),
        daemon=True,
    )
    t.start()

    return jsonify({"job_id": job_id})


@app.route("/status/<job_id>")
def status(job_id: str):
    if job_id not in _jobs:
        return jsonify({"error": "Job not found"}), 404

    def generate():
        q = _jobs[job_id]["queue"]
        # If the job already finished before the client connected, send a
        # synthetic final event from the current state.
        current_status = _jobs[job_id].get("status")
        if current_status in ("done", "error"):
            event = {"status": current_status, "job_id": job_id}
            if current_status == "error":
                event["msg"] = _jobs[job_id].get("msg", "שגיאה לא ידועה")
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            return

        while True:
            try:
                event = q.get(timeout=30)
            except queue.Empty:
                # Heartbeat to keep the connection alive.
                yield "data: {\"heartbeat\": true}\n\n"
                continue
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event.get("status") in ("done", "error"):
                break

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.route("/download/<job_id>")
def download(job_id: str):
    if job_id not in _jobs:
        # Try to find it in history (server restart case).
        for entry in _load_history():
            if entry.get("job_id") == job_id:
                output_path = Path(entry["output"])
                if output_path.exists():
                    fname = f"{entry.get('title', 'manga')}_hebrew.pdf"
                    return send_file(str(output_path), as_attachment=True, download_name=fname)
        return jsonify({"error": "Job not found"}), 404

    job = _jobs[job_id]
    if job["status"] != "done":
        return jsonify({"error": "Job not complete yet"}), 400

    output_path = Path(job["output"])
    if not output_path.exists():
        return jsonify({"error": "Output file missing"}), 404

    title = job.get("title") or Path(job.get("filename", "manga")).stem
    fname = f"{title}_hebrew.pdf"
    return send_file(str(output_path), as_attachment=True, download_name=fname)


@app.route("/history")
def history():
    return jsonify(_load_history())


@app.route("/history/<job_id>", methods=["DELETE"])
def delete_history(job_id: str):
    # Remove from history file.
    _remove_history_entry(job_id)

    # Delete output file.
    for entry in _load_history():
        pass  # already removed above

    # Also try to find and delete output via the jobs dict.
    output_path = None
    with _jobs_lock:
        if job_id in _jobs:
            output_path = Path(_jobs[job_id].get("output", ""))
            del _jobs[job_id]

    if output_path is None:
        # Reconstruct path from convention.
        output_path = OUTPUT_DIR / f"{job_id}_hebrew.pdf"

    try:
        output_path.unlink(missing_ok=True)
    except Exception:
        pass

    return jsonify({"ok": True})


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Eager-load EasyOCR in a background thread so the server is ready
    # immediately and OCR is warm by the time the first job arrives.
    threading.Thread(target=get_reader, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
