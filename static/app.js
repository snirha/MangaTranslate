"use strict";

// ── Element refs ────────────────────────────────────────────────
const dropZone      = document.getElementById("drop-zone");
const fileInput     = document.getElementById("file-input");
const dropLabel     = document.getElementById("drop-label");
const translateBtn  = document.getElementById("translate-btn");
const uploadError   = document.getElementById("upload-error");
const uploadCard    = document.getElementById("upload-card");
const progressCard  = document.getElementById("progress-card");
const progressTitle = document.getElementById("progress-title");
const pageCounter   = document.getElementById("page-counter");
const progressPct   = document.getElementById("progress-pct");
const progressFill  = document.getElementById("progress-fill");
const progressEta   = document.getElementById("progress-eta");
const pageTimeline  = document.getElementById("page-timeline");
const logBox        = document.getElementById("log-box");
const doneArea      = document.getElementById("done-area");
const downloadBtn   = document.getElementById("download-btn");
const newBtn        = document.getElementById("new-btn");
const errorArea     = document.getElementById("error-area");
const errorMsgBig   = document.getElementById("error-msg-big");
const retryBtn      = document.getElementById("retry-btn");
const historyGrid   = document.getElementById("history-grid");
const emptyHistory  = document.getElementById("empty-history");
const toastEl       = document.getElementById("toast");

let selectedFile = null;
let currentJobId = null;
let eventSource  = null;

// ETA tracking
let etaStartTime = null;
let etaPageTimes = [];

// ── Drag & drop ─────────────────────────────────────────────────
dropZone.addEventListener("click", () => fileInput.click());

dropZone.addEventListener("dragover", e => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));

dropZone.addEventListener("drop", e => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const f = e.dataTransfer.files[0];
  if (f) setFile(f);
});

fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) setFile(fileInput.files[0]);
});

function setFile(f) {
  if (!f.name.toLowerCase().endsWith(".pdf")) {
    showUploadError("יש לבחור קובץ PDF בלבד.");
    return;
  }
  selectedFile = f;
  dropZone.classList.add("has-file");

  const sizeMB = (f.size / 1024 / 1024).toFixed(1);
  dropLabel.innerHTML = `<span class="file-badge">📄 ${escHtml(f.name)} · ${sizeMB} MB</span>`;
  dropLabel.classList.add("chosen");

  hideUploadError();
  translateBtn.disabled = false;
}

// ── Upload & start job ───────────────────────────────────────────
translateBtn.addEventListener("click", startTranslation);

async function startTranslation() {
  if (!selectedFile) return;
  hideUploadError();
  translateBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", selectedFile);

  let resp;
  try {
    resp = await fetch("/upload", { method: "POST", body: formData });
  } catch (err) {
    showUploadError("שגיאת רשת — ודא שהשרת פועל.");
    translateBtn.disabled = false;
    return;
  }

  const data = await resp.json();
  if (!resp.ok || data.error) {
    showUploadError(data.error || "שגיאה לא ידועה");
    translateBtn.disabled = false;
    return;
  }

  currentJobId = data.job_id;
  showProgressCard();
  openEventSource(currentJobId);
}

// ── SSE progress ─────────────────────────────────────────────────
function openEventSource(jobId) {
  if (eventSource) { eventSource.close(); eventSource = null; }

  eventSource = new EventSource(`/status/${jobId}`);

  eventSource.onmessage = e => {
    const ev = JSON.parse(e.data);

    if (ev.heartbeat) return;

    if (ev.status === "running") {
      const { page, total, msg } = ev;
      updateProgress(page, total, msg);
    } else if (ev.status === "done") {
      eventSource.close();
      onDone(jobId);
    } else if (ev.status === "error") {
      eventSource.close();
      onError(ev.msg || "שגיאה לא ידועה");
    }
  };

  eventSource.onerror = () => {
    eventSource.close();
    setTimeout(() => checkFinalStatus(jobId), 800);
  };
}

async function checkFinalStatus(jobId) {
  try {
    const resp = await fetch(`/job/${jobId}`);
    const data = await resp.json();
    if (data.status === "done") {
      onDone(jobId);
    } else if (data.status === "error") {
      onError(data.msg || "שגיאה לא ידועה");
    } else {
      openEventSource(jobId);
    }
  } catch {
    onError("אבדה ההתחברות לשרת");
  }
}

function updateProgress(page, total, msg) {
  const pct = total > 0 ? Math.round((page / total) * 100) : 0;
  progressFill.style.width = pct + "%";
  progressPct.textContent = pct + "%";
  pageCounter.textContent = `עמוד ${page} / ${total}`;

  // ETA calculation
  const now = Date.now();
  if (etaStartTime && page > 0) {
    etaPageTimes.push(now);
    const elapsed = (now - etaStartTime) / 1000;
    const avgPerPage = elapsed / page;
    const remaining = Math.max(0, (total - page) * avgPerPage);
    if (remaining > 0) {
      progressEta.textContent = `כ-${Math.ceil(remaining)} שניות נותרו`;
    } else {
      progressEta.textContent = "";
    }
  }

  // Add page chip to timeline
  const isDone = msg.includes("הושלם") || msg.includes("ללא טקסט");
  const isFail = msg.includes("נכשל");
  addPageChip(page, isDone ? "done" : isFail ? "fail" : "");

  const line = document.createElement("p");
  line.textContent = msg;
  logBox.appendChild(line);
  logBox.scrollTop = logBox.scrollHeight;
}

function addPageChip(page, status) {
  const existing = pageTimeline.querySelector(`[data-page="${page}"]`);
  if (existing) {
    existing.className = `page-chip ${status}`;
    existing.textContent = status === "done" ? `✓ ${page}` : status === "fail" ? `✗ ${page}` : `⋯ ${page}`;
    return;
  }
  const chip = document.createElement("span");
  chip.className = `page-chip ${status}`;
  chip.dataset.page = page;
  chip.textContent = status === "done" ? `✓ ${page}` : status === "fail" ? `✗ ${page}` : `⋯ ${page}`;
  pageTimeline.appendChild(chip);
}

function onDone(jobId) {
  progressFill.style.width = "100%";
  progressPct.textContent  = "100%";
  progressTitle.textContent = "✅ התרגום הושלם!";
  progressEta.textContent = "";

  appendLog("✅ הושלם! הקובץ מוכן להורדה.");
  downloadBtn.onclick = () => { window.location.href = `/download/${jobId}`; };
  doneArea.hidden = false;

  showToast("התרגום הושלם בהצלחה!", "success");
  loadHistory();
}

function onError(msg) {
  progressTitle.textContent = "שגיאה";
  errorMsgBig.textContent   = msg;
  errorArea.hidden = false;
  progressEta.textContent = "";
  appendLog("❌ שגיאה: " + msg);
  showToast("שגיאה בתרגום", "error");
}

function appendLog(msg) {
  const p = document.createElement("p");
  p.textContent = msg;
  logBox.appendChild(p);
  logBox.scrollTop = logBox.scrollHeight;
}

// ── Toast notifications ──────────────────────────────────────────
let toastTimeout = null;
function showToast(msg, type = "") {
  toastEl.textContent = msg;
  toastEl.className = `toast ${type} show`;
  if (toastTimeout) clearTimeout(toastTimeout);
  toastTimeout = setTimeout(() => {
    toastEl.classList.remove("show");
  }, 3500);
}

// ── UI state helpers ─────────────────────────────────────────────
function showProgressCard() {
  uploadCard.hidden   = true;
  progressCard.hidden = false;
  doneArea.hidden     = true;
  errorArea.hidden    = true;
  logBox.innerHTML    = "";
  pageTimeline.innerHTML = "";
  progressFill.style.width = "0%";
  progressPct.textContent  = "0%";
  pageCounter.textContent  = "עמוד 0 / 0";
  progressTitle.textContent = "מתרגם…";
  progressEta.textContent = "";
  etaStartTime = Date.now();
  etaPageTimes = [];
}

function resetToUpload() {
  selectedFile = null;
  fileInput.value = "";
  dropLabel.innerHTML = `גרור קובץ PDF לכאן<br><span class="drop-sub">או לחץ לבחירה מהמחשב</span>`;
  dropLabel.classList.remove("chosen");
  dropZone.classList.remove("has-file");
  translateBtn.disabled = true;
  uploadCard.hidden   = false;
  progressCard.hidden = true;
  doneArea.hidden     = true;
  errorArea.hidden    = true;
  if (eventSource) { eventSource.close(); eventSource = null; }
}

newBtn.addEventListener("click", resetToUpload);
retryBtn.addEventListener("click", resetToUpload);

function showUploadError(msg) {
  uploadError.textContent = msg;
  uploadError.hidden = false;
}

function hideUploadError() {
  uploadError.hidden = true;
}

// ── History ──────────────────────────────────────────────────────
async function loadHistory() {
  try {
    const resp = await fetch("/history");
    const items = await resp.json();
    renderHistory(items);
  } catch {
    // Silently ignore.
  }
}

function renderHistory(items) {
  if (!items || items.length === 0) {
    historyGrid.innerHTML = "";
    historyGrid.appendChild(emptyHistory);
    emptyHistory.hidden = false;
    return;
  }

  emptyHistory.hidden = true;

  const existing = historyGrid.querySelectorAll(".history-item");
  existing.forEach(el => el.remove());

  for (const item of items) {
    const card = buildHistoryCard(item);
    historyGrid.appendChild(card);
  }
}

function buildHistoryCard(item) {
  const fmtDate = item.timestamp
    ? new Date(item.timestamp).toLocaleString("he-IL", {
        day: "2-digit", month: "2-digit", year: "numeric",
        hour: "2-digit", minute: "2-digit",
      })
    : "";

  const div = document.createElement("div");
  div.className = "history-item";
  div.innerHTML = `
    <div class="history-info">
      <div class="history-title">${escHtml(item.title || item.filename)}</div>
      <div class="history-filename">${escHtml(item.filename || "")}</div>
      <div class="history-date">${escHtml(fmtDate)}</div>
    </div>
    <div class="history-actions">
      <a class="icon-btn" title="הורד" href="/download/${escHtml(item.job_id)}">⬇</a>
      <button class="icon-btn delete" title="מחק" data-job="${escHtml(item.job_id)}">🗑</button>
    </div>
  `;

  div.querySelector(".delete").addEventListener("click", async () => {
    await deleteHistoryItem(item.job_id, div);
  });

  return div;
}

async function deleteHistoryItem(jobId, cardEl) {
  try {
    await fetch(`/history/${jobId}`, { method: "DELETE" });
    cardEl.remove();
    if (!historyGrid.querySelector(".history-item")) {
      historyGrid.appendChild(emptyHistory);
      emptyHistory.hidden = false;
    }
    showToast("נמחק בהצלחה");
  } catch {
    // Silently ignore.
  }
}

// ── Utils ─────────────────────────────────────────────────────────
function escHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ── Hero CTA → scroll to upload card ─────────────────────────────
const heroCta = document.getElementById("hero-cta");
if (heroCta) {
  heroCta.addEventListener("click", () => {
    document.getElementById("upload-card").scrollIntoView({ behavior: "smooth" });
  });
}

// ── Init ──────────────────────────────────────────────────────────
loadHistory();
