const VIEW_META = {
  dashboard: ["Overview & Analytics", "Real-time incremental indexing telemetry, cumulative savings & benchmark proof"],
  library: ["Document Library", "Upload, version, inspect, and manage slides, PDFs, and PPTX decks"],
  lab: ["Live Diff Lab", "Interactive SSIM, noise-filter, ORB shift alignment & ROI tuning playground"],
  chat: ["AI Assistant (RAG)", "Ask grounded questions across all indexed documents or a single slide"],
  logs: ["Live Logs & Worker Queue", "Real-time WebSocket pipeline stream & background job monitor"],
  settings: ["Settings", "Persistent runtime configuration stored safely in SQLite"],
};

let selectedPreset = "edited_slide";
let watcherRunning = false;
let activeView = "dashboard";
let defaults = {
  ssim_threshold: 0.999,
  diff_binary_threshold: 35,
  min_contour_area: 120,
  merge_padding_x: 28,
  merge_padding_y: 18,
  crop_padding: 12,
  gaussian_blur_kernel: 5,
  morph_open_kernel: 3,
  enable_shift_alignment: true,
  enable_layout_chunking: true,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(v) {
  return String(v ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
}

function toast(msg, kind = "info") {
  const wrap = $("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  wrap.appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

function switchView(view) {
  activeView = view;
  document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
  const [title, sub] = VIEW_META[view] || ["visual-diff-sync", ""];
  $("page-title").textContent = title;
  $("page-sub").textContent = sub;

  if (view === "dashboard") loadAnalytics();
  if (view === "library") loadLibrary();
  if (view === "chat") { loadLibrary(); loadChatHistory(); }
  if (view === "logs") loadJobs();
  if (view === "settings") loadSettings();
}

function updateBadges(mode, count) {
  const qBadge = $("qdrant-badge");
  if (mode === "docker") { qBadge.className = "badge badge-ok"; qBadge.textContent = "Server :6333"; }
  else if (mode === "local") { qBadge.className = "badge badge-ok"; qBadge.textContent = "Local Disk"; }
  else { qBadge.className = "badge badge-warn"; qBadge.textContent = mode || "memory"; }
  if (typeof count === "number") $("points-badge").textContent = `${count} pts`;
}

function updateWatcherUI(running) {
  watcherRunning = Boolean(running);
  $("watcher-badge").className = `badge ${watcherRunning ? "badge-ok" : "badge-neutral"}`;
  $("watcher-badge").textContent = watcherRunning ? "Watcher: running" : "Watcher: stopped";
  $("watcher-toggle-btn").textContent = watcherRunning ? "Stop Watcher" : "Start Watcher";
  $("watcher-toggle-btn").className = `btn ${watcherRunning ? "btn-danger" : "btn-secondary"}`;
}

// ─── Dashboard & Analytics ───────────────────────────────────────────────────
function renderBenchmark(b) {
  if (!b) return;
  $("kpi-bench").textContent = `${b.savings.ocr_time_reduction_pct}%`;
  $("kpi-bench-sub").textContent = `${(b.baseline.ocr_ms / 1000).toFixed(1)}s → ${(b.visual_diff.ocr_ms / 1000).toFixed(1)}s OCR`;
  $("bench-subtitle").textContent = `${b.slides_total}-slide deck · ${b.slides_edited} edited · 1 region each`;
  const rows = [
    ["OCR Time (ms)", b.baseline.ocr_ms, b.visual_diff.ocr_ms, "ms", `${b.savings.ocr_time_reduction_pct}% faster`],
    ["Total Pipeline Time (ms)", b.baseline.total_ms, b.visual_diff.total_ms, "ms", `${b.savings.total_time_reduction_pct}% faster`],
    ["Chunks Embedded", b.baseline.chunks_embedded, b.visual_diff.chunks_embedded, "chunks", `${b.savings.chunk_reduction_pct}% fewer`],
    ["Est. Tokens Embedded", b.baseline.estimated_tokens, b.visual_diff.estimated_tokens, "tokens", `${b.savings.token_reduction_pct}% fewer`],
  ];
  $("bench-bars").innerHTML = rows.map(([t, base, diff, unit, note]) => {
    const pct = base > 0 ? Math.max(2, (diff / base) * 100) : 0;
    return `
      <div>
        <div class="bench-row-head"><strong>${escapeHtml(t)}</strong><span class="accent-emerald">${escapeHtml(note)}</span></div>
        <div class="bar-track"><div class="bar-fill bar-base" style="width:100%"></div></div>
        <div class="bar-track"><div class="bar-fill bar-diff" style="width:${pct.toFixed(1)}%"></div></div>
        <div class="bar-legend"><span>Baseline: ${base} ${unit}</span><span>Visual Diff: ${diff} ${unit}</span></div>
      </div>`;
  }).join("");
}

async function loadAnalytics() {
  const res = await fetch("/api/analytics");
  const data = await res.json();
  const s = data.stats || {};
  $("kpi-docs").textContent = s.documents_count ?? 0;
  $("kpi-saved").textContent = `${((s.total_ocr_ms_saved || 0) / 1000).toFixed(1)}s`;
  $("kpi-edits").textContent = s.total_edits ?? 0;
  $("kpi-skips-sub").textContent = `${s.total_skips ?? 0} noise saves skipped`;
  renderBenchmark(data.benchmark);

  const hist = data.history || [];
  const tbody = $("recent-history-tbody");
  if (!hist.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty-cell">No sync events yet. Upload a document or click <strong>Load 3 Sample Slides</strong> in the Library.</td></tr>`;
    return;
  }
  tbody.innerHTML = hist.slice(0, 12).map((h) => {
    const cls = h.event_type === "changed" ? "badge-ok" : h.event_type === "unchanged" ? "badge-warn" : "badge-neutral";
    return `
      <tr>
        <td><code>${escapeHtml(h.file_name)}</code></td>
        <td>v${h.version}</td>
        <td><span class="badge ${cls}">${escapeHtml(h.event_type)}</span></td>
        <td>${h.ssim_score ? h.ssim_score.toFixed(4) : "—"}</td>
        <td>${h.est_ocr_saved_ms > 0 ? `${(h.est_ocr_saved_ms / 1000).toFixed(1)}s` : "—"}</td>
      </tr>`;
  }).join("");
}

// ─── Document Library ────────────────────────────────────────────────────────
async function uploadLibraryFile(file, targetName = "") {
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("target_name", targetName);
  const res = await fetch("/api/library/upload", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) {
    toast(data.detail || "Upload failed", "err");
    return;
  }
  toast(`Queued ${data.file_name} (job ${data.job.job_id})`, "ok");
  await loadJobs();
}

async function loadLibrary() {
  const res = await fetch("/api/documents");
  const data = await res.json();
  const docs = data.documents || [];

  // Update AI chat document scope dropdown.
  const scope = $("chat-scope");
  const prev = scope.value;
  scope.innerHTML = `<option value="all">All indexed documents</option>` +
    docs.map((d) => `<option value="${escapeHtml(d.file_name)}">${escapeHtml(d.file_name)}</option>`).join("");
  if ([...scope.options].some((o) => o.value === prev)) scope.value = prev;

  const grid = $("library-grid");
  if (!docs.length) {
    grid.innerHTML = `<div class="empty-state">Your library is empty. Click <strong>Load 3 Sample Slides</strong> or upload an image / PDF / PPTX.</div>`;
    return;
  }
  grid.innerHTML = docs.map((d) => {
    const fn = escapeHtml(d.file_name);
    const enc = encodeURIComponent(d.file_name);
    const statusCls = d.last_status === "changed" ? "badge-ok" : d.last_status === "unchanged" ? "badge-warn" : "badge-neutral";
    return `
      <div class="doc-card">
        <div class="doc-thumb"><img src="/api/library/preview/${enc}?t=${encodeURIComponent(d.updated_at)}" alt="${fn}" /></div>
        <div class="doc-body">
          <div class="doc-name">${fn}</div>
          <div class="doc-stats">
            <span class="badge ${statusCls}">v${d.current_version} · ${escapeHtml(d.last_status)}</span>
            <span>${d.chunk_count} chunk(s)</span>
            <span>saved ${(d.total_ocr_ms_saved / 1000).toFixed(1)}s</span>
          </div>
          <div class="doc-actions">
            <button class="btn btn-secondary btn-sm" onclick="inspectDocument('${fn}')">Inspect</button>
            <label class="btn btn-primary btn-sm" style="cursor:pointer">
              Upload v${d.current_version + 1}
              <input type="file" accept="image/*" hidden onchange="uploadVersionUpdate(this, '${fn}')" />
            </label>
            <button class="btn btn-danger btn-sm" onclick="deleteDoc('${fn}')">Delete</button>
          </div>
        </div>
      </div>`;
  }).join("");
}

window.uploadVersionUpdate = async (input, targetName) => {
  const file = input.files[0];
  if (file) await uploadLibraryFile(file, targetName);
  input.value = "";
};

window.deleteDoc = async (fileName) => {
  await fetch(`/api/documents/${encodeURIComponent(fileName)}`, { method: "DELETE" });
  toast(`Deleted ${fileName}`, "ok");
  $("doc-detail-panel").classList.add("hidden");
  await loadLibrary();
  await loadStatus();
};

window.inspectDocument = async (fileName) => {
  const panel = $("doc-detail-panel");
  panel.classList.remove("hidden");
  $("detail-title").textContent = `Details — ${fileName}`;
  const enc = encodeURIComponent(fileName);
  $("detail-preview-img").src = `/api/library/preview/${enc}?t=${Date.now()}`;

  const diffImg = $("detail-diff-img");
  diffImg.src = `/api/library/diff/${enc}?t=${Date.now()}`;
  diffImg.classList.remove("hidden");
  diffImg.onerror = () => {
    diffImg.classList.add("hidden");
    $("detail-diff-note").textContent = "No edit diff overlay yet — upload a v2 update to generate ROI boxes.";
  };
  diffImg.onload = () => { $("detail-diff-note").textContent = "Left: latest snapshot · Right: latest red-box ROI diff overlay."; };

  const [chunksRes, histRes] = await Promise.all([
    fetch(`/api/documents/${enc}/chunks`),
    fetch(`/api/documents/${enc}/history`),
  ]);
  const chunks = (await chunksRes.json()).chunks || [];
  const hist = (await histRes.json()).history || [];

  $("detail-chunks").innerHTML = chunks.length
    ? chunks.map((c) => {
        const p = c.payload || {};
        return `<div class="mini-card"><div><code>${escapeHtml(p.bbox_id)}</code> · <span class="badge badge-neutral">${p.is_full_page ? "full" : "region"}</span></div><div style="margin-top:5px">${escapeHtml(p.text || "")}</div></div>`;
      }).join("")
    : `<div class="empty-state">No chunks indexed.</div>`;

  $("detail-history").innerHTML = hist.length
    ? hist.map((h) => `<div class="mini-card"><strong>v${h.version}</strong> · ${escapeHtml(h.event_type)} · SSIM ${h.ssim_score.toFixed(4)} · ${h.rois_count} ROI · ${h.ocr_ms}ms OCR</div>`).join("")
    : `<div class="empty-state">No history yet.</div>`;
};

// ─── Live Diff Lab ───────────────────────────────────────────────────────────
function getSliderParams() {
  return {
    ssim_threshold: parseFloat($("sl-ssim").value),
    diff_binary_threshold: parseInt($("sl-diff-bin").value, 10),
    min_contour_area: parseInt($("sl-min-area").value, 10),
    gaussian_blur_kernel: parseInt($("sl-blur").value, 10),
    morph_open_kernel: parseInt($("sl-morph").value, 10),
    merge_padding_x: parseInt($("sl-merge-x").value, 10),
    merge_padding_y: parseInt($("sl-merge-y").value, 10),
    crop_padding: parseInt($("sl-crop-pad").value, 10),
    enable_shift_alignment: $("chk-shift").checked,
    enable_layout_chunking: $("chk-layout").checked,
  };
}

function bindSliderLabels() {
  [["sl-ssim", "val-ssim", (v) => Number(v).toFixed(3)], ["sl-diff-bin", "val-diff-bin", (v) => v],
   ["sl-min-area", "val-min-area", (v) => v], ["sl-blur", "val-blur", (v) => v],
   ["sl-morph", "val-morph", (v) => v], ["sl-merge-x", "val-merge-x", (v) => v],
   ["sl-merge-y", "val-merge-y", (v) => v], ["sl-crop-pad", "val-crop-pad", (v) => v]].forEach(([id, outId, fmt]) => {
    const el = $(id);
    const sync = () => ($(outId).textContent = fmt(el.value));
    el.addEventListener("input", sync);
    sync();
  });
}

function resetLabSliders() {
  $("sl-ssim").value = defaults.ssim_threshold;
  $("sl-diff-bin").value = defaults.diff_binary_threshold;
  $("sl-min-area").value = defaults.min_contour_area;
  $("sl-blur").value = defaults.gaussian_blur_kernel;
  $("sl-morph").value = defaults.morph_open_kernel;
  $("sl-merge-x").value = defaults.merge_padding_x;
  $("sl-merge-y").value = defaults.merge_padding_y;
  $("sl-crop-pad").value = defaults.crop_padding;
  $("chk-shift").checked = Boolean(defaults.enable_shift_alignment);
  $("chk-layout").checked = Boolean(defaults.enable_layout_chunking);
  bindSliderLabels();
}

function setImg(imgId, phId, url) {
  const img = $(imgId), ph = $(phId);
  if (url) { img.src = url; img.style.display = "block"; ph.style.display = "none"; }
  else { img.style.display = "none"; ph.style.display = "block"; }
}

function setStep(step, cls, meta) {
  const el = document.querySelector(`.pipe-step[data-step="${step}"]`);
  if (!el) return;
  el.classList.remove("done", "skip");
  if (cls) el.classList.add(cls);
  $(`st-${step}`).textContent = meta;
}

function renderLabResult(data) {
  setImg("img-old", "ph-old", data.images.old_data_url);
  setImg("img-new", "ph-new", data.images.new_data_url);
  setImg("img-overlay", "ph-overlay", data.images.overlay_data_url);

  const shift = data.shift_detected || [0, 0];
  const shiftNote = shift[0] || shift[1] ? ` · shift (${shift[0]}, ${shift[1]})px aligned` : "";
  $("viewer-title").textContent = `Visual Comparison — ${data.file_name}`;
  $("viewer-meta").textContent = `${data.image_width}×${data.image_height}px · SSIM ${data.ssim_score.toFixed(4)} · ${data.changed_area_pct}%${shiftNote}`;

  const changed = data.status === "changed" && data.regions_detected > 0;
  setStep("snapshot", "done", data.baseline_seeded ? `${data.baseline_chunks_count} chunk(s)` : `${data.layout_regions_preview} blk`);
  setStep("ssim", changed ? "done" : "skip", `${data.ssim_score.toFixed(4)} (${data.timings_ms.diff_ms}ms)`);
  setStep("roi", changed ? "done" : "skip", `${data.regions_detected} box (${data.changed_area_pct}%)`);
  setStep("ocr", !data.run_sync ? "" : changed ? "done" : "skip", !data.run_sync ? "preview" : changed ? `${data.timings_ms.ocr_ms}ms` : "skipped");
  setStep("qdrant", !data.run_sync ? "" : changed ? "done" : "skip", !data.run_sync ? "preview" : changed ? `+${data.sync.upserted}/-${data.sync.deleted_stale}` : "skipped");

  const banner = $("result-banner");
  banner.className = `result-banner ${changed ? "changed" : "unchanged"}`;
  banner.innerHTML = changed
    ? (data.run_sync
        ? `<strong>Synced!</strong> ${data.regions_detected} ROI (${data.changed_area_pct}% area)${escapeHtml(shiftNote)}. OCR: <strong>${data.timings_ms.ocr_ms}ms</strong>, +${data.sync.upserted}/-${data.sync.deleted_stale} chunks.`
        : `<strong>Change detected (preview):</strong> SSIM <code>${data.ssim_score.toFixed(4)}</code>${escapeHtml(shiftNote)}, ${data.regions_detected} merged ROI (${data.changed_area_pct}% area). Baseline layout split: <strong>${data.layout_regions_preview}</strong> regions.`)
    : `<strong>Skipped as unchanged!</strong> SSIM <code>${data.ssim_score.toFixed(4)}</code>${escapeHtml(shiftNote)} — zero OCR &amp; zero embeddings executed.`;

  $("roi-count-label").textContent = `${data.rois.length} region(s)`;
  $("roi-list").innerHTML = data.rois.length
    ? data.rois.map((r) => `
        <div class="roi-card">
          <div class="roi-crop-wrap"><img src="${r.crop_data_url}" alt="ROI ${r.index}" /></div>
          <div>
            <div class="roi-title"><span>ROI #${r.index}</span><code>${escapeHtml(r.bbox_id)}</code><code>${r.bbox.w}×${r.bbox.h}px</code></div>
            <div class="roi-text">${r.text === null ? "<em>Preview mode — click 'Run Full Sync' for OCR.</em>" : escapeHtml(r.text)}</div>
            <div class="roi-meta"><span>${r.confidence === null ? "OCR pending" : `conf: ${(r.confidence * 100).toFixed(1)}%`}</span><span>${r.content_hash ? `hash: ${escapeHtml(r.content_hash)}` : ""}</span></div>
          </div>
        </div>`).join("")
    : `<div class="empty-state">No changed regions detected. EasyOCR was completely skipped.</div>`;

  if (data.qdrant_mode) updateBadges(data.qdrant_mode, data.total_points);
}

async function runLab(runSync) {
  const btns = [$("preview-btn"), $("sync-btn"), $("queue-btn")];
  btns.forEach((b) => (b.disabled = true));
  $("run-status").textContent = runSync ? "Running pipeline + Qdrant sync..." : "Running fast diff preview...";
  try {
    const oldF = $("old-file").files[0], newF = $("new-file").files[0];
    const fd = new FormData();
    fd.append("run_sync", runSync ? "true" : "false");
    for (const [k, v] of Object.entries(getSliderParams())) fd.append(k, String(v));
    let url = "/api/demo/preset";
    if (oldF && newF) {
      url = "/api/demo/compare";
      fd.append("old_file", oldF);
      fd.append("new_file", newF);
      fd.append("file_name", $("custom-filename").value || newF.name || "custom.png");
    } else {
      fd.append("preset_id", selectedPreset);
    }
    const res = await fetch(url, { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Request failed");
    renderLabResult(data);
    $("run-status").textContent = `Done in ${data.timings_ms.total_ms} ms.`;
    if (runSync) { toast(`Synced ${data.file_name}`, "ok"); await loadLibrary(); }
  } catch (err) {
    $("run-status").textContent = `Error: ${err.message}`;
    toast(err.message, "err");
  } finally {
    btns.forEach((b) => (b.disabled = false));
  }
}

// ─── AI Assistant (Conversational RAG) ───────────────────────────────────────
function renderChatMessages(messages) {
  const box = $("chat-messages");
  if (!messages.length) {
    box.innerHTML = `<div class="empty-state">Ask anything about your synced slides, PDFs, or PPTX decks. Every answer is grounded with inline citations.</div>`;
    return;
  }
  box.innerHTML = messages.map((m) => {
    const cites = (m.sources || []).slice(0, 4).map((s) => {
      const p = s.payload || {};
      return `<span class="badge badge-neutral">${escapeHtml(p.file_name)} · ${escapeHtml(p.bbox_id)} (${Number(s.score).toFixed(2)})</span>`;
    }).join("");
    return `
      <div class="chat-turn">
        <div class="bubble-user">${escapeHtml(m.question)}</div>
        <div class="bubble-ai">
          <div style="margin-bottom:6px"><span class="badge badge-ok">${escapeHtml(m.provider)}</span>${m.file_filter ? ` <span class="badge badge-neutral">scope: ${escapeHtml(m.file_filter)}</span>` : ""}</div>
          <pre>${escapeHtml(m.answer)}</pre>
          ${cites ? `<div class="cite-row">${cites}</div>` : ""}
        </div>
      </div>`;
  }).join("");
  box.scrollTop = box.scrollHeight;
}

async function loadChatHistory() {
  const res = await fetch("/api/chat/history");
  const data = await res.json();
  renderChatMessages(data.messages || []);
}

async function sendQuestion(question) {
  const scope = $("chat-scope").value;
  const res = await fetch(`/api/ask?q=${encodeURIComponent(question)}&file_name=${encodeURIComponent(scope)}`);
  if (!res.ok) {
    toast("Failed to query RAG endpoint", "err");
    return;
  }
  await loadChatHistory();
}

// ─── Jobs, Logs, Settings & Status ───────────────────────────────────────────
async function loadJobs() {
  const res = await fetch("/api/jobs");
  const data = await res.json();
  $("queue-backend-label").textContent = `backend: ${data.backend}`;
  const tbody = $("jobs-tbody");
  tbody.innerHTML = data.jobs.length
    ? data.jobs.map((j) => {
        const cls = j.status === "completed" ? "badge-ok" : j.status === "failed" ? "badge-warn" : "badge-neutral";
        return `<tr><td><code>${escapeHtml(j.job_id)}</code></td><td>${escapeHtml(j.kind)}</td><td><code>${escapeHtml(j.target)}</code></td><td><span class="badge ${cls}">${escapeHtml(j.status)}</span></td><td>${j.duration_ms != null ? `${j.duration_ms}ms` : "—"}</td></tr>`;
      }).join("")
    : `<tr><td colspan="5" class="empty-cell">No jobs queued yet.</td></tr>`;
}

async function loadSettings() {
  const res = await fetch("/api/settings");
  const s = await res.json();
  $("set-ssim").value = s.ssim_threshold;
  $("set-diff-bin").value = s.diff_binary_threshold;
  $("set-min-area").value = s.min_contour_area;
  $("set-blur").value = s.gaussian_blur_kernel;
  $("set-morph").value = s.morph_open_kernel;
  $("set-debounce").value = s.debounce_seconds;
  $("set-shift").checked = Boolean(s.enable_shift_alignment);
  $("set-layout").checked = Boolean(s.enable_layout_chunking);
  $("set-llm-provider").value = s.llm_provider || "auto";
  $("set-ollama-url").value = s.ollama_url || "";
  $("set-ollama-model").value = s.ollama_model || "";
  $("gemini-key-state").textContent = s.gemini_api_key_set ? "(configured)" : "(not set)";
  $("openai-key-state").textContent = s.openai_api_key_set ? "(configured)" : "(not set)";
  $("rag-provider-pill").textContent = `provider: ${s.llm_provider}`;
}

async function loadStatus() {
  const res = await fetch("/api/status");
  const data = await res.json();
  defaults = data.defaults || defaults;
  resetLabSliders();
  updateBadges(data.qdrant_mode, data.points_count);
  updateWatcherUI(data.watcher_running);
  $("rag-provider-pill").textContent = `provider: ${data.llm_provider}`;
  renderBenchmark(data.benchmark);
}

function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/events`);
  ws.onopen = () => {
    $("ws-badge").className = "badge badge-ok";
    $("ws-badge").textContent = "live";
    $("ws-console").innerHTML = "";
  };
  ws.onmessage = (evt) => {
    const ev = JSON.parse(evt.data);
    const line = document.createElement("div");
    line.className = `ws-line ws-${ev.type || "system"}`;
    line.textContent = `[${(ev.timestamp || "").slice(11, 19)}] ${ev.message || ""}`;
    const box = $("ws-console");
    box.appendChild(line);
    box.scrollTop = box.scrollHeight;
    if (ev.type?.startsWith("job_")) { loadJobs(); if (ev.type === "job_completed") { loadStatus(); if (activeView === "library") loadLibrary(); if (activeView === "dashboard") loadAnalytics(); } }
    if (["changed", "new_file", "deleted"].includes(ev.type)) { loadStatus(); if (activeView === "dashboard") loadAnalytics(); }
  };
  ws.onclose = () => {
    $("ws-badge").className = "badge badge-warn";
    $("ws-badge").textContent = "retrying";
    setTimeout(connectWebSocket, 2500);
  };
}

// ─── Bootstrap ───────────────────────────────────────────────────────────────
window.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".nav-item").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
  document.querySelectorAll(".preset-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".preset-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      selectedPreset = b.dataset.preset;
      $("old-file").value = ""; $("new-file").value = "";
      runLab(false);
    });
  });

  bindSliderLabels();
  $("defaults-btn").addEventListener("click", () => { resetLabSliders(); runLab(false); });
  $("preview-btn").addEventListener("click", () => runLab(false));
  $("sync-btn").addEventListener("click", () => runLab(true));
  $("queue-btn").addEventListener("click", async () => {
    const fd = new FormData(); fd.append("preset_id", selectedPreset);
    const res = await fetch("/api/jobs/preset", { method: "POST", body: fd });
    const d = await res.json();
    toast(`Queued job ${d.job.job_id}`, "ok");
    loadJobs();
  });

  $("quick-upload-btn").addEventListener("click", () => $("quick-upload-input").click());
  $("quick-upload-input").addEventListener("change", async (e) => {
    const f = e.target.files[0]; if (f) { await uploadLibraryFile(f); switchView("library"); }
    e.target.value = "";
  });
  $("library-file-input").addEventListener("change", async (e) => {
    const f = e.target.files[0]; if (f) await uploadLibraryFile(f);
    e.target.value = "";
  });
  const dz = $("dropzone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", async (e) => {
    e.preventDefault(); dz.classList.remove("dragover");
    for (const f of e.dataTransfer.files) await uploadLibraryFile(f);
  });

  $("seed-demo-btn").addEventListener("click", async () => {
    const res = await fetch("/api/library/seed-demo", { method: "POST" });
    const data = await res.json();
    toast(`Queued ${data.queued} sample slides — indexing in background!`, "ok");
    loadJobs();
  });
  $("close-detail-btn").addEventListener("click", () => $("doc-detail-panel").classList.add("hidden"));
  $("refresh-jobs-btn").addEventListener("click", loadJobs);
  $("watcher-toggle-btn").addEventListener("click", async () => {
    const res = await fetch(watcherRunning ? "/api/watcher/stop" : "/api/watcher/start", { method: "POST" });
    const d = await res.json();
    updateWatcherUI(d.running);
    toast(d.running ? "Live folder watcher started" : "Live folder watcher stopped", "ok");
  });
  $("reset-btn").addEventListener("click", async () => {
    await fetch("/api/reset", { method: "POST" });
    toast("Workspace cleared", "ok");
    await loadStatus(); await loadAnalytics(); await loadLibrary(); await loadChatHistory();
  });
  $("ask-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $("ask-input").value.trim();
    if (!q) return;
    $("ask-input").value = "";
    await sendQuestion(q);
  });
  $("clear-chat-btn").addEventListener("click", async () => {
    await fetch("/api/chat/history", { method: "DELETE" });
    await loadChatHistory();
  });
  $("settings-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      ssim_threshold: parseFloat($("set-ssim").value),
      diff_binary_threshold: parseInt($("set-diff-bin").value, 10),
      min_contour_area: parseInt($("set-min-area").value, 10),
      gaussian_blur_kernel: parseInt($("set-blur").value, 10),
      morph_open_kernel: parseInt($("set-morph").value, 10),
      debounce_seconds: parseFloat($("set-debounce").value),
      enable_shift_alignment: $("set-shift").checked,
      enable_layout_chunking: $("set-layout").checked,
      llm_provider: $("set-llm-provider").value,
      ollama_url: $("set-ollama-url").value.trim(),
      ollama_model: $("set-ollama-model").value.trim(),
      gemini_api_key: $("set-gemini-key").value.trim(),
      openai_api_key: $("set-openai-key").value.trim(),
    };
    const res = await fetch("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    if (res.ok) {
      $("set-gemini-key").value = ""; $("set-openai-key").value = "";
      $("settings-save-msg").textContent = "Saved persistently!";
      toast("Settings saved", "ok");
      await loadSettings(); await loadStatus();
    }
  });

  await loadStatus();
  await loadAnalytics();
  connectWebSocket();
  await runLab(false);
});
