/* GraphLens SPA — vanilla JS with SSE streaming and vis-network graph explorer */

(() => {
  "use strict";

  const STORAGE = {
    theme: "graphlens_theme",
    provider: "graphlens_provider",
    geminiKey: "graphlens_gemini_api_key",
    ollamaModel: "graphlens_ollama_model",
    geminiModel: "graphlens_gemini_model",
    retrievalMode: "graphlens_retrieval_mode",
  };

  const TYPE_COLORS = {
    PERSON: "#3b82f6",
    ORG: "#14b8a6",
    PROJECT: "#f59e0b",
    TECHNOLOGY: "#8b5cf6",
    LOCATION: "#10b981",
    DATE: "#64748b",
    CONCEPT: "#ec4899",
    OTHER: "#94a3b8",
  };

  const ALL_TYPES = Object.keys(TYPE_COLORS);

  const state = {
    provider: localStorage.getItem(STORAGE.provider) || "ollama",
    retrievalMode: localStorage.getItem(STORAGE.retrievalMode) || "hybrid",
    conversationId: null,
    activeTab: "chat",
    documents: [],
    conversations: [],
    engineInfo: null,
    selectedTypes: new Set(ALL_TYPES),
    highlightNodeIds: new Set(),
    highlightEdgeIds: new Set(),
    highlightActive: false,
    network: null,
    nodesDS: null,
    edgesDS: null,
    graphPollTimer: null,
    streaming: false,
    abortController: null,
  };

  const $ = (id) => document.getElementById(id);

  function showToast(message, isError = false) {
    const el = $("toast");
    el.textContent = message;
    el.className = isError ? "toast error" : "toast";
    el.hidden = false;
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => { el.hidden = true; }, 3500);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function formatInline(raw) {
    // Strip stray numeric bracket refs emitted by small models (e.g. "[1, 2, 3]" or "[4, p.13]").
    let text = String(raw ?? "").replace(/\s*\[(?:\d+(?:\s*,\s*\d+)*|\d+\s*,\s*p\.\s*\d+)\]/g, "");
    let html = escapeHtml(text);
    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    // Render italic only without leaving stray single asterisks behind.
    html = html.replace(/(^|[\s(])\*([^*\n]+?)\*(?=[\s).,;:]|$)/g, "$1<em>$2</em>");
    // Render clean source filename pills (shorten long filenames nicely, full name on hover).
    html = html.replace(
      /\[([^[\]]+?,\s*(?:p\.|slide |sheet |table )[^[\]]+?)\]/g,
      (_, full) => {
        const clean = full.trim();
        const parts = clean.split(",");
        const file = parts[0].trim();
        const page = parts.slice(1).join(",").trim();
        const shortFile = file.length > 22 ? file.slice(0, 19) + "…" : file;
        return `<span class="cite-chip" title="${escapeHtml(clean)}">${escapeHtml(shortFile)}, ${escapeHtml(page)}</span>`;
      }
    );
    // Final sweep: remove any leftover unformatted markdown asterisks.
    html = html.replace(/\*{2,}/g, "").replace(/(^|\s)\*(\s)/g, "$1$2");
    return html;
  }

  function renderMarkdownLite(text) {
    const lines = String(text ?? "").replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let listOpen = false;
    let paraLines = [];

    const flushPara = () => {
      if (paraLines.length) {
        out.push(`<p>${paraLines.map((l) => formatInline(l)).join("<br>")}</p>`);
        paraLines = [];
      }
    };
    const closeList = () => {
      if (listOpen) {
        out.push("</ul>");
        listOpen = false;
      }
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        flushPara();
        closeList();
        continue;
      }
      const heading = line.match(/^#{1,4}\s+(.+)$/);
      if (heading) {
        flushPara();
        closeList();
        const tag = line.startsWith("###") || line.startsWith("####") ? "h4" : "h3";
        out.push(`<${tag}>${formatInline(heading[1])}</${tag}>`);
        continue;
      }
      const bullet = line.match(/^(?:[*•\-]|\d+[.)])\s+(.+)$/);
      if (bullet) {
        flushPara();
        if (!listOpen) {
          out.push("<ul>");
          listOpen = true;
        }
        out.push(`<li>${formatInline(bullet[1])}</li>`);
        continue;
      }
      closeList();
      paraLines.push(line);
    }

    flushPara();
    closeList();
    return out.join("");
  }

  function getGeminiKey() {
    return (localStorage.getItem(STORAGE.geminiKey) || "").trim();
  }

  function getModelOverride() {
    const sel = $("modelSelect");
    if (sel && sel.value && sel.value !== "__custom__") {
      return sel.value.trim() || null;
    }
    return ($("modelInput").value || "").trim() || null;
  }

  function authHeaders() {
    const headers = {};
    const key = getGeminiKey();
    if (key) headers["X-Gemini-API-Key"] = key;
    return headers;
  }

  // ── Theme ──
  function applyTheme(theme) {
    const resolved = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", resolved);
    localStorage.setItem(STORAGE.theme, resolved);
    $("themeIconSun").hidden = resolved === "light";
    $("themeIconMoon").hidden = resolved === "dark";
    if (state.network) renderGraph();
  }

  // ── Tabs ──
  function switchTab(tab) {
    state.activeTab = tab;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const active = btn.dataset.tab === tab;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    $("chatTab").classList.toggle("active", tab === "chat");
    $("graphTab").classList.toggle("active", tab === "graph");
    if (tab === "graph") loadGraph();
  }

  // ── Engine / Health ──
  async function loadEngineInfo() {
    try {
      const res = await fetch("/ai-engine", { headers: authHeaders() });
      const data = await res.json();
      state.engineInfo = data;
      updateEngineUI();
    } catch {
      $("engineStatusPill").className = "status-pill err";
      $("engineStatusText").textContent = "Server unreachable";
    }
  }

  function populateModelOptions(info, isGemini, savedModel) {
    const sel = $("modelSelect");
    const customInput = $("modelInput");
    const defaultModel = isGemini
      ? info?.providers?.gemini?.default_model || "gemini-2.5-flash"
      : info?.providers?.ollama?.default_model || "llama3.2";

    const rawModels = isGemini
      ? [defaultModel, ...(info?.providers?.gemini?.fallback_models || [])]
      : [...(info?.providers?.ollama?.installed_models || [])];

    const models = [];
    for (const m of rawModels) {
      const clean = String(m || "").trim();
      if (clean && !models.includes(clean)) models.push(clean);
    }
    if (!models.length && defaultModel) {
      models.push(defaultModel);
    }

    sel.innerHTML = "";
    for (const m of models) {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      sel.appendChild(opt);
    }
    const customOpt = document.createElement("option");
    customOpt.value = "__custom__";
    customOpt.textContent = "Custom model…";
    sel.appendChild(customOpt);

    const matchSaved = savedModel
      ? models.find((m) => m === savedModel || m === `${savedModel}:latest`)
      : null;

    if (savedModel && !matchSaved) {
      sel.value = "__custom__";
      customInput.hidden = false;
      customInput.value = savedModel;
    } else {
      const target =
        matchSaved ||
        models.find((m) => m === defaultModel || m === `${defaultModel}:latest`) ||
        models[0] ||
        "__custom__";
      sel.value = target;
      customInput.hidden = target !== "__custom__";
      customInput.value = target === "__custom__" ? savedModel : "";
    }
    customInput.placeholder = defaultModel;
  }

  function updateEngineUI() {
    const info = state.engineInfo;
    const isGemini = state.provider === "gemini";
    $("geminiKeyGroup").hidden = !isGemini;
    document.querySelectorAll("#providerToggle .seg-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.provider === state.provider);
    });

    const savedModel = localStorage.getItem(isGemini ? STORAGE.geminiModel : STORAGE.ollamaModel) || "";
    populateModelOptions(info, isGemini, savedModel);

    if (info) {
      const modeSel = $("retrievalModeSelect");
      if (!info.enable_graph) {
        modeSel.value = "vector";
        modeSel.disabled = true;
      } else {
        modeSel.disabled = false;
        modeSel.value = state.retrievalMode;
      }

      const pill = $("engineStatusPill");
      const label = $("engineStatusText");
      if (isGemini) {
        const hasKey = Boolean(getGeminiKey());
        pill.className = hasKey ? "status-pill ok" : "status-pill";
        label.textContent = hasKey ? "Gemini key ready" : "Add Gemini key";
      } else {
        const up = info.providers.ollama.reachable;
        pill.className = up ? "status-pill ok" : "status-pill err";
        label.textContent = up ? "Ollama online" : "Ollama offline";
      }
    }
  }

  // ── Documents ──
  async function loadDocuments() {
    const res = await fetch("/documents");
    const data = await res.json();
    state.documents = data.documents || [];
    $("docCountLabel").textContent = `${state.documents.length} indexed`;

    const list = $("documentList");
    list.innerHTML = "";
    const docFilter = $("graphDocFilter");
    const prevFilter = docFilter.value;
    docFilter.innerHTML = '<option value="">All documents</option>';

    let anyExtracting = false;
    for (const doc of state.documents) {
      const gs = doc.graph_status || "queued";
      const totalCh = Number(doc.graph_total_chunks || doc.chunk_count || 0);
      const doneCh = Number(doc.graph_done_chunks || 0);
      const isExtracting = gs === "extracting" && totalCh > 0;
      const gsLabel =
        gs === "done"
          ? "extracted"
          : isExtracting
            ? `extracting ${doneCh}/${totalCh}`
            : gs;
      const chunkText = isExtracting ? `${doneCh}/${totalCh} ch` : `${doc.chunk_count} ch`;
      if (gs === "queued" || gs === "extracting") anyExtracting = true;

      const li = document.createElement("li");
      li.className = "doc-item";
      li.innerHTML = `
        <div class="doc-meta">
          <span class="doc-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</span>
          <span class="doc-sub">
            <span class="status-badge ${escapeHtml(gs)}">${escapeHtml(gsLabel)}</span>
            <span>${escapeHtml(chunkText)}</span>
            <span>${doc.relation_count || 0} rel</span>
          </span>
        </div>
        <button class="del-btn" title="Delete ${escapeHtml(doc.filename)}">✕</button>
      `;
      li.querySelector(".del-btn").addEventListener("click", (e) => {
        deleteDocument(doc.filename, e.currentTarget, li);
      });
      list.appendChild(li);

      const opt = document.createElement("option");
      opt.value = doc.filename;
      opt.textContent = doc.filename;
      docFilter.appendChild(opt);
    }
    docFilter.value = prevFilter;

    if (anyExtracting && !state.graphPollTimer) {
      state.graphPollTimer = setInterval(async () => {
        await loadDocuments();
        await loadGraphStatus();
      }, 1500);
    } else if (!anyExtracting && state.graphPollTimer) {
      clearInterval(state.graphPollTimer);
      state.graphPollTimer = null;
      if (state.activeTab === "graph") loadGraph();
    }
  }

  async function loadGraphStatus() {
    try {
      const res = await fetch("/graph/status");
      const data = await res.json();
      const n = data.stats?.nodes || 0;
      const e = data.stats?.edges || 0;
      $("graphCountBadge").textContent = String(n);
      $("graphStatsText").textContent = `${n} nodes · ${e} edges`;
    } catch { /* ignore */ }
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;

    const progressWrap = $("uploadProgress");
    const fill = $("uploadProgressFill");
    const txt = $("uploadProgressText");
    progressWrap.hidden = false;
    fill.style.width = "25%";

    const model = getModelOverride();
    const appendProviderFields = (form) => {
      form.append("provider", state.provider);
      if (model) form.append("model_name", model);
      if (state.provider === "gemini") {
        const key = getGeminiKey();
        if (key) form.append("api_key", key);
      }
    };

    try {
      if (files.length === 1) {
        const file = files[0];
        txt.textContent = `Uploading ${file.name}…`;
        const form = new FormData();
        form.append("file", file);
        appendProviderFields(form);

        const res = await fetch("/upload", { method: "POST", body: form });
        const payload = await res.json();
        if (!res.ok) throw new Error(payload.detail || "Upload failed");
        fill.style.width = "100%";
        showToast(`Indexed ${file.name}`);
      } else {
        txt.textContent = `Uploading ${files.length} files…`;
        const form = new FormData();
        for (const file of files) {
          form.append("files", file);
        }
        appendProviderFields(form);

        const res = await fetch("/upload/batch", { method: "POST", body: form });
        const payload = await res.json();
        if (!res.ok) throw new Error(payload.detail || "Batch upload failed");
        fill.style.width = "100%";

        const okCount = (payload.documents || []).length;
        const errs = payload.errors || [];
        if (errs.length) {
          const firstErr = `${errs[0].filename}: ${errs[0].error}`;
          showToast(`Indexed ${okCount}/${files.length} files (${errs.length} failed — ${firstErr})`, true);
        } else {
          showToast(`Indexed ${okCount} files`);
        }
      }
    } catch (err) {
      showToast(err.message, true);
    }

    setTimeout(() => { progressWrap.hidden = true; fill.style.width = "0%"; }, 650);
    await loadDocuments();
    await loadGraphStatus();
    await loadSuggestedQuestions();
  }

  const deletingDocs = new Set();

  async function deleteDocument(filename, btnEl, rowEl) {
    if (deletingDocs.has(filename)) return;
    deletingDocs.add(filename);
    if (btnEl) btnEl.disabled = true;
    if (rowEl) {
      rowEl.style.opacity = "0.45";
      rowEl.style.pointerEvents = "none";
    }
    try {
      const res = await fetch(`/documents/${encodeURIComponent(filename)}`, { method: "DELETE" });
      if (!res.ok && res.status !== 404) {
        let msg = "Delete failed";
        try { msg = (await res.json()).detail || msg; } catch { /* ignore */ }
        throw new Error(msg);
      }
      if ($("graphDocFilter").value === filename) {
        $("graphDocFilter").value = "";
      }
      showToast(res.status === 404 ? `${filename} already removed` : `Removed ${filename}`);
      await Promise.all([loadDocuments(), loadGraphStatus(), loadSuggestedQuestions()]);
      if (state.activeTab === "graph") loadGraph();
    } catch (err) {
      if (btnEl) btnEl.disabled = false;
      if (rowEl) {
        rowEl.style.opacity = "";
        rowEl.style.pointerEvents = "";
      }
      showToast(err.message, true);
    } finally {
      deletingDocs.delete(filename);
    }
  }

  // ── Suggested Questions ──
  async function loadSuggestedQuestions() {
    const res = await fetch("/suggested-questions");
    const data = await res.json();
    renderSuggested(data.questions || []);
  }

  async function refreshSuggestedQuestions() {
    const btn = $("refreshSuggestionsBtn");
    btn.textContent = "…";
    try {
      const res = await fetch("/suggested-questions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: state.provider,
          model_name: getModelOverride(),
          api_key: state.provider === "gemini" ? getGeminiKey() : null,
        }),
      });
      const data = await res.json();
      renderSuggested(data.questions || []);
    } finally {
      btn.textContent = "Refresh";
    }
  }

  function renderSuggested(items) {
    const box = $("suggestedList");
    box.innerHTML = "";
    if (!items.length) {
      box.innerHTML = '<span class="hint-text">Upload documents, then click Refresh to generate tailored questions.</span>';
      return;
    }
    for (const item of items) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "suggested-card";
      btn.textContent = item.question;
      btn.addEventListener("click", () => {
        $("questionInput").value = item.question;
        sendQuestion(item.question);
      });
      box.appendChild(btn);
    }
  }

  // ── Conversations ──
  function bucketLabel(isoString) {
    const dt = new Date(isoString);
    const now = new Date();
    const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
    const diffDays = Math.floor((startOfToday - new Date(dt.getFullYear(), dt.getMonth(), dt.getDate())) / 86400000);
    if (diffDays <= 0) return "Today";
    if (diffDays === 1) return "Yesterday";
    if (diffDays <= 7) return "Previous 7 days";
    return "Older";
  }

  async function loadConversations() {
    const res = await fetch("/conversations");
    const data = await res.json();
    state.conversations = data.conversations || [];
    const wrap = $("conversationHistory");
    wrap.innerHTML = "";

    const groups = { Today: [], Yesterday: [], "Previous 7 days": [], Older: [] };
    for (const c of state.conversations) {
      groups[bucketLabel(c.updated_at || c.created_at)].push(c);
    }

    let rendered = 0;
    for (const [label, items] of Object.entries(groups)) {
      if (!items.length) continue;
      rendered++;
      const g = document.createElement("div");
      g.innerHTML = `<div class="history-group-label">${label}</div>`;
      for (const conv of items) {
        const row = document.createElement("div");
        row.className = conv.id === state.conversationId ? "history-item active" : "history-item";
        row.innerHTML = `
          <span class="history-title" title="${escapeHtml(conv.title)}">${escapeHtml(conv.title)}</span>
          <button class="del-btn" title="Delete chat">✕</button>
        `;
        row.querySelector(".history-title").addEventListener("click", () => openConversation(conv.id));
        row.querySelector(".del-btn").addEventListener("click", (e) => {
          e.stopPropagation();
          deleteConversation(conv.id);
        });
        g.appendChild(row);
      }
      wrap.appendChild(g);
    }
    if (!rendered) {
      wrap.innerHTML = '<span class="hint-text">No conversations yet.</span>';
    }
  }

  async function openConversation(id) {
    const res = await fetch(`/conversations/${encodeURIComponent(id)}`);
    if (!res.ok) return;
    const conv = await res.json();
    state.conversationId = conv.id;
    switchTab("chat");
    const container = $("chatMessages");
    container.innerHTML = "";
    for (const msg of conv.messages || []) {
      const el = appendMessage(msg.role, msg.content, {
        retrieval_mode: msg.retrieval_mode,
        provider: msg.provider,
        model: msg.model,
      });
      if (msg.role === "assistant") {
        attachEvidence(el, msg.sources || [], msg.graph_evidence || {});
      }
    }
    loadConversations();
    scrollChatBottom();
  }

  async function deleteConversation(id) {
    await fetch(`/conversations/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (state.conversationId === id) startNewChat();
    loadConversations();
  }

  function startNewChat() {
    state.conversationId = null;
    state.highlightNodeIds = new Set();
    state.highlightEdgeIds = new Set();
    state.highlightActive = false;
    const container = $("chatMessages");
    container.innerHTML = "";
    container.appendChild(buildEmptyState());
    loadSuggestedQuestions();
    loadConversations();
  }

  function buildEmptyState() {
    const div = document.createElement("div");
    div.id = "emptyState";
    div.className = "empty-state";
    div.innerHTML = `
      <div class="empty-badge">GraphLens · Multi-Document GraphRAG</div>
      <h1>What would you like to explore?</h1>
      <p class="empty-desc">
        Upload documents to build a connected knowledge graph, then ask grounded questions with visual path tracing.
      </p>
      <div class="suggested-box">
        <div class="suggested-header">
          <span>Suggested prompts</span>
          <button id="refreshSuggestionsBtn" type="button" class="mini-btn">Refresh</button>
        </div>
        <div id="suggestedList" class="suggested-list"></div>
      </div>
    `;
    div.querySelector("#refreshSuggestionsBtn").addEventListener("click", refreshSuggestedQuestions);
    return div;
  }

  // ── Chat Messages & Evidence ──
  function scrollChatBottom() {
    const el = $("chatMessages");
    el.scrollTop = el.scrollHeight;
  }

  function appendMessage(role, content, meta = {}) {
    const empty = $("emptyState");
    if (empty) empty.remove();

    const row = document.createElement("div");
    row.className = `msg-row ${role}`;
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.innerHTML = role === "assistant" ? renderMarkdownLite(content) : escapeHtml(content);
    row.appendChild(bubble);

    if (role === "assistant" && (meta.retrieval_mode || meta.provider)) {
      const m = document.createElement("div");
      m.className = "msg-meta";
      if (meta.retrieval_mode) m.innerHTML += `<span class="mode-tag">${escapeHtml(meta.retrieval_mode)}</span>`;
      if (meta.provider) m.innerHTML += `<span>${escapeHtml(meta.provider)}${meta.model ? " · " + escapeHtml(meta.model) : ""}</span>`;
      row.appendChild(m);
    }

    $("chatMessages").appendChild(row);
    scrollChatBottom();
    return row;
  }

  function attachEvidence(msgRow, sources, graphEvidence) {
    const existing = msgRow.querySelector(".evidence-row");
    if (existing) existing.remove();

    const wrap = document.createElement("div");
    wrap.className = "evidence-row";

    if (sources && sources.length) {
      const d = document.createElement("details");
      d.className = "evidence-box";
      d.innerHTML = `<summary><span>Sources (${sources.length})</span><span class="muted-text">expand</span></summary>`;
      const body = document.createElement("div");
      body.className = "evidence-body";
      for (const s of sources) {
        const tag = s.retrieval_source || "vector";
        const card = document.createElement("div");
        card.className = "source-card";
        card.innerHTML = `
          <div class="source-card-head">
            <span>${escapeHtml(s.filename)} · ${escapeHtml(s.page_label || "p." + s.page)}</span>
            <span class="origin-tag ${escapeHtml(tag)}">${escapeHtml(tag)}</span>
          </div>
          <div class="muted-text">${escapeHtml((s.text || "").slice(0, 320))}${(s.text || "").length > 320 ? "…" : ""}</div>
        `;
        body.appendChild(card);
      }
      d.appendChild(body);
      wrap.appendChild(d);
    }

    const facts = graphEvidence?.facts || [];
    const paths = graphEvidence?.paths || [];
    const fallbackNote = graphEvidence?.fallback_note;

    if (facts.length || paths.length || fallbackNote) {
      const d = document.createElement("details");
      d.className = "evidence-box";
      if (paths.length) d.open = true;
      d.innerHTML = `<summary><span>Graph evidence (${facts.length} facts${paths.length ? ", " + paths.length + " paths" : ""})</span><span class="muted-text">expand</span></summary>`;
      const body = document.createElement("div");
      body.className = "evidence-body";

      if (fallbackNote) {
        body.innerHTML += `<div class="fallback-note">${escapeHtml(fallbackNote)}</div>`;
      }
      if (paths.length) {
        for (const p of paths) {
          body.innerHTML += `<div class="path-chip">${escapeHtml(p)}</div>`;
        }
      }
      for (const f of facts.slice(0, 12)) {
        const conf = f.retrieval_confidence != null ? ` · conf ${Number(f.retrieval_confidence).toFixed(2)}` : "";
        body.innerHTML += `<div class="fact-line">${escapeHtml(f.subject)} --${escapeHtml(f.predicate)}--> ${escapeHtml(f.object)} <span class="muted-text">[${escapeHtml(f.filename)}, p.${escapeHtml(f.page)}${conf}]</span></div>`;
      }

      if ((graphEvidence.highlight_node_ids || []).length) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "mini-btn primary";
        btn.style.alignSelf = "flex-start";
        btn.textContent = "Highlight path in Knowledge Graph →";
        btn.addEventListener("click", () => {
          state.highlightNodeIds = new Set(graphEvidence.highlight_node_ids || []);
          state.highlightEdgeIds = new Set(graphEvidence.highlight_edge_ids || []);
          state.highlightActive = true;
          $("highlightPathBtn").classList.add("active");
          switchTab("graph");
        });
        body.appendChild(btn);
      }
      d.appendChild(body);
      wrap.appendChild(d);
    }

    if (wrap.children.length) msgRow.appendChild(wrap);
  }

  function setStreamingUI(active) {
    state.streaming = active;
    $("sendBtn").hidden = active;
    $("sendBtn").disabled = active;
    $("stopBtn").hidden = !active;
  }

  function stopGeneration() {
    if (state.abortController) {
      state.abortController.abort();
    }
  }

  // ── SSE Ask ──
  async function sendQuestion(rawText) {
    const question = (rawText || $("questionInput").value).trim();
    if (!question || state.streaming) return;
    if (state.provider === "gemini" && !getGeminiKey()) {
      showToast("Please enter your Gemini API key in the sidebar first.", true);
      return;
    }

    const controller = new AbortController();
    state.abortController = controller;
    setStreamingUI(true);
    $("questionInput").value = "";
    $("questionInput").style.height = "auto";
    appendMessage("user", question);
    const assistantRow = appendMessage("assistant", "");
    const bubble = assistantRow.querySelector(".msg-bubble");
    bubble.classList.add("streaming");
    bubble.textContent = "Thinking…";

    let answerText = "";
    let latestSources = [];
    let latestGraph = {};
    let meta = {};

    try {
      const res = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          question,
          provider: state.provider,
          model_name: getModelOverride(),
          api_key: state.provider === "gemini" ? getGeminiKey() : null,
          retrieval_mode: $("retrievalModeSelect").value,
          conversation_id: state.conversationId,
        }),
      });
      if (!res.ok || !res.body) throw new Error("Failed to stream response");

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split("\n\n");
        buffer = blocks.pop() || "";

        for (const block of blocks) {
          let eventName = "message";
          let dataRaw = "";
          for (const line of block.split("\n")) {
            if (line.startsWith("event:")) eventName = line.slice(6).trim();
            else if (line.startsWith("data:")) dataRaw += line.slice(5).trim();
          }
          if (!dataRaw) continue;
          const data = JSON.parse(dataRaw);

          if (eventName === "no_documents") {
            bubble.textContent = data.message;
          } else if (eventName === "conversation_meta") {
            state.conversationId = data.conversation_id;
            meta = data;
          } else if (eventName === "sources") {
            latestSources = data.sources || [];
          } else if (eventName === "graph_evidence") {
            latestGraph = data;
            if ((data.highlight_node_ids || []).length) {
              state.highlightNodeIds = new Set(data.highlight_node_ids);
              state.highlightEdgeIds = new Set(data.highlight_edge_ids || []);
            }
          } else if (eventName === "token") {
            answerText += data.token || "";
            bubble.innerHTML = renderMarkdownLite(answerText);
            scrollChatBottom();
          } else if (eventName === "error") {
            bubble.textContent = `Error: ${data.message}`;
            showToast(data.message, true);
          } else if (eventName === "complete") {
            bubble.classList.remove("streaming");
            bubble.innerHTML = renderMarkdownLite(data.answer || answerText);
            const m = document.createElement("div");
            m.className = "msg-meta";
            m.innerHTML = `<span class="mode-tag">${escapeHtml(data.retrieval_mode || meta.retrieval_mode || "")}</span><span>${escapeHtml(meta.provider || state.provider)} · ${escapeHtml(meta.model || "")}</span>`;
            assistantRow.appendChild(m);
            attachEvidence(assistantRow, latestSources, latestGraph);
          }
        }
      }
    } catch (err) {
      bubble.classList.remove("streaming");
      if (err.name === "AbortError") {
        if (answerText.trim()) {
          bubble.innerHTML = renderMarkdownLite(answerText);
        } else {
          bubble.textContent = "Generation stopped.";
        }
        const m = document.createElement("div");
        m.className = "msg-meta";
        m.innerHTML = `<span class="mode-tag">stopped</span>`;
        assistantRow.appendChild(m);
        if (latestSources.length || (latestGraph.facts || []).length) {
          attachEvidence(assistantRow, latestSources, latestGraph);
        }
        showToast("Generation stopped");
      } else {
        bubble.textContent = `Error: ${err.message}`;
        showToast(err.message, true);
      }
    } finally {
      bubble.classList.remove("streaming");
      state.abortController = null;
      setStreamingUI(false);
      loadConversations();
      scrollChatBottom();
    }
  }

  // ── Knowledge Graph (vis-network) ──
  function initTypeFilters() {
    const bar = $("typeFilterBar");
    bar.innerHTML = "";
    for (const type of ALL_TYPES) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "type-chip active";
      btn.dataset.type = type;
      btn.innerHTML = `<span class="dot" style="background:${TYPE_COLORS[type]}"></span>${type}`;
      btn.addEventListener("click", () => {
        if (state.selectedTypes.has(type)) state.selectedTypes.delete(type);
        else state.selectedTypes.add(type);
        btn.classList.toggle("active", state.selectedTypes.has(type));
        loadGraph();
      });
      bar.appendChild(btn);
    }
  }

  async function loadGraph() {
    const params = new URLSearchParams();
    const doc = $("graphDocFilter").value;
    const search = $("graphSearchInput").value.trim();
    if (doc) params.set("document", doc);
    if (search) params.set("search", search);
    if (state.selectedTypes.size < ALL_TYPES.length) {
      params.set("types", Array.from(state.selectedTypes).join(","));
    }
    const res = await fetch(`/graph?${params.toString()}`);
    const payload = await res.json();
    state._lastGraph = payload;
    $("graphCountBadge").textContent = String(payload.stats?.nodes || payload.nodes.length);
    $("graphStatsText").textContent = `${payload.nodes.length} shown · ${payload.stats?.nodes || 0} total nodes · ${payload.stats?.edges || 0} total edges`;
    renderGraph();
  }

  function renderGraph() {
    const payload = state._lastGraph || { nodes: [], edges: [] };
    const overlay = $("graphEmptyOverlay");
    const container = $("graphCanvas");

    if (typeof vis === "undefined") {
      overlay.hidden = false;
      overlay.textContent = "vis-network CDN unavailable (offline). Graph has " + payload.nodes.length + " nodes and " + payload.edges.length + " edges.";
      return;
    }

    if (!payload.nodes.length) {
      overlay.hidden = false;
      overlay.textContent = "No graph entities match the current filter.";
      if (state.network) { state.network.destroy(); state.network = null; }
      return;
    }
    overlay.hidden = true;

    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const textColor = isDark ? "#ececec" : "#0d0d0d";
    const edgeColor = isDark ? "#525252" : "#9ca3af";
    const dimMode = state.highlightActive && state.highlightNodeIds.size > 0;

    const visNodes = payload.nodes.map((n) => {
      const baseColor = TYPE_COLORS[n.type] || TYPE_COLORS.OTHER;
      const isHit = state.highlightNodeIds.has(n.id);
      return {
        id: n.id,
        label: n.name,
        title: `${n.name} (${n.type}) — ${(n.documents || []).join(", ")}`,
        color: {
          background: baseColor,
          border: isHit ? "#facc15" : baseColor,
          highlight: { background: baseColor, border: "#ffffff" },
        },
        borderWidth: isHit ? 4 : 1.5,
        size: Math.min(34, 15 + (n.degree || 1) * 3),
        opacity: dimMode && !isHit ? 0.28 : 1.0,
        font: { color: textColor, size: isHit ? 14 : 12, face: "Inter, system-ui, sans-serif" },
      };
    });

    const visEdges = payload.edges.map((e) => {
      const isHit = state.highlightEdgeIds.has(e.id);
      return {
        id: e.id,
        from: e.source,
        to: e.target,
        label: e.predicate,
        arrows: "to",
        color: { color: isHit ? "#facc15" : edgeColor, opacity: dimMode && !isHit ? 0.2 : 0.9 },
        width: isHit ? 3 : 1.3,
        font: {
          size: 10,
          color: isDark ? "#a6a6a6" : "#5d5d5d",
          strokeWidth: 2,
          strokeColor: isDark ? "#212121" : "#ffffff",
        },
      };
    });

    state.nodesDS = new vis.DataSet(visNodes);
    state.edgesDS = new vis.DataSet(visEdges);

    if (state.network) state.network.destroy();
    state.network = new vis.Network(
      container,
      { nodes: state.nodesDS, edges: state.edgesDS },
      {
        physics: {
          barnesHut: { gravitationalConstant: -3500, springLength: 130, springConstant: 0.04 },
          stabilization: { iterations: 120 },
        },
        interaction: { hover: true, tooltipDelay: 120 },
        edges: { smooth: { type: "dynamic" } },
      }
    );

    state.network.on("click", (params) => {
      if (params.nodes && params.nodes.length) {
        inspectEntity(params.nodes[0]);
      }
    });
  }

  async function inspectEntity(entityId) {
    const res = await fetch(`/graph/entity/${encodeURIComponent(entityId)}`);
    if (!res.ok) return;
    const ent = await res.json();
    $("entityInspector").hidden = false;
    $("inspName").textContent = ent.name;
    const badge = $("inspTypeBadge");
    badge.textContent = ent.type;
    badge.style.background = `${TYPE_COLORS[ent.type] || TYPE_COLORS.OTHER}26`;
    badge.style.color = TYPE_COLORS[ent.type] || TYPE_COLORS.OTHER;

    $("inspAliases").innerHTML = (ent.aliases || []).map((a) => `<span class="chip">${escapeHtml(a)}</span>`).join("");
    $("inspDocs").innerHTML = (ent.documents || []).map((d) => `<span class="chip">${escapeHtml(d)}</span>`).join("");

    const rels = [
      ...(ent.outgoing || []).map((r) => `→ <strong>${escapeHtml(r.predicate)}</strong> ${escapeHtml(r.object)}`),
      ...(ent.incoming || []).map((r) => `← ${escapeHtml(r.subject)} <strong>${escapeHtml(r.predicate)}</strong>`),
    ];
    $("inspRelations").innerHTML = rels.length ? rels.map((x) => `<li>${x}</li>`).join("") : '<li class="muted-text">None</li>';

    const srcs = ent.sources || [];
    $("inspSources").innerHTML = srcs.length
      ? srcs.map((s) => `<li><strong>${escapeHtml(s.filename)} (p.${escapeHtml(s.page)})</strong><div class="muted-text">${escapeHtml((s.snippet || "").slice(0, 180))}</div></li>`).join("")
      : '<li class="muted-text">None</li>';
  }

  async function rebuildGraph() {
    if (state.provider === "gemini" && !getGeminiKey()) {
      showToast("Add your Gemini API key before rebuilding with Gemini.", true);
      return;
    }
    showToast("Rebuilding knowledge graph…");
    try {
      const res = await fetch("/graph/rebuild", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: state.provider,
          model_name: getModelOverride(),
          api_key: state.provider === "gemini" ? getGeminiKey() : null,
        }),
      });
      if (!res.ok) throw new Error("Graph rebuild failed");
      showToast("Knowledge graph rebuilt.");
      await loadDocuments();
      await loadGraph();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  // ── Bindings ──
  function bindEvents() {
    $("sidebarToggleBtn").addEventListener("click", () => $("sidebar").classList.toggle("collapsed"));
    $("themeToggleBtn").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      applyTheme(cur === "dark" ? "light" : "dark");
    });
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    // Provider switch
    document.querySelectorAll("#providerToggle .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.provider = btn.dataset.provider;
        localStorage.setItem(STORAGE.provider, state.provider);
        updateEngineUI();
      });
    });

    // Gemini key (localStorage only)
    $("geminiKeyInput").value = getGeminiKey();
    $("geminiKeyInput").addEventListener("input", (e) => {
      const val = e.target.value.trim();
      if (val) localStorage.setItem(STORAGE.geminiKey, val);
      else localStorage.removeItem(STORAGE.geminiKey);
      updateEngineUI();
    });
    $("toggleKeyVisBtn").addEventListener("click", () => {
      const input = $("geminiKeyInput");
      const hidden = input.type === "password";
      input.type = hidden ? "text" : "password";
      $("toggleKeyVisBtn").textContent = hidden ? "Hide" : "Show";
    });

    $("modelSelect").addEventListener("change", (e) => {
      const val = e.target.value;
      const isCustom = val === "__custom__";
      $("modelInput").hidden = !isCustom;
      const key = state.provider === "gemini" ? STORAGE.geminiModel : STORAGE.ollamaModel;
      if (isCustom) {
        $("modelInput").focus();
        localStorage.setItem(key, $("modelInput").value.trim());
      } else {
        localStorage.setItem(key, val);
      }
    });
    $("refreshModelsBtn").addEventListener("click", async () => {
      await loadEngineInfo();
      showToast("Model list refreshed");
    });
    $("modelInput").addEventListener("input", (e) => {
      const key = state.provider === "gemini" ? STORAGE.geminiModel : STORAGE.ollamaModel;
      localStorage.setItem(key, e.target.value.trim());
    });
    $("retrievalModeSelect").addEventListener("change", (e) => {
      state.retrievalMode = e.target.value;
      localStorage.setItem(STORAGE.retrievalMode, state.retrievalMode);
    });
    $("settingsForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const keyVal = $("geminiKeyInput").value.trim();
      const modelVal = getModelOverride() || "";
      const modeVal = $("retrievalModeSelect").value;

      if (state.provider === "gemini" && !keyVal) {
        showToast("Please paste your Gemini API key before saving.", true);
        $("geminiKeyInput").focus();
        return;
      }

      localStorage.setItem(STORAGE.provider, state.provider);
      if (state.provider === "gemini") {
        localStorage.setItem(STORAGE.geminiKey, keyVal);
      } else if (keyVal) {
        localStorage.setItem(STORAGE.geminiKey, keyVal);
      } else {
        localStorage.removeItem(STORAGE.geminiKey);
      }
      const modelKey = state.provider === "gemini" ? STORAGE.geminiModel : STORAGE.ollamaModel;
      localStorage.setItem(modelKey, modelVal);
      state.retrievalMode = modeVal;
      localStorage.setItem(STORAGE.retrievalMode, modeVal);

      await loadEngineInfo();
      const btn = $("saveSettingsBtn");
      btn.textContent = "Saved ✓";
      btn.classList.add("saved");
      setTimeout(() => {
        btn.textContent = "Save settings";
        btn.classList.remove("saved");
      }, 1500);

      const activeModel = modelVal || $("modelInput").placeholder || "default";
      showToast(`Saved · ${state.provider} (${activeModel}) · ${modeVal}`);
    });

    // Upload
    const dz = $("dropZone");
    $("fileInput").addEventListener("change", (e) => {
      uploadFiles(e.target.files);
      e.target.value = "";
    });
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      uploadFiles(e.dataTransfer.files);
    });

    // Chat
    $("newChatBtn").addEventListener("click", () => {
      if (state.streaming) stopGeneration();
      startNewChat();
    });
    $("refreshSuggestionsBtn").addEventListener("click", refreshSuggestedQuestions);
    $("stopBtn").addEventListener("click", stopGeneration);
    $("chatForm").addEventListener("submit", (e) => {
      e.preventDefault();
      if (state.streaming) {
        stopGeneration();
        return;
      }
      sendQuestion();
    });
    $("questionInput").addEventListener("input", (e) => {
      e.target.style.height = "auto";
      e.target.style.height = `${Math.min(e.target.scrollHeight, 180)}px`;
    });
    $("questionInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendQuestion();
        e.target.style.height = "auto";
      }
    });

    // Graph controls
    $("graphSearchInput").addEventListener("input", () => {
      clearTimeout(state._searchTimer);
      state._searchTimer = setTimeout(loadGraph, 220);
    });
    $("graphDocFilter").addEventListener("change", loadGraph);
    $("fitGraphBtn").addEventListener("click", () => { if (state.network) state.network.fit({ animation: true }); });
    $("highlightPathBtn").addEventListener("click", () => {
      if (!state.highlightNodeIds.size) {
        showToast("Ask a graph or hybrid question first to highlight its answer path.");
        return;
      }
      state.highlightActive = !state.highlightActive;
      $("highlightPathBtn").classList.toggle("active", state.highlightActive);
      renderGraph();
    });
    $("rebuildGraphBtn").addEventListener("click", rebuildGraph);
    $("closeInspectorBtn").addEventListener("click", () => { $("entityInspector").hidden = true; });
  }

  // ── Init ──
  document.addEventListener("DOMContentLoaded", async () => {
    applyTheme(localStorage.getItem(STORAGE.theme) || "dark");
    initTypeFilters();
    bindEvents();
    await loadEngineInfo();
    await Promise.all([
      loadDocuments(),
      loadConversations(),
      loadSuggestedQuestions(),
      loadGraphStatus(),
    ]);
  });
})();
