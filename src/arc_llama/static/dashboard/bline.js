// One-click B-Line runtime installer and VRAM-filtered model catalog controller.
window.ArcDashboard = window.ArcDashboard || {};
window.ArcDashboard.createBLineController = function createBLineController({
  document: doc = document,
  request = (...args) => fetch(...args),
  authHeaders = (extra = {}) => extra,
  fetchStatus = async () => {},
} = {}) {
  const DEFAULT_REPO_URL = "https://github.com/nxtlvlyt/b-line";
  let busy = false;
  let bound = false;
  let lastCatalog = null;

  function el(id) {
    return doc.getElementById(id);
  }

  function safeHttpsUrl(value) {
    if (typeof value !== "string") return DEFAULT_REPO_URL;
    try {
      const parsed = new URL(value);
      return parsed.protocol === "https:" ? parsed.href : DEFAULT_REPO_URL;
    } catch (_) {
      return DEFAULT_REPO_URL;
    }
  }

  function setBusy(nextBusy) {
    busy = nextBusy;
    const installBtn = el("bline-install");
    const updateBtn = el("bline-update");
    const preflightReady = lastCatalog?.preflight?.ready !== false;
    if (installBtn) {
      installBtn.disabled = busy || !preflightReady;
      installBtn.setAttribute("aria-busy", busy ? "true" : "false");
    }
    if (updateBtn) {
      updateBtn.disabled = busy || !preflightReady;
      updateBtn.setAttribute("aria-busy", busy ? "true" : "false");
    }
    for (const btn of doc.querySelectorAll("[data-bline-add]")) {
      btn.disabled = busy || !preflightReady;
      btn.setAttribute("aria-busy", busy ? "true" : "false");
    }
  }

  function renderCredit(targetId, data) {
    const node = el(targetId);
    if (!node) return;
    const repoUrl = safeHttpsUrl(data?.upstream_repo);
    const author = typeof data?.author === "string" && data.author ? data.author : "nxtlvltech";
    const license = typeof data?.license === "string" && data.license ? data.license : "Apache-2.0";
    node.replaceChildren();
    node.append("Powered by ");
    const link = doc.createElement("a");
    link.href = repoUrl;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = "B-Line";
    node.append(link, ` by ${author} (${license}), built on Niluthon's Xenithium.`);
  }

  function renderCards(data) {
    const container = el("bline-catalog-cards");
    if (!container) return;
    container.replaceChildren();
    const models = Array.isArray(data?.models) ? data.models : [];
    const preflightReady = data?.preflight?.ready !== false;
    if (!models.length) {
      const empty = doc.createElement("p");
      empty.className = "section-copy";
      empty.textContent = "No curated B-Line packs available.";
      container.appendChild(empty);
      return;
    }
    for (const entry of models) {
      const card = doc.createElement("article");
      card.className = "bline-card";
      card.dataset.catalogId = entry.id || "";

      const head = doc.createElement("div");
      head.className = "bline-card-head";
      const title = doc.createElement("h3");
      title.textContent = entry.display_name || entry.id || "B-Line model";
      const badge = doc.createElement("span");
      badge.className = `bline-badge ${entry.fits ? "bline-badge-fit" : "bline-badge-warn"}`;
      badge.textContent = entry.fits ? "Fits your GPU" : "Needs more VRAM";
      head.append(title, badge);
      card.appendChild(head);

      const meta = doc.createElement("p");
      meta.className = "section-copy bline-card-meta";
      meta.textContent = entry.recommended_gpu || "";
      card.appendChild(meta);

      if (entry.notes) {
        const notes = doc.createElement("p");
        notes.className = "section-copy bline-card-notes";
        notes.textContent = entry.notes;
        card.appendChild(notes);
      }

      const actions = doc.createElement("div");
      actions.className = "bline-actions";
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = entry.fits ? "primary" : "secondary";
      btn.dataset.blineAdd = entry.id || "";
      btn.textContent = "Install & Add";
      btn.disabled = busy || !preflightReady;
      btn.addEventListener("click", () => {
        void installAndAdd(entry);
      });
      actions.appendChild(btn);
      card.appendChild(actions);

      container.appendChild(card);
    }
  }

  function renderPreflight(data) {
    const status = el("bline-runtime-status");
    if (!status) return;
    const preflight = data?.preflight;
    if (!preflight) {
      status.textContent = "Could not determine B-Line readiness.";
      return;
    }
    if (preflight.ready) {
      status.textContent = `Ready (${preflight.resolved_mode} mode). Tracks ghcr.io/nxtlvlyt/b-line:latest.`;
    } else {
      const reasons = Array.isArray(preflight.reasons) ? preflight.reasons.join(" ") : "Requirements missing.";
      status.textContent = `Not ready: ${reasons}`;
    }
  }

  async function readError(response, fallback) {
    if (response.status === 401 || response.status === 403) {
      return "Local admin access is required.";
    }
    try {
      const payload = await response.json();
      if (payload && typeof payload.detail === "string" && payload.detail) return payload.detail;
    } catch (_) {
      // Ignore non-JSON error bodies.
    }
    return fallback;
  }

  async function callInstall({ force = false, statusNode = el("bline-install-status") } = {}) {
    if (statusNode) {
      statusNode.textContent = force
        ? "Pulling latest B-Line image (ghcr.io/nxtlvlyt/b-line:latest)…"
        : "Installing B-Line (pulling latest image if needed)…";
    }
    const response = await request("/admin/bline/install", {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ native: false, force, set_default: true }),
    });
    if (!response.ok) {
      throw new Error(await readError(response, "B-Line install failed."));
    }
    return response.json();
  }

  async function runInstall(force) {
    if (busy) return;
    const statusNode = el("bline-install-status");
    setBusy(true);
    try {
      const result = await callInstall({ force, statusNode });
      if (statusNode) {
        const target = result.mode === "native" ? result.binary : result.image;
        statusNode.textContent = result.detail
          ? `B-Line (${result.mode}) ready: ${target}. ${result.detail}`
          : `B-Line (${result.mode}) ready: ${target}.`;
      }
      await start();
    } catch (error) {
      if (statusNode) statusNode.textContent = error.message || "B-Line install failed.";
    } finally {
      setBusy(false);
    }
  }

  async function installAndAdd(entry) {
    if (busy || !entry?.id) return;
    const catalogStatus = el("bline-catalog-status");
    const installStatus = el("bline-install-status");
    setBusy(true);
    try {
      await callInstall({ force: false, statusNode: catalogStatus || installStatus });
      if (catalogStatus) {
        catalogStatus.textContent = `Downloading and registering ${entry.display_name || entry.id}…`;
      }
      const addResp = await request("/admin/bline/add", {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ catalog_id: entry.id }),
      });
      if (!addResp.ok) {
        throw new Error(await readError(addResp, "Failed to add B-Line model."));
      }
      const added = await addResp.json();
      await fetchStatus(true);
      if (catalogStatus) {
        catalogStatus.textContent = `Added ${added.model} on port ${added.port}. Select it in Your models to chat.`;
      }
    } catch (error) {
      if (catalogStatus) catalogStatus.textContent = error.message || "Failed to set up B-Line model.";
    } finally {
      setBusy(false);
    }
  }

  async function start() {
    try {
      const response = await request("/api/bline/catalog");
      if (!response.ok) throw new Error("B-Line catalog is unavailable.");
      const data = await response.json();
      lastCatalog = data;
      renderCredit("bline-runtime-credit", data);
      renderCredit("bline-catalog-credit", data);
      renderPreflight(data);
      renderCards(data);
      setBusy(busy);
    } catch (error) {
      const status = el("bline-runtime-status");
      if (status) status.textContent = error.message || "B-Line catalog is unavailable.";
    }
  }

  function bind() {
    if (bound) return;
    bound = true;
    el("bline-install")?.addEventListener("click", () => {
      void runInstall(false);
    });
    el("bline-update")?.addEventListener("click", () => {
      void runInstall(true);
    });
  }

  return { start, bind };
};
