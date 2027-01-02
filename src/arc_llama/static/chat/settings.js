(function (root) {
  const ArcChat = root.ArcChat = root.ArcChat || {};
  ArcChat.createSettings = function (ctx) {
    const KV_TYPES = ["f16","f32","q8_0","q5_1","q5_0","q4_1","q4_0"];
    const KV_CLASSES = ["default","moe_a3b","qwen3_27b_dense","gemma_swa"];
    const PRESETS_KEY = "arc-llama-presets";
    let settingsDirty = false;
    const dirtyFields = new Set();
    let settingsDraftModel = null;
    let previewTimer = null, previewAbort = null, previewSequence = 0;
    let pendingReloadModel = null;
    const reloadWatch = new Map();
    let feedbackOwner = null;
    function cancelPreview() {
      clearTimeout(previewTimer); previewAbort?.abort(); previewSequence++;
    }
    function draftValues() {
      return { ctx: Number(ctx.$("#s-ctx").value), cache_type_k: ctx.$("#s-ctk").value,
        cache_type_v: ctx.$("#s-ctv").value, parallel: Number(ctx.$("#s-par").value),
        kv_class: ctx.$("#s-kvc").value };
    }
    function reloadNotice(text = "", offer = false) {
      const note = ctx.$("#s-reload-note"), button = ctx.$("#s-reload-now");
      if (note) { note.textContent = text; note.hidden = !text; }
      if (button) button.hidden = !offer;
    }
    function setFeedback(text, color = "", owner = null) {
      ctx.sFeedback.style.color = color;
      ctx.sFeedback.textContent = text;
      feedbackOwner = owner;
    }
    function syncReloadOutcome(m, { fromPoll = false } = {}) {
      const revertBtn = ctx.$("#s-revert");
      if (revertBtn) revertBtn.hidden = !(m && m.reload_error && m.can_revert_settings);
      if (!m) return;
      if (m.reload_error) {
        reloadWatch.delete(m.id);
        if (pendingReloadModel === m.id) pendingReloadModel = null;
        reloadNotice();
        if (!fromPoll || feedbackOwner !== "local") {
          setFeedback("Reload failed: " + m.reload_error, "var(--error, #e8b0b0)", "reload-error");
        }
        return;
      }
      const watch = reloadWatch.get(m.id);
      if (!watch) {
        if (feedbackOwner === "reload-error") setFeedback("", "", null);
        return;
      }
      if (!m.loaded || m.reloading === true || m.state === "loading") {
        watch.sawInactive = true;
        if (!fromPoll && feedbackOwner !== "local") {
          setFeedback(
            watch.kind === "revert" ? "Reverted. Reloading the model..." : "Saved. Reloading the model...",
            "var(--accent-bright)",
            "reloading",
          );
        }
      } else if (m.loaded && (m.reloading === false || watch.sawInactive)) {
        reloadWatch.delete(m.id);
        setFeedback(
          watch.kind === "revert" ? "Loaded with the old settings." : "Loaded with the new settings.",
          "var(--success, var(--accent-bright))",
          "loaded",
        );
      }
    }
    function previewFit() {
      cancelPreview();
      const sequence = previewSequence, modelId = ctx.selectedModel;
      previewTimer = setTimeout(async () => {
        const controller = new AbortController(); previewAbort = controller;
        try {
          const response = await ctx.request(`/admin/models/${encodeURIComponent(modelId)}/edit`, {
            method: "POST", headers: ctx.authHeaders({ "Content-Type": "application/json" }),
            body: JSON.stringify({ ...draftValues(), preview: true }), signal: controller.signal,
          });
          const data = await response.json();
          if (sequence !== previewSequence || modelId !== ctx.selectedModel) return;
          ctx.$("#s-fit").textContent = response.ok
            ? `Unsaved draft. ${vramFitText({ vram_estimate: data.vram_estimate })}`
            : `Unsaved settings. Memory fit unavailable: ${data.detail || response.status}`;
        } catch (error) {
          if (sequence === previewSequence && modelId === ctx.selectedModel && error.name !== "AbortError")
            ctx.$("#s-fit").textContent = "Unsaved settings. Memory fit is unavailable.";
        }
      }, 300);
    }
    async function reloadNow() {
      const modelId = ctx.selectedModel, button = ctx.$("#s-reload-now");
      button.disabled = true;
      try {
        for (const action of ["stop", "load"]) {
          const response = await ctx.request(`/admin/${action}/${encodeURIComponent(modelId)}`, {
            method: "POST", headers: ctx.authHeaders(),
          });
          if (!response.ok) { const data = await response.json(); throw new Error(data.detail || response.status); }
        }
        pendingReloadModel = null;
        if (modelId === ctx.selectedModel) { reloadNotice(); setFeedback("Reloaded with saved settings.", "var(--success, var(--accent-bright))", "loaded"); }
        ctx.fetchStatus().catch(() => {});
      } catch (error) {
        if (modelId === ctx.selectedModel) setFeedback(`Reload failed: ${error.message}`, "var(--error, #e8b0b0)", "local");
      } finally { button.disabled = false; }
    }
    async function revertSettings() {
      const modelId = ctx.selectedModel;
      const m = ctx.models.find(model => model.id === modelId);
      const revertBtn = ctx.$("#s-revert");
      const applyBtn = ctx.$("#s-apply");
      if (!modelId || !m) return;
      cancelPreview();
      if (revertBtn) revertBtn.disabled = true;
      if (applyBtn) applyBtn.disabled = true;
      try {
        const response = await ctx.request(`/admin/models/${encodeURIComponent(modelId)}/revert`, {
          method: "POST", headers: ctx.authHeaders(),
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || response.status);
        ctx.invalidateStatusPoll?.();
        const prevBlinePreset = m.bline_preset;
        m.ctx = data.recipe?.ctx ?? null;
        m.cache_type_k = data.recipe?.cache_type_k ?? null;
        m.cache_type_v = data.recipe?.cache_type_v ?? null;
        m.parallel = data.recipe?.parallel ?? null;
        m.reasoning_budget = data.recipe?.reasoning_budget ?? null;
        m.kv_class = data.kv_class ?? "default";
        m.llama_server = data.llama_server || "";
        m.env = data.env || {};
        m.idle_unload_minutes = data.idle_unload_minutes ?? 0;
        m.bline_preset = data.bline_preset || null;
        if (m.bline_vision_preset) {
          m.bline_vision_preset = {
            ...m.bline_vision_preset,
            preset: m.bline_preset || m.bline_vision_preset.default_preset,
            enabled: m.bline_preset === m.bline_vision_preset.vision_preset,
          };
        }
        if (m.bline_preset !== prevBlinePreset) {
          m.vision_supported = null;
          if (Array.isArray(m.capabilities)) {
            m.capabilities = m.capabilities.filter(c => c !== "vision");
          }
          ctx.syncAttachButton?.();
        }
        m.reload_error = null;
        m.can_revert_settings = false;
        m.reloading = !!data.reloading;
        if (data.reloading) {
          reloadWatch.set(modelId, { kind: "revert", sawInactive: false });
        } else {
          reloadWatch.delete(modelId);
        }
        if (ctx.selectedModel !== modelId) return;
        pendingReloadModel = null;
        settingsDirty = false;
        dirtyFields.clear();
        renderedSettingsSignature = null;
        setFeedback(
          data.reloading ? "Reverted. Reloading the model..." : "Reverted to the old settings.",
          "var(--accent-bright)",
          data.reloading ? "reloading" : "loaded",
        );
        renderSettingsPanel({ force: true });
        ctx.fetchStatus().catch(() => {});
      } catch (error) {
        if (ctx.selectedModel === modelId) {
          setFeedback("Error: " + error.message, "var(--error, #e8b0b0)", "local");
        }
      } finally {
        if (revertBtn) revertBtn.disabled = false;
        if (applyBtn) applyBtn.disabled = false;
      }
    }
    function renderPresetPanel() {
      const host = ctx.$("#s-preset");
      if (!host || !ctx.selectedModel) return;
      if (host.dataset.model === ctx.selectedModel && host.contains(document.activeElement)) return;
      host.dataset.model = ctx.selectedModel;
      const preset = presetFor(ctx.selectedModel);
      host.innerHTML = `
        <div class="s-title">Chat preset</div>
        <div class="s-field"><label for="s-system">System prompt</label>
          <textarea id="s-system" rows="4" placeholder="Optional instructions sent before every chat"></textarea></div>
        <div class="s-field"><label for="s-temp">Temperature</label>
          <input id="s-temp" type="number" min="0" max="2" step="0.05" placeholder="model default"></div>
        <div class="s-field"><label for="s-max-tokens">Reply token limit</label>
          <input id="s-max-tokens" type="number" min="1" step="1" placeholder="1024"></div>
        <button class="s-apply" id="s-preset-save" type="button">Save preset</button>
        <div class="s-note" id="s-preset-note">Saved in this browser; applies to the next message.</div>
      `;
      ctx.$("#s-system").value = preset.system;
      ctx.$("#s-max-tokens").value = String(preset.max_tokens);
      ctx.$("#s-temp").value = preset.temperature == null ? "" : String(preset.temperature);
      ctx.$("#s-preset-save").addEventListener("click", () => {
        const raw = ctx.$("#s-temp").value.trim();
        const temp = raw === "" ? null : Number(raw);
        if (temp != null && !(temp >= 0 && temp <= 2)) {
          ctx.$("#s-preset-note").textContent = "Temperature must be between 0 and 2.";
          return;
        }
        const maxTokens = Number(ctx.$("#s-max-tokens").value || 1024);
        if (!Number.isSafeInteger(maxTokens) || maxTokens <= 0) {
          ctx.$("#s-preset-note").textContent = "Reply token limit must be a positive whole number.";
          return;
        }
        savePreset(ctx.selectedModel, { system: ctx.$("#s-system").value.trim(), temperature: temp, max_tokens: maxTokens });
        ctx.$("#s-preset-note").textContent = "Preset saved.";
        ctx.budgetBase = null;
        ctx.refreshBudget();
      });
    }

    function supportsLlamaSettings(m) {
      if (!m) return true;
      if (m.engine_capabilities) return m.engine_capabilities.supports_llama_settings !== false;
      return !m.engine || m.engine === "llama_cpp";
    }
    // A status poll passes { poll: true }. It used to rebuild the open panel
    // every 3 seconds, closing "Runtime for this model" and discarding preset
    // text typed but not yet saved once focus moved away.
    let renderedSettingsSignature = null;
    function renderSettingsPanel({ poll = false, force = false } = {}) {
      const m = ctx.models.find(m => m.id === ctx.selectedModel);
      if (settingsDraftModel === ctx.selectedModel) {
        if (!m?.loaded) reloadNotice();
        else if (pendingReloadModel === ctx.selectedModel) reloadNotice("Saved launch settings take effect on the next load.", true);
      }
      const signature = JSON.stringify([ctx.selectedModel, m && ["ctx", "cache_type_k", "cache_type_v", "parallel", "reasoning_budget", "kv_class", "llama_server", "env", "owned_by", "idle_unload_minutes", "engine", "engine_capabilities", "bline_preset", "bline_vision_preset"].map(k => m[k])]);
      if (!force && poll && signature === renderedSettingsSignature) {
        const fitLine = ctx.$("#s-fit");
        if (fitLine && !settingsDirty) fitLine.textContent = vramFitText(m || {});
        syncReloadOutcome(m, { fromPoll: true });
        return;
      }
      renderPresetPanel();
      if (!force && settingsDraftModel === ctx.selectedModel && (settingsDirty || ctx.sFields.contains(document.activeElement))) {
        const fitLine = ctx.$("#s-fit");
        if (fitLine) fitLine.textContent = settingsDirty
          ? "Unsaved settings. Checking memory fit before Apply."
          : vramFitText(m || {});
        syncReloadOutcome(m, { fromPoll: poll });
        return;
      }
      if (settingsDraftModel !== ctx.selectedModel) {
        setFeedback("", "", null);
      }
      cancelPreview();
      settingsDraftModel = ctx.selectedModel;
      renderedSettingsSignature = signature;
      settingsDirty = false;
      dirtyFields.clear();
      ctx.sModelName.textContent = ctx.selectedModel || "Not selected";
      if (!m || (m.owned_by && m.owned_by.startsWith("upstream:"))) {
        ctx.sFields.innerHTML = '<div class="s-upstream">Settings not available for upstream models.</div>';
        return;
      }
      if (!supportsLlamaSettings(m)) {
        const caps = m.engine_capabilities || {};
        const noteText = [caps.settings_reason, caps.settings_hint].filter(Boolean).join(" ")
          || "This engine manages its own launch settings. Only idle time and environment can be changed here. Change other options in the engine's own settings.";
        const vp = m.bline_vision_preset && m.bline_vision_preset.vision_preset ? m.bline_vision_preset : null;
        const visionBlock = vp ? `
          <div class="s-field s-bline-vision-field">
            <label for="s-bline-vision"><input id="s-bline-vision" type="checkbox"${vp.enabled ? " checked" : ""}> Enable pictures</label>
            <div class="s-note" id="s-bline-vision-note"></div>
          </div>
        ` : "";
        ctx.sFields.innerHTML = `
          <div class="s-note s-engine-note" id="s-engine-note" role="note"></div>
          ${visionBlock}
          <div class="s-field"><label for="s-idle">Unload after idle minutes</label>
            <input id="s-idle" type="number" min="0" max="10080" value="${m.idle_unload_minutes ?? 0}">
            <div class="s-note">0 keeps the model loaded; otherwise free its VRAM after this many idle minutes and reload on your next message.</div></div>
          <details class="s-runtime" open><summary>Environment for this model</summary>
            <div class="s-field"><label for="s-runtime-env">Runtime environment <small>env</small></label><div class="s-hint">One literal KEY=value per line, applied only to this model.</div>
              <textarea id="s-runtime-env" rows="4" spellcheck="false" placeholder="KEY=value, one per line"></textarea></div>
            <div class="s-note">Applies only to this model. Values are literal; no shell expansion.</div>
          </details>
          <button class="s-apply" id="s-apply">Apply</button>
          <div id="s-reload-note" class="s-note" role="status" hidden></div><button id="s-reload-now" type="button" class="s-apply" hidden>Reload now</button><button id="s-revert" type="button" class="s-apply" hidden>Go back to the old settings</button>
        `;
        ctx.$("#s-engine-note").textContent = noteText;
        if (vp) {
          const vNote = ctx.$("#s-bline-vision-note");
          if (vNote) {
            vNote.textContent = vp.enabled
              ? `Preset: ${vp.vision_preset}. Uncheck to switch back to ${vp.default_preset} (text only). ${vp.note || ""}`.trim()
              : `Preset: ${vp.default_preset}. Switching to ${vp.vision_preset} turns on pictures. ${vp.note || ""}`.trim();
          }
        }
        ctx.$("#s-runtime-env").value = Object.entries(m.env || {}).map(([key, value]) => `${key}=${value}`).join("\n");
        ctx.$("#s-apply").addEventListener("click", applySettings);
        ctx.$("#s-reload-now").addEventListener("click", reloadNow);
        ctx.$("#s-revert").addEventListener("click", revertSettings);
        if (m.loaded && pendingReloadModel === ctx.selectedModel)
          reloadNotice("Saved launch settings take effect on the next load.", true);
        ctx.sFields.querySelectorAll("input, select, textarea").forEach((field) => {
          const markDirty = () => {
            settingsDirty = true;
            if (field.id) dirtyFields.add(field.id);
            reloadNotice(ctx.models.find(model => model.id === ctx.selectedModel)?.loaded ? "Apply restarts this loaded model with the new launch settings." : "");
          };
          field.addEventListener("input", markDirty);
          field.addEventListener("change", markDirty);
        });
        syncReloadOutcome(m, { fromPoll: poll });
        return;
      }
      const contextTokens = m.ctx        ?? 32768;
      const ctk        = m.cache_type_k ?? "q8_0";
      const ctv        = m.cache_type_v ?? "q8_0";
      const parallel   = m.parallel   ?? 1;
      const kvClass    = m.kv_class   ?? "default";

      const kvOpts = KV_TYPES.map(v => `<option value="${v}"${v===ctk?" selected":""}>${v}</option>`).join("");
      const kvOptsV = KV_TYPES.map(v => `<option value="${v}"${v===ctv?" selected":""}>${v}</option>`).join("");
      const classNames = { default: "General model", moe_a3b: "Mixture of experts, about 3B active", qwen3_27b_dense: "Qwen 3, 27B dense", gemma_swa: "Gemma with sliding-window attention" };
      const classOpts = KV_CLASSES.map(v => `<option value="${v}"${v===kvClass?" selected":""}>${classNames[v]} (${v})</option>`).join("");

      ctx.sFields.innerHTML = `
        <div class="s-field"><label for="s-ctx">Conversation capacity <small>ctx</small></label><div class="s-hint">More tokens keep longer conversations but use more memory.</div>
          <input id="s-ctx" type="number" min="256" max="1048576" step="1024" value="${contextTokens}"></div>
        <div class="s-field"><label for="s-ctk">Key cache precision <small>cache_type_k</small></label><div class="s-hint">Lower precision uses less memory for remembered conversation keys.</div>
          <select id="s-ctk">${kvOpts}</select></div>
        <div class="s-field"><label for="s-ctv">Value cache precision <small>cache_type_v</small></label><div class="s-hint">Lower precision uses less memory for remembered conversation values.</div>
          <select id="s-ctv">${kvOptsV}</select></div>
        <div class="s-field"><label for="s-par">Simultaneous conversations <small>parallel</small></label><div class="s-hint">More slots share the available context and memory.</div>
          <input id="s-par" type="number" min="1" max="32" value="${parallel}"></div>
        <div class="s-field"><label for="s-rbudget">Thinking budget <small>reasoning_budget</small></label><div class="s-hint">-1 no limit, 0 off</div>
          <input id="s-rbudget" type="number" min="-1" max="131072" step="1"></div>
        <div class="s-field"><label for="s-kvc">Memory estimate model family <small>kv_class</small></label><div class="s-hint">Choose the architecture used to estimate conversation memory; this does not change the model.</div>
          <select id="s-kvc">${classOpts}</select></div>
        <div class="s-field"><label for="s-idle">Unload after idle minutes</label>
          <input id="s-idle" type="number" min="0" max="10080" value="${m.idle_unload_minutes ?? 0}">
          <div class="s-note">0 keeps the model loaded; otherwise free its VRAM after this many idle minutes and reload on your next message.</div></div>
        <div class="s-field s-fit" id="s-fit">${vramFitText(m)}</div>
        <details class="s-runtime"><summary>Runtime for this model</summary>
          <div class="s-field"><label for="s-llama-server">Runtime executable <small>llama_server</small></label><div class="s-hint">Choose a different runtime for this model; empty uses the global runtime.</div>
            <input id="s-llama-server" type="text" placeholder="Use the global runtime"></div>
          <div class="s-field"><label for="s-runtime-env">Runtime environment <small>env</small></label><div class="s-hint">One literal KEY=value per line, applied only to this model.</div>
            <textarea id="s-runtime-env" rows="4" spellcheck="false" placeholder="KEY=value, one per line"></textarea></div>
          <div class="s-note">Applies only to this model. Empty fields use the defaults. Values are literal; no shell expansion.</div>
        </details>
        <button class="s-apply" id="s-apply">Apply</button>
        <div id="s-reload-note" class="s-note" role="status" hidden></div><button id="s-reload-now" type="button" class="s-apply" hidden>Reload now</button><button id="s-revert" type="button" class="s-apply" hidden>Go back to the old settings</button>
      `;
      ctx.$("#s-llama-server").value = m.llama_server || "";
      ctx.$("#s-rbudget").value = m.reasoning_budget ?? "";
      ctx.$("#s-llama-server").placeholder = m.effective_llama_server || "Use the global runtime";
      ctx.$("#s-runtime-env").value = Object.entries(m.env || {}).map(([key, value]) => `${key}=${value}`).join("\n");
      ctx.$("#s-apply").addEventListener("click", applySettings);
      ctx.$("#s-reload-now").addEventListener("click", reloadNow);
      ctx.$("#s-revert").addEventListener("click", revertSettings);
      if (m.loaded && pendingReloadModel === ctx.selectedModel)
        reloadNotice("Saved launch settings take effect on the next load.", true);
      ctx.sFields.querySelectorAll("input, select, textarea").forEach((field) => {
        const markDirty = () => {
          settingsDirty = true;
          if (field.id) dirtyFields.add(field.id);
          const fitLine = ctx.$("#s-fit");
          if (fitLine) fitLine.textContent = "Unsaved settings. Checking memory fit before Apply.";
          reloadNotice(ctx.models.find(model => model.id === ctx.selectedModel)?.loaded ? "Apply restarts this loaded model with the new launch settings." : "");
          if (supportsLlamaSettings(m) && ["s-ctx", "s-ctk", "s-ctv", "s-par", "s-kvc"].includes(field.id)) previewFit();
        };
        field.addEventListener("input", markDirty);
        field.addEventListener("change", markDirty);
      });
      syncReloadOutcome(m, { fromPoll: poll });
    }

    // Honest VRAM fit line for the settings panel, from /admin/status's
    // vram_estimate block. Never invents a number: when the server could not
    // estimate, says so plainly.
    function vramFitText(m) {
      const fit = m.vram_estimate;
      if (!fit || fit.estimated_mb == null) return "Memory fit: not estimated yet.";
      const est = `est. ${fit.estimated_mb.toLocaleString()} MiB`;
      if (fit.fit === false) {
        const head = fit.headroom_mb != null
          ? `exceeds the GPU by ${Math.abs(fit.headroom_mb).toLocaleString()} MiB`
          : "will not fit on the configured GPU";
        return `Memory fit: ${est}, ${head}. Reduce context or KV size, or pick a smaller model.`;
      }
      if (fit.fit === true && fit.headroom_mb != null) {
        return `Memory fit: ${est}, ${fit.headroom_mb.toLocaleString()} MiB headroom on the assigned GPU.`;
      }
      return `Memory fit: ${est}. ${fit.detail || "GPU capacity unknown; no fit verdict."}`;
    }

    async function applySettings() {
      const m = ctx.models.find(m => m.id === ctx.selectedModel);
      if (!m) return;
      if (dirtyFields.size === 0) {
        setFeedback("Nothing to change.", "", "local");
        return;
      }
      const env = Object.create(null);
      if (dirtyFields.has("s-runtime-env")) {
        for (const line of ctx.$("#s-runtime-env").value.split("\n")) {
          if (!line.trim()) continue;
          const separator = line.indexOf("=");
          const key = line.slice(0, separator).trim();
          if (separator < 1 || !key || /[=\0]/.test(key) || Object.hasOwn(env, key)) {
            setFeedback("Use one unique KEY=value per line.", "var(--error, #e8b0b0)", "local");
            return;
          }
          env[key] = line.slice(separator + 1);
        }
      }
      cancelPreview();
      const modelId = ctx.selectedModel;
      const wasLoaded = !!m.loaded;
      const body = { reload:       true };
      if (dirtyFields.has("s-ctx")) body.ctx = Number(ctx.$("#s-ctx").value);
      if (dirtyFields.has("s-ctk")) body.cache_type_k = ctx.$("#s-ctk").value;
      if (dirtyFields.has("s-ctv")) body.cache_type_v = ctx.$("#s-ctv").value;
      if (dirtyFields.has("s-par")) body.parallel = Number(ctx.$("#s-par").value);
      if (dirtyFields.has("s-kvc")) body.kv_class = ctx.$("#s-kvc").value;
      if (dirtyFields.has("s-rbudget")) {
        const rawBudget = ctx.$("#s-rbudget").value.trim();
        const reasoningBudget = rawBudget === "" ? null : Number(rawBudget);
        if (reasoningBudget !== null && (!Number.isInteger(reasoningBudget) || reasoningBudget < -1 || reasoningBudget > 131072)) {
          setFeedback("Thinking budget must be a whole number from -1 to 131072.", "var(--error, #e8b0b0)", "local");
          return;
        }
        body.reasoning_budget = reasoningBudget;
      }
      if (dirtyFields.has("s-idle")) body.idle_unload_minutes = parseInt(ctx.$("#s-idle").value, 10);
      if (dirtyFields.has("s-llama-server")) body.llama_server = ctx.$("#s-llama-server").value.trim();
      if (dirtyFields.has("s-runtime-env")) body.env = env;
      if (dirtyFields.has("s-bline-vision") && m.bline_vision_preset?.vision_preset) {
        const vp = m.bline_vision_preset;
        body.bline_preset = ctx.$("#s-bline-vision")?.checked ? vp.vision_preset : vp.default_preset;
      }
      const btn = ctx.$("#s-apply");
      const revertBtn = ctx.$("#s-revert");
      btn.disabled = true;
      if (revertBtn) revertBtn.disabled = true;
      setFeedback("", "", null);
      const defaults = { ctx: 32768, cache_type_k: "q8_0", cache_type_v: "q8_0", parallel: 1, kv_class: "default", reasoning_budget: null };
      const launchChanged = ["ctx", "cache_type_k", "cache_type_v", "parallel", "kv_class", "reasoning_budget"]
        .some(key => Object.hasOwn(body, key) && body[key] !== (m[key] ?? defaults[key]))
        || Object.hasOwn(body, "llama_server") || Object.hasOwn(body, "env")
        || (Object.hasOwn(body, "bline_preset") && body.bline_preset !== m.bline_preset);
      try {
        const r = await ctx.request(`/admin/models/${encodeURIComponent(modelId)}/edit`, {
          method: "POST",
          headers: ctx.authHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify(body),
        });
        const data = await r.json();
        if (!r.ok) throw new Error(data.detail || r.status);
        ctx.invalidateStatusPoll?.();
        for (const key of ["ctx", "cache_type_k", "cache_type_v", "parallel", "reasoning_budget", "idle_unload_minutes", "kv_class", "llama_server", "env"]) {
          if (Object.hasOwn(body, key)) m[key] = body[key];
        }
        if (Object.hasOwn(body, "bline_preset")) {
          const presetChanged = body.bline_preset !== m.bline_preset;
          m.bline_preset = body.bline_preset;
          if (m.bline_vision_preset) {
            m.bline_vision_preset = {
              ...m.bline_vision_preset,
              preset: body.bline_preset,
              enabled: body.bline_preset === m.bline_vision_preset.vision_preset,
            };
          }
          if (presetChanged) {
            m.vision_supported = null;
            if (Array.isArray(m.capabilities)) {
              m.capabilities = m.capabilities.filter(c => c !== "vision");
            }
            ctx.syncAttachButton?.();
          }
        }
        m.reload_error = null;
        m.can_revert_settings = false;
        if (data.reloading) {
          m.reloading = true;
          reloadWatch.set(modelId, { kind: "apply", sawInactive: false });
        } else {
          reloadWatch.delete(modelId);
          m.reloading = false;
        }
        if (ctx.selectedModel !== modelId) return;
        if (revertBtn) revertBtn.hidden = true;
        setFeedback(
          data.reloading ? "Saved. Reloading the model..." : "Saved.",
          "var(--accent-bright)",
          data.reloading ? "reloading" : "loaded",
        );
        pendingReloadModel = wasLoaded && launchChanged && !data.reloading ? modelId : null;
        reloadNotice(pendingReloadModel ? "Saved launch settings take effect on the next load." : "", !!pendingReloadModel);
        settingsDirty = false;
        dirtyFields.clear();
        // The VRAM estimate depends on ctx/KV; refresh status so the settings
        // panel re-renders an honest fit line instead of the stale one.
        ctx.fetchStatus().catch(() => {});
      } catch (e) {
        if (ctx.selectedModel !== modelId) return;
        setFeedback("Error: " + e.message, "var(--error, #e8b0b0)", "local");
      } finally {
        btn.disabled = false;
        if (revertBtn) revertBtn.disabled = false;
      }
    }

    function loadPresets() {
      try { return JSON.parse(ctx.storage.getItem(PRESETS_KEY) || "{}") || {}; } catch (_) { return {}; }
    }

    function presetFor(model) {
      const p = loadPresets()[model] || {};
      return {
        system: typeof p.system === "string" ? p.system : "",
        temperature: typeof p.temperature === "number" ? p.temperature : null,
        max_tokens: Number.isSafeInteger(p.max_tokens) && p.max_tokens > 0 ? p.max_tokens : 1024,
      };
    }

    function savePreset(model, preset) {
      const all = loadPresets();
      if (!preset.system && preset.temperature == null && (!preset.max_tokens || preset.max_tokens === 1024)) delete all[model];
      else all[model] = preset;
      try { ctx.storage.setItem(PRESETS_KEY, JSON.stringify(all)); } catch (_) {}
    }
    let started = false;
    function start() {
      if (started) return;
      started = true;
          ctx.settingsToggle?.addEventListener("click", () => { const open = ctx.settingsPanel.classList.toggle("open"); ctx.settingsToggle.classList.toggle("open", open); if (open) renderSettingsPanel(); });
    }
    return { renderPresetPanel, renderSettingsPanel, vramFitText, applySettings, loadPresets, presetFor, savePreset, start };
  };
})(window);
