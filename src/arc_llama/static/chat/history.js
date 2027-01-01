(function (root) {
  const ArcChat = root.ArcChat = root.ArcChat || {};
  ArcChat.createHistory = function (ctx) {
    const HISTORY_KEY = "arc-llama-chats";
    const MAX_HISTORY = 50;
    const PAGE_SIZE = MAX_HISTORY;
    const ALL_FOLDERS = "__all__";
    let chatCache = [];
    let visibleLimit = PAGE_SIZE;
    let currentFolder = ALL_FOLDERS;
    let folders = [];
    const pendingFolders = new Set();
    let folderEpoch = 0;
    const searchInput = ctx.historyPanel.querySelector("#h-search");
    let searchMatches = null;
    let searchEpoch = 0;
    let searchTimer;
    let searching = false;
    let localOnly = false; // see answerLocally

    function searchHistory() {
      clearTimeout(searchTimer);
      const epoch = ++searchEpoch;
      const query = searchInput.value.trim();
      visibleLimit = PAGE_SIZE;
      searchMatches = query ? [] : null;
      searching = !!query;
      renderHistoryPanel();
      if (!query) return;
      searchTimer = setTimeout(async () => {
        try {
          const data = await apiRequest("/v1/chats/search", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query, limit: MAX_HISTORY }),
          });
          if (epoch !== searchEpoch) return;
          searchMatches = (data.data || []).map(result => serverChatToLocal(result.chat,
            chatCache.find(c => c.id === result.chat.id)?.model));
          searching = false;
          renderHistoryPanel();
        } catch (error) {
          if (epoch !== searchEpoch) return;
          searching = false;
          ctx.hList.textContent = "Could not search chats. Clear the search to show history.";
        }
      }, 250);
    }
    function loadChatsFromStorage() {
      try {
        const raw = ctx.storage.getItem(HISTORY_KEY);
        if (!raw) return [];
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) return parsed;
        if (parsed && Array.isArray(parsed.chats)) return parsed.chats;
      } catch (e) {
        // storage may be full / disabled
      }
      return [];
    }

    function loadChats() {
      // Another tab may have saved since; without the server nothing merges them.
      if (localOnly) chatCache = loadChatsFromStorage();
      return chatCache;
    }

    function store(chats) {
      try {
        ctx.storage.setItem(HISTORY_KEY, JSON.stringify(chats));
        return true;
      } catch (e) {
        return false; // storage may be full / disabled
      }
    }

    function saveChats(chats) {
      chatCache = chats;
      if (localOnly) for (const c of chats) c.onlyHere = true;
      if (store(localOnly ? chats : trimChats(chats))) { storageWarning = ""; return; }
      if (!localOnly) return;
      // This is the only copy, so make room: photos go first, the biggest first.
      const size = c => JSON.stringify((c.messages || []).map(m => m.images)).length;
      const photos = chats.filter(c => c.messages?.some(m => m.images)).sort((a, b) => size(b) - size(a));
      const before = photos.map(c => c.messages);
      for (const c of photos) {
        c.messages = c.messages.map(({ images, ...rest }) => rest);
        if (store(chats)) return warnStorage("This browser's storage is full, so the biggest photos were removed from chats saved here.");
      }
      photos.forEach((c, index) => { c.messages = before[index]; });
      warnStorage("This browser's storage is full, so new messages are not being saved. Export or delete some chats.");
    }

    let storageWarning = "";
    function warnStorage(text) {
      if (text !== storageWarning) ctx.showError(text);
      storageWarning = text;
    }

    // The server keeps older chats beyond the cap; chats that exist only here stay.
    function trimChats(chats) {
      return chats.filter((c, index) => c.onlyHere || index < MAX_HISTORY);
    }

    function validVersion(value) {
      return Number.isInteger(value) && value >= 1 ? value : null;
    }

    function noteChatVersion(chatId, data, { persist = true } = {}) {
      const version = validVersion(data?.version);
      if (!version) return null;
      let nextVersion = version;
      if (persist) {
        const chats = loadChats();
        const existing = chats.find(c => c.id === chatId);
        if (existing) {
          nextVersion = Math.max(validVersion(existing.version) || 0, version);
          existing.version = nextVersion;
          if (data.updated_at) existing.updatedAt = Math.round(data.updated_at * 1000);
          saveChats(chats);
        }
      }
      if (ctx.currentChatId === chatId) {
        ctx.currentChatVersion = Math.max(validVersion(ctx.currentChatVersion) || 0, nextVersion);
      }
      return nextVersion;
    }

    function serverChatToLocal(data, modelHint) {
      const version = validVersion(data?.version);
      return {
        id: data.id,
        title: data.title || "New chat",
        folder: data.folder || "",
        model: data.model || modelHint || null,
        createdAt: Math.round((data.created_at || Date.now() / 1000) * 1000),
        updatedAt: Math.round((data.updated_at || Date.now() / 1000) * 1000),
        messages: (data.messages || []).map(m => ({ role: m.role, content: m.content,
          ...(m.images?.length ? { images: m.images } : {}), ...(m.thinking ? { thinking: m.thinking } : {}), ...(m.status ? { status: m.status } : {}) })),
        compaction: data.compaction || null,
        thinking_enabled: data.thinking_enabled !== false,
        ...(version ? { version } : {}),
      };
    }

    // The server keeps saved chats to its own computer and the admin token, and
    // answers everyone else, such as a phone with an API key, with 403. Those
    // browsers keep their own chats, and the same calls are answered from there.
    function keepChatsLocal() {
      localOnly = true;
      // Listed from the server before it refused; they can't be opened here.
      saveChats(loadChats().filter(c => c.messages?.length || c.message_count === undefined));
    }

    function localChatToServer(chat) {
      return { id: chat.id, title: chat.title, folder: chat.folder || "",
        model: chat.model || "",
        created_at: chat.createdAt / 1000, updated_at: chat.updatedAt / 1000, messages: chat.messages || [],
        compaction: chat.compaction || null, thinking_enabled: chat.thinking_enabled !== false,
        version: validVersion(chat?.version) || 1 };
    }

    function answerLocally(path, options) {
      const method = options.method || "GET";
      const body = options.body ? JSON.parse(options.body) : {};
      const chats = loadChats();
      if (path === "/v1/chats/search") {
        const query = body.query.toLowerCase();
        const texts = c => [c.title, ...(c.messages || []).map(m => m.content)];
        return { data: chats.filter(c => texts(c).some(t => String(t || "").toLowerCase().includes(query)))
          .map(c => ({ chat: localChatToServer(c) })) };
      }
      if (path === "/v1/chats/folders") {
        const counts = new Map();
        for (const c of chats) counts.set(c.folder || "", (counts.get(c.folder || "") || 0) + 1);
        return { data: [...counts].map(([name, count]) => ({ name, count })) };
      }
      if (path === "/v1/chats/export") return { version: 1, exported_at: Date.now() / 1000, chats: chats.map(localChatToServer) };
      if (path === "/v1/chats/import") {
        const text = value => typeof value === "string";
        const ids = new Set(chats.map(c => c.id));
        const added = body.chats.filter(c => c && text(c.id) && /^[\w.-]+$/.test(c.id) && text(c.title) && Array.isArray(c.messages)
          && c.messages.every(m => m && text(m.role) && text(m.content) && (!m.images || Array.isArray(m.images) && m.images.every(text)))
          && !ids.has(c.id) && ids.add(c.id));
        saveChats([...added.map(c => serverChatToLocal(c)), ...chats].sort((a, b) => b.updatedAt - a.updatedAt));
        return { imported: added.length, skipped: body.chats.length - added.length };
      }
      if (path === "/v1/chats") return method === "POST" ? { ...body, id: generateId(), version: 1 } : { data: [] };
      const chat = chats.find(c => path === `/v1/chats/${encodeURIComponent(c.id)}`);
      if (!chat && method === "GET") throw new Error("This chat is not saved in this browser.");
      // Deleting, and saving a chat that isn't listed yet, is finished by the caller.
      if (!chat || method === "DELETE") return { ...body, compaction: body.compaction || null, version: validVersion(chat?.version) || 1 };
      if (method !== "GET") {
        const currentVersion = validVersion(chat.version) || 1;
        const expectedVersion = validVersion(body.expected_version);
        if (expectedVersion && currentVersion !== expectedVersion) {
          const err = new Error("This chat was updated elsewhere.");
          err.status = 409;
          err.data = { code: "chat_conflict", chat: localChatToServer(chat) };
          throw err;
        }
        const { expected_version: _ignored, ...updates } = body;
        const messages = updates.messages && method === "PATCH" ? [...(chat.messages || []), ...updates.messages] : updates.messages;
        Object.assign(chat, updates, { messages: messages || chat.messages, updatedAt: Date.now(), version: currentVersion + 1 });
        saveChats(chats);
        if (chat.id === ctx.currentChatId) ctx.currentChatVersion = chat.version;
      }
      return localChatToServer(chat);
    }

    async function apiRequest(path, options = {}) {
      if (localOnly) return answerLocally(path, options);
      const r = await ctx.request(path, options);
        if (r.status === 403 && (await r.clone().json().catch(() => null))?.code === "saved_chats_not_shared") {
          keepChatsLocal();
          return answerLocally(path, options);
        }
        if (!r.ok) {
          const data = await r.clone().json().catch(() => null);
          const structured = await ctx.parseStructuredFailure(r);
          if (structured) {
            const err = new Error(structured.message);
            err.structured = structured;
            err.status = r.status;
            err.data = data;
            throw err;
          }
          const t = await r.text();
          const err = new Error(`${r.status} ${t}`);
          err.status = r.status;
          err.data = data;
          throw err;
        }
      return r.json();
    }

    async function fetchServerChat(id) {
      try {
        return await apiRequest(`/v1/chats/${encodeURIComponent(id)}`);
      } catch (e) {
        console.warn("Could not refresh chat from server:", e.message);
        return null;
      }
    }

    async function syncChatsFromServer() {
      try {
        const data = await apiRequest("/v1/chats");
        const summaries = data.data || [];
        const map = new Map(chatCache.map(c => [c.id, c]));
        // Server is the source of truth for the chat list. Update titles and
        // ordering from summaries; full messages are lazy-loaded by loadChat().
        for (const s of summaries) {
          const existing = map.get(s.id);
          const updatedAt = Math.round((s.updated_at || 0) * 1000);
          const version = validVersion(s.version);
          if (existing) {
            existing.title = s.title;
            existing.folder = s.folder || "";
            if (s.model) existing.model = s.model;
            existing.createdAt = Math.round((s.created_at || 0) * 1000);
            existing.updatedAt = updatedAt;
            existing.message_count = s.message_count;
            if (version) existing.version = version;
          } else {
            map.set(s.id, {
              id: s.id,
              title: s.title,
              folder: s.folder || "",
              model: s.model || null,
              messages: [],
              createdAt: Math.round((s.created_at || 0) * 1000),
              updatedAt: updatedAt,
              message_count: s.message_count,
              ...(version ? { version } : {}),
            });
          }
        }
        const merged = Array.from(map.values()).sort((a, b) => b.updatedAt - a.updatedAt);
        saveChats(merged);
        if (ctx.historyPanel.classList.contains("open")) renderHistoryPanel();
      } catch (e) {
        console.warn("Could not sync chats from server:", e.message);
      }
    }

    async function ensureServerChat(titleHint, folder) {
      if (ctx.currentChatId) return;
      const title = truncateTitle(titleHint || "New chat");
      const chatFolder = folder === ALL_FOLDERS ? "" : folder;
      try {
        const body = {
          title,
          thinking_enabled: ctx.thinkingEnabled,
          ...(ctx.selectedModel ? { model: ctx.selectedModel } : {}),
        };
        if (chatFolder !== undefined) body.folder = chatFolder;
        const data = await apiRequest("/v1/chats", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        ctx.currentChatId = data.id;
        ctx.currentChatVersion = validVersion(data.version);
        const now = Date.now();
        const chats = loadChats();
        chats.unshift(serverChatToLocal(data, ctx.selectedModel));
        chats[0].createdAt = now;
        chats[0].updatedAt = now;
        saveChats(chats);
        if (chatFolder) {
          await loadFolders();
          if (folders.some(f => f.name === chatFolder)) pendingFolders.delete(chatFolder);
        }
      } catch (e) {
        console.warn("Could not create chat on server:", e.message);
        // Local-only fallback so the UI keeps working offline.
        const id = generateId();
        ctx.currentChatId = id;
        ctx.currentChatVersion = null;
        const now = Date.now();
        const chats = loadChats();
        chats.unshift({ id, title, folder: chatFolder || "", thinking_enabled: ctx.thinkingEnabled, model: ctx.selectedModel, messages: [], createdAt: now, updatedAt: now, onlyHere: true });
        saveChats(chats);
      }
    }

    async function serverAppendMessages(chatId, messages, title) {
      if (!chatId) return { ok: false, conflict: false };
      if ((!messages || messages.length === 0) && !title) return { ok: true };
      const body = {};
      if (messages && messages.length > 0) body.messages = messages;
      if (title) body.title = title;
      if (chatId === ctx.currentChatId && validVersion(ctx.currentChatVersion)) {
        body.expected_version = ctx.currentChatVersion;
      }
      try {
        const saved = await apiRequest(`/v1/chats/${encodeURIComponent(chatId)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        noteChatVersion(chatId, saved, { persist: !localOnly });
        return { ok: true, saved };
      } catch (e) {
        if (e.status === 409 && e.data?.code === "chat_conflict") {
          return { ok: false, conflict: true, serverChat: e.data.chat || null, error: e };
        }
        console.warn("Could not append messages to server:", e.message);
        return { ok: false, conflict: false, error: e };
      }
    }

    function generateId() {
      if (typeof crypto !== "undefined" && crypto.randomUUID) {
        return crypto.randomUUID();
      }
      return Date.now().toString(36) + Math.random().toString(36).slice(2);
    }

    function truncateTitle(text, max = 60) {
      if (!text) return "New chat";
      const single = text.replace(/\s+/g, " ").trim();
      if (single.length <= max) return single || "New chat";
      return single.slice(0, max - 1).trimEnd() + "…";
    }

    function formatRelativeTime(ms) {
      const now = Date.now();
      const diff = now - ms;
      const sec = Math.floor(diff / 1000);
      if (sec < 10) return "just now";
      if (sec < 60) return `${sec}s ago`;
      const min = Math.floor(sec / 60);
      if (min < 60) return `${min}m ago`;
      const hr = Math.floor(min / 60);
      if (hr < 24) return `${hr}h ago`;
      const day = Math.floor(hr / 24);
      if (day === 1) return "yesterday";
      if (day < 7) return `${day} days ago`;
      const d = new Date(ms);
      return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
    }

    function formatChatDate(ms) {
      const d = new Date(ms);
      const opts = { month: "short", day: "numeric" };
      if (d.getFullYear() !== new Date().getFullYear()) opts.year = "numeric";
      return d.toLocaleDateString(undefined, opts);
    }

    function renderHistoryPanel() {
      const allChats = (searchMatches || loadChats()).filter(c => currentFolder === ALL_FOLDERS || c.folder === currentFolder);
      const note = localOnly ? '<div class="h-empty">Chats on this device are saved in this browser only.</div>' : "";
      ctx.hList.innerHTML = note;
      if (allChats.length === 0) {
        const empty = searching ? "Searching…" : searchMatches ? "No matching chats." : "No chats in this folder yet.";
        ctx.hList.innerHTML = `${note}<div class="h-empty">${empty}</div>`;
        return;
      }
      const chats = allChats.slice(0, visibleLimit);
      for (const c of chats) {
        const card = document.createElement("div");
        card.className = "h-card";
        card.dataset.id = c.id;
        card.tabIndex = 0;
        card.setAttribute("role", "group");
        card.setAttribute("aria-label", `${c.title}. Enter or Space to open chat.`);
        const ICON_CLOSE = '<svg viewBox="0 0 24 24" width="14" height="14"><path d="M19 6.41 17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/></svg>';
        card.innerHTML = `
          <div class="h-card-head">
            <div class="h-card-title">${ctx.escapeHtml(c.title)}</div>
            ${c.updatedAt ? `<time class="h-card-date" datetime="${new Date(c.updatedAt).toISOString()}" title="${ctx.escapeHtml(new Date(c.updatedAt).toLocaleString())}">${formatChatDate(c.updatedAt)}</time>` : ""}
            <button class="h-rename" type="button">Rename</button>
          </div>
          <div class="h-card-meta">
            <span>${ctx.escapeHtml(c.model || "unknown")}</span>
            <span>${formatRelativeTime(c.updatedAt)}</span>
          </div>
          <button class="h-delete" aria-label="Delete chat">${ICON_CLOSE}</button>
        `;
        card.appendChild(buildMoveSelect(c));
        card.addEventListener("click", (e) => {
          if (e.target.closest("button, input, select, .h-delete-confirm")) return;
          loadChat(c.id);
        });
        card.addEventListener("keydown", (event) => {
          if (event.target !== card || !["Enter", " "].includes(event.key)) return;
          event.preventDefault();
          loadChat(c.id);
        });
        card.querySelector(".h-rename").addEventListener("click", () => renameChat(c, card));
        card.querySelector(".h-delete").addEventListener("click", (e) => {
          e.stopPropagation();
          confirmDelete(c, card);
        });
        const markdown = document.createElement("button");
        markdown.type = "button";
        markdown.className = "h-action h-export-chat";
        markdown.textContent = "Markdown";
        markdown.setAttribute("aria-label", "Export chat as Markdown");
        markdown.addEventListener("click", e => { e.stopPropagation(); exportChatMarkdown(c.id); });
        card.appendChild(markdown);
        ctx.hList.appendChild(card);
      }
      const remaining = allChats.length - chats.length;
      if (remaining > 0) {
        const more = document.createElement("button");
        more.type = "button";
        more.className = "h-show-older";
        more.textContent = `Show older (${remaining} more)`;
        more.addEventListener("click", () => {
          const prevCount = chats.length;
          visibleLimit += PAGE_SIZE;
          renderHistoryPanel();
          const nextFocus = ctx.hList.querySelectorAll(".h-card")[prevCount] || ctx.hList.querySelector(".h-show-older");
          nextFocus?.focus();
        });
        ctx.hList.appendChild(more);
      }
    }

    function renameChat(chat, card) {
      if (!ctx.allowChatChange()) return;
      const title = card.querySelector(".h-card-title");
      const button = card.querySelector(".h-rename");
      const editor = document.createElement("input");
      editor.className = "h-rename-input";
      editor.value = chat.title;
      editor.maxLength = 200;
      editor.setAttribute("aria-label", "Chat title");
      editor.title = "Enter to save, Escape to cancel";
      button.disabled = true;
      title.replaceWith(editor);
      editor.focus();
      editor.select();
      function finish() {
        editor.replaceWith(title);
        button.disabled = false;
        button.focus();
      }
      editor.addEventListener("keydown", async (event) => {
        if (event.key !== "Enter" && event.key !== "Escape") return;
        event.preventDefault();
        event.stopPropagation();
        if (editor.disabled) return;
        if (event.key === "Escape") { finish(); return; }
        const value = editor.value.replace(/\s+/g, " ").trim();
        editor.setCustomValidity(value ? "" : "Enter a chat title.");
        if (!editor.reportValidity()) return;
        editor.disabled = true;
        try {
          const saved = await apiRequest(`/v1/chats/${encodeURIComponent(chat.id)}`, {
            method: "PATCH", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: value }),
          });
          chat.title = saved.title || value;
          const version = noteChatVersion(chat.id, saved, { persist: !localOnly });
          if (version) chat.version = Math.max(validVersion(chat.version) || 0, version);
          const chats = loadChats();
          const target = chats.find(c => c.id === chat.id);
          if (target) {
            target.title = chat.title;
            if (version) target.version = Math.max(validVersion(target.version) || 0, version);
            saveChats(chats);
          }
          title.textContent = chat.title;
          finish();
        } catch (error) {
          editor.disabled = false;
          editor.focus();
          ctx.showError("Could not rename chat: " + error.message);
        }
      });
      editor.addEventListener("input", () => editor.setCustomValidity(""));
    }

    function confirmDelete(chat, card) {
      if (!ctx.allowChatChange() || card.querySelector(".h-delete-confirm")) return;
      const trigger = card.querySelector(".h-delete");
      const confirmation = document.createElement("div");
      confirmation.className = "h-delete-confirm";
      confirmation.setAttribute("role", "group");
      confirmation.setAttribute("aria-label", `Delete ${chat.title}?`);
      const prompt = document.createElement("span");
      prompt.textContent = "Delete this chat?";
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "Delete chat";
      const cancel = document.createElement("button");
      cancel.type = "button";
      cancel.textContent = "Cancel";
      const close = () => {
        confirmation.remove(); card.classList.remove("confirming-delete");
        trigger.disabled = false; trigger.focus();
      };
      cancel.addEventListener("click", close);
      confirmation.addEventListener("keydown", (event) => {
        if (event.key !== "Escape" || remove.disabled) return;
        event.stopPropagation();
        event.preventDefault();
        close();
      });
      remove.addEventListener("click", async () => {
        const cards = Array.from(ctx.hList.querySelectorAll(".h-card"));
        const index = cards.indexOf(card);
        remove.disabled = cancel.disabled = true;
        if (await deleteChat(chat.id)) {
          const remaining = ctx.hList.querySelectorAll(".h-card");
          (remaining[Math.min(index, remaining.length - 1)] || ctx.hNew)?.focus();
        } else {
          remove.disabled = cancel.disabled = false;
          cancel.focus();
        }
      });
      confirmation.append(prompt, remove, cancel);
      card.appendChild(confirmation);
      card.classList.add("confirming-delete");
      trigger.disabled = true;
      cancel.focus();
    }

    async function loadChat(id, { silentMissing = false } = {}) {
      if (!ctx.allowChatChange()) return;
      // Always refresh from the server so switching browsers / clearing localStorage
      // shows the latest persisted state.
      let chat = null;
      try {
        const data = await apiRequest(`/v1/chats/${encodeURIComponent(id)}`);
        const cached = chatCache.find(c => c.id === id);
        chat = serverChatToLocal(data, cached?.model || null);
        const idx = chatCache.findIndex(c => c.id === id);
        if (idx >= 0) chatCache[idx] = chat; else chatCache.push(chat);
        saveChats(chatCache);
      } catch (e) {
        console.warn("Could not load chat from server:", e.message);
        const cached = chatCache.find(c => c.id === id);
        if (localOnly || (cached?.onlyHere && Array.isArray(cached.messages))) {
          chat = cached;
        } else if (silentMissing && e?.status === 404) {
          if (!ctx.currentChatId || ctx.currentChatId === id) {
            ctx.currentChatId = null;
            ctx.currentChatVersion = null;
          }
          return;
        } else {
          ctx.historyPanel.classList.remove("open");
          ctx.historyToggle.classList.remove("open");
          ctx.showLoadChatError(cached?.title || "", e.message || "Could not reach the server.", () => loadChat(id));
          return;
        }
      }
      if (!chat || !ctx.allowChatChange()) return;
      ctx.conversation.length = 0;
      ctx.budgetBase = null;
      ctx.lastUserDiv = null;
      ctx.lastAssistantDiv = null;
      if (Array.isArray(chat.messages)) {
        ctx.conversation.push(...chat.messages);
      }
      ctx.currentChatId = chat.id;
      ctx.currentChatVersion = chat.onlyHere ? null : validVersion(chat.version);
      ctx.thinkingEnabled = chat.thinking_enabled !== false;
      ctx.compactionState = chat.compaction || null;
      ctx.chatLog.innerHTML = "";
      if (ctx.conversation.length === 0) {
        ctx.chatLog.appendChild(ctx.emptyState);
        ctx.emptyState.style.display = "";
      } else {
        for (const m of ctx.conversation) {
          if (m.role === "assistant") {
            const { div, content } = ctx.createMessage("assistant", m.content || "");
            if (m.thinking) ctx.renderThinking(div, m.thinking);
            ctx.renderResponseStatus(div, m.status);
            if (m.content) ctx.renderMarkdown(content, m.content);
          } else {
            const { div } = ctx.createMessage(m.role, m.content || "");
            ctx.renderUserImages(div, m.images);
          }
        }
      }
      if (chat.model && ctx.models.some(m => m.id === chat.model)) {
        ctx.selectedModel = chat.model;
        ctx.modelSelect.value = chat.model;
        ctx.loadingModel = null;
        ctx.updatePickerStatus();
      }
      ctx.historyPanel.classList.remove("open");
      ctx.historyToggle.classList.remove("open");
      const m = ctx.models.find(x => x.id === ctx.selectedModel);
      ctx.updateCtxMeter(ctx.estimateTokens(), m?.ctx || 131072);
      ctx.refreshBudget();
      if (ctx.shouldAutoScroll(ctx.chatLog)) ctx.autoScroll(ctx.chatLog);
      ctx.input.focus();
    }

    async function deleteChat(id) {
      if (!ctx.allowChatChange()) return false;
      try {
        await apiRequest(`/v1/chats/${encodeURIComponent(id)}`, { method: "DELETE" });
      } catch (e) {
        // A chat from before this browser got the admin token was never on the server.
        if (!loadChats().find(c => c.id === id)?.onlyHere) {
          ctx.showError("Could not delete chat: " + e.message);
          return false;
        }
      }
      const chats = loadChats().filter(c => c.id !== id);
      if (searchMatches) searchMatches = searchMatches.filter(c => c.id !== id);
      saveChats(chats);
      if (ctx.currentChatId === id) {
        ctx.currentChatId = null;
        ctx.currentChatVersion = null;
      }
      renderHistoryPanel();
      return true;
    }

    function getFolderLabel(name) {
      return name || "Default";
    }

    function populateFolderSelects() {
      if (!ctx.hFolder) return;

      const saved = currentFolder;
      ctx.hFolder.innerHTML = `<option value="${ALL_FOLDERS}">All folders</option>`;
      const seen = new Set();
      for (const f of folders) {
        seen.add(f.name);
        const label = getFolderLabel(f.name);
        ctx.hFolder.insertAdjacentHTML("beforeend", `<option value="${ctx.escapeHtml(f.name)}">${ctx.escapeHtml(label)} (${f.count})</option>`);
      }
      for (const name of pendingFolders) {
        if (seen.has(name)) continue;
        seen.add(name);
        const label = getFolderLabel(name);
        ctx.hFolder.insertAdjacentHTML("beforeend", `<option value="${ctx.escapeHtml(name)}">${ctx.escapeHtml(label)} (0)</option>`);
      }
      if ([...ctx.hFolder.options].some(o => o.value === saved)) {
        ctx.hFolder.value = saved;
      } else {
        ctx.hFolder.value = ALL_FOLDERS;
        if (currentFolder !== ALL_FOLDERS) visibleLimit = PAGE_SIZE;
        currentFolder = ALL_FOLDERS;
      }

    }

    async function loadFolders() {
      const epoch = ++folderEpoch;
      try {
        const data = await apiRequest("/v1/chats/folders");
        if (epoch !== folderEpoch) return false;
        folders = data.data || [];
        populateFolderSelects();
        return true;
      } catch (e) {
        if (epoch !== folderEpoch) return false;
        console.warn("Could not load folders:", e.message);
        populateFolderSelects();
        return false;
      }
    }

    async function createFolder() {
      if (!ctx.allowChatChange()) return;
      const name = prompt("Name for the new folder:");
      if (!name || !name.trim()) return;
      const folder = name.trim();
      if (folder === ALL_FOLDERS || folder === "." || folder === "..") {
        ctx.showError("Choose a different folder name.");
        return;
      }
      if (ctx.currentChatId) {
        const moved = await moveChat(ctx.currentChatId, folder);
        if (!moved) return;
      } else if (!folders.some(f => f.name === folder)) {
        pendingFolders.add(folder);
      }
      if (currentFolder !== folder) visibleLimit = PAGE_SIZE;
      currentFolder = folder;
      populateFolderSelects();
      if (ctx.hFolder) ctx.hFolder.value = folder;
      renderHistoryPanel();
      ctx.historyPanel.classList.add("open");
      ctx.historyToggle.classList.add("open");
    }

    async function moveChat(chatId, folder) {
      if (!ctx.allowChatChange()) return false;
      let saved = null;
      try {
        saved = await apiRequest(`/v1/chats/${encodeURIComponent(chatId)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ folder }),
        });
      } catch (e) {
        console.warn("Could not move chat:", e.message);
        ctx.showError("Could not move chat: " + e.message);
        return false;
      }
      const version = noteChatVersion(chatId, saved, { persist: !localOnly });
      const chats = loadChats();
      const chat = chats.find(c => c.id === chatId);
      if (chat) {
        chat.folder = folder;
        if (version) chat.version = Math.max(validVersion(chat.version) || 0, version);
        saveChats(chats);
      }
      await loadFolders();
      if (folders.some(f => f.name === folder)) pendingFolders.delete(folder);
      renderHistoryPanel();
      return true;
    }

    function buildMoveSelect(chat) {
      const select = document.createElement("select");
      select.className = "h-move";
      select.innerHTML = `<option value="">Move to…</option>`;
      const seen = new Set();
      for (const f of folders) {
        seen.add(f.name);
        if (f.name === chat.folder) continue;
        const label = getFolderLabel(f.name);
        select.insertAdjacentHTML("beforeend", `<option value="${ctx.escapeHtml(f.name)}">${ctx.escapeHtml(label)}</option>`);
      }
      for (const name of pendingFolders) {
        if (seen.has(name) || name === chat.folder) continue;
        const label = getFolderLabel(name);
        select.insertAdjacentHTML("beforeend", `<option value="${ctx.escapeHtml(name)}">${ctx.escapeHtml(label)}</option>`);
      }
      select.insertAdjacentHTML("beforeend", `<option value="__new__">+ New folder</option>`);
      select.addEventListener("change", async (e) => {
        const value = e.target.value;
        e.target.value = "";
        if (value === "__new__") {
          const name = prompt("Name for the new folder:");
          if (!name || !name.trim()) return;
          await moveChat(chat.id, name.trim());
        } else if (value) {
          await moveChat(chat.id, value);
        }
      });
      return select;
    }

    async function exportChatMarkdown(id) {
      try {
        let text;
        if (localOnly) {
          const chat = await apiRequest(`/v1/chats/${encodeURIComponent(id)}`);
          text = [`# ${chat.title}`, ...chat.messages.map(m => `## ${m.role.charAt(0).toUpperCase()}${m.role.slice(1)}\n\n${m.content}`)].join("\n\n") + "\n";
        } else {
          const response = await ctx.request(`/v1/chats/export?chat_id=${encodeURIComponent(id)}&format=markdown`);
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          text = await response.text();
        }
        const blob = new Blob([text], { type: "text/markdown;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = `arc-llama-chat-${String(id).replace(/[^A-Za-z0-9_-]/g, "_").slice(0, 100)}.md`;
        document.body.appendChild(link);
        link.click(); link.remove(); URL.revokeObjectURL(url);
      } catch (error) {
        ctx.showError("Markdown export failed: " + error.message);
      }
    }

    async function exportChats() {
      try {
        const data = await apiRequest("/v1/chats/export");
        const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `arc-llama-chats-${new Date().toISOString().slice(0, 10)}.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      } catch (e) {
        console.warn("Could not export chats:", e.message);
        ctx.showError("Export failed: " + e.message);
      }
    }

    async function importChatsFromFile() {
      const file = ctx.hImportInput.files?.[0];
      if (!file) return;
      ctx.hImportInput.value = "";
      let body;
      try {
        const text = await file.text();
        body = JSON.parse(text);
      } catch (e) {
        ctx.showError("Import failed: invalid JSON file");
        return;
      }
      const chats = body.chats;
      if (!Array.isArray(chats)) {
        ctx.showError("Import failed: missing 'chats' array");
        return;
      }
      try {
        const data = await apiRequest("/v1/chats/import", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ chats, overwrite: false }),
        });
        await syncChatsFromServer();
        const summary = `Imported ${data.imported || 0}, skipped ${data.skipped || 0}, errors ${data.errors || 0}.`;
        if (data.errors > 0) ctx.showError(summary);
        else ctx.createMessage("system", summary);
      } catch (e) {
        ctx.showError("Import failed: " + e.message);
      }
    }
    let started = false;
    function start() {
      if (started) return;
      started = true;
          searchInput?.addEventListener("input", searchHistory);
          chatCache = loadChatsFromStorage();
          ctx.hNew?.addEventListener("click", ctx.newChat);
          if (ctx.hFolder) ctx.hFolder.addEventListener("change", () => {
            currentFolder = ctx.hFolder.value;
            visibleLimit = PAGE_SIZE;
            renderHistoryPanel();
          });
          if (ctx.hNewFolder) ctx.hNewFolder.addEventListener("click", createFolder);
          if (ctx.hExport) ctx.hExport.addEventListener("click", exportChats);
          if (ctx.hImport) ctx.hImport.addEventListener("click", () => ctx.hImportInput?.click());
          if (ctx.hImportInput) ctx.hImportInput.addEventListener("change", importChatsFromFile);
          ctx.historyToggle?.addEventListener("click", async () => {
            const open = ctx.historyPanel.classList.toggle("open");
            ctx.historyToggle.classList.toggle("open", open);
            if (!open) return;
            ctx.historyPanel.setAttribute("aria-busy", "true");
            ctx.hList.inert = true;
            try {
              await loadFolders(); await syncChatsFromServer(); renderHistoryPanel();
            } finally {
              ctx.hList.inert = false;
              ctx.historyPanel.setAttribute("aria-busy", "false");
            }
          });
    }
    return {
      getChats: () => chatCache,
      getCurrentFolder: () => currentFolder,
      trimChats,
      askServerAgain: () => { localOnly = false; },
      loadChatsFromStorage,
      loadChats,
      saveChats,
      serverChatToLocal,
      apiRequest,
      fetchServerChat,
      syncChatsFromServer,
      ensureServerChat,
      serverAppendMessages,
      generateId,
      truncateTitle,
      formatRelativeTime,
      renderHistoryPanel,
      loadChat,
      deleteChat,
      getFolderLabel,
      populateFolderSelects,
      loadFolders,
      createFolder,
      moveChat,
      buildMoveSelect,
      exportChats,
      importChatsFromFile,
      start,
    };
  };
})(window);
