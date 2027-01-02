(function (root) {
  const ArcChat = root.ArcChat = root.ArcChat || {};
  ArcChat.createRendering = function (ctx) {
    let mdRenderer = typeof marked !== "undefined" ? new marked.Renderer() : {};

    const COPY_ICON = '<svg viewBox="0 0 24 24" width="14" height="14"><path d="M16 1H4a2 2 0 0 0-2 2v14h2V3h12V1zm3 4H8a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2zm0 16H8V7h11v14z"/></svg>';
    const CHECK_ICON = '<svg viewBox="0 0 24 24" width="14" height="14"><path d="M9 16.17 4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z"/></svg>';

    async function copyText(text) {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        try {
          await navigator.clipboard.writeText(text);
          return;
        } catch (_) {
          // Fall through to execCommand fallback (e.g. non-secure HTTP LAN or denied permission).
        }
      }
      const focused = document.activeElement;
      const field = document.createElement("textarea");
      field.value = text;
      field.setAttribute("readonly", "");
      field.setAttribute("aria-hidden", "true");
      field.style.position = "fixed";
      field.style.top = "0";
      field.style.left = "0";
      field.style.pointerEvents = "none";
      field.style.fontSize = "16px";
      field.style.opacity = "0";
      document.body.appendChild(field);
      try {
        field.select();
        if (typeof field.setSelectionRange === "function") {
          field.setSelectionRange(0, field.value.length);
        }
        if (typeof document.execCommand !== "function" || !document.execCommand("copy")) {
          throw new Error("Clipboard unavailable");
        }
      } finally {
        field.remove();
        if (focused && typeof focused.focus === "function") {
          try { focused.focus({ preventScroll: true }); } catch (_) { focused.focus(); }
        }
      }
    }

    function configureMarkdown() {
      if (typeof marked !== "undefined") {
        marked.use({
          gfm: true,
          breaks: false,
          headerIds: false,
          mangle: false,
        });
      }
      mdRenderer = typeof marked !== "undefined" ? new marked.Renderer() : {};
      Object.assign(mdRenderer, {
        code(code, language) {
          const validLang = language && hljs.getLanguage(language) ? language : "plaintext";
          const highlighted = hljs.highlight(code, { language: validLang }).value;
          const langLabel = validLang === "plaintext" ? "" : `<span class="code-lang">${escapeHtml(validLang)}</span>`;
          return `<div class="code-block-wrapper">${langLabel}<pre><code class="hljs language-${escapeHtml(validLang)}">${highlighted}</code></pre><button class="copy-code-btn" title="Copy" aria-label="Copy code">${COPY_ICON}</button></div>`;
        },
        blockquote(quote) {
          return `<blockquote>${quote}</blockquote>`;
        },
        html(text) {
          return escapeHtml(text);
        },
        link(href, title, text) {
          return ArcMarkdownSafety.link(href, title, text);
        },
        image(href, title, text) {
          return ArcMarkdownSafety.image(href, title, text);
        },
      });
    }
    function attachCopyButtons(root) {
      for (const btn of root.querySelectorAll(".copy-code-btn")) {
        let resetTimer = null;
        let seq = 0;
        btn.addEventListener("click", async () => {
          const code = btn.closest(".code-block-wrapper")?.querySelector("code");
          const text = code ? code.textContent : "";
          const mine = ++seq;
          if (resetTimer) { clearTimeout(resetTimer); resetTimer = null; }
          let copied = false;
          let err = null;
          try {
            await copyText(text);
            copied = true;
          } catch (e) {
            err = e;
          }
          if (mine !== seq) return;
          if (copied) {
            btn.classList.remove("copy-failed");
            btn.classList.add("copied");
            btn.title = "Copied";
            btn.setAttribute("aria-label", "Copied");
            btn.innerHTML = CHECK_ICON;
          } else {
            console.warn("Copy failed", err);
            btn.classList.remove("copied");
            btn.classList.add("copy-failed");
            btn.title = "Copy failed";
            btn.setAttribute("aria-label", "Copy failed");
            btn.textContent = "Copy failed";
          }
          resetTimer = setTimeout(() => {
            if (mine !== seq) return;
            resetTimer = null;
            btn.classList.remove("copied", "copy-failed");
            btn.title = "Copy";
            btn.setAttribute("aria-label", "Copy code");
            btn.innerHTML = COPY_ICON;
          }, 1500);
        });
      }
    }

    function createMessage(role, text = "") {
      if (ctx.emptyState) ctx.emptyState.style.display = "none";
      const div = document.createElement("div");
      div.className = "message " + role;
      const roleLabel = document.createElement("div");
      roleLabel.className = "role";
      roleLabel.textContent = role === "user" ? "You" : role === "system" ? "System" : "Assistant";
      div.appendChild(roleLabel);
      if (role === "assistant") {
        const thinkingBlock = document.createElement("div");
        thinkingBlock.className = "thinking-block";
        thinkingBlock.style.display = "none";
        const thinkingToggle = document.createElement("div");
        thinkingToggle.className = "thinking-toggle";
        thinkingToggle.innerHTML = '<span class="chevron">▶</span><span>Thinking</span>';
        thinkingToggle.addEventListener("click", () => {
          thinkingToggle.classList.toggle("open");
          thinkingContent.classList.toggle("open");
        });
        const thinkingContent = document.createElement("div");
        thinkingContent.className = "thinking-content";
        thinkingBlock.appendChild(thinkingToggle);
        thinkingBlock.appendChild(thinkingContent);
        div.appendChild(thinkingBlock);
      }
      const content = document.createElement("div");
      content.className = "content";
      content.textContent = text;
      div.appendChild(content);
      if (role === "assistant") {
        const copy = document.createElement("button");
        copy.type = "button";
        copy.className = "copy-reply";
        copy.textContent = "Copy";
        copy.setAttribute("aria-label", "Copy whole reply");
        let resetTimer = null;
        let seq = 0;
        copy.addEventListener("click", async () => {
          const text = content.dataset.markdown ?? content.textContent ?? "";
          const mine = ++seq;
          if (resetTimer) { clearTimeout(resetTimer); resetTimer = null; }
          let copied = false;
          try {
            await copyText(text);
            copied = true;
          } catch (_) {}
          if (mine !== seq) return;
          copy.textContent = copied ? "Copied" : "Copy failed";
          resetTimer = setTimeout(() => {
            if (mine !== seq) return;
            resetTimer = null;
            copy.textContent = "Copy";
          }, 1500);
        });
        div.appendChild(copy);
      }
      ctx.chatLog.appendChild(div);
      if (ctx.shouldAutoScroll(ctx.chatLog)) ctx.autoScroll(ctx.chatLog);
      return { div, content };
    }

    function showError(text) {
      const { content } = createMessage("error", text);
      content.parentElement.classList.add("error-card");
      content.parentElement.querySelector(".role").textContent = "Error";
    }

    function parseThinking(text) {
      const tail = text.slice(-15);
      const lastLt = tail.lastIndexOf("<");
      if (lastLt !== -1) {
        const afterLt = tail.slice(lastLt);
        const possible = ["<think>", "<thinking>", "</think>", "</thinking>"];
        for (const tag of possible) {
          if (tag.startsWith(afterLt) && afterLt.length < tag.length) {
            return { thinking: "", content: text, hasPartialTag: true };
          }
        }
      }
      let thinking = "";
      let content = text;
      const thinkMatches = [...text.matchAll(/<think>([\s\S]*?)<\/think>/g)];
      // Reasoning arrives in small SSE deltas. Preserve the model's whitespace;
      // adding a newline for every delta turns normal prose into a column.
      for (const m of thinkMatches) thinking += m[1];
      content = content.replace(/<think>[\s\S]*?<\/think>/g, "");
      const thinkingMatches = [...text.matchAll(/<thinking>([\s\S]*?)<\/thinking>/g)];
      for (const m of thinkingMatches) thinking += m[1];
      content = content.replace(/<thinking>[\s\S]*?<\/thinking>/g, "");
      const unclosedThink = content.match(/<think>([\s\S]*)$/);
      const unclosedThinking = content.match(/<thinking>([\s\S]*)$/);
      if (unclosedThink) {
        thinking += unclosedThink[1];
        content = content.replace(/<think>[\s\S]*$/, "");
      } else if (unclosedThinking) {
        thinking += unclosedThinking[1];
        content = content.replace(/<thinking>[\s\S]*$/, "");
      }
      return { thinking: thinking.trim(), content: content.trimEnd(), hasPartialTag: false };
    }

    function appendChunk(container, text) {
      if (!text) return;
      const last = container.lastChild;
      if (last && last.nodeType === 3 && typeof last.appendData === "function") {
        last.appendData(text);
      } else {
        container.appendChild(document.createTextNode(text));
      }
    }

    function renderMarkdown(container, text) {
      container.dataset.markdown = text;
      if (typeof marked === "undefined" || typeof hljs === "undefined") {
        container.textContent = text;
        return;
      }
      const raw = text
        .replace(/<think>[\s\S]*?<\/think>/g, "")
        .replace(/<thinking>[\s\S]*?<\/thinking>/g, "")
        .replace(/[\n\r]+$/, "")
        .trimEnd();
      try {
        let html = marked.parse(raw, { renderer: mdRenderer });
        html = html.replace(/<p>\s*<\/p>/g, "").replace(/<p><br\s*\/?><\/p>/g, "");
        container.innerHTML = html;
        attachCopyButtons(container);
      } catch (e) {
        console.warn("Markdown render failed, falling back to plain text", e);
        container.textContent = text;
      }
    }

    function escapeHtml(s) {
      return ArcMarkdownSafety.escapeHtml(s);
    }

    function renderThinking(messageDiv, thinkingText) {
      const thinkingBlock = messageDiv.querySelector(".thinking-block");
      if (!thinkingBlock) return;
      const thinkingContent = thinkingBlock.querySelector(".thinking-content");
      const trimmed = String(thinkingText || "").trim();
      thinkingContent.textContent = trimmed;
      thinkingBlock.style.display = trimmed ? "" : "none";
    }
    let started = false;
    function start() {
      if (started) return;
      started = true;
      configureMarkdown();
    }
    return { attachCopyButtons, createMessage, showError, parseThinking, createThinkingParser, appendChunk, renderMarkdown, escapeHtml, renderThinking, start };
  };

  function createThinkingParser() {
    let thinking = "";
    let content = "";
    let inTag = null;
    let pending = "";
    let charsScanned = 0;
    let thinkingHasNonWs = false;
    let contentHasNonWs = false;

    function appendThinking(text) {
      if (!text) return;
      thinking += text;
      if (!thinkingHasNonWs && /\S/.test(text)) thinkingHasNonWs = true;
    }

    function appendContent(text) {
      if (!text) return;
      content += text;
      if (!contentHasNonWs && /\S/.test(text)) contentHasNonWs = true;
    }

    function pushReasoning(chunk) {
      if (!chunk) return { thinkingDelta: "", contentDelta: "", hasPartialTag: pending.length > 0 };
      const s = String(chunk);
      charsScanned += s.length;
      appendThinking(s);
      return { thinkingDelta: s, contentDelta: "", hasPartialTag: pending.length > 0 };
    }

    function pushContent(chunk) {
      if (!chunk) return { thinkingDelta: "", contentDelta: "", hasPartialTag: pending.length > 0 };
      const buf = pending + String(chunk);
      pending = "";
      charsScanned += buf.length;
      let tDelta = "";
      let cDelta = "";
      let pos = 0;

      function emit(text) {
        if (!text) return;
        if (inTag) {
          appendThinking(text);
          tDelta += text;
        } else {
          appendContent(text);
          cDelta += text;
        }
      }

      while (pos < buf.length) {
        const lt = buf.indexOf("<", pos);
        if (lt === -1) {
          emit(buf.slice(pos));
          break;
        }
        if (lt > pos) {
          emit(buf.slice(pos, lt));
          pos = lt;
        }
        const targets = inTag === "think"
          ? ["</think>"]
          : inTag === "thinking"
            ? ["</thinking>"]
            : ["<think>", "<thinking>"];
        const remLen = buf.length - pos;
        let matched = null;
        let partial = false;
        for (const tag of targets) {
          if (remLen >= tag.length) {
            if (buf.startsWith(tag, pos)) {
              matched = tag;
              break;
            }
          } else if (tag.startsWith(buf.slice(pos))) {
            partial = true;
          }
        }
        if (matched) {
          inTag = inTag ? null : (matched === "<thinking>" ? "thinking" : "think");
          pos += matched.length;
        } else if (partial) {
          pending = buf.slice(pos);
          break;
        } else {
          const nextLt = buf.indexOf("<", pos + 1);
          if (nextLt === -1) {
            emit(buf.slice(pos));
            break;
          }
          emit(buf.slice(pos, nextLt));
          pos = nextLt;
        }
      }
      return { thinkingDelta: tDelta, contentDelta: cDelta, hasPartialTag: pending.length > 0 };
    }

    function snapshot() {
      return { thinking: thinking.trim(), content: content.trimEnd(), hasPartialTag: pending.length > 0 };
    }

    function finalize() {
      if (pending) {
        if (inTag) appendThinking(pending);
        else appendContent(pending);
        pending = "";
      }
      return { thinking: thinking.trim(), content: content.trimEnd(), hasPartialTag: false };
    }

    return {
      pushReasoning,
      pushContent,
      snapshot,
      finalize,
      hasThinking: () => thinkingHasNonWs,
      hasContent: () => contentHasNonWs,
      inThinking: () => inTag !== null,
      hasPartialTag: () => pending.length > 0,
      stats: () => ({ charsScanned }),
    };
  }

  ArcChat.createThinkingParser = createThinkingParser;
})(window);
