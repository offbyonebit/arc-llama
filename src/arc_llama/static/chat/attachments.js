(function (root) {
  const ArcChat = root.ArcChat = root.ArcChat || {};
  ArcChat.createAttachments = function (ctx) {
    const IMAGE_LIMIT_BYTES = 10 * 1024 * 1024;
    const IMAGE_MAX_DIMENSION = 2048;
    const IMAGE_JPEG_QUALITY = 0.85;
    const TEXT_EXTENSIONS = new Set([
      ".txt", ".md", ".py", ".json", ".yaml", ".yml", ".csv",
      ".js", ".jsx", ".ts", ".tsx", ".html", ".css", ".xml", ".toml", ".ini", ".log",
      ".sh", ".ps1", ".bat", ".sql", ".java", ".c", ".h", ".cpp", ".rs", ".go",
    ]);
    let attachments = [];
    function isTextFile(file) {
      if (file.type.startsWith("text/")) return true;
      const name = file.name.toLowerCase();
      for (const ext of TEXT_EXTENSIONS) {
        if (name.endsWith(ext)) return true;
      }
      return false;
    }

    function isPdfFile(file) {
      return file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
    }

    function isOfficeFile(file) {
      return /\.(docx|xlsx|pptx)$/i.test(file.name);
    }

    function generateAttachmentId() {
      if (typeof crypto !== "undefined" && crypto.randomUUID) return crypto.randomUUID();
      return Date.now().toString(36) + Math.random().toString(36).slice(2);
    }

    function renderAttachments() {
      ctx.attachmentStrip.innerHTML = "";
      if (attachments.length === 0) return;
      for (const a of attachments) {
        const chip = document.createElement("div");
        chip.className = "attachment-chip" + (a.error ? " error" : a.processing ? " processing" : "");
        chip.dataset.id = a.id;
        if (a.error) { chip.title = a.error; chip.setAttribute("aria-label", `${a.file.name}: ${a.error}`); }
        const ICON_CLIP = '<svg viewBox="0 0 24 24" width="14" height="14"><path d="M16.5 6v11.5c0 2.485-2.015 4.5-4.5 4.5S7.5 19.985 7.5 17.5V5c0-1.657 1.343-3 3-3s3 1.343 3 3v12.5c0 .828-.672 1.5-1.5 1.5s-1.5-.672-1.5-1.5V6h-2v11.5c0 1.933 1.567 3.5 3.5 3.5s3.5-1.567 3.5-3.5V5c0-2.761-2.239-5-5-5S5 2.239 5 5v12.5c0 3.59 2.91 6.5 6.5 6.5s6.5-2.91 6.5-6.5V6h-2z"/></svg>';
        const ICON_CLOSE = '<svg viewBox="0 0 24 24" width="14" height="14"><path d="M19 6.41 17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/></svg>';
        const icon = a.processing ? '<span class="spinner"></span>'
                     : a.error ? '<span>!</span>'
                     : `<span class="attachment-icon">${ICON_CLIP}</span>`;
        const errorHtml = a.error ? `<span class="attachment-error">${ctx.escapeHtml(a.error)}</span>` : "";
        chip.innerHTML = `
          <div class="attachment-chip-row">
            ${icon}
            <span class="filename" title="${ctx.escapeHtml(a.file.name)}">${ctx.escapeHtml(a.file.name)}</span>
            <button class="remove" aria-label="Remove attachment">${ICON_CLOSE}</button>
          </div>
          ${errorHtml}
        `;
        chip.querySelector(".remove").addEventListener("click", () => removeAttachment(a.id));
        ctx.attachmentStrip.appendChild(chip);
      }
    }

    function addAttachment(file) {
      const id = generateAttachmentId();
      const a = { id, file, text: "", processing: true, error: "" };
      attachments.push(a);
      renderAttachments();
      processAttachment(a).finally(() => { renderAttachments(); ctx.refreshBudget(); });
    }

    function isImageFile(file) {
      return (file.type || "").startsWith("image/");
    }

    function imageHasTransparency(drawCtx, width, height) {
      const data = drawCtx.getImageData(0, 0, width, height).data;
      for (let i = 3; i < data.length; i += 4) {
        if (data[i] < 255) return true;
      }
      return false;
    }

    async function encodeImageForChat(file) {
      const url = URL.createObjectURL(file);
      try {
        const img = new Image();
        await new Promise((resolve, reject) => {
          img.onload = resolve;
          img.onerror = () => reject(new Error("Could not read image"));
          img.src = url;
        });
        const width = img.naturalWidth;
        const height = img.naturalHeight;
        if (!width || !height) throw new Error("Could not read image");
        const longest = Math.max(width, height);
        const scale = longest > IMAGE_MAX_DIMENSION ? IMAGE_MAX_DIMENSION / longest : 1;
        const targetWidth = Math.max(1, Math.round(width * scale));
        const targetHeight = Math.max(1, Math.round(height * scale));
        const canvas = document.createElement("canvas");
        canvas.width = targetWidth;
        canvas.height = targetHeight;
        const drawCtx = canvas.getContext("2d");
        if (!drawCtx) throw new Error("Could not read image");
        drawCtx.drawImage(img, 0, 0, targetWidth, targetHeight);
        const transparent = file.type !== "image/jpeg" && imageHasTransparency(drawCtx, targetWidth, targetHeight);
        return transparent
          ? canvas.toDataURL("image/png")
          : canvas.toDataURL("image/jpeg", IMAGE_JPEG_QUALITY);
      } finally {
        URL.revokeObjectURL(url);
      }
    }

    async function processAttachment(a) {
      try {
        if (isImageFile(a.file)) {
          if (!ctx.modelCanSeeImages(ctx.selectedModel)) {
            const msg = typeof ctx.imageUnsupportedMessage === "function"
              ? ctx.imageUnsupportedMessage(ctx.selectedModel)
              : "This model cannot read images";
            throw new Error(msg);
          }
          if (a.file.size > IMAGE_LIMIT_BYTES) throw new Error("Image is larger than 10 MB");
          a.image = await encodeImageForChat(a.file);
          a.text = "";
        } else if (isOfficeFile(a.file)) {
          if (a.file.size > 50 * 1024 * 1024) throw new Error("Document is larger than 50 MB");
          const form = new FormData();
          form.append("file", a.file);
          const response = await ctx.request("/admin/parse-document", {
            method: "POST", headers: ctx.authHeaders(), body: form,
          });
          const data = await response.json().catch(() => ({}));
          if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
          a.text = data.text || "";
          if (!a.text.trim()) throw new Error("This document has no readable text.");
        } else if (isPdfFile(a.file)) {
          const form = new FormData();
          form.append("file", a.file);
          const r = await ctx.request("/admin/parse-pdf", {
            method: "POST",
            headers: ctx.authHeaders(),
            body: form,
          });
          const data = await r.json().catch(() => ({}));
          if (!r.ok) throw new Error(data.detail || `HTTP ${r.status}`);
          a.text = data.text || "";
          if (!a.text.trim()) throw new Error("This PDF is pictures only. Attach the pages as images.");
        } else if (isTextFile(a.file)) {
          a.text = await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(String(reader.result || ""));
            reader.onerror = () => reject(new Error("Could not read file"));
            reader.readAsText(a.file);
          });
          if (!a.text.trim()) throw new Error("This file has no readable text.");
        } else {
          throw new Error("Unsupported file type");
        }
        a.error = "";
      } catch (e) {
        a.error = e.message;
        a.text = "";
      } finally {
        a.processing = false;
      }
    }

    function removeAttachment(id) {
      attachments = attachments.filter(a => a.id !== id);
      renderAttachments();
    }

    function clearAttachments() {
      attachments = [];
      renderAttachments();
    }

    function buildAttachmentText() {
      const parts = [];
      for (const a of attachments) {
        if (a.error || a.processing) continue;
        if (a.image) { parts.push(`[Image: ${a.file.name}]`); continue; }
        if (!a.text || !a.text.trim()) continue;
        parts.push(`[Attachment: ${a.file.name}]\n${a.text.trim()}`);
      }
      return parts.join("\n\n");
    }

    function hasReadyAttachments() {
      return attachments.some(a => !a.processing && !a.error && (a.image || Boolean(a.text && a.text.trim())));
    }

    function hasProcessingAttachments() {
      return attachments.some(a => a.processing);
    }

    function hasFailedAttachments() {
      return attachments.some(a => !a.processing && Boolean(a.error));
    }

    function getFailedAttachments() {
      return attachments.filter(a => !a.processing && Boolean(a.error));
    }
    const BASE_ACCEPT_TYPES = [".pdf", ".docx", ".xlsx", ".pptx", ...TEXT_EXTENSIONS, "text/plain", "application/pdf"];
    let allowImages = true;
    function syncAcceptAttribute() {
      if (!ctx.pdfInput) return;
      const list = allowImages ? [...BASE_ACCEPT_TYPES, "image/*"] : BASE_ACCEPT_TYPES;
      ctx.pdfInput.accept = [...new Set(list)].join(",");
    }
    function setAcceptImages(allow) {
      allowImages = allow !== false;
      syncAcceptAttribute();
    }
    let started = false;
    function start() {
      if (started) return;
      started = true;
          syncAcceptAttribute();
          ctx.input?.addEventListener("paste", (event) => {
            const images = Array.from(event.clipboardData?.items || [])
              .filter(item => item.kind === "file" && item.type.startsWith("image/"))
              .map(item => item.getAsFile()).filter(Boolean);
            if (!images.length) return;
            event.preventDefault();
            for (const image of images) addAttachment(image);
          });
          ctx.attachButton?.addEventListener("click", () => ctx.pdfInput?.click());
          ctx.pdfInput?.addEventListener("change", () => { const files = Array.from(ctx.pdfInput.files || []); ctx.pdfInput.value = ""; for (const file of files) addAttachment(file); });
          ctx.inputWrap?.addEventListener("dragover", (e) => { e.preventDefault(); e.stopPropagation(); ctx.inputWrap.style.borderColor = "var(--accent-bright)"; });
          ctx.inputWrap?.addEventListener("dragleave", (e) => { e.preventDefault(); e.stopPropagation(); ctx.inputWrap.style.borderColor = ""; });
          ctx.inputWrap?.addEventListener("drop", (e) => { e.preventDefault(); e.stopPropagation(); ctx.inputWrap.style.borderColor = ""; for (const file of Array.from(e.dataTransfer?.files || [])) addAttachment(file); });
    }
    return { getItems: () => attachments.slice(), isTextFile, isPdfFile, generateAttachmentId, renderAttachments, addAttachment, isImageFile, processAttachment, removeAttachment, clearAttachments, buildAttachmentText, hasReadyAttachments, hasProcessingAttachments, hasFailedAttachments, getFailedAttachments, setAcceptImages, start };
  };
})(window);
