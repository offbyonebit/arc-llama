// MCP server status and retry controller for the System page.
window.ArcDashboard = window.ArcDashboard || {};
window.ArcDashboard.createMcpController = function createMcpController({
  document: doc, request, authHeaders, makeButton,
}) {
  let serverList = null;
  let pollTimer = null;
  let startPromise = null;

  const STATUS_LABELS = {
    pending: "Starting",
    starting: "Starting",
    ready: "Ready",
    error: "Failed",
    stopped: "Stopped",
  };

  function statusClass(status) {
    if (status === "error") return "error";
    if (status === "ready") return "ready";
    return "warn";
  }

  function clearTimer() {
    if (pollTimer !== null) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  function schedulePoll() {
    clearTimer();
    const busy = Array.isArray(serverList) && serverList.some(
      (s) => s.status === "pending" || s.status === "starting",
    );
    if (busy) {
      pollTimer = setTimeout(() => { void poll(); }, 1500);
    }
  }

  async function retryServer(name, buttonEl) {
    if (buttonEl) {
      buttonEl.disabled = true;
      buttonEl.textContent = "Retrying…";
    }
    try {
      const response = await request(`/admin/mcp/${encodeURIComponent(name)}/retry`, {
        method: "POST",
        headers: authHeaders(),
      });
      if (!response.ok) throw new Error(`status ${response.status}`);
      const data = await response.json();
      serverList = data.servers || [];
      render();
      schedulePoll();
    } catch (_) {
      if (buttonEl) {
        buttonEl.disabled = false;
        buttonEl.textContent = "Retry";
      }
    }
  }

  function createCard(server) {
    const card = doc.createElement("article");
    card.className = "plugin-card";

    const body = doc.createElement("div");
    body.className = "plugin-card-main";

    const title = doc.createElement("h3");
    title.textContent = server.name || "Unnamed server";
    body.appendChild(title);

    if (server.error) {
      const errorEl = doc.createElement("p");
      errorEl.className = "plugin-error";
      errorEl.textContent = server.error;
      body.appendChild(errorEl);
    }

    const toolCount = Array.isArray(server.tools) ? server.tools.length : 0;
    const metaParts = [];
    if (server.status === "ready") {
      metaParts.push(`${toolCount} tool${toolCount === 1 ? "" : "s"}`);
    } else if (server.status === "pending" || server.status === "starting") {
      metaParts.push("Starting in background…");
    }
    if (server.command) metaParts.push(String(server.command));
    if (metaParts.length) {
      const meta = doc.createElement("p");
      meta.className = "plugin-meta";
      meta.textContent = metaParts.join(" · ");
      body.appendChild(meta);
    }

    const side = doc.createElement("div");
    side.className = "plugin-card-side";

    const pill = doc.createElement("span");
    pill.className = `status-pill ${statusClass(server.status)}`;
    pill.textContent = STATUS_LABELS[server.status] || "Starting";
    side.appendChild(pill);

    if (server.status === "error" || server.status === "stopped") {
      const btn = makeButton("Retry", "secondary", () => { void retryServer(server.name, btn); });
      side.appendChild(btn);
    }

    card.append(body, side);
    return card;
  }

  function render() {
    const list = doc.querySelector("#mcp-list");
    if (!list || serverList == null) return;
    list.replaceChildren();
    if (!serverList.length) {
      const empty = doc.createElement("p");
      empty.className = "plugin-empty";
      empty.textContent = "No MCP servers configured in Arc Llama settings.";
      list.appendChild(empty);
      return;
    }
    for (const server of serverList) list.appendChild(createCard(server));
  }

  async function poll() {
    try {
      const response = await request("/admin/mcp", { headers: authHeaders() });
      if (!response.ok) throw new Error(`status ${response.status}`);
      const data = await response.json();
      serverList = data.servers || [];
      render();
      schedulePoll();
    } catch (_) {
      // Keep whatever was shown before; status is best-effort.
    }
  }

  return {
    start() {
      if (startPromise) return startPromise;
      startPromise = poll();
      return startPromise;
    },
    poll,
    render,
  };
};
