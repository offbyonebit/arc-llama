"""Fast checks for the packaged, dependency-free browser UI."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).parent.parent / "src" / "arc_llama" / "static"


def test_brand_logo_is_referenced_accessibly_on_both_surfaces() -> None:
    for name in ("index.html", "chat.html"):
        html = (STATIC / name).read_text(encoding="utf-8")
        assert 'class="brand-logo"' in html
        assert "/assets/arc-llama-logo.png?v=" in html
        assert 'alt="Arc Llama logo"' in html

    logo = STATIC / "assets" / "arc-llama-logo.png"
    assert logo.is_file()
    assert logo.stat().st_size > 0
    assert (STATIC / "assets" / "arc-llama-logo-dark.png").is_file()


def test_dashboard_components_load_before_coordinator_and_start_explicitly() -> None:
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    library = (STATIC / "dashboard" / "library.js").read_text(encoding="utf-8")
    measurements = (STATIC / "dashboard" / "measurements.js").read_text(encoding="utf-8")
    plugins = (STATIC / "dashboard" / "plugins.js").read_text(encoding="utf-8")
    integration = (STATIC / "dashboard" / "integration.js").read_text(encoding="utf-8")

    assert (
        html.index("dashboard/library.js")
        < html.index("dashboard/measurements.js")
        < html.index("dashboard/plugins.js")
        < html.index("dashboard/integration.js")
        < html.index("/app.js")
    )
    assert "createLibraryController" in library and "createMeasurementsController" in measurements
    assert "createPluginsController" in plugins and "createIntegrationController" in integration
    assert "window.ArcDashboard.createLibraryController" in app
    assert "window.ArcDashboard.createMeasurementsController" in app
    assert "window.ArcDashboard.createPluginsController" in app
    assert "window.ArcDashboard.createIntegrationController" in app
    assert "libraryController.start()" in app
    assert "measurementsController.start()" in app
    # Neither component performs requests or starts timers while being loaded.
    assert "setInterval" not in library.split("createLibraryController", 1)[0]
    assert "setInterval" not in measurements.split("createMeasurementsController", 1)[0]


def test_theme_toggle_and_persistent_theme_are_present_on_both_surfaces() -> None:
    for name, script in (("index.html", "app.js"), ("chat.html", "chat.js")):
        html = (STATIC / name).read_text(encoding="utf-8")
        js = (STATIC / script).read_text(encoding="utf-8")
        assert 'id="theme-toggle"' in html
        assert "arc-llama-theme" in js
        assert "dataset.theme" in js


def test_assistant_bubbles_do_not_use_the_stray_accent_rule() -> None:
    css = (STATIC / "chat.css").read_text(encoding="utf-8")
    assert "border-left: 3px solid var(--accent)" not in css
    assert ".message.assistant" in css


def test_advanced_details_state_is_preserved_across_model_rerenders() -> None:
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "const openDetailModels = new Set()" in js
    assert "details.open = openDetailModels.has(model.name)" in js
    assert 'details.addEventListener("toggle"' in js


NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
@pytest.mark.parametrize("script", sorted(STATIC.rglob("*.js")))
def test_javascript_syntax(script: Path):
    completed = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


# ---------------------------------------------------------------------------
# Scan feedback: loading state, progress, and restoration
# ---------------------------------------------------------------------------


def test_scan_status_region_is_present_and_live():
    """The dashboard ships an accessible, polite scan status region."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")

    assert 'id="scan-status"' in html
    assert 'id="scan-status-text"' in html
    assert 'id="scan-progress"' in html
    assert 'role="status"' in html
    assert 'aria-live="polite"' in html


def test_scan_button_relabels_and_disables_immediately():
    js = (STATIC / "app.js").read_text(encoding="utf-8")

    # The busy and idle labels are named constants so status wording,
    # button label, and tests cannot drift apart.
    assert 'const SCAN_LABEL_IDLE = "Scan for models"' in js
    assert 'const SCAN_LABEL_BUSY = "Scanning…"' in js
    # Loading state is applied before the request is awaited.
    assert "buttonNode.disabled = true" in js
    assert 'buttonNode.setAttribute("aria-busy", "true")' in js
    assert "buttonNode.textContent = SCAN_LABEL_BUSY" in js
    assert js.index("buttonNode.textContent = SCAN_LABEL_BUSY") < js.index(
        'await fetch("/admin/scan"'
    )


def test_scan_shows_honest_indeterminate_progress():
    """The backend exposes no percentage, so the UI shows an indeterminate bar."""
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    html = (STATIC / "index.html").read_text(encoding="utf-8")

    # Honest wording: no invented percentage in the status copy or markup.
    assert "%" not in html.split('id="scan-status"')[1].split("</div>")[0]
    assert "%" not in js.split("Scanning your folders")[1].split('"')[0]
    # The progress element is an indeterminate bar driven by a CSS animation;
    # no JS ever sets a percentage width on it.
    assert ".scan-progress" in css
    assert "animation" in css
    assert "scan-progress-slide" in css
    assert "scanProgress" not in js.replace("scan-progress", "")


def test_scan_reports_success_and_error_then_restores_button_in_finally():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    scan_body = js[js.index("async function scanModels") : js.index("async function stopAll")]

    # Success path reports what the scan found via the live region.
    assert "Scan finished:" in scan_body
    assert "no new models found" in scan_body
    # Error path explains the failure via the live region.
    assert "Scan failed:" in scan_body
    assert "Check your scan folders and try again" in scan_body
    # Restoration happens in finally, covering success and failure alike.
    finally_body = scan_body[scan_body.index("finally") :]
    assert "scanning = false" in finally_body
    assert "buttonNode.disabled = false" in finally_body
    assert "buttonNode.textContent = SCAN_LABEL_IDLE" in finally_body


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_scan_button_lifecycle_under_stubbed_dom():
    """Drive scanModels through success and failure with a minimal DOM stub and
    prove the button and its aria-busy attribute are restored either way."""
    app = STATIC / "app.js"
    program = f"""
      const fs = require("fs");
      const calls = [];
      let responses = [];
      const elements = new Map();
      function el(id) {{
        if (!elements.has(id)) {{
          elements.set(id, {{
            id,
            disabled: false,
            textContent: "",
            hidden: true,
            innerHTML: "",
            className: "",
            attributes: {{}},
            classList: {{ toggle() {{}}, add() {{}}, remove() {{}} }},
            setAttribute(name, value) {{ this.attributes[name] = value; }},
            removeAttribute(name) {{ delete this.attributes[name]; }},
            querySelector() {{ return el(id + "-child-" + elements.size); }},
            replaceChildren() {{}},
            append() {{}},
            appendChild() {{}},
            addEventListener() {{}},
          }});
        }}
        return elements.get(id);
      }}
      const scanButton = el("scan");
      scanButton.textContent = "Scan for models";
      const statusText = el("scan-status-text");
      globalThis.window = globalThis;
      globalThis.navigator = {{ platform: "linux" }};
      globalThis.document = {{
        querySelector: (sel) => el(sel.slice(1)),
        createElement: () => el("created-" + elements.size),
      }};
      globalThis.fetch = async (url, init) => {{
        calls.push({{ url, init, method: init?.method || "GET" }});
        const next = responses.shift();
        if (next instanceof Error) throw next;
        return {{ ok: next.ok, status: next.status, json: async () => next.body }};
      }};
      for (const component of ["library.js", "measurements.js", "plugins.js", "integration.js"]) {{
        const path = {json.dumps(str(STATIC / "dashboard"))} + "/" + component;
        (0, eval)(fs.readFileSync(path, "utf8"));
      }}
      const source = fs.readFileSync({json.dumps(str(app))}, "utf8");
      // Evaluate definitions only: cut before the DOM event wiring and the
      // top-level init IIFE, which need a fuller browser environment.
      const cut = source.indexOf("// Dashboard event binding and bootstrap.");
      (0, eval)(source.slice(0, cut));

      (async () => {{
        const scanRequest = async () => {{
          scanButton.disabled = false;
          scanButton.textContent = "Scan for models";
          delete scanButton.attributes["aria-busy"];
          await scanModels();
          return {{
            disabledAfter: scanButton.disabled,
            labelAfter: scanButton.textContent,
            ariaBusyAfter: scanButton.attributes["aria-busy"] || null,
            statusAfter: statusText.textContent,
          }};
        }};
        // Success: scan finds one model, then the status refresh fails
        // harmlessly (fetchStatus swallows its own errors).
        responses = [
          {{ ok: true, status: 200, body: {{ found: 2, added: ["model-a"] }} }},
          {{ ok: false, status: 503, body: {{}} }},
        ];
        const success = await scanRequest();
        // Error: the scan request itself rejects.
        responses = [new Error("Scan failed (500)"), {{ ok: false, status: 503, body: {{}} }}];
        const failure = await scanRequest();
        process.stdout.write(JSON.stringify({{ success, failure, calls }}));
      }})().catch((err) => {{
        console.error(err);
        process.exit(1);
      }});
    """
    completed = subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True)
    result = json.loads(completed.stdout)
    scan_calls = [c for c in result["calls"] if c["url"] == "/admin/scan"]
    assert len(scan_calls) == 2
    assert all(c["method"] == "POST" for c in scan_calls)
    assert result["success"]["statusAfter"].startswith("Scan finished: found 2, added 1 model.")
    assert result["failure"]["statusAfter"].startswith("Scan failed:")
    for phase in ("success", "failure"):
        assert result[phase]["disabledAfter"] is False
        assert result[phase]["labelAfter"] == "Scan for models"
        assert result[phase]["ariaBusyAfter"] is None


# ---------------------------------------------------------------------------
# Punctuation: no Unicode em dashes in user-visible static UI text
# ---------------------------------------------------------------------------

EM_DASH = "—"


@pytest.mark.parametrize(
    "filename",
    [
        "index.html",
        "app.js",
        "dashboard/library.js",
        "dashboard/measurements.js",
        "chat.html",
        "chat.js",
        "chat/history.js",
        "chat/compaction.js",
        "chat/attachments.js",
        "chat/settings.js",
        "chat/work.js",
        "chat/work.css",
        "chat/rendering.js",
        "style.css",
        "chat.css",
    ],
)
def test_no_em_dashes_in_user_visible_ui_text(filename: str):
    content = (STATIC / filename).read_text(encoding="utf-8")
    offending = [i for i, ch in enumerate(content) if ch == EM_DASH]
    assert not offending, (
        f"{filename} contains Unicode em dash characters at offsets {offending[:8]}; "
        "use commas, colons, or a normal hyphen in user-visible text"
    )


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_markdown_url_policy_blocks_script_protocols():
    helper = STATIC / "markdown_safety.js"
    program = f"""
      const safety = require({json.dumps(str(helper))});
      const result = {{
        javascript: safety.safeUrl('javascript:alert(1)'),
        encodedControl: safety.safeUrl('java\\u0000script:alert(1)'),
        data: safety.safeUrl('data:text/html,<script>alert(1)</script>'),
        https: safety.safeUrl('https://example.com/path'),
        relative: safety.safeUrl('/docs'),
        unsafeLink: safety.link('javascript:alert(1)', null, 'click'),
      }};
      process.stdout.write(JSON.stringify(result));
    """
    completed = subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True)
    result = json.loads(completed.stdout)
    assert result["javascript"] is None
    assert result["encodedControl"] is None
    assert result["data"] is None
    assert result["https"] == "https://example.com/path"
    assert result["relative"] == "/docs"
    assert "href" not in result["unsafeLink"]


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_markdown_links_open_in_new_tab_except_anchors_and_mailto():
    helper = STATIC / "markdown_safety.js"
    program = f"""
      const safety = require({json.dumps(str(helper))});
      const result = {{
        https: safety.link('https://example.com/a', 'Docs', 'ext'),
        protocolRelative: safety.link('//other.site/path', null, 'proto'),
        rootPath: safety.link('/home/x', null, 'path'),
        anchor: safety.link('#heading', null, 'sec'),
        anchorTrimmed: safety.link('  #heading  ', null, 'sec2'),
        mailto: safety.link('mailto:a@b.test', null, 'mail'),
        mailtoUpper: safety.link('MAILTO:a@b.test', null, 'MAIL'),
        unsafe: safety.link('javascript:alert(1)', null, 'bad'),
        openNull: safety.opensInNewTab(null),
        openTrimAnchor: safety.opensInNewTab('  #heading '),
        openTrimMailto: safety.opensInNewTab('  MAILTO:a@b.test '),
        openProto: safety.opensInNewTab('//other.site/path'),
      }};
      process.stdout.write(JSON.stringify(result));
    """
    completed = subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True)
    result = json.loads(completed.stdout)
    for key in ("https", "protocolRelative", "rootPath"):
        assert 'target="_blank"' in result[key], (key, result[key])
        assert 'rel="noopener noreferrer"' in result[key], (key, result[key])
    for key in ("anchor", "anchorTrimmed", "mailto", "mailtoUpper"):
        assert "target=" not in result[key], (key, result[key])
        assert 'rel="noopener noreferrer"' in result[key], (key, result[key])
    assert 'class="unsafe-link"' in result["unsafe"]
    assert "href=" not in result["unsafe"]
    assert "target=" not in result["unsafe"]
    assert result["openNull"] is False
    assert result["openTrimAnchor"] is False
    assert result["openTrimMailto"] is False
    assert result["openProto"] is True


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_marked_renderer_handles_safe_and_hostile_markdown():
    """Exercise the renderer contract used by the pinned Marked 12 browser script."""
    marked = STATIC / "vendor" / "marked-12.0.2.min.js"
    helper = STATIC / "markdown_safety.js"
    program = f"""
      const {{marked}} = require({json.dumps(str(marked))});
      const safety = require({json.dumps(str(helper))});
      const renderer = new marked.Renderer();
      renderer.html = (text) => safety.escapeHtml(text);
      renderer.link = (href, title, text) => safety.link(href, title, text);
      renderer.image = (href, title, text) => safety.image(href, title, text);
      const inputs = [
        '[bad](javascript:alert(1))',
        '[ok](https://example.com)',
        '<img src=x onerror=alert(1)>',
        '![x](data:text/html,bad)',
      ];
      process.stdout.write(JSON.stringify(inputs.map(x => marked.parse(x, {{renderer}}))));
    """
    completed = subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True)
    bad_link, good_link, raw_html, bad_image = json.loads(completed.stdout)
    assert "javascript:" not in bad_link
    assert 'href="https://example.com"' in good_link
    assert "onerror" in raw_html and "<img" not in raw_html
    assert "data:" not in bad_image


def test_chat_loads_safety_policy_before_renderer():
    html = (STATIC / "chat.html").read_text(encoding="utf-8")
    assert html.index("/chat/streaming.js") < html.index("/chat.js")
    assert html.index("markdown_safety.js") < html.index("chat/rendering.js")
    assert (
        html.index("chat/rendering.js")
        < html.index("chat/attachments.js")
        < html.index("chat/settings.js")
        < html.index("chat/history.js")
        < html.index("chat.js")
    )


def test_chat_components_load_before_coordinator_and_start_explicitly():
    html = (STATIC / "chat.html").read_text(encoding="utf-8")
    chat = (STATIC / "chat.js").read_text(encoding="utf-8")
    history = (STATIC / "chat" / "history.js").read_text(encoding="utf-8")
    attachments = (STATIC / "chat" / "attachments.js").read_text(encoding="utf-8")
    settings = (STATIC / "chat" / "settings.js").read_text(encoding="utf-8")
    rendering = (STATIC / "chat" / "rendering.js").read_text(encoding="utf-8")

    assert (
        html.index("chat/rendering.js")
        < html.index("chat/attachments.js")
        < html.index("chat/settings.js")
        < html.index("chat/history.js")
        < html.index("/chat.js")
    )
    for module, factory in (
        (history, "createHistory"),
        (attachments, "createAttachments"),
        (settings, "createSettings"),
        (rendering, "createRendering"),
    ):
        assert f"ArcChat.{factory} = function" in module
        assert "function start()" in module
    assert all(
        f"{name}Component.start()" in chat
        for name in ("history", "attachments", "settings", "rendering")
    )
    assert "function runSend()" in chat
    assert "activeAbort.abort()" in chat


@pytest.mark.skipif(NODE is None, reason="Node.js is needed to run history.js")
def test_chat_history_stays_in_the_browser_when_the_server_refuses_saved_chats():
    program = f"""
      const fs = require("fs");
      globalThis.window = globalThis;
      (0, eval)(fs.readFileSync({json.dumps(str(STATIC / "chat" / "history.js"))}, "utf8"));
      const element = () => ({{ dataset: {{}}, setAttribute() {{}}, addEventListener() {{}}, appendChild() {{}},
        insertAdjacentHTML() {{}}, querySelector: element }});
      globalThis.document = {{ createElement: element }};
      const saved = {{}};
      const requests = [], errors = [];
      let room = Infinity;
      const seen = {{ id: "seen", title: "Opened here", messages: [{{ role: "user", content: "Tea or coffee" }}], message_count: 1, createdAt: 1000, updatedAt: 1000 }};
      const listed = {{ id: "listed", title: "Somebody else's", messages: [], message_count: 9, createdAt: 1000, updatedAt: 1000 }};
      saved["arc-llama-chats"] = JSON.stringify([seen, listed]);
      const ctx = {{
        storage: {{ getItem: k => saved[k] ?? null, setItem: (k, v) => {{ if (v.length > room) throw new Error("full"); saved[k] = v; }} }},
        request: async (url, options) => {{ requests.push(url);
          return new Response(JSON.stringify({{ detail: "refused", ...(requests.length > 1 && {{ code: "saved_chats_not_shared" }}) }}), {{ status: 403 }}); }},
        parseStructuredFailure: async () => ({{ message: "refused" }}),
        historyPanel: {{ querySelector: () => null, classList: {{ contains: () => false }} }},
        hList: {{ innerHTML: "", appendChild() {{}} }},
        allowChatChange: () => true, showError: m => errors.push(m), escapeHtml: String,
        currentChatId: null, selectedModel: "m", thinkingEnabled: true, newChat() {{}},
      }};
      const h = ArcChat.createHistory(ctx);
      h.start();
      (async () => {{
        const out = {{}};
        await h.syncChatsFromServer();
        out.afterStray403 = h.getChats().map(c => c.id);
        await h.syncChatsFromServer();
        out.afterSync = h.getChats().map(c => c.id);
        await h.ensureServerChat("Hello there", "");
        const id = ctx.currentChatId, path = "/v1/chats/" + id;
        out.created = h.getChats()[0].id === id && h.getChats()[0].title;
        // The question is kept before any reply arrives.
        await h.serverAppendMessages(id, [{{ role: "user", content: "Question" }}]);
        out.question = JSON.parse(saved["arc-llama-chats"])[0].messages;
        out.search = (await h.apiRequest("/v1/chats/search", {{ method: "POST", body: JSON.stringify({{ query: "TEA" }}) }})).data.map(r => r.chat.id);
        out.folders = (await h.apiRequest("/v1/chats/folders")).data;
        out.exported = (await h.apiRequest("/v1/chats/export")).chats.length;
        const state = {{ boundary: 1, summary: "s" }};
        out.compaction = (await h.apiRequest(path, {{ method: "PUT", body: JSON.stringify({{ compaction: state }}) }})).compaction;
        out.cleared = (await h.apiRequest(path, {{ method: "PUT", body: JSON.stringify({{ compaction: null }}) }})).compaction;
        out.opened = (await h.apiRequest("/v1/chats/seen")).messages[0].content;
        out.renamed = (await h.apiRequest(path, {{ method: "PATCH", body: JSON.stringify({{ title: "New" }}) }})).title;
        out.deleted = await h.deleteChat("seen");
        out.kept = JSON.parse(saved["arc-llama-chats"]).map(c => c.id === id);
        out.note = ctx.hList.innerHTML;
        // Another tab saves a chat; this tab's next save keeps it.
        const other = JSON.parse(saved["arc-llama-chats"]);
        saved["arc-llama-chats"] = JSON.stringify([...other, {{ ...seen, id: "other-tab" }}]);
        await h.serverAppendMessages(id, [{{ role: "assistant", content: "Answer" }}]);
        out.tabs = h.getChats().map(c => [c.id === id ? "mine" : c.id, c.messages.length]);
        const many = Array.from({{ length: 60 }}, (_, i) => ({{ id: "import-" + i, title: "T", messages: [], updated_at: 1 }}));
        const imported = await h.apiRequest("/v1/chats/import", {{ method: "POST", body: JSON.stringify({{ chats: [...many, {{ id: "other-tab", title: "T", messages: [] }}, {{ id: 7 }}, null] }}) }});
        out.imported = [imported.imported, imported.skipped, h.trimChats(h.loadChats()).length];
        // Storage fills up: photos make room, and the text stays.
        room = saved["arc-llama-chats"].length + 200;
        await h.serverAppendMessages(id, [{{ role: "user", content: "Look", images: ["x".repeat(500)] }}]);
        out.full = [errors.length, JSON.parse(saved["arc-llama-chats"]).find(c => c.id === id).messages[2]];
        // No room even without photos: say so, and lose none of the ones already saved.
        room = Infinity;
        await h.serverAppendMessages(id, [{{ role: "user", content: "Small", images: ["y"] }}]);
        room = saved["arc-llama-chats"].length + 200;
        await h.serverAppendMessages(id, [{{ role: "user", content: "z".repeat(500) }}]);
        const kept = JSON.parse(saved["arc-llama-chats"]).find(c => c.id === id).messages;
        out.noRoom = [errors.length, kept.length, kept[3].images];
        // Signed in with the admin token later, the server is asked again.
        h.askServerAgain();
        const asked = requests.length;
        await h.syncChatsFromServer();
        out.askedAgain = requests.length - asked;
        process.stdout.write(JSON.stringify({{ ...out, requests, errors }}));
      }})().catch(error => {{ console.error(error); process.exit(1); }});
    """
    completed = subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True, encoding="utf-8")
    result = json.loads(completed.stdout)
    # Only the server's own refusal counts, and after it nothing about these chats leaves the browser.
    assert result["afterStray403"] == ["seen", "listed"]
    assert result["requests"] == ["/v1/chats"] * 3
    assert result["question"] == [{"role": "user", "content": "Question"}]
    assert result["tabs"] == [["mine", 2], ["other-tab", 1]]
    assert result["imported"] == [60, 3, 62]
    assert result["full"] == [1, {"role": "user", "content": "Look"}]
    assert result["noRoom"] == [2, 4, ["y"]]
    assert "photos were removed" in result["errors"][0] and "not being saved" in result["errors"][1]
    assert result["askedAgain"] == 1
    assert result["afterSync"] == ["seen"]
    assert result["created"] == "Hello there"
    assert result["search"] == ["seen"]
    assert result["folders"] == [{"name": "", "count": 2}]
    assert result["exported"] == 2
    assert result["compaction"] == {"boundary": 1, "summary": "s"} and result["cleared"] is None
    assert result["opened"] == "Tea or coffee" and result["renamed"] == "New"
    assert result["deleted"] is True and result["kept"] == [True]
    assert "saved in this browser only" in result["note"]


def test_chat_uses_clear_on_demand_model_status():
    chat_html = (STATIC / "chat.html").read_text(encoding="utf-8")
    chat_js = (STATIC / "chat.js").read_text(encoding="utf-8")

    assert '<span id="status-text">loading models</span>' in chat_html
    assert 'updateStatus("idle")' in chat_js
    assert 'updateStatus("unavailable")' in chat_js


# ---------------------------------------------------------------------------
# Connect a frontend panel
# ---------------------------------------------------------------------------


def test_dashboard_offers_connect_a_frontend_action():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "dashboard" / "integration.js").read_text(encoding="utf-8")

    assert 'id="connect-frontend"' in html
    assert "Connect a frontend" in html
    # The action opens the guided dialog, not a new page.
    assert "openFrontendDialog" in js
    assert 'doc.querySelector("#frontend-dialog").showModal()' in js


def test_frontend_dialog_lists_four_guided_choices():
    html = (STATIC / "index.html").read_text(encoding="utf-8")

    assert 'id="tab-openwebui"' in html
    assert 'id="tab-ollama"' in html
    assert 'id="tab-generic"' in html
    assert 'id="tab-recipes"' in html
    assert "Open WebUI" in html
    assert "Ollama" in html
    # Panels are tabpanels controlled by the tabs, one visible by default.
    assert 'role="tabpanel"' in html
    assert html.count('role="tabpanel"') == 4


def test_frontend_dialog_uses_no_external_assets():
    """Offline usability: the dialog must rely only on the local page."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    dialog = html[html.index("frontend-dialog") : html.index("</dialog>")]
    assert "http://" not in dialog
    assert "https://" not in dialog
    assert "src=" not in dialog
    assert 'href="' not in dialog


def test_frontend_panel_reads_admin_integration_endpoint():
    js = (STATIC / "dashboard" / "integration.js").read_text(encoding="utf-8")

    assert 'request("/admin/integration"' in js
    assert "authHeaders()" in js


def test_frontend_copies_use_no_credentials():
    """The flow is copy-only guidance; no token fields may appear."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    dialog = html[html.index("frontend-dialog") : html.index("</dialog>")]

    assert "admin_token" not in dialog
    assert "session-token" not in dialog
    assert "Authorization" not in dialog


def test_openwebui_panel_shows_copyable_base_url_and_key_guidance():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "dashboard" / "integration.js").read_text(encoding="utf-8")

    assert 'id="openwebui-url"' in html
    assert 'id="copy-openwebui-url"' in html
    # app.js renders the API-key guidance from the backend payload so wording
    # stays consistent with the server, next to a copyable URL.
    assert 'id="openwebui-key-note"' in html
    assert "api_key_guidance" in js


def test_ollama_panel_uses_existing_upstream_flow_copyably():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "dashboard" / "integration.js").read_text(encoding="utf-8")

    # The panel shows a copyable upstream add command, sourced from the
    # backend's discovery payload.
    assert 'id="ollama-command"' in html
    assert 'id="copy-ollama-command"' in html
    assert "upstream_add_command" in js
    # The command is copyable, not executed remotely (no POST from the panel).
    assert "upstream/add" not in js


def test_generic_panel_shows_curl_example():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "dashboard" / "integration.js").read_text(encoding="utf-8")

    assert 'id="generic-url"' in html
    assert 'id="generic-curl"' in html
    # curl examples are platform-aware: the payload ships both variants and
    # the UI renders the one matching the browser.
    assert "curl_example_windows" in js
    assert "curl_example" in js


def test_frontend_tabs_are_keyboard_accessible():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "dashboard" / "integration.js").read_text(encoding="utf-8")

    assert 'role="tablist"' in html
    assert html.count('role="tab"') == 4
    assert 'aria-selected="true"' in html
    assert 'aria-selected="false"' in html
    assert 'tab.setAttribute("aria-selected"' in js


def test_dialog_styles_exist_for_frontend_panel():
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert ".frontend-dialog" in css
    assert ".frontend-tab" in css
    assert ".frontend-copy" in css


# ---------------------------------------------------------------------------
# Plugins panel
# ---------------------------------------------------------------------------


def test_plugins_panel_is_present_and_labeled():
    html = (STATIC / "index.html").read_text(encoding="utf-8")

    assert 'id="plugins-title"' in html
    assert "Plugins" in html
    assert 'id="plugin-list"' in html
    assert "arc_llama.plugins" in html


def test_plugins_panel_reads_admin_plugins_endpoint():
    js = (STATIC / "dashboard" / "plugins.js").read_text(encoding="utf-8")

    assert 'request("/admin/plugins"' in js
    assert "authHeaders()" in js


def test_plugins_panel_renders_name_status_and_optional_metadata():
    js = (STATIC / "dashboard" / "plugins.js").read_text(encoding="utf-8")

    assert "plugin.name" in js
    assert "plugin.status" in js
    assert "plugin.description" in js
    assert "plugin.version" in js
    assert "plugin.ui" in js
    assert "plugin.api" in js


def test_plugins_panel_empty_state_mentions_entry_point_discovery():
    js = (STATIC / "dashboard" / "plugins.js").read_text(encoding="utf-8")

    assert "No plugins installed" in js
    assert "arc_llama.plugins" in js


def test_plugin_fetch_failure_is_isolated():
    js = (STATIC / "dashboard" / "plugins.js").read_text(encoding="utf-8")
    block = js[js.index("async function poll") : js.index("function bind()")]

    # The whole request/render path is wrapped so a failing plugins fetch
    # can never break the model panels it shares the page with.
    assert "try {" in block
    assert "catch (_)" in block


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_plugins_panel_lifecycle_under_stubbed_dom():
    """Exercise renderPlugins/fetchPlugins against a stubbed DOM: metadata
    rendering status pills, and the empty state, with fetch failures
    leaving the page untouched."""
    app = STATIC / "app.js"
    program = f"""
      const fs = require("fs");
      const cards = [];
      const pluginList = {{ replaceChildren() {{ cards.length = 0; }}, appendChild(node) {{ cards.push(node); }} }};
      globalThis.window = globalThis;
      globalThis.navigator = {{ platform: "linux" }};
      globalThis.document = {{
        querySelector: (sel) => (sel === "#plugin-list" ? pluginList : null),
        createElement: () => ({{
          className: "", textContent: "", appendChild() {{}}, append() {{}},
          classList: {{ add() {{}} }},
        }}),
      }};
      for (const component of ["library.js", "measurements.js", "plugins.js", "integration.js"]) {{
        const path = {json.dumps(str(STATIC / "dashboard"))} + "/" + component;
        (0, eval)(fs.readFileSync(path, "utf8"));
      }}
      const source = fs.readFileSync({json.dumps(str(app))}, "utf8");
      const cut = source.indexOf("// Dashboard event binding and bootstrap.");
      (0, eval)(source.slice(0, cut));

      (async () => {{
        const out = {{}};
        // Success with metadata: one populated plugin card.
        globalThis.fetch = async () => ({{
          ok: true, status: 200, json: async () => ({{
            plugins: [{{ name: "audio", status: "active", version: "1.0", description: "Audio routes", ui: "Audio panel", api: ["/v1/audio"] }}],
          }}),
        }});
        await fetchPlugins();
        out.loadedCards = cards.length;
        // Failure: keeps whatever was rendered, renders nothing new.
        globalThis.fetch = async () => {{ throw new Error("down"); }};
        await fetchPlugins();
        out.afterFailure = cards.length;
        // Empty catalog: exactly one empty-state note.
        globalThis.fetch = async () => ({{
          ok: true, status: 200, json: async () => ({{ plugins: [] }}),
        }});
        await fetchPlugins();
        out.emptyCards = cards.length;
        process.stdout.write(JSON.stringify(out));
      }})().catch((err) => {{
        console.error(err);
        process.exit(1);
      }});
    """
    completed = subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True)
    result = json.loads(completed.stdout)
    assert result["loadedCards"] == 1
    assert result["afterFailure"] == 1
    assert result["emptyCards"] == 1


# ---------------------------------------------------------------------------
# Vision image mode in the main chat composer
# ---------------------------------------------------------------------------


def test_image_generation_runs_through_the_main_composer():
    """Selecting the Vision tool puts the composer into image mode; the prompt
    is typed in the main input and submitted through the plugin generation
    endpoint. No separate browser prompt window may be involved."""
    js = (STATIC / "chat.js").read_text(encoding="utf-8")

    assert "window.prompt" not in js
    assert "window.alert" not in js
    # The tools-menu action selects the tool for the composer instead of
    # dialoging for a prompt.
    assert "selectComposerAction" in js
    assert "action.composer?.mode" in js


def test_vision_mode_chips_and_states_are_declared():
    html = (STATIC / "chat.html").read_text(encoding="utf-8")
    css = (STATIC / "chat.css").read_text(encoding="utf-8")

    # The composer advertises image mode with a cancelable chip.
    assert 'id="vision-mode-chip"' in html
    assert 'id="vision-mode-chip-cancel"' in html
    assert 'aria-label="Cancel image mode"' in html
    # Style states for the composer and the chip exist.
    assert ".vision-mode-chip" in css
    assert ".vision-mode-chip[hidden]" in css
    assert ".input-wrap.vision-mode" in css


def test_image_mode_dispatch_preserves_normal_chat_send():
    js = (STATIC / "chat.js").read_text(encoding="utf-8")

    # The dispatch order in BOTH send paths: slash commands first, then image
    # mode, then the normal chat send. sendMessage itself guards too.
    for marker in ("if (isComposerActionActive()) {", "sendComposerAction()"):
        assert marker in js
    dispatch = js[js.index("sendButton.addEventListener") :]
    assert dispatch.index("isComposerActionActive()") < dispatch.index("sendMessage()")


def test_vision_generation_keeps_plugin_route_and_loader_pacing():
    js = (STATIC / "chat.js").read_text(encoding="utf-8")

    # The generation call still goes to the action's declared plugin route
    # with only the prompt (server keeps the GPU lease contract).
    body = js[
        js.index("async function sendComposerAction") : js.index("async function loadPluginActions")
    ]
    assert "fetch(action.route" in body
    assert "JSON.stringify(payload)" in body
    assert "b64_json" in body
    # The loading animation stays, including its minimum on-screen time.
    assert "MIN_VISION_LOADER_MS" in body
    assert "vision-loader" in body
    assert '"message assistant vision-generation failed"' in body


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_vision_composer_flow_under_stubbed_dom():
    """Drive the composer image flow end to end against a stubbed DOM:
    selecting the Vision tool from the tools menu flips the composer into
    image mode, Enter submits the typed prompt to the plugin route, the
    response image is embedded in the chat log, failure surfaces an inline
    error card without alert(), and chat mode is untouched afterwards."""
    chat = STATIC / "chat.js"
    safety = STATIC / "markdown_safety.js"
    program = f"""
      const fs = require("fs");
      globalThis.ArcMarkdownSafety = require({json.dumps(str(safety))});
      const calls = [];
      let responses = [];
      const elements = new Map();
      const listeners = new Map();
      function el(sel) {{
        if (!elements.has(sel)) {{
          elements.set(sel, {{
            id: sel,
            disabled: false,
            hidden: false,
            textContent: "",
            value: "",
            placeholder: "",
            innerHTML: "",
            className: "",
            style: {{}},
            dataset: {{}},
            attributes: {{}},
            appendChildren: [],
            listeners: {{}},
            scrollTop: 0,
            scrollHeight: 100,
            clientHeight: 100,
            files: [],
            classList: {{ toggle() {{}}, add() {{}}, remove() {{}}, contains() {{ return false; }} }},
            setAttribute(name, value) {{ this.attributes[name] = value; }},
            removeAttribute(name) {{ delete this.attributes[name]; }},
            get parentElement() {{ return el(sel); }},
            closest() {{ return null; }},
            querySelector(sub) {{
              if (sub === "#vision-mode-label") return el("vision-mode-label");
              return el(sel + "-child-" + elements.size);
            }},
            querySelectorAll() {{ return []; }},
            replaceChildren() {{ this.appendChildren.length = 0; }},
            append(...nodes) {{ for (const n of nodes) this.appendChild(n); }},
            appendChild(node) {{
              if (!this.appendChildren.includes(node)) this.appendChildren.push(node);
              return node;
            }},
            addEventListener(kind, fn) {{ (listeners.get(sel) || listeners.set(sel, {{}}).get(sel))[kind] = fn; }},
            click() {{ const map = listeners.get(sel) || {{}}; if (map.click) map.click(); }},
            focus() {{}},
            remove() {{
              const parent = this.parentElement;
              const idx = parent ? parent.appendChildren.indexOf(this) : -1;
              if (parent && idx >= 0) parent.appendChildren.splice(idx, 1);
            }},
          }});
        }}
        return elements.get(sel);
      }}
      const chatLog = el("#chat-log");
      const emptyState = el("#empty-state");
      const input = el("#message-input");
      const inputWrap = el("#input-wrap");
      const sendButton = el("#send-button");
      const attachButton = el("#attach-button");
      const visionChip = el("#vision-mode-chip");
      const pluginActionsHost = el("#plugin-actions");
      const pluginActionsToggle = el("#plugin-tools-toggle");
      globalThis.document = {{
        documentElement: el("#documentElement"),
        activeElement: input,
        querySelector: (sel) => el(sel),
        querySelectorAll: () => [],
        createElement: () => el("#created-" + elements.size),
        addEventListener: (kind, fn) => {{
          (listeners.get("#document") || listeners.set("#document", {{}}).get("#document"))[kind] = fn;
        }},
      }};
      globalThis.fetch = async (url, init) => {{
        calls.push({{ url, init: {{ method: init?.method || "GET", body: init?.body || null }} }});
        const next = responses.shift();
        if (next instanceof Error) throw next;
        return {{ ok: next.ok, status: next.status, json: async () => next.body, text: async () => JSON.stringify(next.body) }};
      }};

      globalThis.window = globalThis;
      for (const component of ["rendering.js", "attachments.js", "settings.js", "history.js", "compaction.js", "work.js"]) {{
        const path = {json.dumps(str(STATIC / "chat"))} + "/" + component;
        (0, eval)(fs.readFileSync(path, "utf8"));
      }}
      const source = fs.readFileSync({json.dumps(str(chat))}, "utf8");
      const cut = source.indexOf("(async function init()");
      (0, eval)(source.slice(0, cut));

      (async () => {{
        const out = {{}};
        responses = [{{
          ok: true, status: 200,
          body: {{
            layout: {{ plugins: ["vision.open"] }},
            actions: [{{
              id: "vision.open", label: "Vision companion", route: "/plugins/vision/generate", method: "POST",
              composer: {{ mode: "text", result: "image", placeholder: "Describe an image…" }},
              description: "Generate an image without competing for GPU memory",
            }}],
          }},
        }}];
        globalThis.performance = {{ now: () => 0 }};
        globalThis.sessionStorage = {{ _s: {{}}, getItem(k) {{ return this._s[k] ?? null; }}, setItem(k, v) {{ this._s[k] = String(v); }} }};
        globalThis.window = {{ location: {{ search: "" }} }};
        await loadPluginActions();
        out.toolsRendered = pluginActionsHost.appendChildren.length;

        // Selecting the vision tool puts the composer into image mode with
        // no prompt window: the click handler drives composer state only.
        const visionButton = pluginActionsHost.appendChildren.find((n) => n.className === "plugin-action-button");
        const originalPrompt = globalThis.prompt;
        globalThis.prompt = () => {{ throw new Error("window.prompt must not be called"); }};
        const originalAlert = globalThis.alert;
        let alertWasCalled = false;
        globalThis.alert = () => {{ alertWasCalled = true; }};
        visionButton.click();

        out.modeChipHiddenAfterSelect = visionChip.hidden;
        out.placeholderAfterSelect = input.placeholder;
        out.composeAttachDisabled = attachButton.disabled;

        // Typing the prompt in the main input and pressing Enter routes to
        // the plugin generation endpoint.
        calls.length = 0;
        responses = [{{
          ok: true, status: 200,
          body: {{ created: 123, data: [{{ b64_json: "aW1hZ2UtZGF0YQ==" }}] }},
        }}];
        input.value = "a red cube on a table";
        const inputListeners = listeners.get("#message-input");
        await inputListeners.keydown({{ key: "Enter", shiftKey: false, preventDefault() {{}} }});
        out.generateCall = calls.find((c) => c.url === "/plugins/vision/generate") || null;
        out.chatCompletionsCalls = calls.filter((c) => c.url === "/v1/chat/completions").length;
        out.modeChipHiddenAfterSend = visionChip.hidden;
        out.attachRestored = attachButton.disabled === false;
        out.wrapperClass = chatLog.appendChildren.filter((n) => String(n.className).includes("vision-generation")).map((n) => n.className);

        // The mode clears after sending: a plain message now uses the normal
        // chat endpoint again, unchanged. A loaded local model and chat
        // persistence responses keep the normal path moving far enough to
        // reach the completions request.
        responses = [{{ ok: true, status: 200, body: {{ data: [{{ id: "llama-test", object: "model", owned_by: "local", metadata: {{ loaded: true }} }}] }} }}];
        await fetchModels();
        calls.length = 0;
        responses = [
          {{ ok: true, status: 200, body: {{ id: "chat-1", title: "hello model", created_at: 1, updated_at: 1, messages: [] }} }},
          {{ ok: true, status: 200, body: {{ content: "", text: "" }} }},
          {{ ok: true, status: 200, body: {{ content: "", text: "" }} }},
        ];
        input.value = "hello model";
        await inputListeners.keydown({{ key: "Enter", shiftKey: false, preventDefault() {{}} }});
        await new Promise((r) => setTimeout(r, 0));
        out.chatCallsAfterRestore = calls.map((c) => c.url);

        // Error path: failed generation surfaces an inline error card. The
        // vision action is still rendered, so reselect it and fail POST.
        responses = [{{
          ok: true, status: 200,
          body: {{ layout: {{ plugins: ["vision.open"] }}, actions: [{{ id: "vision.open", label: "Vision companion", route: "/plugins/vision/generate", method: "POST", description: "x", composer: {{ mode: "text", result: "image" }} }}] }},
        }}];
        await loadPluginActions();
        const visionButton2 = pluginActionsHost.appendChildren.find((n) => n.className === "plugin-action-button");
        responses = [{{ ok: false, status: 503, body: {{ detail: "Vision companion is not running on port 11440" }} }}];
        input.value = "an impossible image";
        visionButton2.click();
        await inputListeners.keydown({{ key: "Enter", shiftKey: false, preventDefault() {{}} }});
        out.errorsAfterFailure = chatLog.appendChildren.filter((n) => n.innerHTML && String(n.innerHTML).includes("vision-generation-error")).length;
        out.alertWasCalled = alertWasCalled;
        out.modeChipHiddenAfterFailure = visionChip.hidden;
        globalThis.prompt = originalPrompt;
        globalThis.alert = originalAlert;
        process.stdout.write(JSON.stringify(out));
      }})().catch((err) => {{
        console.error(err);
        process.exit(1);
      }});
    """
    completed = subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True)
    result = json.loads(completed.stdout)
    assert result["toolsRendered"] == 1
    # Selecting the tool never opens a prompt window; the composer carries mode.
    assert result["modeChipHiddenAfterSelect"] is False
    assert "image" in result["placeholderAfterSelect"].lower()
    assert result["composeAttachDisabled"] is True
    # Enter routes the typed prompt through the plugin generation endpoint.
    gen = result["generateCall"]
    assert gen is not None
    assert gen["init"]["method"] == "POST"
    assert json.loads(gen["init"]["body"]) == {"prompt": "a red cube on a table"}
    assert result["chatCompletionsCalls"] == 0
    # The chip clears and the wrapper completes with the returned image.
    assert result["modeChipHiddenAfterSend"] is True
    assert result["attachRestored"] is True
    assert result["wrapperClass"] == ["message assistant vision-generation complete"]
    # Normal chat behavior is preserved after the mode ends.
    assert "/v1/chat/completions" in result["chatCallsAfterRestore"]
    assert "/plugins/vision/generate" not in result["chatCallsAfterRestore"]
    # Failures render an inline error card and leave composer mode; no alert dialog.
    assert result["errorsAfterFailure"] == 1
    assert result["alertWasCalled"] is False
    assert result["modeChipHiddenAfterFailure"] is True


# ---------------------------------------------------------------------------
# Work view
# ---------------------------------------------------------------------------


def test_work_view_is_wired_and_ships_behind_the_experimental_switch():
    html = (STATIC / "chat.html").read_text(encoding="utf-8")
    chat = (STATIC / "chat.js").read_text(encoding="utf-8")
    work = (STATIC / "chat" / "work.js").read_text(encoding="utf-8")
    assert html.index("chat/history.js") < html.index("chat/work.js") < html.index("/chat.js")
    assert "chat/work.css" in html and 'id="work-view"' in html
    assert 'id="mode-switch"' in html and "hidden" in html.split('id="mode-switch"', 1)[1].split(">", 1)[0]
    assert "ArcChat.createWork = function" in work and "function begin_component" in work
    assert "workComponent.start()" in chat
    # The switch is only revealed when the server reports the experimental flag.
    assert "info.experimental" in work and "/v1/agent/info" in work
    # Output is built with textContent/createTextNode; no HTML injection from model output.
    assert "innerHTML" not in work


def test_work_offers_arc_llamas_copy_beside_an_agent_found_on_path():
    work = (STATIC / "chat" / "work.js").read_text(encoding="utf-8")
    assert 'value: "install:" + h.id' in work and "install Arc Llama’s copy…" in work
    assert 'h.source === "managed"' in work and "offerInstall(chosen)" in work


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_work_step_translation_is_plain_language_and_flags_risk():
    helper = STATIC / "chat" / "work.js"
    program = f"""
      const w = require({json.dumps(str(helper))});
      const h = (n, a) => w.humanizeStep(n, a);
      process.stdout.write(JSON.stringify({{
        write: h("bash", {{ command: "printf 'x' > notes/hello.txt" }}),
        read: h("read", {{ filePath: "/a/b/config.toml" }}),
        cat: h("bash", {{ command: "cat README.md" }}),
        tests: h("bash", {{ command: "uv run pytest -q" }}),
        unittest: h("bash", {{ command: "python -m unittest test_calc -v" }}),
        remove: h("bash", {{ command: "rm -rf build" }}),
        unknown: h("bash", {{ command: "ffmpeg -i a.mov b.mp4" }}),
        approval: w.describeApproval("bash", h("bash", {{ command: "rm -rf build" }})),
        split: w.splitTask("Fix the parser. Then add tests for the edge cases."),
        folders: ["home", "~", "~/proj", "proj/app", "/srv/x", "", "Home Folder"].map((v) => w.normalizeFolder(v, "/home/u")),
      }}));
    """
    out = json.loads(subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True).stdout)
    assert out["write"]["pending"] == "Writing hello.txt" and out["write"]["path"] == "notes/hello.txt"
    assert out["read"]["done"] == "Read config.toml"
    assert out["cat"]["pending"] == "Reading README.md"
    assert out["tests"]["pending"] == "Running tests" and out["unittest"]["pending"] == "Running tests"
    assert out["remove"]["risky"] is True and out["remove"]["kind"] == "delete"
    assert out["unknown"]["pending"] == "Running a command" and out["unknown"]["command"].startswith("ffmpeg")
    assert "delete" in out["approval"]["title"] and out["approval"]["showCommand"] is True
    assert out["split"] == {"title": "Fix the parser", "rest": "Then add tests for the edge cases."}
    assert out["folders"] == ["/home/u", "/home/u", "/home/u/proj", "/home/u/proj/app", "/srv/x", "", "/home/u"]


def test_work_view_prefers_a_loaded_model_and_warns_before_a_swap():
    work = (STATIC / "chat" / "work.js").read_text(encoding="utf-8")
    assert "metadata.loaded" in work and "preferLoadedModel" in work
    assert "modelPicked" in work                       # an explicit choice is never overridden
    assert "is not loaded yet" in work                 # the user is told before a slow swap


def test_work_view_never_defaults_to_the_servers_own_folder():
    work = (STATIC / "chat" / "work.js").read_text(encoding="utf-8")
    assert "recall(ROOT_KEY) || info.home" in work and "info.root ||" not in work
    assert "Choose a project folder first." in work
    css = (STATIC / "chat" / "work.css").read_text(encoding="utf-8")
    assert "body.work-mode .compact-controls" in css      # chat-only controls stay out of the Work view


def test_work_budget_waits_for_the_agent_list():
    # Right after first-run the model list can arrive before /v1/agent/info fills the agent picker.
    work = (STATIC / "chat" / "work.js").read_text(encoding="utf-8")
    assert '!model || !work.harness || run?.status === "running"' in work


def test_work_view_uses_current_script_version():
    assert "/chat/work.js?v=pg28-1" in (STATIC / "chat.html").read_text(encoding="utf-8")


def test_work_view_checks_the_remembered_folder_still_exists():
    work = (STATIC / "chat" / "work.js").read_text(encoding="utf-8")
    assert "/v1/agent/folder?path=" in work and "$(\"#work-root\").value === savedRoot" in work


def test_work_view_surfaces_problems_and_waiting_states():
    work = (STATIC / "chat" / "work.js").read_text(encoding="utf-8")
    html = (STATIC / "chat.html").read_text(encoding="utf-8")
    assert 'id="work-problem"' in html and 'role="alert"' in html.split('id="work-problem"', 1)[1].split(">", 1)[0]
    assert "Choose a project folder first" in work and "problem(" in work
    assert "ended before the task finished" in work            # a silent stream end is never shown as success
    assert "was not in memory" in work and "Starting OpenCode" in work   # loading is explained
    assert "whole home folder" in work


def test_work_auto_approve_is_opt_in_tab_scoped_and_keeps_risky_commands_asking():
    work = (STATIC / "chat" / "work.js").read_text(encoding="utf-8")
    html = (STATIC / "chat.html").read_text(encoding="utf-8")
    assert 'id="work-auto"' in html and 'aria-pressed="false"' in html.split('id="work-auto"', 1)[1].split(">", 1)[0]
    assert "auto_confirm: autoOn" in work
    assert "sessionStorage" in work and "localStorage" not in work.split("AUTO_KEY", 1)[1].split("function", 1)[0]
    assert "still asks" in work                  # the sheet explains why a risky command asked despite auto-approve


def test_work_view_keeps_a_conversation_and_enter_never_stops_a_task():
    work = (STATIC / "chat" / "work.js").read_text(encoding="utf-8")
    css = (STATIC / "chat" / "work.css").read_text(encoding="utf-8")
    assert "runs.push(run)" in work and "function drawTurn" in work and "history" in work
    assert ".work-turn" in css
    # Enter goes through submit(), which refuses while a task runs; only the send button's Stop aborts.
    assert "function submit()" in work and "function sendButton()" in work
    assert 'e.preventDefault(); begin();' not in work


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_work_approval_is_truthful_about_paths_outside_the_folder():
    helper = STATIC / "chat" / "work.js"
    program = f"""
      const w = require({json.dumps(str(helper))});
      const folder = "/p/thread/work";
      const stray = w.humanizeStep("write", {{ filePath: "/p/thread/fruit.txt" }});
      const inside = w.humanizeStep("write", {{ filePath: "/p/thread/work/fruit.txt" }});
      process.stdout.write(JSON.stringify({{
        outside: [w.isOutside("/p/thread/fruit.txt", folder), w.isOutside("/p/thread/work/a.txt", folder),
                  w.isOutside("a.txt", folder), w.isOutside("../a.txt", folder), w.isOutside("/p/thread/workshop/x", folder)],
        stray: w.describeApproval("edit", stray, folder),
        inside: w.describeApproval("edit", inside, folder),
        external: w.describeApproval("external_directory", null, folder),
      }}));
    """
    out = json.loads(subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True).stdout)
    assert out["outside"] == [True, False, False, True, True]          # a sibling with a shared prefix is still outside
    assert out["stray"]["outside"] is True and "outside your project folder" in out["stray"]["title"]
    assert "/p/thread/fruit.txt" in out["stray"]["body"] and "not inside /p/thread/work" in out["stray"]["body"]
    assert out["inside"]["outside"] is False and "in your project folder" in out["inside"]["body"]
    assert out["external"]["outside"] is True                          # the harness's own signal is honoured too


def test_work_page_harness_installs_send_the_admin_token():
    """Work hands its request to harnesses.js for /admin/harnesses calls, and
    the client fetch wrapper only adds credentials to /v1 and /api paths."""
    chat = (STATIC / "chat.js").read_text(encoding="utf-8")
    work = chat[chat.index("window.ArcChat.createWork({") :]
    work = work[: work.index("});")]
    assert "authHeaders(" in work


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_thanksgiving_turkey_dates_and_once_per_browser():
    """The turkey only shows in US Thanksgiving week, once, and never in automation."""
    script = json.dumps(str(STATIC / "turkey.js"))
    program = f"""
      require('vm').runInThisContext(require('fs').readFileSync({script}, 'utf8'));
      const T = globalThis.ArcTurkey;
      const store = seen => ({{ getItem: () => seen }});
      const nav = {{ webdriver: false }};
      console.log(JSON.stringify({{
        days: [2024, 2025, 2026, 2027, 2028].map(T.thanksgiving),
        week: [
          new Date(2026, 10, 22, 23, 59), new Date(2026, 10, 23, 0, 0), new Date(2026, 10, 29, 23, 59),
          new Date(2026, 10, 30, 0, 0), new Date(2024, 11, 1, 12), new Date(2024, 11, 2, 0, 0),
        ].map(T.isThanksgivingWeek),
        fresh: T.shouldRun(new Date(2026, 10, 26), store(null), nav, false),
        seen: T.shouldRun(new Date(2026, 10, 26), store('2026'), nav, false),
        automated: T.shouldRun(new Date(2026, 10, 26), store(null), {{ webdriver: true }}, false),
        reduced: T.shouldRun(new Date(2026, 10, 26), store(null), nav, true),
        blocked: T.shouldRun(new Date(2026, 10, 26), {{ getItem() {{ throw new Error('no'); }} }}, nav, false),
      }}));
    """
    out = json.loads(subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True).stdout)
    assert out["days"] == [28, 27, 26, 25, 23]
    assert out["week"] == [False, True, True, False, True, False]
    assert out["fresh"] is True
    assert not any(out[k] for k in ("seen", "automated", "reduced", "blocked"))
    for page in ("chat.html", "index.html"):
        assert '<script src="/turkey.js?v=turkey-1"></script>' in (STATIC / page).read_text(encoding="utf-8")
    for art in ("turkey-walk.png", "cornucopia.png"):
        assert 0 < (STATIC / "assets" / art).stat().st_size < 40_000  # keep the egg tiny


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_ambient_dates_and_once_per_browser():
    """The ambient animation only runs in December, once, and never in automation."""
    script = json.dumps(str(STATIC / "ambient.js"))
    program = f"""
      require('vm').runInThisContext(require('fs').readFileSync({script}, 'utf8'));
      const A = globalThis.ArcAmbient;
      const store = seen => ({{ getItem: () => seen }});
      const nav = {{ webdriver: false }};
      console.log(JSON.stringify({{
        month: [
          new Date(2026, 10, 30, 23, 59), new Date(2026, 11, 1, 0, 0), new Date(2026, 11, 31, 23, 59), new Date(2027, 0, 1, 0, 0),
        ].map(A.isDecember),
        fresh: A.shouldRun(new Date(2026, 11, 3), store(null), nav, false),
        seen: A.shouldRun(new Date(2026, 11, 3), store('2026'), nav, false),
        automated: A.shouldRun(new Date(2026, 11, 3), store(null), {{ webdriver: true }}, false),
        reduced: A.shouldRun(new Date(2026, 11, 3), store(null), nav, true),
        blocked: A.shouldRun(new Date(2026, 11, 3), {{ getItem() {{ throw new Error('no'); }} }}, nav, false),
      }}));
    """
    out = json.loads(subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True).stdout)
    assert out["month"] == [False, True, True, False]
    assert out["fresh"] is True
    assert not any(out[k] for k in ("seen", "automated", "reduced", "blocked"))
    for page in ("chat.html", "index.html"):
        html = (STATIC / page).read_text(encoding="utf-8")
        assert '<script src="/ambient.js?v=ambient-1"></script>' in html
        assert html.index("/turkey.js") < html.index("/ambient.js")  # it checks the November week first


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_settings_panel_preserves_untouched_fields_and_skips_noop():
    """fetchStatus copies parallel/idle and Apply sends only touched fields."""
    chat_js = json.dumps(str(STATIC / "chat.js"))
    program = f"""
      const fs = require("fs");
      const vm = require("vm");
      function runScenario(statusBody, interact) {{
        const elements = new Map();
        const listeners = new Map();
        const calls = [];
        const fieldIds = ["#s-ctx","#s-ctk","#s-ctv","#s-par","#s-rbudget","#s-kvc","#s-idle","#s-llama-server","#s-runtime-env"];
        function el(sel) {{
          if (!elements.has(sel)) {{
            const obj = {{
              id: sel.startsWith("#") ? sel.slice(1) : sel,
              value: "",
              placeholder: "",
              textContent: "",
              hidden: false,
              disabled: false,
              style: {{}},
              dataset: {{}},
              _html: "",
              classList: {{
                _s: new Set(),
                add(k) {{ this._s.add(k); }},
                remove(k) {{ this._s.delete(k); }},
                contains(k) {{ return this._s.has(k); }},
                toggle(k, force) {{
                  const on = force === undefined ? !this._s.has(k) : !!force;
                  if (on) this._s.add(k); else this._s.delete(k);
                  return on;
                }},
              }},
              contains() {{ return false; }},
              addEventListener(kind, fn) {{
                const m = listeners.get(sel) || {{}};
                (m[kind] = m[kind] || []).push(fn);
                listeners.set(sel, m);
              }},
              dispatch(kind) {{
                for (const fn of (listeners.get(sel)?.[kind] || [])) fn({{ target: obj }});
              }},
              async click() {{
                for (const fn of (listeners.get(sel)?.click || [])) await fn({{ target: obj }});
              }},
              querySelectorAll() {{ return fieldIds.map(id => el(id)); }},
              querySelector(s) {{ return el(s); }},
              setAttribute() {{}},
              getAttribute() {{ return null; }},
              removeAttribute() {{}},
              appendChild(n) {{ return n; }},
              replaceChildren() {{}},
            }};
            Object.defineProperty(obj, "innerHTML", {{
              get() {{ return this._html; }},
              set(v) {{
                this._html = String(v);
                for (const match of this._html.matchAll(/id="(s-[^"]+)"[^>]*value="([^"]*)"/g)) {{
                  el("#" + match[1]).value = match[2];
                }}
                for (const fid of ["#s-apply", "#s-reload-now"]) {{
                  const m = listeners.get(fid);
                  if (m) m.click = [];
                }}
                for (const fid of fieldIds) {{
                  const m = listeners.get(fid);
                  if (m) {{ m.input = []; m.change = []; }}
                }}
              }},
            }});
            elements.set(sel, obj);
          }}
          return elements.get(sel);
        }}
        const sandbox = {{
          console,
          JSON,
          Object,
          Number,
          String,
          Array,
          Map,
          Set,
          Date,
          Math,
          Error,
          Promise,
          AbortController,
          TextEncoder,
          encodeURIComponent,
          parseInt,
          setTimeout: () => 1,
          clearTimeout: () => {{}},
          location: {{ search: "" }},
          performance: {{ now: () => 0 }},
          sessionStorage: {{ _s: {{}}, getItem(k) {{ return this._s[k] ?? null; }}, setItem(k, v) {{ this._s[k] = String(v); }} }},
          dispatchEvent: () => {{}},
          Event: class Event {{ constructor(t) {{ this.type = t; }} }},
          document: {{
            hidden: false,
            activeElement: null,
            documentElement: el("#documentElement"),
            querySelector: (s) => el(s),
            querySelectorAll: () => [],
            createElement: (tag) => el("#created-" + tag + "-" + elements.size),
            addEventListener: () => {{}},
          }},
          fetch: async (url, init) => {{
            calls.push({{ url, method: init?.method || "GET", body: init?.body ? JSON.parse(init.body) : null }});
            if (url === "/admin/status") return {{ ok: true, status: 200, json: async () => statusBody }};
            if (url === "/admin/library/jobs") return {{ ok: true, status: 200, json: async () => ({{ jobs: [] }}) }};
            return {{ ok: true, status: 200, json: async () => ({{ reloading: false }}) }};
          }},
        }};
        sandbox.localStorage = sandbox.sessionStorage;
        sandbox.window = sandbox;
        sandbox.globalThis = sandbox;
        const ctx = vm.createContext(sandbox);
        for (const extra of ["rendering.js", "attachments.js", "history.js", "compaction.js", "work.js", "settings.js"]) {{
          const p = {json.dumps(str(STATIC / "chat"))} + "/" + extra;
          vm.runInContext(fs.readFileSync(p, "utf8"), ctx, {{ filename: extra }});
        }}
        const src = fs.readFileSync({chat_js}, "utf8");
        vm.runInContext(src.slice(0, src.indexOf("(async function init()")), ctx, {{ filename: "chat.js" }});
        return interact({{ ctx, el, calls, run: (code) => vm.runInContext(code, ctx) }});
      }}
      (async () => {{
        const statusBody = {{
          models: [{{
            name: "qwen",
            loaded: false,
            state: "idle",
            ctx: 32768,
            parallel: 4,
            idle_unload_minutes: 30,
            kv_class: "default",
            gpu_pci_slot: "0000:03:00.0",
          }}],
          gpus: [],
        }};
        const first = await runScenario(statusBody, async ({{ el, calls, run }}) => {{
          run('models = [{{ id: "qwen" }}]; selectedModel = "qwen";');
          await run("fetchStatus()");
          run("renderSettingsPanel()");
          const initialPar = el("#s-par").value;
          const initialIdle = el("#s-idle").value;
          calls.length = 0;
          await el("#s-apply").click();
          const noopCalls = calls.length;
          const noopFeedback = el("#s-feedback").textContent;
          el("#s-ctx").value = "16384";
          el("#s-ctx").dispatch("input");
          await el("#s-apply").click();
          const editCall = calls.find(c => c.url === "/admin/models/qwen/edit");
          const modelAfterEdit = run("({{ parallel: models[0].parallel, idle_unload_minutes: models[0].idle_unload_minutes }})");
          return {{ initialPar, initialIdle, noopCalls, noopFeedback, editBody: editCall?.body || null, modelAfterEdit }};
        }});
        const reloaded = await runScenario(statusBody, async ({{ el, run }}) => {{
          run('models = [{{ id: "qwen" }}]; selectedModel = "qwen";');
          await run("fetchStatus()");
          run("renderSettingsPanel()");
          return {{ reloadedPar: el("#s-par").value, reloadedIdle: el("#s-idle").value }};
        }});
        console.log(JSON.stringify({{ ...first, ...reloaded }}));
      }})().catch(err => {{ console.error(err); process.exit(1); }});
    """
    completed = subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True)
    out = json.loads(completed.stdout)
    assert out["initialPar"] == "4"
    assert out["initialIdle"] == "30"
    assert out["noopCalls"] == 0
    assert out["noopFeedback"] == "Nothing to change."
    assert out["editBody"] == {"reload": True, "ctx": 16384}
    assert out["modelAfterEdit"] == {"parallel": 4, "idle_unload_minutes": 30}
    assert out["reloadedPar"] == "4"
    assert out["reloadedIdle"] == "30"


def test_work_js_recovers_undo_after_stop_or_reopen_and_warns_on_unload() -> None:
    work_js = (STATIC / "chat" / "work.js").read_text(encoding="utf-8")
    assert 'case "run":' in work_js
    assert "if (event.run_id) { run.id = event.run_id; persist(); }" in work_js
    assert "/v1/agent/${encodeURIComponent(runId)}/changes" in work_js
    assert "if (!finishedRun.changes && finishedRun.id)" in work_js
    assert "fetchRunChanges(finishedRun)" in work_js
    assert "refreshTargets.map((r) => fetchRunChanges(r))" in work_js
    assert "Undo is no longer available for this run (its backup is no longer on the server)." in work_js
    assert 'window.addEventListener("beforeunload"' in work_js
    assert 'if (run && run.status === "running")' in work_js


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_work_turn_key_invalidates_on_undo_refresh() -> None:
    helper = STATIC / "chat" / "work.js"
    program = f"""
      const w = require({json.dumps(str(helper))});
      const base = {{ status: "stopped", task: "t", error: "", warnings: [], steps: [], answer: [], pending: null, question: null }};
      const kReopened = w.turnKey({{ ...base, changes: {{ files: [{{ path: "a.txt" }}], undoable: false, reopened: true }} }}, false);
      const kUndoable = w.turnKey({{ ...base, changes: {{ files: [{{ path: "a.txt" }}], undoable: true, reopened: false }} }}, false);
      const kTruncated = w.turnKey({{ ...base, changes: {{ files: [{{ path: "a.txt" }}], undoable: false, reopened: false, truncated: true }} }}, false);
      process.stdout.write(JSON.stringify({{ kReopened, kUndoable, kTruncated }}));
    """
    out = json.loads(
        subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True).stdout
    )
    assert out["kReopened"] != out["kUndoable"]
    assert out["kReopened"] != out["kTruncated"]
    assert out["kUndoable"] != out["kTruncated"]


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_thinking_parser_scales_linearly_and_handles_edge_cases() -> None:
    rendering = STATIC / "chat" / "rendering.js"
    program = f"""
      const fs = require("fs");
      globalThis.window = globalThis;
      eval(fs.readFileSync({json.dumps(str(rendering))}, "utf8"));
      const createThinkingParser = globalThis.ArcChat.createThinkingParser;

      function measure(mode, n) {{
        const p = createThinkingParser();
        const t0 = performance.now();
        for (let i = 0; i < n; i++) {{
          if (mode === "reasoning") p.pushReasoning("tok ");
          else if (mode === "tagged") p.pushContent("<think>tok </think>");
          else p.pushContent("word ");
        }}
        const out = p.finalize();
        const ms = performance.now() - t0;
        return {{
          ms,
          charsScanned: p.stats().charsScanned,
          thinkingLen: out.thinking.length,
          contentLen: out.content.length,
        }};
      }}

      const scaling = {{}};
      for (const mode of ["reasoning", "tagged", "plain"]) {{
        scaling[mode] = {{
          n4: measure(mode, 4000),
          n8: measure(mode, 8000),
          n16: measure(mode, 16000),
        }};
      }}

      // Split tags across single characters and edge cases.
      function feedChunks(chunks, reasoningChunks = []) {{
        const p = createThinkingParser();
        for (const r of reasoningChunks) p.pushReasoning(r);
        for (const c of chunks) p.pushContent(c);
        return {{ snap: p.snapshot(), fin: p.finalize() }};
      }}

      const splitThink = feedChunks(["Hi ", "<", "thi", "nk", ">", "step ", "1", "</", "thi", "nk", ">", " answer"]);
      const splitThinking = feedChunks(["<th", "inking>deep</thin", "king>done"]);
      const strayAndNested = feedChunks(["a < b ", "<th", "<think>hi</think>", " ok ", "<thinkx>"]);
      const closePartialThenReal = feedChunks(["<think>a</th", "</think>b"]);
      const trailingPartial = feedChunks(["hello <thi"]);
      const trailingPartialInThink = feedChunks(["<think>hmm </th"]);
      const mixed = feedChunks(["<think>b</think>ans"], ["a "]);
      const wsOnly = feedChunks(["   \\n"], ["   "]);
      const wsParser = createThinkingParser();
      wsParser.pushReasoning("   ");
      wsParser.pushContent("  \\n");
      const wsFlagsBefore = {{ t: wsParser.hasThinking(), c: wsParser.hasContent() }};
      wsParser.pushContent("ok");
      const wsFlagsAfter = {{ t: wsParser.hasThinking(), c: wsParser.hasContent() }};

      process.stdout.write(JSON.stringify({{
        scaling,
        splitThink,
        splitThinking,
        strayAndNested,
        closePartialThenReal,
        trailingPartial,
        trailingPartialInThink,
        mixed,
        wsFlagsBefore,
        wsFlagsAfter,
      }}));
    """
    out = json.loads(
        subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True).stdout
    )
    for mode in ("reasoning", "tagged", "plain"):
        s = out["scaling"][mode]
        r84 = s["n8"]["charsScanned"] / s["n4"]["charsScanned"]
        r168 = s["n16"]["charsScanned"] / s["n8"]["charsScanned"]
        assert 1.9 <= r84 <= 2.1, f"{mode} 8k/4k ratio {r84}"
        assert 1.9 <= r168 <= 2.1, f"{mode} 16k/8k ratio {r168}"
        assert s["n16"]["ms"] < 500, f"{mode} 16k took {s['n16']['ms']} ms"
    assert out["scaling"]["reasoning"]["n4"]["thinkingLen"] == len(("tok " * 4000).strip())
    assert out["scaling"]["reasoning"]["n4"]["contentLen"] == 0
    assert out["scaling"]["tagged"]["n4"]["thinkingLen"] == len(("tok " * 4000).strip())
    assert out["scaling"]["tagged"]["n4"]["contentLen"] == 0
    assert out["scaling"]["plain"]["n4"]["thinkingLen"] == 0
    assert out["scaling"]["plain"]["n4"]["contentLen"] == len(("word " * 4000).rstrip())

    assert out["splitThink"]["fin"] == {"thinking": "step 1", "content": "Hi  answer", "hasPartialTag": False}
    assert out["splitThinking"]["fin"] == {"thinking": "deep", "content": "done", "hasPartialTag": False}
    assert out["strayAndNested"]["fin"] == {
        "thinking": "hi",
        "content": "a < b <th ok <thinkx>",
        "hasPartialTag": False,
    }
    assert out["closePartialThenReal"]["fin"] == {"thinking": "a</th", "content": "b", "hasPartialTag": False}
    assert out["trailingPartial"]["snap"] == {"thinking": "", "content": "hello", "hasPartialTag": True}
    assert out["trailingPartial"]["fin"] == {"thinking": "", "content": "hello <thi", "hasPartialTag": False}
    assert out["trailingPartialInThink"]["snap"] == {"thinking": "hmm", "content": "", "hasPartialTag": True}
    assert out["trailingPartialInThink"]["fin"] == {"thinking": "hmm </th", "content": "", "hasPartialTag": False}
    assert out["mixed"]["fin"] == {"thinking": "a b", "content": "ans", "hasPartialTag": False}
    assert out["wsFlagsBefore"] == {"t": False, "c": False}
    assert out["wsFlagsAfter"] == {"t": False, "c": True}


@pytest.mark.skipif(NODE is None, reason="Node.js is unavailable")
def test_append_chunk_reuses_single_text_node() -> None:
    rendering = STATIC / "chat" / "rendering.js"
    program = f"""
      const fs = require("fs");
      let rafCalls = 0;
      globalThis.window = globalThis;
      globalThis.requestAnimationFrame = () => {{ rafCalls++; return rafCalls; }};
      globalThis.document = {{
        createElement() {{ throw new Error("appendChunk must not create element nodes"); }},
        createTextNode(text) {{
          return {{
            nodeType: 3,
            data: text,
            appendData(extra) {{ this.data += extra; }},
          }};
        }},
      }};
      eval(fs.readFileSync({json.dumps(str(rendering))}, "utf8"));
      const r = globalThis.ArcChat.createRendering({{}});
      const container = {{
        children: [],
        get lastChild() {{ return this.children[this.children.length - 1] || null; }},
        appendChild(node) {{ this.children.push(node); return node; }},
      }};
      for (let i = 0; i < 100; i++) r.appendChunk(container, "x ");
      r.appendChunk(container, "");
      process.stdout.write(JSON.stringify({{
        childCount: container.children.length,
        nodeType: container.children[0].nodeType,
        dataLen: container.children[0].data.length,
        rafCalls,
      }}));
    """
    out = json.loads(
        subprocess.run([NODE, "-e", program], check=True, capture_output=True, text=True).stdout
    )
    assert out == {"childCount": 1, "nodeType": 3, "dataLen": 200, "rafCalls": 0}
