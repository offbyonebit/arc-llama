import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { openChat } from './harness.mjs';

const summaries = [
  { id: 'a', title: 'Planning', folder: '', created_at: 1700000000, updated_at: 1700000002 },
  { id: 'b', title: 'Project notes', folder: '', created_at: 1700000000, updated_at: 1700000001 },
];
const rawReply = '**Hello** café\n\n```python\nprint("hello")\n```';
const json = body => ({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });

async function history(page, origin) {
  await page.route('**/v1/chats', route => route.fulfill(json({ data: summaries })));
  await page.route('**/v1/chats/a', route => route.fulfill(json({ ...summaries[0], messages: [
    { role: 'user', content: 'Question?' }, { role: 'assistant', content: rawReply },
    { role: 'user', content: 'Again?' }, { role: 'assistant', content: 'Second **reply**' },
  ] })));
  await openChat(page, origin);
  await page.click('#history-toggle');
  await page.waitForFunction(() => document.querySelectorAll('#h-list .h-card').length === 2);
}

export async function testChatBasicsSearch({ page, origin }) {
  const queries = [];
  let releaseLate, sawLate;
  const gate = new Promise(resolve => { releaseLate = resolve; });
  const late = new Promise(resolve => { sawLate = resolve; });
  await page.route('**/v1/chats/search', async route => {
    const query = route.request().postDataJSON().query;
    queries.push(query);
    if (query === 'late') { sawLate(); await gate; }
    await route.fulfill(json({ data: [{ chat: summaries[1], matching_message_indices: [0] }] }));
  });
  await history(page, origin);
  await page.locator('#h-search').pressSequentially('needle');
  await page.waitForFunction(() => document.querySelectorAll('#h-list .h-card').length === 1);
  assert.deepEqual(await page.locator('.h-card-title').allTextContents(), ['Project notes']);
  assert.deepEqual(queries, ['needle']);
  await page.fill('#h-search', 'late');
  await late;
  await page.fill('#h-search', '');
  const completed = page.waitForResponse(response => response.url().endsWith('/v1/chats/search'));
  releaseLate();
  await (await completed).finished();
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await page.locator('#h-list .h-card').count(), 2);
}

export async function testChatBasicsCopy({ page, origin }) {
  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: {
      writeText: async text => { window.copiedReply = text; },
    } });
  });
  await history(page, origin);
  await page.locator('.h-card[data-id="a"] .h-card-title').click();
  const buttons = page.getByRole('button', { name: 'Copy whole reply' });
  await buttons.first().waitFor();
  assert.equal(await buttons.count(), 2);
  await buttons.first().focus();
  await page.keyboard.press('Enter');
  await page.waitForFunction(raw => window.copiedReply === raw, rawReply);
  await buttons.last().click();
  await page.waitForFunction(() => window.copiedReply === 'Second **reply**');
}

export async function testChatBasicsMarkdownExport({ page, origin }) {
  const markdown = '# Planning\n\n## Assistant\n\n' + rawReply + '\n';
  let exported;
  await page.route('**/v1/chats/export?*', route => {
    exported = new URL(route.request().url());
    return route.fulfill({ status: 200, contentType: 'text/markdown', body: markdown });
  });
  await history(page, origin);
  const downloading = page.waitForEvent('download');
  await page.locator('.h-card[data-id="a"]').getByRole('button', { name: 'Export chat as Markdown' }).click();
  const download = await downloading;
  assert.equal(exported.searchParams.get('chat_id'), 'a');
  assert.equal(exported.searchParams.get('format'), 'markdown');
  assert.equal(download.suggestedFilename(), 'arc-llama-chat-a.md');
  assert.equal(await readFile(await download.path(), 'utf8'), markdown);
}

export async function testPg29LinksAndCopy({ page, origin }) {
  const answerMd = [
    '[ext](https://example.com/docs)',
    '[proto](//other.site/page)',
    '[path](/home/x)',
    '[sec](#anchor)',
    '[mail](mailto:help@example.com)',
    '',
    '```python',
    'print("copy-me")',
    '```',
  ].join('\n');
  const workAnswer = 'See [workext](https://example.com/work) and:\n\n```\nconst longLineOfCode = "no language header clearance check";\n```';

  await page.addInitScript(() => {
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined });
    window.__copyCalls = [];
    window.__execResult = true;
    window.__execThrows = false;
    const realExec = document.execCommand?.bind(document);
    document.execCommand = cmd => {
      if (cmd === 'copy') {
        const active = document.activeElement;
        window.__copyCalls.push(active?.value ?? '');
        if (window.__execThrows) throw new Error('execCommand exploded');
        return window.__execResult;
      }
      return realExec ? realExec(cmd) : false;
    };

    const realFetch = window.fetch.bind(window);
    window.fetch = (input, init = {}) => {
      if (typeof input === 'string' && input.endsWith('/v1/agent') && init.method === 'POST') {
        const encoder = new TextEncoder();
        return Promise.resolve(new Response(new ReadableStream({
          start(controller) {
            const send = ev => controller.enqueue(encoder.encode('data: ' + JSON.stringify(ev) + '\n\n'));
            send({ type: 'run', run_id: 'pg29-run' });
            send({ type: 'assistant', content: window.__pg29WorkAnswer });
            send({ type: 'done' });
            controller.close();
          },
        }), { headers: { 'Content-Type': 'text/event-stream' } }));
      }
      return realFetch(input, init);
    };
  });

  await page.route('**/v1/chats', route => route.fulfill(json({ data: [summaries[0]] })));
  await page.route('**/v1/chats/a', route => route.fulfill(json({
    ...summaries[0],
    messages: [
      { role: 'user', content: 'Links and code?' },
      { role: 'assistant', content: answerMd },
    ],
  })));
  await page.route('**/v1/agent/info', route => route.fulfill(json({
    experimental: true,
    auto_approve: true,
    root: '/work/demo',
    home: '/work/user',
    harnesses: [{ id: 'builtin', label: 'Built-in', available: true }],
  })));
  await page.route('**/v1/agent/sessions**', route => {
    const req = route.request();
    if (req.method() === 'PUT') return route.fulfill(json({ id: 'pg29-s' }));
    return route.fulfill(json({ sessions: [] }));
  });

  await openChat(page, origin);
  await page.evaluate(md => { window.__pg29WorkAnswer = md; }, workAnswer);
  await page.click('#history-toggle');
  await page.waitForFunction(() => document.querySelectorAll('#h-list .h-card').length === 1);
  await page.locator('.h-card[data-id="a"] .h-card-title').click();
  await page.locator('.message.assistant .code-block-wrapper .copy-code-btn').waitFor();

  // 1. Check link targets and rel attributes in Chat.
  const links = await page.evaluate(() =>
    [...document.querySelectorAll('.message.assistant .content a')].map(a => ({
      text: a.textContent,
      href: a.getAttribute('href'),
      target: a.getAttribute('target'),
      rel: a.getAttribute('rel'),
    })),
  );
  assert.deepEqual(links, [
    { text: 'ext', href: 'https://example.com/docs', target: '_blank', rel: 'noopener noreferrer' },
    { text: 'proto', href: '//other.site/page', target: '_blank', rel: 'noopener noreferrer' },
    { text: 'path', href: '/home/x', target: '_blank', rel: 'noopener noreferrer' },
    { text: 'sec', href: '#anchor', target: null, rel: 'noopener noreferrer' },
    { text: 'mail', href: 'mailto:help@example.com', target: null, rel: 'noopener noreferrer' },
  ]);

  // 2. Fallback copy with navigator.clipboard missing (both code button and reply button).
  const codeBtn = page.locator('.message.assistant .copy-code-btn').first();
  await codeBtn.focus();
  await codeBtn.click();
  await page.waitForFunction(() => window.__copyCalls.length === 1);
  assert.equal(await page.evaluate(() => window.__copyCalls[0]), 'print("copy-me")');
  assert.equal(await page.evaluate(() => document.querySelectorAll('textarea[readonly][aria-hidden="true"]').length), 0);
  assert.equal(await page.evaluate(() => document.activeElement?.classList.contains('copy-code-btn')), true);
  assert.equal(await codeBtn.getAttribute('aria-label'), 'Copied');

  const replyBtn = page.locator('.message.assistant .copy-reply').first();
  await replyBtn.click();
  await page.waitForFunction(() => window.__copyCalls.length === 2);
  assert.equal(await page.evaluate(() => window.__copyCalls[1]), answerMd);
  assert.equal(await replyBtn.textContent(), 'Copied');

  // 3. Rejecting Clipboard API falls back to execCommand when execCommand returns true.
  await page.evaluate(() => {
    window.__copyCalls = [];
    window.__execResult = true;
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText: async () => { throw new Error('blocked'); } },
    });
  });
  await codeBtn.click();
  await page.waitForFunction(() => window.__copyCalls.length === 1);
  assert.equal(await codeBtn.getAttribute('aria-label'), 'Copied');

  // 4. Rejecting Clipboard API + execCommand returning false shows "Copy failed" clearly (incl. on hover in light & dark).
  await page.evaluate(() => { window.__execResult = false; });
  await codeBtn.click();
  await page.waitForFunction(() => document.querySelector('.message.assistant .copy-code-btn')?.textContent === 'Copy failed');
  for (const theme of ['light', 'dark']) {
    await page.evaluate(t => { document.documentElement.dataset.theme = t; }, theme);
    await codeBtn.hover();
    await page.waitForFunction(() => {
      const el = document.querySelector('.message.assistant .copy-code-btn');
      if (!el) return false;
      const cs = getComputedStyle(el);
      const probe = document.createElement('span');
      probe.style.color = 'var(--error)';
      document.body.appendChild(probe);
      const errColor = getComputedStyle(probe).color;
      probe.remove();
      return cs.color === errColor && cs.borderTopColor === errColor;
    });
    const failStyle = await codeBtn.evaluate(el => {
      const cs = getComputedStyle(el);
      const probe = document.createElement('span');
      probe.style.color = 'var(--error)';
      document.body.appendChild(probe);
      const errColor = getComputedStyle(probe).color;
      probe.remove();
      return {
        failedClass: el.classList.contains('copy-failed'),
        opacity: cs.opacity,
        color: cs.color,
        errColor,
        borderColor: cs.borderTopColor,
        scrollWidth: el.scrollWidth,
        clientWidth: el.clientWidth,
      };
    });
    assert.equal(failStyle.failedClass, true, theme);
    assert.equal(failStyle.opacity, '1', theme);
    assert.equal(failStyle.color, failStyle.errColor, `${theme} hovered copy-failed color overridden`);
    assert.equal(failStyle.borderColor, failStyle.errColor, `${theme} hovered copy-failed border overridden`);
    assert.ok(failStyle.scrollWidth <= failStyle.clientWidth + 2, `${theme} Copy failed text clipped: ${JSON.stringify(failStyle)}`);
  }
  await page.evaluate(() => { document.documentElement.dataset.theme = 'light'; });

  // 5. execCommand throwing still removes temporary textarea and restores focus.
  await page.evaluate(() => {
    window.__execThrows = true;
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined });
  });
  await replyBtn.focus();
  await replyBtn.click();
  await page.waitForFunction(() => document.querySelector('.message.assistant .copy-reply')?.textContent === 'Copy failed');
  assert.equal(await page.evaluate(() => document.querySelectorAll('textarea[readonly][aria-hidden="true"]').length), 0);
  assert.equal(await page.evaluate(() => document.activeElement?.classList.contains('copy-reply')), true);

  // 6. Rapid clicks ignore an older slower writeText rejection.
  await page.evaluate(() => {
    window.__execThrows = false;
    window.__execResult = false;
    let calls = 0;
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: {
        writeText: () => {
          calls++;
          if (calls === 1) return new Promise((_, reject) => { window.__rejectFirstCopy = () => reject(new Error('slow fail')); });
          return Promise.resolve();
        },
      },
    });
  });
  await replyBtn.click();
  await replyBtn.click();
  await page.waitForFunction(() => document.querySelector('.message.assistant .copy-reply')?.textContent === 'Copied');
  await page.evaluate(() => window.__rejectFirstCopy());
  await page.evaluate(() => new Promise(r => setTimeout(r, 20)));
  assert.equal(await replyBtn.textContent(), 'Copied');

  // 7. Work mode code copy (no language header) and link target behavior at narrow width.
  await page.setViewportSize({ width: 320, height: 700 });
  await page.evaluate(() => {
    window.__copyCalls = [];
    window.__execResult = true;
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined });
  });
  await page.waitForSelector('#mode-switch:not([hidden])', { state: 'attached' });
  await page.locator('.paper-rail a[aria-label="Work"]').click();
  await page.fill('#work-root', '/work/demo');
  await page.fill('#work-task', 'Show code');
  await page.press('#work-task', 'Enter');
  await page.locator('#work-run .copy-code-btn').waitFor();

  const workLink = await page.locator('#work-run .work-say a').first().evaluate(a => ({
    href: a.getAttribute('href'),
    target: a.getAttribute('target'),
    rel: a.getAttribute('rel'),
  }));
  assert.deepEqual(workLink, { href: 'https://example.com/work', target: '_blank', rel: 'noopener noreferrer' });

  const workCopyBtn = page.locator('#work-run .copy-code-btn').first();
  await workCopyBtn.click();
  await page.waitForFunction(() => window.__copyCalls.length === 1);
  assert.equal(await page.evaluate(() => window.__copyCalls[0]), 'const longLineOfCode = "no language header clearance check";');
  assert.equal(await workCopyBtn.getAttribute('aria-label'), 'Copied');

  await page.evaluate(() => { window.__execResult = false; });
  await workCopyBtn.click();
  await page.waitForFunction(() => document.querySelector('#work-run .copy-code-btn')?.textContent === 'Copy failed');
  const overlap = await page.evaluate(() => {
    const btn = document.querySelector('#work-run .copy-code-btn').getBoundingClientRect();
    const code = document.querySelector('#work-run .code-block-wrapper code').getBoundingClientRect();
    return { btnBottom: btn.bottom, codeTop: code.top };
  });
  assert.ok(overlap.btnBottom <= overlap.codeTop + 1, `Work Copy failed pill overlaps code line 1: ${JSON.stringify(overlap)}`);
}
