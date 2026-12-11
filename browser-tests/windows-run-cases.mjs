// Regressions from the 1.3 Windows run: model links, settings layout, fit verdict.
import assert from 'node:assert/strict';
import { MODELS } from './harness.mjs';

const json = body => ({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
const LINK_MODELS = { object: 'list', data: [
  ...MODELS.data,
  { id: 'unsloth/Ornith-1.5-35B-GGUF:Q4_K_M', object: 'model', owned_by: 'arc-llama', created: 3,
    metadata: { display_name: 'Ornith 35B', aliases: ['ornith-chat'], ctx: 8192 } },
] };

async function pickedFor(page, origin, model) {
  await page.goto(`${origin}/chat?model=${encodeURIComponent(model)}`);
  await page.waitForFunction(() => document.querySelectorAll('#model-select option').length === 3);
  return page.evaluate(() => [document.querySelector('#model-select').value, selectedModel]);
}

export async function testChatModelLinkMatchesNames({ page, origin }) {
  await page.route('**/v1/models', route => route.fulfill(json(LINK_MODELS)));
  const ornith = 'unsloth/Ornith-1.5-35B-GGUF:Q4_K_M';
  for (const name of [ornith, 'Ornith-1.5-35B-GGUF:Q4_K_M', 'Ornith 35B', 'ornith 35b', 'ornith-chat'])
    assert.deepEqual(await pickedFor(page, origin, name), [ornith, ornith], `?model=${name}`);
  assert.deepEqual(await pickedFor(page, origin, 'Gemma'), ['gemma', 'gemma']);
  // An unknown name falls back to the first model instead of failing.
  assert.deepEqual(await pickedFor(page, origin, 'nope'), ['qwen', 'qwen']);
}

// Upstream models pass their metadata through as supplied; a non-list
// aliases value must not break picking a local model by display name.
export async function testChatModelLinkSkipsMalformedAliases({ page, origin }) {
  const odd = { id: 'upstream/odd', object: 'model', owned_by: 'upstream', created: 4,
    metadata: { display_name: 'Odd upstream', aliases: { first: 'odd' } } };
  await page.route('**/v1/models', route => route.fulfill(json({ object: 'list', data: [odd, ...MODELS.data] })));
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  assert.deepEqual(await pickedFor(page, origin, 'Qwen 3'), ['qwen', 'qwen']);
  assert.deepEqual(errors, []);
}

export async function testChatSettingsFieldsDoNotOverlap({ page, origin }) {
  for (const [width, height] of [[1366, 768], [1093, 614]]) {
    await page.setViewportSize({ width, height });
    await page.goto(`${origin}/chat?model=qwen&settings=1`);
    await page.waitForSelector('#s-ctx');
    // Visible top-level fields: each label sits above its control, and each field ends before the next begins.
    const boxes = await page.evaluate(() => [...document.querySelectorAll('#s-fields > .s-field')].map(field => {
      const own = field.getBoundingClientRect(), label = field.querySelector('label')?.getBoundingClientRect();
      const control = field.querySelector('input:not([type=checkbox]), select')?.getBoundingClientRect();
      return { field: [own.top, own.bottom], label: label && [label.top, label.bottom], control: control && [control.top, control.bottom] };
    }).filter(box => box.field[1] > box.field[0]));
    assert.ok(boxes.length >= 5 && boxes[0].control, 'settings fields did not render');
    for (const [i, box] of boxes.entries()) {
      if (box.label && box.control) assert.ok(box.label[1] <= box.control[0], `field ${i}: label overlaps its control at ${width}x${height}`);
      const next = boxes[i + 1];
      if (next) assert.ok(box.field[1] + 8 <= next.field[0], `field ${i}: touches the next field at ${width}x${height}`);
    }
  }
}

export async function testDashboardFitHasNoStrayDot({ page, origin }) {
  await page.goto(origin);
  await page.waitForSelector('#readiness-card .tone-ok');
  const before = await page.locator('#readiness-card .tone-ok').first().evaluate(el => getComputedStyle(el, '::before').content);
  assert.ok(before === 'none' || before === 'normal', `unexpected ::before content ${before}`);
  assert.match(await page.locator('#readiness-card .tone-ok').first().innerText(), /^Fits/);
}
