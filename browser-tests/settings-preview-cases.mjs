import assert from 'node:assert/strict';
import { openChat, MODELS, ADMIN_STATUS, choosePaperModel } from './harness.mjs';
const json = body => ({status:200,contentType:'application/json',body:JSON.stringify(body)});
async function fixture(page, origin, loaded=true, reloading=false) {
  const calls=[]; let context=8192;
  await page.route('**/v1/models',route=>route.fulfill(json({...MODELS,data:MODELS.data.map(m=>({...m,metadata:{...m.metadata,loaded,ctx:context}}))})));
  await page.route('**/admin/status',route=>route.fulfill(json({...ADMIN_STATUS,models:ADMIN_STATUS.models.map(m=>({...m,loaded,ctx:context}))})));
  await page.route('**/admin/models/qwen/edit',route=>{
    const body=route.request().postDataJSON();calls.push({action:body.preview?'preview':'save',body});
    if(!body.preview)context=body.ctx;
    return route.fulfill(json(body.preview?{preview:true,vram_estimate:{estimated_mb:7000,headroom_mb:17576,fit:true}}:{reloading}));
  });
  for(const action of ['stop','load'])await page.route(`**/admin/${action}/qwen`,route=>{
    calls.push({action,auth:route.request().headers().authorization});return route.fulfill(json({loaded:action==='load'}));
  });
  await openChat(page,origin);await page.click('#settings-toggle');
  calls.setLoaded = value => { loaded = value; };
  return calls;
}
export async function testSettingsLivePreview({page,origin}) {
  const calls=await fixture(page,origin);
  for(const name of ['Conversation capacity','Key cache precision','Value cache precision','Simultaneous conversations','Thinking budget','Memory estimate model family'])
    assert.equal(await page.getByLabel(new RegExp(name)).count(),1);
  assert.equal(await page.locator('#s-fields .s-hint').count(),8);
  assert.match(await page.locator('#s-fields').innerText(),/cache_type_k/);
  await page.fill('#s-ctx','16384');await page.selectOption('#s-ctk','q4_0');await page.selectOption('#s-ctv','q4_0');
  await page.waitForFunction(()=>document.querySelector('#s-fit').textContent.includes('7,000'));
  assert.equal(calls.length,1);assert.equal(calls[0].action,'preview');
  assert.equal(calls[0].body.ctx,16384);assert.equal(calls[0].body.cache_type_k,'q4_0');
  assert.match(await page.locator('#s-fit').innerText(),/Unsaved draft.*17,576/);
  assert.match(await page.locator('#s-reload-note').innerText(),/Apply restarts/);
  assert.equal(await page.locator('#s-reload-now').isVisible(),false);
}
export async function testSettingsPendingReload({page,origin}) {
  const calls=await fixture(page,origin);
  assert.equal(await page.locator('#s-reload-note').isVisible(),false);
  await page.selectOption('#s-ctk','q4_0');await page.click('#s-apply');
  await page.getByRole('button',{name:'Reload now',exact:true}).waitFor();
  assert.match(await page.locator('#s-reload-note').innerText(),/next load/);
  calls.setLoaded(false); await page.evaluate(()=>fetchStatus());
  assert.equal(await page.locator('#s-reload-note').isVisible(),false);
  calls.setLoaded(true); await page.evaluate(()=>fetchStatus());
  assert.equal(await page.locator('#s-reload-now').isVisible(),true);
  await page.getByRole('button',{name:'Reload now',exact:true}).click();
  await page.waitForFunction(()=>document.querySelector('#s-feedback').textContent.includes('Reloaded'));
  assert.deepEqual(calls.filter(c=>['stop','load'].includes(c.action)),[
    {action:'stop',auth:'Bearer browser-test-token'},{action:'load',auth:'Bearer browser-test-token'}]);
  assert.equal(await page.locator('#s-reload-now').isVisible(),false);
}
export async function testSettingsUnloadedNoReload({page,origin}) {
  await fixture(page,origin,false);await page.fill('#s-ctx','16384');
  assert.equal(await page.locator('#s-reload-note').isVisible(),false);
  await page.click('#s-apply');await page.waitForFunction(()=>document.querySelector('#s-feedback').textContent==='Saved.');
  assert.equal(await page.locator('#s-reload-now').isVisible(),false);
}
export async function testSettingsAutomaticReload({page,origin}) {
  await fixture(page,origin,true,true);await page.selectOption('#s-ctk','q4_0');await page.click('#s-apply');
  await page.waitForFunction(()=>document.querySelector('#s-feedback').textContent.includes('Reloading'));
  assert.equal(await page.locator('#s-reload-now').isVisible(),false);
}
export async function testBlineSettingsOnlyWorkingFields({page,origin}) {
  const blineCaps = {
    engine: 'bline',
    label: 'B-Line',
    supports_tuning: false,
    supports_benchmark_sweep: false,
    supports_speculative: false,
    supports_mtp_tuning: false,
    supports_recipe_share: false,
    supports_llama_settings: false,
    supports_context_estimate: false,
    editable_fields: ['env', 'idle_unload_minutes'],
    no_tuning_reason: "B-Line sets itself up, so there's nothing to tune.",
    settings_reason: 'B-Line sets itself up. Only its idle time and environment can be changed here.',
    settings_hint: "Change context, KV cache, or engine flags in B-Line's own settings.",
  };
  const llamaCaps = {
    engine: 'llama_cpp',
    label: 'llama.cpp',
    supports_tuning: true,
    supports_benchmark_sweep: true,
    supports_speculative: true,
    supports_mtp_tuning: true,
    supports_recipe_share: true,
    supports_llama_settings: true,
    supports_context_estimate: true,
    editable_fields: [],
    no_tuning_reason: '',
    settings_reason: '',
    settings_hint: '',
  };
  const blineModel = {
    name: 'bline-qwen4',
    display_name: 'Qwen4 (B-Line)',
    path: '/models/bline/qwen4',
    gpu_pci_slot: '0000:03:00.0',
    port: 11440,
    loaded: false,
    state: 'idle',
    ctx: null,
    idle_unload_minutes: 0,
    env: {},
    engine: 'bline',
    engine_capabilities: blineCaps,
  };
  const llamaModel = {
    ...ADMIN_STATUS.models[0],
    engine: 'llama_cpp',
    engine_capabilities: llamaCaps,
  };
  const calls = [];
  await page.route('**/v1/models', route => route.fulfill(json({
    object: 'list',
    data: [
      { id: 'bline-qwen4', object: 'model', owned_by: 'arc-llama', metadata: { loaded: false, engine: 'bline', engine_capabilities: blineCaps, capabilities: ['chat', 'completion'] } },
      { ...MODELS.data[0], metadata: { ...MODELS.data[0].metadata, engine: 'llama_cpp', engine_capabilities: llamaCaps } },
    ],
  })));
  await page.route('**/admin/status', route => route.fulfill(json({
    ...ADMIN_STATUS,
    models: [blineModel, llamaModel],
  })));
  await page.route('**/admin/models/bline-qwen4/edit', route => {
    const body = route.request().postDataJSON();
    calls.push(body);
    return route.fulfill(json({ reloading: false }));
  });

  await page.addInitScript(() => localStorage.setItem('arc-llama-token', 'browser-test-token'));
  await page.goto(`${origin}/chat?model=bline-qwen4&settings=1`);
  await page.locator('#s-engine-note').waitFor();
  for (const selector of ['#s-ctx', '#s-ctk', '#s-ctv', '#s-par', '#s-rbudget', '#s-kvc', '#s-llama-server', '#s-fit']) {
    assert.equal(await page.locator(selector).count(), 0, `${selector} should not render for B-Line`);
  }
  assert.match(await page.locator('#s-engine-note').innerText(), /B-Line's own settings/);

  await page.fill('#s-idle', '15');
  await page.fill('#s-runtime-env', 'FOO=bar');
  await page.click('#s-apply');
  await page.waitForFunction(() => document.querySelector('#s-feedback').textContent === 'Saved.');
  assert.equal(calls.length, 1);
  assert.deepEqual(calls[0], { reload: true, idle_unload_minutes: 15, env: { FOO: 'bar' } });

  // Switching back to llama.cpp restores the full launch settings form.
  await page.click('#settings-toggle');
  await choosePaperModel(page, 'qwen');
  await page.click('#settings-toggle');
  await page.locator('#s-ctx').waitFor();
  assert.equal(await page.locator('#s-ctk').count(), 1);

  // Dashboard Advanced details shows engine info and hides llama.cpp-only rows.
  await page.goto(`${origin}/`);
  const card = page.locator('.model-card[data-model-name="bline-qwen4"]');
  await card.waitFor();
  const details = card.locator('details.advanced-details');
  await details.locator('summary').click();
  const terms = await details.locator('dt').allInnerTexts();
  assert.deepEqual(terms, ['Engine', 'GPU', 'PCI slot', 'GPU memory', 'Port', 'Model folder']);
  const detailsText = await details.innerText();
  assert.match(detailsText, /Engine\s+B-Line/);
  assert.match(detailsText, /B-Line's own settings\./);
  assert.doesNotMatch(detailsText, /Global default/);
}

export async function testBlineVisionCapabilitiesAndPresetToggle({ page, origin }) {
  const png1px = Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=',
    'base64',
  );
  const assistantReply = 'data: {"choices":[{"delta":{"content":"looks good"}}]}\n\ndata: [DONE]\n\n';
  const blineCaps = {
    engine: 'bline',
    label: 'B-Line',
    supports_tuning: false,
    supports_benchmark_sweep: false,
    supports_speculative: false,
    supports_mtp_tuning: false,
    supports_recipe_share: false,
    supports_llama_settings: false,
    supports_context_estimate: false,
    editable_fields: ['env', 'idle_unload_minutes', 'bline_preset'],
    no_tuning_reason: "B-Line sets itself up, so there's nothing to tune.",
    settings_reason: 'B-Line sets itself up. Only its preset, idle time, and environment can be changed here.',
    settings_hint: "Change context, KV cache, or engine flags in B-Line's own settings.",
  };

  let state = {
    loaded: false,
    vision_supported: null,
    capabilities: ['chat', 'completion'],
    bline_preset: 'qwen4-35b-a3b-24gb',
    enabled: false,
  };
  const chatCalls = [];
  const editCalls = [];

  const currentVisionPreset = () => ({
    preset: state.bline_preset,
    default_preset: 'qwen4-35b-a3b-24gb',
    vision_preset: 'qwen4-35b-a3b-24gb-vision',
    enabled: state.enabled,
    note: 'Uses about 0.9 GB more GPU memory (about 550 fewer experts on the card).',
  });

  await page.route('**/v1/models', route => route.fulfill(json({
    object: 'list',
    data: [{
      id: 'bline-qwen4',
      object: 'model',
      owned_by: 'arc-llama',
      metadata: {
        loaded: state.loaded,
        engine: 'bline',
        engine_capabilities: blineCaps,
        capabilities: state.capabilities,
        vision_supported: state.vision_supported,
        bline_preset: state.bline_preset,
        bline_vision_preset: currentVisionPreset(),
      },
    }],
  })));
  await page.route('**/admin/status', route => route.fulfill(json({
    ...ADMIN_STATUS,
    models: [{
      name: 'bline-qwen4',
      display_name: 'Qwen4 (B-Line)',
      path: '/models/bline/qwen4',
      gpu_pci_slot: '0000:03:00.0',
      port: 11440,
      loaded: state.loaded,
      state: state.loaded ? 'ready' : 'idle',
      ctx: null,
      idle_unload_minutes: 0,
      env: {},
      engine: 'bline',
      engine_capabilities: blineCaps,
      capabilities: state.capabilities,
      vision_supported: state.vision_supported,
      bline_preset: state.bline_preset,
      bline_vision_preset: currentVisionPreset(),
    }],
  })));
  await page.route('**/admin/load/bline-qwen4', route => {
    state.loaded = true;
    return route.fulfill(json({ status: 'loaded' }));
  });
  await page.route('**/v1/chat/completions', route => {
    chatCalls.push(route.request().postDataJSON());
    return route.fulfill({ status: 200, contentType: 'text/event-stream', body: assistantReply });
  });
  await page.route('**/admin/models/bline-qwen4/edit', route => {
    const body = route.request().postDataJSON();
    editCalls.push(body);
    if (body.bline_preset) {
      state.bline_preset = body.bline_preset;
      state.enabled = body.bline_preset === 'qwen4-35b-a3b-24gb-vision';
    }
    return route.fulfill(json({ reloading: false, bline_preset: state.bline_preset }));
  });

  await page.addInitScript(() => localStorage.setItem('arc-llama-token', 'browser-test-token'));

  // 1. Unprobed B-Line allows attaching and sending an image.
  await page.goto(`${origin}/chat?model=bline-qwen4`);
  await page.waitForFunction(() => document.querySelector('#attach-button')?.dataset.visionState === 'unknown');
  assert.match(await page.locator('#pdf-input').getAttribute('accept') || '', /image\/\*/);
  await page.setInputFiles('#pdf-input', { name: 'probe.png', mimeType: 'image/png', buffer: png1px });
  await page.waitForFunction(() => {
    const chip = document.querySelector('.attachment-chip');
    return chip && !chip.classList.contains('processing') && !chip.classList.contains('error');
  });
  await page.fill('#message-input', 'Check this image');
  await page.press('#message-input', 'Enter');
  await page.waitForSelector('.message.assistant .turn-action');
  assert.equal(chatCalls.length, 1);
  assert.ok(chatCalls[0].messages[0].content.some(p => p.type === 'image_url'));

  // 2. Probed text-only B-Line disables image accept and explains the vision preset (no mmproj).
  state = {
    loaded: true,
    vision_supported: false,
    capabilities: ['chat', 'completion'],
    bline_preset: 'qwen4-35b-a3b-24gb',
    enabled: false,
  };
  await page.goto(`${origin}/chat?model=bline-qwen4`);
  await page.waitForFunction(() => document.querySelector('#attach-button')?.dataset.visionState === 'no');
  assert.doesNotMatch(await page.locator('#pdf-input').getAttribute('accept') || '', /image\/\*/);
  assert.match(await page.locator('#attach-button').getAttribute('title') || '', /text only/i);
  await page.setInputFiles('#pdf-input', { name: 'blocked.png', mimeType: 'image/png', buffer: png1px });
  await page.locator('.attachment-chip.error').waitFor();
  const errText = await page.locator('.attachment-chip.error .attachment-error').innerText();
  assert.match(errText, /qwen4-35b-a3b-24gb-vision/);
  assert.doesNotMatch(errText, /mmproj/i);
  await page.click('.attachment-chip .remove');

  // 3. Settings panel shows the vision preset switch and cost note and submits bline_preset.
  await page.click('#settings-toggle');
  await page.locator('#s-bline-vision').waitFor();
  const note = await page.locator('#s-bline-vision-note').innerText();
  assert.match(note, /0\.9 GB/);
  assert.match(note, /550 fewer experts/);
  await page.check('#s-bline-vision');
  await page.click('#s-apply');
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === 'Saved.');
  assert.equal(editCalls.length, 1);
  assert.deepEqual(editCalls[0], { reload: true, bline_preset: 'qwen4-35b-a3b-24gb-vision' });

  // 4. Probed vision-enabled B-Line accepts images and forwards them.
  state = {
    loaded: true,
    vision_supported: true,
    capabilities: ['chat', 'completion', 'vision'],
    bline_preset: 'qwen4-35b-a3b-24gb-vision',
    enabled: true,
  };
  await page.goto(`${origin}/chat?model=bline-qwen4`);
  await page.waitForFunction(() => document.querySelector('#attach-button')?.dataset.visionState === 'yes');
  assert.match(await page.locator('#pdf-input').getAttribute('accept') || '', /image\/\*/);
  await page.setInputFiles('#pdf-input', { name: 'ok.png', mimeType: 'image/png', buffer: png1px });
  await page.waitForFunction(() => {
    const chip = document.querySelector('.attachment-chip');
    return chip && !chip.classList.contains('processing') && !chip.classList.contains('error');
  });
  await page.fill('#message-input', 'Describe this');
  await page.press('#message-input', 'Enter');
  await page.waitForSelector('.message.assistant .turn-action');
  assert.equal(chatCalls.length, 2);
  assert.ok(chatCalls[1].messages[0].content.some(p => p.type === 'image_url'));
}

export async function testPg26SettingsReloadOutcomeAndRevert({ page, origin }) {
  let state = {
    loaded: true,
    state: 'ready',
    ctx: 8192,
    cache_type_k: 'q8_0',
    cache_type_v: 'q8_0',
    parallel: 1,
    reloading: false,
    reload_error: null,
    can_revert_settings: false,
  };
  let lastGood = { ctx: 8192, cache_type_k: 'q8_0', cache_type_v: 'q8_0', parallel: 1 };
  let releaseDelayedStatus = null;
  let onDelayedStatusStarted = null;
  let delayNextStatus = false;
  let revertRecipe = null;
  const calls = [];
  await page.route('**/v1/models', route => route.fulfill(json({
    ...MODELS,
    data: MODELS.data.map(m => m.id === 'qwen'
      ? { ...m, metadata: { ...m.metadata, loaded: state.loaded, ctx: state.ctx } }
      : m),
  })));
  await page.route('**/admin/status', async route => {
    const payload = {
      ...ADMIN_STATUS,
      models: ADMIN_STATUS.models.map(m => m.name === 'qwen' ? {
        ...m,
        loaded: state.loaded,
        state: state.state,
        ctx: state.ctx,
        cache_type_k: state.cache_type_k,
        cache_type_v: state.cache_type_v,
        parallel: state.parallel,
        reloading: state.reloading,
        reload_error: state.reload_error,
        can_revert_settings: state.can_revert_settings,
      } : m),
    };
    if (delayNextStatus) {
      delayNextStatus = false;
      const waitGate = new Promise(resolve => { releaseDelayedStatus = resolve; });
      if (onDelayedStatusStarted) { onDelayedStatusStarted(); onDelayedStatusStarted = null; }
      await waitGate;
    }
    return route.fulfill(json(payload));
  });
  await page.route('**/admin/models/qwen/edit', route => {
    const body = route.request().postDataJSON();
    calls.push({ action: body.preview ? 'preview' : 'edit', body });
    if (body.preview) return route.fulfill(json({ preview: true, vram_estimate: { estimated_mb: 7000, headroom_mb: 17576, fit: true } }));
    if (body.ctx != null) state.ctx = body.ctx;
    if (body.cache_type_k) state.cache_type_k = body.cache_type_k;
    state.loaded = false;
    state.state = 'loading';
    state.reloading = true;
    state.reload_error = null;
    state.can_revert_settings = false;
    return route.fulfill(json({ reloading: true }));
  });
  await page.route('**/admin/models/qwen/revert', route => {
    calls.push({ action: 'revert' });
    const recipe = revertRecipe ?? { ctx: lastGood.ctx, cache_type_k: lastGood.cache_type_k, cache_type_v: lastGood.cache_type_v, parallel: lastGood.parallel };
    state = {
      ...state,
      ctx: recipe.ctx ?? null,
      cache_type_k: recipe.cache_type_k ?? null,
      cache_type_v: recipe.cache_type_v ?? null,
      parallel: recipe.parallel ?? null,
      loaded: false,
      state: 'loading',
      reloading: true,
      reload_error: null,
      can_revert_settings: false,
    };
    return route.fulfill(json({
      reverted: true,
      reloading: true,
      recipe,
      kv_class: 'default',
      llama_server: '',
      env: {},
      idle_unload_minutes: 0,
      bline_preset: null,
    }));
  });

  await openChat(page, origin);
  await page.click('#settings-toggle');
  await page.locator('#s-ctx').waitFor();

  // 1. Apply change while loaded -> stale in-flight poll completing after Apply is ignored -> next poll shows success.
  delayNextStatus = true;
  const delayedStarted = new Promise(resolve => { onDelayedStatusStarted = resolve; });
  const stalePoll = page.evaluate(() => fetchStatus());
  await delayedStarted;
  await page.selectOption('#s-ctk', 'q4_0');
  await page.click('#s-apply');
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === 'Saved. Reloading the model...');
  if (releaseDelayedStatus) { releaseDelayedStatus(); releaseDelayedStatus = null; }
  await stalePoll;
  // Stale poll (which captured loaded=true, reloading=false before Apply) must NOT end reloading state.
  assert.equal(await page.locator('#s-feedback').innerText(), 'Saved. Reloading the model...');
  assert.equal(await page.locator('#s-revert').isVisible(), false);

  // Switch models mid-reload and back: reload progress is preserved.
  await page.click('#settings-toggle');
  await choosePaperModel(page, 'gemma');
  await page.click('#settings-toggle');
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === '');
  await page.click('#settings-toggle');
  await choosePaperModel(page, 'qwen');
  await page.click('#settings-toggle');
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === 'Saved. Reloading the model...');

  state = { ...state, loaded: true, state: 'ready', reloading: false, reload_error: null, can_revert_settings: false };
  lastGood = { ctx: 8192, cache_type_k: 'q4_0', cache_type_v: 'q8_0', parallel: 1 };
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === 'Loaded with the new settings.');

  // 2. Two consecutive failed edits -> keeps revert button and shows latest failure reason.
  await page.fill('#s-ctx', '131072');
  await page.click('#s-apply');
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === 'Saved. Reloading the model...');
  state = { ...state, loaded: false, state: 'idle', reloading: false, reload_error: 'Out of GPU memory', can_revert_settings: true };
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === 'Reload failed: Out of GPU memory');
  assert.equal(await page.locator('#s-revert').isVisible(), true);
  assert.equal(await page.locator('#s-revert').innerText(), 'Go back to the old settings');

  await page.fill('#s-ctx', '98304');
  await page.click('#s-apply');
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === 'Saved. Reloading the model...');
  state = { ...state, loaded: false, state: 'idle', reloading: false, reload_error: 'Context too large', can_revert_settings: true };
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === 'Reload failed: Context too large');
  assert.equal(await page.locator('#s-revert').isVisible(), true);

  // Validation error while reload_error is active keeps error color and is not clobbered by status poll.
  await page.fill('#s-rbudget', '-5');
  await page.click('#s-apply');
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent.includes('Thinking budget'));
  const valColor = await page.locator('#s-feedback').evaluate(el => el.style.color);
  assert.match(valColor, /error|#e8b0b0/);
  await page.evaluate(() => fetchStatus());
  assert.match(await page.locator('#s-feedback').innerText(), /Thinking budget/);
  await page.fill('#s-rbudget', '');

  // 3. Revert with focus staying inside #s-revert still updates inputs.
  const editsBeforeRevert = calls.filter(c => c.action === 'edit').length;
  await page.focus('#s-revert');
  await page.click('#s-revert');
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === 'Reverted. Reloading the model...');
  assert.equal(calls.filter(c => c.action === 'revert').length, 1);
  assert.equal(calls.filter(c => c.action === 'edit').length, editsBeforeRevert);
  assert.equal(await page.inputValue('#s-ctx'), '8192');
  assert.equal(await page.inputValue('#s-ctk'), 'q4_0');

  state = { ...state, loaded: true, state: 'ready', reloading: false, reload_error: null, can_revert_settings: false };
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === 'Loaded with the old settings.');
  assert.equal(await page.locator('#s-revert').isVisible(), false);

  // 4. External clear of reload_error clears the error banner on poll.
  state = { ...state, loaded: false, state: 'idle', reloading: false, reload_error: 'External failure', can_revert_settings: true };
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === 'Reload failed: External failure');
  state = { ...state, loaded: true, state: 'ready', reloading: false, reload_error: null, can_revert_settings: false };
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === '');
  assert.equal(await page.locator('#s-revert').isVisible(), false);

  // 5. Empty-recipe revert restores defaults cleanly via Object.hasOwn when server sends null fields.
  await page.fill('#s-ctx', '65536');
  await page.click('#s-apply');
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === 'Saved. Reloading the model...');
  state = { ...state, loaded: false, state: 'idle', reloading: false, reload_error: 'OOM', can_revert_settings: true };
  await page.evaluate(() => fetchStatus());
  await page.waitForFunction(() => document.querySelector('#s-revert')?.hidden === false);
  revertRecipe = {};
  await page.click('#s-revert');
  await page.waitForFunction(() => document.querySelector('#s-feedback')?.textContent === 'Reverted. Reloading the model...');
  assert.equal(await page.inputValue('#s-ctx'), '32768');
  assert.equal(await page.inputValue('#s-ctk'), 'q8_0');
  assert.equal(await page.inputValue('#s-ctv'), 'q8_0');
}
