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
