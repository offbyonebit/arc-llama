import assert from 'node:assert/strict';
import { ADMIN_STATUS } from './harness.mjs';
export async function testRuntimeCorrectnessWarning({page,origin}) {
  const warning={status:'warning',build:'b100',detail:'Expected a correct short answer'};
  await page.route('**/admin/status',route=>route.fulfill({json:{...ADMIN_STATUS,models:ADMIN_STATUS.models.map(m=>({...m,loaded:true,correctness_check:m.name==='qwen'?warning:null}))}}));
  await page.goto(origin);
  const card=page.locator('.model-card[data-model-name="qwen"]');
  await card.waitFor();
  assert.match(await card.innerText(),/self-check warning.*b100/s);
  assert.match(await card.innerText(),/remains running.*runtime rollback/s);
  assert.equal(await card.getByRole('link',{name:'System details'}).getAttribute('href'),'/#system');
  assert.equal(await page.locator('.model-card[data-model-name="gemma"]').getByText(/self-check warning/).count(),0);
}

export async function testRuntimeCorrectnessWarningUpdatesOnPoll({page,origin}) {
  const warning={status:'warning',build:'b101',detail:'Garbled output detected'};
  let currentWarning=null;
  await page.route('**/admin/status',route=>route.fulfill({json:{...ADMIN_STATUS,models:ADMIN_STATUS.models.map(m=>({...m,loaded:true,correctness_check:m.name==='qwen'?currentWarning:null}))}}));
  await page.goto(origin);
  const card=page.locator('.model-card[data-model-name="qwen"]');
  await card.waitFor();
  assert.equal(await card.getByText(/self-check warning/).count(),0);

  currentWarning=warning;
  await page.evaluate(()=>fetchStatus(true));
  await card.getByText(/self-check warning.*b101/).waitFor({timeout:2000});
  assert.match(await card.innerText(),/Garbled output detected/);
}

export async function testNewModelGarbageWarningNoRollback({page,origin}) {
  const warning={
    status:'warning',
    kind:'new_model',
    build:'b100',
    detail:"This model answers nonsense on your card (driver: os=Windows, driver=32.0.101.8860). Try setting GGML_VK_DISABLE_COOPMAT=1 in this model's settings.",
  };
  await page.route('**/admin/status',route=>route.fulfill({json:{...ADMIN_STATUS,models:ADMIN_STATUS.models.map(m=>({...m,loaded:true,correctness_check:m.name==='qwen'?warning:null}))}}));
  await page.goto(origin);
  const card=page.locator('.model-card[data-model-name="qwen"]');
  await card.waitFor();
  const text=await card.innerText();
  assert.match(text,/This model answers nonsense on your card/);
  assert.match(text,/GGML_VK_DISABLE_COOPMAT=1/);
  assert.doesNotMatch(text,/runtime rollback/i);
}

export async function testBlineCorrectnessWarningAndUnavailable({page,origin}) {
  const warning={
    status:'warning',
    outcome:'wrong_answer',
    engine:'bline',
    kind:'runtime_change',
    build:'v1.5.14',
    detail:"Expected '4' in a short answer",
  };
  const unavailable={
    status:'unavailable',
    outcome:'unavailable',
    engine:'bline',
    build:'v1.5.15',
    detail:'Check could not ask B-Line (HTTP 401).',
  };
  await page.route('**/admin/status',route=>route.fulfill({
    json:{
      ...ADMIN_STATUS,
      models:ADMIN_STATUS.models.map(m=>{
        if (m.name==='qwen') return {...m,loaded:true,correctness_check:warning};
        if (m.name==='gemma') return {...m,engine:'bline',loaded:true,correctness_check:unavailable};
        return m;
      }),
    },
  }));
  await page.goto(origin);
  const qwenCard=page.locator('.model-card[data-model-name="qwen"]');
  await qwenCard.waitFor();
  const qwenText=await qwenCard.innerText();
  assert.match(qwenText,/self-check warning.*v1\.5\.14/s);
  assert.match(qwenText,/updating or reinstalling B-Line/);
  assert.doesNotMatch(qwenText,/runtime rollback/i);
  const settingsLink=qwenCard.getByRole('link',{name:'B-Line settings'});
  assert.equal(await settingsLink.getAttribute('href'),'/#bline');
  assert.equal(await page.locator('.model-card[data-model-name="gemma"]').getByText(/self-check warning/).count(),0);
  await settingsLink.click();
  await page.waitForFunction(()=>location.hash==='#bline');
  await page.locator('.dashboard[data-dashboard-view="discover"]').waitFor();
  assert.equal(await page.locator('#paper-discover').isVisible(),true);
}
