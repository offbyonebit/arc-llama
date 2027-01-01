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
