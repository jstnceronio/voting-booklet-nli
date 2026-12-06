import test from 'node:test';
import assert from 'node:assert/strict';
import { active, request } from '../src/api.js';

test('submits JSON to the backend and preserves the real job result', async t => {
  const result = { id: 'job', result: { label: 2, evidence: [{ page: 7, text: 'Original' }] } };
  t.mock.method(globalThis, 'fetch', async (path, options) => {
    assert.equal(path, '/api/check');
    assert.equal(options.method, 'POST');
    assert.equal(options.headers['Content-Type'], 'application/json');
    assert.deepEqual(JSON.parse(options.body), { claim: 'A claim', vote: 'Proposal' });
    return { ok: true, json: async () => result };
  });
  assert.deepEqual(await request('/api/check', { claim: 'A claim', vote: 'Proposal' }), result);
});

test('backend errors, unavailable servers and static hosting are actionable', async t => {
  const fetch = t.mock.method(globalThis, 'fetch');
  fetch.mock.mockImplementation(async () => ({ ok: false, json: async () => ({ error: 'Configuration missing' }) }));
  await assert.rejects(request('/api/podcasts', {}), /Configuration missing/);
  fetch.mock.mockImplementation(async () => { throw new TypeError('Network error'); });
  await assert.rejects(request('/api/jobs'), /make ui/);
  fetch.mock.mockImplementation(async () => ({ ok: true, json: async () => { throw new SyntaxError(); } }));
  await assert.rejects(request('/api/jobs'), /Python-Backend/);
});

test('only queued and running jobs block a new request', () => {
  assert.ok(active({ status: 'queued' }));
  assert.ok(active({ status: 'running' }));
  for (const status of ['complete', 'failed', 'interrupted']) assert.equal(active({ status }), false);
  assert.ok(!active(null));
});

test('abort signals survive cancellation without turning into a connection error', async t => {
  const controller = new AbortController();
  controller.abort();
  t.mock.method(globalThis, 'fetch', async (_path, options) => {
    assert.equal(options.signal, controller.signal);
    throw new DOMException('Cancelled', 'AbortError');
  });
  await assert.rejects(request('/api/jobs', undefined, controller.signal), { name: 'AbortError' });
});
