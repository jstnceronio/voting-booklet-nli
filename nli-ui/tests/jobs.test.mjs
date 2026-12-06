import test from 'node:test';
import assert from 'node:assert/strict';
import { formatDuration, jobStatus, jobTitle } from '../src/api.js';

test('job labels distinguish a finished recording from a completed review', () => {
  const podcast = { kind: 'podcast', status: 'complete', vote: 'Vorlage', review_status: 'partial' };
  assert.equal(jobStatus(podcast), 'Prüfung unvollständig');
  assert.equal(jobStatus({ ...podcast, review_status: 'complete' }), 'Podcast bereit');
  assert.equal(jobTitle(podcast), 'Podcast · Vorlage');
  assert.equal(jobStatus({ ...podcast, status: 'interrupted' }), 'Unterbrochen');
  assert.equal(jobStatus({ ...podcast, status: 'failed' }), 'Fehlgeschlagen');
  assert.equal(jobStatus({ ...podcast, status: 'running' }), 'In Bearbeitung');
});

test('claim history uses the actual model label and original claim', () => {
  const job = { kind: 'check', status: 'complete', claim: 'Original statement', result: { label: 2 } };
  assert.equal(jobTitle(job), 'Original statement');
  assert.equal(jobStatus(job), 'Widerspruch zur Quelle');
});

test('duration uses measured minutes and zero-padded seconds', () => {
  assert.equal(formatDuration(481.9), '8:01');
  assert.equal(formatDuration(600), '10:00');
});
