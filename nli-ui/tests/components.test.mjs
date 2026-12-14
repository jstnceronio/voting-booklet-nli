import test from 'node:test';
import assert from 'node:assert/strict';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { build } from 'esbuild';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const render = (Component, props) => renderToStaticMarkup(React.createElement(Component, props));

// Bundle JSX with Vite's installed compiler without starting a development server.
test('shadcn views preserve results, recovery and form accessibility', async t => {
  const cache = `${root}/node_modules/.cache`;
  await mkdir(cache, { recursive: true });
  const temporary = await mkdtemp(`${cache}/component-test-`);
  t.after(() => rm(temporary, { recursive: true, force: true }));
  await build({
    stdin: {
      contents: `export { ClaimResult } from './src/components/ClaimResult.jsx';
        export { PodcastResult } from './src/components/PodcastResult.jsx';
        export { RequestForm, proposals } from './src/components/RequestForm.jsx';
        export { BookletViewer, EvidenceHighlights } from './src/components/BookletViewer.jsx';
        export { LanguageContext } from './src/i18n.js';`,
      resolveDir: root,
    },
    alias: { '@': `${root}/src` },
    bundle: true,
    packages: 'external',
    platform: 'node',
    format: 'esm',
    splitting: true,
    entryNames: 'components',
    outdir: temporary,
    outExtension: { '.js': '.mjs' },
    jsx: 'automatic',
  });
  const modulePath = `${temporary}/components.mjs`;
  const { ClaimResult, PodcastResult, RequestForm, proposals, BookletViewer, EvidenceHighlights, LanguageContext } = await import(pathToFileURL(modulePath));

  await t.test('each language loads the matching booklet and result labels', () => {
    for (const [language, label] of [['de', 'Nicht ausreichend belegt'], ['fr', 'Preuves insuffisantes'],
      ['it', 'Prove insufficienti'], ['en', 'Insufficient evidence']]) {
      const job = { status: 'complete', result: { label: 1, evidence: [] }, artifacts: {} };
      const localized = component => renderToStaticMarkup(
        React.createElement(LanguageContext.Provider, { value: language }, component),
      );
      const viewer = localized(React.createElement(BookletViewer, { page: 1, ballotDate: '2026-11-29' }));
      assert.ok(viewer.includes(`/booklet/2026_11_29_${language}.pdf#page=1`));
      assert.ok(localized(React.createElement(ClaimResult, { job })).includes(label));
      if (language === 'en') assert.match(viewer, /Unofficial summary/);
    }
  });

  await t.test('claim evidence is escaped and the real JSON artifact remains downloadable', () => {
    const html = render(ClaimResult, {
      job: {
        status: 'complete', claim: '<script>example</script>', vote: proposals[0],
        result: { label: 2, evidence: [{ page: 7, text: '<Original quotation>' }] },
        artifacts: { 'check.json': '/api/jobs/saved/check.json' },
      },
    });
    assert.match(html, /Widerspruch zur Quelle/);
    assert.match(html, /&lt;script&gt;example&lt;\/script&gt;/);
    assert.match(html, /&lt;Original quotation&gt;/);
    assert.match(html, /Seite 7 im Büchlein ansehen/);
    assert.match(html, /href="\/api\/jobs\/saved\/check.json"/);
    assert.match(html, /data-slot="badge"/);
    assert.doesNotMatch(html, /<script>/);
  });

  await t.test('new podcasts verify claims before recording', () => {
    const html = render(PodcastResult, {
      job: { vote: proposals[0], status: 'running', stage: 'verification', strict: true, artifacts: {} },
    });
    assert.match(html, /Dialog schreiben und prüfen.*Audio aufnehmen/);
    assert.doesNotMatch(html, /<audio|Aufnahme ist bereit/);
  });

  await t.test('finished audio with a partial review stays incomplete and offers resume', () => {
    const html = render(PodcastResult, {
      job: {
        vote: proposals[0], status: 'complete', stage: 'complete', review_status: 'partial',
        can_resume: true, duration_seconds: 481,
        artifacts: { 'podcast.wav': '/audio.wav', 'review.html': '/review.html' },
      },
      canStart: true,
    });
    assert.match(html, /Faktenprüfung unvollständig/);
    assert.match(html, /Aussagen prüfen<\/span><span[^>]*>Unvollständig/);
    assert.match(html, /Faktenprüfung fortsetzen/);
    assert.match(html, /8:01 Min/);
    assert.match(html, /src="\/audio.wav"/);
  });

  await t.test('coverage exposes the score, verified transcript and source for a missing topic', () => {
    const job = { id: 'test', language: 'fr', ballot_date: '2026-11-29', status: 'complete', stage: 'complete',
      review_status: 'complete', artifacts: { 'podcast.wav': '/audio.wav' }, coverage: { topics: [
        { title: 'Coûts', page: 4, quote: 'Extrait', match: { turn_id: 't002', text: 'Dialogue' } },
        { title: 'Exceptions', page: 6, quote: 'Autre extrait', match: null },
      ] } };
    const html = render(PodcastResult, { job });
    assert.match(html, /50%/);
    assert.match(html, /1 von 2 Quellenthemen/);
    assert.match(html, /Ohne Beleg/);
    assert.match(html, /t002/);
    assert.match(html, /2026_11_29_fr.pdf#page=6/);

    job.coverage.topics.push({ title: 'Recommandation', page: 7, quote: 'Source', match: null, unchecked: true });
    const partial = render(PodcastResult, { job });
    assert.match(partial, /Nicht geprüft/);
    assert.match(partial, /Offene Themen erneut prüfen/);
  });

  await t.test('a recording failure keeps the transcript and disables resume when unavailable', () => {
    const html = render(PodcastResult, {
      job: {
        vote: proposals[0], status: 'failed', stage: 'audio', can_resume: true,
        error: 'Recording failed', artifacts: { 'final-script.md': '/transcript.md' },
      },
      canStart: false,
    });
    assert.match(html, /href="\/transcript.md"/);
    assert.match(html, /role="alert"/);
    assert.match(html, /disabled=""/);
    assert.match(html, /Gespeicherten Auftrag fortsetzen/);
  });

  await t.test('the form has labelled tabs and controls, and offline submission is disabled', () => {
    const html = render(RequestForm, {
      mode: 'check', proposal: proposals[0], claim: '', ready: false,
    });
    assert.match(html, /role="tablist"/);
    assert.match(html, /aria-label="Arbeitsbereich"/);
    assert.match(html, /role="tabpanel"/);
    assert.match(html, /for="claim"/);
    assert.match(html, /for="proposal"/);
    assert.match(html, /type="submit"[^>]*disabled=""/);
  });

  await t.test('additional citation search is a claim-only option', () => {
    const props = { mode: 'check', proposal: proposals[0], claim: 'A claim', ready: true,
      evidenceRag: true, onEvidenceRagChange() {} };
    const available = render(RequestForm, { ...props, evidenceRagAvailable: true });
    assert.match(available, /for="evidence-rag">Zusätzlichen Beleg suchen/);
    assert.match(available, /<input [^>]*id="evidence-rag"[^>]*checked=""/);
    const unavailable = render(RequestForm, { ...props, evidenceRagAvailable: false });
    assert.match(unavailable, /<input [^>]*id="evidence-rag"[^>]*disabled=""/);
    assert.match(unavailable, /Lokale Belegsuche auf dem Server nicht verfügbar/);
    assert.doesNotMatch(render(RequestForm, { ...props, mode: 'podcast', evidenceRagAvailable: true }), /id="evidence-rag"/);
  });

  await t.test('retrieval-first uses a separate claim method without the post-verdict toggle', () => {
    const html = render(RequestForm, {
      mode: 'check', proposal: proposals[0], claim: 'A claim', ready: true,
      evidenceRag: true, evidenceRagAvailable: true, bookletMode: 'retrieval-first',
    });
    assert.match(html, /for="booklet-mode">Prüfmethode/);
    assert.match(html, /Apertus prüft die Behauptung anhand der lokal gefundenen Auszüge/);
    assert.doesNotMatch(html, /id="evidence-rag"/);
  });

  await t.test('the claim result identifies the retrieved quote and explains fallback', () => {
    const job = { status: 'complete', claim: 'A claim', artifacts: {}, result: {
      label: 0, evidence_rag: 'selected', evidence: [
        { page: 3, text: 'A scoped citation.' }, { page: 7, text: 'A retrieved citation.' },
      ],
    } };
    const selected = render(ClaimResult, { job });
    assert.match(selected, /Originalstelle · Seite 3/);
    assert.match(selected, /Zusätzlicher Beleg · Seite 7/);
    job.result.evidence_rag = 'unavailable';
    const fallback = render(ClaimResult, { job });
    assert.match(fallback, /Die ursprünglichen Belege werden angezeigt/);
    assert.doesNotMatch(fallback, /Zusätzlicher Beleg · Seite 7/);
  });

  await t.test('claim checks show the current step and offer retry after a timeout', () => {
    const activeCheck = render(ClaimResult, { job: { status: 'running', stage: 'NLI classification' } });
    assert.match(activeCheck, /Apertus prüft die Behauptung/);
    const timedOut = render(ClaimResult, {
      job: { status: 'failed', error: 'Apertus hat zu lange gebraucht. Starten Sie die Prüfung erneut.' },
      canRetry: true,
    });
    assert.match(timedOut, /Apertus hat zu lange gebraucht/);
    assert.match(timedOut, /Prüfung erneut starten/);
  });

  await t.test('evidence markers use page-relative geometry and the viewer links to the PDF', () => {
    const html = render(EvidenceHighlights, { rects: [{ x: 0.1, y: 0.2, width: 0.3, height: 0.04 }] });
    assert.match(html, /left:10%;top:20%;width:30%;height:4%/);
    assert.match(html, /pointer-events-none/);
    assert.match(html, /aria-hidden="true"/);
    const viewer = render(BookletViewer, { page: 7 });
    assert.match(viewer, /href="\/booklet\/2026_06_14_de.pdf#page=7"/);
    assert.doesNotMatch(viewer, /page-07\.png/);
    assert.match(viewer, /Dokumentvorschau, Seite 7/);
    assert.doesNotMatch(viewer, /Belegstelle markiert/);
  });
});
