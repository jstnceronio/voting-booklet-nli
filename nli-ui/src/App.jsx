import { useEffect, useRef, useState } from 'react';
import { active } from './api.js';
import { useJobs } from './useJobs.js';
import { BookletViewer } from './components/BookletViewer.jsx';
import { ClaimResult } from './components/ClaimResult.jsx';
import { JobHistory } from './components/JobHistory.jsx';
import { PodcastResult } from './components/PodcastResult.jsx';
import { RequestForm } from './components/RequestForm.jsx';
import { Section } from './components/Section.jsx';
import { Alert, AlertDescription, AlertTitle } from './components/ui/alert';

export function App() {
  const { jobs, configuration, connection, connectionError, submitting, start } = useJobs();
  const [mode, setMode] = useState('check');
  const [proposal, setProposal] = useState(proposals[0]);
  const [claim, setClaim] = useState('');
  const [selectedId, setSelectedId] = useState(null);
  const [error, setError] = useState('');
  const [page, setPage] = useState(3);
  const [evidenceSelection, setEvidenceSelection] = useState(null);
  const [resultOpen, setResultOpen] = useState(true);
  const [bookOpen, setBookOpen] = useState(true);
  const [historyOpen, setHistoryOpen] = useState(false);
  const initialJobId = useRef(new URLSearchParams(window.location.search).get('job'));
  const restored = useRef(false);
  const resultRef = useRef(null);
  const sourceRef = useRef(null);

  const selectedJob = jobs.find(job => job.id === selectedId);
  const currentJobs = jobs.filter(job => job.kind === mode && job.vote === proposal);
  const job = selectedJob?.kind === mode && selectedJob.vote === proposal ? selectedJob
    : mode === 'podcast' ? currentJobs.at(-1) : null;
  const runningJob = jobs.find(saved => saved.kind === mode && active(saved));
  const ready = connection === 'connected' && Boolean(configuration?.[`${mode}_ready`]);
  const canStart = ready && !submitting && !runningJob;

  useEffect(() => {
    if (connection !== 'connected' || restored.current) return;
    restored.current = true;
    const saved = jobs.find(job => job.id === initialJobId.current);
    if (saved) selectJob(saved);
  }, [connection, jobs]);

  useEffect(() => {
    if (job?.status === 'complete') {
      if (job.result?.evidence?.[0]) {
        setPage(job.result.evidence[0].page);
        setEvidenceSelection({ jobId: job.id, index: 0 });
      }
      resultRef.current?.focus({ preventScroll: true });
    }
  }, [job?.id, job?.status]);

  function selectId(id) {
    setSelectedId(id);
    const url = new URL(window.location.href);
    if (id) url.searchParams.set('job', id);
    else url.searchParams.delete('job');
    window.history.replaceState(null, '', url);
  }

  function selectJob(saved) {
    setMode(saved.kind);
    setProposal(saved.vote);
    setClaim(saved.claim || '');
    selectId(saved.id);
    setError('');
    showResult();
  }

  function showResult() {
    setResultOpen(true);
    requestAnimationFrame(() => {
      resultRef.current?.scrollIntoView({ block: 'start' });
      resultRef.current?.focus({ preventScroll: true });
    });
  }

  function changeClaim(value) {
    setClaim(value);
    selectId(null);
    setError('');
  }

  function changeProposal(value) {
    setProposal(value);
    selectId(null);
    setError('');
    setPage(value === proposals[0] ? 4 : 6);
  }

  function changeMode(value) {
    setMode(value);
    selectId(null);
    setError('');
  }

  async function submit(event, resumeId) {
    event?.preventDefault();
    if (!canStart) return;
    if (mode === 'check' && !claim.trim()) {
      setError('Bitte geben Sie eine konkrete Behauptung ein.');
      return;
    }

    setError('');
    try {
      const accepted = await start(mode, proposal, claim, resumeId);
      if (accepted) {
        selectId(accepted.id);
        showResult();
      }
    } catch (failure) {
      setError(failure.message);
    }
  }

  function showEvidence(index) {
    const evidence = job.result.evidence[index];
    setPage(evidence.page);
    setEvidenceSelection({ jobId: job.id, index });
    setBookOpen(true);
    requestAnimationFrame(() => {
      sourceRef.current?.scrollIntoView({ block: 'start' });
      sourceRef.current?.focus({ preventScroll: true });
    });
  }

  return (
    <>
      <a className="sr-only fixed left-4 top-4 z-50 rounded-md bg-primary px-4 py-3 text-primary-foreground focus:not-sr-only" href="#results">Zum Ergebnis springen</a>
      <main className="workspace">
        <aside className="task-panel" aria-label="Auftrag eingeben">
          <div className="task-controls">
            <div className="mb-8 space-y-1">
              <h1 className="text-2xl font-semibold tracking-tight">Abstimmungen</h1>
              <p className="text-sm text-muted-foreground">14. Juni 2026</p>
            </div>

            <RequestForm mode={mode} onModeChange={changeMode} proposal={proposal} onProposalChange={changeProposal}
              claim={claim} onClaimChange={changeClaim} onSubmit={submit} error={error}
              submitting={submitting} runningJob={runningJob} onSelectJob={selectJob} ready={ready} />

            <div className="mt-6 space-y-3 empty:hidden">
              {connection !== 'connected' && (
                <Alert role="status"><AlertDescription>{t(connectionError || 'Verbindung wird hergestellt …')}</AlertDescription></Alert>
              )}
              {configuration?.issues.length > 0 && (
                <Alert role="status">
                  <AlertTitle>{t('Konfiguration vervollständigen')}</AlertTitle>
                  <AlertDescription>
                    <ul className="list-disc space-y-2 pl-4">{configuration.issues.map(issue => <li key={issue}>{t(issue)}</li>)}</ul>
                  </AlertDescription>
                </Alert>
              )}
            </div>
          </div>
        </aside>

        <div className="main-content">
          <div className="review-grid">
            <div className="min-w-0 space-y-5">
              <div id="results" ref={resultRef} tabIndex={-1} className="focus-region" aria-label={t('Auftragsergebnis')}>
                <Section title={mode === 'check' ? t('Prüfergebnis') : 'Podcast'} id="result-content"
                  open={resultOpen} onOpenChange={setResultOpen}>
                  <div className="break-words" aria-busy={active(job)}>
                    {mode === 'check'
                      ? <ClaimResult job={job} onShowEvidence={showEvidence} onRetry={submit} canRetry={canStart} />
                      : <PodcastResult job={job} onResume={() => submit(null, job.id)} onRetry={submit} canStart={canStart} />}
                  </div>
                </Section>
              </div>

              <Section title={t('Verlauf')} detail={jobs.length ? String(jobs.length) : undefined}
                id="history-content" open={historyOpen} onOpenChange={setHistoryOpen}>
                <JobHistory jobs={jobs} selectedId={job?.id} onSelect={selectJob} disabled={submitting} />
              </Section>
            </div>

            <div ref={sourceRef} tabIndex={-1} className="focus-region source-panel min-w-0" aria-label="Abstimmungsbüchlein">
              <Section title="Originalquelle" id="booklet-content" open={bookOpen} onOpenChange={setBookOpen}>
                <BookletViewer page={page} onPageChange={setPage}
                  jobId={mode === 'check' && job?.status === 'complete' ? job.id : null}
                  selection={evidenceSelection} />
              </Section>
            </div>
          </div>
        </div>
      </main>
    </LanguageContext.Provider>
  );
}
