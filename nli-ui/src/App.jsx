import { useEffect, useRef, useState } from 'react';
import { active } from './api.js';
import { useJobs } from './useJobs.js';
import { BookletViewer } from './components/BookletViewer.jsx';
import { ClaimResult } from './components/ClaimResult.jsx';
import { JobHistory } from './components/JobHistory.jsx';
import { PodcastResult } from './components/PodcastResult.jsx';
import { RequestForm } from './components/RequestForm.jsx';
import { Section } from './components/Section.jsx';
import { ballots, ballotDateLabels, defaultBallot, formatBallotDate } from './ballots.js';
import { LanguageContext, languages, translate } from './i18n.js';
import { Label } from './components/ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from './components/ui/select';
import { Alert, AlertDescription, AlertTitle } from './components/ui/alert';

export function App() {
  const [language, setLanguage] = useState(() => {
    const saved = new URLSearchParams(window.location.search).get('language');
    return Object.hasOwn(languages, saved) ? saved : 'de';
  });
  const [ballotDate, setBallotDate] = useState(() => {
    const saved = new URLSearchParams(window.location.search).get('ballot_date');
    return Object.hasOwn(ballots, saved) ? saved : defaultBallot;
  });
  const edition = ballots[ballotDate][language];
  const t = (message, values) => translate(language, message, values);
  const { jobs, configuration, connection, connectionError, submitting, start } = useJobs(language, ballotDate);
  const [mode, setMode] = useState('check');
  const [proposal, setProposal] = useState(() => Object.keys(edition.proposals)[0]);
  const [claim, setClaim] = useState('');
  const [evidenceRag, setEvidenceRag] = useState(true);
  const [bookletMode, setBookletMode] = useState('scoped');
  const [selectedId, setSelectedId] = useState(null);
  const [error, setError] = useState('');
  const [page, setPage] = useState(() => edition.proposals[proposal]);
  const [evidenceSelection, setEvidenceSelection] = useState(null);
  const [resultOpen, setResultOpen] = useState(true);
  const [bookOpen, setBookOpen] = useState(true);
  const [historyOpen, setHistoryOpen] = useState(false);
  const initialJobId = useRef(new URLSearchParams(window.location.search).get('job'));
  const restored = useRef(false);
  const resultRef = useRef(null);
  const sourceRef = useRef(null);

  const selectedJob = jobs.find(job => job.id === selectedId);
  const currentJobs = jobs.filter(job =>
    (job.ballot_date ?? defaultBallot) === ballotDate && (job.language ?? 'de') === language
    && job.kind === mode && job.vote === proposal,
  );
  const job = currentJobs.includes(selectedJob) ? selectedJob : mode === 'podcast' ? currentJobs.at(-1) : null;
  const runningJob = jobs.find(saved => saved.kind === mode && active(saved));
  const ready = connection === 'connected' && Boolean(configuration?.[`${mode}_ready`]);
  const ragAvailable = configuration?.evidence_rag_available;
  const claimMode = ragAvailable ? bookletMode : 'scoped';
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

  useEffect(() => {
    document.documentElement.lang = language;
    const url = new URL(window.location.href);
    url.searchParams.set('language', language);
    url.searchParams.set('ballot_date', ballotDate);
    window.history.replaceState(null, '', url);
  }, [language, ballotDate]);

  function selectId(id) {
    setSelectedId(id);
    const url = new URL(window.location.href);
    if (id) url.searchParams.set('job', id);
    else url.searchParams.delete('job');
    window.history.replaceState(null, '', url);
  }

  function selectJob(saved) {
    const savedLanguage = saved.language ?? 'de';
    const savedBallot = saved.ballot_date ?? defaultBallot;
    setLanguage(savedLanguage);
    setBallotDate(savedBallot);
    setPage(ballots[savedBallot][savedLanguage].proposals[saved.vote]);
    setEvidenceSelection(null);
    setMode(saved.kind);
    setProposal(saved.vote);
    setClaim(saved.claim || '');
    if (saved.kind === 'check') {
      setEvidenceRag(Boolean(saved.evidence_rag));
      setBookletMode(saved.booklet_mode ?? 'scoped');
    }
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

  function changeLanguage(value) {
    const index = Object.keys(edition.proposals).indexOf(proposal);
    const choices = Object.keys(ballots[ballotDate][value].proposals);
    setLanguage(value);
    changeProposal(choices[index] ?? choices[0], ballots[ballotDate][value]);
  }

  function changeBallot(value) {
    const nextEdition = ballots[value][language];
    setBallotDate(value);
    changeProposal(Object.keys(nextEdition.proposals)[0], nextEdition);
  }

  function changeProposal(value, nextEdition = edition) {
    setProposal(value);
    selectId(null);
    setEvidenceSelection(null);
    setError('');
    setPage(nextEdition.proposals[value]);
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
      setError(t('Bitte geben Sie eine konkrete Behauptung ein.'));
      return;
    }

    setError('');
    try {
      const accepted = await start(mode, proposal, claim, resumeId, {
        bookletMode: claimMode, evidenceRag: Boolean(ragAvailable && evidenceRag && claimMode === 'scoped'),
      });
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
    <LanguageContext.Provider value={language}>
      <a className="sr-only fixed left-4 top-4 z-50 rounded-md bg-primary px-4 py-3 text-primary-foreground focus:not-sr-only" href="#results">{t('Zum Ergebnis springen')}</a>
      <main className="workspace">
        <aside className="task-panel" aria-label={t('Auftrag eingeben')}>
          <div className="task-controls">
            <div className="mb-8 space-y-1">
              <h1 className="text-2xl font-semibold tracking-tight">voting-nli</h1>
            </div>

            <div className="mb-5 space-y-2">
              <Label htmlFor="ballot-date">{ballotDateLabels[language]}</Label>
              <Select value={ballotDate} onValueChange={changeBallot} disabled={submitting}>
                <SelectTrigger id="ballot-date" className="h-11 w-full"><SelectValue /></SelectTrigger>
                <SelectContent position="popper">
                  {Object.keys(ballots).reverse().map(date => (
                    <SelectItem key={date} value={date}>{formatBallotDate(date, language)}</SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>

            <div className="mb-5 space-y-2">
              <Label htmlFor="booklet-language">{t('Sprache und Büchlein')}</Label>
              <Select value={language} onValueChange={changeLanguage} disabled={submitting}>
                <SelectTrigger id="booklet-language" className="h-11 w-full"><SelectValue /></SelectTrigger>
                <SelectContent position="popper">
                  {Object.entries(languages).map(([code, name]) => <SelectItem key={code} value={code} lang={code}>{name}</SelectItem>)}
                </SelectContent>
              </Select>
            </div>

            <RequestForm mode={mode} onModeChange={changeMode} proposal={proposal} onProposalChange={changeProposal} ballotDate={ballotDate}
              claim={claim} onClaimChange={changeClaim} onSubmit={submit} error={t(error)}
              evidenceRag={evidenceRag} onEvidenceRagChange={setEvidenceRag} evidenceRagAvailable={ragAvailable}
              bookletMode={claimMode} onBookletModeChange={setBookletMode}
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

            <div ref={sourceRef} tabIndex={-1} className="focus-region source-panel min-w-0" aria-label={t('Abstimmungsbüchlein')}>
              <Section title={t('Originalquelle')} id="booklet-content" open={bookOpen} onOpenChange={setBookOpen}>
                <BookletViewer key={`${ballotDate}-${language}`} ballotDate={ballotDate} page={page} onPageChange={setPage}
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
