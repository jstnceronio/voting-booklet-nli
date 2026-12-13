import { useEffect, useRef, useState } from 'react';
import { request } from './api.js';

export function useJobs(language, ballotDate) {
  const [jobs, setJobs] = useState([]);
  const [configuration, setConfiguration] = useState(null);
  const [connection, setConnection] = useState('connecting');
  const [connectionError, setConnectionError] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const revision = useRef(0);
  const pending = useRef(false);

  useEffect(() => {
    const controller = new AbortController();
    let timer;

    async function poll() {
      const startedAt = revision.current;
      try {
        const data = await request(`/api/jobs?language=${language}&ballot_date=${ballotDate}`, undefined, controller.signal);
        if (controller.signal.aborted) return;
        // A poll started before submission must not erase the newly accepted job.
        if (startedAt === revision.current) setJobs(data.jobs);
        setConfiguration({ ...data.configuration, language, ballotDate });
        setConnection('connected');
        setConnectionError('');
      } catch (error) {
        if (controller.signal.aborted) return;
        setConnection('offline');
        setConnectionError(error.message);
      }
      timer = setTimeout(poll, 2500);
    }

    poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [language, ballotDate]);

  async function start(mode, vote, claim, resumeId, { bookletMode, evidenceRag }) {
    if (pending.current) return null;
    pending.current = true;
    revision.current += 1;
    setSubmitting(true);

    try {
      const path = resumeId ? `/api/jobs/${resumeId}/resume`
        : mode === 'check' ? '/api/check' : '/api/podcasts';
      const body = { vote, language, ballot_date: ballotDate, claim: claim.trim() };
      if (mode === 'check' && !resumeId) {
        body.booklet_mode = bookletMode;
        body.evidence_rag = evidenceRag;
      }
      const job = await request(path, body);
      revision.current += 1;
      setJobs(current => [...current.filter(saved => saved.id !== job.id), job]);
      return job;
    } finally {
      pending.current = false;
      setSubmitting(false);
    }
  }

  return { jobs, configuration: configuration?.language === language && configuration.ballotDate === ballotDate ? configuration : null, connection, connectionError, submitting, start };
}
