import { useEffect, useRef, useState } from 'react';
import { request } from './api.js';

export function useJobs() {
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
        const data = await request('/api/jobs', undefined, controller.signal);
        if (controller.signal.aborted) return;
        // A poll started before submission must not erase the newly accepted job.
        if (startedAt === revision.current) setJobs(data.jobs);
        setConfiguration(data.configuration);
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
  }, []);

  async function start(mode, vote, claim, resumeId) {
    if (pending.current) return null;
    pending.current = true;
    revision.current += 1;
    setSubmitting(true);

    try {
      const path = resumeId ? `/api/jobs/${resumeId}/resume`
        : mode === 'check' ? '/api/check' : '/api/podcasts';
      const job = await request(path, { vote, claim: claim.trim() });
      revision.current += 1;
      setJobs(current => [...current.filter(saved => saved.id !== job.id), job]);
      return job;
    } finally {
      pending.current = false;
      setSubmitting(false);
    }
  }

  return { jobs, configuration, connection, connectionError, submitting, start };
}
