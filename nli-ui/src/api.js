export async function request(path, body, signal) {
  let response;

  try {
    response = await fetch(path, {
      signal,
      ...(body === undefined ? {} : {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      }),
    });
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new Error('Der lokale Server ist nicht erreichbar. Starten Sie ihn mit «make ui».');
  }

  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(data?.error || 'Keine Verbindung zum Python-Backend. Starten Sie «make ui».');
  }
  return data;
}

export const active = job => Boolean(job && ['queued', 'running'].includes(job.status));

export const assessmentTitles = [
  'Durch die Quelle gestützt',
  'Nicht ausreichend belegt',
  'Widerspruch zur Quelle',
];

export const podcastStages = {
  queued: 'Der Auftrag wartet auf den Start.',
  running: 'Der Podcast wird vorbereitet.',
  verification: 'Apertus prüft die Aussagen und überarbeitet unbelegte Stellen vor der Aufnahme.',
  dialogue: 'Anna und Ryans Gespräch wird geschrieben.',
  audio: 'Die Stimmen werden aufgenommen und die Mindestdauer wird geprüft.',
  review: 'Die Aufnahme ist bereit. Ihre Aussagen werden mit dem Büchlein verglichen.',
  complete: 'Aufnahme und automatische Prüfung sind abgeschlossen.',
};

export function jobTitle(job) {
  return job.kind === 'check' ? job.claim : `Podcast · ${job.vote}`;
}

export function jobStatus(job) {
  if (active(job)) return 'In Bearbeitung';
  if (job.status === 'failed') return 'Fehlgeschlagen';
  if (job.status === 'interrupted') return 'Unterbrochen';
  if (job.kind === 'check') return assessmentTitles[job.result?.label] || 'Abgeschlossen';
  return job.review_status === 'complete' ? 'Podcast bereit' : 'Prüfung unvollständig';
}

export function formatDuration(seconds) {
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
}
