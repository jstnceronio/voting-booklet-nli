import { PodcastCoverage } from './PodcastCoverage.jsx';
import { useLanguage } from '../i18n.js';
import { CheckCircle2, Circle, CircleAlert, Download, FileText, Headphones, LoaderCircle, RotateCcw } from 'lucide-react';
import { active, formatDuration, podcastStages } from '../api.js';
import { Alert, AlertDescription } from './ui/alert';
import { Button } from './ui/button';

const legacyStages = [
  { id: 'dialogue', title: 'Dialog schreiben' },
  { id: 'audio', title: 'Audio aufnehmen' },
  { id: 'review', title: 'Aussagen prüfen' },
];

const verifiedStages = [
  { id: 'verification', title: 'Dialog schreiben und prüfen' },
  { id: 'audio', title: 'Audio aufnehmen' },
];

export function PodcastResult({ job, onResume, onRetry, canStart }) {
  const { t } = useLanguage();
  if (!job) {
    return (
      <div className="flex min-h-52 flex-col items-center justify-center gap-3 px-4 py-8 text-center">
        <Headphones className="size-6 text-muted-foreground" aria-hidden="true" />
        <h3 className="text-lg font-semibold">{t('Die Vorlage als Gespräch')}</h3>
        <p className="max-w-sm leading-relaxed text-muted-foreground">{t('Erstellen Sie einen Podcast. Aufnahme, Transkript und Faktenprüfung erscheinen hier.')}</p>
      </div>
    );
  }

  const audio = job.artifacts['podcast.wav'];
  const stages = job.strict || job.stage === 'verification' ? verifiedStages : legacyStages;
  const currentStage = stages.findIndex(stage => stage.id === job.stage);
  const failed = ['failed', 'interrupted'].includes(job.status);
  let message = podcastStages[job.stage] || 'Der Auftrag wird vorbereitet.';

  if (failed) {
    message = job.error || 'Die Erstellung wurde unterbrochen. Setzen Sie den gespeicherten Auftrag fort.';
  } else if (job.stage === 'complete' && job.review_status !== 'complete') {
    message = 'Aufnahme bereit. Faktenprüfung unvollständig.';
  }

  return (
    <div className="space-y-5">
      <h3 className="text-lg font-semibold leading-snug">{job.vote}</h3>
      <ol className="divide-y" aria-label={t('Schritte der Podcast-Erstellung')}>
        {stages.map((stage, index) => {
          const incomplete = stage.id === 'review' && job.stage === 'complete' && job.review_status !== 'complete';
          const done = !incomplete && (job.stage === 'complete' || currentStage > index);
          const current = currentStage === index;
          let status = 'Ausstehend';
          let Icon = Circle;

          if (incomplete) { status = 'Unvollständig'; Icon = CircleAlert; }
          else if (done) { status = 'Abgeschlossen'; Icon = CheckCircle2; }
          else if (current) {
            status = failed ? 'Unterbrochen' : 'In Bearbeitung';
            Icon = failed ? CircleAlert : LoaderCircle;
          }

          return (
            <li key={stage.id} className="flex items-center gap-3 py-3" aria-current={current ? 'step' : undefined}>
              <Icon aria-hidden="true" className={`size-4 shrink-0 ${done ? 'text-emerald-700' : 'text-muted-foreground'} ${current && !failed ? 'animate-spin' : ''}`} />
              <span className="text-sm font-medium">{t(stage.title)}</span>
              <span className="ml-auto text-right text-sm text-muted-foreground">{t(status)}</span>
            </li>
          );
        })}
      </ol>

      {failed ? <Alert variant="destructive"><AlertDescription>{t(message)}</AlertDescription></Alert>
        : <p className="text-sm leading-relaxed text-muted-foreground" role="status">{t(message)}</p>}
      {active(job) && job.stage === 'queued' && <LoaderCircle className="size-4 animate-spin text-muted-foreground" aria-label={t('Podcast wird vorbereitet')} />}

      {audio && (
        <div className="space-y-3 border-t pt-5">
          <div className="flex items-baseline justify-between gap-3">
            <h4 className="font-semibold">{t('Aufnahme')}</h4>
            {job.duration_seconds && <span className="text-sm tabular-nums text-muted-foreground">{formatDuration(job.duration_seconds)} Min.</span>}
          </div>
          <audio controls preload="metadata" src={audio} className="w-full" aria-label={t('Podcast mit Anna und Ryan anhören')} />
        </div>
      )}

      {Object.keys(job.artifacts).length > 0 && (
        <div className="flex flex-wrap gap-2">
          {audio && <Button variant="outline" size="sm" asChild><a href={audio} download="podcast.wav"><Download />{t('WAV herunterladen')}</a></Button>}
          {job.artifacts['final-script.md'] && <Button variant="outline" size="sm" asChild><a href={job.artifacts['final-script.md']} target="_blank" rel="noreferrer"><FileText />{t('Transkript öffnen')}</a></Button>}
          {job.artifacts['review.html'] && <Button variant="outline" size="sm" asChild><a href={job.artifacts['review.html']} target="_blank" rel="noreferrer"><CheckCircle2 />{t('Prüfbericht öffnen')}</a></Button>}
        </div>
      )}

      {audio && job.status === 'complete' && job.review_status === 'complete' &&
        <PodcastCoverage key={job.id} job={job} />}

      {job.can_resume && (
        <Button variant="outline" className="h-auto min-h-10 whitespace-normal" disabled={!canStart} onClick={onResume}>
          <RotateCcw />{t(audio ? 'Faktenprüfung fortsetzen' : 'Gespeicherten Auftrag fortsetzen')}
        </Button>
      )}
      {failed && !job.can_resume && <Button variant="outline" disabled={!canStart} onClick={onRetry}><RotateCcw />{t('Podcast erneut starten')}</Button>}
    </div>
  );
}
