import { useLanguage } from '../i18n.js';
import { CheckCircle2, CircleHelp, Download, LoaderCircle, Search, TriangleAlert, XCircle } from 'lucide-react';
import { active, assessmentTitles } from '../api.js';
import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from './ui/accordion';
import { Alert, AlertDescription, AlertTitle } from './ui/alert';
import { Badge } from './ui/badge';
import { Button } from './ui/button';

const assessments = [
  { Icon: CheckCircle2, className: 'border-emerald-200 bg-emerald-50 text-emerald-800' },
  { Icon: CircleHelp, className: 'border-amber-200 bg-amber-50 text-amber-800' },
  { Icon: XCircle, className: 'border-red-200 bg-red-50 text-red-800' },
];

const checkProgress = {
  'reading booklet': 'Das Abstimmungsbüchlein wird gelesen.',
  'NLI classification': 'Apertus prüft die Behauptung.',
  'retrieval-first NLI': 'Apertus prüft die Behauptung anhand der gefundenen Auszüge.',
  'evidence selection': 'Apertus sucht Belegstellen.',
  'proposal evidence and verdict': 'Apertus sucht Belegstellen.',
  'scoped evidence verification': 'Apertus prüft die ausgewählten Belegstellen.',
  'local evidence retrieval': 'Das Büchlein wird lokal nach einem weiteren Beleg durchsucht.',
  'retrieved evidence selection': 'Apertus prüft die ausgewählten Belegstellen.',
};

export function ClaimResult({ job, onShowEvidence, onRetry, canRetry }) {
  const { t } = useLanguage();
  if (!job) {
    return (
      <div className="flex min-h-52 flex-col items-center justify-center gap-3 px-4 py-8 text-center">
        <Search className="size-6 text-muted-foreground" aria-hidden="true" />
        <h3 className="text-lg font-semibold">{t('Bereit für eine Prüfung')}</h3>
        <p className="max-w-sm leading-relaxed text-muted-foreground">{t('Geben Sie eine Behauptung ein, um sie mit dem Abstimmungsbüchlein abzugleichen.')}</p>
      </div>
    );
  }

  if (active(job)) {
    return (
      <div className="flex min-h-52 flex-col items-center justify-center gap-3 px-4 py-8 text-center" role="status">
        <LoaderCircle className="size-6 animate-spin text-primary" aria-hidden="true" />
        <h3 className="text-lg font-semibold">{t('Die Aussage wird geprüft')}</h3>
        <p className="max-w-sm leading-relaxed text-muted-foreground">
          {t(checkProgress[job.stage] ?? 'Quellenabgleich und Suche nach Belegstellen laufen.')}
        </p>
      </div>
    );
  }

  if (job.status !== 'complete') {
    return (
      <div className="space-y-4">
        <Alert variant="destructive">
          <TriangleAlert />
          <AlertTitle>{t(job.status === 'interrupted' ? 'Prüfung unterbrochen' : 'Prüfung fehlgeschlagen')}</AlertTitle>
          <AlertDescription>{t(job.error)}</AlertDescription>
        </Alert>
        <Button variant="outline" disabled={!canRetry} onClick={onRetry}>{t('Prüfung erneut starten')}</Button>
      </div>
    );
  }

  const { label, evidence, evidence_rag: ragStatus } = job.result;
  const { Icon, className } = assessments[label];
  const ragFailed = ['unavailable', 'retrieval_error', 'selection_error', 'invalid_response'].includes(ragStatus);
  const ragSkipped = ['no_candidates', 'abstained'].includes(ragStatus);

  return (
    <div className="space-y-5">
      <Badge variant="outline" className={`max-w-full gap-2 whitespace-normal rounded-md px-3 py-1.5 text-sm ${className}`}>
        <Icon className="size-4 shrink-0" />{t(assessmentTitles[label])}
      </Badge>
      <blockquote className="whitespace-pre-wrap break-words text-lg font-semibold leading-relaxed">{job.claim}</blockquote>
      {label === 1 && <p className="text-muted-foreground">{t('Die Quelle stützt oder widerlegt diese Aussage nicht eindeutig.')}</p>}
      <p className="text-sm text-muted-foreground">{job.vote}</p>
      {job.booklet_mode === 'retrieval-first' && <p className="text-sm text-muted-foreground">{t('Belegsuche zuerst')}</p>}
      {ragFailed && <p className="text-sm text-muted-foreground">
        {t('Zusätzliche Belegsuche fehlgeschlagen. Die ursprünglichen Belege werden angezeigt.')}
      </p>}
      {ragSkipped && <p className="text-sm text-muted-foreground">{t('Kein zusätzlicher Beleg gefunden.')}</p>}

      {evidence.length > 0 && (
        <div className="border-t pt-5">
          <h3 className="mb-2 text-sm font-semibold">{t('Belegstellen')}</h3>
          <Accordion type="multiple" defaultValue={['evidence-0']}>
            {evidence.map((passage, index) => (
              <AccordionItem key={`${passage.page}-${index}`} value={`evidence-${index}`}>
                <AccordionTrigger>{t(
                  ragStatus === 'selected' && index === evidence.length - 1
                    ? 'Zusätzlicher Beleg · Seite {page}' : 'Originalstelle · Seite {page}',
                  { page: passage.page },
                )}</AccordionTrigger>
                <AccordionContent className="space-y-3">
                  <blockquote className="max-h-72 overflow-y-auto break-words text-base leading-relaxed text-muted-foreground">{passage.text}</blockquote>
                  <Button variant="link" className="h-auto whitespace-normal p-0 text-left"
                    onClick={() => onShowEvidence(index)}>{t('Seite {page} im Büchlein ansehen', { page: passage.page })}</Button>
                </AccordionContent>
              </AccordionItem>
            ))}
          </Accordion>
        </div>
      )}

      <Button variant="outline" size="sm" asChild>
        <a href={job.artifacts['check.json']} download="pruefung.json"><Download />{t('JSON herunterladen')}</a>
      </Button>
    </div>
  );
}
