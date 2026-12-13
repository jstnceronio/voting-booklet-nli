import { ballots, ballotDateClaim, defaultBallot } from '../ballots.js';
import { languages, useLanguage } from '../i18n.js';
import { ArrowRight, ChevronDown, Headphones, LoaderCircle, Search } from 'lucide-react';
import { Alert, AlertDescription } from './ui/alert';
import { Button } from './ui/button';
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from './ui/collapsible';
import { Label } from './ui/label';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from './ui/select';
import { Separator } from './ui/separator';
import { Tabs, TabsContent, TabsList, TabsTrigger } from './ui/tabs';
import { Textarea } from './ui/textarea';

export const proposals = Object.keys(ballots[defaultBallot].de.proposals);

export function RequestForm({ mode, onModeChange, proposal, onProposalChange, claim, onClaimChange,
  onSubmit, error, submitting, runningJob, onSelectJob, ready, ballotDate = defaultBallot,
  evidenceRag, onEvidenceRagChange, evidenceRagAvailable, bookletMode = 'scoped', onBookletModeChange }) {
  const { language, t } = useLanguage();
  const edition = ballots[ballotDate][language];
  const followingYear = new Date(ballotDate);
  followingYear.setUTCFullYear(followingYear.getUTCFullYear() + 1);
  const examples = [ballotDate, followingYear].map(date => ballotDateClaim(date, language));
  examples.push(t('Die Vorlage hat keine finanziellen Folgen.'));
  const checking = mode === 'check';
  const busy = submitting || Boolean(runningJob);

  return (
    <Tabs value={mode} onValueChange={onModeChange} className="gap-6">
      <TabsList className="h-11 w-full" aria-label={t('Arbeitsbereich')}>
        <TabsTrigger value="check" disabled={submitting} className="gap-2"><Search />{t('Prüfen')}</TabsTrigger>
        <TabsTrigger value="podcast" disabled={submitting} className="gap-2"><Headphones />Podcast</TabsTrigger>
      </TabsList>

      <form onSubmit={onSubmit} className="space-y-5">
        <fieldset disabled={submitting} className="min-w-0 space-y-5">
          <div className="space-y-2">
            <Label htmlFor="proposal">{t('Vorlage')}</Label>
            <Select value={proposal} onValueChange={onProposalChange} disabled={submitting}>
              <SelectTrigger id="proposal" className="h-11 w-full min-w-0 text-base"><SelectValue /></SelectTrigger>
              <SelectContent position="popper">
                {Object.keys(edition.proposals).map(value => <SelectItem key={value} value={value}>{value}</SelectItem>)}
              </SelectContent>
            </Select>
          </div>

          <TabsContent value="check" className="space-y-2">
            <Label htmlFor="claim">{t('Ihre Behauptung')}</Label>
            <Textarea id="claim" value={claim} onChange={event => onClaimChange(event.target.value)}
              maxLength={1200} required rows={6} className="min-h-40 resize-y text-base md:text-base"
              placeholder={t('Welche Aussage möchten Sie überprüfen?')} aria-describedby="claim-hint claim-count" />
            <div className="flex justify-between gap-3 text-sm text-muted-foreground">
              <span id="claim-hint">{t('Eine Aussage pro Prüfung.')}</span>
              <span id="claim-count" className="tabular-nums">{claim.length}/1200</span>
            </div>
            {typeof evidenceRagAvailable === 'boolean' && (
              <div className="space-y-2 pt-2">
                <Label htmlFor="booklet-mode">{t('Prüfmethode')}</Label>
                <Select value={bookletMode} onValueChange={onBookletModeChange} disabled={submitting}>
                  <SelectTrigger id="booklet-mode" className="h-10 w-full"><SelectValue /></SelectTrigger>
                  <SelectContent position="popper">
                    <SelectItem value="scoped">{t('Gesamtes Büchlein prüfen')}</SelectItem>
                    <SelectItem value="retrieval-first" disabled={!evidenceRagAvailable}>{t('Belegsuche zuerst')}</SelectItem>
                  </SelectContent>
                </Select>
                {bookletMode === 'retrieval-first' && <p className="text-sm text-muted-foreground">
                  {t('Apertus prüft die Behauptung anhand der lokal gefundenen Auszüge.')}
                </p>}
              </div>
            )}
            {bookletMode === 'scoped' && typeof evidenceRagAvailable === 'boolean' && (
              <div className="flex items-start gap-2 pt-2">
                <input id="evidence-rag" type="checkbox" checked={evidenceRagAvailable && evidenceRag}
                  onChange={event => onEvidenceRagChange(event.target.checked)} disabled={!evidenceRagAvailable}
                  aria-describedby={evidenceRagAvailable ? undefined : 'evidence-rag-hint'}
                  className="mt-0.5 size-4 shrink-0 accent-primary" />
                <div className="space-y-1">
                  <Label htmlFor="evidence-rag">{t('Zusätzlichen Beleg suchen')}</Label>
                  {!evidenceRagAvailable && <p id="evidence-rag-hint" className="text-sm text-muted-foreground">
                    {t('Lokale Belegsuche auf dem Server nicht verfügbar.')}
                  </p>}
                </div>
              </div>
            )}
          </TabsContent>

          <TabsContent value="podcast" className="space-y-5">
            <p className="text-base leading-relaxed text-muted-foreground">{t('Anna und Ryan erklären die Vorlage und die Argumente beider Seiten.')}</p>
            <dl className="space-y-3 text-sm">
              <div className="flex justify-between gap-4"><dt className="text-muted-foreground">{t('Sprache')}</dt><dd>{languages[language]}</dd></div>
              <div className="flex justify-between gap-4"><dt className="text-muted-foreground">{t('Dauer')}</dt><dd>{t('Mindestens 8 Minuten')}</dd></div>
              <Separator />
              <div className="space-y-1"><dt className="text-muted-foreground">{t('Ausgabe')}</dt><dd>{t('Audio, Transkript und Prüfbericht')}</dd></div>
            </dl>
          </TabsContent>

          {error && <Alert variant="destructive"><AlertDescription>{error}</AlertDescription></Alert>}
          <Button type="submit" className="h-11 w-full" disabled={!ready || busy}>
            {busy && <LoaderCircle className="animate-spin" />}
            {submitting ? t('Auftrag wird gestartet …') : runningJob ? t('Auftrag läuft …')
              : checking ? t('Behauptung prüfen') : t('Podcast erstellen')}
            {!busy && <ArrowRight />}
          </Button>
        </fieldset>

        {runningJob && (
          <div className="space-y-2 text-sm text-muted-foreground">
            <p>{t('Ein Auftrag für «{vote}» läuft bereits.', { vote: runningJob.vote })}</p>
            <Button type="button" variant="link" className="h-auto p-0" onClick={() => onSelectJob(runningJob)}>{t('Fortschritt anzeigen')}</Button>
          </div>
        )}
      </form>

      {checking && (
        <Collapsible className="group/examples border-t pt-4">
          <CollapsibleTrigger asChild>
            <Button variant="ghost" className="w-full justify-between px-0 text-muted-foreground hover:bg-transparent">
              Beispiel verwenden<ChevronDown className="transition-transform group-data-[state=open]/examples:rotate-180" />
            </Button>
          </CollapsibleTrigger>
          <CollapsibleContent className="space-y-1 pt-2">
            {examples.map(example => (
              <Button key={example} variant="ghost" disabled={submitting}
                className="h-auto w-full justify-start whitespace-normal px-2 py-3 text-left font-normal"
                onClick={() => onClaimChange(example)}>{example}</Button>
            ))}
          </CollapsibleContent>
        </Collapsible>
      )}
    </Tabs>
  );
}
