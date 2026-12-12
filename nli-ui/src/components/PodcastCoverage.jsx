import { useState } from 'react';
import { AudioLines, Check, ChevronDown, LoaderCircle, Minus } from 'lucide-react';
import { request } from '../api.js';
import { useLanguage } from '../i18n.js';
import { Button } from './ui/button';

export function PodcastCoverage({ job }) {
  const { t } = useLanguage();
  const [report, setReport] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const topics = (report || job.coverage)?.topics;
  const covered = topics?.filter(topic => topic.match).length;
  const hasUncheckedTopics = topics?.some(topic => topic.unchecked);
  const source = `/booklet/${job.ballot_date?.replaceAll('-', '_')}_${job.language}.pdf`;

  async function check() {
    setBusy(true);
    setError('');
    try {
      setReport(await request(`/api/jobs/${job.id}/coverage`, {}));
    } catch (failure) {
      setError(failure.message);
    } finally {
      setBusy(false);
    }
  }

  const segments = topics?.map((topic, index) => {
    const start = index * 360 / topics.length;
    const end = (index + 1) * 360 / topics.length;
    return `${topic.match ? '#70e0bc' : '#37545a'} ${start}deg ${end - 3}deg, transparent ${end - 3}deg ${end}deg`;
  });
  return (
    <section className="overflow-hidden rounded-xl border" aria-label={t('Themenabdeckung')}>
      <div className="flex items-center gap-4 bg-[#15363a] p-4 text-white sm:p-5">
        {topics && <div aria-hidden="true" className="grid size-20 shrink-0 place-items-center rounded-full"
          style={{ backgroundImage: `conic-gradient(${segments.join(',')})` }}>
          <span className="grid size-16 place-items-center rounded-full bg-[#15363a] text-xl font-semibold tabular-nums">
            {Math.round(100 * covered / topics.length)}%
          </span>
        </div>}
        <div>
          <h4 className="font-semibold">{t('Themenabdeckung')}</h4>
          <p className="mt-1 text-sm leading-relaxed text-teal-50">{topics
            ? t('{count} von {total} Quellenthemen im Podcast belegt.', { count: covered, total: topics.length })
            : t('Welche Themen der Vorlage kommen im geprüften Gespräch vor?')}</p>
        </div>
      </div>
      {topics ? <div className="divide-y">{topics.map(topic => (
        <details key={topic.title} className="group px-4">
          <summary className="flex cursor-pointer list-none items-center gap-3 py-3 text-sm focus-visible:outline-2">
            {topic.match ? <Check aria-hidden="true" className="size-4 shrink-0 text-emerald-700" />
              : <Minus aria-hidden="true" className="size-4 shrink-0 text-muted-foreground" />}
            <span className="min-w-0 flex-1 font-medium">{topic.title}</span>
            <span className="text-xs text-muted-foreground">
              {t(topic.unchecked ? 'Nicht geprüft' : topic.match ? 'Belegt' : 'Ohne Beleg')}
            </span>
            <ChevronDown aria-hidden="true" className="size-4 shrink-0 group-open:rotate-180" />
          </summary>
          <div className="space-y-3 pb-4 pl-7 text-sm leading-relaxed">
            <a href={`${source}#page=${topic.page}`} target="_blank" rel="noreferrer" className="underline">
              {t('Originalstelle · Seite {page}', { page: topic.page })}
            </a>
            <blockquote className="border-l-2 pl-3">{topic.quote}</blockquote>
            {topic.match && <p><strong>{t('Transkript')} · {topic.match.turn_id}</strong><br />{topic.match.text}</p>}
          </div>
        </details>
      ))}</div> : null}
      {(!topics || hasUncheckedTopics) && <div className="space-y-2 p-4">
        <Button variant="outline" onClick={check} disabled={busy}>
          {busy ? <LoaderCircle className="animate-spin" /> : <AudioLines />}
          {t(busy ? 'Themen werden verglichen …' : hasUncheckedTopics ? 'Offene Themen erneut prüfen' : 'Themen prüfen')}
        </Button>
        {error && <p role="alert" className="text-sm text-destructive">{t(error)}</p>}
      </div>}
    </section>
  );
}
