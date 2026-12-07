import { defaultBallot, formatBallotDate } from '../ballots.js';
import { useLanguage } from '../i18n.js';
import { ArrowUpRight, Headphones, Search } from 'lucide-react';
import { active, jobStatus, jobTitle } from '../api.js';
import { Badge } from './ui/badge';
import { Button } from './ui/button';

export function JobHistory({ jobs, selectedId, onSelect, disabled }) {
  const { language, t } = useLanguage();
  const dateFormat = new Intl.DateTimeFormat(`${language}-CH`, { dateStyle: 'short', timeStyle: 'short' });
  if (!jobs.length) return <p className="py-3 text-muted-foreground">{t('Ihre Prüfungen und Podcasts erscheinen hier.')}</p>;

  return (
    <ul className="max-h-96 divide-y overflow-y-auto">
      {[...jobs].reverse().map(job => {
        const Icon = job.kind === 'check' ? Search : Headphones;
        return (
          <li key={job.id}>
            <Button variant="ghost" onClick={() => onSelect(job)} disabled={disabled}
              aria-current={job.id === selectedId ? 'true' : undefined}
              className="h-auto w-full items-start justify-start gap-3 whitespace-normal rounded-none px-1 py-4 text-left aria-[current=true]:bg-muted">
              <Icon className="mt-1 size-4 shrink-0 text-muted-foreground" />
              <span className="min-w-0 flex-1 space-y-2">
                <span className="block break-words text-base font-medium leading-snug">{jobTitle(job)}</span>
                <span className="flex flex-wrap items-center justify-between gap-2">
                  <Badge variant={active(job) ? 'default' : 'secondary'} className="whitespace-normal text-left">{t(jobStatus(job))}</Badge>
                  {job.created_at && <time className="text-sm font-normal text-muted-foreground" dateTime={job.created_at}>{dateFormat.format(new Date(job.created_at))}</time>}
                </span>
                <span className="block text-sm font-normal text-muted-foreground">
                  {job.kind === 'check' && `${job.vote} · `}{formatBallotDate(job.ballot_date ?? defaultBallot, language)}
                </span>
              </span>
              <ArrowUpRight className="mt-1 size-4 shrink-0 text-muted-foreground" />
            </Button>
          </li>
        );
      })}
    </ul>
  );
}
