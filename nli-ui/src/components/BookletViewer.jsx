import { ballots, defaultBallot } from '../ballots.js';
import { useLanguage } from '../i18n.js';
import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { ArrowUpRight, ChevronLeft, ChevronRight, Highlighter } from 'lucide-react';
import { request } from '../api.js';
import { Badge } from './ui/badge';
import { Button } from './ui/button';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from './ui/select';

const noRects = [];
const BookletPage = lazy(() => import('./BookletPage.jsx'));

export function EvidenceHighlights({ rects, firstHighlightRef }) {
  return rects.map((rect, index) => (
    <span key={index} ref={index === 0 ? firstHighlightRef : undefined} aria-hidden="true"
      className="pointer-events-none absolute bg-yellow-300/45 mix-blend-multiply"
      style={{ left: `${rect.x * 100}%`, top: `${rect.y * 100}%`,
        width: `${rect.width * 100}%`, height: `${rect.height * 100}%` }} />
  ));
}

export function BookletViewer({ page, onPageChange, jobId, selection, ballotDate = defaultBallot }) {
  const { language, t } = useLanguage();
  const { pageCount } = ballots[ballotDate][language];
  const booklet = `/booklet/${ballotDate.replaceAll('-', '_')}_${language}.pdf`;
  const [zoom, setZoom] = useState(100);
  const [failed, setFailed] = useState(false);
  const [loadedPage, setLoadedPage] = useState(null);
  const [highlightState, setHighlightState] = useState(null);
  const [retry, setRetry] = useState(0);
  const viewer = useRef(null);
  const firstHighlight = useRef(null);
  const highlights = highlightState?.jobId === jobId ? highlightState?.data : null;
  const highlightError = highlightState?.jobId === jobId ? highlightState?.error : null;
  const selected = selection?.jobId === jobId ? highlights?.evidence[selection.index] : null;
  const visible = selected?.page === page ? selected : highlights?.evidence.find(item => item.page === page);
  const rects = visible?.rects || noRects;

  useEffect(() => {
    if (!jobId) return;
    const controller = new AbortController();
    setHighlightState({ jobId, data: null, error: null });
    request(`/api/jobs/${jobId}/highlights`, undefined, controller.signal)
      .then(data => {
        if (!controller.signal.aborted) setHighlightState({ jobId, data, error: null });
      })
      .catch(error => {
        if (!controller.signal.aborted) setHighlightState({ jobId, data: null, error: error.message });
      });
    return () => controller.abort();
  }, [jobId, retry]);

  useEffect(() => {
    if (loadedPage !== page || !viewer.current) return;
    const marker = firstHighlight.current;
    if (!marker) { viewer.current.scrollTo(0, 0); return; }
    const bounds = marker.getBoundingClientRect();
    const container = viewer.current.getBoundingClientRect();
    viewer.current.scrollTo({
      top: viewer.current.scrollTop + bounds.top - container.top - 40,
      left: viewer.current.scrollLeft + bounds.left - container.left - 24,
    });
  }, [page, loadedPage, rects, selection, zoom]);

  useEffect(() => {
    setFailed(false);
  }, [page]);

  return (
    <div className="space-y-4">
      <p className="text-sm text-muted-foreground">{t('Erläuterungen des Bundesrates')} · {t('{count} Seiten', { count: pageCount })}{language === 'en' && ` · ${t('Inoffizielle Zusammenfassung')}`}</p>
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex items-center gap-1">
          <Button variant="outline" size="icon" aria-label={t('Vorherige Seite')} disabled={page === 1} onClick={() => onPageChange(page - 1)}><ChevronLeft /></Button>
          <Select value={String(page)} onValueChange={value => onPageChange(Number(value))}>
            <SelectTrigger className="w-32" aria-label={t('PDF-Seite')}><SelectValue /></SelectTrigger>
            <SelectContent position="popper">
              {Array.from({ length: pageCount }, (_, index) => <SelectItem key={index} value={String(index + 1)}>{t('Seite {page} / {count}', { page: index + 1, count: pageCount })}</SelectItem>)}
            </SelectContent>
          </Select>
          <Button variant="outline" size="icon" aria-label={t('Nächste Seite')} disabled={page === pageCount} onClick={() => onPageChange(page + 1)}><ChevronRight /></Button>
        </div>
        <Select value={String(zoom)} onValueChange={value => setZoom(Number(value))}>
          <SelectTrigger className="w-24" aria-label={t('Vergrösserung')}><SelectValue /></SelectTrigger>
          <SelectContent position="popper">
            {[75, 100, 125, 150].map(value => <SelectItem key={value} value={String(value)}>{value} %</SelectItem>)}
          </SelectContent>
        </Select>
        <Button variant="ghost" size="sm" className="ml-auto" asChild>
          <a href={`${booklet}#page=${page}`} target="_blank" rel="noreferrer">{t(language === 'en' ? 'PDF öffnen' : 'Original-PDF')}<ArrowUpRight /></a>
        </Button>
      </div>
      {jobId && (
        <div className="flex flex-wrap items-center gap-2 text-sm" role="status">
          {!highlights && !highlightError && <span className="text-muted-foreground">{t('Belegstellen werden markiert …')}</span>}
          {rects.length > 0 && !failed && <Badge variant="secondary" className="gap-1.5"><Highlighter className="size-3" />{t('Belegstelle markiert')}</Badge>}
          {visible && !rects.length && <span className="text-muted-foreground">{t('Diese Belegstelle konnte im PDF nicht zugeordnet werden.')}</span>}
          {highlightError && <>
            <span className="text-destructive">{t(highlightError)}</span>
            <Button variant="link" size="sm" className="px-0" onClick={() => setRetry(value => value + 1)}>{t('Markierungen erneut laden')}</Button>
          </>}
          {highlights?.pdf_url && <Button variant="outline" size="sm" className="ml-auto" asChild>
            <a href={highlights.pdf_url} download="belegstellen.pdf"><Highlighter />{t('PDF mit Markierungen')}</a>
          </Button>}
        </div>
      )}
      <div ref={viewer} className="document-preview rounded-md border bg-muted p-3" role="region" aria-label={t('Dokumentvorschau, Seite {page}', { page })} tabIndex={0}>
        {failed ? <p className="p-5 leading-relaxed text-muted-foreground">{t('Die Vorschau konnte nicht geladen werden. Öffnen Sie das Original-PDF über den Link oben.')}</p> : (
          <div className="relative mx-auto border bg-white" style={{ width: `${zoom}%` }}>
            <Suspense fallback={<p className="p-5 text-sm text-muted-foreground" role="status">{t('PDF-Seite wird geladen …')}</p>}>
              <BookletPage file={booklet} page={page} onRender={setLoadedPage} onError={() => setFailed(true)} />
            </Suspense>
            {loadedPage === page && <EvidenceHighlights rects={rects} firstHighlightRef={firstHighlight} />}
          </div>
        )}
      </div>
    </div>
  );
}
