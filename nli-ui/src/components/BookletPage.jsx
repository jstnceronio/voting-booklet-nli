import { useLanguage } from '../i18n.js';
import { useEffect, useRef, useState } from 'react';
import { Document, Page, pdfjs } from 'react-pdf';
import workerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';
import 'react-pdf/dist/Page/TextLayer.css';

pdfjs.GlobalWorkerOptions.workerSrc = workerUrl;
const pdfOptions = { wasmUrl: '/pdfjs/wasm/', standardFontDataUrl: '/pdfjs/standard_fonts/' };

export default function BookletPage({ file, page, onRender, onError }) {
  const { t } = useLanguage();
  const container = useRef(null);
  const [width, setWidth] = useState(0);

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
    observer.observe(container.current);
    return () => observer.disconnect();
  }, []);

  const loading = <p className="p-5 text-sm text-muted-foreground" role="status">{t('PDF-Seite wird geladen …')}</p>;
  return (
    <div ref={container}>
      <Document file={file} options={pdfOptions} loading={loading} error={null} onLoadError={onError} onSourceError={onError}>
        {width > 0 && (
          <Page pageNumber={page} width={width} renderAnnotationLayer={false}
            loading={loading} error={null} onGetTextError={onError} onRenderError={onError}
            onLoadError={onError} onRenderSuccess={() => onRender(page)} />
        )}
      </Document>
    </div>
  );
}
