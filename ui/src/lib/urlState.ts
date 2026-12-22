import type { ViewMode } from '../types/atlas';

export interface UrlAtlasState {
  studyId?: string;
  layerIdx?: number;
  view?: ViewMode;
}

export function parseAtlasUrlState(search: string, pathname = '/'): UrlAtlasState {
  const params = new URLSearchParams(search);
  const state: UrlAtlasState = {};

  // Support both `/atlas/<study>` (with optional trailing slash) and `?study=<study>` query param
  const pathMatch = pathname.match(/^\/atlas\/([A-Za-z0-9._-]+)\/?$/);
  const queryStudy = params.get('study');
  const rawStudy = queryStudy ?? pathMatch?.[1];
  if (rawStudy && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(rawStudy)) {
    state.studyId = rawStudy;
  }

  const rawLayer = params.get('layer');
  if (rawLayer !== null && /^\d+$/.test(rawLayer)) {
    const idx = Number.parseInt(rawLayer, 10);
    if (Number.isFinite(idx) && idx >= 0 && idx < 4096) {
      state.layerIdx = idx;
    }
  }

  const rawView = params.get('view') ?? params.get('metric');
  if (rawView === 'msa' || rawView === 'cka') {
    state.view = rawView;
  }

  return state;
}

export function buildAtlasPermalink(
  origin: string,
  pathname: string,
  state: { studyId: string; layerIdx: number; view: ViewMode },
): string {
  const basePath = pathname.startsWith('/atlas/') ? '/' : pathname || '/';
  const url = new URL(basePath, origin);
  url.searchParams.set('study', state.studyId);
  url.searchParams.set('layer', String(state.layerIdx));
  url.searchParams.set('view', state.view);
  return url.toString();
}

export function downloadSvgElement(svgEl: SVGSVGElement, filename: string): void {
  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  const serializer = new XMLSerializer();
  const source = serializer.serializeToString(clone);
  const blob = new Blob([source], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}

export function downloadCsvRows(
  columns: readonly string[],
  rows: readonly Record<string, unknown>[],
  filename: string,
): void {
  const escapeCell = (val: unknown): string => {
    const str =
      val === null || val === undefined
        ? ''
        : typeof val === 'object'
          ? JSON.stringify(val)
          : String(val);
    if (/[",\n\r]/.test(str)) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  };

  const lines = [
    columns.map(escapeCell).join(','),
    ...rows.map((row) => columns.map((col) => escapeCell(row[col])).join(',')),
  ];
  const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/csv;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}
