import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Activity, AlertTriangle, ArrowRight, Check, Copy, Download } from 'lucide-react';
import { DropReportZone } from './components/DropReportZone';
import { HeaderBar } from './components/HeaderBar';
import { LayerTelemetry } from './components/LayerTelemetry';
import { ManifoldCanvas3D } from './components/ManifoldCanvas3D';
import { SqlExplorerDrawer } from './components/SqlExplorerDrawer';
import { StudyRail } from './components/StudyRail';
import { SubmitManifestModal } from './components/SubmitManifestModal';
import { Badge } from './components/ui/Badge';
import { Button } from './components/ui/Button';
import { parseMeshBin } from './lib/meshParser';
import { buildAtlasPermalink, downloadSvgElement, parseAtlasUrlState } from './lib/urlState';
import {
  atlasManifestSchema,
  classifyStudyProvenance,
  studySummarySchema,
  type AtlasManifest,
  type ColorPalette,
  type LoadedStudyData,
  type ThemeMode,
  type ViewMode,
} from './types/atlas';

const PREFERRED_DEFAULT_STUDY = 'qwen3b-bf16-vs-nf4';
const THEME_STORAGE_KEY = 'manifolddiff-theme';

function loadInitialTheme(): ThemeMode {
  if (typeof window === 'undefined') return 'dark';
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === 'light' || saved === 'dark') {
      return saved;
    }
  } catch {
    // Ignore storage access restrictions
  }
  return 'dark';
}

export default function App() {
  const initialUrl = useMemo(
    () => parseAtlasUrlState(window.location.search, window.location.pathname),
    [],
  );

  const [theme, setTheme] = useState<ThemeMode>(loadInitialTheme);
  const [manifest, setManifest] = useState<AtlasManifest | null>(null);
  const [activeStudyId, setActiveStudyId] = useState<string>(
    initialUrl.studyId ?? PREFERRED_DEFAULT_STUDY,
  );
  const [loadedStudy, setLoadedStudy] = useState<LoadedStudyData | null>(null);
  const [selectedLayerIdx, setSelectedLayerIdx] = useState<number>(initialUrl.layerIdx ?? 0);
  const [viewMode, setViewMode] = useState<ViewMode>(initialUrl.view ?? 'msa');
  const [palette, setPalette] = useState<ColorPalette>('viridis');
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [dropZoneOpen, setDropZoneOpen] = useState<boolean>(false);
  const [submitModalOpen, setSubmitModalOpen] = useState<boolean>(false);
  const [copiedPermalink, setCopiedPermalink] = useState<boolean>(false);

  const tier0CacheRef = useRef<Map<string, LoadedStudyData>>(new Map());
  const appliedInitialLayerRef = useRef<boolean>(false);
  const loadRequestIdRef = useRef<number>(0);
  const loadedSourceRef = useRef<LoadedStudyData['source'] | null>(null);
  const dualChartRef = useRef<SVGSVGElement | null>(null);

  // Sync theme attribute, meta theme-color, and localStorage
  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    const meta = document.querySelector('meta[name="theme-color"]');
    if (meta) {
      meta.setAttribute('content', theme === 'dark' ? '#09090b' : '#fafafa');
    }
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage access restrictions
    }
  }, [theme]);

  // Tier-0 Step 1: Load ONLY /data/manifest.json (zero WASM!)
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch('/data/manifest.json');
        if (!res.ok) {
          throw new Error(`Failed to fetch /data/manifest.json (HTTP ${res.status}).`);
        }
        const raw: unknown = await res.json();
        const parsed = atlasManifestSchema.parse(raw);
        if (cancelled) return;

        const preferredOrder = [
          'qwen3b-bf16-vs-nf4',
          'qwen3b-base-vs-instruct',
          'qwen3b-lora-rank-sweep',
          'vision-vit-vs-convnext',
          'paper-repro-rich-vs-lazy',
          'paper-repro-rnn-vs-ssm',
        ];
        parsed.studies.sort((a, b) => {
          const ia = preferredOrder.indexOf(a.study_id);
          const ib = preferredOrder.indexOf(b.study_id);
          return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
        });

        setManifest(parsed);
        const requested = initialUrl.studyId;
        const exists = parsed.studies.some((s) => s.study_id === requested);
        const chosen = exists
          ? requested!
          : parsed.studies.some((s) => s.study_id === PREFERRED_DEFAULT_STUDY)
            ? PREFERRED_DEFAULT_STUDY
            : parsed.studies[0]?.study_id ?? '';
        setActiveStudyId(chosen);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
          setLoading(false);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [initialUrl.studyId]);

  // Tier-0 Step 2: Load ONLY summary.json + Float32 mesh.bin for active study (0 .wasm requests!)
  const loadAtlasStudy = useCallback(
    async (studyId: string, activeManifest: AtlasManifest) => {
      const entry = activeManifest.studies.find((s) => s.study_id === studyId);
      if (!entry) return;

      const requestId = ++loadRequestIdRef.current;

      const cached = tier0CacheRef.current.get(studyId);
      if (cached) {
        loadedSourceRef.current = cached.source;
        setLoadedStudy(cached);
        setLoading(false);
        setError(null);
        setSelectedLayerIdx((prev) =>
          Math.min(prev, Math.max(cached.summary.layers.length - 1, 0)),
        );
        return;
      }

      setLoading(true);
      setError(null);
      try {
        const [summaryRes, meshRes] = await Promise.all([
          fetch(`/data/${entry.summary_path}`),
          fetch(`/data/${entry.mesh_path}`),
        ]);
        if (requestId !== loadRequestIdRef.current) return;
        if (!summaryRes.ok) {
          throw new Error(`Failed to fetch ${entry.summary_path} (HTTP ${summaryRes.status}).`);
        }
        if (!meshRes.ok) {
          throw new Error(`Failed to fetch ${entry.mesh_path} (HTTP ${meshRes.status}).`);
        }

        const [summaryJson, meshBuf] = await Promise.all([
          summaryRes.json() as Promise<unknown>,
          meshRes.arrayBuffer(),
        ]);
        if (requestId !== loadRequestIdRef.current) return;

        const summary = studySummarySchema.parse(summaryJson);
        summary.layers.sort((a, b) => a.layer_idx - b.layer_idx);
        const mesh = parseMeshBin(meshBuf);

        const data: LoadedStudyData = {
          source: 'atlas',
          summary,
          mesh,
          layersParquetUrl: `/data/${entry.layers_parquet_path}`,
          samplesParquetUrl: `/data/${entry.samples_parquet_path}`,
        };

        tier0CacheRef.current.set(studyId, data);
        loadedSourceRef.current = data.source;
        setLoadedStudy(data);

        if (!appliedInitialLayerRef.current && initialUrl.layerIdx !== undefined) {
          appliedInitialLayerRef.current = true;
          setSelectedLayerIdx(
            Math.min(initialUrl.layerIdx, Math.max(summary.layers.length - 1, 0)),
          );
        } else {
          let peakIdx = 0;
          let peakVal = -1;
          summary.layers.forEach((l, i) => {
            if (l.msa_distance > peakVal) {
              peakVal = l.msa_distance;
              peakIdx = i;
            }
          });
          setSelectedLayerIdx(peakIdx);
        }
      } catch (err) {
        if (requestId === loadRequestIdRef.current) {
          setError(err instanceof Error ? err.message : String(err));
        }
      } finally {
        if (requestId === loadRequestIdRef.current) {
          setLoading(false);
        }
      }
    },
    [initialUrl.layerIdx],
  );

  useEffect(() => {
    if (!manifest || !activeStudyId) return;
    if (loadedSourceRef.current && loadedSourceRef.current !== 'atlas') return;
    void loadAtlasStudy(activeStudyId, manifest);
  }, [manifest, activeStudyId, loadAtlasStudy]);

  // Deep-link URL query sync (?study=<id>&layer=<idx>&view=msa|cka)
  useEffect(() => {
    if (!loadedStudy || loadedStudy.source !== 'atlas') return;
    const nextUrl = buildAtlasPermalink(window.location.origin, window.location.pathname, {
      studyId: loadedStudy.summary.study_id,
      layerIdx: selectedLayerIdx,
      view: viewMode,
    });
    if (nextUrl !== window.location.href) {
      window.history.replaceState(null, '', nextUrl);
    }
  }, [loadedStudy, selectedLayerIdx, viewMode]);

  const permalink = useMemo(() => {
    const id = loadedStudy?.summary.study_id ?? activeStudyId;
    return buildAtlasPermalink(window.location.origin, window.location.pathname, {
      studyId: id,
      layerIdx: selectedLayerIdx,
      view: viewMode,
    });
  }, [loadedStudy, activeStudyId, selectedLayerIdx, viewMode]);

  const handleSelectAtlasStudy = (studyId: string) => {
    if (loadedSourceRef.current && loadedSourceRef.current !== 'atlas') {
      loadedSourceRef.current = null;
      setLoadedStudy(null);
    }
    if (studyId === activeStudyId && manifest) {
      void loadAtlasStudy(studyId, manifest);
      return;
    }
    setActiveStudyId(studyId);
  };

  const handleLocalReportLoaded = (localStudy: LoadedStudyData) => {
    loadRequestIdRef.current += 1;
    loadedSourceRef.current = localStudy.source;
    setLoadedStudy(localStudy);
    setSelectedLayerIdx(0);
    setError(null);
  };

  const handleCopyPermalink = async () => {
    try {
      await navigator.clipboard.writeText(permalink);
      setCopiedPermalink(true);
      window.setTimeout(() => setCopiedPermalink(false), 1800);
    } catch {
      window.prompt('Copy Atlas permalink:', permalink);
    }
  };

  const handleExportSvg = () => {
    if (!dualChartRef.current || !loadedStudy) return;
    downloadSvgElement(
      dualChartRef.current,
      `manifolddiff-${loadedStudy.summary.study_id}-cka-vs-msa.svg`,
    );
  };

  const provenanceKind = loadedStudy
    ? classifyStudyProvenance(
        loadedStudy.summary.study_id,
        loadedStudy.source,
        loadedStudy.summary.provenance.device,
      )
    : null;

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <HeaderBar
        theme={theme}
        palette={palette}
        onThemeChange={setTheme}
        onPaletteChange={setPalette}
        onOpenDropZone={() => setDropZoneOpen(true)}
        onOpenSubmitModal={() => setSubmitModalOpen(true)}
      />

      <div className="flex flex-1 flex-col lg:flex-row">
        <StudyRail
          studies={manifest?.studies ?? []}
          activeStudyId={activeStudyId}
          loadedStudy={loadedStudy}
          onSelectStudy={handleSelectAtlasStudy}
          onOpenDropZone={() => setDropZoneOpen(true)}
        />

        <main className="flex min-w-0 flex-1 flex-col gap-4 p-4 lg:p-5">
          {error && (
            <div
              role="alert"
              className="flex items-center gap-2 rounded-[6px] border border-[var(--signal-danger-border)] bg-[var(--signal-danger-bg)] px-3.5 py-2.5 text-xs text-[var(--signal-danger-text)]"
            >
              <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{error}</span>
            </div>
          )}

          {loading && !loadedStudy ? (
            <div className="flex min-h-[460px] items-center justify-center rounded-[6px] border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
              <div className="flex items-center gap-2 font-mono text-xs text-[var(--text-secondary)]">
                <Activity className="h-3.5 w-3.5 animate-pulse text-[var(--accent)]" aria-hidden="true" />
                <span>Loading Tier-0 geometry mesh &amp; layer telemetry…</span>
              </div>
            </div>
          ) : loadedStudy ? (
            <>
              {/* Study Header Row */}
              <section
                aria-label="Active study summary"
                className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--border-subtle)] pb-3.5"
              >
                <div className="min-w-0 flex-1 space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <h1 className="text-base font-semibold tracking-tight text-[var(--text-primary)]">
                      {loadedStudy.summary.title}
                    </h1>
                    {provenanceKind === 'paper-repro' && (
                      <Badge tone="accent">arXiv:2603.28764 Exact Reproduction</Badge>
                    )}
                    {provenanceKind === 'cuda-verified' && (
                      <Badge tone="success">NVIDIA L4 CUDA Verified</Badge>
                    )}
                    {provenanceKind === 'local-proxy' && (
                      <Badge tone="warning">
                        Local Reference ({loadedStudy.summary.provenance.device})
                      </Badge>
                    )}
                    {provenanceKind === 'local-report' && (
                      <Badge tone="success">Local Browser RAM Report — Zero Upload</Badge>
                    )}
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 font-mono text-xs text-[var(--text-secondary)]">
                    <span>{loadedStudy.summary.provenance.model_a_id}</span>
                    <ArrowRight
                      className="h-3 w-3 shrink-0 text-[var(--text-muted)]"
                      aria-hidden="true"
                    />
                    <span>{loadedStudy.summary.provenance.model_b_id}</span>
                    <span className="text-[var(--border-strong)]" aria-hidden="true">
                      ·
                    </span>
                    <span className="text-[var(--text-muted)]">
                      {loadedStudy.summary.metrics_summary.layer_count} layers · N=
                      {loadedStudy.summary.provenance.sample_count} samples
                    </span>
                  </div>

                  <p className="max-w-4xl text-xs leading-relaxed text-[var(--text-secondary)]">
                    {loadedStudy.summary.description}
                  </p>
                </div>

                <div className="flex shrink-0 items-center gap-1.5">
                  <Button variant="secondary" size="sm" onClick={() => void handleCopyPermalink()}>
                    {copiedPermalink ? (
                      <Check
                        className="h-3.5 w-3.5 text-[var(--signal-ok)]"
                        aria-hidden="true"
                      />
                    ) : (
                      <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                    )}
                    <span>{copiedPermalink ? 'Copied' : 'Copy Permalink'}</span>
                  </Button>
                  <Button variant="secondary" size="sm" onClick={handleExportSvg}>
                    <Download className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Export SVG</span>
                  </Button>
                </div>
              </section>

              {/* Hairline 4-Column Telemetry Strip (Single Bordered Container) */}
              <section
                aria-label="Key geometry telemetry"
                className="grid grid-cols-2 overflow-hidden rounded-[6px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] lg:grid-cols-4"
              >
                <div className="border-r border-b border-[var(--border-subtle)] px-4 py-3 lg:border-b-0">
                  <div className="flex items-center gap-1.5 font-mono text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
                    <span className="h-1.5 w-1.5 rounded-full bg-[var(--signal-msa)]" />
                    <span>Peak MSA Dist (d_SR)</span>
                  </div>
                  <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-[var(--text-primary)]">
                    {loadedStudy.summary.metrics_summary.max_msa_distance.toFixed(4)}
                  </div>
                  <div className="mt-0.5 font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
                    mean {loadedStudy.summary.metrics_summary.mean_msa_distance.toFixed(4)} ·
                    intrinsic pullback
                  </div>
                </div>

                <div className="border-b border-[var(--border-subtle)] px-4 py-3 lg:border-r lg:border-b-0">
                  <div className="flex items-center gap-1.5 font-mono text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
                    <span className="h-1.5 w-1.5 rounded-full bg-[var(--signal-cka)]" />
                    <span>Mean Linear CKA</span>
                  </div>
                  <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-[var(--text-primary)]">
                    {loadedStudy.summary.metrics_summary.mean_cka_linear.toFixed(4)}
                  </div>
                  <div className="mt-0.5 font-mono text-[10px] text-[var(--text-muted)]">
                    extrinsic activation baseline
                  </div>
                </div>

                <div className="border-r border-[var(--border-subtle)] px-4 py-3">
                  <div className="flex items-center gap-1.5 font-mono text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
                    <span
                      className="h-1.5 w-1.5 rounded-full"
                      style={{
                        backgroundColor:
                          loadedStudy.summary.metrics_summary.max_divergence_gap > 0.2
                            ? 'var(--signal-warn)'
                            : 'var(--signal-ok)',
                      }}
                    />
                    <span>Max Blind-Spot Gap</span>
                  </div>
                  <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-[var(--text-primary)]">
                    {loadedStudy.summary.metrics_summary.max_divergence_gap >= 0 ? '+' : ''}
                    {loadedStudy.summary.metrics_summary.max_divergence_gap.toFixed(4)}
                  </div>
                  <div className="mt-0.5 font-mono text-[10px] text-[var(--text-muted)]">
                    max(Linear CKA − MSA Sim)
                  </div>
                </div>

                <div className="px-4 py-3">
                  <div className="flex items-center gap-1.5 font-mono text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
                    <span className="h-1.5 w-1.5 rounded-full bg-[var(--signal-ok)]" />
                    <span>Pullback Engine</span>
                  </div>
                  <div className="mt-1.5 truncate font-mono text-sm font-semibold text-[var(--text-primary)]">
                    {loadedStudy.summary.provenance.engine} /{' '}
                    {loadedStudy.summary.provenance.ad_backend}
                  </div>
                  <div className="mt-1 font-mono text-[10px] tabular-nums text-[var(--text-muted)]">
                    ε={loadedStudy.summary.provenance.damping_eps} · k=
                    {loadedStudy.summary.provenance.probe_count} probes
                  </div>
                </div>
              </section>

              {/* Split Analytical Grid (7 / 5) */}
              <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
                <div className="xl:col-span-7">
                  <ManifoldCanvas3D
                    mesh={loadedStudy.mesh}
                    layers={loadedStudy.summary.layers}
                    selectedLayerIdx={selectedLayerIdx}
                    viewMode={viewMode}
                    palette={palette}
                    theme={theme}
                    onSelectLayer={setSelectedLayerIdx}
                    onViewModeChange={setViewMode}
                  />
                </div>

                <div className="xl:col-span-5">
                  <LayerTelemetry
                    summary={loadedStudy.summary}
                    selectedLayerIdx={selectedLayerIdx}
                    palette={palette}
                    theme={theme}
                    dualChartRef={dualChartRef}
                    onSelectLayer={setSelectedLayerIdx}
                  />
                </div>
              </div>

              {/* Bottom Collapsible Tier-1 Lazy DuckDB-WASM SQL Explorer */}
              <SqlExplorerDrawer study={loadedStudy} />
            </>
          ) : null}

          <footer className="mt-auto flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-3 text-[11px] text-[var(--text-muted)]">
            <span>
              <strong className="font-medium text-[var(--text-secondary)]">ManifoldDiff</strong>{' '}
              (Python / PyTorch / Triton · Apache-2.0) — Intrinsic Metric Similarity Analysis (
              <code>arXiv:2603.28764</code>).
            </span>
            <span className="font-mono text-[10px]">
              Tier-0 Static Assets · 0 Worker Calls · 0 B Initial WASM
            </span>
          </footer>
        </main>
      </div>

      <DropReportZone
        isOpen={dropZoneOpen}
        onClose={() => setDropZoneOpen(false)}
        onReportLoaded={handleLocalReportLoaded}
      />

      <SubmitManifestModal
        isOpen={submitModalOpen}
        currentSummary={loadedStudy?.summary ?? null}
        onClose={() => setSubmitModalOpen(false)}
      />
    </div>
  );
}
