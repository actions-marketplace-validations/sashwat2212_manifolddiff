import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Activity, AlertTriangle, Sparkles } from 'lucide-react';
import { DropReportZone } from './components/DropReportZone';
import { HeaderBar } from './components/HeaderBar';
import { LayerTelemetry } from './components/LayerTelemetry';
import { ManifoldCanvas3D } from './components/ManifoldCanvas3D';
import { SqlExplorerDrawer } from './components/SqlExplorerDrawer';
import { SubmitManifestModal } from './components/SubmitManifestModal';
import { parseMeshBin } from './lib/meshParser';
import { buildAtlasPermalink, parseAtlasUrlState } from './lib/urlState';
import {
  atlasManifestSchema,
  studySummarySchema,
  type AtlasManifest,
  type ColorPalette,
  type LoadedStudyData,
  type ViewMode,
} from './types/atlas';

const PREFERRED_DEFAULT_STUDY = 'qwen3b-bf16-vs-nf4';

export default function App() {
  const initialUrl = useMemo(
    () => parseAtlasUrlState(window.location.search, window.location.pathname),
    [],
  );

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

  // In-memory Tier-0 cache so switching across the 5 flagship studies is instant
  const tier0CacheRef = useRef<Map<string, LoadedStudyData>>(new Map());
  const appliedInitialLayerRef = useRef<boolean>(false);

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

        // Order flagship studies with headline BF16 vs NF4 first
        const preferredOrder = [
          'qwen3b-bf16-vs-nf4',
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

      const cached = tier0CacheRef.current.get(studyId);
      if (cached) {
        setLoadedStudy(cached);
        setLoading(false);
        setError(null);
        setSelectedLayerIdx((prev) => Math.min(prev, Math.max(cached.summary.layers.length - 1, 0)));
        return;
      }

      setLoading(true);
      setError(null);
      try {
        const [summaryRes, meshRes] = await Promise.all([
          fetch(`/data/${entry.summary_path}`),
          fetch(`/data/${entry.mesh_path}`),
        ]);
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
        setLoadedStudy(data);

        // Focus peak distortion layer by default unless URL explicitly requested a layer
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
        setError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoading(false);
      }
    },
    [initialUrl.layerIdx],
  );

  useEffect(() => {
    if (!manifest || !activeStudyId) return;
    if (loadedStudy && loadedStudy.source !== 'atlas') return;
    void loadAtlasStudy(activeStudyId, manifest);
  }, [manifest, activeStudyId, loadAtlasStudy, loadedStudy]);

  // Deep-link URL query sync (?study=<id>&layer=<idx>&view=msa|cka)
  useEffect(() => {
    if (!loadedStudy || loadedStudy.source !== 'atlas') return;
    const nextUrl = buildAtlasPermalink(window.location.origin, window.location.pathname, {
      studyId: loadedStudy.summary.study_id,
      layerIdx: selectedLayerIdx,
      view: viewMode,
    });
    const current = window.location.href;
    if (nextUrl !== current) {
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
    if (loadedStudy && loadedStudy.source !== 'atlas') {
      setLoadedStudy(null);
    }
    setActiveStudyId(studyId);
    if (manifest) {
      void loadAtlasStudy(studyId, manifest);
    }
  };

  const handleLocalReportLoaded = (localStudy: LoadedStudyData) => {
    setLoadedStudy(localStudy);
    setSelectedLayerIdx(0);
    setError(null);
  };

  return (
    <div className="min-h-screen bg-[#070b14] text-slate-100">
      <HeaderBar
        studies={manifest?.studies ?? []}
        activeStudyId={activeStudyId}
        localStudyTitle={loadedStudy && loadedStudy.source !== 'atlas' ? loadedStudy.summary.title : null}
        palette={palette}
        onSelectStudy={handleSelectAtlasStudy}
        onPaletteChange={setPalette}
        onOpenDropZone={() => setDropZoneOpen(true)}
        onOpenSubmitModal={() => setSubmitModalOpen(true)}
      />

      <main className="mx-auto flex max-w-[1600px] flex-col gap-4 px-4 py-4 lg:px-6">
        {/* Compact Scientific Signal Strip */}
        {loadedStudy && (
          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
            <div className="rounded-xl border border-slate-800/90 bg-[#090f1d] px-3.5 py-2.5">
              <div className="text-[11px] text-slate-400">Peak MSA Distance (d_SR)</div>
              <div className="mt-0.5 font-mono text-lg font-semibold text-amber-300">
                {loadedStudy.summary.metrics_summary.max_msa_distance.toFixed(4)}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800/90 bg-[#090f1d] px-3.5 py-2.5">
              <div className="text-[11px] text-slate-400">Mean Linear CKA (Extrinsic)</div>
              <div className="mt-0.5 font-mono text-lg font-semibold text-emerald-300">
                {loadedStudy.summary.metrics_summary.mean_cka_linear.toFixed(4)}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800/90 bg-[#090f1d] px-3.5 py-2.5">
              <div className="text-[11px] text-slate-400">Max CKA-vs-MSA Blind-Spot Gap</div>
              <div className="mt-0.5 font-mono text-lg font-semibold text-cyan-300">
                {loadedStudy.summary.metrics_summary.max_divergence_gap >= 0 ? '+' : ''}
                {loadedStudy.summary.metrics_summary.max_divergence_gap.toFixed(4)}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800/90 bg-[#090f1d] px-3.5 py-2.5">
              <div className="text-[11px] text-slate-400">Active Pullback Engine</div>
              <div className="mt-0.5 flex items-center gap-1.5 font-mono text-sm font-semibold text-indigo-200">
                <Sparkles className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
                <span>
                  {loadedStudy.summary.provenance.engine} /{' '}
                  {loadedStudy.summary.provenance.ad_backend}
                </span>
              </div>
            </div>
          </div>
        )}

        {error && (
          <div
            role="alert"
            className="flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200"
          >
            <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" aria-hidden="true" />
            <span>{error}</span>
          </div>
        )}

        {loading && !loadedStudy ? (
          <div className="flex min-h-[460px] items-center justify-center rounded-2xl border border-slate-800/80 bg-[#090f1d]">
            <div className="flex items-center gap-2.5 font-mono text-sm text-cyan-300">
              <Activity className="h-4 w-4 animate-pulse" aria-hidden="true" />
              Loading Tier-0 geometry mesh &amp; layer telemetry…
            </div>
          </div>
        ) : loadedStudy ? (
          <>
            {/* Primary 60 / 40 Split Canvas */}
            <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
              <div className="xl:col-span-7">
                <ManifoldCanvas3D
                  mesh={loadedStudy.mesh}
                  layers={loadedStudy.summary.layers}
                  selectedLayerIdx={selectedLayerIdx}
                  viewMode={viewMode}
                  palette={palette}
                  onSelectLayer={setSelectedLayerIdx}
                  onViewModeChange={setViewMode}
                />
              </div>

              <div className="xl:col-span-5">
                <LayerTelemetry
                  summary={loadedStudy.summary}
                  selectedLayerIdx={selectedLayerIdx}
                  palette={palette}
                  permalink={permalink}
                  onSelectLayer={setSelectedLayerIdx}
                />
              </div>
            </div>

            {/* Expandable Tier-1 Lazy DuckDB-WASM SQL Explorer */}
            <SqlExplorerDrawer study={loadedStudy} />
          </>
        ) : null}

        <footer className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/70 py-3 text-[11px] text-slate-500">
          <span>
            <strong className="text-slate-300">ManifoldDiff</strong> (Python / PyTorch / Triton ·
            Apache-2.0) — Intrinsic Metric Similarity Analysis based on NeurIPS 2026 Best Paper{' '}
            <code className="text-slate-400">arXiv:2603.28764</code>.
          </span>
          <span className="font-mono">
            Tier-0 Static Assets · 0 Worker Calls · 0 WASM on Initial Load
          </span>
        </footer>
      </main>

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
