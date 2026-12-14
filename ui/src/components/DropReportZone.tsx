import { useRef, useState } from 'react';
import { FileJson, FileSpreadsheet, ShieldCheck, Upload, X } from 'lucide-react';
import { duckDbClient } from '../lib/duckdbClient';
import { buildMeshFromLayers } from '../lib/meshParser';
import {
  buildSummaryFromParquetRows,
  validateLocalFileSize,
  validateSummaryJsonText,
} from '../lib/schemaValidation';
import type { LoadedStudyData } from '../types/atlas';

interface DropReportZoneProps {
  isOpen: boolean;
  onClose: () => void;
  onReportLoaded: (study: LoadedStudyData) => void;
}

export function DropReportZone({ isOpen, onClose, onReportLoaded }: DropReportZoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!isOpen) return null;

  const processFile = async (file: File) => {
    setBusy(true);
    setError(null);
    try {
      validateLocalFileSize(file);
      const lower = file.name.toLowerCase();

      if (lower.endsWith('.json')) {
        // Zero WASM path: pure browser JSON parse + strict Schema v1.0 Zod validation
        const text = await file.text();
        const summary = validateSummaryJsonText(text);
        const mesh = buildMeshFromLayers(summary.layers);
        onReportLoaded({
          source: 'local-json',
          summary,
          mesh,
        });
        onClose();
        return;
      }

      if (lower.endsWith('.parquet')) {
        // Lazy DuckDB-WASM path: parsed 100% in browser RAM, zero bytes uploaded
        const rows = await duckDbClient.readLocalParquetFile(file);
        const summary = buildSummaryFromParquetRows(rows, file.name);
        const mesh = buildMeshFromLayers(summary.layers);
        onReportLoaded({
          source: 'local-parquet',
          summary,
          mesh,
          localParquetFile: file,
        });
        onClose();
        return;
      }

      throw new Error(
        `Unsupported file extension for "${file.name}". Drop a ManifoldDiff .json (summary.json) or .parquet (layers.parquet) file.`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="drop-zone-title"
    >
      <div className="w-full max-w-lg rounded-2xl border border-slate-700/90 bg-[#0a1120] p-5 shadow-2xl">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 id="drop-zone-title" className="text-base font-semibold text-slate-100">
              Drop-Your-Own-Report Inspector
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              Inspect your own <code className="text-cyan-200">manifolddiff diff</code> output
              in the full 3D Atlas — works 100% offline.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close local report inspector"
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Explicit Privacy Guarantee Badge */}
        <div className="mt-3 flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-xs font-medium text-emerald-200">
          <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-400" aria-hidden="true" />
          <span>100% Local Browser RAM — Zero Upload · Strict Schema v1.0 Validation</span>
        </div>

        {/* Drag and Drop Surface */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const file = e.dataTransfer.files[0];
            if (file) void processFile(file);
          }}
          className={`mt-4 flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition ${
            dragging
              ? 'border-cyan-400 bg-cyan-500/10'
              : 'border-slate-700 bg-[#050912] hover:border-slate-500'
          }`}
        >
          <Upload className="h-8 w-8 text-cyan-400" aria-hidden="true" />
          <p className="mt-3 text-sm font-medium text-slate-100">
            {busy
              ? 'Validating & loading report in browser RAM…'
              : 'Drag & drop summary.json or layers.parquet here'}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Max file size 50 MiB · JSON loads with 0 WASM · Parquet loads via lazy DuckDB-WASM
          </p>

          <input
            ref={inputRef}
            type="file"
            accept=".json,.parquet"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void processFile(file);
            }}
          />

          <button
            type="button"
            disabled={busy}
            onClick={() => inputRef.current?.click()}
            className="mt-4 rounded-lg border border-cyan-500/50 bg-cyan-500/20 px-4 py-2 text-xs font-semibold text-cyan-50 transition hover:bg-cyan-500/30 disabled:opacity-50"
          >
            Choose Local File
          </button>
        </div>

        <div className="mt-3 grid grid-cols-2 gap-2 text-[11px] text-slate-400">
          <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/60 p-2">
            <FileJson className="h-4 w-4 shrink-0 text-cyan-300" aria-hidden="true" />
            <span>
              <strong className="text-slate-200">summary.json</strong> (Instant · 0 WASM)
            </span>
          </div>
          <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-900/60 p-2">
            <FileSpreadsheet className="h-4 w-4 shrink-0 text-indigo-300" aria-hidden="true" />
            <span>
              <strong className="text-slate-200">layers.parquet</strong> (Local DuckDB RAM)
            </span>
          </div>
        </div>

        {error && (
          <div
            role="alert"
            className="mt-3 rounded-lg border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-200"
          >
            {error}
          </div>
        )}
      </div>
    </div>
  );
}
