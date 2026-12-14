import { useState } from 'react';
import { AlertTriangle, CheckCircle2, Send, X } from 'lucide-react';
import type { StudySummary } from '../types/atlas';

interface SubmitManifestModalProps {
  isOpen: boolean;
  currentSummary: StudySummary | null;
  onClose: () => void;
}

const DEFAULT_ENDPOINT = '/api/v1/submissions';

export function SubmitManifestModal({
  isOpen,
  currentSummary,
  onClose,
}: SubmitManifestModalProps) {
  const [studyId, setStudyId] = useState(currentSummary?.study_id ?? 'my-model-diff');
  const [title, setTitle] = useState(currentSummary?.title ?? 'My ManifoldDiff Study');
  const [modelA, setModelA] = useState(currentSummary?.provenance.model_a_id ?? 'Qwen/Qwen2.5-3B');
  const [modelB, setModelB] = useState(
    currentSummary?.provenance.model_b_id ?? 'Qwen/Qwen2.5-3B-Instruct',
  );
  const [reportUrl, setReportUrl] = useState('https://huggingface.co/datasets/');
  const [engine, setEngine] = useState<'continuous' | 'statistical' | 'auto'>(
    currentSummary?.provenance.engine ?? 'statistical',
  );
  const [handle, setHandle] = useState('');
  const [notes, setNotes] = useState('');

  const [submitting, setSubmitting] = useState(false);
  const [degradedMessage, setDegradedMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [successId, setSuccessId] = useState<string | null>(null);

  if (!isOpen) return null;

  const handleSubmit = async (ev: React.FormEvent) => {
    ev.preventDefault();
    setSubmitting(true);
    setErrorMessage(null);
    setDegradedMessage(null);
    setSuccessId(null);

    const payload = {
      study_id: studyId.trim(),
      title: title.trim(),
      model_a_id: modelA.trim(),
      model_b_id: modelB.trim(),
      report_url: reportUrl.trim(),
      engine,
      max_msa_distance: currentSummary?.metrics_summary.max_msa_distance ?? 0.35,
      max_divergence_gap: currentSummary?.metrics_summary.max_divergence_gap ?? 0.3,
      ...(handle.trim() ? { submitter_handle: handle.trim() } : {}),
      ...(notes.trim() ? { notes: notes.trim() } : {}),
    };

    try {
      const resp = await fetch(DEFAULT_ENDPOINT, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (resp.status === 429) {
        const retryAfter = resp.headers.get('Retry-After');
        setDegradedMessage(
          `Community submission API is currently rate-limited (HTTP 429${
            retryAfter ? `, retry after ${retryAfter}s` : ''
          }). Read-only Atlas exploration and local report inspection remain 100% unaffected.`,
        );
        return;
      }

      if (resp.status === 404 || resp.status >= 500) {
        setDegradedMessage(
          'Optional submission Edge Worker is not enabled on this static deployment. All Atlas features continue working at full speed.',
        );
        return;
      }

      const data = (await resp.json()) as {
        ok?: boolean;
        id?: string;
        message?: string;
        issues?: Array<{ path: string; message: string }>;
      };

      if (!resp.ok || !data.ok) {
        const firstIssue = data.issues?.[0];
        setErrorMessage(
          firstIssue
            ? `${firstIssue.path}: ${firstIssue.message}`
            : data.message ?? `Submission rejected (HTTP ${resp.status}).`,
        );
        return;
      }

      setSuccessId(data.id ?? 'recorded');
    } catch {
      setDegradedMessage(
        'Offline or submission Worker unreachable — degraded gracefully. All static Atlas and local browser-RAM features remain 100% functional.',
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="submit-manifest-title"
    >
      <div className="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-2xl border border-slate-700/90 bg-[#0a1120] p-5 shadow-2xl">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 id="submit-manifest-title" className="text-base font-semibold text-slate-100">
              Submit Community Benchmark Manifest (Opt-In)
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              Metadata-only JSON pointer to a public GitHub or Hugging Face report. Never uploads
              model weights or private files.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close submission modal"
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {degradedMessage && (
          <div
            role="status"
            className="mt-3 flex items-start gap-2 rounded-xl border border-amber-500/40 bg-amber-950/35 px-3 py-2.5 text-xs text-amber-200"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
            <span>{degradedMessage}</span>
          </div>
        )}

        {errorMessage && (
          <div
            role="alert"
            className="mt-3 rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-200"
          >
            {errorMessage}
          </div>
        )}

        {successId && (
          <div
            role="status"
            className="mt-3 flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-950/40 px-3 py-2.5 text-xs text-emerald-200"
          >
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" aria-hidden="true" />
            <span>
              Manifest queued for review! Submission ID:{' '}
              <code className="font-mono">{successId}</code>
            </span>
          </div>
        )}

        <form onSubmit={(e) => void handleSubmit(e)} className="mt-4 space-y-3 text-xs">
          <div className="grid grid-cols-2 gap-3">
            <label className="block">
              <span className="text-slate-300">Study Slug</span>
              <input
                required
                value={studyId}
                onChange={(e) => setStudyId(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-[#050912] px-2.5 py-1.5 font-mono text-slate-100 focus:border-cyan-400 focus:outline-none"
              />
            </label>
            <label className="block">
              <span className="text-slate-300">Engine</span>
              <select
                value={engine}
                onChange={(e) =>
                  setEngine(e.target.value as 'continuous' | 'statistical' | 'auto')
                }
                className="mt-1 w-full rounded-lg border border-slate-700 bg-[#050912] px-2.5 py-1.5 text-slate-100 focus:border-cyan-400 focus:outline-none"
              >
                <option value="statistical">statistical (Fisher-Rao)</option>
                <option value="continuous">continuous (Pullback JVP)</option>
                <option value="auto">auto</option>
              </select>
            </label>
          </div>

          <label className="block">
            <span className="text-slate-300">Title</span>
            <input
              required
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-[#050912] px-2.5 py-1.5 text-slate-100 focus:border-cyan-400 focus:outline-none"
            />
          </label>

          <div className="grid grid-cols-2 gap-3">
            <label className="block">
              <span className="text-slate-300">Model A ID</span>
              <input
                required
                value={modelA}
                onChange={(e) => setModelA(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-[#050912] px-2.5 py-1.5 font-mono text-slate-100 focus:border-cyan-400 focus:outline-none"
              />
            </label>
            <label className="block">
              <span className="text-slate-300">Model B ID</span>
              <input
                required
                value={modelB}
                onChange={(e) => setModelB(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-[#050912] px-2.5 py-1.5 font-mono text-slate-100 focus:border-cyan-400 focus:outline-none"
              />
            </label>
          </div>

          <label className="block">
            <span className="text-slate-300">
              Public Report URL (strictly https://github.com/… or https://huggingface.co/…)
            </span>
            <input
              required
              type="url"
              value={reportUrl}
              onChange={(e) => setReportUrl(e.target.value)}
              placeholder="https://huggingface.co/datasets/org/manifolddiff-report"
              className="mt-1 w-full rounded-lg border border-slate-700 bg-[#050912] px-2.5 py-1.5 font-mono text-slate-100 focus:border-cyan-400 focus:outline-none"
            />
          </label>

          <div className="grid grid-cols-2 gap-3">
            <label className="block">
              <span className="text-slate-300">Handle (optional)</span>
              <input
                value={handle}
                onChange={(e) => setHandle(e.target.value)}
                placeholder="@researcher"
                className="mt-1 w-full rounded-lg border border-slate-700 bg-[#050912] px-2.5 py-1.5 font-mono text-slate-100 focus:border-cyan-400 focus:outline-none"
              />
            </label>
            <label className="block">
              <span className="text-slate-300">Notes (optional)</span>
              <input
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Key layer observation"
                className="mt-1 w-full rounded-lg border border-slate-700 bg-[#050912] px-2.5 py-1.5 text-slate-100 focus:border-cyan-400 focus:outline-none"
              />
            </label>
          </div>

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-700 px-3.5 py-1.5 text-slate-300 hover:bg-slate-800"
            >
              Close
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/50 bg-cyan-500/20 px-4 py-1.5 font-semibold text-cyan-50 transition hover:bg-cyan-500/30 disabled:opacity-50"
            >
              <Send className="h-3.5 w-3.5" aria-hidden="true" />
              {submitting ? 'Submitting…' : 'Submit Metadata'}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
