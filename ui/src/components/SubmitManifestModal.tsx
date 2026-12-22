import { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Send, X } from 'lucide-react';
import type { StudySummary } from '../types/atlas';
import { Button } from './ui/Button';

interface SubmitManifestModalProps {
  isOpen: boolean;
  currentSummary: StudySummary | null;
  onClose: () => void;
}

const DEFAULT_ENDPOINT = '/api/v1/submissions';

const INPUT_CLASS =
  'mt-1 w-full rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent)] focus:outline-none';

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

  useEffect(() => {
    if (!isOpen) return;
    setStudyId(currentSummary?.study_id ?? 'my-model-diff');
    setTitle(currentSummary?.title ?? 'My ManifoldDiff Study');
    setModelA(currentSummary?.provenance.model_a_id ?? 'Qwen/Qwen2.5-3B');
    setModelB(currentSummary?.provenance.model_b_id ?? 'Qwen/Qwen2.5-3B-Instruct');
    setEngine(currentSummary?.provenance.engine ?? 'statistical');
    setDegradedMessage(null);
    setErrorMessage(null);
    setSuccessId(null);
  }, [isOpen, currentSummary]);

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

      if (resp.status === 404 || resp.status === 405 || resp.status >= 500) {
        setDegradedMessage(
          'Optional submission Edge Worker is not enabled on this static deployment. All Atlas features continue working at full speed.',
        );
        return;
      }

      const contentType = resp.headers.get('content-type') ?? '';
      if (!contentType.toLowerCase().includes('application/json')) {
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
      className="fixed inset-0 z-50 flex items-center justify-center bg-[var(--backdrop)] p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="submit-manifest-title"
    >
      <div className="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-[6px] border border-[var(--border-strong)] bg-[var(--bg-surface)]">
        <div className="flex items-start justify-between gap-3 border-b border-[var(--border-subtle)] px-4 py-3">
          <div>
            <h2
              id="submit-manifest-title"
              className="text-sm font-semibold text-[var(--text-primary)]"
            >
              Submit Benchmark Manifest (Opt-In)
            </h2>
            <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
              Metadata-only JSON pointer to a public GitHub or Hugging Face report. Never uploads
              model weights or private files.
            </p>
          </div>
          <Button
            variant="ghost"
            size="sm"
            onClick={onClose}
            aria-label="Close submission modal"
            className="h-7 w-7 px-0"
          >
            <X className="h-4 w-4" />
          </Button>
        </div>

        <div className="p-4">
          {degradedMessage && (
            <div
              role="status"
              className="mb-3 flex items-start gap-2 rounded-[5px] border border-[var(--signal-warn-border)] bg-[var(--signal-warn-bg)] px-3 py-2 text-xs text-[var(--signal-warn-text)]"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{degradedMessage}</span>
            </div>
          )}

          {errorMessage && (
            <div
              role="alert"
              className="mb-3 rounded-[5px] border border-[var(--signal-danger-border)] bg-[var(--signal-danger-bg)] px-3 py-2 text-xs text-[var(--signal-danger-text)]"
            >
              {errorMessage}
            </div>
          )}

          {successId && (
            <div
              role="status"
              className="mb-3 flex items-center gap-2 rounded-[5px] border border-[var(--signal-ok-border)] bg-[var(--signal-ok-bg)] px-3 py-2 text-xs text-[var(--signal-ok-text)]"
            >
              <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>
                Manifest queued for review. ID: <code className="font-mono">{successId}</code>
              </span>
            </div>
          )}

          <form onSubmit={(e) => void handleSubmit(e)} className="space-y-3 text-xs">
            <div className="grid grid-cols-2 gap-3">
              <label className="block">
                <span className="text-[var(--text-secondary)]">Study Slug</span>
                <input
                  required
                  value={studyId}
                  onChange={(e) => setStudyId(e.target.value)}
                  className={`${INPUT_CLASS} font-mono`}
                />
              </label>
              <label className="block">
                <span className="text-[var(--text-secondary)]">Engine</span>
                <select
                  value={engine}
                  onChange={(e) =>
                    setEngine(e.target.value as 'continuous' | 'statistical' | 'auto')
                  }
                  className={INPUT_CLASS}
                >
                  <option value="statistical">statistical (Fisher-Rao)</option>
                  <option value="continuous">continuous (Pullback JVP)</option>
                  <option value="auto">auto</option>
                </select>
              </label>
            </div>

            <label className="block">
              <span className="text-[var(--text-secondary)]">Title</span>
              <input
                required
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                className={INPUT_CLASS}
              />
            </label>

            <div className="grid grid-cols-2 gap-3">
              <label className="block">
                <span className="text-[var(--text-secondary)]">Model A ID</span>
                <input
                  required
                  value={modelA}
                  onChange={(e) => setModelA(e.target.value)}
                  className={`${INPUT_CLASS} font-mono`}
                />
              </label>
              <label className="block">
                <span className="text-[var(--text-secondary)]">Model B ID</span>
                <input
                  required
                  value={modelB}
                  onChange={(e) => setModelB(e.target.value)}
                  className={`${INPUT_CLASS} font-mono`}
                />
              </label>
            </div>

            <label className="block">
              <span className="text-[var(--text-secondary)]">
                Public Report URL (https://github.com/… or https://huggingface.co/…)
              </span>
              <input
                required
                type="url"
                value={reportUrl}
                onChange={(e) => setReportUrl(e.target.value)}
                placeholder="https://huggingface.co/datasets/org/manifolddiff-report"
                className={`${INPUT_CLASS} font-mono`}
              />
            </label>

            <div className="grid grid-cols-2 gap-3">
              <label className="block">
                <span className="text-[var(--text-secondary)]">Handle (optional)</span>
                <input
                  value={handle}
                  onChange={(e) => setHandle(e.target.value)}
                  placeholder="@researcher"
                  className={`${INPUT_CLASS} font-mono`}
                />
              </label>
              <label className="block">
                <span className="text-[var(--text-secondary)]">Notes (optional)</span>
                <input
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="Key layer observation"
                  className={INPUT_CLASS}
                />
              </label>
            </div>

            <div className="flex justify-end gap-2 border-t border-[var(--border-subtle)] pt-3">
              <Button variant="secondary" size="md" onClick={onClose}>
                Close
              </Button>
              <Button type="submit" variant="primary" size="md" disabled={submitting}>
                <Send className="h-3.5 w-3.5" aria-hidden="true" />
                {submitting ? 'Submitting…' : 'Submit Metadata'}
              </Button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
}
