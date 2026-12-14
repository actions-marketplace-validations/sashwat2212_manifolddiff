import type { ReactNode } from 'react';

export type BadgeTone = 'neutral' | 'accent' | 'warning' | 'success';

export interface BadgeProps {
  tone?: BadgeTone;
  className?: string;
  children: ReactNode;
}

const TONE_CLASSES: Record<BadgeTone, string> = {
  neutral:
    'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)]',
  accent:
    'border-[var(--accent-border)] bg-[var(--accent-muted)] text-[var(--accent-text)]',
  warning:
    'border-[var(--signal-warn-border)] bg-[var(--signal-warn-bg)] text-[var(--signal-warn-text)]',
  success:
    'border-[var(--signal-ok-border)] bg-[var(--signal-ok-bg)] text-[var(--signal-ok-text)]',
};

export function Badge({ tone = 'neutral', className = '', children }: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-[4px] border px-1.5 py-0.5 font-mono text-[10px] leading-tight font-medium whitespace-nowrap ${TONE_CLASSES[tone]} ${className}`.trim()}
    >
      {children}
    </span>
  );
}
