import type { HTMLAttributes, ReactNode } from 'react';

export interface PanelProps extends HTMLAttributes<HTMLDivElement> {
  as?: 'div' | 'section' | 'aside';
  children: ReactNode;
}

export function Panel({ as = 'section', className = '', children, ...rest }: PanelProps) {
  const Component = as;
  return (
    <Component
      className={`flex flex-col overflow-hidden rounded-[6px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] ${className}`.trim()}
      {...rest}
    >
      {children}
    </Component>
  );
}

export interface PanelHeaderProps extends HTMLAttributes<HTMLDivElement> {
  children: ReactNode;
}

export function PanelHeader({ className = '', children, ...rest }: PanelHeaderProps) {
  return (
    <div
      className={`flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-3.5 py-2.5 ${className}`.trim()}
      {...rest}
    >
      {children}
    </div>
  );
}

export interface PanelBodyProps extends HTMLAttributes<HTMLDivElement> {
  children: ReactNode;
}

export function PanelBody({ className = '', children, ...rest }: PanelBodyProps) {
  return (
    <div className={`p-3.5 ${className}`.trim()} {...rest}>
      {children}
    </div>
  );
}
