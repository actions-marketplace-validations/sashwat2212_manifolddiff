import { Moon, Send, Sun, Upload } from 'lucide-react';
import type { ColorPalette, ThemeMode } from '../types/atlas';
import { Badge } from './ui/Badge';
import { Button } from './ui/Button';
import { SegmentedControl } from './ui/SegmentedControl';

interface HeaderBarProps {
  theme: ThemeMode;
  palette: ColorPalette;
  onThemeChange: (theme: ThemeMode) => void;
  onPaletteChange: (palette: ColorPalette) => void;
  onOpenDropZone: () => void;
  onOpenSubmitModal: () => void;
}

const THEME_OPTIONS = [
  { value: 'dark' as const, label: 'Dark', icon: <Moon className="h-3 w-3" aria-hidden="true" /> },
  { value: 'light' as const, label: 'Light', icon: <Sun className="h-3 w-3" aria-hidden="true" /> },
];

const PALETTE_OPTIONS = [
  { value: 'viridis' as const, label: 'Viridis' },
  { value: 'cividis' as const, label: 'Cividis' },
];

function ManifoldWireframeMark() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 16 16"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      className="shrink-0 text-[var(--text-primary)]"
    >
      <path
        d="M1.5 11.5C3.5 9.5 5.2 4.5 8 4.5C10.8 4.5 12.5 9.5 14.5 11.5"
        stroke="currentColor"
        strokeWidth="1.35"
        strokeLinecap="round"
      />
      <path
        d="M1.5 8.2C3.7 6.8 5.4 2.5 8 2.5C10.6 2.5 12.3 6.8 14.5 8.2"
        stroke="currentColor"
        strokeWidth="1.15"
        strokeOpacity="0.6"
        strokeLinecap="round"
      />
      <path
        d="M1.5 13.5H14.5"
        stroke="currentColor"
        strokeWidth="1.1"
        strokeOpacity="0.4"
        strokeLinecap="round"
      />
      <path
        d="M4.8 5.2V13.5M8 2.5V13.5M11.2 5.2V13.5"
        stroke="currentColor"
        strokeWidth="0.95"
        strokeOpacity="0.35"
      />
    </svg>
  );
}

export function HeaderBar({
  theme,
  palette,
  onThemeChange,
  onPaletteChange,
  onOpenDropZone,
  onOpenSubmitModal,
}: HeaderBarProps) {
  return (
    <header className="sticky top-0 z-30 h-[52px] border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <div className="flex h-full items-center justify-between gap-3 px-4">
        {/* Left: Brand Wordmark, Breadcrumb & Scientific Spec Tag */}
        <div className="flex min-w-0 items-center gap-2.5">
          <div className="flex items-center gap-2">
            <ManifoldWireframeMark />
            <span className="text-sm font-semibold tracking-tight text-[var(--text-primary)]">
              ManifoldDiff
            </span>
          </div>
          <span className="text-[var(--border-strong)] select-none" aria-hidden="true">
            /
          </span>
          <span className="truncate text-xs font-medium text-[var(--text-secondary)]">
            Model Geometry Atlas
          </span>
          <Badge tone="neutral" className="hidden sm:inline-flex">
            v0.1.2
          </Badge>
          <span className="hidden font-mono text-[11px] text-[var(--text-muted)] xl:inline">
            Python/PyTorch/Triton · arXiv:2603.28764
          </span>
        </div>

        {/* Right: Workbench Controls */}
        <div className="flex shrink-0 items-center gap-2">
          <SegmentedControl
            options={THEME_OPTIONS}
            value={theme}
            onChange={onThemeChange}
            ariaLabel="Color theme"
            className="hidden sm:inline-flex"
          />
          <button
            type="button"
            onClick={() => onThemeChange(theme === 'dark' ? 'light' : 'dark')}
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            className="inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-[5px] border border-[var(--border-subtle)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] sm:hidden"
          >
            {theme === 'dark' ? (
              <Sun className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <Moon className="h-3.5 w-3.5" aria-hidden="true" />
            )}
          </button>

          <SegmentedControl
            options={PALETTE_OPTIONS}
            value={palette}
            onChange={onPaletteChange}
            ariaLabel="Colorblind-safe scientific palette"
            className="hidden md:inline-flex"
          />

          <Button variant="secondary" size="sm" onClick={onOpenDropZone}>
            <Upload className="h-3.5 w-3.5" aria-hidden="true" />
            <span className="hidden sm:inline">Open Local Report</span>
            <span className="sm:hidden">Open</span>
          </Button>

          <Button variant="primary" size="sm" onClick={onOpenSubmitModal}>
            <Send className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Submit</span>
          </Button>
        </div>
      </div>
    </header>
  );
}
