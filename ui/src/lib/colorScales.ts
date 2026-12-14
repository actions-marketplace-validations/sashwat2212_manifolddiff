import type { ColorPalette } from '../types/atlas';

export type RGB = readonly [number, number, number];

// Colorblind-safe Viridis 9-stop LUT (perceptually uniform, WCAG 2.1 AA friendly)
const VIRIDIS_STOPS: readonly RGB[] = [
  [68, 1, 84],
  [72, 40, 120],
  [62, 74, 137],
  [49, 104, 142],
  [38, 130, 142],
  [31, 158, 137],
  [53, 183, 121],
  [109, 205, 89],
  [253, 231, 37],
];

// Colorblind-safe Cividis 9-stop LUT (optimized for deuteranopia/protanopia/tritanopia)
const CIVIDIS_STOPS: readonly RGB[] = [
  [0, 32, 76],
  [22, 54, 108],
  [58, 76, 111],
  [92, 99, 110],
  [124, 123, 120],
  [156, 148, 120],
  [190, 175, 111],
  [224, 204, 92],
  [253, 234, 69],
];

export function clamp01(t: number): number {
  if (!Number.isFinite(t)) return 0;
  if (t <= 0) return 0;
  if (t >= 1) return 1;
  return t;
}

/**
 * Sample a colorblind-safe Viridis or Cividis ramp at normalized `t in [0, 1]`.
 * Returns normalized RGB floats in `[0, 1]` suitable for Three.js vertex colors.
 */
export function samplePaletteRGBNormalized(
  t: number,
  palette: ColorPalette = 'viridis',
): [number, number, number] {
  const stops = palette === 'cividis' ? CIVIDIS_STOPS : VIRIDIS_STOPS;
  const clamped = clamp01(t);
  const scaled = clamped * (stops.length - 1);
  const idx = Math.min(Math.floor(scaled), stops.length - 2);
  const frac = scaled - idx;

  const c0 = stops[idx]!;
  const c1 = stops[idx + 1]!;
  const r = (c0[0] + (c1[0] - c0[0]) * frac) / 255;
  const g = (c0[1] + (c1[1] - c0[1]) * frac) / 255;
  const b = (c0[2] + (c1[2] - c0[2]) * frac) / 255;
  return [r, g, b];
}

/**
 * Sample a colorblind-safe Viridis or Cividis ramp as a CSS `rgb(r, g, b)` string.
 */
export function samplePaletteCss(t: number, palette: ColorPalette = 'viridis'): string {
  const [r, g, b] = samplePaletteRGBNormalized(t, palette);
  return `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;
}

export function paletteGradientCss(palette: ColorPalette = 'viridis'): string {
  const stops = [0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => samplePaletteCss(t, palette));
  return `linear-gradient(90deg, ${stops.join(', ')})`;
}
