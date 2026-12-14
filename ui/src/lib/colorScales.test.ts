import { describe, expect, it } from 'vitest';
import { clamp01, paletteGradientCss, samplePaletteCss, samplePaletteRGBNormalized } from './colorScales';

describe('colorScales (colorblind-safe Viridis/Cividis)', () => {
  it('clamps out-of-range and NaN inputs safely', () => {
    expect(clamp01(-0.5)).toBe(0);
    expect(clamp01(1.8)).toBe(1);
    expect(clamp01(Number.NaN)).toBe(0);
    expect(clamp01(0.42)).toBe(0.42);
  });

  it('produces valid normalized RGB values across [0, 1] for Viridis and Cividis', () => {
    for (const palette of ['viridis', 'cividis'] as const) {
      for (const t of [0, 0.25, 0.5, 0.75, 1]) {
        const [r, g, b] = samplePaletteRGBNormalized(t, palette);
        expect(r).toBeGreaterThanOrEqual(0);
        expect(r).toBeLessThanOrEqual(1);
        expect(g).toBeGreaterThanOrEqual(0);
        expect(g).toBeLessThanOrEqual(1);
        expect(b).toBeGreaterThanOrEqual(0);
        expect(b).toBeLessThanOrEqual(1);
      }
      expect(samplePaletteCss(0.5, palette)).toMatch(/^rgb\(\d+, \d+, \d+\)$/);
      expect(paletteGradientCss(palette)).toContain('linear-gradient');
    }
  });
});
