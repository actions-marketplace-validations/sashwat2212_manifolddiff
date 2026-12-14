import { describe, expect, it } from 'vitest';
import { assertReadOnlySql } from './duckdbClient';

describe('duckdbClient read-only SQL guard', () => {
  it('allows safe SELECT, WITH, DESCRIBE, and SUMMARIZE queries', () => {
    expect(assertReadOnlySql('SELECT layer_name, msa_distance FROM layers;')).toBe(
      'SELECT layer_name, msa_distance FROM layers',
    );
    expect(
      assertReadOnlySql('WITH ranked AS (SELECT * FROM layers) SELECT * FROM ranked LIMIT 5'),
    ).toContain('WITH ranked');
    expect(assertReadOnlySql('SUMMARIZE layers')).toBe('SUMMARIZE layers');
  });

  it('blocks multi-statement queries and write/DDL/extension keywords', () => {
    expect(() => assertReadOnlySql('')).toThrow(/empty/i);
    expect(() => assertReadOnlySql('SELECT 1; DROP TABLE layers')).toThrow(/single/i);
    expect(() => assertReadOnlySql('DROP TABLE layers')).toThrow(/read-only/i);
    expect(() => assertReadOnlySql("COPY layers TO '/tmp/x.csv'")).toThrow(/read-only/i);
    expect(() => assertReadOnlySql("SELECT 1 FROM layers WHERE 'a' = 'a' -- ATTACH")).toThrow(
      /blocked/i,
    );
  });
});
