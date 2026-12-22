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
    expect(assertReadOnlySql('-- leading note\nSELECT layer_name FROM layers')).toContain(
      'SELECT layer_name FROM layers',
    );
    expect(assertReadOnlySql("SELECT ';' AS sep, layer_name FROM layers;")).toBe(
      "SELECT ';' AS sep, layer_name FROM layers",
    );
  });

  it('blocks multi-statement queries and write/DDL/extension keywords', () => {
    expect(() => assertReadOnlySql('')).toThrow(/empty/i);
    expect(() => assertReadOnlySql('SELECT 1; DROP TABLE layers')).toThrow(/single/i);
    expect(() => assertReadOnlySql('DROP TABLE layers')).toThrow(/blocked|read-only/i);
    expect(() => assertReadOnlySql("COPY layers TO '/tmp/x.csv'")).toThrow(/blocked|read-only/i);
    expect(() => assertReadOnlySql("SELECT 1 FROM layers WHERE 'a' = 'a' -- ATTACH")).toThrow(
      /blocked/i,
    );
    expect(() => assertReadOnlySql("SELECT 1; COPY layers TO '/tmp/out.csv'")).toThrow(/single/i);
    expect(() => assertReadOnlySql("ATTACH 'evil.db' AS evil")).toThrow(/blocked|read-only/i);
    expect(() => assertReadOnlySql('DETACH evil')).toThrow(/blocked|read-only/i);
    expect(() => assertReadOnlySql('PRAGMA version')).toThrow(/blocked|read-only/i);
    expect(() => assertReadOnlySql('LOAD httpfs')).toThrow(/blocked|read-only/i);
    expect(() => assertReadOnlySql('INSTALL httpfs')).toThrow(/blocked|read-only/i);
    expect(() => assertReadOnlySql('CALL duckdb_settings()')).toThrow(/blocked|read-only/i);
  });

  it('blocks remote URL table functions, comment-split bypasses, httpfs, and external URI schemes', () => {
    expect(() =>
      assertReadOnlySql("SELECT * FROM read_csv('https://attacker.example/leak.csv')"),
    ).toThrow(/blocked/i);
    expect(() =>
      assertReadOnlySql("SELECT * FROM read_parquet('http://attacker.example/p.parquet')"),
    ).toThrow(/blocked/i);
    expect(() =>
      assertReadOnlySql("SELECT * FROM read_parquet/*bypass*/('layers.parquet')"),
    ).toThrow(/blocked/i);
    expect(() =>
      assertReadOnlySql("SELECT * FROM read_json_auto('https://attacker.example/a.json')"),
    ).toThrow(/blocked/i);
    expect(() =>
      assertReadOnlySql("SELECT * FROM 'https://attacker.example/replacement.parquet'"),
    ).toThrow(/blocked/i);
    expect(() => assertReadOnlySql("SELECT * FROM glob('/etc/*')")).toThrow(/blocked/i);
    expect(() => assertReadOnlySql("SELECT * FROM layers WHERE layer_name = 'httpfs'")).toThrow(
      /blocked/i,
    );
    expect(() => assertReadOnlySql('SELECT * FROM read_xlsx("a.xlsx")')).toThrow(/blocked/i);
    expect(() => assertReadOnlySql('SELECT * FROM duckdb_extensions()')).toThrow(/blocked/i);
    expect(() => assertReadOnlySql('SELECT * FROM duckdb_secrets/*comment*/()')).toThrow(/blocked/i);
    expect(() => assertReadOnlySql('SELECT * FROM duckdb_settings()')).toThrow(/blocked/i);
    expect(() => assertReadOnlySql("SELECT getenv/*comment*/('HOME')")).toThrow(/blocked/i);
  });
});
