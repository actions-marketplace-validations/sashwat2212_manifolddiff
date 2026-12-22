import type * as DuckDBNamespace from '@duckdb/duckdb-wasm';

export interface DuckDbQueryResult {
  columns: string[];
  rows: Record<string, unknown>[];
  elapsedMs: number;
  memoryLimit: string;
}

export interface DuckDbRuntimeInfo {
  initialized: boolean;
  memoryLimit: string;
  bundleType: 'eh' | 'mvp' | null;
}

const READ_ONLY_PREFIX_RE = /^\s*(SELECT|WITH|DESCRIBE|SUMMARIZE|SHOW)\b/i;
const FORBIDDEN_SQL_RE =
  /\b(ATTACH|DETACH|COPY|EXPORT|IMPORT|INSTALL|LOAD|CREATE|DROP|ALTER|INSERT|UPDATE|DELETE|TRUNCATE|CALL|PRAGMA|SET|RESET|USE|BEGIN|COMMIT|ROLLBACK|CHECKPOINT|VACUUM|HTTPFS|EXECUTE|PREPARE|DEALLOCATE)\b/i;
const FORBIDDEN_EXTERNAL_IO_RE =
  /(?:https?|s3|gs|hf|ftp|file):\/\/|\b(read_csv|read_csv_auto|read_parquet|read_json|read_json_auto|read_ndjson|read_ndjson_auto|read_text|read_blob|read_xlsx|read_avro|parquet_scan|parquet_metadata|parquet_schema|glob|sniff_csv|iceberg_scan|iceberg_metadata|delta_scan|sqlite_scan|postgres_scan|mysql_scan|xlsx_scan|query_table|duckdb_secrets|duckdb_extensions|duckdb_settings|duckdb_variables|duckdb_databases|duckdb_schemas|duckdb_tables|duckdb_views|duckdb_types|pragma_version|pragma_database_list|pragma_table_info|current_setting|getenv)\s*\(/i;

function stripSqlCommentsAndCheckSemicolons(rawSql: string): {
  strippedComments: string;
  hasInternalSemicolon: boolean;
} {
  let out = '';
  let inSingleQuote = false;
  let inDoubleQuote = false;
  let inLineComment = false;
  let inBlockComment = false;
  let seenNonTrailingSemi = false;
  let hasSemicolon = false;

  for (let i = 0; i < rawSql.length; i += 1) {
    const ch = rawSql[i]!;
    const next = rawSql[i + 1] ?? '';

    if (inLineComment) {
      if (ch === '\n' || ch === '\r') {
        inLineComment = false;
        out += ch;
      }
      continue;
    }

    if (inBlockComment) {
      if (ch === '*' && next === '/') {
        inBlockComment = false;
        out += ' ';
        i += 1;
      }
      continue;
    }

    if (inSingleQuote) {
      out += ch;
      if (ch === "'" && next === "'") {
        out += next;
        i += 1;
      } else if (ch === "'") {
        inSingleQuote = false;
      }
      continue;
    }

    if (inDoubleQuote) {
      out += ch;
      if (ch === '"' && next === '"') {
        out += next;
        i += 1;
      } else if (ch === '"') {
        inDoubleQuote = false;
      }
      continue;
    }

    if (ch === '-' && next === '-') {
      inLineComment = true;
      i += 1;
      continue;
    }
    if (ch === '/' && next === '*') {
      inBlockComment = true;
      i += 1;
      continue;
    }

    if (ch === "'") {
      inSingleQuote = true;
      if (hasSemicolon) seenNonTrailingSemi = true;
      out += ch;
      continue;
    }
    if (ch === '"') {
      inDoubleQuote = true;
      if (hasSemicolon) seenNonTrailingSemi = true;
      out += ch;
      continue;
    }
    if (ch === ';') {
      if (hasSemicolon) seenNonTrailingSemi = true;
      hasSemicolon = true;
      out += ch;
      continue;
    }

    if (!/\s/.test(ch) && hasSemicolon) {
      seenNonTrailingSemi = true;
    }
    out += ch;
  }

  return { strippedComments: out, hasInternalSemicolon: seenNonTrailingSemi };
}

/**
 * Strictly enforce read-only single-statement SQL queries in the browser sandbox.
 */
export function assertReadOnlySql(sql: string): string {
  const trimmed = sql.trim().replace(/;+\s*$/, '');
  if (!trimmed) {
    throw new Error('SQL query cannot be empty.');
  }

  const { strippedComments, hasInternalSemicolon } = stripSqlCommentsAndCheckSemicolons(trimmed);
  if (hasInternalSemicolon) {
    throw new Error('Only a single read-only SQL statement is permitted.');
  }

  const commentFreeTrimmed = strippedComments.trim().replace(/;+\s*$/, '');
  if (!commentFreeTrimmed) {
    throw new Error('SQL query cannot be empty.');
  }

  if (FORBIDDEN_SQL_RE.test(trimmed) || FORBIDDEN_SQL_RE.test(commentFreeTrimmed)) {
    throw new Error('Write, DDL, PRAGMA, COPY, and extension statements are blocked in read-only mode.');
  }
  if (FORBIDDEN_EXTERNAL_IO_RE.test(trimmed) || FORBIDDEN_EXTERNAL_IO_RE.test(commentFreeTrimmed)) {
    throw new Error(
      'Remote URLs, external file readers, and filesystem functions are blocked in read-only mode.',
    );
  }
  if (!READ_ONLY_PREFIX_RE.test(commentFreeTrimmed)) {
    throw new Error('Only read-only SELECT / WITH / DESCRIBE / SUMMARIZE queries are permitted.');
  }
  return trimmed;
}

function detectMobileDevice(): boolean {
  if (typeof navigator === 'undefined' || typeof window === 'undefined') {
    return false;
  }
  const uaMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  return uaMobile || window.innerWidth <= 768;
}

class LazyDuckDbClient {
  private db: DuckDBNamespace.AsyncDuckDB | null = null;
  private conn: DuckDBNamespace.AsyncDuckDBConnection | null = null;
  private initPromise: Promise<void> | null = null;
  private memoryLimit = '512MB';
  private bundleType: 'eh' | 'mvp' | null = null;
  private registeredStudyKey: string | null = null;

  public getRuntimeInfo(): DuckDbRuntimeInfo {
    return {
      initialized: this.db !== null && this.conn !== null,
      memoryLimit: this.memoryLimit,
      bundleType: this.bundleType,
    };
  }

  /**
   * Lazily dynamically imports `@duckdb/duckdb-wasm` ONLY when invoked.
   * Selects single-threaded `eh` bundle (`mvp` fallback) so COOP/COEP headers
   * are never required, and applies explicit `SET memory_limit`.
   */
  public async ensureInitialized(): Promise<void> {
    if (this.db && this.conn) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      // Dynamic import ensures ZERO .wasm or DuckDB JS is downloaded on initial page load.
      const duckdb = await import('@duckdb/duckdb-wasm');

      const allBundles = duckdb.getJsDelivrBundles();
      // Strictly exclude COI/pthreads bundle so zero COOP/COEP headers are required
      const singleThreadBundles: DuckDBNamespace.DuckDBBundles = {
        mvp: allBundles.mvp,
        eh: allBundles.eh,
      };
      const bundle = await duckdb.selectBundle(singleThreadBundles);
      this.bundleType = bundle.mainModule.includes('-eh') ? 'eh' : 'mvp';

      let workerResp: Response;
      try {
        workerResp = await fetch(bundle.mainWorker!);
      } catch {
        throw new Error(
          'Unable to download DuckDB-WASM for local .parquet parsing while offline. Drop summary.json for 100% offline zero-WASM inspection, or open the Atlas once while online.',
        );
      }
      if (!workerResp.ok) {
        throw new Error(`Failed to fetch DuckDB-WASM worker (HTTP ${workerResp.status}).`);
      }
      const workerUrl = URL.createObjectURL(await workerResp.blob());
      try {
        const worker = new Worker(workerUrl);
        const logger = new duckdb.ConsoleLogger(duckdb.LogLevel.WARNING);
        const db = new duckdb.AsyncDuckDB(logger, worker);

        await new Promise<void>((resolve, reject) => {
          const onWorkerError = (ev: ErrorEvent) => {
            worker.terminate();
            reject(
              new Error(
                `DuckDB-WASM worker failed to load (${ev.message || 'network or CSP error'}).`,
              ),
            );
          };
          worker.addEventListener('error', onWorkerError, { once: true });
          db.instantiate(bundle.mainModule, bundle.pthreadWorker)
            .then(() => {
              worker.removeEventListener('error', onWorkerError);
              resolve();
            })
            .catch((err: unknown) => {
              worker.removeEventListener('error', onWorkerError);
              reject(err);
            });
        });

        const conn = await db.connect();
        this.memoryLimit = detectMobileDevice() ? '256MB' : '512MB';
        await conn.query(`SET memory_limit = '${this.memoryLimit}';`);
        await conn.query('SET threads = 1;');

        this.db = db;
        this.conn = conn;
      } finally {
        URL.revokeObjectURL(workerUrl);
      }
    })();

    try {
      await this.initPromise;
    } catch (err) {
      this.initPromise = null;
      throw err;
    }
  }

  public async mountAtlasParquet(
    studyId: string,
    layersUrl: string,
    samplesUrl?: string,
  ): Promise<void> {
    await this.ensureInitialized();
    const key = `atlas:${studyId}:${layersUrl}:${samplesUrl ?? ''}`;
    if (this.registeredStudyKey === key) return;

    const db = this.db!;
    const conn = this.conn!;

    const registerBufferFromUrl = async (virtualName: string, relUrl: string) => {
      const absUrl = new URL(relUrl, window.location.origin).toString();
      const resp = await fetch(absUrl);
      if (!resp.ok) {
        throw new Error(`Failed to fetch ${relUrl} (HTTP ${resp.status}).`);
      }
      const buf = new Uint8Array(await resp.arrayBuffer());
      await db.dropFile(virtualName).catch(() => {});
      await db.registerFileBuffer(virtualName, buf);
    };

    await registerBufferFromUrl('layers.parquet', layersUrl);
    await conn.query("CREATE OR REPLACE VIEW layers AS SELECT * FROM read_parquet('layers.parquet');");

    if (samplesUrl) {
      await registerBufferFromUrl('samples.parquet', samplesUrl);
      await conn.query("CREATE OR REPLACE VIEW samples AS SELECT * FROM read_parquet('samples.parquet');");
    } else {
      await conn.query(
        'CREATE OR REPLACE VIEW samples AS SELECT study_id, 0 AS sample_idx, layer_idx, layer_name, msa_distance, msa_similarity, hilbert_distance, cond_a, cond_b, degenerate_flag FROM layers WHERE 1 = 0;',
      );
    }

    this.registeredStudyKey = key;
  }

  /**
   * Parse a user-dropped local `.parquet` file 100% inside browser RAM with ZERO network upload.
   */
  public async readLocalParquetFile(file: File): Promise<Record<string, unknown>[]> {
    await this.ensureInitialized();
    const db = this.db!;
    const conn = this.conn!;

    const bytes = new Uint8Array(await file.arrayBuffer());
    const virtualName = 'local_layers.parquet';
    await db.dropFile(virtualName).catch(() => {});
    await db.registerFileBuffer(virtualName, bytes);
    await conn.query(`CREATE OR REPLACE VIEW layers AS SELECT * FROM read_parquet('${virtualName}');`);
    await conn.query(
      'CREATE OR REPLACE VIEW samples AS SELECT study_id, 0 AS sample_idx, layer_idx, layer_name, msa_distance, msa_similarity, hilbert_distance, cond_a, cond_b, degenerate_flag FROM layers WHERE 1 = 0;',
    );
    this.registeredStudyKey = `local:${file.name}:${file.size}:${file.lastModified}`;

    const arrowTable = await conn.query('SELECT * FROM layers ORDER BY layer_idx ASC;');
    return arrowTable.toArray().map((row) => normalizeArrowRow(row.toJSON() as Record<string, unknown>));
  }

  public async runReadOnlyQuery(sql: string): Promise<DuckDbQueryResult> {
    const safeSql = assertReadOnlySql(sql);
    await this.ensureInitialized();

    const start = performance.now();
    const arrowTable = await this.conn!.query(safeSql);
    const elapsedMs = performance.now() - start;

    const columns = arrowTable.schema.fields.map((f) => f.name);
    const rows = arrowTable
      .toArray()
      .map((row) => normalizeArrowRow(row.toJSON() as Record<string, unknown>));

    return {
      columns,
      rows,
      elapsedMs,
      memoryLimit: this.memoryLimit,
    };
  }
}

function normalizeArrowRow(raw: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(raw)) {
    if (typeof v === 'bigint') {
      out[k] = Number(v);
    } else if (v && typeof v === 'object' && 'toArray' in v) {
      out[k] = Array.from((v as { toArray: () => Iterable<unknown> }).toArray());
    } else {
      out[k] = v;
    }
  }
  return out;
}

export const duckDbClient = new LazyDuckDbClient();
