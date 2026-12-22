import { describe, expect, it, vi } from 'vitest';
import { createApp, upstashFixedWindowRateLimit, type Env } from './index';

interface RecordedInsert {
  sql: string;
  params: unknown[];
}

function createMockD1() {
  const inserts: RecordedInsert[] = [];
  const db = {
    prepare(sql: string) {
      return {
        bind(...params: unknown[]) {
          return {
            async run() {
              inserts.push({ sql, params });
              return { success: true };
            },
          };
        },
      };
    },
  } as unknown as D1Database;
  return { db, inserts };
}

const VALID_PAYLOAD = {
  study_id: 'qwen25-7b-bf16-vs-awq',
  title: 'Qwen2.5-7B BF16 vs AWQ 4-bit',
  model_a_id: 'Qwen/Qwen2.5-7B',
  model_b_id: 'Qwen/Qwen2.5-7B-AWQ',
  report_url: 'https://huggingface.co/datasets/org/qwen25-7b-manifolddiff',
  engine: 'statistical' as const,
  max_msa_distance: 0.612,
  max_divergence_gap: 0.548,
  submitter_handle: 'ml-researcher',
  notes: 'Layer 14 exhibits severe Fisher-Rao anisotropy under AWQ.',
};

describe('ManifoldDiff Edge Submission Worker', () => {
  it('GET /api/v1/health returns ok: true', async () => {
    const app = createApp();
    const res = await app.request('/api/v1/health');
    expect(res.status).toBe(200);
    const body = (await res.json()) as { ok: boolean; service: string };
    expect(body.ok).toBe(true);
    expect(body.service).toBe('manifolddiff-edge-submissions');
  });

  it('POST /api/v1/submissions accepts valid GitHub/HF metadata and executes parameterized D1 insert', async () => {
    const { db, inserts } = createMockD1();
    const app = createApp({
      rateLimiter: async () => ({ allowed: true, count: 1, limit: 10, retryAfterSeconds: 0 }),
    });

    const res = await app.request(
      '/api/v1/submissions',
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'CF-Connecting-IP': '203.0.113.42',
        },
        body: JSON.stringify(VALID_PAYLOAD),
      },
      { DB: db } as Env,
    );

    expect(res.status).toBe(201);
    const body = (await res.json()) as { ok: boolean; id: string; status: string; study_id: string };
    expect(body.ok).toBe(true);
    expect(body.status).toBe('pending');
    expect(body.study_id).toBe(VALID_PAYLOAD.study_id);
    expect(body.id).toMatch(/^[0-9a-f-]{36}$/);

    expect(inserts).toHaveLength(1);
    expect(inserts[0]?.sql).toContain('INSERT INTO submissions');
    expect(inserts[0]?.sql).toContain('VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, \'pending\', ?)');
    expect(inserts[0]?.params[1]).toBe(VALID_PAYLOAD.study_id);
    expect(inserts[0]?.params[5]).toBe(VALID_PAYLOAD.report_url);
  });

  it('POST /api/v1/submissions accepts valid https://github.com/... report URLs', async () => {
    const { db, inserts } = createMockD1();
    const app = createApp({
      rateLimiter: async () => ({ allowed: true, count: 2, limit: 10, retryAfterSeconds: 0 }),
    });

    const res = await app.request(
      '/api/v1/submissions',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...VALID_PAYLOAD,
          report_url: 'https://github.com/manifolddiff/atlas-reports/tree/main/qwen',
        }),
      },
      { DB: db } as Env,
    );

    expect(res.status).toBe(201);
    expect(inserts).toHaveLength(1);
  });

  it('POST /api/v1/submissions rejects non-GitHub/HF or non-HTTPS URLs with HTTP 400', async () => {
    const { db, inserts } = createMockD1();
    const app = createApp({
      rateLimiter: async () => ({ allowed: true, count: 1, limit: 10, retryAfterSeconds: 0 }),
    });

    const badUrls = [
      'https://evil.example.com/user/report',
      'http://github.com/org/repo',
      'https://github.com/only-one-segment',
      'https://github.com/org/../secret',
      'https://github.com/org/repo/../../secret',
      'https://github.com/org/%2e%2e/secret',
      'https://github.com.evil.io/org/repo',
      'https://user@github.com/org/repo',
      'https://github.com:8443/org/repo',
      'javascript:alert(1)',
    ];

    for (const badUrl of badUrls) {
      const res = await app.request(
        '/api/v1/submissions',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...VALID_PAYLOAD, report_url: badUrl }),
        },
        { DB: db } as Env,
      );
      expect(res.status).toBe(400);
      const body = (await res.json()) as { ok: boolean; error: string };
      expect(body.ok).toBe(false);
      expect(body.error).toBe('validation_error');
    }

    expect(inserts).toHaveLength(0);
  });

  it('POST /api/v1/submissions returns HTTP 429 with Retry-After when Upstash fixed-window limit is exceeded', async () => {
    const { db, inserts } = createMockD1();
    const app = createApp({
      rateLimiter: async () => ({
        allowed: false,
        count: 11,
        limit: 10,
        retryAfterSeconds: 1842,
      }),
    });

    const res = await app.request(
      '/api/v1/submissions',
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'CF-Connecting-IP': '198.51.100.7',
        },
        body: JSON.stringify(VALID_PAYLOAD),
      },
      { DB: db } as Env,
    );

    expect(res.status).toBe(429);
    expect(res.headers.get('Retry-After')).toBe('1842');
    expect(res.headers.get('X-RateLimit-Remaining')).toBe('0');
    const body = (await res.json()) as { ok: boolean; error: string };
    expect(body.ok).toBe(false);
    expect(body.error).toBe('rate_limit_exceeded');
    expect(inserts).toHaveLength(0);
  });

  it('upstashFixedWindowRateLimit issues single pipeline request with INCR + EXPIRE NX', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => [{ result: 11 }, { result: 0 }],
    });
    vi.stubGlobal('fetch', fetchMock);

    try {
      const result = await upstashFixedWindowRateLimit('192.0.2.99', {
        UPSTASH_REDIS_REST_URL: 'https://example.upstash.io',
        UPSTASH_REDIS_REST_TOKEN: 'test-token',
        RATE_LIMIT_MAX_REQUESTS: '10',
        RATE_LIMIT_WINDOW_SECONDS: '3600',
      });

      expect(fetchMock).toHaveBeenCalledTimes(1);
      const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
      expect(url).toBe('https://example.upstash.io/pipeline');
      expect(init.method).toBe('POST');
      const commands = JSON.parse(String(init.body)) as unknown[][];
      expect(commands[0]?.[0]).toBe('INCR');
      expect(commands[1]?.[0]).toBe('EXPIRE');
      expect(result.allowed).toBe(false);
      expect(result.count).toBe(11);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('POST /api/v1/submissions rejects oversized payloads (> 16 KiB) with HTTP 413', async () => {
    const { db, inserts } = createMockD1();
    const app = createApp({
      rateLimiter: async () => ({ allowed: true, count: 1, limit: 10, retryAfterSeconds: 0 }),
    });

    const oversizedBody = JSON.stringify({
      ...VALID_PAYLOAD,
      notes: 'A'.repeat(20 * 1024),
    });

    const res = await app.request(
      '/api/v1/submissions',
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': String(oversizedBody.length),
        },
        body: oversizedBody,
      },
      { DB: db } as Env,
    );

    expect(res.status).toBe(413);
    const body = (await res.json()) as { ok: boolean; error: string };
    expect(body.ok).toBe(false);
    expect(body.error).toBe('payload_too_large');
    expect(inserts).toHaveLength(0);
  });

  it('POST /api/v1/submissions rejects oversized payloads even without Content-Length header', async () => {
    const { db, inserts } = createMockD1();
    const app = createApp({
      rateLimiter: async () => ({ allowed: true, count: 1, limit: 10, retryAfterSeconds: 0 }),
    });

    const oversizedBody = JSON.stringify({
      ...VALID_PAYLOAD,
      notes: 'B'.repeat(20 * 1024),
    });

    const res = await app.request(
      '/api/v1/submissions',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: oversizedBody,
      },
      { DB: db } as Env,
    );

    expect(res.status).toBe(413);
    expect(inserts).toHaveLength(0);
  });

  it('POST /api/v1/submissions ignores spoofable X-Forwarded-For and relies on CF-Connecting-IP', async () => {
    const observedIps: string[] = [];
    const app = createApp({
      rateLimiter: async (clientIp) => {
        observedIps.push(clientIp);
        return { allowed: true, count: 1, limit: 10, retryAfterSeconds: 0 };
      },
    });

    const res = await app.request('/api/v1/submissions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Forwarded-For': '198.51.100.99',
      },
      body: JSON.stringify(VALID_PAYLOAD),
    });

    expect(res.status).toBe(201);
    expect(observedIps).toEqual(['127.0.0.1']);
  });

  it('POST /api/v1/submissions accepts 1-character study_id matching Python/UI schemas', async () => {
    const app = createApp({
      rateLimiter: async () => ({ allowed: true, count: 1, limit: 10, retryAfterSeconds: 0 }),
    });
    const res = await app.request('/api/v1/submissions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...VALID_PAYLOAD, study_id: 'x' }),
    });
    expect(res.status).toBe(201);
  });

  it('upstashFixedWindowRateLimit fails closed when fetch rejects', async () => {
    const fetchMock = vi.fn().mockRejectedValue(new Error('network down'));
    vi.stubGlobal('fetch', fetchMock);
    try {
      const result = await upstashFixedWindowRateLimit('192.0.2.10', {
        UPSTASH_REDIS_REST_URL: 'https://example.upstash.io',
        UPSTASH_REDIS_REST_TOKEN: 'test-token',
      });
      expect(result.allowed).toBe(false);
      expect(result.retryAfterSeconds).toBeGreaterThanOrEqual(1);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('POST /api/v1/submissions returns structured 503 when D1 run() rejects', async () => {
    const failingDb = {
      prepare() {
        return {
          bind() {
            return {
              async run() {
                throw new Error('D1 transient write failure');
              },
            };
          },
        };
      },
    } as unknown as D1Database;

    const app = createApp({
      rateLimiter: async () => ({ allowed: true, count: 1, limit: 10, retryAfterSeconds: 0 }),
    });
    const res = await app.request(
      '/api/v1/submissions',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(VALID_PAYLOAD),
      },
      { DB: failingDb } as Env,
    );

    expect(res.status).toBe(503);
    const body = (await res.json()) as { ok: boolean; error: string };
    expect(body.ok).toBe(false);
    expect(body.error).toBe('database_error');
  });
});
