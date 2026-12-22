import { Hono } from 'hono';
import { cors } from 'hono/cors';
import { z } from 'zod';

export interface Env {
  DB?: D1Database;
  UPSTASH_REDIS_REST_URL?: string;
  UPSTASH_REDIS_REST_TOKEN?: string;
  RATE_LIMIT_MAX_REQUESTS?: string;
  RATE_LIMIT_WINDOW_SECONDS?: string;
}

export interface RateLimitResult {
  allowed: boolean;
  count: number;
  limit: number;
  retryAfterSeconds: number;
}

export type RateLimiterFn = (
  clientIp: string,
  env: Env,
) => Promise<RateLimitResult>;

const ALLOWED_HOSTS = new Set(['github.com', 'huggingface.co']);
export const MAX_SUBMISSION_BODY_BYTES = 16 * 1024;

function isAllowedPublicReportUrl(rawUrl: string): boolean {
  if (/(?:^|\/)\.\.(?:\/|$)|%2e%2e/i.test(rawUrl)) {
    return false;
  }
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return false;
  }
  if (parsed.protocol !== 'https:') {
    return false;
  }
  if (parsed.port !== '') {
    return false;
  }
  if (!ALLOWED_HOSTS.has(parsed.hostname.toLowerCase())) {
    return false;
  }
  if (parsed.username || parsed.password) {
    return false;
  }
  const segments = parsed.pathname.split('/').filter(Boolean);
  if (segments.length < 2) {
    return false;
  }
  if (segments.some((seg) => seg === '..' || seg === '.')) {
    return false;
  }
  return true;
}

export const submissionSchema = z
  .object({
    study_id: z
      .string()
      .trim()
      .regex(/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/, 'Invalid study_id slug'),
    title: z.string().trim().min(3).max(160),
    model_a_id: z.string().trim().min(1).max(160),
    model_b_id: z.string().trim().min(1).max(160),
    report_url: z
      .string()
      .trim()
      .url()
      .max(512)
      .refine(isAllowedPublicReportUrl, {
        message:
          'report_url must be an HTTPS URL on https://github.com/... or https://huggingface.co/...',
      }),
    engine: z.enum(['continuous', 'statistical', 'auto']),
    max_msa_distance: z.number().finite().min(0).max(1),
    max_divergence_gap: z.number().finite().min(-1).max(1),
    submitter_handle: z
      .string()
      .trim()
      .regex(/^[A-Za-z0-9@._-]{1,64}$/, 'Invalid submitter_handle')
      .optional(),
    notes: z.string().trim().max(500).optional(),
  })
  .strict();

export type SubmissionPayload = z.infer<typeof submissionSchema>;

function parsePositiveInt(raw: string | undefined, fallback: number): number {
  if (!raw) return fallback;
  const n = Number.parseInt(raw, 10);
  return Number.isFinite(n) && n > 0 ? n : fallback;
}

/**
 * Fixed-window IP rate limiter backed by Upstash Redis REST API.
 * Uses a single fixed-window counter key per IP (`INCR`, plus `EXPIRE` on first hit)
 * so every write request consumes at most 1-2 Redis commands on Upstash Free tier.
 */
export async function upstashFixedWindowRateLimit(
  clientIp: string,
  env: Env,
): Promise<RateLimitResult> {
  const limit = parsePositiveInt(env.RATE_LIMIT_MAX_REQUESTS, 10);
  const windowSeconds = parsePositiveInt(env.RATE_LIMIT_WINDOW_SECONDS, 3600);

  const restUrl = env.UPSTASH_REDIS_REST_URL?.replace(/\/+$/, '');
  const restToken = env.UPSTASH_REDIS_REST_TOKEN;

  if (!restUrl || !restToken) {
    // Allow local dev / dry-run when Upstash credentials are not bound.
    return { allowed: true, count: 1, limit, retryAfterSeconds: 0 };
  }

  const nowSec = Math.floor(Date.now() / 1000);
  const windowId = Math.floor(nowSec / windowSeconds);
  const retryAfterSeconds = Math.max(1, (windowId + 1) * windowSeconds - nowSec);
  const sanitizedIp = clientIp.replace(/[^A-Za-z0-9:._-]/g, '_').slice(0, 64) || 'unknown';
  const key = `manifolddiff:rl:sub:${sanitizedIp}:${windowId}`;

  try {
    const response = await fetch(`${restUrl}/pipeline`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${restToken}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify([
        ['INCR', key],
        ['EXPIRE', key, windowSeconds, 'NX'],
      ]),
    });

    if (!response.ok) {
      // Fail-closed with 429-style backpressure if Upstash quota is exhausted.
      return {
        allowed: false,
        count: limit + 1,
        limit,
        retryAfterSeconds,
      };
    }

    const results = (await response.json()) as Array<{ result?: unknown; error?: string }>;
    const count = Number(results[0]?.result ?? limit + 1);
    if (!Number.isFinite(count) || count > limit) {
      return {
        allowed: false,
        count: Number.isFinite(count) ? count : limit + 1,
        limit,
        retryAfterSeconds,
      };
    }

    return {
      allowed: true,
      count,
      limit,
      retryAfterSeconds: 0,
    };
  } catch {
    // Fail-closed on transient Upstash network/parse errors so rate limiting is never bypassed.
    return {
      allowed: false,
      count: limit + 1,
      limit,
      retryAfterSeconds,
    };
  }
}

export function createApp(options?: { rateLimiter?: RateLimiterFn }): Hono<{ Bindings: Env }> {
  const rateLimiter = options?.rateLimiter ?? upstashFixedWindowRateLimit;
  const app = new Hono<{ Bindings: Env }>();

  app.use(
    '/api/*',
    cors({
      origin: '*',
      allowMethods: ['GET', 'POST', 'OPTIONS'],
      allowHeaders: ['Content-Type'],
      maxAge: 86400,
    }),
  );

  app.get('/api/v1/health', (c) => {
    return c.json({
      ok: true,
      service: 'manifolddiff-edge-submissions',
      schema_version: '1.0.0',
    });
  });

  app.post('/api/v1/submissions', async (c) => {
    const clientIp = c.req.header('CF-Connecting-IP')?.trim() || '127.0.0.1';

    let rl: RateLimitResult;
    try {
      rl = await rateLimiter(clientIp, c.env);
    } catch {
      const limit = parsePositiveInt(c.env?.RATE_LIMIT_MAX_REQUESTS, 10);
      const retryAfterSeconds = parsePositiveInt(c.env?.RATE_LIMIT_WINDOW_SECONDS, 3600);
      rl = { allowed: false, count: limit + 1, limit, retryAfterSeconds };
    }
    c.header('X-RateLimit-Limit', String(rl.limit));
    c.header('X-RateLimit-Remaining', String(Math.max(0, rl.limit - rl.count)));

    if (!rl.allowed) {
      c.header('Retry-After', String(rl.retryAfterSeconds));
      return c.json(
        {
          ok: false,
          error: 'rate_limit_exceeded',
          message:
            'Submission rate limit reached. All read-path Atlas features remain 100% available.',
          retry_after_seconds: rl.retryAfterSeconds,
        },
        429,
      );
    }

    const contentLengthHeader = c.req.header('Content-Length');
    if (contentLengthHeader !== undefined) {
      const declaredBytes = Number.parseInt(contentLengthHeader, 10);
      if (
        !Number.isFinite(declaredBytes) ||
        declaredBytes < 0 ||
        declaredBytes > MAX_SUBMISSION_BODY_BYTES
      ) {
        return c.json(
          {
            ok: false,
            error: 'payload_too_large',
            message: `Request body exceeds the ${MAX_SUBMISSION_BODY_BYTES}-byte limit.`,
          },
          413,
        );
      }
    }

    let rawText: string;
    try {
      const rawBuffer = await c.req.arrayBuffer();
      if (rawBuffer.byteLength > MAX_SUBMISSION_BODY_BYTES) {
        return c.json(
          {
            ok: false,
            error: 'payload_too_large',
            message: `Request body exceeds the ${MAX_SUBMISSION_BODY_BYTES}-byte limit.`,
          },
          413,
        );
      }
      rawText = new TextDecoder().decode(rawBuffer);
    } catch {
      return c.json(
        {
          ok: false,
          error: 'invalid_json',
          message: 'Request body must be valid JSON.',
        },
        400,
      );
    }

    let body: unknown;
    try {
      body = JSON.parse(rawText);
    } catch {
      return c.json(
        {
          ok: false,
          error: 'invalid_json',
          message: 'Request body must be valid JSON.',
        },
        400,
      );
    }

    const parsed = submissionSchema.safeParse(body);
    if (!parsed.success) {
      return c.json(
        {
          ok: false,
          error: 'validation_error',
          issues: parsed.error.issues.map((issue) => ({
            path: issue.path.join('.'),
            message: issue.message,
          })),
        },
        400,
      );
    }

    const data = parsed.data;
    const id = crypto.randomUUID();
    const createdAtUtc = new Date().toISOString();

    if (c.env?.DB) {
      try {
        await c.env.DB.prepare(
          `INSERT INTO submissions (
            id, study_id, title, model_a_id, model_b_id, report_url, engine,
            max_msa_distance, max_divergence_gap, submitter_handle, notes, status, created_at_utc
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)`,
        )
          .bind(
            id,
            data.study_id,
            data.title,
            data.model_a_id,
            data.model_b_id,
            data.report_url,
            data.engine,
            data.max_msa_distance,
            data.max_divergence_gap,
            data.submitter_handle ?? null,
            data.notes ?? null,
            createdAtUtc,
          )
          .run();
      } catch {
        return c.json(
          {
            ok: false,
            error: 'database_error',
            message: 'Submission storage is temporarily unavailable.',
          },
          503,
        );
      }
    }

    return c.json(
      {
        ok: true,
        id,
        status: 'pending',
        study_id: data.study_id,
        created_at_utc: createdAtUtc,
      },
      201,
    );
  });

  return app;
}

const app = createApp();
export default app;
