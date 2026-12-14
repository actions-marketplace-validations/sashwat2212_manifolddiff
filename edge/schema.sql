-- ManifoldDiff Optional Community Benchmark Submission Registry (Cloudflare D1 SQLite)
-- Metadata-only registry pointing to public GitHub or Hugging Face ManifoldDiff reports.

CREATE TABLE IF NOT EXISTS submissions (
  id TEXT PRIMARY KEY NOT NULL,
  study_id TEXT NOT NULL,
  title TEXT NOT NULL,
  model_a_id TEXT NOT NULL,
  model_b_id TEXT NOT NULL,
  report_url TEXT NOT NULL,
  engine TEXT NOT NULL CHECK (engine IN ('continuous', 'statistical', 'auto')),
  max_msa_distance REAL NOT NULL CHECK (max_msa_distance >= 0.0 AND max_msa_distance <= 1.0),
  max_divergence_gap REAL NOT NULL CHECK (max_divergence_gap >= -1.0 AND max_divergence_gap <= 1.0),
  submitter_handle TEXT,
  notes TEXT,
  status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
  created_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_submissions_created_at ON submissions (created_at_utc DESC);
CREATE INDEX IF NOT EXISTS idx_submissions_study_id ON submissions (study_id);
