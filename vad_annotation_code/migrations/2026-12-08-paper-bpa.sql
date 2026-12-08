-- Keep offline estimates distinct from provisional online TrueSkill state.
ALTER TABLE batch_items ADD COLUMN IF NOT EXISTS offline_mu DOUBLE PRECISION;
ALTER TABLE batch_items ADD COLUMN IF NOT EXISTS offline_sigma DOUBLE PRECISION NOT NULL DEFAULT 1.333;
ALTER TABLE comparison_tasks ADD COLUMN IF NOT EXISTS routing_strategy VARCHAR(32);

ALTER TABLE batch_items ADD COLUMN IF NOT EXISTS ingest_batch_id TEXT;
CREATE INDEX IF NOT EXISTS idx_batch_items_ingest_batch_id ON batch_items(ingest_batch_id) WHERE ingest_batch_id IS NOT NULL;
ALTER TABLE annotator_dimension_stats ALTER COLUMN eta SET DEFAULT 0.5;
