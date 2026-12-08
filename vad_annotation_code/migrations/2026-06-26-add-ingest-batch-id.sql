ALTER TABLE batch_items
    ADD COLUMN IF NOT EXISTS ingest_batch_id TEXT;

CREATE INDEX IF NOT EXISTS idx_batch_items_ingest_batch_id
    ON batch_items(ingest_batch_id)
    WHERE ingest_batch_id IS NOT NULL;
