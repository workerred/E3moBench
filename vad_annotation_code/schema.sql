
CREATE TABLE IF NOT EXISTS annotators (
    id SERIAL PRIMARY KEY,
    annotator_id VARCHAR(128) NOT NULL UNIQUE,
    total_annotations INTEGER NOT NULL DEFAULT 0,
    completed_tasks INTEGER NOT NULL DEFAULT 0,
    trust_weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    status VARCHAR(32) NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'banned', 'suspended')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS batch_items (
    id SERIAL PRIMARY KEY,
    video_filename VARCHAR(255) NOT NULL,
    pool_type VARCHAR(32) NOT NULL
        CHECK (pool_type IN ('evoked', 'expressed')),
    dimension VARCHAR(32) NOT NULL
        CHECK (dimension IN ('valence', 'arousal', 'dominance')),
    reference_score DOUBLE PRECISION NULL,
    prior_mu DOUBLE PRECISION NOT NULL DEFAULT 5.0,
    is_golden BOOLEAN NOT NULL DEFAULT FALSE,
    golden_score DOUBLE PRECISION NULL,
    mu DOUBLE PRECISION NOT NULL DEFAULT 5.0,
    sigma DOUBLE PRECISION NOT NULL DEFAULT 1.333,
    comparison_count INTEGER NOT NULL DEFAULT 0,
    unique_opponent_count INTEGER NOT NULL DEFAULT 0,
    is_converged BOOLEAN NOT NULL DEFAULT FALSE,
    is_budget_ready BOOLEAN NOT NULL DEFAULT FALSE,
    is_full_ready BOOLEAN NOT NULL DEFAULT FALSE,
    is_stalled BOOLEAN NOT NULL DEFAULT FALSE,
    lock_owner_task_id INTEGER NULL,
    lock_expires_at TIMESTAMPTZ NULL,
    last_compared_at TIMESTAMPTZ NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'completed', 'locked')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (pool_type, dimension, video_filename)
);

CREATE TABLE IF NOT EXISTS comparison_tasks (
    id SERIAL PRIMARY KEY,
    pool_type VARCHAR(32) NOT NULL
        CHECK (pool_type IN ('evoked', 'expressed')),
    dimension VARCHAR(32) NOT NULL
        CHECK (dimension IN ('valence', 'arousal', 'dominance')),
    annotator_id INTEGER NOT NULL REFERENCES annotators(id) ON DELETE CASCADE,
    video1 VARCHAR(255) NOT NULL,
    video2 VARCHAR(255) NOT NULL,
    status VARCHAR(32) NOT NULL
        CHECK (status IN ('pending', 'submitted', 'expired')),
    is_burn_in BOOLEAN NOT NULL DEFAULT FALSE,
    assigned_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    lock_expires_at TIMESTAMPTZ NOT NULL,
    submitted_at TIMESTAMPTZ NULL,
    client_session_id VARCHAR(255) NULL
);

CREATE TABLE IF NOT EXISTS comparison_results (
    id SERIAL PRIMARY KEY,
    task_id INTEGER NOT NULL REFERENCES comparison_tasks(id) ON DELETE CASCADE,
    pool_type VARCHAR(32) NOT NULL
        CHECK (pool_type IN ('evoked', 'expressed')),
    dimension VARCHAR(32) NOT NULL
        CHECK (dimension IN ('valence', 'arousal', 'dominance')),
    annotator_id INTEGER NOT NULL REFERENCES annotators(id) ON DELETE CASCADE,
    video1 VARCHAR(255) NOT NULL,
    video2 VARCHAR(255) NOT NULL,
    result VARCHAR(32) NOT NULL
        CHECK (result IN ('video1_greater', 'draw', 'video2_greater')),
    is_burn_in BOOLEAN NOT NULL DEFAULT FALSE,
    response_time_ms INTEGER NULL,
    weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    video1_mu_before DOUBLE PRECISION NOT NULL,
    video1_sigma_before DOUBLE PRECISION NOT NULL,
    video2_mu_before DOUBLE PRECISION NOT NULL,
    video2_sigma_before DOUBLE PRECISION NOT NULL,
    video1_mu_after DOUBLE PRECISION NOT NULL,
    video1_sigma_after DOUBLE PRECISION NOT NULL,
    video2_mu_after DOUBLE PRECISION NOT NULL,
    video2_sigma_after DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS triad_exceptions (
    id SERIAL PRIMARY KEY,
    video_a_id INTEGER NOT NULL REFERENCES batch_items(id) ON DELETE CASCADE,
    video_b_id INTEGER NOT NULL REFERENCES batch_items(id) ON DELETE CASCADE,
    video_c_id INTEGER NOT NULL REFERENCES batch_items(id) ON DELETE CASCADE,
    status VARCHAR(32) NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'resolved', 'ignored')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (video_a_id, video_b_id, video_c_id)
);

CREATE TABLE IF NOT EXISTS mle_snapshots (
    id SERIAL PRIMARY KEY,
    pool_type VARCHAR(32) NOT NULL
        CHECK (pool_type IN ('evoked', 'expressed')),
    dimension VARCHAR(32) NOT NULL
        CHECK (dimension IN ('valence', 'arousal', 'dominance')),
    snapshot_data JSONB NOT NULL,
    metadata JSONB DEFAULT '{}',
    delta_mu DOUBLE PRECISION,
    roi DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);


CREATE INDEX IF NOT EXISTS idx_batch_items_pool_dim
    ON batch_items(pool_type, dimension);

CREATE INDEX IF NOT EXISTS idx_batch_items_available_candidates
    ON batch_items(
        pool_type,
        dimension,
        is_converged,
        lock_expires_at,
        sigma DESC,
        comparison_count ASC,
        video_filename ASC
    );

CREATE INDEX IF NOT EXISTS idx_batch_items_golden
    ON batch_items(pool_type, dimension, is_golden, golden_score);

CREATE INDEX IF NOT EXISTS idx_batch_items_pool_type
    ON batch_items(pool_type, dimension, is_golden);

CREATE INDEX IF NOT EXISTS idx_comparison_tasks_pool_dim
    ON comparison_tasks(pool_type, dimension);

CREATE INDEX IF NOT EXISTS idx_comparison_tasks_pending_expiry
    ON comparison_tasks(pool_type, dimension, status, lock_expires_at);

CREATE INDEX IF NOT EXISTS idx_comparison_tasks_annotator_pending
    ON comparison_tasks(pool_type, dimension, annotator_id, status, assigned_at DESC);

CREATE UNIQUE INDEX IF NOT EXISTS uq_comparison_tasks_pending_per_annotator
    ON comparison_tasks(pool_type, dimension, annotator_id)
    WHERE status = 'pending';

CREATE INDEX IF NOT EXISTS idx_comparison_results_pool_dim
    ON comparison_results(pool_type, dimension);

CREATE INDEX IF NOT EXISTS idx_comparison_results_pool_dim_created
    ON comparison_results(pool_type, dimension, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_comparison_results_is_burn_in
    ON comparison_results(pool_type, dimension, is_burn_in);

CREATE INDEX IF NOT EXISTS idx_mle_snapshots_pool_dim
    ON mle_snapshots(pool_type, dimension, created_at DESC);

CREATE TABLE IF NOT EXISTS annotator_dimension_stats (
    annotator_id INTEGER NOT NULL REFERENCES annotators(id) ON DELETE CASCADE,
    pool_type VARCHAR(32) NOT NULL CHECK (pool_type IN ('evoked', 'expressed')),
    dimension VARCHAR(32) NOT NULL CHECK (dimension IN ('valence', 'arousal', 'dominance')),
    eta DOUBLE PRECISION NOT NULL DEFAULT 0.8,
    effective_weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    last_nightly_at TIMESTAMPTZ NULL,
    PRIMARY KEY (annotator_id, pool_type, dimension)
);

CREATE TABLE IF NOT EXISTS dimension_run_state (
    pool_type VARCHAR(32) NOT NULL CHECK (pool_type IN ('evoked', 'expressed')),
    dimension VARCHAR(32) NOT NULL CHECK (dimension IN ('valence', 'arousal', 'dominance')),
    budget_complete BOOLEAN NOT NULL DEFAULT FALSE,
    full_complete BOOLEAN NOT NULL DEFAULT FALSE,
    stalled_tail_count INTEGER NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (pool_type, dimension)
);

-- Keep offline estimates distinct from provisional online TrueSkill state.
ALTER TABLE batch_items ADD COLUMN IF NOT EXISTS offline_mu DOUBLE PRECISION;
ALTER TABLE batch_items ADD COLUMN IF NOT EXISTS offline_sigma DOUBLE PRECISION NOT NULL DEFAULT 1.333;
ALTER TABLE comparison_tasks ADD COLUMN IF NOT EXISTS routing_strategy VARCHAR(32);

ALTER TABLE batch_items ADD COLUMN IF NOT EXISTS ingest_batch_id TEXT;
CREATE INDEX IF NOT EXISTS idx_batch_items_ingest_batch_id ON batch_items(ingest_batch_id) WHERE ingest_batch_id IS NOT NULL;
ALTER TABLE annotator_dimension_stats ALTER COLUMN eta SET DEFAULT 0.5;
