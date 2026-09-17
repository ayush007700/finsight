-- FinSight schema.
--
-- Two stores side by side, deliberately:
--   * narrative text  -> filing_sections / filing_chunks (+ pgvector embeddings) for RAG
--   * numeric facts   -> financial_facts, tagged XBRL straight from SEC companyfacts
--
-- The calculation agent queries financial_facts with SQL. The LLM never does the
-- arithmetic, so a margin or a growth rate is reproducible and auditable.

CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------- companies

CREATE TABLE IF NOT EXISTS companies (
    cik             INTEGER PRIMARY KEY,          -- SEC Central Index Key, unpadded
    ticker          TEXT NOT NULL,
    name            TEXT NOT NULL,
    sic             TEXT,
    sic_description TEXT,
    fiscal_year_end TEXT,                         -- "MMDD"
    added_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS companies_ticker_idx ON companies (ticker);

-- ------------------------------------------------------------------ filings

CREATE TABLE IF NOT EXISTS filings (
    id               BIGSERIAL PRIMARY KEY,
    cik              INTEGER NOT NULL REFERENCES companies (cik) ON DELETE CASCADE,
    accession_no     TEXT NOT NULL,               -- "0000320193-24-000123"
    form             TEXT NOT NULL,               -- 10-K, 10-Q, 8-K
    filing_date      DATE NOT NULL,
    period_of_report DATE,
    fiscal_year      INTEGER,
    fiscal_period    TEXT,                        -- FY, Q1, Q2, Q3
    primary_doc      TEXT,                        -- filename within the accession folder
    primary_doc_url  TEXT,
    ingested_at      TIMESTAMPTZ,                 -- NULL until the document text is pulled
    UNIQUE (accession_no)
);

CREATE INDEX IF NOT EXISTS filings_cik_form_idx  ON filings (cik, form, period_of_report DESC);
CREATE INDEX IF NOT EXISTS filings_period_idx    ON filings (fiscal_year, fiscal_period);

-- --------------------------------------------------------- narrative sections

-- One row per Item (e.g. "Item 7. Management's Discussion and Analysis").
-- Keeping sections separate from chunks means retrieval can cite a real
-- location in the filing, not just "somewhere in the 10-K".
CREATE TABLE IF NOT EXISTS filing_sections (
    id          BIGSERIAL PRIMARY KEY,
    filing_id   BIGINT NOT NULL REFERENCES filings (id) ON DELETE CASCADE,
    item        TEXT NOT NULL,                    -- "Item 7"
    title       TEXT NOT NULL,                    -- "Management's Discussion and Analysis..."
    seq         INTEGER NOT NULL,                 -- order within the filing
    char_count  INTEGER NOT NULL,
    text        TEXT NOT NULL,
    UNIQUE (filing_id, item)
);

CREATE INDEX IF NOT EXISTS filing_sections_filing_idx ON filing_sections (filing_id, seq);

-- ------------------------------------------------------------------- chunks

-- Titan Text Embeddings V2 emits 1024 dimensions. Changing embedding model
-- means changing this dimension and re-embedding everything -- see
-- finsight/rag/embeddings.py, which asserts the configured model matches.
CREATE TABLE IF NOT EXISTS filing_chunks (
    id          BIGSERIAL PRIMARY KEY,
    filing_id   BIGINT NOT NULL REFERENCES filings (id) ON DELETE CASCADE,
    section_id  BIGINT REFERENCES filing_sections (id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text        TEXT NOT NULL,
    n_chars     INTEGER NOT NULL,
    embedding   vector(1024),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (filing_id, chunk_index)
);

-- HNSW over cosine distance. Built after the first bulk load (see `finsight index`),
-- because building it on an empty table then inserting is slower than the reverse.
CREATE INDEX IF NOT EXISTS filing_chunks_embedding_idx
    ON filing_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS filing_chunks_filing_idx ON filing_chunks (filing_id);

-- ----------------------------------------------------------- financial facts

-- Flattened from https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json
-- Every row is a single tagged value for a single period, traceable to the
-- accession it was reported in.
CREATE TABLE IF NOT EXISTS financial_facts (
    id            BIGSERIAL PRIMARY KEY,
    cik           INTEGER NOT NULL REFERENCES companies (cik) ON DELETE CASCADE,
    taxonomy      TEXT NOT NULL,                  -- us-gaap, dei, ifrs-full
    tag           TEXT NOT NULL,                  -- RevenueFromContractWithCustomerExcludingAssessedTax
    label         TEXT,
    unit          TEXT NOT NULL,                  -- USD, shares, USD/shares
    value         NUMERIC NOT NULL,
    period_start  DATE,                           -- NULL for instantaneous (balance sheet) facts
    period_end    DATE NOT NULL,
    fiscal_year   INTEGER,
    fiscal_period TEXT,                           -- FY, Q1, Q2, Q3
    form          TEXT,
    filed_date    DATE,
    accession_no  TEXT,
    frame         TEXT,                           -- SEC's canonical period key, when present
    -- A tag/period/unit can be restated in a later filing; the accession keeps
    -- both rows and lets a query prefer the most recently filed value.
    UNIQUE (cik, taxonomy, tag, unit, period_start, period_end, accession_no)
);

CREATE INDEX IF NOT EXISTS financial_facts_lookup_idx
    ON financial_facts (cik, tag, fiscal_year, fiscal_period);
CREATE INDEX IF NOT EXISTS financial_facts_period_idx
    ON financial_facts (cik, period_end DESC);

-- ------------------------------------------------------------- eval results

-- Every eval run is kept so the scorecard can show movement across iterations
-- ("grounded-answer rate 61% -> 89%") rather than a single snapshot.
CREATE TABLE IF NOT EXISTS eval_runs (
    id          BIGSERIAL PRIMARY KEY,
    run_label   TEXT NOT NULL,
    started_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    config      JSONB NOT NULL,
    summary     JSONB
);

CREATE TABLE IF NOT EXISTS eval_results (
    id           BIGSERIAL PRIMARY KEY,
    run_id       BIGINT NOT NULL REFERENCES eval_runs (id) ON DELETE CASCADE,
    question_id  TEXT NOT NULL,
    question     TEXT NOT NULL,
    answer       TEXT,
    scores       JSONB NOT NULL,
    latency_ms   INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER
);

CREATE INDEX IF NOT EXISTS eval_results_run_idx ON eval_results (run_id);

-- Phase 6: dollars per answer and the per-node call records behind them
-- (finsight/observability). Added after the table existed, hence ALTER.
ALTER TABLE eval_results ADD COLUMN IF NOT EXISTS cost_usd NUMERIC(12, 6);
ALTER TABLE eval_results ADD COLUMN IF NOT EXISTS calls JSONB;

-- ============================================================================
-- Canonical financial views
-- ============================================================================
--
-- Two traps in raw companyfacts data, both of which silently produce wrong
-- numbers rather than errors:
--
--   1. `fy` / `fp` describe the FILING, not the fact. A FY2025 10-K tags its
--      FY2024 comparative column with fy=2025. Joining two concepts on
--      fiscal_year therefore pairs figures from different years. The period
--      itself (period_start, period_end) is the only safe join key.
--
--   2. The same period is restated across filings. Without picking one, a
--      concept has several candidate values per period.
--
-- These views resolve both, and everything downstream should read from them
-- rather than from financial_facts directly.

-- Maps the many synonymous XBRL tags onto a stable concept name.
-- Seeded from finsight/ingest/facts.py TRACKED_TAGS by `finsight init`.
CREATE TABLE IF NOT EXISTS concept_tags (
    concept  TEXT NOT NULL,
    tag      TEXT NOT NULL,
    priority INTEGER NOT NULL,      -- lower wins when a company tags both
    PRIMARY KEY (concept, tag)
);

-- One row per (company, tag, period): the most recently filed value, so a
-- restatement supersedes the original rather than competing with it.
CREATE OR REPLACE VIEW fact_latest AS
SELECT DISTINCT ON (cik, tag, unit, period_start, period_end)
    cik, taxonomy, tag, unit, value,
    period_start, period_end, form, filed_date, accession_no
FROM financial_facts
ORDER BY cik, tag, unit, period_start, period_end, filed_date DESC;

-- Concept-level facts: synonymous tags collapsed, one value per concept and
-- period, with the fiscal year derived from the period itself.
CREATE OR REPLACE VIEW concept_facts AS
SELECT DISTINCT ON (f.cik, ct.concept, f.period_start, f.period_end)
    f.cik,
    ct.concept,
    f.tag,
    f.unit,
    f.value,
    f.period_start,
    f.period_end,
    -- Fiscal year of the PERIOD. Fiscal years are named for the calendar year
    -- they end in, which holds for every company in the universe.
    EXTRACT(YEAR FROM f.period_end)::int AS fiscal_year,
    CASE
        WHEN f.period_start IS NULL THEN 'instant'
        WHEN (f.period_end - f.period_start) BETWEEN 300 AND 400 THEN 'FY'
        WHEN (f.period_end - f.period_start) BETWEEN 60 AND 120  THEN 'Q'
        ELSE 'other'
    END AS period_type,
    f.form,
    f.filed_date,
    f.accession_no
FROM fact_latest f
JOIN concept_tags ct ON ct.tag = f.tag
ORDER BY f.cik, ct.concept, f.period_start, f.period_end, ct.priority, f.filed_date DESC;

-- Annual income-statement view, pivoted, with the ratios an analyst asks for
-- already computed in SQL. The calculation agent reads this; the LLM is never
-- asked to divide two numbers.
CREATE OR REPLACE VIEW annual_financials AS
SELECT
    c.ticker,
    c.name AS company,
    cf.cik,
    cf.fiscal_year,
    cf.period_start,
    cf.period_end,
    MAX(cf.value) FILTER (WHERE cf.concept = 'revenue')            AS revenue,
    MAX(cf.value) FILTER (WHERE cf.concept = 'cost_of_revenue')    AS cost_of_revenue,
    MAX(cf.value) FILTER (WHERE cf.concept = 'gross_profit')       AS gross_profit,
    MAX(cf.value) FILTER (WHERE cf.concept = 'operating_income')   AS operating_income,
    MAX(cf.value) FILTER (WHERE cf.concept = 'net_income')         AS net_income,
    MAX(cf.value) FILTER (WHERE cf.concept = 'rnd_expense')        AS rnd_expense,
    MAX(cf.value) FILTER (WHERE cf.concept = 'sga_expense')        AS sga_expense,
    MAX(cf.value) FILTER (WHERE cf.concept = 'operating_cash_flow') AS operating_cash_flow,
    MAX(cf.value) FILTER (WHERE cf.concept = 'capex')              AS capex,
    MAX(cf.value) FILTER (WHERE cf.concept = 'eps_diluted')        AS eps_diluted,
    ROUND(100.0 * MAX(cf.value) FILTER (WHERE cf.concept = 'gross_profit')
          / NULLIF(MAX(cf.value) FILTER (WHERE cf.concept = 'revenue'), 0), 2)
        AS gross_margin_pct,
    ROUND(100.0 * MAX(cf.value) FILTER (WHERE cf.concept = 'operating_income')
          / NULLIF(MAX(cf.value) FILTER (WHERE cf.concept = 'revenue'), 0), 2)
        AS operating_margin_pct,
    ROUND(100.0 * MAX(cf.value) FILTER (WHERE cf.concept = 'net_income')
          / NULLIF(MAX(cf.value) FILTER (WHERE cf.concept = 'revenue'), 0), 2)
        AS net_margin_pct,
    MIN(cf.accession_no) AS source_accession
FROM concept_facts cf
JOIN companies c ON c.cik = cf.cik
WHERE cf.period_type = 'FY' AND cf.unit = 'USD'
GROUP BY c.ticker, c.name, cf.cik, cf.fiscal_year, cf.period_start, cf.period_end
HAVING MAX(cf.value) FILTER (WHERE cf.concept = 'revenue') IS NOT NULL;
