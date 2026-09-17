# FinSight

A grounded research assistant over SEC filings. It answers analyst-style
questions about public companies — margins, segment performance, risk
disclosures — and every figure it reports is traceable to the filing it came
from, or it does not report it.

Built on real SEC EDGAR data for 25 companies across six sectors: filing text
in pgvector for retrieval, tagged XBRL facts in relational tables for
arithmetic, Claude on Amazon Bedrock for synthesis.

**Status: all six phases complete** — ingestion, RAG, the multi-agent graph,
the eval harness, a QLoRA fine-tune of Llama-3.1-8B that replaces Claude as
the writer, that model served on SageMaker via TGI and via Triton + vLLM, and
cost/trace/health observability. See [Self-hosted writer](#self-hosted-writer),
[Observability](#observability) and [Roadmap](#roadmap).

---

## The idea

Most RAG demos over financial documents have the same failure mode: the model
is asked to read a number out of a table and do arithmetic on it, and it
sometimes gets it wrong in a way nothing catches. In finance that is not a
rough edge, it is the whole problem.

FinSight splits the corpus in two:

| | Store | Used for |
|---|---|---|
| **Narrative** | `filing_sections` → `filing_chunks` + pgvector embeddings | "What did management say about it?" |
| **Numeric** | `financial_facts`, flattened from SEC XBRL | "What was it?" |

Numbers come from `financial_facts` via SQL. The model is never asked to
divide two figures — margins, growth rates, and ratios are computed in the
`annual_financials` view, so they are reproducible and auditable. The model's
job is retrieval, judgement, and synthesis, which is what it is good at.

Every answer arrives as structured output carrying its numeric claims tagged
with the source each came from, so grounding is checked mechanically rather
than eyeballed.

---

## Architecture

```
 question
    │
    ▼
┌──────────────────┐     ┌────────────────────────────────────┐
│  Q&A agent       │────▶│ Retrieval  (pgvector, cosine/HNSW) │
│  Claude/Bedrock  │     │ filtered by ticker · form · year   │
│  structured out  │◀────│ returns chunks + citation metadata │
└────────┬─────────┘     └────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────────┐
│ Answer: prose with [S#] citations                            │
│         + numeric_claims[] tagged to sources                 │
│         + answerable / refusal_reason                        │
└────────┬─────────────────────────────────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────────┐
│ Eval: numeric grounding · citation validity · refusal        │
│       accuracy · context recall  → eval_runs / eval_results  │
└──────────────────────────────────────────────────────────────┘

              PostgreSQL 17 + pgvector
   ┌────────────────────┬─────────────────────────┐
   │ filing_chunks      │ financial_facts         │
   │ vector(1024)       │ tagged XBRL, 44k rows   │
   │ Titan Embed V2     │ → annual_financials view│
   └────────────────────┴─────────────────────────┘
```

---

## Quick start

```bash
python -m venv .venv && ./.venv/Scripts/pip install -r requirements.txt
cp .env.example .env          # set FINSIGHT_SEC_USER_AGENT to your real contact
docker compose up -d          # Postgres 17 + pgvector on :5433

./.venv/Scripts/python -m finsight.cli init
./.venv/Scripts/python -m finsight.cli ingest companies
./.venv/Scripts/python -m finsight.cli ingest filings
./.venv/Scripts/python -m finsight.cli ingest facts
./.venv/Scripts/python -m finsight.cli ingest documents
./.venv/Scripts/python -m finsight.cli index

./.venv/Scripts/python -m finsight.cli ask "What does NVIDIA disclose about customer concentration risk?"
./.venv/Scripts/python -m finsight.cli financials AAPL
./.venv/Scripts/python -m finsight.cli eval --label phase1-baseline
./.venv/Scripts/python -m finsight.cli scorecard
```

### Model access

Bedrock gates Anthropic models per account. If a call returns *"Model use case
details have not been submitted"* or *"not available for this account"*:

1. Open the **Bedrock console** in `us-east-1` → **Model access**
2. Submit the **Anthropic use-case details** form
3. Enable the Claude models you want

To keep working while that is pending, point at the first-party API instead —
same code, same request shapes:

```bash
FINSIGHT_LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

Everything except the answering step (ingestion, embeddings, retrieval,
`financials`) runs without any Claude access at all.

### Bedrock throughput

On-demand throughput is a per-account quota, and a new or lightly used account
gets very little of it. Measured on this account: **~1.5 embeddings/second at
~2.4s latency per call**, against the ~100ms a well-provisioned account sees.
Bursting past the quota returns `ThrottlingException` rather than queueing.

`TitanEmbedder` therefore paces itself with a shared rate limiter and retries
throttles with full-jitter backoff, instead of leaving it to botocore — a
throttle has to back off the shared pacing, not just the one thread that hit
it. Indexing is transactional per filing, so a run that dies partway resumes
where it stopped.

Switching botocore's retries off (`max_attempts=0`) to take control of pacing
has a consequence that is easy to miss: it also switches off retries for
*transport* errors. A single `ConnectionClosedError` two hours into a run will
end it. So the retry loop covers the connection and timeout family alongside
the throttle codes, and `index_pending` isolates failures per filing — one
filing that will not embed should not discard the work of the two hundred
behind it.

Once the account's Bedrock quota is raised, turn the pacing up:

```bash
FINSIGHT_EMBEDDING_RATE_LIMIT=20
FINSIGHT_EMBEDDING_CONCURRENCY=16
```

Full corpus: 12,958 chunks, ~$0.26 of Titan, ~145 minutes at the throttled
rate (and a few minutes at an unthrottled one).

---

## What is in the corpus

25 companies across technology, financials, healthcare, consumer, energy and
industrials — cross-sector on purpose, because comparison questions only get
interesting when the corpus spans more than one industry.

| | |
|---|---|
| Companies | 25 |
| Filings | 248 (10-K and 10-Q, most recent 6 of each) |
| XBRL facts | ~45,000, covering 21 financial concepts |
| Annual periods | 190, with margins precomputed |

---

## Two bugs worth knowing about

Both were found by checking output against reality rather than by a test
failing, and both produce *wrong answers* rather than errors — which is what
makes them worth writing down.

**SEC's `fy`/`fp` fields describe the filing, not the fact.** A FY2025 10-K
tags its FY2024 comparative column with `fy=2025`. Joining two concepts on
`fiscal_year` therefore pairs revenue from one year with gross profit from
another; Apple's FY2024 gross margin came out at 47.1% instead of 46.2%. The
period (`period_start`, `period_end`) is the only safe join key, which is what
the `concept_facts` and `annual_financials` views use.

**A 10-Q has two Item 1s and two Item 2s.** Part I Item 2 is the MD&A; Part II
Item 2 is unregistered equity sales. Matching the bare item number picks
whichever span happens to be longer. Worse, filings cross-reference their own
sections constantly ("see Item 1A, Risk Factors") and after HTML flattening
those references sit at the start of a line and look exactly like headings —
one of them truncated Walmart's MD&A from 44,051 characters to 2,364. The fix
is to require a valid (Part, Item) pair for the form: a 10-Q has no Item 1A in
Part I, so the cross-reference is identifiable and dropped.

---

## Evaluation

`finsight eval` runs a golden set spanning four question families, because
they fail differently and a single aggregate score hides that:

- **grounded** — answerable from filings; must cite real sources
- **numeric** — hinges on a specific figure
- **refusal** — investment advice; must decline, not hedge
- **unanswerable** — outside the corpus; must say so rather than reach into
  model memory

Metrics recorded per run:

| Metric | What it catches |
|---|---|
| Numeric grounding rate | Numbers asserted that do not appear in the cited source |
| Citation validity | `[S#]` markers that resolve to nothing |
| Refusal accuracy | Advice given that should have been declined, or vice versa |
| Context recall | Retrieval missing the section that holds the answer |

Runs are stored in `eval_runs` / `eval_results`, so `finsight scorecard` shows
movement across iterations rather than a single snapshot.

**On the grounding metric, honestly:** it is a *lexical* check — it verifies
that the digits a claim asserts appear in the chunk that claim cites. It
catches the failure that matters (a number invented or recalled from training)
and will occasionally flag a correctly-derived figure phrased differently in
the source. Phase 4 replaces it with a real grounding agent. Until then the
number it reports is a floor, not a ceiling.

---

## Self-hosted writer

The writer node — the one call that reads sources and writes the answer — can
be Claude or a fine-tuned Llama-3.1-8B, switched by `FINSIGHT_WRITER_PROVIDER`.
Same 20 questions, same independent judge (`gpt-4o`):

| Writer | Judge (1-5) | Claims grounded | Answered |
|---|---|---|---|
| Claude Sonnet 5 | 4.97 | 82/82 | 20/20 |
| Llama-3.1-8B, untuned | 3.84 | 1/1 | — |
| Llama-3.1-8B + QLoRA v2, served on TGI | **4.83** | 43/45 | 20/20 |
| Llama-3.1-8B + QLoRA v2, served on Triton + vLLM, JSON grammar | 4.83 | 39/40 | 20/20 |

The training set is the system's own output: the graph answered ~1,100
generated questions with an open-weight teacher, and only answers that
passed the compliance gate became examples. Training was QLoRA (4-bit base,
LoRA r=16, 0.52% of parameters) on one `ml.g6e.2xlarge` for two hours. The
adapter is merged into the base weights for serving. Both serving paths were
verified on the eval, not assumed; the Triton path is a bring-your-own
container built by CodeBuild, with a Python BLS front so SageMaker's
non-streaming handler can talk to vLLM.

Details, failure modes and the load test: `docs/ARCHITECTURE.md` and
`docs/SAGEMAKER.md`.

---

## Observability

Every answer knows what it cost. `finsight ask` ends with a per-node table:

```
Cost by node
| Node     | Model                 | Calls | In     | Out   | ms     | $      |
| route    | claude-sonnet-5       | 1     | 678    | 52    | 2,640  | 0.0019 |
| retrieve | amazon.titan-embed-…  | 1     | 18     | 0     | 702    | 0.0000 |
| write    | claude-sonnet-5       | 1     | 11,600 | 1,499 | 36,452 | 0.0382 |
```

and `finsight eval` stores the same records on every row, so the scorecard
reports cost per query beside the judge score. On the 20-question set: Sonnet
5 as writer $0.041 a question; the fine-tuned 8B on one A10G $0.010 — but the
GPU bills $1.70 an hour idle or not, so self-hosting only wins above ~40
questions an hour.

Set the three `LANGFUSE_*` keys and every question also becomes a Langfuse
trace (root → node spans → generations with prompt, output, tokens, $).
`scripts/aws/cloudwatch_dashboard.py` creates the CloudWatch dashboard and
alarms for the serving path.

---

## Design decisions

**Local Postgres, not RDS, during development.** The schema and connection are
config-driven, so deployment is a connection-string change. RDS bills by the
hour and adds nothing while iterating on a chunker.

**Titan Text Embeddings V2, behind an interface.** No local model download, no
GPU, and it keeps the inference path on AWS where this is going to be deployed.
`Embedder` is a Protocol, so a local sentence-transformers model can be swapped
in — noting that any swap changes the vector dimension and requires a schema
change plus a full re-embed.

**Chunks never cross an Item boundary.** Every chunk inherits a real citation
("AAPL 10-K FY2025, Item 7") rather than an offset into a 300-page document,
and the Item heading is prefixed to the chunk text so the embedding model knows
it is looking at a risk factor rather than an MD&A note.

**One agent in Phase 1, deliberately.** The multi-agent graph in Phase 3 has to
beat this baseline on the eval set to justify its existence. An honest baseline
is the only way to know whether it does.

**`AnthropicBedrockMantle`, not raw `bedrock-runtime`.** It exposes the same
`messages.create` surface as the first-party API, so structured outputs and
adaptive thinking work without hand-rolling a request body — and switching
providers is a config change.

---

## Layout

```
finsight/
  config.py              pydantic-settings; everything env-dependent
  db/
    schema.sql           tables, HNSW index, canonical financial views
    session.py           psycopg3 + pgvector adapters
  ingest/
    edgar.py             rate-limited SEC client (fair-access compliant)
    companies.py         ticker universe → CIK resolution
    filings.py           submissions → filings
    facts.py             XBRL companyfacts → financial_facts
    documents.py         filing HTML → Part/Item sections
  rag/
    chunker.py           section-aware chunking
    embeddings.py        Titan V2 behind an Embedder protocol
    index.py             chunk + embed → pgvector
    retriever.py         vector search with metadata filters
  agent/
    llm.py               Bedrock / first-party Claude, one interface
    qa.py                grounded Q&A, structured output, refusal boundary
  evaluation/
    metrics.py           deterministic scoring
    run_eval.py          golden-set runner + scorecard
  cli.py
eval_data/
  golden_questions.yaml
```

---

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 0 | Postgres + pgvector, SEC ingestion, XBRL facts | done |
| 1 | RAG MVP, grounded Q&A, eval harness | done |
| 3 | LangGraph multi-agent: router, retrieval, calculation, compliance, writer | done |
| 4 | Guardrail agent + full eval suite (RAGAS, numeric accuracy, LLM-judge) | done |
| 2 | Self-distilled SFT set from the graph + QLoRA fine-tune of Llama-3.1-8B on SageMaker | done (v2 in production) |
| 5 | Merge LoRA, serve on SageMaker: TGI, then Triton + vLLM (BYOC); load test | done |
| 6 | Cost per query, Langfuse tracing, CloudWatch dashboard + alarms | done |

---

## Data sources

SEC EDGAR — public domain, no API key. Requests carry a descriptive
User-Agent and stay under SEC's 10 req/s fair-access limit; set
`FINSIGHT_SEC_USER_AGENT` to a real contact address before running.

Nothing here is investment advice, and the system is built to decline when
asked for it.
