# FinSight — Architecture, Status, and Rationale

A grounded question-answering system over SEC filings. Every number it states
can be traced back to the filing it came from, and that traceability is
measured on every change rather than asserted.

Last updated: 2026-08-30

---

## 1. The business problem

Financial analysts, investor-relations teams, and equity researchers spend a
large share of their time doing the same mechanical task: finding what a
company actually *said* in a filing, and what it actually *reported*, then
citing it. A 10-K runs to hundreds of pages. The answer to "what did management
attribute the margin change to" exists in exactly one paragraph of Item 7, and
finding that paragraph across twenty-five companies and eight fiscal years is
hours of work that produces no insight by itself.

A general-purpose LLM answers these questions instantly and is unusable for the
job, for one reason: **it cannot tell you where the number came from, and it
will invent one rather than admit it doesn't know.** In finance that is not a
minor flaw. A margin figure that is confidently wrong, or right but
unattributable, cannot go into a memo, a model, or a client note. The cost of a
wrong number is not a bad answer — it is a decision made on a fabrication, and
a compliance problem when someone asks for the source.

FinSight is built around that constraint rather than despite it:

| Requirement | How the system meets it |
|---|---|
| Every claim traceable to a filing | Structured answers carry per-claim source indices; a mechanical check verifies each asserted number appears in the chunk it cites |
| Never invent arithmetic | Reported financials come from tagged XBRL via SQL; the model is instructed and measured against computing figures itself |
| Admit ignorance | Questions the corpus cannot answer are declined, and "unanswerable" is a scored question family, not an edge case |
| Never give investment advice | Buy/sell/hold, price targets, and allocation requests are refused by a dedicated node before any answer is drafted |
| Prove it, repeatedly | A 20-question golden set runs on demand and writes a scorecard to the database, so "did that change help?" is a SQL query |

The last row is the one that separates this from a demo. Most RAG projects can
produce a good answer once. This one produces a **number for how often it is
right**, and that number moves when the system changes.

---

## 2. System architecture

```mermaid
flowchart TB
    subgraph ingest["Ingestion — SEC EDGAR"]
        E1[companies<br/>ticker → CIK]
        E2[filings<br/>10-K / 10-Q index]
        E3[documents<br/>Item sections]
        E4[facts<br/>tagged XBRL]
        E1 --> E2 --> E3
        E2 --> E4
    end

    subgraph store["Storage — Postgres 17 + pgvector"]
        S1[(filing_sections<br/>946 sections)]
        S2[(filing_chunks<br/>13,236 × 1024-dim<br/>HNSW cosine)]
        S3[(financial_facts<br/>44,727 XBRL facts)]
        S4[(annual_financials<br/>restatement-safe view)]
        S1 --> S2
        S3 --> S4
    end

    subgraph embed["Embedding"]
        B1[Titan Text<br/>Embeddings V2<br/>1024-dim, normalized]
    end

    subgraph graph["Answering — LangGraph multi-agent"]
        G1{{router}}
        G2[retrieve<br/>pgvector top-k]
        G3[calculate<br/>SQL, no model math]
        G4[writer<br/>cited JSON answer]
        G5{{compliance<br/>deterministic gate}}
        G6[refuse]
        G1 -->|narrative / out_of_scope| G2
        G1 -->|numeric| G3
        G1 -->|hybrid| G2
        G1 -->|advice| G6
        G2 --> G4
        G2 -.hybrid.-> G3
        G3 --> G4
        G4 --> G5
        G5 -->|issues, once| G4
        G5 -->|clean| OUT([Answer + citations])
        G6 --> OUT
    end

    subgraph eval["Evaluation"]
        V1[deterministic metrics<br/>grounding · citations<br/>recall · precision]
        V2[LLM-judge rubric<br/>4 dimensions, 1-5]
        V3[(eval_runs /<br/>eval_results)]
        V1 --> V3
        V2 --> V3
    end

    E3 --> S1
    E4 --> S3
    S2 -.embedded by.-> B1
    B1 --> G2
    S2 --> G2
    S4 --> G3
    OUT --> V1
    OUT --> V2
```

### The two-store split

The single most important design decision is that **narrative text and numeric
facts live in different stores and are reached by different means**.

- **Narrative** (`filing_sections` → `filing_chunks` + pgvector): what
  management *said*. Retrieved by vector similarity, because the useful unit is
  a paragraph whose wording you cannot predict.
- **Numbers** (`financial_facts` → `annual_financials`): what the company
  *reported*. Retrieved by SQL, because a margin is a computation over known
  columns and there is exactly one right answer.

The LLM never does arithmetic. When a question needs a margin, the calculation
node runs SQL and hands the result to the writer as evidence. This is why the
numeric grounding rate can be 100% rather than approximately right — the model
is quoting a computed figure, not producing one.

Two traps in raw SEC data made this necessary, both of which produce *wrong
numbers rather than errors* if ignored: a filing's `fy`/`fp` fields describe
the filing, not the fact (a FY2025 10-K tags its FY2024 comparative column with
`fy=2025`), and the same period is restated across filings. The
`annual_financials` view resolves both by joining on period boundaries and
picking a single authoritative restatement.

### Evidence is uniform

Facts pulled from SQL enter the writer's context as **numbered sources**,
formatted exactly like retrieved filing chunks. A `[S3]` citation therefore
means the same thing whether the evidence came from Item 7 prose or from the
XBRL view — and the grounding checker verifies both by the same mechanism,
without knowing which agent supplied them.

### The compliance gate is deterministic

The gate that inspects an answer before it is returned does not ask a model
whether the answer is good. It runs the same functions the eval harness runs:
do all `[S#]` markers resolve, and does every asserted number appear in the
chunk it cites. A model can be argued out of a verdict; a numeric comparison
cannot. If the gate finds problems, the writer gets one revision with the
specific failures named, then the answer ships or fails honestly.

---

## 3. Current status

### Corpus

| | |
|---|---|
| Companies | 25 large-cap US issuers |
| Filings | 248 (10-K, 10-Q) |
| Fiscal years | 2020–2027 |
| Extracted sections | 946 |
| Embedded chunks | 13,236 (1024-dim, HNSW cosine) |
| XBRL facts | 44,727 |

### Phase status

| Phase | Scope | Status |
|---|---|---|
| 0 | AWS/IAM, Postgres + pgvector, filing ingestion, structured financial tables | **Done** |
| 1 | RAG MVP: chunk, embed, single-agent grounded Q&A, eval loop | **Done** |
| 3 | LangGraph multi-agent: router, retrieval, calculation, compliance, writer | **Done** |
| 4 | Guardrails + full eval harness (numeric accuracy, LLM-judge, RAGAS-style) | **Done** |
| 2 | LoRA/QLoRA fine-tune on SageMaker, compare to baseline | Deferred by choice |
| 5 | Merge LoRA, optimize (vLLM/TensorRT-LLM), serve via Triton on SageMaker | Not started |
| 6 | Observability (Langfuse/Phoenix, CloudWatch), demo, writeup | Not started |

Phases 2 and 5 were deliberately deferred until 3 and 4 were complete. Phase 2's
deliverable is *a comparison against the Phase 1 baseline* — running it before
the eval harness could be trusted would have produced an uninterpretable result,
at the only phase that costs real GPU money.

### Measured results

Judged scorecard on the 20-question golden set, Claude Sonnet 5, both engines:

| Metric | Phase 1 single agent | Phase 3 graph |
|---|---|---|
| Questions scored | 20 | 20 |
| Questions missed | 4 | **0** |
| Numeric grounding | 100% (113/113) | **100% (122/122)** |
| Citation validity | 95.0% | **100%** |
| Refusal accuracy | 80.0% | **100%** |
| Mean context recall | 92.9% | **96.4%** |
| Mean context precision | 31.7% | **48.3%** |
| LLM-judge score (1-5) | 3.96 | **4.54** |
| Judge failure modes | unsupported_claim x5 | padding x2, misattributed x1, unsupported x1 |
| p50 latency | 20.2 s | **17.6 s** |
| Tokens | 340,806 in / 29,256 out | **270,769 in / 27,733 out** |
| Cost per run | $0.97 | **$0.82** |

**The graph wins on every quality metric, and costs 16% less.** The five harder
questions added in Phase 4 are what made the difference visible: on the
original fifteen both engines scored 100% across the board, and the comparison
could only speak to speed and cost.

Where the single agent lost:

- **Both cross-company questions scored 0.5 recall.** Asked to compare Apple
  and Microsoft, or Intel and AMD, one retrieve-then-answer pass returns the
  top-k chunks for the *question*, which skew toward whichever company the
  wording favours. It found one company's evidence and answered anyway. The
  graph passes both tickers to retrieval and gets both.
- **It declined two questions it had answered correctly in earlier runs**
  (`amzn-aws-commentary`, `ba-737-program`), and both were among the slowest in
  the run at 47 s and 395 s — hung requests whose retried attempts produced
  degraded answers.
- **The judge found five unsupported claims** against the graph's one. The
  deterministic compliance gate is doing exactly what it was built for:
  catching ungrounded claims before the answer ships, with one revision.

Context precision rose from 31.7% to 48.3% — the graph cites a much larger
share of what it retrieves, because numeric questions skip retrieval entirely
rather than pulling twelve chunks nobody reads.

### Model and cost posture

- **Answering:** Claude Sonnet 5. Measured against Opus 5 on the same set:
  identical citation validity and recall, 63% cheaper, 2.1× faster, with one
  ungrounded supporting figure inside an otherwise-correct refusal. Switching
  back for a final published scorecard is a one-line change.
- **Embeddings:** Titan Text Embeddings V2 on Bedrock, 1024-dim. The account's
  applied quota is **60 requests/minute against a 6,000 default and is marked
  non-adjustable**, which is why a full re-index takes hours. The token quota
  was not reduced — the system is request-rate limited, not token limited.
- **Judging:** same model as answering by default, overridable via
  `FINSIGHT_JUDGE_MODEL`. This is a biased instrument and is documented as such.

---

## 4. What remains

### Remaining Phase 4 work

- **Independent judge.** Grading Sonnet's output with Sonnet shares blind
  spots. Pointing `FINSIGHT_JUDGE_MODEL` at a different model — ideally a
  different provider entirely — makes the scores defensible.
- **Retrieval tuning.** `context_precision` is already reporting 8.3% on narrow
  questions: 1 of 12 retrieved chunks cited. `retrieval_top_k=12` is
  over-retrieving, and that is where the input-token bill goes.

### Phase 2 — fine-tuning

The fine-tuned Llama-3.1-8B **replaces the writer node**: the component that
turns sources into a cited, schema-conforming answer. That is what LoRA teaches
well — fixed output format, citation convention, domain register, refusal
boundary. It does not teach the reading comprehension behind a 100% grounding
rate, so the honest expected result is *below* the Sonnet baseline on quality
and far below on cost.

The framing that makes that a win: *retained X% of baseline grounding at Y% of
per-query cost, with no third-party API in the serving path.* Cost, latency,
data residency, and control are why anyone self-hosts an 8B model when a
frontier API exists.

The strongest training set is the system itself. Rather than fine-tuning on
public benchmarks alone, generate `(question, sources, grounded answer)` triples
from the existing 13,236 chunks, then filter them through the grounding checker
so **only verified-grounded examples become training data** — an on-domain,
correctly formatted, machine-validated distillation set.

### Phase 5 — serving

Merge the LoRA, optimise with vLLM or TensorRT-LLM, package for Triton, deploy
as a SageMaker real-time endpoint, load test. The eval harness measures the
served model through the same 20 questions, so the deployment is verified, not
assumed.

### Phase 6 — observability

Langfuse or Phoenix for trace-level visibility into the graph, CloudWatch for
endpoint latency and error rate, and a cost-per-query view. Real teams are
judged on $/query; the token accounting already recorded per eval run is the
seed of that dashboard.

### Known gaps

- **Successor CIKs.** SEC's ticker map points at the current entity. When a
  company reorganises into a new holding company, its filing history stays
  under the predecessor CIK and the corpus silently gets almost nothing — this
  happened to XOM, which has one filing where it should have twenty-seven. Any
  future reorganisation will do the same.
- **Numeric grounding is lexical.** It verifies that the digits a claim asserts
  appear in the chunk it cites, with a 0.2% tolerance and scale handling. It
  catches invention, which is the failure that matters, and will occasionally
  flag a correctly-derived figure phrased differently. It is a floor, not a
  ceiling.
- **`context_precision` is a stand-in.** True RAGAS context precision judges
  each retrieved chunk for relevance with a model; this counts what share was
  cited. Weaker, but free, so it runs on every question of every run.
- **Bank filings chunk poorly.** JPM and GS 10-Qs yield very few or very many
  sections depending on document structure, suggesting the Item parser handles
  their layout imperfectly.

---

## 5. Operational notes

Three failure modes were found by running the harness repeatedly, each of which
had been silently corrupting scorecards:

| Symptom | Cause | Fix |
|---|---|---|
| A run scored 13 questions instead of 15 | Transient `400 invalid request data`; the SDK does not retry 400s | Narrow retry on that exact message only |
| `JSONDecodeError: Expecting value: line 1 column 2` | Thinking tokens share the `max_tokens` budget; long reasoning left the JSON unclosed | Explicit `max_tokens` stop-reason check; budget raised to 16k |
| One question took 627 s against a 14 s median | SDK default 10-minute timeout expiring on a hung request, then retrying | `timeout=180, max_retries=3` |

A fourth was found in the judge itself: cited sources were truncated to 2,000
characters to save tokens, and the first judged answer came back at 2.75/5 for
an "unsupported claim" that sat at character 2,260 of the chunk it cited. **A
judge shown less evidence than the writer had does not grade conservatively; it
invents failures.** Sources now reach the judge whole.

---

## 6. Repository map

```
finsight/
  config.py            all environment-dependent settings
  cli.py               ingest · index · ask · financials · eval · scorecard · status
  ingest/              SEC EDGAR: companies, filings, documents, XBRL facts
  db/                  schema.sql (two stores + eval tables + canonical views)
  rag/
    chunker.py         section → overlapping chunks, Item heading prefixed
    embeddings.py      Titan V2 behind an Embedder protocol, self-pacing
    index.py           chunk + embed → pgvector, commits per filing
    retriever.py       vector search + source formatting
  agent/
    llm.py             Claude via Bedrock or first-party, one interface
    qa.py              Phase 1 single-agent baseline
    graph.py           Phase 3 LangGraph multi-agent
  evaluation/
    metrics.py         deterministic scoring, no model calls
    judge.py           LLM-judge rubric
    run_eval.py        golden set runner, writes scorecards to Postgres
eval_data/
  golden_questions.yaml   20 questions across four families
docs/
  ARCHITECTURE.md      this file
```

Both answering engines expose the same `ask()` signature and return the same
`Answer`, so a scorecard comparing them compares orchestration and nothing
else. That property is what makes every future phase measurable.
