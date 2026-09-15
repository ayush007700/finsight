# Project blueprint: enterprise LLM platform (fine-tuning + RAG + agents + deployment)

## Why this project, framed for the job search

The combination you listed — PyTorch fine-tuning of an open model, LangChain/LangGraph agents, RAG on a real vector-enabled Postgres, deployment to SageMaker/Bedrock, and evaluation/monitoring/guardrails — is not a random tech checklist. It is, almost verbatim, the job description for "Applied AI Engineer," "LLM Engineer," or "GenAI/MLOps Engineer" postings right now. Most candidates show up with one piece (a fine-tuning notebook, or a RAG chatbot demo) but not the whole pipeline stitched together and actually deployed. A working end-to-end system, even a modest one, out-competes a more "impressive" model that only exists in a notebook.

## Domain recommendation: Finance, with Life Sciences as a documented alternative

You asked me to pick — here's the reasoning, so you can override it if something else feels closer to what you actually want to do for years, not just what's fastest to a job.

**Primary recommendation: Finance.** SEC EDGAR gives you a huge, free, perfectly-licensed corpus (10-Ks, 10-Qs, 8-Ks, earnings call transcripts) with no PII or compliance landmines for a portfolio project. It also naturally motivates every piece of your stack instead of forcing it in: a compliance/guardrail agent is *obviously* needed when the system could hallucinate a revenue figure, so building one reads as good judgment, not resume-padding. Agentic AI in finance (research assistants, compliance QA, earnings analysis) is also one of the hottest current enterprise GenAI spending categories, which matters for the "earliest job" goal.

**Documented alternative: Life sciences / biomedical literature.** Pharma is spending heavily on GenAI too, and it's a genuinely strong choice if it's the domain you'd rather live in long-term. The tradeoff: public biomedical QA datasets (BioASQ, PubMedQA) and PubMed access are a bit more friction than SEC EDGAR, and true drug-discovery tasks (molecule generation, ADMET prediction) pull toward graph neural nets rather than your LLM-centric stack. A "clinical trial matching / biomedical literature RAG assistant" keeps you in the LLM stack you asked for; full "drug discovery AI" does not. Section 7 below sketches this version in parallel so you can switch without re-planning everything.

Everything below assumes finance. Swap the data sources per Section 7 if you go the other way — the architecture doesn't change.

## 1. The project: "FinSight" — a multi-agent financial research & compliance assistant

A system that answers research-analyst-style questions ("How did Company X's gross margin trend over the last 4 quarters, and what did management say about it?") by combining retrieval over real filings, a small fine-tuned model specialized for financial extraction, and a general-purpose frontier model (via Bedrock) for harder reasoning — with every numeric claim traceable to a cited source and blocked if it isn't.

### Architecture

```
                         ┌─────────────────────┐
   user question ──────▶ │  Orchestrator/Router │
                         │      (LangGraph)     │
                         └─────────┬────────────┘
                                   │
       ┌───────────────┬──────────┼──────────────┬──────────────────┐
       ▼               ▼          ▼               ▼                  ▼
 ┌───────────┐  ┌─────────────┐ ┌──────────────┐ ┌────────────────┐ ┌─────────────┐
 │  Filing    │  │  Financial  │ │  Compliance/  │ │   Report-      │ │  (optional)  │
 │  Retrieval │  │  Calc Agent │ │  Guardrail    │ │   Writer       │ │  Market-Data │
 │  / RAG     │  │  (pandas +  │ │  Agent        │ │   Agent        │ │  Agent       │
 │  Agent     │  │  Postgres,  │ │  (grounding   │ │   (synthesis + │ │  (yfinance/  │
 │            │  │  NOT LLM    │ │  check vs.    │ │   citations)   │ │  Alpha       │
 │            │  │  math)      │ │  sources)     │ │                │ │  Vantage)    │
 └─────┬──────┘  └──────┬──────┘ └──────┬────────┘ └────────┬───────┘ └──────┬──────┘
       │                │               │                    │                │
       ▼                ▼               │                    │                │
 ┌───────────────────────────┐          │                    │                │
 │  Postgres (RDS/Aurora)    │          │                    │                │
 │  + pgvector: filing       │◀─────────┴────────────────────┴────────────────┘
 │  chunk embeddings         │
 │  + structured tables:     │
 │  financial line items,    │
 │  ratios, filing metadata  │
 └────────────────────────────┘
```

Two models, deliberately, not one — this is worth being able to explain clearly in an interview:
- **Your fine-tuned Llama** (small, e.g. 8B with LoRA) handles the narrow, high-volume task it was tuned for: structured extraction from filing text, financial-QA-style numeric lookups. Cheap, fast, specialized.
- **A frontier model via Bedrock** (Claude) handles the harder open-ended reasoning: synthesizing the final answer, routing, and compliance judgment calls. You're not trying to out-reason Claude with an 8B fine-tune — you're using the fine-tune where specialization beats general capability, and Bedrock where it doesn't. That tradeoff *is* the enterprise pattern.

### Guardrails (the part that makes this "enterprise" and not just "chatbot")

- **No un-cited numeric claims.** The Compliance/Guardrail Agent checks every number in the draft answer against the retrieved source chunks before the answer is allowed out. This is a real, gradable guardrail — not a vague "be safe" instruction.
- **Investment-advice disclaimer / refusal boundary.** Real financial assistants cannot give personalized investment advice. Bake in an explicit refusal pattern and test it in your eval suite — it's a natural, realistic guardrail story for an interview.
- **PII/prompt-injection defenses** on anything that ingests external text (earnings call transcripts, news).
- Implement with **Bedrock Guardrails** (managed, fast to wire up) or **Guardrails AI / NeMo Guardrails** (open-source, more control, better learning value if you want to understand the mechanics rather than just configure a managed service). Doing both — managed for production, open-source to show you understand what's under the hood — is a strong portfolio move if you have the time.

### Evaluation

- **RAGAS** for the RAG layer: faithfulness, answer relevancy, context precision/recall.
- **Exact-match/tolerance scoring** for the calculation agent against a hand-built ground-truth set (e.g., "gross margin Q3 2024 = 42.3%, tolerance ±0.5pp").
- **LLM-as-judge** (Bedrock/Claude scoring against a rubric) for the open-ended synthesis quality.
- Track results with a real eval harness (**promptfoo** or **DeepEval**) so you have a scorecard that improves visibly across your fine-tuning iterations — "before fine-tuning: 61% grounded-answer rate; after: 89%" is a concrete, interview-ready result in a way "I fine-tuned a model" alone is not.

### Monitoring

- **Langfuse** or **Arize Phoenix** (both have generous free/self-hosted tiers) for full agent trace visibility: every step, tool call, latency, and token cost per request.
- **SageMaker Model Monitor** on the deployed endpoint for input data drift.
- **CloudWatch** dashboards for endpoint latency/error rate/throughput, plus a basic cost-tracking view — real teams get judged on $/query, and showing you thought about that is a differentiator.

### Deployment, and where Triton comes in

1. **Fine-tune** on SageMaker Training Jobs using Hugging Face's SageMaker containers, PEFT/LoRA or QLoRA on `Llama-3.1-8B-Instruct` (start here — cheaper and faster to iterate than a larger checkpoint; move up only if your eval numbers show you need the extra capacity).
2. **Merge the LoRA adapter** into the base weights, then optimize for serving with **vLLM** or **TensorRT-LLM**.
3. **Serve with NVIDIA Triton Inference Server**, packaged as a SageMaker BYOC (bring-your-own-container) real-time endpoint — SageMaker has official support for Triton containers, which is exactly the "learn Triton with real hands-on serving" path you asked about, and it's the same pattern used for high-throughput low-latency LLM serving in production.
4. **Agent orchestration layer** (the LangGraph app) runs as its own service — a FastAPI app on ECS Fargate is a reasonable, resume-legible choice — calling your Triton/SageMaker endpoint for the specialized tasks and Bedrock for the rest.
5. **RAG store**: Amazon RDS or Aurora PostgreSQL with the `pgvector` extension. One ingestion pipeline chunks and embeds filings (a small embedding model like BAAI/bge-small, or Amazon Titan Embeddings via Bedrock) into vector columns, while structured financial line items go into normal relational tables for the calculation agent to query directly — don't make the LLM do arithmetic it can get from SQL.

## 2. Public datasets to build on (finance)

- **SEC EDGAR full-text search / bulk data API** — free, no key required, source of 10-K/10-Q/8-K filings for any public company.
- **FinQA, TAT-QA, ConvFinQA** — public academic financial-QA datasets, good seed data for your fine-tuning instruction set (numeric reasoning over financial tables/text).
- Earnings call transcripts — several free scraped datasets exist on Hugging Face Datasets; verify licensing before using any given one commercially, fine for a portfolio project either way.
- **yfinance / Alpha Vantage free tier** for live/recent price data if you add the optional Market-Data Agent.

## 3. Phased roadmap (~10-14 weeks at a steady pace, compress if you have more hours/week)

| Phase | Focus | Rough time |
|---|---|---|
| 0 | AWS account/IAM setup, RDS Postgres + pgvector, pull filings for ~20-50 companies, build structured financial tables | 1 week |
| 1 | RAG MVP: chunk + embed filings into pgvector, single-agent Q&A using Bedrock/Claude (no fine-tuning yet) — get the RAG mechanics and an eval loop working first | 1-2 weeks |
| 2 | Build the fine-tuning instruction dataset (FinQA/TAT-QA/ConvFinQA + your own filing-derived pairs), LoRA/QLoRA fine-tune on SageMaker Training Jobs, compare against the Phase 1 baseline on your eval set | 2-3 weeks |
| 3 | Multi-agent orchestration in LangGraph: router, retrieval, calculation, compliance, writer agents replacing the single-agent MVP | 2 weeks |
| 4 | Guardrails + full eval harness (RAGAS + numeric accuracy + LLM-judge), establish a real scorecard | 1-2 weeks |
| 5 | Merge LoRA, optimize with vLLM/TensorRT-LLM, package for Triton, deploy as a SageMaker real-time endpoint, load test | 2 weeks |
| 6 | Monitoring/observability wiring (Langfuse/Phoenix, SageMaker Model Monitor, CloudWatch), demo recording, writeup | 1 week |

**If you're short on time and need something interview-ready fastest:** Phases 0, 1, 3, and 4 (skip the fine-tune and Triton serving initially, use Bedrock/Claude as the model) get you a real, deployed, evaluated multi-agent RAG system — already a strong portfolio piece. Add fine-tuning (Phase 2) and Triton serving (Phase 5) as a second pass; they're the parts that take this from "good RAG demo" to "understands the full stack," but they're not what gets you the first interview.

## 4. How to talk about this on a resume / in interviews

One line that survives a resume scan: *"Built and deployed a multi-agent financial research assistant: fine-tuned Llama-3.1-8B (LoRA) on SageMaker, RAG over SEC filings via pgvector, LangGraph agent orchestration with grounding guardrails, served via Triton Inference Server, with RAGAS-based evaluation and Langfuse observability."* Every clause in that sentence should map to something you can open and demo live — that's what separates it from a buzzword list.

In interviews, this project directly sets you up for the exact kind of system-design question from your earlier interview (agent count/names/architecture reasoning) — you'll have a real system to describe instead of a hypothetical one, which is a significant edge.

## 5. What I'd need from you to start building any of this in a session

This sandbox has no GPU, so actual fine-tuning runs have to happen on your AWS account (SageMaker Training Jobs) rather than here. What I *can* do directly, whenever you're ready to start:
- Scaffold the full repo structure and write the code for each phase (data ingestion, RAG pipeline, LangGraph agent graph, guardrail logic, eval harness, SageMaker training/deployment scripts, Triton model config).
- Write and test the pieces that don't need a GPU locally (RAG ingestion, agent orchestration logic, eval scoring) against a mocked or small-scale setup, the same way the earlier ECG/Kinesis project was verified end-to-end before touching real AWS.
- Walk through the SageMaker/Bedrock/Triton deployment steps with you once you have AWS credentials wired up here.

Say the word on which phase to start with (Phase 0/1 is the natural entry point) and I'll scaffold it.

## 6. Life sciences alternative, sketched in parallel

Swap in: PubMed/PMC full-text (via NCBI E-utilities, free) and ClinicalTrials.gov for the corpus; BioASQ or PubMedQA for fine-tuning seed data; a "clinical trial eligibility matching" or "adverse-event literature summarization" agent in place of the financial-calculation agent; a domain-appropriate guardrail (e.g., never state a dosage/treatment recommendation without explicit sourcing, and always include a "not medical advice" boundary — same structural role as the investment-advice guardrail above). The rest of the architecture (LangGraph orchestrator, pgvector RAG, LoRA fine-tune on SageMaker, Triton serving, RAGAS + LLM-judge eval, Langfuse monitoring) carries over unchanged.
