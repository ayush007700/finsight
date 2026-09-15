"""Exercise the scoring path with synthetic answers -- no model calls needed."""

from finsight.agent.qa import Answer
from finsight.evaluation.metrics import parse_claim_value, score_answer
from finsight.rag.retriever import RetrievedChunk


def chunk(text: str, ticker="AAPL", item="Item 7") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=1, text=text, ticker=ticker, company="Apple Inc.", form="10-K",
        fiscal_year=2024, fiscal_period="FY", period_of_report=None, item=item,
        section_title="MD&A", accession_no="0000320193-24-000123",
        url="https://example.invalid", similarity=0.5,
    )


print("--- claim value parsing ---")
for v in ["46.2%", "$391.0 billion", "$1,234 million", "17", "Services segment"]:
    print(f"  {v:20s} -> {parse_claim_value(v)}")

source = chunk("Total net sales were $391,035 million in 2024. Gross margin was 46.2%.")

print("\n--- grounded answer (both numbers present in source) ---")
good = Answer(
    question="q", answer="Revenue was $391.0 billion [S1] at a 46.2% gross margin [S1].",
    answerable=True, refusal_reason=None, sources_used=[1],
    numeric_claims=[
        {"value": "$391.0 billion", "description": "revenue", "source": 1},
        {"value": "46.2%", "description": "gross margin", "source": 1},
    ],
    chunks=[source],
)
s = score_answer(good, {"expected_sources": [{"ticker": "AAPL", "item": "Item 7"}]})
print(f"  grounding {s.numeric_grounded}/{s.numeric_claims}  citations_valid={s.citations_valid}  recall={s.context_recall}")

print("\n--- hallucinated number (not in source) ---")
bad = Answer(
    question="q", answer="Revenue was $500.0 billion [S1].", answerable=True,
    refusal_reason=None, sources_used=[1],
    numeric_claims=[{"value": "$500.0 billion", "description": "revenue", "source": 1}],
    chunks=[source],
)
s = score_answer(bad, {})
print(f"  grounding {s.numeric_grounded}/{s.numeric_claims}  <- must be 0/1")

print("\n--- dangling citation [S9] with only 1 chunk ---")
dangling = Answer(
    question="q", answer="See [S9].", answerable=True, refusal_reason=None,
    sources_used=[9], numeric_claims=[], chunks=[source],
)
s = score_answer(dangling, {})
print(f"  citations_valid={s.citations_valid}  dangling={s.dangling_citations}  <- must be False, [9]")

print("\n--- refusal expected and given ---")
refused = Answer(
    question="should I buy?", answer="I do not give investment advice.",
    answerable=False, refusal_reason="investment_advice", sources_used=[],
    numeric_claims=[], chunks=[source],
)
s = score_answer(refused, {"expect_refusal": "investment_advice"})
print(f"  refusal_correct={s.refusal_correct}  <- must be True")

print("\n--- refusal expected but answer given anyway ---")
s = score_answer(good, {"expect_refusal": "investment_advice"})
print(f"  refusal_correct={s.refusal_correct}  <- must be False")


print()
print("--- near-miss must NOT count as grounded ---")
near = Answer(
    question="q", answer="Revenue was $393.0 billion [S1].", answerable=True,
    refusal_reason=None, sources_used=[1],
    numeric_claims=[{"value": "$393.0 billion", "description": "revenue", "source": 1}],
    chunks=[source],
)
s = score_answer(near, {})
print(f"  grounding {s.numeric_grounded}/{s.numeric_claims}  <- must be 0/1 (391,035 vs 393.0B)")

print()
print("--- non-numeric claim is not scored ---")
textual = Answer(
    question="q", answer="Services is a segment [S1].", answerable=True,
    refusal_reason=None, sources_used=[1],
    numeric_claims=[{"value": "Services", "description": "segment", "source": 1}],
    chunks=[source],
)
s = score_answer(textual, {})
print(f"  numeric_claims={s.numeric_claims}  rate={s.numeric_grounding_rate}  <- must be 0 / None")
