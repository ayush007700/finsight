from finsight.rag.retriever import search

for q in [
    "customer concentration risk",
    "gross margin change drivers",
    "legal proceedings and litigation",
]:
    print(f"\n=== {q!r}")
    for c in search(q, top_k=4):
        snippet = " ".join(c.text.split())[:88]
        print(f"  {c.similarity:.3f}  {c.label:44s} {snippet}")
