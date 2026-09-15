"""FinSight command line.

    finsight init                 apply the schema
    finsight ingest companies     resolve the ticker universe
    finsight ingest filings       pull filing metadata
    finsight ingest facts         pull XBRL financial facts
    finsight ingest documents     fetch filing text and split into Items
    finsight index                chunk + embed into pgvector
    finsight ask "..."            grounded Q&A
    finsight status               what is in the database
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from finsight.config import get_settings
from finsight.db.session import apply_schema, connect, healthcheck

app = typer.Typer(add_completion=False, help="FinSight: grounded research over SEC filings.")
ingest_app = typer.Typer(help="Pull data from SEC EDGAR.")
app.add_typer(ingest_app, name="ingest")

console = Console()


@app.command()
def init() -> None:
    """Apply schema.sql to the configured database."""
    apply_schema()
    info = healthcheck()
    console.print(f"[green]schema applied[/] to {info['version']}")
    console.print(f"pgvector: {info['pgvector']}  tables: {len(info['tables'])}")


@ingest_app.command("companies")
def ingest_companies(
    tickers: str = typer.Option("", help="Comma-separated tickers; default universe if empty."),
) -> None:
    from finsight.ingest.companies import DEFAULT_UNIVERSE, load_companies

    universe = [t.strip().upper() for t in tickers.split(",") if t.strip()] or DEFAULT_UNIVERSE
    with console.status(f"resolving {len(universe)} tickers via SEC..."):
        companies = load_companies(universe)
    console.print(f"[green]{len(companies)} companies[/] loaded")


@ingest_app.command("filings")
def ingest_filings(
    forms: str = typer.Option("10-K,10-Q", help="Form types to pull."),
    per_form: int = typer.Option(6, help="Most recent N filings of each form, per company."),
) -> None:
    from finsight.ingest.edgar import EdgarClient
    from finsight.ingest.filings import fetch_filings, upsert_filings

    form_tuple = tuple(f.strip() for f in forms.split(",") if f.strip())
    with connect(autocommit=True) as conn:
        companies = conn.execute(
            "SELECT cik, ticker, fiscal_year_end FROM companies ORDER BY ticker"
        ).fetchall()

    if not companies:
        console.print("[yellow]No companies. Run `finsight ingest companies` first.[/]")
        raise typer.Exit(1)

    total = 0
    with EdgarClient() as client:
        with typer.progressbar(companies, label="filings") as bar:
            for company in bar:
                filings = fetch_filings(
                    client, company["cik"], forms=form_tuple, limit_per_form=per_form
                )
                total += upsert_filings(filings, company["fiscal_year_end"])
    console.print(f"[green]{total} filings[/] recorded")


@ingest_app.command("facts")
def ingest_facts() -> None:
    from finsight.ingest.edgar import EdgarClient
    from finsight.ingest.facts import load_facts_for_company

    with connect(autocommit=True) as conn:
        companies = conn.execute("SELECT cik, ticker FROM companies ORDER BY ticker").fetchall()

    total = 0
    with EdgarClient() as client:
        with typer.progressbar(companies, label="facts  ") as bar:
            for company in bar:
                total += load_facts_for_company(client, company["cik"])
    console.print(f"[green]{total} facts[/] ingested")


@ingest_app.command("documents")
def ingest_documents(
    limit: int = typer.Option(0, help="Only process N filings (0 = all pending)."),
) -> None:
    from finsight.ingest.documents import ingest_filing_document, pending_filings
    from finsight.ingest.edgar import EdgarClient

    pending = pending_filings(limit or None)
    if not pending:
        console.print("[yellow]Nothing pending.[/]")
        return

    sections = 0
    empty = 0
    with EdgarClient() as client:
        with typer.progressbar(pending, label="docs   ") as bar:
            for filing in bar:
                count = ingest_filing_document(client, filing)
                sections += count
                if count == 0:
                    empty += 1
    console.print(f"[green]{sections} sections[/] from {len(pending)} filings ({empty} yielded none)")


@app.command()
def index(limit: int = typer.Option(0, help="Only index N filings (0 = all pending).")) -> None:
    """Chunk and embed pending filings into pgvector."""
    from finsight.rag.index import index_pending

    def show(f, n, error):
        head = f"  {f['ticker']:6s} {f['form']:5s} {f['fiscal_period'] or '':2s}{f['fiscal_year'] or '':<6}"
        if error is not None:
            console.print(f"{head} [red]failed[/] {type(error).__name__}")
        else:
            console.print(f"{head} {n:4d} chunks")

    stats = index_pending(limit or None, progress=show)
    console.print(
        f"[green]{stats.chunks} chunks[/] across {stats.filings} filings "
        f"({stats.skipped} skipped, {stats.failed} failed)"
    )


@app.command()
def ask(
    question: str,
    ticker: str = typer.Option("", help="Restrict to comma-separated tickers."),
    form: str = typer.Option("", help="Restrict to comma-separated form types."),
    top_k: int = typer.Option(0, help="Override retrieval depth."),
    graph: bool = typer.Option(False, "--graph", help="Use the Phase 3 multi-agent graph."),
) -> None:
    """Ask a grounded question."""
    from finsight.agent.llm import ModelAccessError

    if graph:
        from finsight.agent.graph import ask as ask_agent
    else:
        from finsight.agent.qa import ask as ask_agent

    try:
        result = ask_agent(
            question,
            top_k=top_k or None,
            tickers=[t.strip() for t in ticker.split(",") if t.strip()] or None,
            forms=[f.strip() for f in form.split(",") if f.strip()] or None,
        )
    except ModelAccessError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(2)

    console.print()
    console.print(result.answer)
    console.print()

    if result.refusal_reason:
        console.print(f"[yellow]not answered: {result.refusal_reason}[/]")

    if result.citations():
        table = Table("Source", "Filing", "Similarity", title="Citations", title_justify="left")
        for i, chunk in zip(result.sources_used, result.citations()):
            table.add_row(f"S{i}", chunk.label, f"{chunk.similarity:.3f}")
        console.print(table)

    console.print(
        f"[dim]{result.latency_ms} ms · {result.input_tokens} in / "
        f"{result.output_tokens} out tokens · {len(result.chunks)} chunks retrieved[/]"
    )


@app.command()
def financials(
    ticker: str,
    years: int = typer.Option(5, help="How many fiscal years to show."),
) -> None:
    """Annual figures and margins, computed in SQL from tagged XBRL facts."""
    with connect(autocommit=True) as conn:
        rows = conn.execute(
            """
            SELECT fiscal_year, period_end, revenue, gross_profit, operating_income,
                   net_income, gross_margin_pct, operating_margin_pct, net_margin_pct
            FROM annual_financials
            WHERE ticker = %s
            ORDER BY fiscal_year DESC
            LIMIT %s
            """,
            (ticker.upper(), years),
        ).fetchall()

    if not rows:
        console.print(f"[yellow]No annual facts for {ticker.upper()}.[/]")
        raise typer.Exit(1)

    table = Table(
        "FY", "Period end", "Revenue", "Gross profit", "Op income", "Net income",
        "GM%", "OM%", "NM%",
        title=f"{ticker.upper()} annual financials",
        title_justify="left",
    )
    for r in rows:
        def money(v) -> str:
            return f"${float(v) / 1e9:,.1f}B" if v is not None else "-"

        table.add_row(
            str(r["fiscal_year"]), str(r["period_end"]),
            money(r["revenue"]), money(r["gross_profit"]),
            money(r["operating_income"]), money(r["net_income"]),
            f"{r['gross_margin_pct']}" if r["gross_margin_pct"] is not None else "-",
            f"{r['operating_margin_pct']}" if r["operating_margin_pct"] is not None else "-",
            f"{r['net_margin_pct']}" if r["net_margin_pct"] is not None else "-",
        )
    console.print(table)
    console.print("[dim]Computed in SQL from tagged XBRL facts. No model arithmetic.[/]")


@app.command("eval")
def run_evaluation(
    label: str = typer.Option("", help="Name this run, e.g. 'phase1-baseline'."),
    only: str = typer.Option("", help="Restrict to one family or question id."),
    engine: str = typer.Option("single", help="'single' (Phase 1) or 'graph' (Phase 3)."),
    judge: bool = typer.Option(False, "--judge", help="Also grade answers with the LLM-judge rubric (extra model call per question)."),
) -> None:
    """Run the golden question set and store a scorecard."""
    from finsight.agent.llm import ModelAccessError
    from finsight.evaluation.run_eval import run_eval

    def show(spec, answer, scores, error):
        if error is not None:
            console.print(f"  [red]ERR [/] {spec['id']:24s} {error}")
            return
        mark = "[green]ok  [/]" if scores.refusal_correct else "[red]miss[/]"
        grounding = (
            f"{scores.numeric_grounded}/{scores.numeric_claims}"
            if scores.numeric_claims
            else "-"
        )
        console.print(
            f"  {mark} {spec['id']:24s} {spec.get('family',''):13s} "
            f"grounded {grounding:>6s}  recall "
            f"{scores.context_recall if scores.context_recall is not None else '-'}  "
            f"{answer.latency_ms:>6,} ms"
        )

    try:
        summary = run_eval(
            label=label or None, only=only or None, engine=engine,
            judge=judge, progress=show
        )
    except ModelAccessError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(2)

    def pct(v) -> str:
        return f"{v * 100:.1f}%" if v is not None else "n/a"

    console.print()
    table = Table("Metric", "Value", title=f"Scorecard: {summary.label}", title_justify="left")
    table.add_row("questions", str(summary.questions))
    table.add_row("numeric grounding rate", pct(summary.grounding_rate))
    table.add_row("  numeric claims", f"{summary.numeric_grounded}/{summary.numeric_claims}")
    table.add_row("citation validity", pct(summary.citation_validity_rate))
    table.add_row("refusal accuracy", pct(summary.refusal_accuracy))
    table.add_row("mean context recall", pct(summary.mean_context_recall))
    table.add_row("mean context precision", pct(summary.mean_context_precision))
    if summary.mean_judge_score is not None:
        table.add_row("judge score (1-5)", f"{summary.mean_judge_score:.2f}")
        if summary.failure_modes:
            table.add_row(
                "  failure modes",
                ", ".join(f"{k} x{v}" for k, v in sorted(summary.failure_modes.items())),
            )
    table.add_row("p50 latency", f"{summary.p50_latency_ms:,} ms" if summary.p50_latency_ms else "n/a")
    table.add_row("tokens", f"{summary.input_tokens:,} in / {summary.output_tokens:,} out")
    if summary.errors:
        table.add_row("errors", str(summary.errors))
    console.print(table)


# First-party list prices, $ per million tokens (input, output). Bedrock
# charges similar figures through AWS Marketplace; close enough for a budget
# line. Unknown models fall back to Sonnet 5 rates.
_PRICES = {
    "sonnet-5": (2.0, 10.0),
    "sonnet-4-6": (3.0, 15.0),
    "sonnet-4-5": (3.0, 15.0),
    "opus-4-6": (5.0, 25.0),
    "opus-5": (5.0, 25.0),
    "haiku-4-5": (1.0, 5.0),
    # Amazon Nova, Bedrock list prices.
    "nova-premier": (2.5, 12.5),
    "nova-2-lite": (0.33, 2.75),
    "kimi-k2.5": (0.6, 2.5),
    "deepseek.v3.2": (0.6, 1.7),
    "nova-pro": (0.8, 3.2),
    "nova-lite": (0.06, 0.24),
}


def _price_per_mtok(model: str) -> tuple[float, float]:
    for key, rates in _PRICES.items():
        if key in model:
            return rates
    return _PRICES["sonnet-5"]


@app.command("dataset")
def build_dataset(
    limit: int = typer.Option(20, help="How many corpus chunks to seed questions from."),
    out: str = typer.Option("data/sft/train.jsonl", help="Output JSONL path."),
    seed: int = typer.Option(7, help="Sampling seed."),
) -> None:
    """Distil the writer into a verified SFT set for the Phase 2 fine-tune."""
    from pathlib import Path

    from finsight.finetune.dataset import build

    def show(chunk, question, problem) -> None:
        head = f"  {chunk['ticker']:6s}"
        if question is None:
            console.print(f"{head} [red]skip[/] {problem}")
        elif problem:
            console.print(f"{head} [yellow]drop[/] {question[:58]}  [dim]{problem}[/]")
        else:
            console.print(f"{head} [green]keep[/] {question[:58]}")

    path = Path(out)
    stats = build(limit=limit, out_path=path, seed=seed, progress=show)

    settings = get_settings()
    teacher = settings.teacher_model or (
        settings.bedrock_model if settings.llm_provider == "bedrock" else settings.anthropic_model
    )
    rate_in, rate_out = _price_per_mtok(teacher)
    cost = stats.input_tokens / 1e6 * rate_in + stats.output_tokens / 1e6 * rate_out

    table = Table("Metric", "Value", title=f"SFT set: {path}", title_justify="left")
    table.add_row("teacher", teacher)
    table.add_row("examples written", str(stats.kept + stats.refusals))
    table.add_row("  distilled", str(stats.kept))
    table.add_row("  refusal boundary", str(stats.refusals))
    table.add_row("candidates generated", str(stats.generated))
    table.add_row(
        "keep rate",
        f"{stats.keep_rate * 100:.0f}%" if stats.keep_rate is not None else "-",
    )
    table.add_row("  dropped, ungrounded", str(stats.rejected_ungrounded))
    table.add_row("  dropped, bad citations", str(stats.rejected_citations))
    table.add_row("  dropped, empty/failed", str(stats.rejected_empty))
    table.add_row("  dropped, declined over cap", str(stats.rejected_declined))
    table.add_row("  kept context declines", str(stats.declined))
    table.add_row("tokens", f"{stats.input_tokens:,} in / {stats.output_tokens:,} out")
    table.add_row("teacher cost", f"${cost:.2f}")
    if stats.kept:
        table.add_row("cost per kept example", f"${cost / stats.kept:.3f}")
    console.print(table)


@app.command("sft-upload")
def sft_upload(
    path: str = typer.Option("data/sft/train.jsonl", help="JSONL written by `finsight dataset`."),
    version: str = typer.Option("v1", help="Dataset version prefix in S3."),
    valid_fraction: float = typer.Option(0.1, help="Held-out share for validation loss."),
) -> None:
    """Split the SFT set train/valid and upload it to S3 for training."""
    from pathlib import Path

    from finsight.finetune.sagemaker_job import split_and_upload

    stats = split_and_upload(Path(path), version, valid_fraction=valid_fraction)
    console.print(f"train {stats.train} / valid {stats.valid} -> {stats.s3_prefix}/")


@app.command()
def train(
    version: str = typer.Option("v1", help="Dataset version uploaded with sft-upload."),
    instance_type: str = typer.Option("ml.g5.2xlarge"),
    epochs: float = typer.Option(3.0),
    max_length: int = typer.Option(8192, help="Hard sequence ceiling; the job refuses to truncate."),
    spot: bool = typer.Option(False, help="Spot instance (needs the spot training quota)."),
    wait: bool = typer.Option(False, help="Stream logs until the job finishes."),
) -> None:
    """Launch the QLoRA fine-tune of Llama-3.1-8B on SageMaker."""
    from finsight.finetune.sagemaker_job import launch

    settings = get_settings()
    job = launch(
        version, instance_type=instance_type, epochs=epochs, max_length=max_length,
        spot=spot, hf_token=settings.hf_token, wait=wait,
    )
    console.print(f"[green]launched[/] {job}  ({settings.aws_region}, {instance_type})")
    console.print("  status:  finsight train-status " + job)


@app.command("train-status")
def train_status(job_name: str = typer.Argument(...)) -> None:
    """Status, billable time, and artifact location of a training job."""
    from finsight.finetune.sagemaker_job import describe_job

    for k, v in describe_job(job_name).items():
        if v is not None:
            console.print(f"  {k:18s} {v}")


@app.command("endpoint-up")
def endpoint_up(
    name: str = typer.Option("finsight-llama-base", help="Endpoint name (also the Model/EndpointConfig name)."),
    model_id: str = typer.Option("meta-llama/Llama-3.1-8B-Instruct"),
    adapter_s3: str = typer.Option("", help="S3 prefix holding a LoRA adapter to load on top of the base."),
    instance_type: str = typer.Option("ml.g5.2xlarge"),
) -> None:
    """Deploy Llama behind a SageMaker endpoint (TGI). Bills per hour until endpoint-down."""
    from finsight.finetune.endpoint import deploy

    console.print(f"deploying [bold]{name}[/] on {instance_type} ... (10-20 min)")
    s = deploy(name, model_id=model_id, adapter_s3=adapter_s3 or None, instance_type=instance_type)
    colour = "green" if s.status == "InService" else "red"
    console.print(f"[{colour}]{s.status}[/] {s.name} ({s.instance})")
    if s.failure:
        console.print(f"  {s.failure}")
    if s.status == "InService":
        console.print(f"  use it:  FINSIGHT_WRITER_PROVIDER=sagemaker FINSIGHT_WRITER_MODEL={name}")
        console.print(f"  stop it: finsight endpoint-down --name {name}")


@app.command("endpoint-down")
def endpoint_down(name: str = typer.Option("finsight-llama-base")) -> None:
    """Delete the endpoint, its config and model. Do this the moment evaluation ends."""
    from finsight.finetune.endpoint import delete

    gone = delete(name)
    console.print(f"deleted: {', '.join(gone) if gone else 'nothing (already gone)'}")


@app.command("aws-status")
def aws_status() -> None:
    """What is billing right now: live endpoints and in-progress training jobs."""
    from finsight.finetune.sagemaker_job import live_resources

    live = live_resources()
    for kind, items in live.items():
        console.print(f"  {kind:14s} " + (", ".join(items) if items else "[green]none[/]"))


@app.command()
def scorecard(limit: int = typer.Option(10, help="How many runs to show.")) -> None:
    """Compare recent eval runs -- the movement across iterations."""
    from finsight.evaluation.run_eval import compare_runs

    runs = compare_runs(limit)
    if not runs:
        console.print("[yellow]No completed eval runs yet. Run `finsight eval`.[/]")
        return

    table = Table(
        "Run", "Eng", "Model", "Grnd", "Cite", "Refu", "Rcll", "Prec",
        "Judge", "p50",
        title="Eval history",
        title_justify="left",
    )
    for r in runs:
        s, c = r["summary"], r["config"]

        def pct(key) -> str:
            v = s.get(key)
            return f"{v * 100:.0f}%" if v is not None else "-"

        judge_score = s.get("mean_judge_score")
        table.add_row(
            r["run_label"],
            str(c.get("engine", "single"))[:5],
            str(c.get("model", "")).replace("anthropic.", "").replace("claude-", ""),
            pct("grounding_rate"),
            pct("citation_validity_rate"),
            pct("refusal_accuracy"),
            pct("mean_context_recall"),
            pct("mean_context_precision"),
            f"{judge_score:.2f}" if judge_score is not None else "-",
            f"{(s.get('p50_latency_ms') or 0) / 1000:.1f}s",
        )
    console.print(table)


@app.command()
def status() -> None:
    """Row counts and coverage."""
    settings = get_settings()
    queries = {
        "companies": "SELECT COUNT(*) AS n FROM companies",
        "filings": "SELECT COUNT(*) AS n FROM filings",
        "  with sections": "SELECT COUNT(DISTINCT filing_id) AS n FROM filing_sections",
        "  with chunks": "SELECT COUNT(DISTINCT filing_id) AS n FROM filing_chunks",
        "sections": "SELECT COUNT(*) AS n FROM filing_sections",
        "chunks": "SELECT COUNT(*) AS n FROM filing_chunks",
        "  embedded": "SELECT COUNT(*) AS n FROM filing_chunks WHERE embedding IS NOT NULL",
        "financial facts": "SELECT COUNT(*) AS n FROM financial_facts",
    }
    table = Table("Entity", "Count", title="FinSight", title_justify="left")
    with connect(autocommit=True) as conn:
        for label, sql in queries.items():
            table.add_row(label, f"{conn.execute(sql).fetchone()['n']:,}")
    console.print(table)
    console.print(
        f"[dim]llm: {settings.llm_provider} · "
        f"{settings.bedrock_model if settings.llm_provider == 'bedrock' else settings.anthropic_model} · "
        f"embed: {settings.embedding_model}[/]"
    )


if __name__ == "__main__":
    app()
