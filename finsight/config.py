"""Central configuration.

Everything environment-dependent lives here so that moving from the local
docker-compose Postgres to RDS/Aurora, or from one Bedrock region to another,
is a change to .env rather than a change to code.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Settings below only reads FINSIGHT_-prefixed keys, but the Anthropic and AWS
# SDKs read their own credentials straight from the process environment. Load
# .env into os.environ as well so ANTHROPIC_API_KEY works from the file rather
# than only from an exported shell variable. Existing environment variables win.
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
EVAL_DATA_DIR = PROJECT_ROOT / "eval_data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_prefix="FINSIGHT_",
        extra="ignore",
    )

    database_url: str = "postgresql://finsight:finsight@localhost:5433/finsight"

    aws_region: str = "us-east-1"

    # "bedrock" keeps inference on AWS alongside the rest of the stack.
    # "anthropic" calls the first-party API with ANTHROPIC_API_KEY -- useful
    # while a Bedrock model-access request is still pending, since the request
    # and response shapes are identical either way.
    llm_provider: str = "bedrock"

    # Bedrock exposes Anthropic models through cross-region inference profiles;
    # see finsight/agent/llm.py for which endpoint wants which prefix.
    bedrock_api: str = "invoke"  # "invoke" | "mantle"
    bedrock_profile_prefix: str = "global"  # "global" in ap-south-1, "us" in US regions
    bedrock_model: str = "anthropic.claude-sonnet-4-6"
    anthropic_model: str = "claude-sonnet-5"

    # The model that writes the SFT set. Empty means "same as the answer
    # path". Split out because the two have different constraints: the answer
    # path wants the best model available, the teacher wants the best model
    # the budget allows across ~1,000 examples -- and on Bedrock the newest
    # generation is not offered to this account at all.
    teacher_provider: str = ""  # "" | "anthropic" | "bedrock" | "converse"
    teacher_model: str = ""
    # Region for the Converse provider when it differs from aws_region --
    # Nova Premier is served from the US profiles only.
    converse_region: str = ""

    # Route only the writer node somewhere else -- the seam Phase 2 uses to
    # put Llama (untuned, then fine-tuned) behind the same router, calculator
    # and compliance nodes. Empty means the writer uses the answer model.
    writer_provider: str = ""  # "" | "sagemaker" | "converse" | "bedrock" | "anthropic"
    writer_model: str = ""     # endpoint name for sagemaker
    # Name of the LoRA adapter TGI should apply (LORA_ADAPTERS=<name>=<path>
    # at deploy time). Empty means the bare base model.
    sagemaker_adapter: str = ""
    # Which server sits behind the endpoint: "tgi" (chat completions +
    # response_format), "vllm" (LMI inputs/parameters), or "triton" (KServe
    # v2 tensors against the vLLM backend).
    sagemaker_engine: str = "tgi"
    # Endpoints can live in a different region from Bedrock -- GPU capacity
    # is regional, and ap-south-1 ran out of g5/g6e instances on 2026-09-15.
    sagemaker_region: str = ""  # empty = aws_region
    # Phase 6 cost accounting: the endpoint bills by the instance-hour, so a
    # query's cost is hourly price x its latency. The type names the price
    # row in observability/cost.py; the override wins when set.
    sagemaker_instance_type: str = "ml.g5.2xlarge"
    sagemaker_hourly_usd: float = 0.0

    # Phase 6 tracing. All three empty = tracing off; nothing is imported.
    langfuse_public_key: str = Field(default="", validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(default="https://cloud.langfuse.com", validation_alias=AliasChoices("LANGFUSE_HOST", "LANGFUSE_BASE_URL"))
    langfuse_environment: str = Field(default="dev", validation_alias="LANGFUSE_ENVIRONMENT")

    # Hugging Face read token for the gated Llama weights. Read from HF_TOKEN
    # (no FINSIGHT_ prefix) so the same variable works for the HF CLI.
    hf_token: str = Field(default="", validation_alias="HF_TOKEN")

    # Empty means "grade with the answer model". Pointing this at a different
    # model is the cheapest way to reduce the self-grading bias described in
    # finsight/evaluation/judge.py. An OpenAI model name (gpt-*, o*) routes
    # the judge to the OpenAI API with OPENAI_API_KEY -- a different provider
    # entirely, which is the strongest form of independence available.
    judge_model: str = ""

    embedding_model: str = "amazon.titan-embed-text-v2:0"
    embedding_dim: int = 1024
    # Bedrock on-demand throughput is an account quota; see embeddings.py.
    embedding_rate_limit: float = 1.5   # requests/second
    embedding_concurrency: int = 6

    # SEC asks that automated clients identify themselves and stay under 10 req/s.
    # https://www.sec.gov/os/webmaster-faq#developers
    sec_user_agent: str = "FinSight Research contact@example.com"
    sec_max_requests_per_second: float = 8.0

    # Retrieval
    chunk_chars: int = 4000          # ~1000 tokens, comfortably under Titan's 8k limit
    chunk_overlap_chars: int = 400
    # 6, down from 12. At 12 the eval reported context_precision of 48% (8% on
    # narrow questions) and each writer prompt ran 11-15k tokens -- too long
    # for the Phase 2 QLoRA at max_seq_len 8192 on a 24 GB GPU. Six chunks
    # is ~6-7k tokens per example.
    retrieval_top_k: int = 6

    raw_dir: Path = Field(default=DATA_DIR / "raw")

    def ensure_dirs(self) -> None:
        self.raw_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
