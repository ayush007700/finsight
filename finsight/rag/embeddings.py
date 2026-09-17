"""Embedding backends.

Titan Text Embeddings V2 on Bedrock is the default: no local model download,
no GPU, and it keeps the whole inference path on AWS, which matches where this
system is going to be deployed. The Embedder protocol exists so a local
sentence-transformers model can be swapped in without touching the indexer --
but note that any swap changes the vector dimension and requires a schema
change plus a full re-embed.
"""

from __future__ import annotations

import json
import random
import threading
import time
from functools import lru_cache
from typing import Protocol, Sequence

import boto3
from botocore.config import Config
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
)

from finsight.config import get_settings
from finsight.observability.trace import record

# Bedrock's Titan endpoint embeds one string per call, so bulk indexing is a
# loop; this bounds each request well inside Titan V2's 8192-token limit.
MAX_INPUT_CHARS = 30_000

# Bedrock on-demand throughput is a per-account quota, and a new or lightly
# used account gets very little of it -- measured here at roughly 1.5 embeddings
# per second with ~2.4s of latency per call, against the ~100ms a well-
# provisioned account sees. Bursting past that returns ThrottlingException
# rather than queueing, so the client paces itself and retries with backoff.
# Raise these once the account's Bedrock quota is raised.
DEFAULT_RATE_LIMIT = 1.5      # requests/second, account-wide
MAX_RETRIES = 6

RETRYABLE_ERROR_CODES = frozenset(
    {"ThrottlingException", "TooManyRequestsException", "ServiceUnavailableException",
     "InternalServerException", "ModelTimeoutException"}
)

RETRYABLE_TRANSPORT_ERRORS = (
    ConnectionClosedError,
    EndpointConnectionError,
    ConnectTimeoutError,
    ReadTimeoutError,
)


class _RateLimiter:
    """Minimum-interval limiter shared across the embedding thread pool."""

    def __init__(self, requests_per_second: float) -> None:
        self._min_interval = 1.0 / requests_per_second
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._min_interval
        delay = slot - now
        if delay > 0:
            time.sleep(delay)


class Embedder(Protocol):
    dimension: int

    def embed(self, text: str) -> list[float]: ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]: ...


class TitanEmbedder:
    """amazon.titan-embed-text-v2:0 -- 1024 dimensions, normalized."""

    def __init__(
        self,
        model_id: str | None = None,
        dimension: int | None = None,
        rate_limit: float | None = None,
    ) -> None:
        settings = get_settings()
        self.model_id = model_id or settings.embedding_model
        self.dimension = dimension or settings.embedding_dim
        self._limiter = _RateLimiter(rate_limit or settings.embedding_rate_limit)
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=settings.aws_region,
            # Retries are handled here rather than by botocore so that a
            # throttle backs off the shared pacing, not just one thread.
            config=Config(retries={"max_attempts": 0}),
        )

    def _invoke(self, text: str) -> list[float]:
        body = json.dumps(
            {
                "inputText": text[:MAX_INPUT_CHARS],
                "dimensions": self.dimension,
                # Normalized vectors make cosine distance equivalent to a dot
                # product, which is what the HNSW index is built for.
                "normalize": True,
            }
        )
        started = time.perf_counter()
        response = self._client.invoke_model(
            modelId=self.model_id,
            body=body,
            accept="application/json",
            contentType="application/json",
        )
        payload = json.loads(response["body"].read())
        record("bedrock", self.model_id, int(payload.get("inputTextTokenCount", 0)), 0,
               int((time.perf_counter() - started) * 1000), kind="embedding")
        return payload["embedding"]

    def embed(self, text: str) -> list[float]:
        last_error: Exception | None = None
        for attempt in range(MAX_RETRIES):
            self._limiter.wait()
            try:
                vector = self._invoke(text)
                break
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code not in RETRYABLE_ERROR_CODES:
                    raise
                last_error = exc
            except BotoCoreError as exc:
                # Connection drops and read timeouts. botocore's own retries
                # are switched off (max_attempts=0) so that pacing stays under
                # this class's control -- which means transient network errors
                # have to be retried here too, or one dropped connection ends
                # a two-hour indexing run.
                if not isinstance(exc, RETRYABLE_TRANSPORT_ERRORS):
                    raise
                last_error = exc

            # Full jitter: workers that fail together must not retry together.
            time.sleep(min(2**attempt, 30) * (0.5 + random.random()))
        else:
            raise RuntimeError(
                f"{self.model_id} failed after {MAX_RETRIES} attempts "
                f"({type(last_error).__name__}). Lower "
                "FINSIGHT_EMBEDDING_RATE_LIMIT, or request a Bedrock on-demand "
                "quota increase for this account."
            ) from last_error

        if len(vector) != self.dimension:
            raise ValueError(
                f"{self.model_id} returned {len(vector)} dimensions, expected "
                f"{self.dimension}. Update FINSIGHT_EMBEDDING_DIM and the "
                "vector(...) column in schema.sql together, then re-embed."
            )
        return vector

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return TitanEmbedder()
