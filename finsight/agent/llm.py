"""Claude client, with Bedrock and first-party API behind one interface.

Bedrock is the default so that inference sits alongside the rest of the AWS
stack. The first-party path exists because Bedrock gates Anthropic models
behind a per-account use-case approval: until that clears, the same code runs
against api.anthropic.com with an API key. The request and response shapes are
identical, so switching is a config change and nothing else.

Bedrock notes:
  * Anthropic models are served through cross-region inference profiles. The
    InvokeModel endpoint wants a profile id -- "global.anthropic.<model>" in
    ap-south-1, "us.anthropic.<model>" in the US regions -- so a bare model
    name gets `bedrock_profile_prefix` prepended. The Mantle endpoint takes
    the bare "anthropic.<model>" but returned 404 for every model in
    ap-south-1 when checked on 2026-09-13, so `bedrock_api` defaults to invoke.
  * Which Claude models an account may call is gated twice: a one-time
    Anthropic use-case form, and an AWS Marketplace subscription that needs a
    valid payment instrument on the account. The newest generation (Sonnet 5,
    Opus 5, Opus 4.8) is additionally held back for new accounts; Sonnet 4.6,
    Sonnet 4.5, Opus 4.6 and Haiku 4.5 were callable here.
  * Not everything the first-party API offers exists on Bedrock -- the Batches
    API, the Files API, and server-side `fallbacks` are absent. Nothing here
    depends on them.

Converse provider ("converse"):
  * Amazon's own Nova models are first-party -- no Marketplace agreement, no
    payment-instrument check, covered by promotional credit. They speak the
    Bedrock Converse API rather than the Anthropic Messages API, so a third
    provider wraps boto3 and translates: system/messages to Converse blocks,
    `json_schema` to an instruction to answer with one JSON object, parsed
    back into `LLMResponse.parsed`. Forced tool use was tried first and
    rejected: Nova Premier stops generating tool arguments after the first
    line of a long string (60 output tokens where Sonnet writes 2,000), so
    every writer answer came back truncated. Plain-text JSON has no such
    limit. `effort` and `thinking` have no Converse equivalent and are ignored.
"""

from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterator

import anthropic
import boto3

from finsight.config import get_settings


class ModelAccessError(RuntimeError):
    """Raised when the configured model is not provisioned for this account."""


# The SDK's default request timeout is 10 minutes. A request that hangs
# therefore blocks for 600s before the automatic retry -- measured here as a
# single eval question taking 627s (600s timeout + a 27s retry that succeeded),
# and a 15-question run taking ~50 minutes against a 14s median. Answers in
# this system finish in 10-40s, so a request still open at 180s is stuck, and
# failing it fast lets the SDK's retry recover in seconds instead of minutes.
REQUEST_TIMEOUT_S = 180.0
MAX_RETRIES = 3


_PROFILE_PREFIXES = ("us.", "eu.", "apac.", "global.")


@lru_cache(maxsize=4)
def _build_client(provider: str, model: str) -> tuple[Any, str]:
    """Return (client, model_id) for one provider/model pair."""
    settings = get_settings()
    opts = {"timeout": REQUEST_TIMEOUT_S, "max_retries": MAX_RETRIES}

    if provider == "anthropic":
        # Resolves ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / an `ant auth login`
        # profile, in that order.
        return anthropic.Anthropic(**opts), model

    if provider == "converse":
        region = settings.converse_region or settings.aws_region
        client = boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=boto3.session.Config(
                read_timeout=REQUEST_TIMEOUT_S,
                retries={"max_attempts": MAX_RETRIES + 1, "mode": "adaptive"},
            ),
        )
        return _ConverseClient(client), model

    if provider == "sagemaker":
        # `model` is the endpoint name. TGI behind it speaks the chat
        # completions shape when deployed with MESSAGES_API_ENABLED.
        client = boto3.client(
            "sagemaker-runtime",
            region_name=settings.sagemaker_region or settings.aws_region,
            config=boto3.session.Config(read_timeout=REQUEST_TIMEOUT_S, retries={"max_attempts": 2}),
        )
        return _SageMakerClient(client), model

    if provider != "bedrock":
        raise ValueError(
            f"Unknown LLM provider {provider!r}; expected 'bedrock', 'anthropic', "
            "'converse' or 'sagemaker'."
        )

    if settings.bedrock_api == "invoke":
        client = anthropic.AnthropicBedrock(aws_region=settings.aws_region, **opts)
        if not model.startswith(_PROFILE_PREFIXES):
            model = f"{settings.bedrock_profile_prefix}.{model}"
    else:
        client = anthropic.AnthropicBedrockMantle(aws_region=settings.aws_region, **opts)
        for prefix in _PROFILE_PREFIXES:
            model = model.removeprefix(prefix)
    return client, model


# (provider, model) override for the current context. The dataset builder
# uses it to run the whole graph -- question proposal, writer, compliance --
# against the teacher model without threading a parameter through every node.
_override: ContextVar[tuple[str, str] | None] = ContextVar(
    "finsight_llm_override", default=None
)


@contextmanager
def use_model(provider: str, model: str) -> Iterator[None]:
    token = _override.set((provider, model))
    try:
        yield
    finally:
        _override.reset(token)


def get_client() -> tuple[Any, str]:
    override = _override.get()
    if override is not None:
        return _build_client(*override)
    settings = get_settings()
    if settings.llm_provider == "anthropic":
        return _build_client("anthropic", settings.anthropic_model)
    return _build_client("bedrock", settings.bedrock_model)


@dataclass
class LLMResponse:
    text: str
    parsed: dict | None
    input_tokens: int
    output_tokens: int
    stop_reason: str | None
    model: str = ""
    raw_content: list = field(default_factory=list)

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"


_ACCESS_HINTS = (
    "use case details",
    "not available for this account",
    "access denied",
    "payment instrument",
)


# A 400 normally means the request is wrong and retrying is pointless, which is
# why the SDK does not retry them. This one is the exception: an occasional
# bare "Invalid request data" with no field detail, on requests that succeed
# unchanged moments later -- observed three times across eval runs, each time
# on a payload that then replayed fine. Left alone it silently drops questions
# from a scorecard, so a run of 13 gets compared against a run of 15. Only this
# exact message is retried; every other 400 still raises immediately.
_TRANSIENT_400 = "invalid request data"
_TRANSIENT_400_RETRIES = 2


def _create_with_transient_retry(client: Any, kwargs: dict[str, Any]) -> Any:
    for attempt in range(_TRANSIENT_400_RETRIES + 1):
        try:
            return client.messages.create(**kwargs)
        except anthropic.BadRequestError as exc:
            if _TRANSIENT_400 not in str(exc).lower() or attempt == _TRANSIENT_400_RETRIES:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise AssertionError("unreachable")


def complete(
    *,
    system: str | list[dict],
    messages: list[dict],
    max_tokens: int = 8000,
    json_schema: dict[str, Any] | None = None,
    effort: str = "high",
    thinking: bool = True,
    model: str | None = None,
) -> LLMResponse:
    """One turn against the configured model, optionally constrained to a
    JSON schema. Every call is timed and recorded (finsight.observability)
    so the graph can report tokens, latency and dollars per node."""
    from finsight.observability.trace import generation

    override = _override.get()
    provider = override[0] if override else get_settings().llm_provider
    with generation(provider, model or (override[1] if override else ""), system, messages) as gen:
        response = _complete(system=system, messages=messages, max_tokens=max_tokens,
                             json_schema=json_schema, effort=effort, thinking=thinking, model=model)
        gen.finish(response, model_hint=model or "")
    return response


def _complete(
    *,
    system: str | list[dict],
    messages: list[dict],
    max_tokens: int,
    json_schema: dict[str, Any] | None,
    effort: str,
    thinking: bool,
    model: str | None,
) -> LLMResponse:
    """`json_schema` goes through `output_config.format` on Claude, which
    guarantees the response parses -- no stripping of code fences, no repair
    prompts. Other providers approximate it; see their clients."""
    client, default_model = get_client()
    model_id = model or default_model

    if isinstance(client, (_ConverseClient, _SageMakerClient)):
        return client.complete(
            model_id=model_id, system=system, messages=messages,
            max_tokens=max_tokens, json_schema=json_schema,
        )

    kwargs: dict[str, Any] = {
        "model": model_id,
        "max_tokens": max_tokens,
        "system": system,
        "messages": messages,
        "output_config": {"effort": effort},
    }
    if thinking:
        # Adaptive thinking must be requested explicitly on the 4.6 family;
        # omitting it runs the model without thinking at all.
        kwargs["thinking"] = {"type": "adaptive"}
    if json_schema is not None:
        kwargs["output_config"]["format"] = {
            "type": "json_schema",
            "schema": json_schema,
        }

    try:
        response = _create_with_transient_retry(client, kwargs)
    except (anthropic.NotFoundError, anthropic.PermissionDeniedError) as exc:
        detail = str(exc).lower()
        if any(hint in detail for hint in _ACCESS_HINTS):
            raise ModelAccessError(
                f"{model_id} is not provisioned for this account.\n"
                "On Bedrock: open the Bedrock console -> Model access, submit the "
                "Anthropic use-case details form, and make sure the account has a "
                "valid payment method (the Marketplace subscription needs one).\n"
                "To keep working while that is pending, set "
                "FINSIGHT_LLM_PROVIDER=anthropic and export ANTHROPIC_API_KEY."
            ) from exc
        raise

    text = "".join(b.text for b in response.content if b.type == "text")

    parsed = None
    if json_schema is not None and text and response.stop_reason != "refusal":
        if response.stop_reason == "max_tokens":
            # Thinking tokens come out of the same max_tokens budget as the
            # response, so a long reasoning pass can leave the JSON unfinished.
            # Without this the failure surfaces as a bare JSONDecodeError
            # ("Expecting value: line 1 column 2"), which says nothing about
            # the actual cause and cost this project a question in one run.
            raise RuntimeError(
                f"{model_id} hit max_tokens ({max_tokens}) before closing the "
                f"JSON response; {response.usage.output_tokens} output tokens "
                "were generated. Raise max_tokens, or lower effort so thinking "
                "consumes less of the budget."
            )
        parsed = json.loads(text)

    return LLMResponse(
        text=text,
        parsed=parsed,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        stop_reason=response.stop_reason,
        model=model_id,
        raw_content=list(response.content),
    )


# --- Bedrock Converse (Amazon Nova) ----------------------------------------

def _converse_system(system: str | list[dict]) -> list[dict]:
    if isinstance(system, str):
        return [{"text": system}]
    # Anthropic-style blocks: keep the text, drop cache_control and friends.
    return [{"text": b["text"]} for b in system if b.get("type", "text") == "text"]


def _converse_messages(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            blocks = [{"text": content}]
        else:
            blocks = [{"text": b["text"]} for b in content if b.get("type") == "text"]
        out.append({"role": m["role"], "content": blocks})
    return out


_JSON_INSTRUCTION = """

Respond with a single JSON object that matches this JSON Schema exactly, and nothing else -- no code fences, no prose before or after it, and do not repeat the schema itself:
"""


def _extract_json(text: str, required: list[str]) -> dict:
    """The model is told to return bare JSON; tolerate a code fence, a stray
    sentence, or an echoed schema around it, since one malformed reply
    otherwise costs a whole training example.

    Candidates are every "{" in the text. The answer object is the first one
    that decodes *and* carries the required keys -- not the last decodable
    object, which for an answer with numeric_claims is the innermost claim.
    """
    text = re.sub(r"```(?:json)?", "", text).strip()
    decoder = json.JSONDecoder()
    fallback = None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if all(k in obj for k in required):
            return obj
        fallback = fallback or obj
    if fallback is None:
        raise json.JSONDecodeError("no JSON object in response", text, 0)
    return fallback


def _normalise(obj: dict, required: list[str]) -> dict:
    """Open-weight teachers occasionally nest the object one level deeper
    ({"answer": {"answer": ..., "answerable": ...}}) or return a string
    field as a list. Unwrap and coerce so downstream code sees the schema."""
    for k in required:
        v = obj.get(k)
        if isinstance(v, dict) and all(r in v for r in required):
            return _normalise(v, required)
    if isinstance(obj.get("answer"), (list, dict)):
        obj["answer"] = json.dumps(obj["answer"], ensure_ascii=False) if isinstance(obj["answer"], dict) else " ".join(map(str, obj["answer"]))
    return obj


class _ConverseClient:
    """Minimal Converse-API adapter presenting the slice of behaviour
    `complete()` needs. Verified against us.amazon.nova-premier-v1:0 with the
    graph's ROUTER_SCHEMA and ANSWER_SCHEMA on 2026-09-13."""

    def __init__(self, client: Any) -> None:
        self._client = client

    def complete(
        self,
        *,
        model_id: str,
        system: str | list[dict],
        messages: list[dict],
        max_tokens: int,
        json_schema: dict[str, Any] | None,
    ) -> LLMResponse:
        # Nova v1 models reject maxTokens above 5k, and the writer asks for
        # 16k only because Claude's thinking shares the budget. Thinking
        # models on Converse (Kimi, gpt-oss) also spend from maxTokens, so a
        # 400-token classification call needs headroom or it never reaches
        # the JSON. Clamp both ends.
        max_tokens = max(min(max_tokens, 5000), 2500)
        system_blocks = _converse_system(system)
        if json_schema is not None:
            system_blocks.append({"text": _JSON_INSTRUCTION + json.dumps(json_schema)})

        try:
            response = self._client.converse(
                modelId=model_id,
                system=system_blocks,
                messages=_converse_messages(messages),
                inferenceConfig={"maxTokens": max_tokens, "temperature": 0.0},
            )
        except self._client.exceptions.AccessDeniedException as exc:
            raise ModelAccessError(
                f"{model_id} is not available to this account in this region: {exc}"
            ) from exc

        blocks = response["output"]["message"]["content"]
        stop = response["stopReason"]
        usage = response["usage"]
        text = "".join(b["text"] for b in blocks if "text" in b)

        parsed = None
        if json_schema is not None:
            if stop == "max_tokens":
                raise RuntimeError(
                    f"{model_id} hit max_tokens ({max_tokens}) before closing the "
                    f"JSON response; {usage['outputTokens']} output tokens."
                )
            required = list(json_schema.get("required", []))
            parsed = _normalise(_extract_json(text, required), required)
            missing = [k for k in required if k not in parsed]
            if missing:
                raise RuntimeError(f"{model_id} JSON response is missing {missing}.")
            text = json.dumps(parsed, ensure_ascii=False)

        return LLMResponse(
            text=text,
            parsed=parsed,
            input_tokens=usage["inputTokens"],
            output_tokens=usage["outputTokens"],
            stop_reason={"end_turn": "end_turn", "max_tokens": "max_tokens"}.get(stop, stop),
            model=model_id,
            raw_content=list(blocks),
        )


# --- SageMaker endpoint (TGI, Messages API) --------------------------------


_XGRAMMAR_UNSUPPORTED = {"enum", "pattern", "minimum", "maximum", "exclusiveMinimum",
                         "exclusiveMaximum", "multipleOf", "minLength", "maxLength",
                         "minItems", "maxItems", "format"}


def _grammar_schema(schema):
    """Copy of the schema without the keywords vLLM 0.8's xgrammar rejects.
    With any of them present vLLM logs a warning and silently falls back to
    outlines (slow first compile). The full schema is still enforced
    client-side by the parser, so dropping e.g. the refusal_reason enum from
    the grammar only widens what the model *may* emit, not what we accept."""
    if isinstance(schema, dict):
        out = {k: _grammar_schema(v) for k, v in schema.items() if k not in _XGRAMMAR_UNSUPPORTED}
        if "enum" in schema and "type" not in out:
            # A bare enum becomes "any string", not "anything".
            out["type"] = "string" if all(isinstance(v, str) for v in schema["enum"]) else "number"
        return out
    if isinstance(schema, list):
        return [_grammar_schema(v) for v in schema]
    return schema


@lru_cache(maxsize=1)
def _llama_tokenizer():
    """For rendering the chat template client-side (LMI's inputs/parameters
    mode takes a prompt string). Same tokenizer the adapter was trained with."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.1-8B-Instruct", token=get_settings().hf_token
    )


class _SageMakerClient:
    """Calls a TGI or LMI/vLLM endpoint through sagemaker-runtime.

    TGI: OpenAI chat-completions shape; `response_format` gives
    grammar-constrained decoding against the schema.
    LMI/vLLM (rolling batch): {"inputs": <rendered chat prompt>,
    "parameters": {...,"guided_json": schema}} -> {"generated_text": ...}.
    """

    # TGI serves with MAX_TOTAL_TOKENS ~10k; leave the prompt its share.
    MAX_OUTPUT = 2048

    def __init__(self, client: Any) -> None:
        self._client = client

    def _complete_triton(self, model_id: str, chat: list[dict], max_tokens: int, json_schema: dict | None) -> LLMResponse:
        """KServe v2 JSON against Triton's vLLM backend. The prompt is the
        rendered chat template; sampling parameters ride along as a JSON
        string tensor. Guided JSON goes through vLLM's `guided_decoding`
        if the backend accepts it; the response is validated either way."""
        tok = _llama_tokenizer()
        prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        sampling: dict[str, Any] = {"max_tokens": max_tokens, "temperature": 0.0}
        if json_schema is not None:
            # The Triton vLLM backend (r25.04) supports guided decoding, but
            # expects the spec as a JSON *string* it json.loads() itself
            # (vllm_backend_utils.py: `GuidedDecodingParams(**json.loads(value))`).
            # A dict there raised inside its parser and surfaced as the
            # misleading "'NoneType' object has no attribute 'lora_name'".
            # Measured without this grammar: 3/20 eval answers were
            # structurally invalid; with TGI's grammar, 0/20. Keep it.
            sampling["guided_decoding"] = json.dumps({"json": _grammar_schema(json_schema)})
        body = {
            "inputs": [
                {"name": "text_input", "shape": [1], "datatype": "BYTES", "data": [prompt]},
                {"name": "sampling_parameters", "shape": [1], "datatype": "BYTES", "data": [json.dumps(sampling)]},
            ]
        }
        raw = self._client.invoke_endpoint(
            EndpointName=model_id,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(body),
        )
        response = json.loads(raw["Body"].read())
        outputs = {o["name"]: o for o in response.get("outputs", [])}
        text = "".join(str(x) for x in outputs.get("text_output", {}).get("data", []))
        in_tokens = len(tok(prompt)["input_ids"])
        out_tokens = len(tok(text)["input_ids"])

        parsed = None
        if json_schema is not None:
            required = list(json_schema.get("required", []))
            parsed = _normalise(_extract_json(text, required), required)
            missing = [k for k in required if k not in parsed]
            if missing:
                raise RuntimeError(f"{model_id} JSON response is missing {missing}.")
            text = json.dumps(parsed, ensure_ascii=False)

        return LLMResponse(
            text=text, parsed=parsed, input_tokens=in_tokens, output_tokens=out_tokens,
            stop_reason="max_tokens" if out_tokens >= max_tokens else "end_turn",
            model=model_id, raw_content=[response],
        )

    def _complete_lmi(self, model_id: str, chat: list[dict], max_tokens: int, json_schema: dict | None) -> LLMResponse:
        tok = _llama_tokenizer()
        prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        params: dict[str, Any] = {"max_new_tokens": max_tokens, "temperature": 0.0, "details": True}
        if json_schema is not None:
            params["guided_json"] = json_schema
        raw = self._client.invoke_endpoint(
            EndpointName=model_id,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps({"inputs": prompt, "parameters": params}),
        )
        response = json.loads(raw["Body"].read())
        details = response.get("details") or {}
        # LMI 0.33 + vLLM 0.8 returns byte-level token pieces joined raw
        # ("ĠParis" for " Paris"). The token list is in details; the
        # tokenizer's inverse mapping recovers the exact text.
        pieces = [t.get("text", "") for t in details.get("tokens", [])]
        if pieces:
            text = tok.convert_tokens_to_string(pieces)
        else:
            text = (response.get("generated_text") or "").replace(chr(0x120), " ").replace(chr(0x10A), chr(10))
        finish = details.get("finish_reason")
        in_tokens = int(details.get("prompt_tokens") or len(tok(prompt)["input_ids"]))
        out_tokens = int(details.get("generated_tokens") or len(tok(text)["input_ids"]))

        parsed = None
        if json_schema is not None:
            if finish == "length":
                raise RuntimeError(f"{model_id} hit max_new_tokens ({max_tokens}) before closing the JSON response.")
            required = list(json_schema.get("required", []))
            parsed = _normalise(_extract_json(text, required), required)
            missing = [k for k in required if k not in parsed]
            if missing:
                raise RuntimeError(f"{model_id} JSON response is missing {missing}.")
            text = json.dumps(parsed, ensure_ascii=False)

        return LLMResponse(
            text=text, parsed=parsed, input_tokens=in_tokens, output_tokens=out_tokens,
            stop_reason={"eos_token": "end_turn", "stop": "end_turn", "length": "max_tokens"}.get(finish, finish or "end_turn"),
            model=model_id, raw_content=[response],
        )

    def complete(
        self,
        *,
        model_id: str,
        system: str | list[dict],
        messages: list[dict],
        max_tokens: int,
        json_schema: dict[str, Any] | None,
    ) -> LLMResponse:
        chat = [{"role": "system", "content": "".join(b["text"] for b in _converse_system(system))}]
        for m in _converse_messages(messages):
            chat.append({"role": m["role"], "content": "".join(b["text"] for b in m["content"])})

        body: dict[str, Any] = {
            "messages": chat,
            "max_tokens": min(max_tokens, self.MAX_OUTPUT),
            "temperature": 0.0,
        }
        settings = get_settings()
        if settings.sagemaker_engine == "vllm":
            return self._complete_lmi(model_id, chat, body["max_tokens"], json_schema)
        if settings.sagemaker_engine == "triton":
            return self._complete_triton(model_id, chat, body["max_tokens"], json_schema)
        if json_schema is not None:
            body["response_format"] = {"type": "json", "value": json_schema}
        adapter = settings.sagemaker_adapter
        if adapter:
            # In TGI's chat-completions API the `model` field selects a LoRA
            # adapter loaded via LORA_ADAPTERS; omitted = base model.
            body["model"] = adapter

        raw = self._client.invoke_endpoint(
            EndpointName=model_id,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(body),
        )
        response = json.loads(raw["Body"].read())
        choice = response["choices"][0]
        text = choice["message"].get("content") or ""
        finish = choice.get("finish_reason")
        usage = response.get("usage") or {}

        parsed = None
        if json_schema is not None:
            if finish == "length":
                raise RuntimeError(
                    f"{model_id} hit max_tokens ({body['max_tokens']}) before closing the JSON response."
                )
            required = list(json_schema.get("required", []))
            parsed = _extract_json(text, required)
            missing = [k for k in required if k not in parsed]
            if missing:
                raise RuntimeError(f"{model_id} JSON response is missing {missing}.")
            text = json.dumps(parsed, ensure_ascii=False)

        return LLMResponse(
            text=text,
            parsed=parsed,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            stop_reason={"stop": "end_turn", "length": "max_tokens", "eos_token": "end_turn"}.get(finish, finish),
            model=model_id,
            raw_content=[choice["message"]],
        )

