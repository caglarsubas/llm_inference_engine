"""OpenAI-compatible request/response schemas (chat completions subset).

Kept narrow on purpose — only the fields we actually serve. Add more as adapters grow.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from .config import settings
from .model_evidence import WorkloadEvaluation
from .registry.artifact import ArtifactIdentity


def _split_trace_value(value) -> list[str] | None:
    """Accept dotted trace fields as arrays or comma-separated strings."""
    if value is None:
        return None

    raw_items = value if isinstance(value, list | tuple | set) else [value]
    items: list[str] = []
    for raw in raw_items:
        for part in str(raw).split(","):
            item = part.strip()
            if item:
                items.append(item)
    return items or None


def _split_unique_trace_value(value) -> list[str] | None:
    items = _split_trace_value(value)
    if items is None:
        return None

    out: list[str] = []
    for item in items:
        if item not in out:
            out.append(item)
    return out


class ToolCallFunction(BaseModel):
    name: str
    # OpenAI sends arguments as a JSON-encoded string, not a parsed object.
    # Keep it as a string so the round-trip stays bit-exact for replay.
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatTextContentPart(BaseModel):
    type: Literal["text"]
    text: str


class ChatImageUrl(BaseModel):
    url: str
    detail: Literal["auto", "low", "high"] | None = None


class ChatImageUrlContentPart(BaseModel):
    type: Literal["image_url"]
    image_url: ChatImageUrl


ChatContentPart = Annotated[
    ChatTextContentPart | ChatImageUrlContentPart,
    Field(discriminator="type"),
]
ChatContent = str | list[ChatContentPart]


def dump_chat_content(content: ChatContent | None):
    """Return OpenAI-compatible chat content for backend request bodies."""
    if isinstance(content, list):
        return [part.model_dump(exclude_none=True) for part in content]
    return content


def chat_content_text(content: ChatContent | None) -> str:
    """Extract only textual content from OpenAI chat content parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(part.text for part in content if isinstance(part, ChatTextContentPart))


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    # Content is optional — assistant messages with only tool_calls have null
    # content, and tool result messages obviously have content but in JSON or
    # plain text form. User messages can also carry OpenAI-style multimodal
    # content parts for VLM backends.
    content: ChatContent | None = None
    # OpenAI extension for reasoning models (o-series, DeepSeek-R1, Nemotron).
    reasoning_content: str | None = None
    # Set on assistant messages that include function/tool invocations.
    tool_calls: list[ToolCall] | None = None
    # Set on tool result messages — references the call this is replying to.
    tool_call_id: str | None = None
    # Optional friendly name used by some toolchains.
    name: str | None = None


class ToolDefinition(BaseModel):
    """OpenAI-style tool definition passed in by the client."""

    type: Literal["function"] = "function"
    function: dict  # {"name": str, "description": str, "parameters": <JSON schema>}


class JSONSchemaSpec(BaseModel):
    """The ``json_schema`` payload of an OpenAI Structured Outputs request.

    ``strict=True`` is the caller asking for *grammar-enforced* decoding rather
    than prompt-level persuasion. Backends that can honour that constrain the
    sampler (llama.cpp compiles the schema to GBNF; vLLM routes it through
    guided decoding). Backends that can't fall back to validate-and-retry —
    see ``GenerationParams.json_schema``.
    """

    # ``schema`` shadows a deprecated ``BaseModel`` classmethod in pydantic v2,
    # which raises at class-construction time. Keep the wire name via alias.
    model_config = ConfigDict(populate_by_name=True)

    name: str = "response"
    description: str | None = None
    json_schema: dict = Field(default_factory=dict, alias="schema")
    strict: bool | None = None


class ResponseFormat(BaseModel):
    """OpenAI ``response_format`` — text, JSON mode, or Structured Outputs."""

    model_config = ConfigDict(populate_by_name=True)

    type: Literal["text", "json_object", "json_schema"] = "text"
    json_schema: JSONSchemaSpec | None = None

    @model_validator(mode="after")
    def _require_schema_payload(self):
        if self.type == "json_schema" and self.json_schema is None:
            raise ValueError("response_format.json_schema is required when type='json_schema'")
        return self

    @property
    def wants_json(self) -> bool:
        return self.type in ("json_object", "json_schema")

    @property
    def schema_payload(self) -> dict | None:
        """The bare JSON Schema, or ``None`` for plain JSON mode."""
        if self.type != "json_schema" or self.json_schema is None:
            return None
        return self.json_schema.json_schema or None


class StreamOptions(BaseModel):
    """OpenAI ``stream_options``.

    ``include_usage`` makes the stream emit one final chunk with an empty
    ``choices`` array and a populated ``usage`` object, immediately before
    ``[DONE]``. Without it a streaming caller has no token counts at all,
    which is why every OpenAI-compatible client asks for it.
    """

    include_usage: bool = False


class TopLogprob(BaseModel):
    token: str
    logprob: float
    bytes: list[int] | None = None


class ChatCompletionTokenLogprob(TopLogprob):
    top_logprobs: list[TopLogprob] = Field(default_factory=list)


class ChoiceLogprobs(BaseModel):
    content: list[ChatCompletionTokenLogprob] | None = None


class AutoEvalSpec(BaseModel):
    """Opt-in auto-eval that runs rubrics against the assistant's response.

    * ``mode="blocking"`` (only valid when ``stream=false``): waits for evals to
      finish, returns verdicts inline on ``ChatCompletionResponse.evals``.
    * ``mode="background"``: returns the chat response immediately and runs
      evals on a fire-and-forget asyncio task; verdicts surface only as
      ``eval.run`` spans (joined back to the chat by candidate_completion_id).
    """

    rubrics: list[str] = Field(..., min_length=1, description="Rubric names, e.g. ['safety', 'helpfulness'].")
    judge_model: str | None = Field(default=None, description="Default judge model for any rubric not overridden in judge_models.")
    judge_models: dict[str, str] | None = Field(
        default=None,
        description=(
            "Per-rubric judge override. Use a fast/cheap model for high-volume rubrics "
            "(e.g. {'safety': 'llama3.2:1b'}) and a stronger one for accuracy-sensitive ones "
            "(e.g. {'correctness': 'llama3.2:3b'}) without forking the spec."
        ),
    )
    expected: str | None = Field(default=None, description="Reference answer — required for rubrics like 'correctness'.")
    mode: Literal["background", "blocking"] = "background"


class IntentMetadata(BaseModel):
    """Optional caller-supplied intent metadata."""

    labels: list[str] | None = None
    label_names: list[str] | None = None
    source: str | None = None
    preclassified: bool | None = None
    classifier_version: str | None = None

    @field_validator("labels", mode="before")
    @classmethod
    def _normalize_labels(cls, value):
        return _split_unique_trace_value(value)

    @field_validator("label_names", mode="before")
    @classmethod
    def _normalize_label_names(cls, value):
        return _split_trace_value(value)


class RequestMetadata(BaseModel):
    """Generic request metadata extensions."""

    intent: IntentMetadata | None = None


TextTask = Literal["chat", "coding", "reasoning", "classification"]
ImageTask = Literal["vision", "ocr"]
RetrievalTask = Literal["english", "multilingual"]


def _generation_default(data: dict) -> str:
    """Pydantic calls this only for an omitted model, after validating task and messages."""
    task = data.get("task")
    if task is None:
        has_image = any(
            isinstance(part, ChatImageUrlContentPart)
            for message in data.get("messages", ())
            if isinstance(message.content, list)
            for part in message.content
        )
        task = "vision" if has_image else "chat"
    return getattr(settings, f"default_{task}_model")


class ChatCompletionRequest(BaseModel):
    messages: list[ChatMessage]
    task: TextTask | ImageTask | None = Field(
        default=None, description="Select a configured default. Omit for automatic text/image selection."
    )
    model: str = Field(default_factory=_generation_default)
    temperature: float | None = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float | None = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int | None = Field(default=40, ge=0)
    max_tokens: int | None = Field(
        default_factory=lambda data: (
            settings.default_reasoning_max_tokens if data.get("task") == "reasoning" else 512
        ),
        ge=1,
    )
    # OpenAI renamed ``max_tokens`` to ``max_completion_tokens`` for chat. Both
    # are accepted; ``_merge_max_tokens`` below collapses them so the rest of
    # the engine keeps reading ``max_tokens``. The onion-python-sdk model
    # gateway still sends ``max_tokens``, so the old name must keep working.
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: list[str] | str | None = None
    seed: int | None = None
    n: int = Field(default=1, ge=1, le=1, description="Only n=1 is served; declared for client compatibility.")
    response_format: ResponseFormat | None = None
    logprobs: bool = False
    top_logprobs: int | None = Field(default=None, ge=0, le=20)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    repetition_penalty: float | None = Field(default=None, gt=0.0, le=2.0)
    logit_bias: dict[str, float] | None = None
    parallel_tool_calls: bool | None = None
    user: str | None = None
    chat_template_kwargs: dict | None = Field(
        default=None,
        description=(
            "Optional OpenAI-compatible chat-template kwargs for upstream servers "
            "that expose model-specific template controls."
        ),
    )
    think: bool | None = Field(
        default=None,
        description=(
            "Whether a reasoning model may think before it answers (Ollama's native "
            "`think`). Omitted keeps the model's own default; false asks for the answer "
            "directly, so thinking cannot spend max_tokens before a fixed-shape answer. "
            "Only ollama_http routes send it today; other adapters ignore it."
        ),
    )
    auto_eval: AutoEvalSpec | None = Field(
        default=None,
        description="Opt-in auto-judge. See AutoEvalSpec.",
    )
    # OpenAI-compatible tool calling. Passed straight through to the backend.
    tools: list[ToolDefinition] | None = None
    tool_choice: str | dict | None = None
    metadata: RequestMetadata | None = Field(
        default=None,
        description="Optional generic request metadata. `metadata.intent` is stamped on spans.",
    )
    # Top-level intent fields are kept for clients that cannot send nested
    # metadata. The preferred request shape is ``metadata.intent``.
    intent_labels: list[str] | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "intent_labels",
            "intent.labels",
        ),
    )
    intent_label_names: list[str] | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "intent_label_names",
            "intent.label_names",
        ),
    )
    intent_source: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "intent_source",
            "intent.source",
        ),
    )
    intent_preclassified: bool | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "intent_preclassified",
            "intent.preclassified",
        ),
    )
    intent_classifier_version: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "intent_classifier_version",
            "intent.classifier_version",
        ),
    )

    @field_validator("intent_labels", mode="before")
    @classmethod
    def _normalize_intent_labels(cls, value):
        return _split_unique_trace_value(value)

    @field_validator("intent_label_names", mode="before")
    @classmethod
    def _normalize_intent_label_names(cls, value):
        return _split_trace_value(value)

    @model_validator(mode="after")
    def _merge_max_tokens(self):
        """Collapse ``max_completion_tokens`` onto ``max_tokens``.

        The newer name wins when both are sent — a client that knows the modern
        field is expressing the more deliberate intent. Omitting both keeps the
        output allowance for the selected task.
        """
        if self.max_completion_tokens is not None:
            self.max_tokens = self.max_completion_tokens
        return self

    @model_validator(mode="after")
    def _check_top_logprobs(self):
        if self.top_logprobs is not None and not self.logprobs:
            raise ValueError("top_logprobs requires logprobs=true")
        return self

    @model_validator(mode="after")
    def _merge_metadata_intent(self):
        intent = self.metadata.intent if self.metadata else None
        if intent is None:
            return self

        if self.intent_labels is None:
            self.intent_labels = intent.labels
        if self.intent_label_names is None:
            self.intent_label_names = intent.label_names
        if self.intent_source is None:
            self.intent_source = intent.source
        if self.intent_preclassified is None:
            self.intent_preclassified = intent.preclassified
        if self.intent_classifier_version is None:
            self.intent_classifier_version = intent.classifier_version
        return self


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: Literal["stop", "length", "tool_calls"] | None = "stop"
    logprobs: ChoiceLogprobs | None = None


class PromptTokensDetails(BaseModel):
    """Breakdown of ``prompt_tokens``.

    ``cached_tokens`` is the count served from a prefix cache instead of being
    prefilled. The engine measures this exactly on the backends that expose it
    (llama.cpp's tracked ``LlamaRAMCache``, MLX's multi-slot cache); backends
    with opaque KV management — vLLM's PagedAttention over HTTP — report 0.
    """

    cached_tokens: int = 0


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_tokens_details: PromptTokensDetails | None = None


class AutoEvalResult(BaseModel):
    """One rubric's verdict, attached to a chat completion in blocking auto-eval mode."""

    rubric: str
    judge_model: str  # the judge that actually ran
    # Set when a resident interchangeable judge ran instead of the one asked for.
    substituted_from_model: str | None = None
    substitution_reason: str | None = None
    verdict: dict  # the Verdict pydantic model dumped to a plain dict
    duration_ms: float
    error: str | None = None  # populated if the judge call itself raised


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    # No default: an unset value must read as null, not as a claim that the
    # request stayed local. Consumers gate residency on this field, and a
    # defaulted "local-inference" would let a path that forgot to set it
    # assert locality it never verified. Every construction site sets it.
    request_key_source: str | None = None
    fallback_from_model: str | None = None
    fallback_from_backend: str | None = None
    fallback_reason: str | None = None
    fallback_error_type: str | None = None
    # Set when the engine served a resident interchangeable model instead of
    # the one requested (``MODEL_SUBSTITUTION_GROUPS``). ``model`` names what
    # actually served; this names what was asked for.
    substituted_from_model: str | None = None
    substitution_reason: str | None = None
    choices: list[ChatCompletionChoice]
    usage: Usage
    evals: list[AutoEvalResult] | None = None


class ToolCallFunctionDelta(BaseModel):
    """Per-chunk fragment of a streamed tool call's function metadata.

    OpenAI streams ``arguments`` as a sequence of partial strings — clients
    concatenate them per ``index``. ``name`` is typically present only in the
    first chunk for a given index.
    """

    name: str | None = None
    arguments: str | None = None


class ToolCallDelta(BaseModel):
    """One streamed tool-call fragment, keyed by ``index`` across chunks."""

    index: int
    id: str | None = None
    type: Literal["function"] | None = None
    function: ToolCallFunctionDelta | None = None


# streaming chunk
class ChatCompletionDelta(BaseModel):
    role: Literal["system", "user", "assistant", "tool"] | None = None
    content: str | None = None
    # OpenAI o-series / DeepSeek-R1 streaming reasoning channel. Mirrors the
    # ``content`` field but carries chain-of-thought text that clients should
    # render separately (or not at all) from the user-facing answer.
    reasoning_content: str | None = None
    tool_calls: list[ToolCallDelta] | None = None


class ChatCompletionChunkChoice(BaseModel):
    index: int = 0
    delta: ChatCompletionDelta
    finish_reason: Literal["stop", "length", "tool_calls"] | None = None
    logprobs: ChoiceLogprobs | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    # No default: an unset value must read as null, not as a claim that the
    # request stayed local. Consumers gate residency on this field, and a
    # defaulted "local-inference" would let a path that forgot to set it
    # assert locality it never verified. Every construction site sets it.
    request_key_source: str | None = None
    fallback_from_model: str | None = None
    fallback_from_backend: str | None = None
    fallback_reason: str | None = None
    fallback_error_type: str | None = None
    # Set when the engine served a resident interchangeable model instead of
    # the one requested (``MODEL_SUBSTITUTION_GROUPS``). ``model`` names what
    # actually served; this names what was asked for.
    substituted_from_model: str | None = None
    substitution_reason: str | None = None
    choices: list[ChatCompletionChunkChoice]
    # Populated only on the final chunk, and only when the caller asked via
    # ``stream_options={"include_usage": true}``. Every other chunk carries
    # ``null`` here, matching OpenAI's wire behaviour.
    usage: Usage | None = None


# --- /v1/completions (legacy) ------------------------------------------------


class CompletionRequest(BaseModel):
    """OpenAI-compatible legacy completions request — bypasses chat templates.

    Use this when the chat-template wrapping ``/v1/chat/completions`` applies
    is wrong for your workload (custom prompt formats, base models, raw
    text-in-text-out generation).
    """

    task: TextTask | None = None
    model: str = Field(default_factory=_generation_default)
    prompt: str | list[str]
    temperature: float | None = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float | None = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int | None = Field(default=40, ge=0)
    max_tokens: int | None = Field(
        default_factory=lambda data: (
            settings.default_reasoning_max_tokens if data.get("task") == "reasoning" else 128
        ),
        ge=1,
    )
    stop: list[str] | str | None = None
    seed: int | None = None
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    repetition_penalty: float | None = Field(default=None, gt=0.0, le=2.0)
    logit_bias: dict[str, float] | None = None
    user: str | None = None


class CompletionChoice(BaseModel):
    text: str
    index: int = 0
    finish_reason: Literal["stop", "length"] | None = "stop"


class CompletionResponse(BaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int
    model: str
    # No default: an unset value must read as null, not as a claim that the
    # request stayed local. Consumers gate residency on this field, and a
    # defaulted "local-inference" would let a path that forgot to set it
    # assert locality it never verified. Every construction site sets it.
    request_key_source: str | None = None
    fallback_from_model: str | None = None
    fallback_from_backend: str | None = None
    fallback_reason: str | None = None
    fallback_error_type: str | None = None
    # Set when the engine served a resident interchangeable model instead of
    # the one requested (``MODEL_SUBSTITUTION_GROUPS``). ``model`` names what
    # actually served; this names what was asked for.
    substituted_from_model: str | None = None
    substitution_reason: str | None = None
    choices: list[CompletionChoice]
    usage: Usage


# --- /v1/embeddings ---------------------------------------------------------


class EmbeddingRequest(BaseModel):
    task: RetrievalTask = "english"
    model: str = Field(default_factory=lambda data: (
        settings.default_multilingual_embedding_model if data.get("task") == "multilingual"
        else settings.default_embedding_model
    ))
    # OpenAI accepts a single string or a list of strings — we normalise to
    # list[str] in the route handler.
    input: str | list[str]
    encoding_format: Literal["float"] = "float"


class EmbeddingObject(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: list[float]


class EmbeddingResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[EmbeddingObject]
    model: str
    # No default: an unset value must read as null, not as a claim that the
    # request stayed local. Consumers gate residency on this field, and a
    # defaulted "local-inference" would let a path that forgot to set it
    # assert locality it never verified. Every construction site sets it.
    request_key_source: str | None = None
    fallback_from_model: str | None = None
    fallback_from_backend: str | None = None
    fallback_reason: str | None = None
    fallback_error_type: str | None = None
    usage: Usage


# --- /v1/rerank --------------------------------------------------------------


class RerankRequest(BaseModel):
    """Cohere/Jina-shaped rerank — query + documents → relevance-ranked indices.

    Implemented via embedding cosine-similarity (no dedicated cross-encoder
    needed). Quality scales with the embedding model: drop a real embedding
    GGUF (bge / nomic / e5) into the model store for production retrieval.
    """

    task: RetrievalTask = "english"
    model: str = Field(default_factory=lambda data: (
        settings.default_multilingual_rerank_model if data.get("task") == "multilingual"
        else settings.default_rerank_model
    ))
    query: str
    documents: list[str] = Field(..., min_length=1)
    top_n: int | None = Field(default=None, ge=1, description="Truncate to top N results; None = return all.")
    return_documents: bool = Field(default=False, description="Echo document text alongside the score.")


class RerankResult(BaseModel):
    index: int
    relevance_score: float
    document: str | None = None


class RerankResponse(BaseModel):
    id: str
    object: Literal["rerank"] = "rerank"
    created: int
    model: str
    # No default: an unset value must read as null, not as a claim that the
    # request stayed local. Consumers gate residency on this field, and a
    # defaulted "local-inference" would let a path that forgot to set it
    # assert locality it never verified. Every construction site sets it.
    request_key_source: str | None = None
    results: list[RerankResult]
    usage: Usage


# --- /tokenize, /detokenize --------------------------------------------------


class TokenizeRequest(BaseModel):
    """vLLM/TGI-shaped tokenizer probe.

    Either ``prompt`` (raw text) or ``messages`` (run through the model's chat
    template first) — exactly one. Lets a client size a request against the
    model's real context window before paying for a rejected generation.
    """

    model: str = Field(default_factory=lambda: settings.default_tokenizer_model)
    prompt: str | None = None
    messages: list[ChatMessage] | None = None
    add_special_tokens: bool = True

    @model_validator(mode="after")
    def _exactly_one_input(self):
        if (self.prompt is None) == (self.messages is None):
            raise ValueError("provide exactly one of 'prompt' or 'messages'")
        return self


class TokenizeResponse(BaseModel):
    count: int
    max_model_len: int | None = None
    tokens: list[int]
    model: str


class DetokenizeRequest(BaseModel):
    model: str = Field(default_factory=lambda: settings.default_tokenizer_model)
    tokens: list[int]


class DetokenizeResponse(BaseModel):
    prompt: str
    model: str


class ModelInfo(BaseModel):
    id: str
    endpoint: str | None = Field(default=None, exclude_if=lambda value: value is None)
    tasks: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str = "local"
    # extension fields (non-standard but useful)
    size_bytes: int = 0
    # Promoted from ModelCatalogEntry so the standard /v1/models entry carries
    # the one capability every client needs to size a request.
    context_length: int | None = None
    max_model_len: int | None = None
    backend: str = "llama_cpp"
    format: str = "gguf"
    model_path: str | None = None
    request_key_source: str = "local-inference"
    # Capability hints for clients (model registry, UI badges).
    # ``reasoning``/``thinking`` mean the underlying model emits private chain
    # of thought; the engine strips it into a separate channel before clients
    # see it. ``tool_calling_mode`` reflects what the engine *delivers* —
    # always ``"native"`` for chat-capable adapters because vendor XML is
    # normalized server-side. Adapters with no tool plumbing at all surface
    # ``"unsupported"``.
    reasoning: bool | None = None
    thinking: bool | None = None
    thinking_level: Literal["low", "med", "high"] | None = None
    tool_calling_mode: Literal["native", "unsupported"] | None = None


class UnavailableModel(BaseModel):
    """A manifest the engine knows about but cannot serve.

    Two reason families:

    * **Registry skip** — the manifest was rejected at parse time
      (``no_local_model_layer`` for cloud-only entries, ``missing_blob``,
      ``unreadable_manifest``).  ``backend`` is ``"none"`` because no
      adapter was attempted.
    * **Load probe failure** — llama.cpp can't open the GGUF (typically
      because the architecture isn't supported by the bundled
      ``llama-cpp-python``).  ``reason`` carries the exception class name,
      ``detail`` carries the first line of its message.

    Surfaced in ``ModelList.unavailable`` so clients (and operators
    eyeballing ``/v1/models``) can see *why* a model is missing instead
    of getting a 500 on first chat call. ``/v1/models.data`` also uses
    this shape for declared-but-offline catalog entries, preserving their
    benchmark metadata so harnesses can distinguish endpoint availability
    from strict image/JSON readiness.
    """

    id: str
    reason: str
    detail: str = ""
    backend: str = "none"
    format: str = "gguf"
    available: Literal[False] = False
    upstream_reachable: bool | None = None
    availability_status: str | None = None
    availability_detail: str | None = None
    provider: str | None = None
    registry: str | None = None
    namespace: str | None = None
    endpoint: str | None = None
    model_path: str | None = None
    upstream_model_id: str | None = None
    request_key_source: str | None = None
    size_bytes: int | None = None
    modality: str | None = None
    supports_images: bool | None = None
    context_length: int | None = None
    max_image_size: str | None = None
    max_image_side_px: int | None = None
    max_image_pixels: int | None = None
    supports_json_mode: bool | None = None
    supports_strict_image_json: bool | None = None
    strict_image_json_status: str | None = None
    strict_image_json_checked_at: str | None = None
    strict_image_json_detail: str | None = None
    family: str | None = None
    profile: str | None = None
    parameter_count_b: float | None = None
    open_weight: bool | None = None
    proprietary: bool | None = None
    commercial_use: str | bool | None = None
    benchmark_only: bool | None = None
    download_status: str | None = None
    local_snapshot_path: str | None = None


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelInfo]
    # Empty for clients that pre-date this field — fully backwards-compatible
    # with the previous schema (additional pydantic field with a default).
    unavailable: list[UnavailableModel] = Field(default_factory=list)


class ModelCatalogEntry(BaseModel):
    """Machine-readable operator catalog for benchmark and UI clients."""

    id: str
    artifact_identity: ArtifactIdentity | None = None
    workload_evaluations: list[WorkloadEvaluation] = Field(default_factory=list)
    object: Literal["model"] = "model"
    available: Literal[True] = True
    upstream_reachable: bool | None = True
    availability_status: str = "available"
    availability_detail: str | None = None
    provider: str = "local"
    backend: str = "llama_cpp"
    format: str = "gguf"
    registry: str = ""
    namespace: str = ""
    endpoint: str | None = None
    tasks: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)
    model_path: str | None = None
    upstream_model_id: str | None = None
    request_key_source: str = "local-inference"
    size_bytes: int = 0
    modality: str | None = None
    supports_images: bool | None = None
    context_length: int | None = None
    max_image_size: str | None = None
    max_image_side_px: int | None = None
    max_image_pixels: int | None = None
    supports_json_mode: bool | None = None
    supports_strict_image_json: bool | None = None
    strict_image_json_status: str | None = None
    strict_image_json_checked_at: str | None = None
    strict_image_json_detail: str | None = None
    family: str | None = None
    profile: str | None = None
    parameter_count_b: float | None = None
    open_weight: bool | None = None
    proprietary: bool | None = None
    commercial_use: str | bool | None = None
    benchmark_only: bool | None = None
    download_status: str | None = None
    local_snapshot_path: str | None = None


class ModelCatalog(BaseModel):
    object: Literal["model_catalog"] = "model_catalog"
    data: list[ModelCatalogEntry]
    unavailable: list[UnavailableModel] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Responses API (/v1/responses)
#
# A stateless subset. The engine stores nothing between requests, so the
# stateful half of the API (``store``, ``previous_response_id``, background
# runs) is refused with a typed error rather than accepted and ignored —
# a client that believes its turn was persisted would build a broken thread
# on top of a lie. ``api/responses.py`` translates these onto the chat models
# so the priced request spine stays the single implementation.
# ---------------------------------------------------------------------------


class ResponsesContentPart(BaseModel):
    # ``output_text`` is accepted on input because that is what a caller gets
    # back in ``output`` — echoing a prior turn into ``input`` is the stateless
    # way to continue a conversation without ``previous_response_id``.
    type: Literal["input_text", "output_text"]
    text: str = ""


class ResponsesInputMessage(BaseModel):
    type: Literal["message"] = "message"
    # ``developer`` is the Responses spelling of ``system``.
    role: Literal["system", "developer", "user", "assistant"]
    content: str | list[ResponsesContentPart]


class ResponsesTextFormat(BaseModel):
    type: Literal["text", "json_object"] = "text"


class ResponsesTextConfig(BaseModel):
    format: ResponsesTextFormat | None = None


class ResponsesRequest(BaseModel):
    task: TextTask | None = None
    model: str = Field(default_factory=_generation_default)
    input: str | list[ResponsesInputMessage]
    # Prepended as a system turn. OpenAI documents this as replacing prior
    # instructions when continuing a stored response; with no stored state
    # there is nothing to replace.
    instructions: str | None = None
    max_output_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    stream: bool = False
    text: ResponsesTextConfig | None = None
    metadata: dict[str, str] | None = None
    user: str | None = None
    # Refused, not served. Declared so the refusal is a typed 400 naming the
    # parameter instead of a silent drop by pydantic's default extra="ignore".
    store: bool = False
    previous_response_id: str | None = None
    background: bool = False


class ResponsesOutputText(BaseModel):
    type: Literal["output_text"] = "output_text"
    text: str
    annotations: list[dict] = Field(default_factory=list)


class ResponsesOutputMessage(BaseModel):
    type: Literal["message"] = "message"
    id: str
    status: Literal["completed", "incomplete"] = "completed"
    role: Literal["assistant"] = "assistant"
    content: list[ResponsesOutputText]


class ResponsesUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class ResponsesIncompleteDetails(BaseModel):
    reason: str


class ResponsesResponse(BaseModel):
    id: str
    object: Literal["response"] = "response"
    created_at: int
    model: str
    status: Literal["completed", "incomplete"] = "completed"
    output: list[ResponsesOutputMessage]
    usage: ResponsesUsage
    incomplete_details: ResponsesIncompleteDetails | None = None
    instructions: str | None = None
    metadata: dict[str, str] | None = None
    # Same engine extension fields the other response models carry, so
    # provenance reads identically whichever endpoint served the request.
    # No default: an unset value must read as null, not as a claim that the
    # request stayed local. Consumers gate residency on this field, and a
    # defaulted "local-inference" would let a path that forgot to set it
    # assert locality it never verified. Every construction site sets it.
    request_key_source: str | None = None
    fallback_from_model: str | None = None
    fallback_from_backend: str | None = None
    fallback_reason: str | None = None
    fallback_error_type: str | None = None
    substituted_from_model: str | None = None
    substitution_reason: str | None = None
