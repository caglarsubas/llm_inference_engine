"""Backend-agnostic adapter interface.

Every inference backend (llama.cpp, MLX-LM, vLLM, …) implements this same
contract. The API layer only knows about `InferenceAdapter` — never about a
specific backend. This is the seam that lets us swap engines without touching
the API or the registry.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass

from ..cancellation import Cancellation
from ..registry import ModelDescriptor
from ..schemas import ChatMessage


@dataclass
class GenerationParams:
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 40
    max_tokens: int = 512
    stop: list[str] | None = None
    seed: int | None = None
    json_mode: bool = False
    # Structured Outputs. ``json_schema`` is the bare JSON Schema the response
    # must satisfy; ``json_schema_strict`` is the caller demanding enforcement
    # rather than best-effort. Backends that can constrain the sampler do
    # (llama.cpp compiles GBNF from the schema, vLLM routes it through guided
    # decoding); those that can't leave enforcement to the route layer, which
    # validates and retries. ``json_mode`` stays true whenever a schema is set
    # so existing JSON-repair paths keep applying.
    json_schema: dict | None = None
    json_schema_name: str = "response"
    json_schema_strict: bool = False
    # OpenAI-compatible tool calling. Passed straight through to the backend
    # when supported. Adapters that don't support tools (mlx-lm) ignore these.
    tools: list[dict] | None = None
    tool_choice: str | dict | None = None
    parallel_tool_calls: bool | None = None
    chat_template_kwargs: dict | None = None
    # Sampling extensions. ``None`` means "don't send it" so each backend keeps
    # its own default rather than us imposing OpenAI's.
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    logprobs: bool = False
    top_logprobs: int | None = None
    # Whether a reasoning model may think before it answers. ``None`` leaves
    # the model's own default. ``False`` asks for the answer directly, which a
    # caller with a small token budget and a fixed output shape needs: thinking
    # otherwise spends ``max_tokens`` before the answer starts. Only
    # ``ollama_http`` sends it today (native ``think``); other adapters ignore it.
    think: bool | None = None


@dataclass
class StreamChunk:
    text: str
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    # OpenAI-style streamed tool-call deltas. Each entry has at minimum
    # ``index``; ``id``/``type``/``function.name`` typically only appear in the
    # first chunk for that index, while ``function.arguments`` arrives in
    # fragments that get concatenated per index. ``None`` when the chunk
    # carries only text.
    tool_call_deltas: list[dict] | None = None
    # OpenAI-shaped per-token logprob entries for this chunk, when the caller
    # requested them and the backend can produce them.
    logprobs: list[dict] | None = None
    # A distinct upstream reasoning channel; None when the backend only emits text.
    reasoning_content: str | None = None


@dataclass
class GenerationResult:
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    # Set when the model returned OpenAI-style tool calls. None when not
    # supported by the backend or when the model didn't invoke any tools.
    tool_calls: list[dict] | None = None
    # Reasoning text stripped from ``text`` by the backend itself (e.g. when
    # llama.cpp grammars start parsing ``<think>`` natively). Most adapters
    # leave this ``None`` and let the chat-layer normalizer split it out.
    reasoning_content: str | None = None
    # Prompt tokens served from a prefix cache rather than prefilled. Reported
    # by backends that can measure it; 0 elsewhere. Surfaces to clients as
    # ``usage.prompt_tokens_details.cached_tokens``.
    cached_tokens: int = 0
    # OpenAI-shaped ``logprobs.content`` entries, when requested.
    logprobs: list[dict] | None = None


@dataclass
class EmbeddingResult:
    """One embedding vector per input string, in request order."""

    embeddings: list[list[float]]
    prompt_tokens: int


class EmbeddingsNotSupportedError(NotImplementedError):
    """Raised by adapters that don't implement the embeddings API.

    The route catches this and returns HTTP 501 with the backend name so the
    caller can pick a backend that does (e.g. drop a llama.cpp embedding model
    next to the MLX chat model).
    """


class TokenizationNotSupportedError(NotImplementedError):
    """Raised by adapters with no local tokenizer to expose.

    HTTP-proxy adapters (vLLM, Ollama, OpenRouter) don't hold the vocabulary
    themselves; the route maps this to HTTP 501 the same way embeddings do.
    """


class ContextLengthExceededError(Exception):
    """The request's prompt (plus any forced generation) does not fit the
    model's context window.

    Backends translate their native overflow error — e.g. llama.cpp's
    ``ValueError: Requested tokens (N) exceed context window of M`` — into this
    typed exception so the API layer can answer with a deterministic
    ``400 context_length_exceeded`` instead of an opaque ``500``. Clients then
    branch on the error type rather than heuristically pattern-matching 500s
    after a big tool result.
    """

    def __init__(
        self,
        message: str = "",
        *,
        requested_tokens: int | None = None,
        context_window: int | None = None,
        backend: str = "",
    ) -> None:
        self.requested_tokens = requested_tokens
        self.context_window = context_window
        self.backend = backend
        if not message:
            if requested_tokens is not None and context_window is not None:
                message = (
                    f"This model's maximum context length is {context_window} tokens, "
                    f"but the request needs {requested_tokens}. Shorten the prompt or "
                    f"the prior tool results."
                )
            else:
                message = "The request exceeds the model's maximum context length."
        super().__init__(message)

    def error_detail(self) -> dict:
        """OpenAI-style error payload for the FastAPI ``detail`` field, so
        clients can read ``detail.type == 'context_length_exceeded'``."""
        detail: dict = {
            "message": str(self),
            "type": "context_length_exceeded",
            "code": "context_length_exceeded",
            "param": "messages",
        }
        if self.requested_tokens is not None:
            detail["requested_tokens"] = self.requested_tokens
        if self.context_window is not None:
            detail["context_window"] = self.context_window
        return detail


class GenerationTimeoutError(Exception):
    """A backend generation call exceeded the server-side deadline.

    HTTP-backed adapters can enforce this by closing the upstream request.
    Local blocking native calls may not be interruptible, so the route layer
    only maps this typed error when an adapter can raise it honestly.
    """

    def __init__(
        self,
        message: str = "",
        *,
        timeout_seconds: float | None = None,
        backend: str = "",
        model: str = "",
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.backend = backend
        self.model = model
        if not message:
            if timeout_seconds and timeout_seconds > 0:
                message = (
                    f"Generation exceeded the server-side timeout of "
                    f"{timeout_seconds:g} seconds."
                )
            else:
                message = "Generation exceeded the server-side timeout."
        super().__init__(message)

    def error_detail(self) -> dict:
        detail: dict = {
            "message": str(self),
            "type": "generation_timeout",
            "code": "generation_timeout",
            "param": "messages",
        }
        if self.timeout_seconds is not None:
            detail["timeout_seconds"] = self.timeout_seconds
        if self.backend:
            detail["backend"] = self.backend
        if self.model:
            detail["model"] = self.model
        return detail


class UpstreamGenerationError(Exception):
    """An HTTP-backed generation upstream failed before producing a response.

    Adapters raise this for upstream 4xx/5xx responses and network failures so
    API routes can return bounded, typed 502 payloads instead of opaque 500s.
    """

    def __init__(
        self,
        message: str = "",
        *,
        error_type: str = "upstream_error",
        upstream_status_code: int | None = None,
        backend: str = "",
        model: str = "",
        detail: str = "",
    ) -> None:
        self.error_type = error_type
        self.upstream_status_code = upstream_status_code
        self.backend = backend
        self.model = model
        self.detail = detail
        if not message:
            if upstream_status_code is not None:
                message = f"Upstream generation request returned HTTP {upstream_status_code}."
            else:
                message = "Upstream generation request failed."
        super().__init__(message)

    def error_detail(self) -> dict:
        detail: dict = {
            "message": str(self),
            "type": self.error_type,
            "code": self.error_type,
            "param": "messages",
        }
        if self.upstream_status_code is not None:
            detail["upstream_status_code"] = self.upstream_status_code
        if self.backend:
            detail["backend"] = self.backend
        if self.model:
            detail["model"] = self.model
        if self.detail:
            detail["detail"] = self.detail
        return detail


# Floor for the per-model context clamp. A model whose trained context is below
# this (rare for chat GGUFs) still loads at its own size; the floor only guards
# against a bogus/zero trained context collapsing the window to nothing.
_MIN_N_CTX = 512


def effective_n_ctx(requested: int, n_ctx_train: int) -> int:
    """Clamp the configured context ceiling to what the model supports.

    ``settings.n_ctx`` is a *ceiling* (default 32768), not a fixed size. The
    actual KV cache is sized to ``min(requested, n_ctx_train)`` so:

    * a long-context model (Nemotron, Qwen3) gets the full ceiling rather than
      the legacy 8192 that was truncating reasoning answers mid-table;
    * a short-context model (e.g. an 8192-trained GGUF) keeps its own size —
      no wasted KV memory, no RoPE-extrapolation past the trained window.

    ``n_ctx_train <= 0`` means "unknown" (probe missed / upstream didn't say),
    so we fall back to the requested ceiling unchanged. A small floor keeps a
    bogus zero from collapsing the window.

    This lives on the base class because it is not a llama.cpp fact: any
    backend that gets to choose a KV-cache size owes callers the same answer
    for the same model. ``ollama_http`` sends it as ``options.num_ctx``.
    """
    if n_ctx_train and n_ctx_train > 0:
        return max(min(requested, n_ctx_train), _MIN_N_CTX)
    return requested


class InferenceAdapter(ABC):
    """Abstract base for all inference backends."""

    backend_name: str = "abstract"
    request_key_source: str = "local-inference"
    # A PRIOR, not a guarantee. True when the backend SOFTWARE constrains
    # decoding to a JSON Schema rather than merely being asked for JSON —
    # llama.cpp via GBNF, vLLM via guided decoding, and HTTP upstreams that
    # implement Structured Outputs themselves.
    #
    # It is a claim about a backend CLASS, and a class cannot know which
    # RELEASE a given endpoint is running: an Ollama older than the shim's
    # json_schema support accepts the key, ignores it, and answers in prose.
    # `structured_output_capability` therefore treats this as the starting
    # belief and demotes a deployment that is observed emitting non-JSON.
    # Nothing promotes: a lucky conforming answer is not evidence of a grammar.
    supports_structured_outputs: bool = False

    # Can an in-flight generation actually be STOPPED by cancelling the await?
    #
    # True for adapters that await a socket: cancellation closes the upstream
    # request and the work really ends. False for adapters that run blocking
    # native code in a worker thread — cancelling the await abandons the
    # RESULT, but the thread keeps computing, so the resource stays busy and a
    # timeout raised on its behalf would be a claim the mechanism cannot back.
    #
    # The route uses this to decide whether it may impose a total-elapsed
    # deadline. Conservative default: an adapter opts in only when its own
    # implementation makes the promise true.
    generation_is_cancellable: bool = False

    # Shared context-window clamp. Exposed on the class so every adapter —
    # and ``/v1/models``, which reports the result as ``max_model_len`` —
    # computes the effective window the same way.
    _effective_n_ctx = staticmethod(effective_n_ctx)

    def deployment_id(self) -> str:
        """Identify this DEPLOYMENT for capability observations.

        Defaults to the backend name, which is right for adapters that serve a
        single in-process model. Adapters talking to a remote server must
        include the endpoint: two hosts can run different releases with
        different capabilities behind one adapter class.
        """
        return self.backend_name

    @abstractmethod
    async def load(self, descriptor: ModelDescriptor) -> None: ...

    @abstractmethod
    async def unload(self) -> None: ...

    @abstractmethod
    async def generate(
        self,
        messages: Iterable[ChatMessage],
        params: GenerationParams,
        cancel: Cancellation | None = None,
    ) -> GenerationResult: ...

    @abstractmethod
    async def stream(
        self,
        messages: Iterable[ChatMessage],
        params: GenerationParams,
        cancel: Cancellation | None = None,
    ) -> AsyncIterator[StreamChunk]: ...

    async def embed(self, inputs: list[str]) -> EmbeddingResult:
        """Compute embedding vectors for a batch of input strings.

        Adapters that don't implement embeddings raise ``EmbeddingsNotSupportedError``.
        The default implementation lives on the ABC (rather than being abstract)
        so subclasses don't need to override it just to declare unsupport.
        """
        raise EmbeddingsNotSupportedError(self.backend_name)

    async def complete(
        self,
        prompt: str,
        params: GenerationParams,
        cancel: Cancellation | None = None,
    ) -> GenerationResult:
        """Run text-in-text-out completion on a raw prompt.

        Bypasses the chat template ``generate()`` would apply — useful for
        non-chat workloads, prompt-template overrides, and the legacy
        ``/v1/completions`` endpoint. Default implementation routes through
        ``generate()`` with a single user-role message wrapping the prompt;
        adapters that have a true raw-completion API override this.
        """
        # Default fallback — most backends should override for a real raw path.
        return await self.generate(
            [ChatMessage(role="user", content=prompt)], params, cancel=cancel
        )

    @property
    def last_cached_prompt_tokens(self) -> int:
        """Prompt tokens reused from the prefix cache on the most recent call.

        Reads the optional per-adapter introspection surface uniformly so the
        API layer doesn't have to branch per backend. Adapters with no prefix
        cache — or with an opaque one, like vLLM's PagedAttention behind
        HTTP — report 0, which is honest rather than absent.
        """
        if not getattr(self, "prefix_cache_enabled", False):
            return 0
        return max(0, int(getattr(self, "prefix_cache_last_overlap_tokens", 0) or 0))

    def tokenize(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        """Return the model's token ids for ``text``.

        Only backends that hold the vocabulary in-process can answer this.
        """
        raise TokenizationNotSupportedError(self.backend_name)

    def format_chat_prompt(self, messages: Iterable[ChatMessage]) -> str:
        """Render ``messages`` through the model's chat template.

        Used by ``/tokenize`` so a message-shaped count includes the template
        overhead that generation would actually pay — the part callers
        underestimate. Backends whose templating happens out of process raise.
        """
        raise TokenizationNotSupportedError(self.backend_name)

    def detokenize(self, tokens: list[int]) -> str:
        raise TokenizationNotSupportedError(self.backend_name)

    @property
    def max_model_len(self) -> int | None:
        """The loaded model's context window, when the backend knows it."""
        return None

    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @property
    @abstractmethod
    def loaded_model(self) -> ModelDescriptor | None: ...
