from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


CERTIFIED_MODEL_WORKLOAD_SURFACE = "onion-model-plane-workload-v1"


TaskModelId = Annotated[str, Field(min_length=1, pattern=r"^\S+$")]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    media_image_worker_port: int | None = Field(default=None, ge=1, le=65535)
    media_video_worker_port: int | None = Field(default=None, ge=1, le=65535)
    media_worker_token_file: Path | None = None

    ollama_models_dir: Path = Field(
        default=Path.home() / ".cache" / "inference_engine" / "ollama",
        description="Root of the Ollama-format model store (contains 'manifests' and 'blobs').",
    )
    mlx_models_dir: Path = Field(
        default=Path.home() / ".cache" / "inference_engine" / "mlx",
        description="Directory holding MLX-format model directories (HF-style safetensors).",
    )
    vllm_models_file: Path = Field(
        default=Path(".vllm_models.json"),
        description=(
            "JSON config mapping engine model ids to vLLM endpoints. Empty / "
            "missing file means no vLLM-served models. Format: see "
            ".vllm_models.example.json."
        ),
    )
    vllm_demanded_models_file: Path = Field(
        default=Path(".vllm_models.demanded.json"),
        description=(
            "Catalog-only vLLM demand manifest. Entries not present in "
            "VLLM_MODELS_FILE are reported under /v1/models*.unavailable as "
            "demanded_not_configured so benchmark clients can distinguish "
            "operator backlog from unknown ids. Missing file means no demand "
            "is advertised, which is the right default: this used to point at "
            ".vllm_models.demanded.example.json, so every deployment that "
            "never set it advertised the shipped 64-entry sample as its own "
            "backlog. Seed a real one from that example when the backlog is "
            "genuinely yours."
        ),
    )
    hf_vlm_models_dir: Path = Field(
        default=Path.home() / ".cache" / "inference_engine" / "hf-vlm",
        description=(
            "Directory holding Hugging Face VLM snapshots materialized by "
            "scripts/download_vlm_models.py. Demand-only vLLM catalog entries "
            "use this to distinguish downloaded_but_not_served from missing "
            "acquisition work."
        ),
    )
    openrouter_models_file: Path = Field(
        default=Path(".openrouter_models.json"),
        description=(
            "JSON config mapping engine model ids to OpenRouter model ids. "
            "Entries are admitted only when they are open-weight, "
            "non-proprietary, and larger than OPENROUTER_MIN_PARAMETER_COUNT_B."
        ),
    )
    openrouter_api_key: str = Field(
        default="",
        description="OpenRouter bearer token. Keep it in ignored runtime env only.",
    )
    openrouter_endpoint: str = Field(
        default="https://openrouter.ai/api",
        description="OpenRouter OpenAI-compatible base URL before /v1.",
    )
    openrouter_min_parameter_count_b: float = Field(
        default=50.0,
        ge=0.0,
        description="Minimum parameter count, in billions, for OpenRouter routing.",
    )
    openrouter_http_referer: str = Field(
        default="",
        description="Optional OpenRouter HTTP-Referer attribution header.",
    )
    openrouter_app_title: str = Field(
        default="llm-inference-engine",
        description="Optional OpenRouter X-Title attribution header.",
    )
    openrouter_fallback_enabled: bool = Field(
        default=True,
        description=(
            "When a configured local backend fails during generation, retry the "
            "request on an OpenRouter-backed model when one is available."
        ),
    )
    openrouter_fallback_model: str = Field(
        default="",
        description=(
            "Optional explicit OpenRouter fallback model id exposed by this "
            "engine, e.g. 'llama-3.1-70b-instruct:openrouter'. Empty means "
            "derive '<requested-name>:openrouter' from the failed model."
        ),
    )
    openrouter_fallback_backends: str = Field(
        default="llama_cpp,ollama_http,vllm",
        description=(
            "Comma-separated backend_name values eligible for OpenRouter "
            "fallback after timeout or backend error."
        ),
    )
    vllm_upstream_probe_timeout_seconds: float = Field(
        default=1.0,
        ge=0.05,
        description=(
            "Timeout for checking a configured vLLM/OpenAI-compatible upstream's "
            "/v1/models endpoint before exposing it in /v1/models.data."
        ),
    )
    vllm_upstream_probe_ttl_seconds: float = Field(
        default=30.0,
        ge=0.0,
        description=(
            "How long to cache vLLM upstream reachability checks. Set to 0 to "
            "probe on every /v1/models or cold model resolution."
        ),
    )
    openrouter_upstream_probe_timeout_seconds: float = Field(
        default=8.0,
        ge=0.05,
        description=(
            "Timeout for the OpenRouter /v1/models catalog probe. Kept separate "
            "from VLLM_UPSTREAM_PROBE_TIMEOUT_SECONDS because OpenRouter's shared "
            "catalog is a public network hop with second-scale latency, so the "
            "tight local-vLLM timeout flapped availability (issue #36)."
        ),
    )
    openrouter_upstream_probe_ttl_seconds: float = Field(
        default=60.0,
        ge=0.0,
        description=(
            "How long a fetched OpenRouter catalog is reused before the next "
            "refresh. One catalog fetch answers every configured OpenRouter "
            "descriptor for this window instead of one fetch per model. Set to 0 "
            "to refetch on every /v1/models or cold model resolution."
        ),
    )
    openrouter_last_known_good_seconds: float = Field(
        default=900.0,
        ge=0.0,
        description=(
            "Grace window during which a transient OpenRouter catalog failure "
            "(timeout, connection error, 5xx) keeps serving the last successful "
            "catalog instead of pruning every configured model to "
            "model_not_found. Protects long benchmark runs from catalog churn "
            "(issues #36, #37). Set to 0 to prune on the first failure."
        ),
    )
    ollama_http_endpoint: str = Field(
        default="",
        description=(
            "Base URL of an Ollama server used as a fallback runtime for "
            "GGUF architectures the bundled llama-cpp-python can't load "
            "(e.g. gemma4, qwen3.6, ministral-3 — anything Ollama's ggml "
            "fork supports but our wheel doesn't yet). Empty string disables "
            "the fallback; the engine then marks unsupported models as "
            "'unavailable' rather than routing them. Whether it is consulted "
            "before or after local llama.cpp is PREFER_OLLAMA_HTTP_OVER_GGUF."
        ),
    )
    prefer_ollama_http_over_gguf: bool = Field(
        default=True,
        description=(
            "Consult the Ollama HTTP registry BEFORE the local GGUF/MLX "
            "sources, making it the primary serving backend.\n\n"
            "It was introduced as a fallback on the premise that whatever "
            "llama.cpp can load should stay in-process for the latency win. "
            "That premise inverted: Ollama's ggml fork tracks new "
            "architectures far ahead of the llama-cpp-python wheel, so on a "
            "current model set the bundled wheel opens a small minority of "
            "the store and 'fallback' describes almost all traffic. Ordering "
            "it last then costs a per-model load probe to reach the backend "
            "that was always going to serve the request, and silently splits "
            "a model family across two runtimes with different samplers.\n\n"
            "Set false to restore in-process-first ordering — correct when "
            "the wheel does cover your store, since it drops the HTTP hop and "
            "restores prefix-cache introspection."
        ),
    )
    prefer_mlx_over_gguf: bool = Field(
        default=True,
        description="When the same qualified name is in both registries, prefer MLX.",
    )
    default_model: str = Field(default="llama3.2:3b")  # Legacy setting; HTTP uses task defaults.
    default_chat_model: TaskModelId = "ministral-3:8b"
    default_vision_model: TaskModelId = "qwen3-vl-8b-instruct-hf:q4_k_m"
    default_ocr_model: TaskModelId = "glm-ocr:bf16"
    default_coding_model: TaskModelId = "qwen3.8:27b"
    default_reasoning_model: TaskModelId = "qwen3.8:27b"
    default_reasoning_max_tokens: int = Field(default=2048, ge=1)
    default_classification_model: TaskModelId = "ministral-3:8b"
    default_embedding_model: TaskModelId = "hf.co/CompendiumLabs/bge-small-en-v1.5-gguf:Q8_0"
    default_multilingual_embedding_model: TaskModelId = "qwen3-embedding:0.6b"
    default_rerank_model: TaskModelId = "hf.co/CompendiumLabs/bge-small-en-v1.5-gguf:Q8_0"
    default_multilingual_rerank_model: TaskModelId = "qwen3-embedding:0.6b"
    default_tokenizer_model: TaskModelId = "bge-small-en-v1.5-gguf:Q8_0"

    # /v1/models is served from a background-refreshed snapshot so metadata
    # discovery never blocks on per-request GGUF probe-loads (issue #69). This
    # is the rebuild cadence for that snapshot; the request path always returns
    # the last good snapshot instantly, so callers see a payload in well under a
    # second regardless of inference load. Lower it for fresher discovery,
    # raise it to spend less on background probing. 0 disables the background
    # refresh — the endpoint then computes each response off the event loop
    # (non-blocking, but pays the probe cost per call under a cold cache).
    models_snapshot_refresh_seconds: float = Field(default=15.0, ge=0.0, le=3600.0)

    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8080)
    log_level: str = Field(default="INFO")
    chat_completion_timeout_seconds: float = Field(
        default=120.0,
        ge=0.0,
        description=(
            "Server-side timeout for HTTP-backed /v1/chat/completions calls. "
            "0 disables the timeout. Keep below public proxy caps such as "
            "ngrok's 5-minute free-tier limit."
        ),
    )

    # Upstream resilience — bounded retries on the SAME deployment, then a
    # per-deployment breaker. Both apply only to HTTP-backed upstreams (vLLM,
    # Ollama-HTTP, OpenRouter); in-process backends have no transport to retry.
    upstream_retry_enabled: bool = Field(
        default=True,
        description=(
            "Retry an idempotent HTTP upstream call on the same deployment "
            "before candidate selection moves the request to a different "
            "model. Disable to restore fallback-only resilience."
        ),
    )
    upstream_retry_max_attempts: int = Field(
        default=2,
        ge=1,
        le=5,
        description=(
            "Total attempts per upstream call, retries included. 1 disables "
            "retries. Attempts never outlive CHAT_COMPLETION_TIMEOUT_SECONDS."
        ),
    )
    upstream_retry_base_delay_seconds: float = Field(
        default=0.1,
        ge=0.0,
        le=10.0,
        description="First backoff delay before jitter; doubles per attempt.",
    )
    upstream_retry_max_delay_seconds: float = Field(
        default=2.0,
        ge=0.0,
        le=60.0,
        description=(
            "Ceiling for the computed backoff delay. An upstream-supplied "
            "Retry-After is honoured above this ceiling, or not at all when it "
            "does not fit the remaining request deadline."
        ),
    )
    upstream_breaker_enabled: bool = Field(
        default=True,
        description=(
            "Open a deployment after consecutive upstream failures so "
            "candidate selection skips it until a half-open probe succeeds."
        ),
    )
    upstream_breaker_failure_threshold: int = Field(
        default=3,
        ge=1,
        description=(
            "Consecutive retryable failures on one deployment before it opens."
        ),
    )
    upstream_breaker_cooldown_seconds: float = Field(
        default=15.0,
        ge=0.0,
        description="Cooldown applied the first time a deployment opens.",
    )
    upstream_breaker_max_cooldown_seconds: float = Field(
        default=120.0,
        ge=0.0,
        description=(
            "Ceiling for the cooldown, which doubles each time the half-open "
            "probe fails again."
        ),
    )

    # llama.cpp runtime
    n_gpu_layers: int = Field(default=-1, description="-1 = offload all layers to GPU (Metal).")
    # Context-window *ceiling*, not a fixed size. Each model loads at
    # ``min(n_ctx, n_ctx_train)`` — the model's own trained context caps it,
    # so short-context models don't over-allocate KV cache and long-context
    # reasoning models (Nemotron, Qwen3) get the full window. 8192 was
    # truncating long reasoning answers mid-render once prompt + hidden
    # reasoning + answer overran it; 32768 gives headroom while staying
    # comfortably within the 60 GB hot-keep budget on the 128 GB target box.
    # Lower it per-deployment via N_CTX if KV memory is tight.
    #
    # NOT llama.cpp-only despite living in this block: ``ollama_http`` sends
    # the same clamped value as ``options.num_ctx`` on every native /api/chat
    # call. It used to ignore it entirely, which let Ollama size the window
    # from free VRAM — 262,144 on a large-memory host, and 34 GiB of KV cache
    # on an 8.9B model (issue #111). ``/v1/models`` reports the result as
    # ``max_model_len`` next to the model's advertised ``context_length``.
    n_ctx: int = Field(default=32768)
    n_threads: int = Field(default=0, description="0 = auto.")
    n_batch: int = Field(default=512)

    # llama.cpp prompt-prefix cache (LlamaRAMCache). 0 disables. Sized in bytes —
    # 2 GiB default leaves headroom on a 128 GB unified-memory system.
    prefix_cache_bytes: int = Field(default=2 * 1024**3)

    # Allocate the llama.cpp embedding pooling layer at load time so the same
    # adapter can serve /v1/embeddings alongside chat. Small memory cost on
    # decoder-only architectures; unsafe to disable if you want /v1/embeddings.
    llama_cpp_embedding_enabled: bool = Field(default=True)

    # Dynamic batching for /v1/embeddings. Concurrent requests for the same
    # adapter merge into one underlying batched call within a small wait
    # window. Real GPU-batch win on embedding-native models (bge/nomic/e5);
    # falls through cleanly when only a single request is in flight.
    batch_enabled: bool = Field(default=True)
    batch_max_wait_ms: float = Field(default=10.0, ge=0.0)
    batch_max_size: int = Field(default=32, ge=1)

    # Tenant-aware admission and scheduling. This queue lives inside each
    # engine replica so it can sit in front of backend locks; cross-replica
    # routing remains the load balancer's job.
    scheduler_enabled: bool = Field(default=True)
    scheduler_global_max_in_flight: int = Field(default=32, ge=1)
    scheduler_tenant_reserved_in_flight: int = Field(
        default=2,
        ge=1,
        description=(
            "Soft per-tenant concurrency cap. Tenants can borrow above this "
            "while no other tenant is queued; once another tenant waits, new "
            "dispatches favor tenants below their reserved cap."
        ),
    )
    scheduler_resource_max_in_flight: int = Field(
        default=1,
        ge=1,
        description=(
            "Default per-model/backend dispatch cap. Local llama.cpp and MLX "
            "adapters serialize internally, so keeping this at 1 prevents a "
            "single tenant from filling the adapter lock queue ahead of others."
        ),
    )
    scheduler_vllm_resource_max_in_flight: int = Field(
        default=8,
        ge=1,
        description="Per-model dispatch cap for vLLM-backed models.",
    )
    scheduler_ollama_http_resource_max_in_flight: int = Field(
        default=2,
        ge=1,
        description=(
            "Per-model dispatch cap for Ollama-HTTP-backed models. MUST equal "
            "the server's OLLAMA_NUM_PARALLEL.\n\n"
            "Too low and the engine starves slots that are sitting idle. Too "
            "high is worse: the surplus queues INSIDE Ollama, where this "
            "scheduler cannot see it. Queue depth, per-tenant fairness and the "
            "wait-aging that stops bulk work starving interactive work all "
            "operate on the engine-side queue, so anything parked upstream is "
            "invisible to every one of them -- a tenant's burst would jump the "
            "queue simply by already being inside the backend.\n\n"
            "Default 2 rather than 4 because KV cache scales with "
            "num_parallel and the ceiling is set by the WORST model, not the "
            "average one. Measured on an M5 Max (128GB unified): at "
            "OLLAMA_NUM_PARALLEL=4, gemma4:26b is fine -- sliding-window "
            "attention keeps its KV at 3.7GB -- but ministral-3:14b is "
            "full-attention over 40 layers and allocates 20GB of KV for four "
            "sequences, which tipped the host into swap and took it from "
            "38.5 tok/s to 5.4. At 2 it stays whole, and ministral-3:8b still "
            "reaches ~1.9x aggregate throughput under concurrency.\n\n"
            "Raise it only alongside a measurement of your largest "
            "full-attention model, and only if the host has headroom for "
            "num_parallel x context x per-token KV on that model."
        ),
    )
    scheduler_max_queue_per_tenant: int = Field(default=64, ge=1)
    scheduler_queue_timeout_seconds: float = Field(default=30.0, ge=0.0)
    scheduler_retry_after_seconds: int = Field(default=2, ge=0)
    scheduler_wait_aging_priority_per_second: float = Field(default=0.5, ge=0.0)
    scheduler_tenant_fairness_weight: float = Field(default=2.0, ge=0.0)

    # MLX prompt cache. Multi-slot LRU keyed by token-prefix overlap. Each slot
    # holds an independent KV state for one prefix; lookup picks the slot with
    # the longest matching prefix. ``MLX_PREFIX_CACHE_MAX_SLOTS=1`` reproduces
    # the previous single-slot behaviour. Disable entirely with
    # ``MLX_PREFIX_CACHE_ENABLED=false``.
    mlx_prefix_cache_enabled: bool = Field(default=True)
    mlx_prefix_cache_max_slots: int = Field(default=4, ge=1)

    # adapter selection — kept for back-compat with the single-adapter mode.
    # In multi-format setups the ModelManager dispatches per-descriptor, so this
    # is effectively unused unless an external integration reads it.
    adapter: str = Field(default="llama_cpp", description="llama_cpp | mlx")

    # multi-model hot-keep budget. Default ~60 GB leaves plenty of headroom on a
    # 128 GB unified-memory M5 Max. Override via MEMORY_BUDGET_GB in .env.
    memory_budget_gb: float = Field(default=60.0)

    # OpenTelemetry. Disabled by default. Both OTLP/gRPC and OTLP/HTTP are
    # supported so tenant deployments can export directly to Onion or to a
    # collector without changing application instrumentation.
    otel_enabled: bool = Field(default=False)
    otel_exporter_otlp_endpoint: str = Field(default="http://localhost:4317")
    otel_exporter_otlp_protocol: Literal["grpc", "http/protobuf"] = Field(default="grpc")
    otel_exporter_otlp_headers: str = Field(default="", repr=False, exclude=True)
    otel_service_name: str = Field(default="inference-engine")
    otel_bsp_schedule_delay_millis: int = Field(
        default=1000,
        ge=1,
        le=60_000,
        description=(
            "How long the BatchSpanProcessor holds finished spans before "
            "exporting. The OpenTelemetry default is 5s, which was the first "
            "of five buffers between a request finishing and it reaching a "
            "dashboard. Spans here are low-volume and already carry the whole "
            "request, so holding them buys no batching worth the delay. Named "
            "as a setting rather than left to OTEL_BSP_SCHEDULE_DELAY so the "
            "value is visible in one place with the rest of the config."
        ),
    )

    # Per-key bearer auth. Off by default; flip on for any environment where
    # multiple agents/tenants share the engine.
    auth_enabled: bool = Field(default=False)
    auth_keys_file: Path = Field(default=Path(".auth_keys.json"))

    # Signed desired-state model routing. Optional by default for compatibility
    # with standalone engine deployments. When required, startup fails unless a
    # candidate or still-leased last-known-good policy verifies locally.
    model_routing_policy_required: bool = Field(default=False)
    model_routing_policy_file: Path = Field(default=Path(".model_routing_policy.json"))
    model_routing_last_known_good_file: Path = Field(default=Path(".model_routing_policy.lkg.json"))
    model_routing_trust_store_file: Path = Field(default=Path(".model_routing_trust.json"))
    model_routing_pricing_file: Path = Field(default=Path(".model_routing_pricing.json"))
    model_routing_expected_audience: str = Field(default="onion-model-plane")
    model_routing_expected_environment: str = Field(default="")
    model_routing_expected_org_id: str = Field(default="")
    model_routing_clock_skew_seconds: int = Field(default=30, ge=0, le=300)
    model_routing_max_file_bytes: int = Field(default=1_048_576, ge=1, le=16_777_216)
    model_routing_input_token_reserve: int = Field(default=1_024, ge=0)
    model_routing_rate_limit_max_buckets: int = Field(default=10_000, ge=1)
    model_routing_rate_limit_max_window_entries: int = Field(default=100_000, ge=1)
    model_routing_rate_limit_scope: Literal["process-replica", "deployment-shared"] = Field(
        default="process-replica"
    )
    model_routing_rate_limit_redis_url: str = Field(default="")
    model_routing_rate_limit_redis_url_file: str = Field(default="")
    model_routing_rate_limit_sentinel_config_file: str = Field(default="")
    model_routing_rate_limit_allow_insecure_redis: bool = Field(default=False)
    model_routing_rate_limit_key_prefix: str = Field(default="onion:model-routing")
    model_routing_rate_limit_connect_timeout_seconds: float = Field(
        default=1.0,
        gt=0.0,
        le=30.0,
    )
    model_routing_rate_limit_operation_timeout_seconds: float = Field(
        default=1.0,
        gt=0.0,
        le=30.0,
    )

    # Named execution surface used by the pinned Onion production profile.
    # Development remains unrestricted. The certified surface deliberately
    # excludes rerank, standalone eval, and chat-attached auto-eval until their
    # signed routing and evidence semantics are part of a later contract.
    model_plane_workload_surface: Literal[
        "unrestricted", "onion-model-plane-workload-v1"
    ] = Field(default="unrestricted")

    # Asynchronous observed-state reporting to the Onion control plane.
    # Off by default: standalone/observe-only deployments never make this
    # control-plane call unless an operator explicitly configures it.
    model_plane_observation_enabled: bool = Field(default=False)
    model_plane_observation_endpoint: str = Field(default="")
    model_plane_observation_api_key: str = Field(default="")
    model_plane_observation_api_key_file: str = Field(default="")
    model_plane_observation_deployment_id: str = Field(default="")
    model_plane_observation_target_environment: str = Field(default="")
    model_plane_observation_engine_instance_id: str = Field(default="")
    # v1 remains the compatibility default. v2 adds payload-free aggregate
    # coverage between the active signed routes and the local model registry.
    model_plane_observation_version: Literal[1, 2] = Field(default=1)

    @field_validator("model_plane_observation_version", mode="before")
    @classmethod
    def parse_model_plane_observation_version(cls, value: object) -> object:
        # Environment variables are always strings, including in Kubernetes.
        if value == "1":
            return 1
        if value == "2":
            return 2
        return value

    model_plane_observation_interval_seconds: float = Field(
        default=60.0,
        ge=10.0,
        le=86_400.0,
    )
    model_plane_observation_timeout_seconds: float = Field(
        default=5.0,
        ge=0.1,
        le=30.0,
    )
    model_plane_observation_jitter_ratio: float = Field(
        default=0.1,
        ge=0.0,
        le=0.5,
    )

    # Signed runtime-control leases, read off the observation reply. Off by
    # default: a deployment that leaves this alone never reads the reply body
    # and its request path is unchanged. Enabling it needs the observation
    # reporter, because that reply is the only channel it uses, and works at
    # every observation version — the acknowledgement rides along as an
    # additive field. The engine grows no inbound control endpoint either way.
    model_plane_runtime_control_enabled: bool = Field(default=False)
    model_plane_runtime_control_trust_store_file: Path = Field(
        default=Path(".model_routing_trust.json"),
        description=(
            "Ed25519 trust store used to verify runtime-control leases. "
            "Defaults to the model-routing trust store so one trust decision "
            "covers both artifacts; the entry that signs leases must name "
            "'onion.runtime-control-lease' in its allowedArtifactTypes."
        ),
    )
    # A ceiling on how long a single lease may claim to be valid, not a timer:
    # a lease whose expiresAt is more than this after its notBefore is refused
    # rather than silently shortened. When controls actually go stale is set by
    # the lease's own window, which this value only bounds.
    model_plane_runtime_control_max_lease_seconds: int = Field(
        default=900,
        ge=30,
        le=86_400,
    )
    # What a matched quarantine does once its lease expires with no refresh.
    # "lease" follows the lease's own signed staleAction; "continue" and "stop"
    # override it locally. All three decide what happens to *enforcement*, never
    # to traffic directly: "continue" continues enforcing the last verified
    # lease, so a quarantine that was in force stays in force, and "stop" also
    # refuses the subjects that lease named serving. Neither ever resumes
    # serving a quarantined subject, because a quarantine that lapsed when the
    # issuer became unreachable would make a network partition a way to lift
    # one. Nothing here affects a request no control matched.
    model_plane_runtime_control_stale_action: Literal["lease", "continue", "stop"] = (
        Field(default="lease")
    )
    model_plane_runtime_control_max_response_bytes: int = Field(
        default=65_536,
        ge=1,
        le=1_048_576,
    )

    # Guardrail call-out (onion-guardrail-evaluate-v1). Off is the default:
    # the engine builds no client, takes no branch, and behaves exactly as it
    # did before the seam existed. Turn it on and the generation routes gain
    # pre-dispatch and post-generation evaluation. The two settings must agree
    # in both directions — an endpoint set while this is false is a startup
    # error, not a silently inert deployment.
    guardrail_enabled: bool = Field(default=False)
    guardrail_endpoint: str = Field(
        default="",
        description=(
            "Bare origin of the guardrail service, e.g. "
            "'http://127.0.0.1:8099'. The evaluate path is fixed by the "
            "contract and appended by the engine. Required when enabled."
        ),
    )
    guardrail_profile: str = Field(
        default="default",
        description="Profile id the service resolves thresholds and detector parameters from.",
    )
    guardrail_names: str = Field(
        default="",
        description=(
            "Comma-separated guardrail names sent on every evaluation. The "
            "caller names the guardrail set; the profile parameterises it. "
            "Required when enabled — an enabled endpoint with no names would "
            "ask the service to check nothing."
        ),
    )
    guardrail_api_key: str = Field(default="", repr=False, exclude=True)
    guardrail_api_key_file: str = Field(default="")
    guardrail_timeout_seconds: float = Field(
        default=0.05,
        gt=0.0,
        le=5.0,
        description=(
            "Client deadline for one evaluation. The contract's largest in-band "
            "stage budget is 40 ms plus 10 ms of transport slack, and the "
            "server budget sent on the wire is derived back from this value so "
            "tightening it also tightens what the service is asked to promise."
        ),
    )
    # Fail-closed matches every other decision point on the governed surface,
    # and the failure a fail-open would tolerate is exactly the one an attacker
    # induces to disable enforcement.
    guardrail_fail_mode: Literal["closed", "open"] = Field(default="closed")
    guardrail_fail_open_max_consecutive: int = Field(default=20, ge=1)
    guardrail_fail_open_window_seconds: float = Field(default=60.0, gt=0.0)

    # Resident-model substitution. Groups of Ollama models the operator declares
    # interchangeable: when a request names a member that Ollama does not hold
    # in memory but another member of its group is resident, the resident one
    # serves and the response says so. On a host whose RAM cannot keep two
    # large models loaded at once, this is what stops two tenants from forcing
    # a 40-100 s evict-and-reload on every alternating request. Groups are
    # separated by ';', members by ','; earlier members win when several are
    # resident. Empty disables it. Governed (signed-route) requests and
    # embeddings are never substituted, and a caller can opt out per request
    # with ``x-engine-model-substitution: off``.
    model_substitution_groups: str = Field(
        default="",
        description="e.g. 'gemma4:26b,qwen3.8:27b'. Empty disables substitution.",
    )

    # LLM-as-a-Judge default. Override per-request via EvalRequest.judge_model.
    default_judge_model: str = Field(default="llama3.2:3b")

    # Server-side auto-eval policy. JSON file mapping (tenant, model) → rubrics.
    # Missing file is silently treated as "no policy" (per-request auto_eval
    # still works); malformed file fails startup loudly.
    auto_eval_policies_file: Path = Field(default=Path(".auto_eval_policies.json"))

    # Tenant rubrics registered through ``POST /v1/evals/rubrics``: one JSON
    # file per tenant in this directory, created on the first registration and
    # loaded at startup. A file that will not load fails startup loudly.
    eval_rubrics_dir: Path = Field(default=Path(".eval_rubrics"))
    eval_rubrics_max_per_tenant: int = Field(default=64, ge=1, le=1024)

    # Tool-call audit. When enabled, every chat completion emits span events
    # for inbound tool-result messages and outbound tool_calls. Argument and
    # result payloads are truncated to ``tool_audit_max_payload_chars`` to
    # keep span sizes bounded — the truncation flag is on the event so
    # downstream knows when full content is suppressed.
    tool_audit_enabled: bool = Field(default=True)
    tool_audit_max_payload_chars: int = Field(default=1024, ge=0)

    # Tool execution timing correlation. The engine records the timestamp of
    # every emitted gen_ai.tool_call event and matches it against the next
    # gen_ai.tool_result event with the same call_id, surfacing the wall-clock
    # gap as ``tool.execution_ms``. The store is bounded so a runaway agent
    # that opens calls but never closes them can't leak memory.
    tool_timing_ttl_seconds: float = Field(default=300.0, ge=0.0)
    tool_timing_max_entries: int = Field(default=10_000, ge=1)

    # Once ``usage_ledger_max_buffer`` records are buffered the ledger refuses
    # arriving records rather than evicting buffered ones: a buffered record is
    # an invoice line the drain task still owes. Refusals are counted by
    # ``inference_engine_usage_ledger_dropped_total``.
    usage_ledger_enabled: bool = Field(default=False)
    usage_ledger_max_buffer: int = Field(default=10_000, ge=1)
    usage_ledger_drain_interval_seconds: float = Field(default=1.0, gt=0.0, le=60.0)

    @property
    def memory_budget_bytes(self) -> int:
        return int(self.memory_budget_gb * 1024**3)


settings = Settings()
