import asyncio
import time
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import __version__, model_substitution, usage_ledger
from .api import (
    _scheduling,
    admin,
    chat,
    completions,
    embeddings,
    evals,
    health,
    media,
    metrics,
    models,
    rerank,
    responses,
    tokenize,
)
from .api._models_snapshot import run_models_snapshot_refresher
from .api.errors import error_response, install_error_handlers
from .api.state import app_state
from .auth import load_keys
from .config import settings
from .evals import TenantRubricStore, load_policy
from .guardrail import GuardrailClient, load_guardrail_config
from .model_plane_control import (
    ModelPlaneRuntimeControl,
    load_model_plane_runtime_control_config,
)
from .model_plane_observer import (
    ModelPlaneObservationReporter,
    load_model_plane_observation_config,
)
from .model_routing import activate_model_routing_policy_from_settings
from .model_routing_runtime import (
    build_model_routing_rate_limiter,
    build_model_routing_runtime_state,
    load_model_routing_pricing_catalog,
)
from .observability import configure_logging, get_logger
from .otel import configure_tracing, instrument_fastapi, is_enabled, shutdown_tracing
from .registry import (
    descriptor_allows,
    get_mlx_probe,
    get_openrouter_probe,
    get_probe,
    get_vllm_probe,
)
from .request_identity import (
    ENGINE_REQUEST_ID_HEADER,
    USAGE_RECORD_ID_HEADER,
    InvalidInvocationIdentity,
    new_engine_request_id,
    read_upstream_invocation_identity,
)

# Configure tracing at import time so the global TracerProvider is set before
# any span is created or any FastAPI middleware is built. configure_tracing()
# is idempotent and a no-op when OTEL_ENABLED=false.
configure_tracing()

# Priced inference surfaces, and the only paths that produce a billing record.
# /v1/rerank is excluded on purpose: it has no routing or pricing integration
# and already sits outside CERTIFIED_MODEL_WORKLOAD_SURFACE.
# Billing is gated on this exact set: the ledger middleware keys on
# ``request.url.path``, so a priced route missing from here serves traffic and
# invoices nothing. ``/v1/responses`` delegates to the chat handler but keeps
# its own path, so it does not inherit chat's entry — it needs its own.
_USAGE_LEDGER_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/responses",
}

_READINESS_EXEMPT_PATHS = {"/v1/health", "/v1/ready", "/v1/metrics"}
# Inference paths that don't live under /v1/. ``/tokenize`` and ``/detokenize``
# follow the vLLM/TGI convention of sitting at the root, but they still touch
# the model manager, so the startup gate has to cover them explicitly.
_READINESS_GUARDED_PATHS = {"/tokenize", "/detokenize"}
_STARTING_RETRY_AFTER_SECONDS = 5


def _collect_startup_model_summary(n_keys: int) -> dict:
    t0 = time.perf_counter()

    # Walk the composite registry once with probe-aware partitioning so the
    # startup log honestly reflects the reachable surface — not just what's
    # on disk. GGUFs that llama-cpp-python can't load fall through to the
    # ollama_http source automatically and land in ``available``. Anything
    # every source rejects (or that registry parsing skipped) lands in
    # ``unavailable`` / ``skipped`` with structured reasons.
    #
    # THREE COPIES OF THIS PREDICATE EXIST — here, ``api/state.py`` (candidate
    # selection) and ``api/models.py`` ``_accept_descriptor`` (the catalog).
    # They are separate so each module keeps its own patchable probe seam, and
    # they MUST be edited together: this copy already fell a format behind
    # once, which is how the startup log came to advertise a deployment the
    # other two were refusing to serve.
    probe = get_probe()

    def _accept(desc):
        if desc.format == "gguf":
            return probe.probe(desc).loadable
        if desc.format == "mlx":
            # Optional ``mlx-lm`` runtime, text architectures only.
            return get_mlx_probe().probe(desc).loadable
        if desc.format == "vllm":
            return get_vllm_probe().probe(desc).loadable
        if desc.format == "openrouter":
            return get_openrouter_probe().probe(desc).loadable
        if desc.format == "ollama_http":
            # No probe of its own; the breaker is what withdraws a deployment
            # in cooldown.
            return descriptor_allows(desc)
        return True

    loadable, rejected = app_state.registry.list_loadable(_accept)

    available_summary = [{"model": d.qualified_name, "format": d.format} for d in loadable]
    unavailable = []
    for desc in rejected:
        if desc.format == "gguf":
            result = probe.probe(desc)
            unavailable.append(
                {
                    "model": desc.qualified_name,
                    "reason": result.reason or "load_failed",
                    "detail": result.detail,
                }
            )
        elif desc.format == "mlx":
            result = get_mlx_probe().probe(desc)
            unavailable.append(
                {
                    "model": desc.qualified_name,
                    "reason": result.reason or "mlx_unavailable",
                    "detail": result.detail,
                }
            )
        elif desc.format == "vllm":
            result = get_vllm_probe().probe(desc)
            unavailable.append(
                {
                    "model": desc.qualified_name,
                    "reason": result.reason or "vllm_unavailable",
                    "detail": result.detail,
                }
            )
        elif desc.format == "openrouter":
            result = get_openrouter_probe().probe(desc)
            unavailable.append(
                {
                    "model": desc.qualified_name,
                    "reason": result.reason or "openrouter_unavailable",
                    "detail": result.detail,
                }
            )
        else:
            unavailable.append({"model": desc.qualified_name, "reason": "rejected_by_accept"})
    skipped = [
        {"model": s.qualified_name, "reason": s.reason}
        for source in getattr(app_state.registry, "_sources", ())
        for s in (getattr(source, "list_skipped", lambda: [])() or [])
    ]

    routing_policy = app_state.model_routing_policy
    routing_pricing = app_state.model_routing_pricing
    return {
        "version": __version__,
        "backend": app_state.backend_name,
        "ollama_models_dir": str(settings.ollama_models_dir),
        "mlx_models_dir": str(settings.mlx_models_dir),
        "ollama_http_endpoint": settings.ollama_http_endpoint or "<disabled>",
        "openrouter_models_file": str(settings.openrouter_models_file),
        "n_available": len(loadable),
        "n_unavailable": len(unavailable),
        "n_skipped": len(skipped),
        "available": available_summary,
        "unavailable": unavailable,
        "skipped": skipped,
        "memory_budget_gb": settings.memory_budget_gb,
        "otel_enabled": is_enabled(),
        "auth_enabled": settings.auth_enabled,
        "n_keys": n_keys,
        "n_policies": len(app_state.policy_registry),
        "model_routing_policy_required": settings.model_routing_policy_required,
        "model_routing_policy_active": routing_policy is not None,
        "model_routing_policy_id": (
            routing_policy.policy_id if routing_policy is not None else None
        ),
        "model_routing_policy_revision": (
            routing_policy.revision if routing_policy is not None else None
        ),
        "model_routing_policy_digest": (
            routing_policy.digest if routing_policy is not None else None
        ),
        "model_routing_policy_source": (
            routing_policy.source if routing_policy is not None else None
        ),
        "model_routing_request_enforcement": routing_policy is not None,
        "model_routing_rate_limit_scope": app_state.model_routing_rate_limiter.scope,
        "model_routing_pricing_digest": (
            routing_pricing.digest if routing_pricing is not None else None
        ),
        "model_plane_runtime_control_enabled": (
            app_state.model_plane_runtime_control is not None
        ),
        "model_plane_runtime_control_stale_action": (
            app_state.model_plane_runtime_control.config.stale_action_policy
            if app_state.model_plane_runtime_control is not None
            else None
        ),
        "startup_probe_duration_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


async def _finish_startup(log, n_keys: int) -> None:
    try:
        summary = await asyncio.to_thread(_collect_startup_model_summary, n_keys)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - startup should fail typed
        app_state.mark_startup_failed(exc)
        log.error(
            "engine_startup_failed",
            error=str(exc),
            error_type=type(exc).__name__,
        )
        return

    app_state.mark_ready()
    log.info("engine_ready", **summary)


async def _run_observer_after_startup(
    startup_task: asyncio.Task,
    observer: ModelPlaneObservationReporter,
) -> None:
    try:
        await asyncio.shield(startup_task)
        await observer.run()
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - observer cannot take inference down
        get_logger("model_plane.observer").error(
            "model_plane_observer_stopped",
            error_type=type(exc).__name__,
        )


def _readiness_error_response() -> JSONResponse:
    readiness = app_state.readiness()
    error_type = "engine_starting"
    message = "Inference engine is starting; startup model probes are still running."
    if readiness["status"] == "error":
        error_type = "engine_startup_failed"
        message = "Inference engine startup failed; check engine logs."

    detail = {
        "message": message,
        "type": error_type,
        "code": error_type,
        "param": None,
        "status": readiness["status"],
        "ready": False,
        "retry_after_seconds": _STARTING_RETRY_AFTER_SECONDS,
    }
    if readiness.get("error"):
        detail["startup_error"] = readiness["error"]

    # Built directly rather than raised, so it bypasses the exception handlers;
    # go through error_response() so a 503 during startup carries the same
    # ``error`` envelope as every other failure.
    return error_response(
        detail,
        503,
        headers={"Retry-After": str(_STARTING_RETRY_AFTER_SECONDS)},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.log_level)
    n_keys = load_keys()
    app_state.policy_registry = load_policy(settings.auto_eval_policies_file)
    app_state.tenant_rubrics = TenantRubricStore.load(
        settings.eval_rubrics_dir,
        max_per_tenant=settings.eval_rubrics_max_per_tenant,
    )
    routing_policy = activate_model_routing_policy_from_settings()
    routing_pricing = load_model_routing_pricing_catalog(
        settings.model_routing_pricing_file,
        max_bytes=settings.model_routing_max_file_bytes,
    )
    app_state.model_routing_runtime = build_model_routing_runtime_state(
        routing_policy,
        routing_pricing,
        auth_enabled=settings.auth_enabled,
        expected_org_id=settings.model_routing_expected_org_id,
    )
    guardrail_config = load_guardrail_config(settings)
    observer_config = load_model_plane_observation_config(settings)
    control_config = load_model_plane_runtime_control_config(settings)
    runtime_control = (
        ModelPlaneRuntimeControl(control_config) if control_config is not None else None
    )
    observer = (
        ModelPlaneObservationReporter(
            observer_config,
            app_state,
            models.collect_model_list,
            models.is_model_available,
            runtime_control,
        )
        if observer_config is not None
        else None
    )
    previous_rate_limiter = app_state.model_routing_rate_limiter
    rate_limiter = build_model_routing_rate_limiter(settings)
    try:
        await asyncio.to_thread(rate_limiter.ping)
    except Exception:
        await asyncio.to_thread(rate_limiter.close)
        raise
    app_state.model_routing_rate_limiter = rate_limiter
    app_state.model_plane_observer = observer
    app_state.model_plane_runtime_control = runtime_control
    app_state.guardrail = (
        GuardrailClient(guardrail_config) if guardrail_config is not None else None
    )
    log = get_logger("startup")
    app_state.mark_starting()
    startup_task = asyncio.create_task(
        _finish_startup(log, n_keys),
        name="inference-engine-startup-probes",
    )
    observer_task = (
        asyncio.create_task(
            _run_observer_after_startup(startup_task, observer),
            name="inference-engine-model-plane-observer",
        )
        if observer is not None
        else None
    )
    # Background-refresh the /v1/models snapshot so metadata discovery never
    # probe-loads on the request path (issue #69). Waits for the startup probe
    # pass so its first build reuses the warm probe cache. 0 disables it and
    # routes fall back to an off-thread fresh compute per request.
    snapshot_task = (
        asyncio.create_task(
            run_models_snapshot_refresher(
                models.snapshot_cache,
                models.build_model_views,
                interval_seconds=settings.models_snapshot_refresh_seconds,
                wait_for=startup_task,
            ),
            name="inference-engine-models-snapshot-refresher",
        )
        if settings.models_snapshot_refresh_seconds > 0
        else None
    )
    ledger_task = (
        asyncio.create_task(
            usage_ledger.run_usage_ledger_drain(
                usage_ledger.usage_ledger,
                interval_seconds=settings.usage_ledger_drain_interval_seconds,
            ),
            name="inference-engine-usage-ledger-drain",
        )
        if settings.usage_ledger_enabled
        else None
    )
    try:
        yield
    finally:
        if ledger_task is not None:
            if not ledger_task.done():
                ledger_task.cancel()
            with suppress(asyncio.CancelledError):
                await ledger_task
            # One last pass so the records buffered between the final drain
            # and shutdown are still billed.
            await usage_ledger.drain_once(usage_ledger.usage_ledger)
        if snapshot_task is not None:
            if not snapshot_task.done():
                snapshot_task.cancel()
            with suppress(asyncio.CancelledError):
                await snapshot_task
        models.snapshot_cache.clear()
        if observer_task is not None:
            if not observer_task.done():
                observer_task.cancel()
            with suppress(asyncio.CancelledError):
                await observer_task
        if not startup_task.done():
            startup_task.cancel()
            with suppress(asyncio.CancelledError):
                await startup_task
        guardrail_client = app_state.guardrail
        if guardrail_client is not None:
            with suppress(Exception):
                await guardrail_client.aclose()
        try:
            await app_state.manager.shutdown()
        finally:
            try:
                await asyncio.to_thread(rate_limiter.close)
            finally:
                app_state.model_routing_rate_limiter = previous_rate_limiter
                app_state.model_plane_observer = None
                app_state.model_plane_runtime_control = None
                app_state.guardrail = None
                shutdown_tracing()


app = FastAPI(
    title="Local LLM Inference Engine",
    version=__version__,
    description="Backend-agnostic, OpenAI-compatible inference service.",
    lifespan=lifespan,
)

# Instrument right after construction so the ASGI middleware wraps every route
# below. Must run before the first request — module-level call is fine because
# Uvicorn imports this module before binding the socket.
instrument_fastapi(app)

# OpenAI-shaped {"error": {...}} alongside FastAPI's {"detail": ...}.
install_error_handlers(app)


class _LedgerFlushOnSend:
    """ASGI wrapper that flushes a streamed record once its response is done.

    The SSE generator's own teardown owns the flush so the record carries real
    token counts, but that teardown runs only if something iterates the response
    body. A response whose iterator never starts — the client vanished, the
    first ``send`` failed — would emit no record at all, and a request that was
    served and never billed is the one failure this channel exists to prevent.
    Wrapping the send is what makes the emission unconditional: it runs whether
    the body completed, raised, or never began.

    ``flush`` is idempotent, so on the normal path the generator's earlier and
    richer flush is the one that counts and this is a no-op.
    """

    def __init__(self, response, record) -> None:
        self._response = response
        self._record = record

    def __getattr__(self, name):
        return getattr(self._response, name)

    async def __call__(self, scope, receive, send) -> None:
        try:
            await self._response(scope, receive, send)
        finally:
            usage_ledger.flush(self._record)


@app.middleware("http")
async def model_usage_ledger(request: Request, call_next):
    """Open and close the per-request ``planeon.model-usage.v2`` record.

    Defined first so it ends up *innermost*: ``add_middleware`` inserts at
    position 0, which makes the last-defined middleware outermost. Innermost
    means the request identities are already stamped when this runs and the
    status observed here is the route's, not the readiness gate's.
    """
    if request.url.path not in _USAGE_LEDGER_PATHS:
        return await call_next(request)

    record = usage_ledger.begin(
        engine_request_id=request.state.engine_request_id,
        route=request.url.path,
        runtime_request_id=request.state.runtime_request_id,
        model_invocation_id=request.state.model_invocation_id,
        model_attempt_id=request.state.model_attempt_id,
    )
    if record is not None:
        request.state.usage_record = record
    try:
        response = await call_next(request)
    except Exception:
        if record is not None:
            # Every handler that answers a status of its own sits *below* this
            # middleware, so an exception arriving here has none left to run:
            # Starlette's server-error boundary above us answers 500, and that
            # is the status the caller is billed against.
            record.http_status = 500
        usage_ledger.flush(record)
        raise
    if record is None:
        return response
    record.http_status = response.status_code
    if record.billable:
        response.headers[USAGE_RECORD_ID_HEADER] = record.usage_record_id
    # A streaming response has not produced a token yet at this point, so the
    # SSE generator's own teardown owns the flush, with _LedgerFlushOnSend as
    # the backstop for the body that never runs. Everything rejected before the
    # stream opened answers non-2xx and is flushed here, because that generator
    # never runs at all.
    if record.stream and 200 <= response.status_code < 300:
        return _LedgerFlushOnSend(response, record)
    usage_ledger.flush(record)
    return response


@app.middleware("http")
async def startup_readiness_gate(request: Request, call_next):
    path = request.url.path
    guarded = (
        path.startswith("/v1/") and path not in _READINESS_EXEMPT_PATHS
    ) or path in _READINESS_GUARDED_PATHS
    if guarded and not app_state.is_ready:
        return _readiness_error_response()
    return await call_next(request)


@app.middleware("http")
async def request_id_header(request: Request, call_next):
    """Own the engine request id and preserve upstream identities separately.

    This middleware is defined last and is therefore outermost. Every response
    it can observe, including readiness and validation errors, receives the
    server-owned ``x-request-id``. An inbound header with that name is accepted
    for generic-client compatibility but never aliases or overrides the engine
    id. Onion's three headers are exact correlation values, not candidate
    request ids, and invalid values fail closed instead of being truncated.
    """
    engine_request_id = new_engine_request_id()
    request.state.engine_request_id = engine_request_id

    try:
        upstream = read_upstream_invocation_identity(request.headers)
    except InvalidInvocationIdentity as exc:
        detail = {
            "message": str(exc),
            "type": "invalid_request_error",
            "code": "invalid_model_invocation_identity",
            "param": exc.header,
        }
        return error_response(
            detail,
            400,
            headers={ENGINE_REQUEST_ID_HEADER: engine_request_id},
        )

    request.state.runtime_request_id = upstream.runtime_request_id
    request.state.model_invocation_id = upstream.model_invocation_id
    request.state.model_attempt_id = upstream.model_attempt_id
    response = await call_next(request)
    response.headers[ENGINE_REQUEST_ID_HEADER] = engine_request_id
    return response


class SchedulerAdmissionHeaders:
    """Stamp this request's own admission onto the response it produced.

    ``scheduler_span_attrs`` already puts these numbers on a span, which reaches
    the caller's trace backend once the request is over. A client drawing a live
    progress row needs them in-band, and on a stream it gets them at the best
    moment available: response headers are flushed when the stream opens, so the
    queue wait arrives ahead of the first content delta rather than after the
    last one.

    Pure ASGI on purpose. ``@app.middleware("http")`` is Starlette's
    ``BaseHTTPMiddleware``, which runs the rest of the app in a child task and
    pumps the body back through a bounded queue; another of those wrapped around
    the SSE routes stalls the stream outright, and the streaming path is exactly
    the one these headers exist for. A send hook adds no task, no queue, and no
    buffering.

    ``begin_admission`` runs here rather than in the route because a ContextVar
    the route *rebinds* cannot travel back up through those child tasks. The
    container is opened on the way in and mutated on the way through, which
    does — the same shape ``usage_ledger`` uses for its record.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        telemetry = _scheduling.begin_admission()

        async def _send(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in _scheduling.admission_headers(telemetry).items():
                    headers.append(name, value)
            await send(message)

        await self.app(scope, receive, _send)


class ModelSubstitutionHeaders:
    """Tell the caller when a resident interchangeable model served its request.

    Same shape as ``SchedulerAdmissionHeaders``, for the same reasons: pure
    ASGI so the SSE routes are not buffered, and the per-request scope is
    opened here so the route can mutate it. Opening it here is also where the
    caller's ``x-engine-model-substitution: off`` opt-out is read, so every
    route that resolves a model sees it without threading the request through.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        substitution_scope = model_substitution.begin_request(scope.get("headers") or [])

        async def _send(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in model_substitution.response_headers(
                    substitution_scope
                ).items():
                    headers.append(name, value)
            await send(message)

        await self.app(scope, receive, _send)


app.add_middleware(SchedulerAdmissionHeaders)
app.add_middleware(ModelSubstitutionHeaders)

app.include_router(health.router, tags=["health"])
app.include_router(metrics.router, tags=["metrics"])
app.include_router(models.router, tags=["models"])
app.include_router(media.router, tags=["media"])
app.include_router(chat.router, tags=["chat"])
app.include_router(responses.router, tags=["responses"])
app.include_router(completions.router, tags=["completions"])
app.include_router(embeddings.router, tags=["embeddings"])
app.include_router(rerank.router, tags=["rerank"])
app.include_router(tokenize.router, tags=["tokenize"])
app.include_router(evals.router, tags=["evals"])
app.include_router(admin.router, tags=["admin"])
