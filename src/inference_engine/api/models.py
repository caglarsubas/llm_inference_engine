import asyncio

from fastapi import APIRouter, Depends, HTTPException

from .. import model_evidence
from ..adapters.base import effective_n_ctx
from ..auth import require_identity
from ..config import settings
from ..portfolio import ModelPortfolio, load_portfolio
from ..registry import (
    VLLMRegistry,
    descriptor_allows,
    descriptor_deployment_key,
    get_mlx_probe,
    get_openrouter_probe,
    get_probe,
    get_upstream_breaker,
    get_vllm_probe,
)
from ..response_normalize import infer_model_capabilities
from ..schemas import ModelCatalog, ModelCatalogEntry, ModelInfo, ModelList, UnavailableModel
from ._models_snapshot import ModelsSnapshotCache
from .media import discover_workers
from .state import app_state

router = APIRouter()

# Latest background-refreshed view of the reachable model surface. The refresher
# task (started in the app lifespan) is the sole writer; the routes below read
# it so /v1/models never probe-loads on the request path (issue #69). Empty
# until the refresher's first build lands — routes fall back to an off-thread
# fresh compute in that window (and in lifespan-less TestClients).
snapshot_cache = ModelsSnapshotCache()


_BACKEND_FOR_FORMAT = {
    "gguf": "llama_cpp",
    "mlx": "mlx",
    "vllm": "vllm",
    "openrouter": "openrouter",
    "ollama_http": "ollama_http",
}


_UPSTREAM_UNREACHABLE_REASONS = {
    "demanded_not_configured",
    "downloaded_but_not_served",
    "upstream_timeout",
    "upstream_unreachable",
}
_UPSTREAM_REACHABLE_BUT_UNAVAILABLE_REASONS = {
    "upstream_bad_models_response",
    "upstream_http_error",
    "upstream_model_missing",
}


def _request_key_source_for_format(fmt: str) -> str:
    if fmt == "openrouter":
        return "openrouter-api-key"
    return "local-inference"


def _context_lengths(desc) -> tuple[int | None, int | None]:
    """``(context_length, max_model_len)`` for a descriptor.

    ``context_length`` is what the model was trained for; ``max_model_len`` is
    what *this* engine will actually allocate, which for a locally sized model
    is the trained window clamped by the configured ``N_CTX`` ceiling.
    Reporting both keeps a client from sizing a prompt against a 128k model
    card when the replica in front of it is serving a 32k window.
    """
    params = desc.params or {}
    declared = params.get("context_length")
    if declared is not None:
        if desc.format == "ollama_http":
            # We size this one: the adapter sends ``options.num_ctx`` on every
            # native /api/chat call. The two numbers differ for any model whose
            # trained window is above the ceiling, and a client that can only
            # see the advertised one cannot tell (issue #111).
            return int(declared), effective_n_ctx(settings.n_ctx, int(declared))
        # Upstream-served models (vLLM, OpenRouter) own their own window.
        return int(declared), int(declared)

    if desc.format == "gguf":
        try:
            n_ctx_train = int(get_probe().probe(desc).n_ctx_train)
        except Exception:  # noqa: BLE001 — metadata is advisory
            return None, None
        if n_ctx_train <= 0:
            return None, None
        return n_ctx_train, effective_n_ctx(settings.n_ctx, n_ctx_train)

    return None, None


def _to_info(desc) -> ModelInfo:
    backend = _BACKEND_FOR_FORMAT.get(desc.format, "unknown")
    caps = infer_model_capabilities(desc.qualified_name, backend=backend, fmt=desc.format)
    context_length, max_model_len = _context_lengths(desc)
    return ModelInfo(
        id=desc.qualified_name,
        size_bytes=desc.size_bytes,
        backend=backend,
        format=desc.format,
        model_path=str(desc.model_path),
        request_key_source=_request_key_source_for_format(desc.format),
        context_length=context_length,
        max_model_len=max_model_len,
        **caps,
    )


# THREE COPIES OF THIS PREDICATE EXIST — here, ``api/state.py`` (candidate
# selection) and ``main.py`` ``_collect_startup_model_summary`` (the startup
# log). They are separate so each module keeps its own patchable probe seam,
# and they MUST be edited together: a format handled in one and not the others
# makes those three surfaces disagree about the same deployment.
def _accept_descriptor(desc) -> bool:
    if desc.format == "gguf":
        return get_probe().probe(desc).loadable
    if desc.format == "mlx":
        # The in-process mlx adapter needs the optional ``mlx-lm`` runtime and
        # only handles text architectures; the probe keeps VLM checkpoints and
        # runtime-less deployments out of ``data``.
        return get_mlx_probe().probe(desc).loadable
    if desc.format == "vllm":
        return get_vllm_probe().probe(desc).loadable
    if desc.format == "openrouter":
        return get_openrouter_probe().probe(desc).loadable
    if desc.format == "ollama_http":
        # No reachability probe of its own — /api/tags is the registry's
        # discovery call, not a per-model health check — so the breaker is the
        # only thing that can take a sick Ollama deployment out of the list.
        return descriptor_allows(desc)
    return True


def _partition_models():
    return app_state.registry.list_loadable(_accept_descriptor)


def _upstream_reachable_for_reason(reason: str) -> bool | None:
    if reason in _UPSTREAM_UNREACHABLE_REASONS:
        return False
    if reason in _UPSTREAM_REACHABLE_BUT_UNAVAILABLE_REASONS:
        return True
    return None


def _catalog_fields(desc) -> dict:
    backend = _BACKEND_FOR_FORMAT.get(desc.format, "unknown")
    params = desc.params or {}
    modality = params.get("modality")
    supports_json_mode = params.get("supports_json_mode")
    if supports_json_mode is None and desc.format in {"openrouter", "vllm"}:
        supports_json_mode = True
    provider = params.get("provider") or (
        "openrouter" if desc.format == "openrouter" else backend
    )
    return {
        "id": desc.qualified_name,
        "provider": str(provider),
        "backend": backend,
        "format": desc.format,
        "registry": desc.registry,
        "namespace": desc.namespace,
        "endpoint": desc.endpoint,
        "model_path": str(desc.model_path) if desc.model_path else None,
        "upstream_model_id": (
            str(params["model_id"]) if params.get("model_id") is not None else None
        ),
        "request_key_source": _request_key_source_for_format(desc.format),
        "size_bytes": desc.size_bytes,
        "modality": str(modality) if modality is not None else None,
        "supports_images": _supports_images(str(modality)) if modality is not None else None,
        "context_length": (
            int(params["context_length"]) if params.get("context_length") is not None else None
        ),
        "max_image_size": (
            str(params["max_image_size"]) if params.get("max_image_size") is not None else None
        ),
        "max_image_side_px": (
            int(params["max_image_side_px"])
            if params.get("max_image_side_px") is not None
            else None
        ),
        "max_image_pixels": (
            int(params["max_image_pixels"]) if params.get("max_image_pixels") is not None else None
        ),
        "supports_json_mode": (
            bool(supports_json_mode) if supports_json_mode is not None else None
        ),
        "supports_strict_image_json": (
            bool(params["supports_strict_image_json"])
            if params.get("supports_strict_image_json") is not None
            else None
        ),
        "strict_image_json_status": (
            str(params["strict_image_json_status"])
            if params.get("strict_image_json_status") is not None
            else None
        ),
        "strict_image_json_checked_at": (
            str(params["strict_image_json_checked_at"])
            if params.get("strict_image_json_checked_at") is not None
            else None
        ),
        "strict_image_json_detail": (
            str(params["strict_image_json_detail"])
            if params.get("strict_image_json_detail") is not None
            else None
        ),
        "family": str(params["family"]) if params.get("family") is not None else None,
        "profile": str(params["profile"]) if params.get("profile") is not None else None,
        "parameter_count_b": (
            float(params["parameter_count_b"])
            if params.get("parameter_count_b") is not None
            else None
        ),
        "open_weight": (
            bool(params["open_weight"]) if params.get("open_weight") is not None else None
        ),
        "proprietary": (
            bool(params["proprietary"]) if params.get("proprietary") is not None else None
        ),
        "commercial_use": params.get("commercial_use"),
        "benchmark_only": (
            bool(params["benchmark_only"]) if params.get("benchmark_only") is not None else None
        ),
        "download_status": (
            str(params["download_status"]) if params.get("download_status") is not None else None
        ),
        "local_snapshot_path": (
            str(params["local_snapshot_path"])
            if params.get("local_snapshot_path") is not None
            else None
        ),
    }


def _unavailable_entry(desc, *, reason: str, detail: str) -> UnavailableModel:
    return UnavailableModel(
        **_catalog_fields(desc),
        reason=reason,
        detail=detail,
        availability_status=reason,
        availability_detail=detail,
        upstream_reachable=_upstream_reachable_for_reason(reason),
    )


def _unavailable_from_rejected(rejected) -> list[UnavailableModel]:
    unavailable: list[UnavailableModel] = []
    for desc in rejected:
        # GGUF, MLX, vLLM and OpenRouter rejections carry a structured probe
        # reason. ollama_http has no probe, so the only way it lands here is
        # the breaker holding it in cooldown. Any other format is accepted
        # unconditionally by ``_accept_descriptor`` and should not appear —
        # surfaced honestly as ``rejected_by_accept`` if it ever does.
        if desc.format == "gguf":
            result = get_probe().probe(desc)
            unavailable.append(
                _unavailable_entry(
                    desc,
                    reason=result.reason or "load_failed",
                    detail=result.detail,
                )
            )
        elif desc.format == "mlx":
            result = get_mlx_probe().probe(desc)
            unavailable.append(
                _unavailable_entry(
                    desc,
                    reason=result.reason or "mlx_unavailable",
                    detail=result.detail,
                )
            )
        elif desc.format == "vllm":
            result = get_vllm_probe().probe(desc)
            unavailable.append(
                _unavailable_entry(
                    desc,
                    reason=result.reason or "vllm_unavailable",
                    detail=result.detail,
                )
            )
        elif desc.format == "openrouter":
            result = get_openrouter_probe().probe(desc)
            unavailable.append(
                _unavailable_entry(
                    desc,
                    reason=result.reason or "openrouter_unavailable",
                    detail=result.detail,
                )
            )
        elif desc.format == "ollama_http":
            remaining = get_upstream_breaker().cooldown_remaining(
                descriptor_deployment_key(desc)
            )
            unavailable.append(
                _unavailable_entry(
                    desc,
                    reason="upstream_cooldown",
                    detail=f"cooldown has {remaining:.1f}s left",
                )
            )
        else:
            unavailable.append(
                _unavailable_entry(
                    desc,
                    reason="rejected_by_accept",
                    detail="",
                )
            )
    return unavailable


def _append_registry_skips(
    unavailable: list[UnavailableModel],
    *,
    available_ids: set[str],
) -> None:
    # Tack on registry-level skips (cloud-only manifests, missing blobs, ...)
    # which never reach the probe stage — but skip any id that another
    # source (e.g. ollama_http) successfully covered, so a cloud manifest
    # served by Ollama doesn't appear in both ``data`` and ``unavailable``.
    unavailable_ids = {m.id for m in unavailable}
    for skip in _collect_registry_skips():
        if skip.id not in available_ids and skip.id not in unavailable_ids:
            unavailable.append(skip)
            unavailable_ids.add(skip.id)
    unavailable.sort(key=lambda m: m.id)


def _supports_images(modality: str | None) -> bool | None:
    if modality is None:
        return None
    return "image" in modality.lower()


def _catalog_entry(desc) -> ModelCatalogEntry:
    fields = _catalog_fields(desc)
    identity = desc.artifact_identity
    if desc.format == "vllm":
        identity = get_vllm_probe().last_artifact_identity(desc) or identity
    identity = app_state.manager.artifact_for_route(desc, identity)
    return ModelCatalogEntry(
        **fields,
        artifact_identity=identity,
        workload_evaluations=model_evidence.evaluations_for(
            route_id=desc.qualified_name,
            backend=fields["backend"],
            artifact_identity=identity,
        ),
        available=True,
        upstream_reachable=True,
        availability_status="available",
    )


def _collect_registry_skips() -> list[UnavailableModel]:
    """Walk every composite source and harvest ``list_skipped()`` outputs.

    Ollama uses this for manifests that cannot become descriptors; vLLM uses it
    for catalog-only demanded models that are not configured as live upstreams.
    """
    out: list[UnavailableModel] = []
    seen: set[str] = set()
    for source in getattr(app_state.registry, "_sources", ()):
        list_skipped = getattr(source, "list_skipped", None)
        if not callable(list_skipped):
            continue
        backend = "vllm" if isinstance(source, VLLMRegistry) else "none"
        fmt = "vllm" if isinstance(source, VLLMRegistry) else "gguf"
        for skip in list_skipped():
            if skip.qualified_name in seen:
                continue
            seen.add(skip.qualified_name)
            if skip.descriptor is not None:
                out.append(
                    _unavailable_entry(
                        skip.descriptor,
                        reason=skip.reason,
                        detail=skip.detail,
                    )
                )
                continue
            out.append(
                UnavailableModel(
                    id=skip.qualified_name,
                    reason=skip.reason,
                    detail=skip.detail,
                    backend=backend,
                    format=fmt,
                    availability_status=skip.reason,
                    availability_detail=skip.detail,
                    upstream_reachable=_upstream_reachable_for_reason(skip.reason),
                )
            )
    return out


def _unavailable_view(loadable, rejected) -> list[UnavailableModel]:
    """Rejected probes + registry-level skips, sorted — shared by both views.

    ``loadable``/``rejected`` come from a single ``_partition_models()`` pass so
    callers that need both the OpenAI list and the operator catalog probe every
    descriptor once rather than twice.
    """
    unavailable = _unavailable_from_rejected(rejected)
    _append_registry_skips(unavailable, available_ids={d.qualified_name for d in loadable})
    return unavailable


def collect_model_list() -> ModelList:
    """Build the same payload returned by the authenticated models route."""
    loadable, rejected = _partition_models()
    media, offline = discover_workers()
    return ModelList(
        data=[_to_info(d) for d in loadable] + media,
        unavailable=_unavailable_view(loadable, rejected) + offline,
    )


def collect_model_catalog() -> ModelCatalog:
    """Build the same payload returned by the ``/v1/models.data`` route."""
    loadable, rejected = _partition_models()
    media, offline = discover_workers()
    return ModelCatalog(
        data=[_catalog_entry(d) for d in loadable] + [_media_catalog_entry(m) for m in media],
        unavailable=_unavailable_view(loadable, rejected) + offline,
    )


def _media_catalog_entry(model: ModelInfo) -> ModelCatalogEntry:
    return ModelCatalogEntry(
        id=model.id, backend=model.backend, format=model.format, endpoint=model.endpoint,
        tasks=model.tasks, registry="media_worker",
    )


def build_model_views() -> tuple[ModelList, ModelCatalog]:
    """Compute both response views from one probe-aware partition pass.

    Used by the background snapshot refresher: probing every GGUF twice (once
    per endpoint) would double the most expensive part of the build, so we run
    the pass once and derive both the OpenAI ``ModelList`` and the operator
    ``ModelCatalog`` from the same ``(loadable, rejected)`` result. The two
    views therefore always agree on availability.
    """
    loadable, rejected = _partition_models()
    media, offline = discover_workers()
    unavailable = _unavailable_view(loadable, rejected) + offline
    return (
        ModelList(data=[_to_info(d) for d in loadable] + media, unavailable=unavailable),
        ModelCatalog(
            data=[_catalog_entry(d) for d in loadable] + [_media_catalog_entry(m) for m in media],
            unavailable=unavailable,
        ),
    )


def is_model_available(model_id: str) -> bool:
    """Return whether request-time registry resolution can reach a model."""
    return app_state.registry.resolve(model_id, _accept_descriptor) is not None


@router.get("/v1/model-portfolio", response_model=ModelPortfolio, response_model_exclude_none=True)
def list_model_portfolio(task: str | None = None, _=Depends(require_identity)) -> ModelPortfolio:
    """Browse upstream releases. GET /v1/models lists available deployments."""
    portfolio = load_portfolio()
    if task is None:
        return portfolio
    return portfolio.model_copy(update={
        "entries": [entry for entry in portfolio.entries if task in entry.tasks],
    })


@router.get("/v1/models", response_model=ModelList)
async def list_models(_=Depends(require_identity)) -> ModelList:
    """Return models that are actually reachable end-to-end.

    Served from a background-refreshed snapshot so the response never
    probe-loads on the request path — a metadata call returns in well under a
    second regardless of inference load (issue #69). Until the refresher's
    first build lands (or in lifespan-less test clients) it falls back to
    computing the view off the event loop so the loop is never blocked.

    The snapshot is built via the composite registry's probe-aware
    ``list_loadable()`` so a GGUF that llama-cpp-python can't open silently
    falls through to the Ollama-HTTP source and lands in ``data`` (not
    ``unavailable``). Anything every source rejects shows up in ``unavailable``
    with the first-source reason — typically the llama.cpp probe failure.
    """
    snapshot = snapshot_cache.get()
    if snapshot is not None:
        return snapshot.model_list
    return await asyncio.to_thread(collect_model_list)


@router.get("/v1/models.data", response_model=ModelCatalog)
async def list_model_catalog(_=Depends(require_identity)) -> ModelCatalog:
    """Return the live model catalog with provider and capability metadata.

    This is the machine-readable operator surface for benchmark harnesses and
    internal UIs. It uses the same probe-aware availability check as
    ``/v1/models`` but includes non-standard metadata such as upstream provider,
    modality, context limits, build identity and dated workload evaluations.

    Shares the same background snapshot as ``/v1/models`` (both views come from
    one probe pass), with the same off-thread fallback before the first refresh.
    """
    snapshot = snapshot_cache.get()
    if snapshot is not None:
        return snapshot.catalog
    return await asyncio.to_thread(collect_model_catalog)


@router.get("/v1/models/{model_id:path}", response_model=ModelInfo)
async def get_model(model_id: str, _=Depends(require_identity)) -> ModelInfo:
    """Resolve a single model id, probe-aware.

    Falls through across sources the same way chat completions do, so the
    response describes the descriptor that would actually serve the
    request — not just whichever one happened to be enumerated first.
    """
    desc = app_state.registry.resolve(model_id, _accept_descriptor)
    if desc is None:
        if settings.media_image_worker_port or settings.media_video_worker_port:
            snapshot = snapshot_cache.get()
            available = snapshot.model_list.data if snapshot else (await asyncio.to_thread(discover_workers))[0]
            for model in available:
                if model.backend == "media_worker" and model.id == model_id:
                    return model
        raise HTTPException(status_code=404, detail=f"model not found: {model_id!r}")
    return _to_info(desc)
