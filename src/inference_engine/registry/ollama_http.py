"""Discover models served by an Ollama HTTP server.

Why this exists alongside ``OllamaRegistry``
--------------------------------------------

``OllamaRegistry`` walks the on-disk Ollama blob store and emits
``format="gguf"`` descriptors that go through our local llama-cpp-python
adapter.  That's the fast path: in-process, no network hop, full prefix-cache
introspection.  Problem: llama-cpp-python's bundled llama.cpp lags new model
architectures by weeks.  In 2026 we ship a wheel that can't open
``gemma4`` / ``qwen3.6`` / ``ministral-3`` / ``nemotron3`` GGUFs, even though
Ollama's own ggml fork supports them today.

This registry is the "ask Ollama" fallback.  It lists what an Ollama HTTP
server reports via ``GET /api/tags`` and emits ``format="ollama_http"``
descriptors pointing at that server.  Combined with the load probe in
``probe.py`` and the ``CompositeRegistry`` fallback path, the manager picks
local llama.cpp when it works and Ollama when it doesn't — best of both
without operators having to know the seam.

The registry is lazy and cached
-------------------------------

``GET /api/tags`` is cheap (Ollama returns a static list off its own
on-disk index), but we still cache the response inside the process so a
client hammering ``/v1/models`` doesn't translate 1:1 into Ollama traffic.
The cache is invalidated on a TTL (``_TTL_SECONDS``) and on explicit
``invalidate()``; the fallback should reflect ``ollama pull`` events within
~30 s without a restart.

Reachability failures (Ollama not running, network blip) return an empty
list rather than raising.  The composite handles that as "fallback offered
nothing for that id" and the model goes to ``unavailable`` — consistent
with how the rest of the registry layer degrades.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

from ..observability import get_logger
from .artifact import ArtifactIdentity, ollama_sha256, reported_quantization
from .ollama import ModelDescriptor

log = get_logger("registry.ollama_http")

# Short TTL — discovery should react quickly to ``ollama pull`` without
# saturating the upstream with /api/tags requests in a hot loop.
_TTL_SECONDS = 30.0
_FETCH_TIMEOUT = 3.0


class OllamaHttpRegistry:
    def __init__(self, endpoint: str) -> None:
        self._endpoint = endpoint.rstrip("/") if endpoint else ""
        self._cache: dict[str, ModelDescriptor] = {}
        self._cache_expires_at: float = 0.0
        # Context window and modality per blob digest. Keyed by digest rather than
        # by name because these are properties of the weights: a re-pull
        # that changes the digest re-asks, and a plain TTL expiry does not.
        # Without this the 30 s refresh would re-issue /api/show for every
        # model forever, to learn metadata that cannot have changed.
        self._model_metadata: dict[str, dict] = {}

    @property
    def endpoint(self) -> str:
        return self._endpoint

    def is_configured(self) -> bool:
        return bool(self._endpoint)

    # ------------------------------------------------------------------
    # discovery
    # ------------------------------------------------------------------

    def _fetch_tags(self) -> list[dict] | None:
        """Hit ``GET /api/tags`` and return the ``models`` list, or None on error.

        ``None`` (not ``[]``) communicates "couldn't ask" so callers can keep
        serving a stale cache rather than wiping the fallback's view of the
        world during a transient blip.
        """
        if not self._endpoint:
            return None
        url = self._endpoint + "/api/tags"
        try:
            with urllib.request.urlopen(url, timeout=_FETCH_TIMEOUT) as resp:
                body = resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError, UnicodeError) as exc:
            log.warning("ollama_http.tags_fetch_failed", endpoint=self._endpoint, error=str(exc))
            return None
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            log.warning("ollama_http.tags_malformed", endpoint=self._endpoint, error=str(exc))
            return None
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list) or not all(isinstance(e, dict) for e in models):
            log.warning("ollama_http.tags_malformed", endpoint=self._endpoint)
            return None
        return models

    def _fetch_metadata(self, qname: str) -> dict | None:
        """Context window and input modality from ``POST /api/show``.

        ``/api/tags`` does not carry it, so without this call every
        ollama-served model reports a null window in ``/v1/models`` while
        GGUF-served ones report a real one — the same model looks different
        depending on which backend happens to serve it.

        The window lives under ``model_info`` as ``<arch>.context_length``
        (e.g. ``qwen35.context_length``). We read ``general.architecture`` to
        build that key and fall back to a suffix scan, because the prefix is
        the GGUF architecture string and not always the name we know the
        model by. The same response reports ``capabilities``: only an explicit
        ``vision`` capability marks a model as accepting images. Missing or
        malformed capabilities leave modality unknown. Any failure returns
        None so discovery survives and the next refresh can retry.
        """
        if not self._endpoint:
            return None
        url = self._endpoint + "/api/show"
        payload = json.dumps({"model": qname}).encode("utf-8")
        request = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=_FETCH_TIMEOUT) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            log.warning("ollama_http.show_fetch_failed", model=qname, error=str(exc))
            return None

        if not isinstance(body, dict):
            return None
        if body.get("remote_model") or body.get("remote_host"):
            return {"remote_model": True}
        metadata: dict = {}
        capabilities = body.get("capabilities")
        if isinstance(capabilities, list) and all(isinstance(c, str) for c in capabilities):
            if "thinking" in capabilities:
                metadata["native_thinking"] = True
            if "vision" in capabilities:
                metadata["modality"] = "text+image->text"
            elif "completion" in capabilities:
                metadata["modality"] = "text->text"

        info = body.get("model_info")
        if not isinstance(info, dict):
            return metadata
        arch = info.get("general.architecture")
        candidates = []
        if isinstance(arch, str) and arch:
            candidates.append(f"{arch}.context_length")
        candidates.extend(k for k in info if k.endswith(".context_length"))
        for key in candidates:
            value = info.get(key)
            if isinstance(value, int) and value > 0:
                metadata["context_length"] = value
                break
        return metadata

    def _metadata_for(self, qname: str, digest: str) -> dict:
        if digest and digest in self._model_metadata:
            return self._model_metadata[digest]
        value = self._fetch_metadata(qname)
        if value is not None and digest:
            self._model_metadata[digest] = value
        return value or {}

    def _refresh(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now < self._cache_expires_at and self._cache:
            return
        models = self._fetch_tags()
        if models is None:
            # Preserve routing during an outage. A mutable tag's current build
            # is unknown until inventory succeeds again.
            self._cache = {
                alias: replace(
                    desc, artifact_identity=None,
                    params={key: val for key, val in desc.params.items() if key != "digest"},
                )
                for alias, desc in self._cache.items()
            }
            self._cache_expires_at = now + min(_TTL_SECONDS, 5.0)
            return

        new_cache: dict[str, ModelDescriptor] = {}
        for entry in models:
            qname = str(entry.get("name") or entry.get("model") or "").strip()
            if not qname:
                continue
            # Ollama's ``name`` is already ``model:tag`` — split on the first
            # colon.  Tag-less entries fall back to "latest" the same way
            # Ollama itself does.
            if ":" in qname:
                model_name, tag = qname.split(":", 1)
            else:
                model_name, tag = qname, "latest"

            size = int(entry.get("size") or 0)
            digest = str(entry.get("digest") or "")

            # Cloud manifests may advertise their remote target in tags or
            # show metadata. Older daemons expose zero size or the cloud tag.
            if size <= 0 or tag == "cloud" or entry.get("remote_model") or entry.get("remote_host"):
                log.info(
                    "ollama_http.skip_cloud_alias",
                    model=qname,
                    size_bytes=size,
                    reason="cloud_alias_no_local_weights",
                )
                continue
            params: dict = {"model_id": qname, "digest": digest}
            params.update(self._metadata_for(qname, digest))
            if params.get("remote_model"):
                continue
            manifest_sha = ollama_sha256(digest)
            details = entry.get("details")
            quant = reported_quantization(details.get("quantization_level")) if isinstance(details, dict) else None

            desc = ModelDescriptor(
                name=model_name,
                tag=tag,
                namespace="library",
                registry="registry.ollama.ai",
                # Synthetic locator so callers reading ``model_path`` for
                # display don't trip on None.  Real lookup goes through
                # ``endpoint``.
                model_path=Path(f"ollama_http://{self._endpoint}/{qname}"),
                format="ollama_http",
                params=params,
                size_bytes=size,
                endpoint=self._endpoint,
                artifact_identity=ArtifactIdentity(
                    source="ollama_tags", manifest_sha256=manifest_sha, quantization=quant
                ) if manifest_sha or quant else None,
            )
            new_cache[desc.qualified_name] = desc
            new_cache[desc.fully_qualified_name] = desc

        self._cache = new_cache
        self._cache_expires_at = now + _TTL_SECONDS

    # ------------------------------------------------------------------
    # public surface — same shape as the other registries
    # ------------------------------------------------------------------

    def list_models(self) -> list[ModelDescriptor]:
        self._refresh()
        # De-dupe — qualified_name and fully_qualified_name both point at the
        # same descriptor in the cache.
        seen: dict[str, ModelDescriptor] = {}
        for desc in self._cache.values():
            seen.setdefault(desc.qualified_name, desc)
        return sorted(seen.values(), key=lambda d: d.qualified_name)

    def get(self, name_with_tag: str) -> ModelDescriptor | None:
        self._refresh()
        if name_with_tag in self._cache:
            return self._cache[name_with_tag]
        if ":" not in name_with_tag:
            for desc in self._cache.values():
                if desc.name == name_with_tag:
                    return desc
        return None

    def invalidate(self) -> None:
        self._cache_expires_at = 0.0
