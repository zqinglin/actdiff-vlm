from __future__ import annotations

import json
import os
import socket
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def dataset_dir_name(dataset_id: str) -> str:
    """Return the stable directory name used for a dataset id or local path."""
    name = str(dataset_id).rstrip("/").split("/")[-1]
    assert len(name) > 0
    return name


def norms_path(results_dir: Path, dataset_id: str) -> Path:
    return results_dir / f"model_norms_{dataset_dir_name(dataset_id)}.pt"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def resolve_local_hf_snapshot_path(repo_id_or_path: str, *, repo_type: str = "model") -> str | None:
    """Resolve a Hugging Face repo id to a local snapshot path when already cached.

    This keeps VLM runs stable in environments where the assets are downloaded but the
    metadata HEAD requests to the Hub are flaky.
    """
    candidate = Path(str(repo_id_or_path)).expanduser()
    if candidate.exists():
        return str(candidate)
    if "/" not in str(repo_id_or_path):
        return None

    owner, name = str(repo_id_or_path).split("/", 1)
    repo_prefix = "models" if repo_type == "model" else "datasets"

    cache_roots: list[Path] = []
    for env_name in ("HUGGINGFACE_HUB_CACHE", "HF_HUB_CACHE"):
        env_value = os.getenv(env_name, "").strip()
        if env_value:
            cache_roots.append(Path(env_value).expanduser())
    hf_home = os.getenv("HF_HOME", "").strip()
    if hf_home:
        cache_roots.append(Path(hf_home).expanduser() / "hub")
    cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")

    seen: set[Path] = set()
    for cache_root in cache_roots:
        if cache_root in seen:
            continue
        seen.add(cache_root)
        repo_dir = cache_root / f"{repo_prefix}--{owner}--{name}"
        if not repo_dir.exists():
            continue

        ref_path = repo_dir / "refs" / "main"
        if ref_path.exists():
            snapshot_hash = ref_path.read_text(encoding="utf-8").strip()
            snapshot_path = repo_dir / "snapshots" / snapshot_hash
            if snapshot_path.exists():
                return str(snapshot_path)

        snapshots_dir = repo_dir / "snapshots"
        if snapshots_dir.exists():
            snapshots = sorted(p for p in snapshots_dir.iterdir() if p.is_dir())
            if snapshots:
                return str(snapshots[-1])
    return None


def _env_truthy(name: str) -> bool:
    value = os.getenv(name, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


@contextmanager
def prefer_ipv4(enabled: bool | None = None):
    """Temporarily force IPv4 DNS resolution for flaky HF download environments."""
    if enabled is None:
        enabled = _env_truthy("DIFFING_HF_IPV4_ONLY")
    if not enabled:
        yield
        return

    original = socket.getaddrinfo

    def _ipv4_only_getaddrinfo(
        host: str,
        port: int,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ):
        forced_family = (
            socket.AF_INET if family in (0, socket.AF_UNSPEC, socket.AF_INET6) else family
        )
        return original(host, port, forced_family, type, proto, flags)

    socket.getaddrinfo = _ipv4_only_getaddrinfo
    try:
        yield
    finally:
        socket.getaddrinfo = original


@contextmanager
def disable_transformers_adapter_probe(enabled: bool = False):
    """Skip PEFT adapter auto-detection for known full-finetune repos."""
    if not enabled:
        yield
        return

    import transformers.modeling_utils as modeling_utils

    original = modeling_utils.maybe_load_adapters

    def _skip_probe(pretrained_model_name_or_path, download_kwargs, **adapter_kwargs):
        return None, pretrained_model_name_or_path, adapter_kwargs

    modeling_utils.maybe_load_adapters = _skip_probe
    try:
        yield
    finally:
        modeling_utils.maybe_load_adapters = original
