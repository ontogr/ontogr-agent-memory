"""Warm the local embedding model cache."""

import asyncio

from ontogr_mem.inference.embedders import (
    choose_provider,
    fastembed_model_name,
    select_embedder,
)
from ontogr_mem.paths import model_cache_directory
from ontogr_mem.settings import MemorySettings


async def warm_model(settings: MemorySettings | None = None) -> int:
    """Download or validate the local embedding model that chat would load."""
    selected = settings if settings is not None else MemorySettings()
    if choose_provider(selected) == "endpoint":
        print("Embedding endpoint is configured; there is no local model to download.")
        return 0
    print(f"Embedding model: {fastembed_model_name(selected)}")
    print(f"Cache: {model_cache_directory()}")
    embedder = await asyncio.to_thread(select_embedder, selected)
    print(f"Model ready: {embedder.dimensions} dimensions.")
    return 0
