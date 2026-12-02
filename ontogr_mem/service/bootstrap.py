"""Build storage and inference adapters from client configuration."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

from pydantic_ai import ConcurrencyLimiter
from pydantic_ai.models import Model

from ontogr_mem.errors import ConfigurationError, MissingExtraError
from ontogr_mem.graphstore.errors import DatabaseUnavailableError
from ontogr_mem.graphstore.protocol import GraphStore
from ontogr_mem.inference.embedders import EmbedderFactory
from ontogr_mem.inference.language_models import LanguageModelFactory
from ontogr_mem.inference.ports import CrossEncoder, Embedder
from ontogr_mem.inference.usage import RecordingEmbedder, RecordingModel
from ontogr_mem.memory_store.ports import MemoryStore
from ontogr_mem.observability import NoOpTracer, Tracer
from ontogr_mem.projection.ports import Projection
from ontogr_mem.search.ports import SearchIndex
from ontogr_mem.settings import MemorySettings
from ontogr_mem.store_urls import FalkorTarget, Neo4jTarget, parse_graph_url


def _graph_store(target: FalkorTarget | Neo4jTarget) -> GraphStore:
    """Build the graph adapter selected by its parsed connection target."""
    if isinstance(target, FalkorTarget):
        from ontogr_mem.graphstore.falkordb import FalkorDBGraphStore

        return FalkorDBGraphStore(target=target)
    from ontogr_mem.graphstore.neo4j import Neo4jGraphStore

    return Neo4jGraphStore(target=target)


@dataclass(frozen=True, slots=True)
class ModelSet:
    """Models available to a memory client or a worker."""

    embedder: Embedder | None
    llm: Model | None
    small_llm: Model | None
    cross_encoder: CrossEncoder | None


class ServiceBootstrap:
    """Build storage and inference adapters from one client configuration."""

    def __init__(self, settings: MemorySettings) -> None:
        """Store the settings shared by every adapter this class builds.

        Args:
            settings: Client configuration for the storage and model adapters.
        """
        self._settings = settings

    def memory_store(self, *, worker_concurrency: int = 4) -> MemoryStore:
        """Open the configured SQLite or PostgreSQL memory store."""
        url = self._settings.state_url
        if url.startswith("sqlite:///") and url != "sqlite:///":
            from ontogr_mem.relational_store.sqlite.memory_store import (
                SqliteMemoryStore,
            )

            database_path = Path(unquote(url.split("///", maxsplit=1)[1])).expanduser()
            return SqliteMemoryStore(database_path)
        if url.startswith(("postgres://", "postgresql://")):
            try:
                from ontogr_mem.relational_store.postgres.memory_store import (
                    PostgresMemoryStore,
                )
            except ImportError as error:
                raise ConfigurationError("Install the postgres extra.") from error
            return PostgresMemoryStore(url, worker_concurrency=worker_concurrency)
        raise ConfigurationError(
            "Expected a sqlite:/// or postgresql:// URL.", "state_url"
        )

    def models(
        self,
        *,
        embedder: Embedder | None = None,
        llm: Model | None = None,
        small_llm: Model | None = None,
        cross_encoder: CrossEncoder | None = None,
        tracer: Tracer | None = None,
    ) -> ModelSet:
        """Use caller-supplied models first and build configured defaults.

        Every language model and the embedder are wrapped so their calls record
        usage and open spans on ``tracer``.
        """
        settings = self._settings
        if embedder is None and settings.embedding_provider is not None:
            try:
                embedder = EmbedderFactory.build(settings)
            except ImportError as error:
                raise ConfigurationError("Install the fastembed extra.") from error
        limiter = (
            ConcurrencyLimiter(settings.llm_max_concurrency, name="memory-llm")
            if settings.llm_max_concurrency is not None
            else None
        )
        if llm is None and settings.llm_model:
            llm = LanguageModelFactory.build(settings, limiter=limiter)
        elif llm is not None:
            llm = LanguageModelFactory.configure(llm, settings, limiter=limiter)
        if small_llm is None and settings.llm_small_model:
            small_llm = LanguageModelFactory.build(
                settings, model_name=settings.llm_small_model, limiter=limiter
            )
        elif small_llm is not None:
            small_llm = LanguageModelFactory.configure(
                small_llm, settings, limiter=limiter
            )
        if cross_encoder is None and settings.reranker_model:
            try:
                from ontogr_mem.inference.reranker import FastEmbedCrossEncoder

                cross_encoder = FastEmbedCrossEncoder(settings.reranker_model)
            except ImportError as error:
                raise ConfigurationError("Install the fastembed extra.") from error
        recorder = tracer if tracer is not None else NoOpTracer()
        recorded_llm = None if llm is None else RecordingModel(llm, recorder)
        if small_llm is None:
            recorded_small_llm = recorded_llm
        else:
            recorded_small_llm = RecordingModel(small_llm, recorder)
        return ModelSet(
            embedder=None
            if embedder is None
            else RecordingEmbedder(embedder, recorder),
            llm=recorded_llm,
            small_llm=recorded_small_llm,
            cross_encoder=cross_encoder,
        )

    def projection(
        self, embedder: Embedder
    ) -> tuple[Projection, Callable[[], Awaitable[None]]]:
        """Build the projection for the graph URL's backend and its cleanup.

        Neo4j URLs select the Neo4j adapter. Other URLs select FalkorDB.
        """
        if isinstance(parse_graph_url(self._settings.graph_url), Neo4jTarget):
            try:
                from ontogr_mem.graphstore.neo4j.driver import Neo4jDriver
                from ontogr_mem.graphstore.neo4j.projection import Neo4jProjection
            except (ImportError, MissingExtraError) as error:
                raise ConfigurationError("Install the neo4j extra.") from error

            neo4j_driver = Neo4jDriver.from_url(self._settings.graph_url)
            return (
                Neo4jProjection(neo4j_driver, model=embedder.model_name),
                neo4j_driver.close,
            )
        try:
            from ontogr_mem.graphstore.falkordb.driver import FalkorDriver
            from ontogr_mem.graphstore.falkordb.projection import FalkorProjection
        except ImportError as error:
            raise ConfigurationError("Install the falkordb extra.") from error

        driver = FalkorDriver.from_url(self._settings.graph_url)
        return FalkorProjection(driver, model=embedder.model_name), driver.close

    def search_index(self) -> tuple[SearchIndex, Callable[[], Awaitable[None]]]:
        """Build the search adapter for the graph URL's backend and its cleanup.

        Neo4j URLs select the Neo4j adapter. Other URLs select FalkorDB.
        """
        if isinstance(parse_graph_url(self._settings.graph_url), Neo4jTarget):
            try:
                from ontogr_mem.graphstore.neo4j.driver import Neo4jDriver
                from ontogr_mem.graphstore.neo4j.search import Neo4jSearchIndex
            except (ImportError, MissingExtraError) as error:
                raise ConfigurationError("Install the neo4j extra.") from error

            neo4j_driver = Neo4jDriver.from_url(self._settings.graph_url)
            return Neo4jSearchIndex(neo4j_driver), neo4j_driver.close
        try:
            from ontogr_mem.graphstore.falkordb.driver import FalkorDriver
            from ontogr_mem.graphstore.falkordb.search import FalkorSearchIndex
        except ImportError as error:
            raise ConfigurationError("Install the falkordb extra.") from error

        driver = FalkorDriver.from_url(self._settings.graph_url)
        return FalkorSearchIndex(driver), driver.close

    async def check_graph(self) -> str | None:
        """Ping the configured graph backend once and close it.

        The ping waits at most three seconds.

        Returns:
            None when the backend answers. Otherwise the class name of the error
            that stopped the check. The result never contains the graph URL.
        """
        target = parse_graph_url(self._settings.graph_url)
        if isinstance(target, Neo4jTarget):
            return await self._check_neo4j()
        try:
            graph_store = _graph_store(target)
            try:
                health = await asyncio.wait_for(graph_store.health(), timeout=3)
            finally:
                await graph_store.close()
        except Exception as error:
            return type(error).__name__
        if health.ok:
            return None
        return DatabaseUnavailableError.__name__

    async def _check_neo4j(self) -> str | None:
        """Verify connectivity to the Neo4j server and close the driver.

        Returns:
            None when the server answers. Otherwise the class name of the error.
        """
        try:
            from ontogr_mem.graphstore.neo4j.driver import Neo4jDriver
        except (ImportError, MissingExtraError) as error:
            raise ConfigurationError("Install the neo4j extra.") from error

        driver = Neo4jDriver.from_url(self._settings.graph_url)
        try:
            await asyncio.wait_for(driver.verify_connectivity(), timeout=3)
        except Exception as error:
            return type(error).__name__
        finally:
            await driver.close()
        return None
