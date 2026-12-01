"""Check concurrent PostgreSQL workers commit and project episode tasks once."""

import asyncio
import multiprocessing
import os
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest

from ontogr_mem import MemorySettings
from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.service.bootstrap import ServiceBootstrap
from tests.integration.helpers.database import StateDatabase
from tests.integration.helpers.fixed_model import FixedExtractionModel
from tests.integration.helpers.worker_process import (
    WorkerProcessArguments,
    run_fixed_model_worker,
)


@pytest.mark.skipif(
    os.getenv("INTEGRATION_BACKEND", "sqlite") != "postgres",
    reason="This concurrency check requires the PostgreSQL integration backend.",
)
class TestPostgresWorkers:
    """Exercise two independent workers against one PostgreSQL schema."""

    async def test_workers_commit_and_project_each_episode_once(
        self, settings: MemorySettings, memory_factory: Callable[..., Any]
    ) -> None:
        """Start workers together, submit episodes, and inspect durable results."""
        context = multiprocessing.get_context("spawn")
        start_barrier = context.Barrier(3)
        stop_event = context.Event()
        processes = [
            context.Process(
                target=run_fixed_model_worker,
                args=(
                    WorkerProcessArguments(
                        state_url=settings.state_url,
                        graph_url=settings.graph_url,
                        start_barrier=start_barrier,
                        stop_event=stop_event,
                    ),
                ),
            )
            for _ in range(2)
        ]
        try:
            for process in processes:
                process.start()
            await asyncio.to_thread(start_barrier.wait, 30)
            memory = await memory_factory(
                run_worker=False,
                embedder=FixedEmbedder(),
                llm=FixedExtractionModel(),
            )
            graph = await memory.graph.create(graph_id="parallel-worker-graph")
            memory_store = ServiceBootstrap(settings).memory_store()
            try:
                initial_graph_version = await memory_store.read(
                    lambda transaction: transaction.graph_version(graph.uuid)
                )
            finally:
                await memory_store.close()
            results = [
                await memory.graph.episode.add(
                    graph.uuid,
                    data="Ada works at Acme Corporation.",
                    reference_time=datetime(2025, 1, 15, 12, tzinfo=UTC),
                    idempotency_key=f"parallel-episode-{index}",
                )
                for index in range(2)
            ]
            completed = [
                await memory.task.wait(result.task.uuid, timeout=60)
                for result in results
            ]
            assert [task.status for task in completed] == ["succeeded", "succeeded"]
            assert len({task.uuid for task in completed}) == 2

            memory_store = ServiceBootstrap(settings).memory_store()
            try:
                graph_version = await memory_store.read(
                    lambda transaction: transaction.graph_version(graph.uuid)
                )
            finally:
                await memory_store.close()
            with StateDatabase(settings) as database:
                applied = database.fetch_all(
                    "SELECT seq FROM outbox WHERE graph_uuid = ? "
                    "AND applied_at IS NOT NULL",
                    (graph.uuid,),
                )
                duplicate_applied = database.fetch_all(
                    "SELECT seq FROM outbox WHERE graph_uuid = ? "
                    "AND applied_at IS NOT NULL GROUP BY seq HAVING COUNT(*) > 1",
                    (graph.uuid,),
                )
                episodes = database.fetch_one(
                    "SELECT COUNT(*) FROM episodes WHERE graph_uuid = ?",
                    (graph.uuid,),
                )[0]
            assert len(applied) == len({row[0] for row in applied})
            assert duplicate_applied == []
            assert episodes == 2
            assert graph_version - initial_graph_version == len(completed)
        finally:
            stop_event.set()
            for process in processes:
                if process.pid is not None:
                    await asyncio.to_thread(process.join, 30)
                if process.is_alive():
                    process.terminate()
                    await asyncio.to_thread(process.join, 10)
                assert process.exitcode == 0
