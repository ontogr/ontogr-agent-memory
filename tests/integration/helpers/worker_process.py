"""Run an all-tenant worker with fixed models in a separate operating-system process."""

import asyncio
from dataclasses import dataclass
from multiprocessing.synchronize import Barrier, Event

from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.ingestion.merging import MergeCandidateScanner
from ontogr_mem.ingestion.worker import TaskWorker
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.service.task_processors import TaskProcessorFactory
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.fixed_model import FixedExtractionModel


@dataclass(frozen=True)
class WorkerProcessArguments:
    """Pass worker settings and coordination primitives to a child process."""

    state_url: str
    graph_url: str
    start_barrier: Barrier
    stop_event: Event


def run_fixed_model_worker(arguments: WorkerProcessArguments) -> None:
    """Build the worker adapters and process tasks until the parent stops it."""
    asyncio.run(_run_worker(arguments))


async def _run_worker(arguments: WorkerProcessArguments) -> None:
    settings = MemorySettings(
        state_url=arguments.state_url,
        graph_url=arguments.graph_url,
        _env_file=None,
    )
    bootstrap = ServiceBootstrap(settings)
    models = bootstrap.models(
        embedder=FixedEmbedder(),
        llm=FixedExtractionModel(),
        small_llm=FixedExtractionModel(),
    )
    if models.embedder is None:
        raise RuntimeError("The worker requires an embedder.")
    memory_store = bootstrap.memory_store()
    projection, close_projection = bootstrap.projection(models.embedder)
    processors = TaskProcessorFactory(
        memory_store,
        projection,
        embedder=models.embedder,
        llm=models.llm,
        small_llm=models.small_llm,
    ).build()
    worker = TaskWorker(memory_store, processors, tenant=None, concurrency=4)
    sweep = MergeCandidateScanner(memory_store)
    try:
        arguments.start_barrier.wait(timeout=30)
        async with asyncio.TaskGroup() as tasks:
            worker_task = tasks.create_task(worker.run())
            sweep_task = tasks.create_task(sweep.run())
            await asyncio.to_thread(arguments.stop_event.wait)
            worker_task.cancel()
            sweep_task.cancel()
    finally:
        await close_projection()
        await memory_store.close()
