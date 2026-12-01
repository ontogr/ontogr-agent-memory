"""Run queued graph tasks for every tenant."""

from __future__ import annotations

import asyncio
import signal

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.ingestion.merging import MergeCandidateScanner
from ontogr_mem.ingestion.worker import TaskWorker
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.service.task_processors import TaskProcessorFactory
from ontogr_mem.settings import MemorySettings


class WorkerCommand:
    """Build and run the all-tenant task worker from environment settings."""

    def __init__(self, settings: MemorySettings | None = None) -> None:
        """Use the supplied settings or load the process environment."""
        self._settings = settings or MemorySettings()

    async def run(self) -> None:
        """Run task processing and missed-merge scans until a termination signal."""
        bootstrap = ServiceBootstrap(self._settings)
        models = bootstrap.models()
        if models.embedder is None:
            raise ConfigurationError("The worker requires an embedder.")
        concurrency = 4
        memory_store = bootstrap.memory_store(worker_concurrency=concurrency)
        projection = None
        close_projection = None
        try:
            projection, close_projection = bootstrap.projection(models.embedder)
            processors = TaskProcessorFactory(
                memory_store,
                projection,
                embedder=models.embedder,
                llm=models.llm,
                small_llm=models.small_llm,
            ).build()
            worker = TaskWorker(
                memory_store, processors, tenant=None, concurrency=concurrency
            )
            await self._run_until_signal(worker, MergeCandidateScanner(memory_store))
        finally:
            if close_projection is not None:
                await close_projection()
            await memory_store.close()

    async def _run_until_signal(
        self, worker: TaskWorker, sweep: MergeCandidateScanner
    ) -> None:
        """Cancel both background loops after SIGINT or SIGTERM."""
        loop = asyncio.get_running_loop()
        stopped = asyncio.Event()
        handled_signals = (signal.SIGINT, signal.SIGTERM)
        for handled_signal in handled_signals:
            loop.add_signal_handler(handled_signal, stopped.set)
        try:
            async with asyncio.TaskGroup() as tasks:
                worker_task = tasks.create_task(worker.run())
                sweep_task = tasks.create_task(sweep.run())
                await stopped.wait()
                worker_task.cancel()
                sweep_task.cancel()
        finally:
            for handled_signal in handled_signals:
                loop.remove_signal_handler(handled_signal)


async def main() -> None:
    """Run the configured background worker process."""
    await WorkerCommand().run()


if __name__ == "__main__":
    asyncio.run(main())
