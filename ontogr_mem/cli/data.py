"""Commands for listing and clearing tenant data."""

import sys

from ontogr_mem.client import AsyncMemory
from ontogr_mem.errors import NotFoundError, StaleVersionError, TaskTimeoutError
from ontogr_mem.inference.embedders import select_embedder
from ontogr_mem.models.data import ClearPlan
from ontogr_mem.requirements import check_requirements
from ontogr_mem.service.tenants import TenantDirectory
from ontogr_mem.settings import MemorySettings
from ontogr_mem.store_urls import parse_graph_url, parse_state_url
from ontogr_mem.vectorstore.builtin.settings import EmbeddingSettings


async def list_tenants_text(settings: MemorySettings | None = None) -> str:
    """Return the tenant ids in the memory store, one per line, sorted by name."""
    selected = settings if settings is not None else MemorySettings()
    tenants = await TenantDirectory(selected).list()
    return "\n".join(tenants) if tenants else "No tenants found."


def _print_plan(tenant: str, plan: ClearPlan) -> None:
    """Print the row counts that a clear would remove before confirmation."""
    print(f"Tenant: {tenant}")
    print(f"Episodes: {plan.counts.get('episodes', 0)}")
    print(f"Facts: {plan.counts.get('facts', 0)}")
    print(f"Entities: {plan.counts.get('entities', 0)}")
    print(f"Jobs: {plan.counts.get('tasks', 0)}")
    print(
        "Will remove: every row of this tenant, including its graphs, vectors and jobs."
    )
    print("Will keep: the audit log of this tenant. It records this clear.")


async def clear_tenant_command(
    tenant: str, settings: MemorySettings | None = None
) -> int:
    """Remove one tenant's rows after the user types the tenant name.

    Returns:
        Zero when the tenant has no data or the clear finished, one when the
        clear was refused, failed or did not finish within the wait time.
    """
    selected = settings if settings is not None else MemorySettings()
    if tenant not in await TenantDirectory(selected).list():
        print(f"No data for tenant {tenant}; nothing to clear.")
        return 0

    # Without a provider AsyncMemory builds no embedder, so planning and
    # confirmation do not load a local model.
    planning_settings = selected.model_copy(update={"embedding_provider": None})
    async with AsyncMemory(tenant, settings=planning_settings) as memory:
        plan = await memory.data.plan_clear()
        _print_plan(tenant, plan)
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            print("Clear needs an interactive terminal. Nothing was removed.")
            return 1
        try:
            answer = input(f"Type {tenant} to remove it: ")
        except (EOFError, KeyboardInterrupt):
            print("Nothing was removed.")
            return 1
        if answer != tenant:
            print("The name did not match. Nothing was removed.")
            return 1

    # The queued clear runs only in a worker, and a worker needs the embedder
    # and the graph store.
    check_requirements(
        models=None,
        graph=parse_graph_url(selected.graph_url),
        state=parse_state_url(selected.state_url),
        embedding=EmbeddingSettings(),
    ).raise_for_missing(subcommand="clear")
    embedder = select_embedder(selected)
    async with AsyncMemory(tenant, settings=selected, embedder=embedder) as memory:
        try:
            task = await memory.data.clear(plan.plan_token)
        except StaleVersionError:
            print("The tenant changed after the plan was made. Run clear again.")
            return 1
        return await _wait_for_clear(memory, task.uuid, tenant)


async def _wait_for_clear(memory: AsyncMemory, task_uuid: str, tenant: str) -> int:
    """Wait for a queued clear and report how it ended."""
    try:
        task = await memory.task.wait(task_uuid)
    except NotFoundError:
        # The clear deletes its task record in the same transaction that
        # finishes it, so a missing record means the clear completed.
        task = None
    except TaskTimeoutError:
        print(
            f"Clear is still queued as task {task_uuid}. It finishes when a process "
            f"that runs the worker for tenant {tenant} processes it."
        )
        return 1
    if task is not None and task.status != "succeeded":
        print(f"Clear of tenant {tenant} failed. Task {task.uuid} has the details.")
        return 1
    print(f"Removed tenant {tenant} data, including its graphs and vectors.")
    print(f"Kept: the audit log of tenant {tenant}.")
    return 0
