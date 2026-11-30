---
title: ontogr_mem.client.async_memory.AsyncMemory
sidebar_label: AsyncMemory
---

# `ontogr_mem.client.async_memory.AsyncMemory` \{#ontogr_mem-client-async_memory-AsyncMemory}

```python
AsyncMemory(tenant:str, *, settings:MemorySettings | None = None, worker_concurrency:int = 4) -> None
```

Open memory for one tenant.

**Attributes:**

- [**user**](#ontogr_mem-client-async_memory-AsyncMemory-user) – Create, find, and update users.
- [**graph**](#ontogr_mem-client-async_memory-AsyncMemory-graph) – Manage standalone and user graphs and their records.
- [**task**](#ontogr_mem-client-async_memory-AsyncMemory-task) – Read and wait for background tasks.

**Functions:**

- [**close**](#ontogr_mem-client-async_memory-AsyncMemory-close) – Release the memory store connection.

## `close` \{#ontogr_mem-client-async_memory-AsyncMemory-close}

```python
close() -> None
```

Release the memory store connection.

## `graph` \{#ontogr_mem-client-async_memory-AsyncMemory-graph}

```python
graph = Graphs(self._memory_store, tenant, keys=keys)
```

## `task` \{#ontogr_mem-client-async_memory-AsyncMemory-task}

```python
task = Tasks(self._memory_store, tenant)
```

## `user` \{#ontogr_mem-client-async_memory-AsyncMemory-user}

```python
user = Users(self._memory_store, tenant)
```
