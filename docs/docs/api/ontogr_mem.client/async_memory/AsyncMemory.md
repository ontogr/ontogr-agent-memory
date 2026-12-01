---
title: ontogr_mem.client.async_memory.AsyncMemory
sidebar_label: AsyncMemory
---

# `ontogr_mem.client.async_memory.AsyncMemory` \{#ontogr_mem-client-async_memory-AsyncMemory}

```python
AsyncMemory(tenant:str, *, llm:Model | None = None, small_llm:Model | None = None, embedder:Embedder | None = None, cross_encoder:CrossEncoder | None = None, settings:MemorySettings | None = None, run_worker:bool = True, worker_concurrency:int = 4, principal:Principal | None = None) -> None
```

Open memory for one tenant.

**Attributes:**

- [**user**](#ontogr_mem-client-async_memory-AsyncMemory-user) – Create, find, and update users.
- [**graph**](#ontogr_mem-client-async_memory-AsyncMemory-graph) – Manage standalone and user graphs and their records.
- [**task**](#ontogr_mem-client-async_memory-AsyncMemory-task) – Read and wait for background tasks.
- [**context**](#ontogr_mem-client-async_memory-AsyncMemory-context) – Manage context templates.
- [**instructions**](#ontogr_mem-client-async_memory-AsyncMemory-instructions) – Read and write default instructions.
- [**ontology**](#ontogr_mem-client-async_memory-AsyncMemory-ontology) – Read and write the tenant's default ontology.
- [**policy**](#ontogr_mem-client-async_memory-AsyncMemory-policy) – Read and change authority policies.
- [**privacy**](#ontogr_mem-client-async_memory-AsyncMemory-privacy) – Plan and execute erasure operations.
- [**data**](#ontogr_mem-client-async_memory-AsyncMemory-data) – Read statistics and export or clear the tenant's data.

When a principal is given, every public method of every namespace requires
one grant on this client's tenant, and a refused call raises NotFoundError.
Without a principal the client has full rights in its tenant.

**Functions:**

- [**close**](#ontogr_mem-client-async_memory-AsyncMemory-close) – Stop the worker and release the projection and memory store connections.

## `close` \{#ontogr_mem-client-async_memory-AsyncMemory-close}

```python
close() -> None
```

Stop the worker and release the projection and memory store connections.

A worker that failed before close was called raises its error after the
connections are released.

## `context` \{#ontogr_mem-client-async_memory-AsyncMemory-context}

```python
context = Context(self._memory_store, tenant)
```

## `data` \{#ontogr_mem-client-async_memory-AsyncMemory-data}

```python
data = Data(tenant, self._memory_store, clear=TenantClearService(self._memory_store, tenant), exporter=TenantExporter(self._memory_store, tenant))
```

## `graph` \{#ontogr_mem-client-async_memory-AsyncMemory-graph}

```python
graph = Graphs(self._memory_store, tenant, keys=keys, node=Nodes(self._memory_store, tenant, keys=keys, queries=queries, search=search, projection=self._projection, embedder=self._embedder, merges=MergeService(self._memory_store, tenant), updates=updates, deletions=deletions), edge=Edges(self._memory_store, tenant, keys=keys, queries=queries, visibility=visibility, explanations=explanations, projection=self._projection, embedder=self._embedder, updates=updates, deletions=deletions), episode=Episodes(self._memory_store, tenant, keys=keys, queries=queries, llm=self._llm, embedder=self._embedder, updates=updates, deletions=deletions), claim=Claims(self._memory_store, tenant, keys=keys, queries=queries), document=Documents(self._memory_store, tenant, keys=keys, llm=self._llm, embedder=self._embedder), review=reviews, feedback=Feedback(self._memory_store, tenant, keys=keys), consolidation=ConsolidationService(self._memory_store, tenant, keys=keys), reflection=ReflectionService(self._memory_store, tenant, keys=keys), lesson=Lessons(self._memory_store, tenant, keys=keys, queries=queries), instructions=instructions, ontology=ontology, search=search, context=context_builder, projection=self._projection, embedder=self._embedder, deletions=deletions)
```

## `instructions` \{#ontogr_mem-client-async_memory-AsyncMemory-instructions}

```python
instructions = Instructions(tenant, service=instructions)
```

## `ontology` \{#ontogr_mem-client-async_memory-AsyncMemory-ontology}

```python
ontology = Ontologies(tenant, service=ontology)
```

## `policy` \{#ontogr_mem-client-async_memory-AsyncMemory-policy}

```python
policy = Policies(service=policies, calibration=CalibrationService(self._memory_store, policies, tenant, keys=keys))
```

## `privacy` \{#ontogr_mem-client-async_memory-AsyncMemory-privacy}

```python
privacy = Privacy(tenant, ErasureService(self._memory_store, tenant, self._projection, extensions=self._erasure_extensions()))
```

## `task` \{#ontogr_mem-client-async_memory-AsyncMemory-task}

```python
task = Tasks(self._memory_store, tenant)
```

## `user` \{#ontogr_mem-client-async_memory-AsyncMemory-user}

```python
user = Users(self._memory_store, tenant, instructions=instructions, projection=self._projection, embedder=self._embedder, deletions=deletions)
```
