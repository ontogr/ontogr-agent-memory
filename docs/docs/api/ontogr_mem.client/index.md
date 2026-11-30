---
title: ontogr_mem.client
sidebar_position: 2
---


# `ontogr_mem.client` \{#ontogr_mem-client}

Public async access to one Tenant's memory.

**Modules:**

- [**async_memory**](async_memory/index.md) – Async entry point for tenant-scoped memory operations.
- [**memory**](memory/index.md) – The async Memory client for one Tenant.
- [**remote**](remote/index.md) – MCP-backed implementation of the Memory service boundary.

**Classes:**

- [**AsyncMemory**](async_memory/AsyncMemory.md) – Open memory for one tenant.
- [**EntityPage**](EntityPage.md) – One page of active entities.
- [**Memory**](memory/Memory-ref.md) – A client bound to one Tenant and the fixed local Principal.
- [**Modality**](Modality.md) – Whether the fact is claimed to hold, planned, conditional, or desired.
- [**OntologyView**](OntologyView.md) – Ontology vocabulary exposed to callers.
- [**StaleEpisodePage**](StaleEpisodePage.md) – One page of stale episodes and the current ontology version.
