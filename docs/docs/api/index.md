---
title: Python API
sidebar_position: 1
sidebar_class_name: ontogr-hidden
---

# Python API

These pages are generated from the source docstrings by griffe2md. They give
the signatures, parameters, returns, and exceptions of the public packages.
The guides under [Get started](../get-started/python-app.mdx) show the same
objects in context.

| Package | Contents |
| --- | --- |
| [ontogr_mem.client](ontogr_mem.client/index.md) | The `AsyncMemory` client for one tenant. |
| [ontogr_mem.errors](ontogr_mem.errors/index.md) | The base error and the store and extra errors. |
| [ontogr_mem.service.contracts](ontogr_mem.service.contracts/index.md) | Requests, receipts, job views, and result contracts. |

Import `AsyncMemory` from `ontogr_mem.client` and the errors from `ontogr_mem.errors`.
The top-level package exports `AsyncMemory`, `MemorySettings`, and `__version__`. Descriptions of the verbs and
the grant model are in [Python API reference](../reference/python-api.mdx).
