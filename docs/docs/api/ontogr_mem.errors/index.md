---
title: ontogr_mem.errors
sidebar_position: 3
---


# `ontogr_mem.errors` \{#ontogr_mem-errors}

Errors raised by the package.

**Classes:**

- [**AgentMemoryError**](AgentMemoryError.md) – Root of every error the package raises.
- [**AlreadyExistsError**](AlreadyExistsError.md) – The tenant already has a resource with this identifier.
- [**AmbiguousNameError**](AmbiguousNameError.md) – A name resolves to more than one entity.
- [**ConfigurationError**](ConfigurationError.md) – A required dependency or setting is missing or invalid.
- [**IdempotencyConflictError**](IdempotencyConflictError.md) – The request key already belongs to a different request.
- [**InvalidIdentifierError**](InvalidIdentifierError.md) – A resource identifier is malformed.
- [**InvalidRequestError**](InvalidRequestError.md) – A request field has an invalid value.
- [**MergeBlockedError**](MergeBlockedError.md) – The merge would combine conflicting identities or time intervals.
- [**MissingExtraError**](MissingExtraError.md) – One or more optional extras are not installed.
- [**NotFoundError**](NotFoundError.md) – The requested resource is absent from the current tenant.
- [**OntogrMemError**](OntogrMemError.md) – An error with a stable code and an optional request parameter.
- [**StaleVersionError**](StaleVersionError.md) – The supplied version no longer describes the saved state.
- [**StoreError**](StoreError.md) – Base class for every error a store raises.
- [**StoreInUseError**](StoreInUseError.md) – The local store is already owned by another process.
- [**TaskTimeoutError**](TaskTimeoutError.md) – The task did not reach a terminal status within the wait time.
- [**UnsupportedFilterError**](UnsupportedFilterError.md) – The requested scope cannot apply the filter.
