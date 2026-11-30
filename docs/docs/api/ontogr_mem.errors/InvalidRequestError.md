---
title: ontogr_mem.errors.InvalidRequestError
sidebar_label: InvalidRequestError
---

# `ontogr_mem.errors.InvalidRequestError` \{#ontogr_mem-errors-InvalidRequestError}

Bases: <code>[OntogrMemError](OntogrMemError.md)</code>

A request field has an invalid value.

**Functions:**

- [**from_validation**](#ontogr_mem-errors-InvalidRequestError-from_validation) – Translate the first validation failure to a public request error.

**Attributes:**

- [**code**](#ontogr_mem-errors-InvalidRequestError-code) –
- [**details**](#ontogr_mem-errors-InvalidRequestError-details) –
- [**message**](#ontogr_mem-errors-InvalidRequestError-message) –
- [**param**](#ontogr_mem-errors-InvalidRequestError-param) –

## `code` \{#ontogr_mem-errors-InvalidRequestError-code}

```python
code = 'invalid_request'
```

## `details` \{#ontogr_mem-errors-InvalidRequestError-details}

```python
details = details
```

## `from_validation` \{#ontogr_mem-errors-InvalidRequestError-from_validation}

```python
from_validation(error:ValidationError) -> Self
```

Translate the first validation failure to a public request error.

## `message` \{#ontogr_mem-errors-InvalidRequestError-message}

```python
message = message
```

## `param` \{#ontogr_mem-errors-InvalidRequestError-param}

```python
param = param
```
