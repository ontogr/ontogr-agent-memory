---
title: ontogr_mem.errors.InvalidChange
sidebar_label: InvalidChange
---

# `ontogr_mem.errors.InvalidChange` \{#ontogr_mem-errors-InvalidChange}

```python
InvalidChange(message:str, item:str = '', hint:str = '') -> None
```

Bases: <code>[AgentMemoryError](AgentMemoryError.md)</code>

A change set would produce an invalid catalog.

`item` names the conflicting thing; `hint` says what to do instead.

**Attributes:**

- [**hint**](#ontogr_mem-errors-InvalidChange-hint) –
- [**item**](#ontogr_mem-errors-InvalidChange-item) –

## `hint` \{#ontogr_mem-errors-InvalidChange-hint}

```python
hint = hint
```

## `item` \{#ontogr_mem-errors-InvalidChange-item}

```python
item = item
```
