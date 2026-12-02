"""Check access control on every public method of the client namespaces."""

import inspect
import json
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from ontogr_mem import AsyncMemory, MemorySettings
from ontogr_mem.access import CallerRateLimiter, Grant, Principal
from ontogr_mem.access.authorizer import METHOD_GRANTS
from ontogr_mem.access.rate_limit import RateLimitedError
from ontogr_mem.errors import NotFoundError


TENANT = "acme"
OTHER_TENANT = "other"
REFUSAL = "tenant or object not found"
CALLER = "caller"


def _resolve(namespace: object, path: str) -> Any:
    """Return the object at a dotted client path such as ``graph.search``."""
    target: Any = namespace
    for part in path.split("."):
        target = getattr(target, part)
    return target


def _required_arguments(method: Callable[..., Any]) -> tuple[list[Any], dict[str, Any]]:
    """Build placeholder arguments for every parameter without a default."""
    positional: list[Any] = []
    keyword: dict[str, Any] = {}
    for parameter in inspect.signature(method).parameters.values():
        if parameter.default is not inspect.Parameter.empty:
            continue
        value: Any = str(uuid4()) if parameter.name.endswith("uuid") else "x"
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY:
            keyword[parameter.name] = value
        else:
            positional.append(value)
    return positional, keyword


async def _invoke(
    method: Callable[..., Any], args: list[Any], kwargs: dict[str, Any]
) -> None:
    """Call a client method and drain it when it returns an async iterator."""
    result = method(*args, **kwargs)
    if inspect.isasyncgen(result):
        async for _ in result:
            pass
    else:
        await result


def _state_path(settings: MemorySettings) -> Path:
    """Return the SQLite file that holds the tenant state."""
    return settings.data_dir / "ontogr_mem.sqlite3"


def _snapshot(settings: MemorySettings) -> list[str]:
    """Return every row of every table except the audit log, as sorted text."""
    connection = sqlite3.connect(_state_path(settings))
    try:
        tables = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name != 'audit_log' ORDER BY name"
            )
        ]
        return [
            f"{table}:{row!r}"
            for table in tables
            for row in sorted(
                connection.execute(f'SELECT * FROM "{table}"').fetchall(), key=repr
            )
        ]
    finally:
        connection.close()


def _decisions(settings: MemorySettings) -> list[tuple[str, str]]:
    """Return (outcome, method) for every access decision the caller made."""
    connection = sqlite3.connect(_state_path(settings))
    try:
        rows = connection.execute(
            "SELECT payload FROM audit_log WHERE actor = ? AND action = ? ORDER BY seq",
            (CALLER, "access.check"),
        ).fetchall()
    finally:
        connection.close()
    decisions = [json.loads(payload) for (payload,) in rows]
    return [(decision["outcome"], decision["method"]) for decision in decisions]


def _denied_principal(path: str) -> Principal:
    """Hold every grant except the one the method needs, plus all on another tenant."""
    required = METHOD_GRANTS[path]
    return Principal(
        id=CALLER,
        grants={
            TENANT: frozenset(
                grant for grant in Grant if grant not in {required, Grant.ADMIN}
            ),
            OTHER_TENANT: frozenset(Grant),
        },
    )


def _allowed_principal(path: str) -> Principal:
    """Hold only the grant the method needs."""
    return Principal(id=CALLER, grants={TENANT: frozenset({METHOD_GRANTS[path]})})


async def _arguments_for(
    settings: MemorySettings, path: str
) -> tuple[list[Any], dict[str, Any]]:
    """Read the parameters of a method from a client without a principal."""
    async with AsyncMemory(TENANT, settings=settings) as memory:
        return _required_arguments(_resolve(memory, path))


def _namespace_methods(namespace: object, prefix: str) -> list[str]:
    """List public coroutine paths of a namespace and its nested namespaces."""
    paths: list[str] = []
    for name in dir(namespace):
        if name.startswith("_"):
            continue
        value = getattr(namespace, name)
        path = f"{prefix}.{name}"
        if inspect.iscoroutinefunction(value) or inspect.isasyncgenfunction(value):
            paths.append(path)
        elif type(value).__module__.startswith("ontogr_mem.api."):
            paths.extend(_namespace_methods(value, path))
    return paths


def _client_method_paths(memory: AsyncMemory) -> list[str]:
    """List the public method paths reachable through the client's namespaces."""
    paths: list[str] = []
    for name in dir(memory):
        if name.startswith("_"):
            continue
        value = getattr(memory, name)
        if type(value).__module__.startswith("ontogr_mem.api."):
            paths.extend(_namespace_methods(value, name))
    return paths


class TestAccessControl:
    """Check that each public method needs its grant and records the decision."""

    @pytest.mark.parametrize("path", sorted(METHOD_GRANTS))
    async def test_refuses_call_without_grant_and_changes_nothing(
        self, tmp_path: Path, path: str
    ) -> None:
        """Raise the refusal, leave the stored state unchanged, and audit it."""
        settings = MemorySettings(data_dir=tmp_path / "state", _env_file=None)
        args, kwargs = await _arguments_for(settings, path)
        before = _snapshot(settings)

        async with AsyncMemory(
            TENANT, settings=settings, principal=_denied_principal(path)
        ) as memory:
            with pytest.raises(NotFoundError) as error:
                await _invoke(_resolve(memory, path), args, kwargs)

        assert error.value.message == REFUSAL
        assert _snapshot(settings) == before
        assert _decisions(settings) == [("denied", path)]

    @pytest.mark.parametrize("path", sorted(METHOD_GRANTS))
    async def test_runs_call_with_grant_after_one_allowed_check(
        self, tmp_path: Path, path: str
    ) -> None:
        """Run the method once the grant is held and audit exactly one check."""
        settings = MemorySettings(data_dir=tmp_path / "state", _env_file=None)
        args, kwargs = await _arguments_for(settings, path)

        async with AsyncMemory(
            TENANT, settings=settings, principal=_allowed_principal(path)
        ) as memory:
            try:
                await _invoke(_resolve(memory, path), args, kwargs)
            except Exception as error:
                assert not (
                    isinstance(error, NotFoundError) and error.message == REFUSAL
                )

        assert _decisions(settings) == [("allowed", path)]

    async def test_refusal_does_not_reveal_whether_the_object_exists(
        self, tmp_path: Path
    ) -> None:
        """Return the same refusal for an existing graph and a missing one."""
        settings = MemorySettings(data_dir=tmp_path / "state", _env_file=None)
        async with AsyncMemory(TENANT, settings=settings) as memory:
            graph = await memory.graph.create(name="Existing")

        async with AsyncMemory(
            TENANT, settings=settings, principal=Principal(id=CALLER, grants={})
        ) as memory:
            with pytest.raises(NotFoundError) as existing:
                await memory.graph.get(graph.uuid)
            with pytest.raises(NotFoundError) as missing:
                await memory.graph.get(str(uuid4()))

        assert existing.value.message == missing.value.message == REFUSAL
        assert existing.value.param == missing.value.param

    async def test_refuses_fact_invalidation_for_write_only_caller(
        self, tmp_path: Path
    ) -> None:
        """Require the forget grant to end a fact, not the write grant."""
        settings = MemorySettings(data_dir=tmp_path / "state", _env_file=None)
        write_only = Principal(id=CALLER, grants={TENANT: frozenset({Grant.WRITE})})

        async with AsyncMemory(
            TENANT, settings=settings, principal=write_only
        ) as memory:
            with pytest.raises(NotFoundError) as error:
                await memory.graph.edge.invalidate(str(uuid4()), str(uuid4()))

        assert error.value.message == REFUSAL
        assert _decisions(settings) == [("denied", "graph.edge.invalidate")]

    async def test_every_public_method_has_a_grant(self, tmp_path: Path) -> None:
        """Fail when a namespace method is reachable without a table row."""
        settings = MemorySettings(data_dir=tmp_path / "state", _env_file=None)
        async with AsyncMemory(TENANT, settings=settings) as memory:
            paths = _client_method_paths(memory)

        assert sorted(set(paths) - set(METHOD_GRANTS)) == []

    @pytest.mark.parametrize(
        ("tenant", "accepted"),
        [("a" * 60, True), ("a" * 61, False), ("a" * 64, False), ("a b", False)],
    )
    def test_grant_keys_follow_the_tenant_id_rule(
        self, tenant: str, accepted: bool
    ) -> None:
        """Accept only grant keys that a client can open as a tenant."""
        grants = {tenant: frozenset({Grant.READ})}

        if accepted:
            assert Principal(id=CALLER, grants=grants).grants == grants
        else:
            with pytest.raises(ValueError, match="invalid tenant id"):
                Principal(id=CALLER, grants=grants)


class TestCallerRateLimiter:
    """Check per-caller token buckets for servers that apply limits."""

    def test_refuses_caller_whose_bucket_is_empty_until_it_refills(self) -> None:
        """Keep callers separate and refill tokens with elapsed time."""
        now = [0.0]
        limiter = CallerRateLimiter(
            writes_per_minute=2, reads_per_minute=10, clock=lambda: now[0]
        )
        limiter.check("first", "write")
        limiter.check("first", "write")
        with pytest.raises(RateLimitedError):
            limiter.check("first", "write")

        limiter.check("second", "write")
        now[0] = 30.0
        limiter.check("first", "write")
        with pytest.raises(RateLimitedError):
            limiter.check("first", "write")
