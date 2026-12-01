"""Run gold cases through the public client and summarize their results."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4

from ontogr_mem.evaluation.grading import ExpectationGrader, SavedValues
from ontogr_mem.evaluation.scripted import ScriptedCaseModels


@dataclass(frozen=True, slots=True)
class CaseOutcome:
    """The verdict for one case and its unchanged expectation."""

    case_id: str
    category: str
    title: str
    passed: bool
    failures: tuple[str, ...] = ()
    error: str | None = None
    expected_failure: bool = False
    unexpected_pass: bool = False
    expected_failure_reason: str | None = None
    expectation: Any = None


@dataclass(slots=True)
class CategoryOutcome:
    """Counts and case details for one selected category."""

    total: int = 0
    passed: int = 0
    failed: int = 0
    expected_failures: int = 0
    unexpected_passes: int = 0
    outcomes: list[CaseOutcome] = field(default_factory=list)


@dataclass(slots=True)
class EvaluationReport:
    """Results for selected categories and cases excluded from execution."""

    categories: dict[str, CategoryOutcome]
    excluded: dict[str, list[dict[str, str]]] = field(default_factory=dict)


class EvaluationRunner:
    """Execute declarative public-client steps and compare reported values."""

    # A task that calls a real model can take minutes when the endpoint is slow.
    TASK_TIMEOUT_SECONDS = 300.0

    def __init__(self) -> None:
        """Prepare the models that scripted cases use instead of the endpoint."""
        self._case_models = ScriptedCaseModels()

    async def run_case(
        self,
        memory: Any,
        case: dict[str, Any],
        *,
        reopen: Callable[[], Awaitable[Any]] | None = None,
    ) -> CaseOutcome:
        """Run a case's public-client steps and check every expectation.

        A case contains ``steps`` with a dotted public method name, optional ``args``
        and optional ``save`` key. Checks in ``checks`` compare saved values. The
        original ``expect`` mapping is retained in the outcome for audit purposes.
        A ``client.reopen`` step continues the case on the client that ``reopen``
        returns, which must read the same tenant and state.
        """
        case_id = str(case["id"])
        category = str(case["category"])
        saved = SavedValues()
        grader = ExpectationGrader(saved)
        failures: list[str] = []
        error: str | None = None
        try:
            if not case.get("steps") and case.get("expect") and not case.get("checks"):
                failures.append("Case has expectations but no public-client checks.")
            for step in case.get("steps", []):
                if step["call"] != "client.reopen":
                    await self._run_and_save(memory, step, saved)
                elif reopen is None:
                    raise ValueError("The case reopens its client, which needs reopen.")
                else:
                    memory = await reopen()
            for check in case.get("checks", []):
                failures.extend(grader.grade(check))
        except AssertionError:
            # A missing recording must fail the run and name its file.
            raise
        except Exception as exception:  # A case error must not stop later cases.
            error = f"{type(exception).__name__}: {exception}"
            failures.append(error)
        reason = case.get("expected_failure")
        # A known gap that holds all its checks counts as passed and needs review.
        unexpected_pass = bool(reason and not failures)
        return CaseOutcome(
            case_id=case_id,
            category=category,
            title=str(case.get("title", "")),
            passed=not failures,
            failures=tuple(failures),
            error=error,
            expected_failure=bool(reason and failures),
            unexpected_pass=unexpected_pass,
            expected_failure_reason=str(reason) if reason else None,
            expectation=case.get("expect"),
        )

    async def run_evaluation(
        self,
        memory_factory: Callable[..., Any],
        cases: Sequence[dict[str, Any]],
        *,
        categories: Sequence[str] | None = None,
    ) -> EvaluationReport:
        """Run selected cases, keeping excluded cases outside category scores."""
        selected = list(
            dict.fromkeys(categories or [case["category"] for case in cases])
        )
        report = EvaluationReport(
            categories={name: CategoryOutcome() for name in selected}
        )
        for case in cases:
            category = str(case["category"])
            if category not in report.categories:
                continue
            exclusion = case.get("excluded_reason")
            if exclusion:
                report.excluded.setdefault(category, []).append(
                    {"id": str(case["id"]), "reason": str(exclusion)}
                )
                continue
            try:
                outcome = await self._execute_case(memory_factory, case)
            except Exception as exception:  # Keep an infrastructure error case-local.
                reason = case.get("expected_failure")
                outcome = CaseOutcome(
                    case_id=str(case["id"]),
                    category=category,
                    title=str(case.get("title", "")),
                    passed=False,
                    failures=(f"{type(exception).__name__}: {exception}",),
                    error=f"{type(exception).__name__}: {exception}",
                    expected_failure=bool(reason),
                    expected_failure_reason=str(reason) if reason else None,
                    expectation=case.get("expect"),
                )
            counts = report.categories[category]
            counts.total += 1
            counts.outcomes.append(outcome)
            if outcome.passed:
                counts.passed += 1
                counts.unexpected_passes += int(outcome.unexpected_pass)
            else:
                counts.failed += 1
                counts.expected_failures += int(outcome.expected_failure)
        return report

    def score(self, report: EvaluationReport) -> dict[str, float]:
        """Return passed cases divided by executed cases for each category."""
        return {
            category: result.passed / result.total if result.total else 0.0
            for category, result in report.categories.items()
        }

    async def _execute_case(
        self, factory: Callable[..., Any], case: dict[str, Any]
    ) -> CaseOutcome:
        """Run a case and close the clients it opened."""
        arguments = self._case_models.client_arguments(case)
        if any(step["call"] == "client.reopen" for step in case.get("steps", [])):
            # A reopened client has to name the tenant that wrote the state.
            arguments["tenant"] = f"gold-{uuid4().hex}"
        async with AsyncExitStack() as stack:

            async def open_client() -> Any:
                value = factory(**arguments)
                memory = await value if inspect.isawaitable(value) else value
                if hasattr(memory, "__aenter__") and hasattr(memory, "__aexit__"):
                    return await stack.enter_async_context(memory)
                return memory

            return await self.run_case(await open_client(), case, reopen=open_client)

    async def _run_and_save(
        self, memory: Any, step: dict[str, Any], saved: SavedValues
    ) -> None:
        """Run one step and keep the result, or the error type when captured."""
        error_key = step.get("capture_error")
        try:
            value = await self._run_step(memory, step, saved)
        except Exception as exception:
            if error_key is None:
                raise
            saved.save(str(error_key), type(exception).__name__)
            return
        if error_key is not None:
            saved.save(str(error_key), None)
        if "pick" in step:
            value = saved.read(str(step["pick"]), value)
        if "save" in step:
            saved.save(step["save"], value)

    async def _run_step(
        self, memory: Any, step: dict[str, Any], saved: SavedValues
    ) -> Any:
        """Call one public client method and wait for a returned task when needed."""
        target = memory
        for component in str(step["call"]).split("."):
            target = getattr(target, component)
        arguments = saved.resolve(step.get("args", {}))
        value = target(**arguments)
        if inspect.isawaitable(value):
            value = await value
        result = value
        task = getattr(value, "task", value if hasattr(value, "status") else None)
        if task is not None and hasattr(memory, "task"):
            finished = await memory.task.wait(
                task.uuid, timeout=self.TASK_TIMEOUT_SECONDS
            )
            if not hasattr(result, "task"):
                result = finished
        return result

    def to_dict(self, report: EvaluationReport) -> dict[str, Any]:
        """Convert report dataclasses to JSON-compatible mappings."""
        return asdict(report)
