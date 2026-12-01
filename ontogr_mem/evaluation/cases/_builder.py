"""Shared construction of declarative steps for ported gold cases."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.ontology import EdgeType
from ontogr_mem.models.policy import SourceClass


class GoldCaseBuilder:
    """Build the public-client steps used by derivation and policy cases."""

    @staticmethod
    def states_expect(states: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Return the expectation mapping for one set of claim states."""
        return {"states": states}

    @staticmethod
    def case(
        identifier: str,
        title: str,
        expect: dict[str, Any],
        *,
        steps: list[dict[str, Any]] | None = None,
        checks: list[dict[str, Any]] | None = None,
        excluded_reason: str | None = None,
        expected_failure: str | None = None,
        model_outputs: list[dict[str, Any]] | None = None,
        scripted: bool = False,
        category: str = "derivation",
    ) -> dict[str, Any]:
        """Assemble one case around its expectation.

        Args:
            identifier: Case identifier within its category.
            title: Short description of the behavior.
            expect: Expected behavior, kept as written for review.
            category: Category used in the case id and evaluation report.
            steps: Public-client steps to run, when the case is portable.
            checks: Runner checks that cover every expectation.
            excluded_reason: Why the case cannot run through the public client.
            expected_failure: Why a ported case is expected not to pass.
            model_outputs: Scripted extraction responses, one per episode write.
            scripted: Whether the case uses a fixed embedder and scripted model.

        Returns:
            One declarative case for the evaluation runner.
        """
        case: dict[str, Any] = {
            "id": f"{category}-{identifier}",
            "category": category,
            "title": title,
            "expect": expect,
        }
        if steps is not None:
            case["steps"] = steps
        if checks is not None:
            case["checks"] = checks
        if excluded_reason is not None:
            case["excluded_reason"] = excluded_reason
        if expected_failure is not None:
            case["expected_failure"] = expected_failure
        if model_outputs is not None:
            case["model_outputs"] = model_outputs
        if scripted:
            case["scripted"] = True
        return case

    @staticmethod
    def ontology_step(
        predicate: str,
        cardinality: Literal["single", "multi"],
        *,
        category: str = "derivation",
    ) -> dict[str, Any]:
        """Build the ontology step that gives a slot its declared cardinality."""
        return {
            "call": "graph.set_ontology",
            "args": {
                "graph_uuid": "$graph.uuid",
                "entity_types": [],
                "edge_types": [EdgeType(name=predicate, cardinality=cardinality)],
            },
        }

    @staticmethod
    def edge_step(
        label: str,
        value: str,
        *,
        predicate: str,
        valid_at: datetime | None,
        invalid_at: datetime | None = None,
        source_id: str,
        source_class: SourceClass,
        subject: str = "Alice",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Build a direct edge write that saves its fact and claim identifiers.

        Args:
            label: Case-local name used for the saved identifiers.
            value: Target node name, which is also the stated value.
            predicate: Upper snake case predicate of the slot.
            valid_at: World time when the statement starts.
            invalid_at: World time when the statement ends, when stated.
            source_id: Source that made the statement.
            source_class: Authority class of the source.
            subject: Name of the subject node shared by the case.
            idempotency_key: Key that makes the written episode identifiable.

        Returns:
            One declarative step for the evaluation runner.
        """
        arguments: dict[str, Any] = {
            "graph_uuid": "$graph.uuid",
            "source_node": EdgeNodeRef(name=subject),
            "target_node": EdgeNodeRef(name=value),
            "fact_name": predicate,
            "fact": f"{label} {value}",
            "valid_at": valid_at,
            "invalid_at": invalid_at,
            "source_id": source_id,
            "source_class": source_class,
        }
        if idempotency_key is not None:
            arguments["idempotency_key"] = idempotency_key
        return {
            "call": "graph.edge.add",
            "args": arguments,
            "save": {
                f"edge.{label}": "edge_uuid",
                f"claim.{label}": "claim_uuids.0",
            },
        }

    @staticmethod
    def episode_step(
        content: str,
        *,
        reference_time: datetime,
        source_class: SourceClass,
        source_id: str | None = None,
    ) -> dict[str, Any]:
        """Build a text episode write that carries a scripted extraction output.

        Args:
            content: Episode text containing the names and quote of the script.
            reference_time: Observation time of the episode.
            source_class: Authority class carried by every extracted claim.
            source_id: Identifier of the source within its class.

        Returns:
            One declarative step for the evaluation runner.
        """
        arguments: dict[str, Any] = {
            "graph_uuid": "$graph.uuid",
            "data": content,
            "reference_time": reference_time,
            "source_class": source_class,
        }
        if source_id is not None:
            arguments["source_id"] = source_id
        return {"call": "graph.episode.add", "args": arguments}

    @staticmethod
    def extraction_output(
        fact: str,
        *,
        subject: str,
        object_name: str,
        predicate: str,
        quote: str,
        kind: Literal["assert", "end", "void"] = "assert",
        valid_at: datetime | None = None,
        invalid_at: datetime | None = None,
        hint_down: int = 0,
    ) -> dict[str, Any]:
        """Build one scripted extraction response with its two entities.

        Args:
            fact: Text of the claim, used to identify it in explanations.
            subject: Name of the subject entity.
            object_name: Name of the object entity.
            predicate: Upper snake case relation name.
            quote: Span of the episode that supports the claim.
            kind: Asserted statement or an end or void marker.
            valid_at: Start of the stated interval, when given.
            invalid_at: End of the stated interval, moved to the marker time.
            hint_down: Number of ranks the source's own text lowers.

        Returns:
            One model response for the scripted extraction model.
        """
        claim: dict[str, Any] = {
            "subject": subject,
            "predicate": predicate,
            "object_entity": object_name,
            "fact": fact,
            "kind": kind,
            "quote": quote,
        }
        if valid_at is not None:
            claim["valid_at"] = valid_at.isoformat()
        if invalid_at is not None:
            claim["invalid_at"] = invalid_at.isoformat()
        if hint_down:
            claim["hint_down"] = hint_down
        return {
            "entities": [
                {"name": subject, "type": "other", "quote": subject},
                {"name": object_name, "type": "other", "quote": object_name},
            ],
            "claims": [claim],
        }

    @staticmethod
    def list_at_step(label: str, moment: datetime) -> dict[str, Any]:
        """Build a world-time edge list saved under ``at.<label>``."""
        return {
            "call": "graph.edge.list",
            "args": {"graph_uuid": "$graph.uuid", "as_of": moment},
            "save": f"at.{label}",
        }

    @staticmethod
    def explain_step(label: str) -> dict[str, Any]:
        """Build an explanation read of the fact saved for one claim.

        Args:
            label: Case-local name of the claim whose fact is explained.

        Returns:
            One declarative step for the evaluation runner.
        """
        return {
            "call": "graph.edge.explain",
            "args": {
                "graph_uuid": "$graph.uuid",
                "edge_uuid": f"$edge.{label}",
            },
            "save": f"explain.{label}",
        }

    @staticmethod
    def list_step() -> dict[str, Any]:
        """Build a current-fact list read saved under ``current``."""
        return {
            "call": "graph.edge.list",
            "args": {"graph_uuid": "$graph.uuid"},
            "save": "current",
        }
