"""Exercise copy detection, support counts and origin erasure through the client.

The tests write statements with explicit source identifiers so that copy decisions
are driven by recorded text fingerprints rather than by a language model.
"""

from collections.abc import Callable
from typing import Any

import pytest

from ontogr_mem.evaluation.scripted import FixedEmbedder
from ontogr_mem.models.edges import EdgeNodeRef
from ontogr_mem.models.ontology import EdgeType
from ontogr_mem.models.policy import SourceClass
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.database import StateDatabase
from tests.integration.helpers.replay import RecordedEmbedder, recording_path


_ORIGINAL = (
    "Ada lives in Pune and works at Acme Corporation every weekday morning "
    "in the city center."
)
_HEADER = f"Forwarded note: {_ORIGINAL}"
_TYPO = _ORIGINAL.replace("Acme", "Acmeh")
_TRIMMED = _ORIGINAL.removeprefix("Ada lives in ")
_PARAPHRASE = (
    "Acme Corporation employs Ada while she resides in Pune and starts work "
    "each weekday morning downtown."
)
_EXCERPT = " ".join(_ORIGINAL.split()[4:16])
_PERIODIC = "alpha beta gamma delta epsilon alpha beta gamma delta epsilon alpha beta"
_PERIODIC_EDIT = (
    "alpha beta gamma delta epsilon alpha beta gamma delta epsilon alpha zeta"
)


class TestCopiesSupport:
    """Verify origin sharing, independent support and evidence reporting."""

    async def _add_edge(
        self,
        memory: Any,
        graph_uuid: str,
        fact: str,
        source_id: str,
        *,
        object_name: str = "Pune",
        source_class: SourceClass = SourceClass.RECORD,
    ) -> str:
        """Commit one statement from one source and return its fact identifier."""
        added = await memory.graph.edge.add(
            graph_uuid,
            source_node=EdgeNodeRef(name="Ada"),
            target_node=EdgeNodeRef(name=object_name),
            fact_name="LIVES_IN",
            fact=fact,
            source_id=source_id,
            source_class=source_class,
        )
        done = await memory.task.wait(added.task.uuid, timeout=15)
        assert done.status == "succeeded"
        return added.edge_uuid

    async def test_exact_repeat_counts_as_one_origin(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """Two sources repeating one statement count as one origin."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="copies-exact-repeat")
        uuid = await self._add_edge(memory, graph.uuid, _ORIGINAL, "writer-alpha")
        await self._add_edge(memory, graph.uuid, _ORIGINAL, "writer-beta")

        edge = await memory.graph.edge.get(graph.uuid, uuid)

        assert edge.support_count == 1
        assert edge.confidence == 0.5
        assert_artifact(
            recording_path(
                "test_copies_support",
                "test_exact_repeat_counts_as_one_origin",
                kind="artifacts",
            ),
            {"support_count": edge.support_count, "confidence": edge.confidence},
        )

    @pytest.mark.parametrize(
        "variant",
        [
            pytest.param(_HEADER, id="header"),
            pytest.param(_TYPO, id="typo"),
            pytest.param(_TRIMMED, id="trimmed"),
        ],
    )
    async def test_forward_and_typo_are_copies(
        self,
        memory_factory: Callable[..., Any],
        embedder: RecordedEmbedder,
        variant: str,
    ) -> None:
        """A forwarded header, a typo and a trimmed line keep the first origin."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="copies-light-edits")
        uuid = await self._add_edge(memory, graph.uuid, _ORIGINAL, "writer-alpha")
        await self._add_edge(memory, graph.uuid, variant, "writer-beta")

        edge = await memory.graph.edge.get(graph.uuid, uuid)

        assert edge.support_count == 1
        assert edge.confidence == 0.5
        assert_artifact(
            recording_path(
                "test_copies_support",
                "test_forward_and_typo_are_copies",
                kind="artifacts",
            ),
            {"support_count": edge.support_count, "confidence": edge.confidence},
        )

    async def test_excerpt_and_contained_text_are_copies(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """An excerpt of one statement takes the origin of the full statement."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="copies-excerpt")
        uuid = await self._add_edge(memory, graph.uuid, _ORIGINAL, "writer-alpha")
        await self._add_edge(memory, graph.uuid, _EXCERPT, "writer-beta")

        edge = await memory.graph.edge.get(graph.uuid, uuid)

        assert edge.support_count == 1
        assert edge.confidence == 0.5
        assert_artifact(
            recording_path(
                "test_copies_support",
                "test_excerpt_and_contained_text_are_copies",
                kind="artifacts",
            ),
            {"support_count": edge.support_count, "confidence": edge.confidence},
        )

    async def test_paraphrases_stay_independent(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """Unrelated wording gives each source its own origin."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="copies-paraphrases")
        uuid = await self._add_edge(memory, graph.uuid, _ORIGINAL, "writer-alpha")
        await self._add_edge(memory, graph.uuid, _PARAPHRASE, "writer-beta")

        edge = await memory.graph.edge.get(graph.uuid, uuid)

        assert edge.support_count == 2
        assert edge.confidence == 0.55
        assert_artifact(
            recording_path(
                "test_copies_support",
                "test_paraphrases_stay_independent",
                kind="artifacts",
            ),
            {"support_count": edge.support_count, "confidence": edge.confidence},
        )

    async def test_light_edit_of_a_short_repetitive_text_is_a_copy(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """A light edit keeps the origin even when few distinct shingles remain."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="copies-short-edit")
        uuid = await self._add_edge(memory, graph.uuid, _PERIODIC, "writer-alpha")
        await self._add_edge(memory, graph.uuid, _PERIODIC_EDIT, "writer-beta")

        edge = await memory.graph.edge.get(graph.uuid, uuid)

        assert edge.support_count == 1

    async def test_same_source_id_in_another_class_is_another_source(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Source ids repeat across classes, so the same id is not one source."""
        memory = await memory_factory(embedder=FixedEmbedder())
        graph = await memory.graph.create(graph_id="copies-source-class")
        uuid = await self._add_edge(
            memory,
            graph.uuid,
            _ORIGINAL,
            "shared-id",
            source_class=SourceClass.RECORD,
        )
        await self._add_edge(
            memory,
            graph.uuid,
            _PARAPHRASE,
            "shared-id",
            source_class=SourceClass.INFORMAL,
        )

        edge = await memory.graph.edge.get(graph.uuid, uuid)

        assert edge.support_count == 2

    async def test_no_text_stored_in_origins_table(
        self,
        memory_factory: Callable[..., Any],
        embedder: RecordedEmbedder,
        settings: Any,
    ) -> None:
        """The origin index holds hashed keys, hashes and opaque identifiers."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="copies-hash-only")
        await self._add_edge(memory, graph.uuid, _ORIGINAL, "writer-alpha")
        with StateDatabase(settings) as connection:
            rows = connection.execute(
                "SELECT origin_id, text_hash, shingle FROM origins"
            ).fetchall()

        assert rows
        for origin_id, text_hash, shingle in rows:
            assert origin_id.isalnum() or "-" in origin_id
            assert len(text_hash) == 64
            assert int(text_hash, 16) >= 0
            assert isinstance(shingle, int)
        dumped = repr(rows)
        assert "Acme" not in dumped
        assert "Pune" not in dumped

    async def test_support_and_confidence_do_not_change_dispute_winner(
        self, memory_factory: Callable[..., Any], embedder: RecordedEmbedder
    ) -> None:
        """A stronger class wins a single-valued slot regardless of support."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="copies-dispute")
        await memory.graph.set_ontology(
            graph.uuid,
            entity_types=[],
            edge_types=[EdgeType(name="LIVES_IN", cardinality="single")],
        )
        await self._add_edge(
            memory,
            graph.uuid,
            _ORIGINAL,
            "weak-alpha",
            object_name="Mumbai",
            source_class=SourceClass.INFORMAL,
        )
        await self._add_edge(
            memory,
            graph.uuid,
            _PARAPHRASE,
            "weak-beta",
            object_name="Mumbai",
            source_class=SourceClass.INFORMAL,
        )
        await self._add_edge(
            memory,
            graph.uuid,
            "Ada lives in Pune as her recorded residence this year.",
            "strong-alpha",
            object_name="Pune",
            source_class=SourceClass.RECORD,
        )

        edges = await memory.graph.edge.list(graph.uuid)

        assert len(edges.items) == 1
        assert edges.items[0].target_node_name == "Pune"
        assert edges.items[0].support_count == 1
        assert_artifact(
            recording_path(
                "test_copies_support",
                "test_support_and_confidence_do_not_change_dispute_winner",
                kind="artifacts",
            ),
            {
                "winner": edges.items[0].target_node_name,
                "support_count": edges.items[0].support_count,
            },
        )

    async def test_graph_delete_removes_origin_rows(
        self,
        memory_factory: Callable[..., Any],
        embedder: RecordedEmbedder,
        settings: Any,
    ) -> None:
        """Graph deletion clears every table with a graph_uuid column."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="copies-graph-delete")
        await self._add_edge(memory, graph.uuid, _ORIGINAL, "writer-alpha")
        with StateDatabase(settings) as connection:
            before = connection.execute(
                "SELECT COUNT(*) FROM origins WHERE graph_uuid = ?", (graph.uuid,)
            ).fetchone()[0]
        assert before > 0

        task = await memory.graph.delete(graph.uuid)
        done = await memory.task.wait(task.uuid, timeout=20)

        assert done.status == "succeeded"
        with StateDatabase(settings) as connection:
            remaining = connection.execute(
                "SELECT COUNT(*) FROM origins WHERE graph_uuid = ?", (graph.uuid,)
            ).fetchone()[0]
        assert remaining == 0
        assert_artifact(
            recording_path(
                "test_copies_support",
                "test_graph_delete_removes_origin_rows",
                kind="artifacts",
            ),
            {"had_origins": before > 0, "origins_after": remaining},
        )

    async def test_origin_rows_are_erased(
        self,
        memory_factory: Callable[..., Any],
        embedder: RecordedEmbedder,
        settings: Any,
    ) -> None:
        """Erasing a person removes the origin rows written for their claims."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id="copies-erasure")
        uuid = await self._add_edge(memory, graph.uuid, _ORIGINAL, "writer-alpha")
        edge = await memory.graph.edge.get(graph.uuid, uuid)
        with StateDatabase(settings) as connection:
            before = connection.execute(
                "SELECT COUNT(*) FROM origins WHERE graph_uuid = ?", (graph.uuid,)
            ).fetchone()[0]
        assert before > 0

        plan = await memory.privacy.plan_erasure(
            graph.uuid, node_uuid=edge.source_node_uuid
        )
        task = await memory.privacy.erase(plan_token=plan.plan_token, actor="operator")
        done = await memory.task.wait(task.uuid, timeout=20)

        assert done.status == "succeeded"
        with StateDatabase(settings) as connection:
            remaining = connection.execute(
                "SELECT origin_id, text_hash, shingle FROM origins "
                "WHERE graph_uuid = ?",
                (graph.uuid,),
            ).fetchall()
        assert remaining == []
        assert_artifact(
            recording_path(
                "test_copies_support",
                "test_origin_rows_are_erased",
                kind="artifacts",
            ),
            {"had_origins": before > 0, "origins_after": len(remaining)},
        )
