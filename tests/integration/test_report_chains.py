"""Exercise report chains in edge explanations through the public client.

Reported claims are seeded into the memory store because they make no fact of their own;
the fact being explained comes from a direct edge write with recorded embeddings.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from ontogr_mem.models.claims import ReportLink
from ontogr_mem.models.edges import Edge, EdgeNodeRef
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import ClaimRecord, EpisodeRecord
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.database import StateDatabase
from tests.integration.helpers.replay import RecordedEmbedder, recording_path


_FACT_TEXT = "Ada lives in Pune with her family this year."


def _link(name: str, source_class: SourceClass, uuid: str | None = None) -> ReportLink:
    """Create one speaker link for a reported statement."""
    return ReportLink(
        name=name,
        node_uuid=uuid or str(uuid4()),
        source_class=source_class,
    )


class TestReportChains:
    """Verify weakest-link ranks and chain notes in explanations."""

    async def _fact(
        self,
        memory_factory: Callable[..., Any],
        embedder: RecordedEmbedder,
        graph_id: str,
    ) -> tuple[Any, Edge, Any]:
        """Create one graph and a committed edge with a recorded embedder."""
        memory = await memory_factory(embedder=embedder)
        graph = await memory.graph.create(graph_id=graph_id)
        added = await memory.graph.edge.add(
            graph.uuid,
            source_node=EdgeNodeRef(name="Ada"),
            target_node=EdgeNodeRef(name="Pune"),
            fact_name="LIVES_IN",
            fact=_FACT_TEXT,
        )
        assert (await memory.task.wait(added.task.uuid, timeout=15)).status == (
            "succeeded"
        )
        return memory, await memory.graph.edge.get(graph.uuid, added.edge_uuid), graph

    async def _reported(
        self,
        *,
        settings: MemorySettings,
        tenant: str,
        fact: Edge,
        links: list[ReportLink],
        source_class: SourceClass = SourceClass.RECORD,
        source_id: str = "relay-source",
        episode_text: str | None = None,
    ) -> str:
        """Seed one reported claim in the fact's slot."""
        now = datetime.now(UTC)
        episode_uuid = str(uuid4())
        claim_uuid = str(uuid4())
        episode = (
            EpisodeRecord(
                uuid=episode_uuid,
                tenant=tenant,
                graph_uuid=fact.graph_uuid,
                content=episode_text,
                source="message",
                speaker=links[-1].name if links else None,
                reference_time=now,
                source_id=source_id,
                source_class=source_class.value,
                created_at=now,
            )
            if episode_text is not None
            else None
        )
        claim = ClaimRecord(
            uuid=claim_uuid,
            tenant=tenant,
            graph_uuid=fact.graph_uuid,
            episode_uuid=episode_uuid,
            subject_uuid=fact.source_node_uuid,
            predicate=fact.name,
            object_uuid=fact.target_node_uuid,
            fact=fact.fact,
            kind="assert",
            modality="reported",
            valid_at=now,
            observed_at=now,
            recorded_at=now,
            source_id=source_id,
            source_class=source_class.value,
            via=links,
        )
        memory_store = ServiceBootstrap(settings).memory_store()
        try:

            def work(transaction: Any) -> None:
                if episode is not None:
                    transaction.insert_episode(tenant, episode)
                transaction.insert_claims(tenant, [claim])

            await memory_store.write(work)
        finally:
            await memory_store.close()
        return claim_uuid

    def _rank(self, notes: list[str]) -> int:
        """Read the report rank from one claim's explanation notes."""
        note = next(note for note in notes if note.startswith("report rank "))
        return int(note.removeprefix("report rank ").split()[0])

    async def test_weak_link_caps_report_rank(
        self,
        memory_factory: Callable[..., Any],
        embedder: RecordedEmbedder,
        settings: MemorySettings,
        tenant: str,
    ) -> None:
        """The weaker of two speakers caps a report's rank."""
        memory, fact, _ = await self._fact(memory_factory, embedder, "chains-weak-link")
        strong = await self._reported(
            settings=settings,
            tenant=tenant,
            fact=fact,
            links=[
                _link("Alice", SourceClass.RECORD),
                _link("Bob", SourceClass.PRIMARY),
            ],
        )
        weak = await self._reported(
            settings=settings,
            tenant=tenant,
            fact=fact,
            links=[
                _link("Carol", SourceClass.INFORMAL),
                _link("Dan", SourceClass.RECORD),
            ],
            source_id="other-relay",
        )

        explanation = await memory.graph.edge.explain(fact.graph_uuid, fact.uuid)
        notes = {item.claim.uuid: item.notes for item in explanation.claims}

        assert self._rank(notes[strong]) == 2
        assert self._rank(notes[weak]) == 0
        assert_artifact(
            recording_path(
                "test_report_chains",
                "test_weak_link_caps_report_rank",
                kind="artifacts",
            ),
            {"strong_rank": 2, "weak_rank": 0},
        )

    async def test_extra_hop_lowers_rank(
        self,
        memory_factory: Callable[..., Any],
        embedder: RecordedEmbedder,
        settings: MemorySettings,
        tenant: str,
    ) -> None:
        """Each additional relay lowers a report by one rank."""
        memory, fact, _ = await self._fact(
            memory_factory, embedder, "chains-hop-penalty"
        )
        one_hop = await self._reported(
            settings=settings,
            tenant=tenant,
            fact=fact,
            links=[
                _link("Alice", SourceClass.RECORD),
                _link("Bob", SourceClass.RECORD),
            ],
        )
        two_hops = await self._reported(
            settings=settings,
            tenant=tenant,
            fact=fact,
            links=[
                _link("Alice", SourceClass.RECORD),
                _link("Bob", SourceClass.RECORD),
                _link("Carol", SourceClass.RECORD),
            ],
            source_id="second-relay",
        )

        explanation = await memory.graph.edge.explain(fact.graph_uuid, fact.uuid)
        notes = {item.claim.uuid: item.notes for item in explanation.claims}

        assert self._rank(notes[one_hop]) == 3
        assert self._rank(notes[two_hops]) == 2
        assert_artifact(
            recording_path(
                "test_report_chains",
                "test_extra_hop_lowers_rank",
                kind="artifacts",
            ),
            {"one_hop": 3, "two_hops": 2},
        )

    async def test_explain_shows_chain_and_rank(
        self,
        memory_factory: Callable[..., Any],
        embedder: RecordedEmbedder,
        settings: MemorySettings,
        tenant: str,
    ) -> None:
        """An explanation names every speaker in the chain and its rank."""
        memory, fact, _ = await self._fact(
            memory_factory, embedder, "chains-chain-note"
        )
        claim_uuid = await self._reported(
            settings=settings,
            tenant=tenant,
            fact=fact,
            links=[
                _link("Alice", SourceClass.RECORD),
                _link("Bob", SourceClass.PRIMARY),
                _link("Carol", SourceClass.SECONDARY),
            ],
        )

        explanation = await memory.graph.edge.explain(fact.graph_uuid, fact.uuid)
        notes = next(
            item.notes for item in explanation.claims if item.claim.uuid == claim_uuid
        )
        note = next(note for note in notes if note.startswith("report rank "))

        assert "Alice -> Bob -> Carol" in note
        assert self._rank(notes) == 0
        assert_artifact(
            recording_path(
                "test_report_chains",
                "test_explain_shows_chain_and_rank",
                kind="artifacts",
            ),
            {"note": note},
        )

    async def test_reports_are_ordered_by_credibility(
        self,
        memory_factory: Callable[..., Any],
        embedder: RecordedEmbedder,
        settings: MemorySettings,
        tenant: str,
    ) -> None:
        """Reports appear from strongest chain to weakest."""
        memory, fact, _ = await self._fact(memory_factory, embedder, "chains-ordered")
        await self._reported(
            settings=settings,
            tenant=tenant,
            fact=fact,
            links=[_link("Weak", SourceClass.INFORMAL)],
            source_id="weak-relay",
        )
        await self._reported(
            settings=settings,
            tenant=tenant,
            fact=fact,
            links=[
                _link("Strong", SourceClass.RECORD),
                _link("Backup", SourceClass.RECORD),
            ],
            source_id="strong-relay",
        )
        await self._reported(
            settings=settings,
            tenant=tenant,
            fact=fact,
            links=[
                _link("Middle", SourceClass.PRIMARY),
                _link("Helper", SourceClass.SECONDARY),
            ],
            source_id="middle-relay",
        )

        explanation = await memory.graph.edge.explain(fact.graph_uuid, fact.uuid)
        ranks = [
            self._rank(item.notes)
            for item in explanation.claims
            if item.claim.modality == "reported"
        ]

        assert ranks == [3, 0, 0]
        assert_artifact(
            recording_path(
                "test_report_chains",
                "test_reports_are_ordered_by_credibility",
                kind="artifacts",
            ),
            {"ranks": ranks},
        )

    async def test_original_asserter_is_the_origin(
        self,
        memory_factory: Callable[..., Any],
        embedder: RecordedEmbedder,
        settings: MemorySettings,
        tenant: str,
    ) -> None:
        """A report and its first speaker's own statement share one origin."""
        memory, fact, _ = await self._fact(
            memory_factory, embedder, "chains-original-asserter"
        )
        alice_uuid = str(uuid4())
        reported = await self._reported(
            settings=settings,
            tenant=tenant,
            fact=fact,
            links=[_link("Alice", SourceClass.RECORD, alice_uuid)],
            source_id="relay-source",
            episode_text=_FACT_TEXT,
        )
        added = await memory.graph.edge.add(
            fact.graph_uuid,
            source_node=EdgeNodeRef(name="Ada"),
            target_node=EdgeNodeRef(name="Pune"),
            fact_name="LIVES_IN",
            fact=_FACT_TEXT,
            source_id=alice_uuid,
        )
        assert (await memory.task.wait(added.task.uuid, timeout=15)).status == (
            "succeeded"
        )

        explanation = await memory.graph.edge.explain(fact.graph_uuid, fact.uuid)
        notes = next(
            item.notes for item in explanation.claims if item.claim.uuid == reported
        )
        with StateDatabase(settings) as connection:
            origins = dict(
                connection.execute(
                    "SELECT uuid, origin_id FROM claims WHERE graph_uuid = ?",
                    (fact.graph_uuid,),
                ).fetchall()
            )

        assert origins[reported] is not None
        assert origins[reported] == origins[added.claim_uuids[0]]
        assert "Alice" in " ".join(notes)
        assert_artifact(
            recording_path(
                "test_report_chains",
                "test_original_asserter_is_the_origin",
                kind="artifacts",
            ),
            {"same_origin": origins[reported] == origins[added.claim_uuids[0]]},
        )
