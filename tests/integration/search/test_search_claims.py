"""Claim search with modality selection over projected claims."""

from __future__ import annotations

from dataclasses import replace
from uuid import uuid4

import pytest

from ontogr_mem.errors import InvalidIdentifierError, InvalidRequestError
from ontogr_mem.graphstore.falkordb.driver import FalkorDriver
from ontogr_mem.graphstore.falkordb.projection import FalkorProjection
from ontogr_mem.memory_store.ports import MemoryStoreTransaction
from ontogr_mem.models.claims import Claim, Modality
from ontogr_mem.models.common import GraphKey
from ontogr_mem.models.policy import SourceClass
from ontogr_mem.models.records import ClaimRecord
from ontogr_mem.projection.ops import UpsertClaim
from ontogr_mem.service.bootstrap import ServiceBootstrap
from ontogr_mem.settings import MemorySettings
from tests.integration.helpers.falkordb import falkordb_url
from tests.integration.search.conftest import GraphSeeder


class TestSearchClaims:
    """Check claim ranking, modality filtering and the result limit."""

    async def test_claim_search_returns_scored_asserted_claims(
        self, seeder: GraphSeeder
    ) -> None:
        """A direct write's claim is searchable with a score."""
        graph = await seeder.graph()
        result = await seeder.edge(graph, "Ada", "Grace", "KNOWS", "Ada knows Grace")

        page = await seeder.memory.graph.search_claims(
            graph.uuid, query="Ada knows Grace"
        )
        assert result.claim_uuids[0] in {item.uuid for item in page.items}
        assert all(item.score is not None for item in page.items)

    async def test_modality_filters_select_only_listed_claims(
        self, seeder: GraphSeeder
    ) -> None:
        """A modality list keeps matching claims and drops the others."""
        graph = await seeder.graph()
        result = await seeder.edge(graph, "Ada", "Grace", "KNOWS", "Ada knows Grace")

        asserted = await seeder.memory.graph.search_claims(
            graph.uuid, query="Ada knows Grace", modalities=[Modality.ASSERTED]
        )
        assert [item.uuid for item in asserted.items] == result.claim_uuids

        reported = await seeder.memory.graph.search_claims(
            graph.uuid, query="Ada knows Grace", modalities=[Modality.REPORTED]
        )
        assert reported.items == []

    async def test_limit_caps_the_number_of_claims(self, seeder: GraphSeeder) -> None:
        """The limit argument bounds the returned page."""
        graph = await seeder.graph()
        await seeder.edge(graph, "Ada", "Grace", "KNOWS", "Ada knows Grace")
        await seeder.edge(graph, "Grace", "Ada", "KNOWS", "Grace knows Ada")

        page = await seeder.memory.graph.search_claims(
            graph.uuid, query="knows", limit=1
        )
        assert len(page.items) == 1

    async def test_limit_above_the_search_maximum_is_rejected(
        self, seeder: GraphSeeder
    ) -> None:
        """Claim search shares the 50 result maximum of the other searches."""
        graph = await seeder.graph()

        with pytest.raises(InvalidRequestError) as error:
            await seeder.memory.graph.search_claims(graph.uuid, query="knows", limit=51)

        assert error.value.param == "limit"

    async def test_reported_claim_with_projected_fact_is_searchable(
        self, seeder: GraphSeeder, tenant: str, settings: MemorySettings
    ) -> None:
        """A reported claim in the memory store and projection is found by modality."""
        graph = await seeder.graph()
        result = await seeder.edge(graph, "Ada", "Grace", "KNOWS", "Ada knows Grace")
        claim = await seeder.memory.graph.claim.get(graph.uuid, result.claim_uuids[0])
        reported_uuid = str(uuid4())
        fact_text = "Ada reports Grace knows Linus"
        await self._add_reported_claim(
            settings,
            tenant,
            graph_uuid=graph.uuid,
            claim=claim,
            reported_uuid=reported_uuid,
            fact_text=fact_text,
        )

        page = await seeder.memory.graph.search_claims(
            graph.uuid, query="reports", modalities=[Modality.REPORTED]
        )
        assert [item.uuid for item in page.items] == [reported_uuid]
        assert page.items[0].source_class == SourceClass.UNLABELED

    async def test_invalid_modality_is_rejected(self, seeder: GraphSeeder) -> None:
        """An unknown modality is reported with a named parameter."""
        graph = await seeder.graph()
        await seeder.edge(graph, "Ada", "Grace", "KNOWS", "Ada knows Grace")

        with pytest.raises(InvalidRequestError) as raised:
            await seeder.memory.graph.search_claims(
                graph.uuid,
                query="Ada",
                modalities=["bogus"],  # type: ignore[list-item]
            )
        assert raised.value.param == "modalities"

    @staticmethod
    async def _add_reported_claim(
        settings: MemorySettings,
        tenant: str,
        *,
        graph_uuid: str,
        claim: Claim,
        reported_uuid: str,
        fact_text: str,
    ) -> None:
        """Insert a reported claim and apply it to the projection."""
        memory_store = ServiceBootstrap(settings).memory_store()
        record = replace(
            ClaimRecord(
                uuid=claim.uuid,
                tenant=tenant,
                graph_uuid=graph_uuid,
                episode_uuid=claim.episode_uuid,
                subject_uuid=claim.subject_node_uuid,
                predicate=claim.predicate,
                object_uuid=claim.object_node_uuid,
                fact=claim.fact,
                observed_at=claim.observed_at,
                recorded_at=claim.recorded_at,
                source_class="unlabeled",
            ),
            uuid=reported_uuid,
            modality="reported",
            fact=fact_text,
        )

        def work(transaction: MemoryStoreTransaction) -> None:
            transaction.insert_claims(tenant, [record])

        try:
            await memory_store.write(work)
            driver = FalkorDriver.from_url(falkordb_url())
            try:
                projection = FalkorProjection(driver, model="recorded")
                await projection.apply(
                    GraphKey(tenant, graph_uuid),
                    [
                        UpsertClaim(
                            uuid=reported_uuid,
                            fact=fact_text,
                            kind="assert",
                            modality="reported",
                            subject_uuid=claim.subject_node_uuid,
                            predicate=claim.predicate,
                            object_uuid=claim.object_node_uuid,
                            episode_uuid=claim.episode_uuid,
                        )
                    ],
                    {},
                )
            finally:
                await driver.close()
        finally:
            await memory_store.close()

    async def test_empty_node_identifier_is_rejected_not_ignored(
        self, stub_seeder: GraphSeeder
    ) -> None:
        """An empty node identifier is an invalid argument, not a missing filter."""
        graph = await stub_seeder.graph()

        with pytest.raises(InvalidIdentifierError):
            await stub_seeder.memory.graph.claim.list(graph.uuid, node_uuid="")
