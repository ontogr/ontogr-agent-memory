"""Exercise analysis-time and commit-time entity resolution."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.ingestion.resolution import EntityResolver
from ontogr_mem.models.nodes import NodeInput
from ontogr_mem.models.ontology import EntityProperty, EntityType, Ontology
from ontogr_mem.models.records import EntityRecord
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import RecordedModel, recording_path


_CREATED_AT = datetime(2026, 1, 1, tzinfo=UTC)


def _entity(
    name: str,
    *,
    attributes: dict[str, object] | None = None,
    labels: list[str] | None = None,
    is_user: bool = False,
    summary: str | None = None,
) -> EntityRecord:
    """Build a graph entity for resolver cases."""
    return EntityRecord(
        uuid=f"entity-{name.lower().replace(' ', '-')}",
        tenant="resolution-test",
        graph_uuid="resolution-graph",
        name=name,
        labels=labels or ["Entity", "person"],
        summary=summary,
        attributes=attributes or {},
        is_user=is_user,
        created_at=_CREATED_AT,
    )


def _duplicate_model(index: int, calls: list[str]) -> FunctionModel:
    """Return a model that selects one candidate index or says unsure."""

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(info.output_tools[0].name)
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name,
                    args={"duplicate_candidate_id": index},
                )
            ]
        )

    return FunctionModel(respond)


def _empty_summary_model() -> FunctionModel:
    """Return a model response with no entity summaries."""

    async def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[
                ToolCallPart(
                    tool_name=info.output_tools[0].name, args={"summaries": []}
                )
            ]
        )

    return FunctionModel(respond)


class TestEntityResolution:
    """Verify deterministic matching, model choices, and commit rechecks."""

    async def test_identity_name_user_fuzzy_and_model_rules(self) -> None:
        """Apply match rules in order and leave uncertain names separate."""
        resolver = EntityResolver()
        ontology = Ontology(
            entity_types=[
                EntityType(
                    name="person",
                    properties=[EntityProperty(name="email")],
                    identity_properties=["email"],
                )
            ]
        )
        ada = _entity("Ada Lovelace", attributes={"email": "ada@example.test"})
        root_map = {ada.uuid: ada.uuid}
        identity = await resolver.resolve_mention(
            name="Augusta Ada",
            label="person",
            attributes={"email": " ADA@example.test "},
            entities=[ada],
            ontology=ontology,
            user_entity=None,
            resolve=root_map,
            model=None,
            vector=None,
            vectors={},
            content="Ada wrote notes.",
            previous_episodes=(),
        )
        conflict_calls: list[str] = []
        conflicting = await resolver.resolve_mention(
            name="Ada Lovelace",
            label="person",
            attributes={"email": "different@example.test"},
            entities=[ada],
            ontology=ontology,
            user_entity=None,
            resolve=root_map,
            model=_duplicate_model(0, conflict_calls),
            vector=[1.0, 0.0],
            vectors={ada.uuid: [1.0, 0.0]},
            content="A matching name with a different identifier.",
            previous_episodes=(),
        )
        same_name = await resolver.resolve_mention(
            name="Ada Lovelace",
            label="person",
            attributes={},
            entities=[ada],
            ontology=Ontology(),
            user_entity=None,
            resolve=root_map,
            model=None,
            vector=None,
            vectors={},
            content="Ada is mentioned again.",
            previous_episodes=(),
        )
        user = _entity("Morgan", is_user=True)
        user_match = await resolver.resolve_mention(
            name="Morgan",
            label="person",
            attributes={},
            entities=[user],
            ontology=Ontology(),
            user_entity=user,
            resolve={user.uuid: user.uuid},
            model=None,
            vector=None,
            vectors={},
            content="Morgan is the user.",
            previous_episodes=(),
        )
        punctuation_variant = await resolver.resolve_mention(
            name="Smith John A",
            label="person",
            attributes={},
            entities=[_entity("Smith, John A.")],
            ontology=Ontology(),
            user_entity=None,
            resolve={"entity-smith,-john-a.": "entity-smith,-john-a."},
            model=None,
            vector=None,
            vectors={},
            content="John is mentioned.",
            previous_episodes=(),
        )

        model_cases: list[tuple[str, str, int, str | None]] = [
            ("Bob Smith", "Robert Smith", 0, "model"),
            ("Acme LLC", "Acme Limited Liability Company", 0, "model"),
            ("Catherine Johnson", "Katherine Johnson", 0, "model"),
            ("Miller", "Susan Miller", -1, None),
        ]
        model_results: list[str | None] = []
        model_call_counts: list[int] = []
        for mention, candidate_name, choice, _reason in model_cases:
            candidate = _entity(candidate_name)
            calls: list[str] = []
            result = await resolver.resolve_mention(
                name=mention,
                label="person",
                attributes={},
                entities=[candidate],
                ontology=Ontology(),
                user_entity=None,
                resolve={candidate.uuid: candidate.uuid},
                model=_duplicate_model(choice, calls),
                vector=[1.0, 0.0],
                vectors={candidate.uuid: [1.0, 0.0]},
                content=f"{mention} is described in the episode.",
                previous_episodes=(),
            )
            model_results.append(result.entity_uuid)
            model_call_counts.append(len(calls))

        ambiguous_candidates = [_entity("Alex Smith"), _entity("Alice Smith")]
        uncertain_calls: list[str] = []
        uncertain = await resolver.resolve_mention(
            name="Al Smith",
            label="person",
            attributes={},
            entities=ambiguous_candidates,
            ontology=Ontology(),
            user_entity=None,
            resolve={item.uuid: item.uuid for item in ambiguous_candidates},
            model=_duplicate_model(-1, uncertain_calls),
            vector=[1.0, 0.0],
            vectors={item.uuid: [1.0, 0.0] for item in ambiguous_candidates},
            content="Al Smith is mentioned without enough context.",
            previous_episodes=(),
        )

        rechecked = resolver.recheck_at_commit(
            name="Augusta Ada",
            label="person",
            attributes={"email": "ada@example.test"},
            entities=[ada],
            ontology=ontology,
            resolve=root_map,
        )

        assert identity.entity_uuid == ada.uuid
        assert identity.reason == "identity"
        assert conflicting.entity_uuid is None
        assert conflict_calls == []
        assert same_name.entity_uuid == ada.uuid
        assert same_name.reason == "name"
        assert user_match.entity_uuid == user.uuid
        assert user_match.reason == "user"
        assert punctuation_variant.reason == "fuzzy"
        assert model_results == [
            "entity-robert-smith",
            "entity-acme-limited-liability-company",
            "entity-katherine-johnson",
            None,
        ]
        assert model_call_counts == [1, 1, 1, 1]
        assert uncertain.entity_uuid is None
        assert uncertain_calls
        assert rechecked == ada.uuid
        assert_artifact(
            recording_path(
                "test_resolution",
                "test_identity_name_user_fuzzy_and_model_rules",
                kind="artifacts",
            ),
            {
                "identity_match": identity.reason,
                "identifier_conflict": conflicting.reason,
                "same_name_match": same_name.reason,
                "user_name_match": user_match.reason,
                "fuzzy_match": punctuation_variant.reason,
                "model_matches": model_results,
                "model_calls": model_call_counts,
                "uncertain_candidates": len(uncertain_calls),
                "commit_recheck": rechecked,
            },
        )

    async def test_recorded_model_match_uses_candidate_index(self) -> None:
        """Replay a model decision that links a nickname to its matching role."""
        candidate = _entity(
            "Robert Smith", summary="Robert Smith is a senior engineer at Acme."
        )
        model = RecordedModel(
            recording_path(
                "test_resolution",
                "test_recorded_model_match_uses_candidate_index",
            )
        )
        result = await EntityResolver().resolve_mention(
            name="Bob Smith",
            label="person",
            attributes={},
            entities=[candidate],
            ontology=Ontology(),
            user_entity=None,
            resolve={candidate.uuid: candidate.uuid},
            model=model,
            vector=[1.0, 0.0, 0.0],
            vectors={candidate.uuid: [1.0, 0.0, 0.0]},
            content="Bob Smith joined Acme as its senior engineer.",
            previous_episodes=["Robert Smith is a senior engineer at Acme."],
        )

        assert result.entity_uuid == candidate.uuid
        assert result.reason == "model"
        assert model.request_count == 1
        assert_artifact(
            recording_path(
                "test_resolution",
                "test_recorded_model_match_uses_candidate_index",
                kind="artifacts",
            ),
            {"matched": result.reason, "candidate_count": 1},
        )

    async def test_commit_rechecks_a_mention_analyzed_before_a_new_entity(
        self, memory_factory: Callable[..., Any]
    ) -> None:
        """Link an analyzed mention to a matching entity created before commit."""
        entered = asyncio.Event()
        release = asyncio.Event()

        async def extract(
            _messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            entered.set()
            await release.wait()
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=info.output_tools[0].name,
                        args={
                            "entities": [
                                {"name": "Ada", "type": "person", "quote": "Ada"}
                            ],
                            "claims": [],
                        },
                    )
                ]
            )

        class StubEmbedder:
            """Return one deterministic vector for each cached text."""

            model_name = "resolution-test"
            dimensions = 2

            async def embed_query(self, text: str) -> list[float]:
                """Return the embedding of the query text as one passage."""
                return (await self.embed([text]))[0]

            async def embed(self, texts: list[str]) -> list[list[float]]:
                """Return one deterministic vector per text."""
                return [[1.0, 0.0] for _ in texts]

        memory = await memory_factory(
            embedder=StubEmbedder(),
            llm=FunctionModel(extract),
            small_llm=_empty_summary_model(),
        )
        graph = await memory.graph.create(graph_id="resolution-commit-recheck")
        episode = await memory.graph.episode.add(
            graph.uuid,
            data="Ada is mentioned.",
            reference_time=datetime(2026, 1, 1, tzinfo=UTC),
        )
        await asyncio.wait_for(entered.wait(), timeout=10)
        node_task = await memory.graph.node.add(
            graph.uuid,
            nodes=[NodeInput(name="Ada", label="person")],
        )
        node_done = await memory.task.wait(node_task.uuid, timeout=10)
        created_nodes = await memory.graph.node.list(graph.uuid)
        ada = next(node for node in created_nodes.items if node.name == "Ada")
        release.set()
        episode_done = await memory.task.wait(episode.task.uuid, timeout=10)

        assert node_done.status == "succeeded"
        assert episode_done.status == "succeeded"
        assert episode_done.result is not None
        assert episode_done.result.node_uuids == [ada.uuid]
        assert_artifact(
            recording_path(
                "test_resolution",
                "test_commit_rechecks_a_mention_analyzed_before_a_new_entity",
                kind="artifacts",
            ),
            {
                "node_task": node_done.status,
                "episode_task": episode_done.status,
                "resolved_to_node": episode_done.result.node_uuids == [ada.uuid],
            },
        )
