"""Exercise stored judgments in derivation, explanation, and merge flows."""

from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ontogr_mem.derivation.claims import DerivationClaim
from ontogr_mem.derivation.derive import ClaimDeriver
from ontogr_mem.models.policy import AuthorityPolicy
from ontogr_mem.service.bootstrap import ServiceBootstrap
from tests.integration.helpers.artifacts import assert_artifact
from tests.integration.helpers.replay import RecordedModel, recording_path


class TestJudgments:
    """Verify judgments remain safe through derivation and entity merges."""

    def test_pair_with_absent_claim_value_does_not_break_derivation(self) -> None:
        """An old judgment may mention a value absent from the current claims."""
        claim = DerivationClaim(
            claim_uuid="claim-current",
            value="value-current",
            kind="assert",
            modality="asserted",
            valid_at=datetime(2026, 1, 1, tzinfo=UTC),
            invalid_at=None,
            observed_at=datetime(2026, 1, 1, tzinfo=UTC),
            recorded_at=datetime(2026, 1, 1, tzinfo=UTC),
            source_id=None,
            source_class="unlabeled",
            inferred=False,
            hint_down=0,
            origin_id=None,
            episode_uuid="episode-current",
        )
        deriver = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="WORKS_AT", cardinality="judged"
        )

        result = deriver.derive_slot(
            [claim], {frozenset(("value-current", "value-removed"))}
        )

        assert len(result) == 1
        assert result[0].pieces[0].value == "value-current"

    def test_unjudged_values_remain_independent(self) -> None:
        """Keep undeclared values separate when no conflict verdict is stored."""
        first = DerivationClaim(
            claim_uuid="claim-first",
            value="value-first",
            kind="assert",
            modality="asserted",
            valid_at=datetime(2026, 1, 1, tzinfo=UTC),
            invalid_at=None,
            observed_at=datetime(2026, 1, 1, tzinfo=UTC),
            recorded_at=datetime(2026, 1, 1, tzinfo=UTC),
            source_id=None,
            source_class="unlabeled",
            inferred=False,
            hint_down=0,
            origin_id=None,
            episode_uuid="episode-first",
        )
        second = replace(first, claim_uuid="claim-second", value="value-second")
        deriver = ClaimDeriver(
            policy=AuthorityPolicy(), predicate="LIKES", cardinality="judged"
        )

        result = deriver.derive_slot([first, second], set())

        assert {item.pieces[0].value for item in result} == {
            "value-first",
            "value-second",
        }
        assert_artifact(
            recording_path(
                "test_judgments",
                "test_unjudged_values_remain_independent",
                kind="artifacts",
            ),
            {"independent_values": sorted(item.pieces[0].value for item in result)},
        )

    async def test_recorded_judgment_controls_the_current_slot_value(
        self,
        memory_factory: Callable[..., Any],
        settings: Any,
    ) -> None:
        """Store the model verdict and derive the later conflicting value."""

        class NamedEmbedder:
            """Use separate cached directions so new names stay distinct."""

            model_name = "judgment-test"
            dimensions = 3

            async def embed(self, texts: list[str]) -> list[list[float]]:
                """Return a stable vector for each known entity name."""
                vectors = {
                    "Ada": [1.0, 0.0, 0.0],
                    "Paris": [0.0, 1.0, 0.0],
                    "Rome": [0.0, 0.0, 1.0],
                }
                return [vectors.get(text, [0.0, 0.0, 0.0]) for text in texts]

        async def extract(
            _messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            """Return two assertions for one undeclared slot."""
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=info.output_tools[0].name,
                        args={
                            "entities": [
                                {"name": "Ada", "type": "person", "quote": "Ada"},
                                {
                                    "name": "Paris",
                                    "type": "place",
                                    "quote": "Paris",
                                },
                                {"name": "Rome", "type": "place", "quote": "Rome"},
                            ],
                            "claims": [
                                {
                                    "subject": "Ada",
                                    "predicate": "HEADQUARTERS",
                                    "object_entity": "Paris",
                                    "fact": "Ada's headquarters is Paris.",
                                    "quote": "Ada's headquarters is Paris",
                                    "valid_at": "2020-01-01T00:00:00Z",
                                },
                                {
                                    "subject": "Ada",
                                    "predicate": "HEADQUARTERS",
                                    "object_entity": "Rome",
                                    "fact": "Ada's headquarters is Rome.",
                                    "quote": "Ada's headquarters is Rome",
                                    "valid_at": "2022-01-01T00:00:00Z",
                                },
                            ],
                        },
                    )
                ]
            )

        model = RecordedModel(
            recording_path(
                "test_judgments",
                "test_recorded_judgment_controls_the_current_slot_value",
            )
        )
        memory = await memory_factory(
            embedder=NamedEmbedder(), llm=FunctionModel(extract), small_llm=model
        )
        graph = await memory.graph.create(graph_id="recorded-judgment-slot")
        result = await memory.graph.episode.add(
            graph.uuid,
            data="Ada's headquarters is Paris. Ada's headquarters is Rome.",
            reference_time=datetime(2024, 1, 1, tzinfo=UTC),
        )
        done = await memory.task.wait(result.task.uuid, timeout=30)
        nodes = {
            node.name: node for node in (await memory.graph.node.list(graph.uuid)).items
        }
        edges = await memory.graph.edge.list(
            graph.uuid, as_of=datetime(2024, 1, 1, tzinfo=UTC)
        )
        memory_store = ServiceBootstrap(settings).memory_store()
        try:
            judgments = await memory_store.read(
                lambda transaction: transaction.find_judgments(
                    graph.uuid, nodes["Ada"].uuid, "HEADQUARTERS"
                )
            )
        finally:
            await memory_store.close()

        assert done.status == "succeeded"
        assert len(judgments) == 1
        assert set(judgments[0].conflicts) == {
            tuple(sorted((nodes["Paris"].uuid, nodes["Rome"].uuid)))
        }
        assert len(edges.items) == 1
        assert edges.items[0].target_node_name == "Rome"
        assert model.request_count == 2
        assert_artifact(
            recording_path(
                "test_judgments",
                "test_recorded_judgment_controls_the_current_slot_value",
                kind="artifacts",
            ),
            {
                "stored_judgments": len(judgments),
                "conflicting_pairs": len(judgments[0].conflicts),
                "current_value_count": len(edges.items),
                "current_value": edges.items[0].target_node_name,
                "judgment_and_summary_calls": model.request_count,
            },
        )
