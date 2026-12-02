"""Fixed models for gold cases that state their own model replies."""

from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


class FixedEmbedder:
    """Return the same vector for every text, so no embedding request is made."""

    model_name = "scripted"
    dimensions = 2

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one fixed vector for each input text."""
        return [[0.0, 1.0] for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        """Return the same fixed vector for a query."""
        return [0.0, 1.0]


class ScriptedCaseModels:
    """Choose the client models a gold case needs.

    A case marked ``scripted`` tests what the memory does with given extraction
    replies, listed in ``model_outputs``. It must never reach a real model, whose
    replies would change what the case measures.
    """

    def client_arguments(self, case: dict[str, Any]) -> dict[str, Any]:
        """Return the client arguments that replace the configured models.

        Args:
            case: One gold case.

        Returns:
            An embedder and both language models for a scripted case, otherwise
            an empty mapping.
        """
        if not case.get("scripted"):
            return {}
        return {
            "embedder": FixedEmbedder(),
            "llm": self._extraction_model(case.get("model_outputs", [])),
            "small_llm": FunctionModel(self._leave_records_unchanged),
        }

    def _extraction_model(self, outputs: list[dict[str, Any]]) -> FunctionModel:
        """Reply to each extraction call with the next listed output."""
        remaining = list(outputs)

        async def respond(
            _messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            if not remaining:
                raise AssertionError("The scripted model has no response left.")
            return self._reply(info, remaining.pop(0))

        return FunctionModel(respond)

    async def _leave_records_unchanged(
        self, _messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        """Answer resolution, judgment and summary calls with nothing to change."""
        properties = info.output_tools[0].parameters_json_schema.get("properties", {})
        neutral: dict[str, Any] = {
            "duplicate_candidate_id": -1,
            "conflicts": [],
            "summaries": [],
        }
        return self._reply(
            info, {key: value for key, value in neutral.items() if key in properties}
        )

    def _reply(self, info: AgentInfo, arguments: dict[str, Any]) -> ModelResponse:
        return ModelResponse(
            parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=arguments)]
        )
