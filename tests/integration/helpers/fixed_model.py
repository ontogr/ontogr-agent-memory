"""A stateless model that several processes can share without recordings."""

from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


class FixedExtractionModel(FunctionModel):
    """Answer each kind of ingestion call with one fixed reply."""

    _REPLIES: dict[str, Any] = {
        "entities": [
            {"name": "Ada", "type": "person", "quote": "Ada"},
            {
                "name": "Acme Corporation",
                "type": "organization",
                "quote": "Acme Corporation",
            },
        ],
        "claims": [],
        "duplicate_candidate_id": -1,
        "conflicts": [],
        "summaries": [],
    }

    def __init__(self) -> None:
        """Reply from the fields that the requested output declares."""
        super().__init__(self._respond, model_name="fixed")

    async def _respond(
        self, _messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        tool = info.output_tools[0]
        properties = tool.parameters_json_schema.get("properties", {})
        arguments = {
            name: value for name, value in self._REPLIES.items() if name in properties
        }
        return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args=arguments)])
