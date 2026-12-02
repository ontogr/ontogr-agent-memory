"""Run document prompts against the configured language model."""

from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models import Model

from ontogr_mem.inference.language_models import LanguageModelFactory
from ontogr_mem.prompts.documents import DocumentPromptBuilder, DocumentPromptName


_Output = TypeVar("_Output", bound=BaseModel)


class DocumentPromptRunner:
    """Render document prompts and call the configured language model."""

    def __init__(self, model: Model) -> None:
        """Use one model for every step of one document."""
        self._model = model

    async def run(
        self, name: DocumentPromptName, output_type: type[_Output], **values: str
    ) -> _Output:
        """Run one prompt with a single retry on invalid output."""
        prompt = DocumentPromptBuilder.build(name, **values)
        request = LanguageModelFactory.request_settings(self._model)
        agent = Agent(
            self._model,
            output_type=request.output(output_type),
            model_settings=request.model_settings,
            retries=1,
        )
        result = await agent.run(prompt)
        return result.output
