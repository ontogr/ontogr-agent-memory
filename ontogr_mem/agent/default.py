"""Build the chat agent with the answer model and memory support."""

from typing import Any

from pydantic_ai import Agent
from pydantic_ai.models import Model

from ontogr_mem.agent.capability import MemoryCapability
from ontogr_mem.agent.instructions import DEFAULT_INSTRUCTIONS
from ontogr_mem.client import AsyncMemory
from ontogr_mem.inference.language_models import LanguageModelFactory


_OUTPUT_RETRIES = 2


def build_default_agent(
    memory: AsyncMemory,
    graph_uuid: str,
    *,
    model: Model,
    capability: MemoryCapability | None = None,
    instructions: str | None = None,
) -> Agent[Any, str]:
    """Build a text-answer agent over an open AsyncMemory client.

    Args:
        memory: Client that serves the memory capability.
        graph_uuid: Graph the default capability reads from and writes to.
        model: Answer model. Its request settings come from the model itself, as
            built by ``LanguageModelFactory``.
        capability: Optional memory configuration, using this same client.
        instructions: Replacement answer instructions, or the default text.

    Returns:
        An agent whose caller owns the client and the model.

    Raises:
        ValueError: If the supplied capability uses a different client.
    """
    if capability is not None and capability.memory is not memory:
        raise ValueError("capability must use the supplied AsyncMemory client")
    request = LanguageModelFactory.request_settings(model)
    return Agent(
        model=model,
        output_type=str,
        name="assistant",
        instructions=DEFAULT_INSTRUCTIONS if instructions is None else instructions,
        model_settings=request.model_settings,
        retries={"output": _OUTPUT_RETRIES},
        capabilities=[capability or MemoryCapability(memory, graph_uuid)],
    )
