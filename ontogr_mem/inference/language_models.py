"""Create language models and the request settings their agents use."""

from dataclasses import dataclass
from typing import TypeVar

from pydantic_ai import ConcurrencyLimiter, NativeOutput, PromptedOutput
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.concurrency import ConcurrencyLimitedModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from ontogr_mem.errors import ConfigurationError
from ontogr_mem.settings import LlmOutputMode, MemorySettings


_Output = TypeVar("_Output")


@dataclass(frozen=True, slots=True)
class ModelRequestSettings:
    """Structured output protocol and provider settings for agent runs.

    Attributes:
        output_mode: How structured output is requested from the model.
        model_settings: Settings sent with every request, or None when none are set.
    """

    output_mode: LlmOutputMode = "tool"
    model_settings: ModelSettings | None = None

    def output(
        self, output_type: type[_Output]
    ) -> type[_Output] | NativeOutput[_Output] | PromptedOutput[_Output]:
        """Wrap an output type for the configured output mode.

        Tool mode returns the type unchanged, so the request matches the
        default tool-call protocol exactly.
        """
        if self.output_mode == "native":
            return NativeOutput(output_type)
        if self.output_mode == "prompted":
            return PromptedOutput(output_type)
        return output_type


class ConfiguredLanguageModel(WrapperModel):
    """Model that carries the request settings its agents must apply."""

    def __init__(self, wrapped: Model, request_settings: ModelRequestSettings) -> None:
        """Wrap a model and keep the request settings beside it.

        Args:
            wrapped: Model that receives each request.
            request_settings: Output mode and provider settings for agent runs.
        """
        super().__init__(wrapped)
        self.request_settings = request_settings


class LanguageModelFactory:
    """Builds language models from settings and reads their request settings."""

    @staticmethod
    def build(
        settings: MemorySettings,
        *,
        model_name: str | None = None,
        limiter: ConcurrencyLimiter | None = None,
    ) -> Model:
        """Build a model for the configured provider.

        Names with the ``anthropic:`` prefix use the Anthropic API. Any other
        name uses an OpenAI-compatible chat endpoint at ``llm_base_url``.

        Args:
            settings: Settings that hold the model name, endpoint, and key.
            model_name: Overrides ``llm_model``, used for the small model.
            limiter: Shared limiter that caps requests in flight, when set.

        Returns:
            A model ready for ``pydantic_ai.Agent``.

        Raises:
            ConfigurationError: If the model name or the compatible endpoint URL
                is missing.
        """
        name = model_name or settings.llm_model
        if not name:
            raise ConfigurationError("llm_model is required")
        api_key = (
            settings.llm_api_key.get_secret_value()
            if settings.llm_api_key is not None
            else None
        )
        if name.startswith("anthropic:"):
            provider = AnthropicProvider(
                base_url=settings.llm_base_url,
                api_key=api_key or ("not-required" if settings.llm_base_url else None),
            )
            model: Model = AnthropicModel(
                name.removeprefix("anthropic:"), provider=provider
            )
        else:
            if not settings.llm_base_url:
                raise ConfigurationError("llm_base_url is required")
            provider = OpenAIProvider(
                base_url=settings.llm_base_url, api_key=api_key or "not-required"
            )
            # The SDK fills these from OPENAI_ORG_ID and OPENAI_PROJECT_ID. Ambient
            # values must not reach a custom endpoint.
            provider.client.organization = None
            provider.client.project = None
            profile = _compatible_profile(provider, name, settings)
            model = OpenAIChatModel(name, provider=provider, profile=profile)
        return LanguageModelFactory.configure(model, settings, limiter=limiter)

    @staticmethod
    def configure(
        model: Model,
        settings: MemorySettings,
        *,
        limiter: ConcurrencyLimiter | None = None,
    ) -> Model:
        """Apply request settings and the shared limit to a model.

        A model is returned unchanged when no LLM request setting and no limiter
        applies to it.

        Args:
            model: Model supplied by the caller or built by this factory.
            settings: Settings that define the output mode and request options.
            limiter: Shared limiter that caps requests in flight, when set.

        Returns:
            The model, wrapped when a setting or the limiter applies to it.
        """
        request_settings = _request_settings(settings)
        if request_settings == ModelRequestSettings() and limiter is None:
            return model
        if limiter is not None:
            model = ConcurrencyLimitedModel(model, limiter=limiter)
        return ConfiguredLanguageModel(model, request_settings)

    @staticmethod
    def request_settings(model: Model) -> ModelRequestSettings:
        """Return the request settings carried by a model.

        Args:
            model: Model passed to an agent call.

        Returns:
            The settings from ``configure`` or ``build``, or the defaults for a model
            that carries none. Wrappers added around the model, such as usage
            recording, are looked through.
        """
        current = model
        while isinstance(current, WrapperModel):
            if isinstance(current, ConfiguredLanguageModel):
                return current.request_settings
            current = current.wrapped
        return ModelRequestSettings()


def _compatible_profile(
    provider: OpenAIProvider, name: str, settings: MemorySettings
) -> ModelProfile | None:
    """Enable the profile flags that the configured settings depend on.

    Returns None when no flag is needed, so the provider's default profile is used.
    """
    flags: ModelProfile = {}
    if settings.llm_output_mode == "native":
        flags["supports_json_schema_output"] = True
    if settings.llm_reasoning_effort is not None:
        flags["supports_thinking"] = True
    if not flags:
        return None
    return {**(provider.model_profile(name) or {}), **flags}


def _request_settings(settings: MemorySettings) -> ModelRequestSettings:
    model_settings: ModelSettings = {}
    if settings.llm_max_output_tokens is not None:
        model_settings["max_tokens"] = settings.llm_max_output_tokens
    if settings.llm_timeout_s is not None:
        model_settings["timeout"] = settings.llm_timeout_s
    if settings.llm_reasoning_effort is not None:
        model_settings["thinking"] = settings.llm_reasoning_effort
    if settings.llm_extra_body is not None:
        model_settings["extra_body"] = settings.llm_extra_body
    return ModelRequestSettings(
        output_mode=settings.llm_output_mode,
        model_settings=model_settings or None,
    )
