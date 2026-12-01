"""Parse language model request settings from the environment."""

import pytest
from pydantic import ValidationError

from ontogr_mem.settings import MemorySettings


class TestMemorySettingsLanguageModel:
    """Read the LLM_* request settings from environment variables."""

    def test_reads_request_settings_from_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Parse each request setting into its typed value."""
        monkeypatch.setenv("LLM_MAX_OUTPUT_TOKENS", "2048")
        monkeypatch.setenv("LLM_TIMEOUT_S", "45.5")
        monkeypatch.setenv("LLM_REASONING_EFFORT", "high")
        monkeypatch.setenv("LLM_EXTRA_BODY", '{"seed": 7}')
        monkeypatch.setenv("LLM_OUTPUT_MODE", "native")
        monkeypatch.setenv("LLM_MAX_CONCURRENCY", "3")

        settings = MemorySettings(_env_file=None)

        assert settings.llm_max_output_tokens == 2048
        assert settings.llm_timeout_s == 45.5
        assert settings.llm_reasoning_effort == "high"
        assert settings.llm_extra_body == {"seed": 7}
        assert settings.llm_output_mode == "native"
        assert settings.llm_max_concurrency == 3

    @pytest.mark.parametrize(
        ("name", "field_name"),
        [
            ("LLM_MAX_OUTPUT_TOKENS", "llm_max_output_tokens"),
            ("LLM_TIMEOUT_S", "llm_timeout_s"),
            ("LLM_REASONING_EFFORT", "llm_reasoning_effort"),
            ("LLM_EXTRA_BODY", "llm_extra_body"),
            ("LLM_MAX_CONCURRENCY", "llm_max_concurrency"),
        ],
    )
    def test_blank_value_counts_as_unset(
        self, monkeypatch: pytest.MonkeyPatch, name: str, field_name: str
    ) -> None:
        """Treat a blank environment value as an absent setting."""
        monkeypatch.setenv(name, "   ")

        settings = MemorySettings(_env_file=None)

        assert getattr(settings, field_name) is None

    def test_blank_output_mode_uses_tool_calls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Use tool-call output when the output mode is blank."""
        monkeypatch.setenv("LLM_OUTPUT_MODE", " ")

        settings = MemorySettings(_env_file=None)

        assert settings.llm_output_mode == "tool"

    def test_unset_request_settings_have_defaults(self) -> None:
        """Leave every request setting unset when no variable is present."""
        settings = MemorySettings(_env_file=None)

        assert settings.llm_max_output_tokens is None
        assert settings.llm_timeout_s is None
        assert settings.llm_reasoning_effort is None
        assert settings.llm_extra_body is None
        assert settings.llm_output_mode == "tool"
        assert settings.llm_max_concurrency is None

    @pytest.mark.parametrize("value", ["{not json", "[1, 2]", '"text"', "7"])
    def test_rejects_extra_body_that_is_not_a_json_object(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        """Reject extra body text that does not decode to a JSON object."""
        monkeypatch.setenv("LLM_EXTRA_BODY", value)

        with pytest.raises(ValidationError, match="JSON object"):
            MemorySettings(_env_file=None)

    def test_rejects_unknown_output_mode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Reject an output mode outside tool, native and prompted."""
        monkeypatch.setenv("LLM_OUTPUT_MODE", "json")

        with pytest.raises(ValidationError):
            MemorySettings(_env_file=None)
