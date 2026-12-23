from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from pydantic import TypeAdapter

from api.services.configuration import check_validity
from api.services.configuration.check_validity import UserConfigurationValidator
from api.services.configuration.registry import (
    MOSS_API_BASE_URL,
    REGISTRY,
    LLMConfig,
    MossLLMConfiguration,
    ServiceProviders,
    ServiceType,
)
from api.services.pipecat.service_factory import (
    create_llm_service,
    create_llm_service_from_provider,
)


def _config(**overrides) -> MossLLMConfiguration:
    return MossLLMConfiguration(
        **{"project_id": "proj_test", "api_key": "moss_key_test", **overrides}
    )


def test_moss_llm_configuration_defaults_and_registry():
    config = _config()

    assert config.provider == ServiceProviders.MOSS
    assert config.model == "moss/fastlane-1"
    assert config.temperature == 0.1
    assert "base_url" not in MossLLMConfiguration.model_fields
    assert REGISTRY[ServiceType.LLM][ServiceProviders.MOSS] is MossLLMConfiguration


def test_moss_llm_configuration_requires_a_project_id():
    with pytest.raises(ValueError):
        MossLLMConfiguration(api_key="moss_key_test")


def test_moss_llm_discriminator_parses_llm_config():
    config = TypeAdapter(LLMConfig).validate_python(
        {
            "provider": "moss",
            "project_id": "proj_test",
            "api_key": "moss_key_test",
            "model": "moss/fastlane-1",
        }
    )

    assert isinstance(config, MossLLMConfiguration)
    assert config.project_id == "proj_test"


def test_create_moss_llm_service_joins_project_id_and_key():
    user_config = SimpleNamespace(llm=_config())

    with patch("api.services.pipecat.service_factory.OpenAILLMService") as mock_service:
        create_llm_service(user_config)

    assert mock_service.call_count == 1
    kwargs = mock_service.call_args.kwargs
    assert kwargs["api_key"] == "proj_test:moss_key_test"
    assert kwargs["base_url"] == MOSS_API_BASE_URL
    assert kwargs["settings"].model == "moss/fastlane-1"
    assert kwargs["settings"].temperature == 0.1


def test_create_moss_llm_service_from_provider_ignores_caller_base_url():
    with patch("api.services.pipecat.service_factory.OpenAILLMService") as mock_service:
        create_llm_service_from_provider(
            ServiceProviders.MOSS.value,
            "moss/fastlane-1",
            "moss_key_test",
            project_id="proj_test",
            base_url="https://example.com/v1",
        )

    kwargs = mock_service.call_args.kwargs
    assert kwargs["base_url"] == MOSS_API_BASE_URL
    assert kwargs["api_key"] == "proj_test:moss_key_test"


def test_create_moss_llm_service_without_project_id_is_rejected():
    with pytest.raises(HTTPException) as exc_info:
        create_llm_service_from_provider(
            ServiceProviders.MOSS.value, "moss/fastlane-1", "moss_key_test"
        )

    assert exc_info.value.status_code == 400
    assert "project ID" in exc_info.value.detail


class _FakeOpenAI:
    """Records the client options and the one chat request a key check sends."""

    error: Exception | None = None

    def __init__(self, **kwargs):
        self.options = kwargs
        self.requests = []
        _FakeOpenAI.last = self
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if self.error is not None:
            raise self.error


def test_moss_key_validation_sends_one_token_with_the_joined_key(monkeypatch):
    monkeypatch.setattr(check_validity.openai, "OpenAI", _FakeOpenAI)

    is_valid = UserConfigurationValidator()._check_api_key(
        ServiceProviders.MOSS.value, "moss_key_test", _config()
    )

    client = _FakeOpenAI.last
    assert is_valid is True
    assert client.options["api_key"] == "proj_test:moss_key_test"
    assert client.options["base_url"] == MOSS_API_BASE_URL
    assert [(r["model"], r["max_tokens"]) for r in client.requests] == [
        ("moss/fastlane-1", 1)
    ]


def test_moss_key_validation_reports_a_moss_error(monkeypatch):
    class FakeAuthenticationError(Exception):
        pass

    class FakeOpenAI(_FakeOpenAI):
        error = FakeAuthenticationError()

    monkeypatch.setattr(check_validity.openai, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(
        check_validity.openai, "AuthenticationError", FakeAuthenticationError
    )

    with pytest.raises(ValueError) as exc_info:
        UserConfigurationValidator()._check_api_key(
            ServiceProviders.MOSS.value, "moss_key_bad", _config(api_key="moss_key_bad")
        )

    message = str(exc_info.value)
    assert "Invalid Moss project ID or key" in message
    assert "OpenAI" not in message
