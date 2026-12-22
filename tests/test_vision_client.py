"""Tests for the slow vision-model client, which stays off the critical path."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pytest

from clashroyale_noob_bot.vision.client import VlmClient
from clashroyale_noob_bot.vision.config import (
    DEFAULT_MODE,
    DEFAULT_MODEL,
    VlmConfig,
    load_vlm_config,
)


def test_vlm_config_defaults_to_off_without_a_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("VLM_MODE", raising=False)
    monkeypatch.delenv("VLM_MODEL", raising=False)
    config = load_vlm_config()
    assert config.mode == DEFAULT_MODE
    assert config.model == DEFAULT_MODEL
    assert config.api_key is None
    assert config.configured is False


def test_vlm_config_key_masked_hides_all_but_last_four() -> None:
    config = VlmConfig(
        mode="active",
        model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        base_url="https://integrate.api.nvidia.com/v1/chat/completions",
        api_key="nvapi-0123456789abcdef",
        configured=True,
    )
    assert config.key_masked == "*" * 18 + "cdef"
    assert "0123456789abcdef" not in config.key_masked


def test_vlm_client_off_is_not_available_and_never_calls() -> None:
    config = VlmConfig(
        mode="off",
        model=DEFAULT_MODEL,
        base_url="https://integrate.api.nvidia.com/v1/chat/completions",
        api_key="nvapi-secret",
        configured=True,
    )
    client = VlmClient(config=config)
    assert client.available() is False
    assert client.scene_reader(b"some-image-bytes") is None


def test_vlm_client_off_health_reports_off() -> None:
    client = VlmClient(
        config=VlmConfig(
            mode="off",
            model=DEFAULT_MODEL,
            base_url="https://integrate.api.nvidia.com/v1/chat/completions",
            api_key=None,
            configured=False,
        )
    )
    health = client.health()
    assert health["mode"] == "off"
    assert health["configured"] is False
    assert health["healthy"] is False
    assert health["key_configured"] is False
    assert health["key_masked"] == ""
    assert health["last_error"] == "vision model is off"


def test_vlm_client_without_key_is_not_available() -> None:
    config = VlmConfig(
        mode="shadow",
        model=DEFAULT_MODEL,
        base_url="https://integrate.api.nvidia.com/v1/chat/completions",
        api_key=None,
        configured=False,
    )
    client = VlmClient(config=config)
    assert client.available() is False
    assert client.scene_reader(b"some-image-bytes") is None


def test_vlm_config_reads_key_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-abcdef0123456789")
    config = load_vlm_config()
    assert config.api_key == "nvapi-abcdef0123456789"
    assert config.configured is True
    assert "nvapi-abcdef0123456789" not in config.key_masked
    assert config.key_masked.endswith("6789")


def test_vlm_config_reads_mode_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLM_MODE", "active")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-key")
    config = load_vlm_config()
    assert config.mode == "active"
    assert config.configured is True


def test_vlm_client_scene_reader_never_raises_when_off() -> None:
    client = VlmClient(
        config=VlmConfig(
            mode="off",
            model=DEFAULT_MODEL,
            base_url="https://integrate.api.nvidia.com/v1/chat/completions",
            api_key=None,
            configured=False,
        )
    )
    # Various inputs all return None without raising.
    assert client.scene_reader(b"") is None
    assert client.scene_reader(b"\xff\xd8\xff" + b"\x00" * 100) is None
