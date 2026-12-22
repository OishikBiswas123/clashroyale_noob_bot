"""Vision-model configuration, kept outside the tracked config.

The NVIDIA API key and vision mode are read from the environment or a local
secret file that is never committed and never returned by /api/config, so the
slow vision model stays opt-in and its credentials never leave the machine.

The bot's main :class:`~clashroyale_noob_bot.config.Config` deliberately has
no ``vision`` section: its sections stay exactly
``{bot, adb, visuals, ingame, intelligence}``. Vision settings are separate.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

import yaml

from clashroyale_noob_bot.constants.paths import DATA_DIR

VlmMode = Literal["off", "shadow", "active"]

DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MODE: VlmMode = "off"

ENV_API_KEY = "NVIDIA_API_KEY"
ENV_MODEL = "VLM_MODEL"
ENV_MODE = "VLM_MODE"
ENV_BASE_URL = "VLM_BASE_URL"

SECRET_FILENAME = "config.secret.yaml"


def _secret_path() -> str:
    return os.path.join(DATA_DIR, SECRET_FILENAME)


def _read_secret() -> dict[str, object]:
    """Read the untracked local secret file, or {} when it doesn't exist."""
    path = _secret_path()
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if data is None or not isinstance(data, dict):
        return {}
    vision = data.get("vision", {})
    return vision if isinstance(vision, dict) else {}


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else None


@dataclass(frozen=True)
class VlmConfig:
    mode: VlmMode
    model: str
    base_url: str
    api_key: str | None
    configured: bool

    @property
    def key_masked(self) -> str:
        """The API key with all but the last four characters hidden."""
        if not self.api_key:
            return ""
        visible = self.api_key[-4:]
        return "*" * max(0, len(self.api_key) - 4) + visible


def load_vlm_config() -> VlmConfig:
    """Vision config from env vars and the untracked secret file.

    Env vars win over the secret file. Mode defaults to ``off`` so the VLM is
    never on the critical path unless the user opts in.
    """
    secret = _read_secret()
    mode = _env(ENV_MODE) or str(secret.get("mode", DEFAULT_MODE))
    if mode not in ("off", "shadow", "active"):
        mode = DEFAULT_MODE
    model = _env(ENV_MODEL) or str(secret.get("model", DEFAULT_MODEL))
    base_url = _env(ENV_BASE_URL) or str(
        secret.get("base_url", DEFAULT_BASE_URL)
    )
    api_key = _env(ENV_API_KEY)
    if api_key is None and isinstance(secret.get("api_key"), str):
        api_key = secret["api_key"]
    configured = bool(api_key)
    return VlmConfig(
        mode=mode,
        model=model,
        base_url=base_url,
        api_key=api_key,
        configured=configured,
    )
