"""The slow NVIDIA vision model, kept off the critical path.

Local CV drives every frame; the vision model is only for slow, offline jobs
(Copy Deck, teach labeling, offline detector training, periodic audit). Its
credentials live in the environment or an untracked secret file and are never
returned by /api/config.
"""

from clashroyale_noob_bot.vision.client import VlmClient
from clashroyale_noob_bot.vision.config import (
    VlmConfig,
    VlmMode,
    load_vlm_config,
)

__all__ = ["VlmClient", "VlmConfig", "VlmMode", "load_vlm_config"]
