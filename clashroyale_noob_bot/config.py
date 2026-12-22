"""The bot's settings.

The defaults, with what each setting does, are in default_config.yaml. The
user's config.yaml holds only the settings they changed, and is applied on
top. The models below give the settings their types: they have no defaults
of their own, so default_config.yaml stays the one place defaults live, and
a misspelt setting or a value of the wrong type is an error rather than
silently ignored.
"""

import os
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from clashroyale_noob_bot.constants.paths import (
    DEFAULT_CONFIG_PATH,
    USER_CONFIG_PATH,
)
from clashroyale_noob_bot.game import game_data
from clashroyale_noob_bot.game.cards import DECK_SIZE
from clashroyale_noob_bot.utils.error_handling import WikifiedError

# A file path, as a string or a pathlib.Path.
type StrPath = str | os.PathLike[str]


_USER_CONFIG_HEADER = """\
# Your settings. They override clashroyale_noob_bot/default_config.yaml,
# so this file only needs the settings you want to change.
# Delete this file to go back to the defaults.

"""

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
IntelligenceMode = Literal["off", "shadow", "active"]


class _Section(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        # Settings can be updated at runtime, so check those too.
        validate_assignment=True,
        # YAML reads a serial like 12345 as a number.
        coerce_numbers_to_str=True,
    )


class BotConfig(_Section):
    log_level: LogLevel
    load_deck: bool
    auto_start_game: bool
    policy: Literal["builtin", "external"]
    deck: list[str]
    # Per-deck-slot flags: whether each slot's card is played in evo form.
    # Length must match DECK_SIZE; index i corresponds to deck[i].
    deck_evo: list[bool]

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_case(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value

    @field_validator("deck")
    @classmethod
    def _validate_deck(cls, value: list[str]) -> list[str]:
        normalized = [name.strip().lower() for name in value]
        if len(normalized) != DECK_SIZE:
            raise ValueError(
                f"Deck must have {DECK_SIZE} cards, got {len(normalized)}."
            )
        seen: set[str] = set()
        duplicates: list[str] = []
        for name in normalized:
            if name in seen and name not in duplicates:
                duplicates.append(name)
            seen.add(name)
        if duplicates:
            joined = ", ".join(duplicates)
            raise ValueError(f"Deck contains duplicate cards: {joined}.")
        known = set(game_data.card_names())
        unknown = [name for name in normalized if name not in known]
        if unknown:
            joined = ", ".join(unknown)
            raise ValueError(f"Unknown card(s) in deck: {joined}.")
        return normalized

    @field_validator("deck_evo")
    @classmethod
    def _validate_deck_evo(cls, value: list[bool]) -> list[bool]:
        if len(value) != DECK_SIZE:
            raise ValueError(
                f"deck_evo must have {DECK_SIZE} entries, got {len(value)}."
            )
        return [bool(v) for v in value]

    # Slot 2 (index 1): whether the card is a champion/hero.
    deck_champion: bool = False

    # Slot 3 (index 2): "normal", "evo" or "champion".
    deck_slot3_type: Literal["normal", "evo", "champion"] = "normal"


class AdbConfig(_Section):
    device_serial: str


class VisualsConfig(_Section):
    save_labels: bool
    save_images: bool
    show_images: bool


class IngameConfig(_Section):
    play_action: float = Field(gt=0)


class StrategyWeightsConfig(_Section):
    enemy_tower_damage: float = Field(ge=0, allow_inf_nan=False)
    enemy_unit_damage: float = Field(ge=0, allow_inf_nan=False)
    enemy_tower_destroyed: float = Field(ge=0, allow_inf_nan=False)
    ally_tower_damage: float = Field(ge=0, allow_inf_nan=False)
    ally_tower_destroyed: float = Field(ge=0, allow_inf_nan=False)
    ally_unit_damage: float = Field(ge=0, allow_inf_nan=False)
    elixir_spent: float = Field(ge=0, allow_inf_nan=False)


class MacroSettingsConfig(_Section):
    """Settings for extended multi-play (macro) planning."""

    enabled: bool
    horizon: float = Field(gt=0, allow_inf_nan=False)
    max_plan_depth: int = Field(ge=2, le=8)
    max_plan_pairs: int = Field(ge=0)
    reserve_elixir: float = Field(ge=0, allow_inf_nan=False)
    emergency_override_threshold: float = Field(
        ge=0, le=1, allow_inf_nan=False
    )
    weight_resource_efficiency: float = Field(ge=0, allow_inf_nan=False)
    weight_projected_waste: float = Field(ge=0, allow_inf_nan=False)
    override_margin: float = Field(ge=0, allow_inf_nan=False)
    max_first_candidates: int = Field(ge=1)
    support_min_advance: float = Field(ge=0, allow_inf_nan=False)
    commitment_timeout: float = Field(gt=0, allow_inf_nan=False)


class DefenseSettingsConfig(_Section):
    """Defense-first gate thresholds (heuristic assumptions)."""

    enabled: bool
    horizon: float = Field(gt=0, allow_inf_nan=False)
    min_damage_per_elixir: float = Field(ge=0, allow_inf_nan=False)
    elixir_value_hp: float = Field(gt=0, allow_inf_nan=False)
    critical_tower_fraction: float = Field(ge=0, le=1, allow_inf_nan=False)
    low_tower_fraction: float = Field(ge=0, le=1, allow_inf_nan=False)
    urgent_threshold_factor: float = Field(ge=0, le=1, allow_inf_nan=False)
    max_candidates_per_card: int = Field(ge=1)


class OpponentSettingsConfig(_Section):
    """Tunable use of the opponent elixir/cycle belief (heuristics)."""

    enabled: bool
    min_confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    support_elixir: float = Field(ge=0, allow_inf_nan=False)
    threat_elixir: float = Field(gt=0, allow_inf_nan=False)
    commitment_risk: float = Field(ge=0, le=1, allow_inf_nan=False)


class EndGameSettingsConfig(_Section):
    """Tunable endgame and tower-sacrifice thresholds (heuristics)."""

    enabled: bool
    endgame_start_seconds: float = Field(ge=0, allow_inf_nan=False)
    endgame_damage_multiplier: float = Field(gt=0, allow_inf_nan=False)
    behind_threshold_fraction: float = Field(ge=0, le=1, allow_inf_nan=False)
    ahead_threshold_fraction: float = Field(ge=0, le=1, allow_inf_nan=False)
    behind_defense_factor: float = Field(gt=0, allow_inf_nan=False)
    ahead_defense_factor: float = Field(gt=0, allow_inf_nan=False)
    sacrifice_min_elapsed_seconds: float = Field(ge=0, allow_inf_nan=False)
    sacrifice_king_trade: bool
    sacrifice_save_elsewhere: bool
    sacrifice_min_net_hp: float = Field(ge=0, allow_inf_nan=False)


class ElixirSettingsConfig(_Section):
    """Tunable elixir conservation and play-eligibility thresholds."""

    enabled: bool
    min_score_threshold: float = Field(ge=0, allow_inf_nan=False)
    min_elixir_for_offense: float = Field(ge=0, allow_inf_nan=False)
    elixir_conservation_multiplier: float = Field(gt=0, allow_inf_nan=False)


class TacticalSettingsConfig(_Section):
    tank_hitpoints: float = Field(gt=0, allow_inf_nan=False)
    ranged_min_range: float = Field(gt=0, allow_inf_nan=False)
    push_group_distance: float = Field(gt=0, allow_inf_nan=False)
    support_radius: float = Field(gt=0, allow_inf_nan=False)
    threat_horizon: float = Field(gt=0, allow_inf_nan=False)
    spell_cluster_radius: float = Field(gt=0, allow_inf_nan=False)
    min_spell_cluster: int = Field(ge=1)
    max_placements: int = Field(ge=1)
    max_clusters: int = Field(ge=1)
    tank_behind_king: bool
    tank_behind_king_tiles: list[list[int]]
    support_behind_tank_offset: list[int]
    support_behind_tank_max_distance: float = Field(gt=0, allow_inf_nan=False)


class IntelligenceConfig(_Section):
    mode: IntelligenceMode
    own_level: int = Field(ge=1, le=game_data.max_level())
    opponent_level: int = Field(ge=1, le=game_data.max_level())
    tower_level: int = Field(ge=1, le=game_data.max_level())
    horizon: float = Field(gt=0, allow_inf_nan=False)
    dt: float = Field(gt=0, allow_inf_nan=False)
    max_candidates_per_card: int = Field(ge=1, le=40)
    weights: StrategyWeightsConfig
    tactical: bool
    planning: bool
    follow_up_delay: float = Field(ge=0, allow_inf_nan=False)
    max_plan_pairs: int = Field(ge=0)
    macro: MacroSettingsConfig
    defense: DefenseSettingsConfig
    opponent: OpponentSettingsConfig
    endgame: EndGameSettingsConfig
    elixir: ElixirSettingsConfig
    tactics: TacticalSettingsConfig


class Config(_Section):
    bot: BotConfig
    adb: AdbConfig
    visuals: VisualsConfig
    ingame: IngameConfig
    intelligence: IntelligenceConfig


def _merge(defaults: dict, overrides: dict) -> dict:
    """Return defaults with overrides applied, merging nested sections."""
    merged = dict(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _changes(config: dict, defaults: dict) -> dict:
    """Return only the parts of config that differ from defaults."""
    changes = {}
    for key, value in config.items():
        default = defaults.get(key)
        if isinstance(value, dict) and isinstance(default, dict):
            nested = _changes(value, default)
            if nested:
                changes[key] = nested
        elif key not in defaults or value != default:
            changes[key] = value
    return changes


def _read_yaml(path: StrPath) -> dict:
    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping of settings")
    return data


def _describe(error: ValidationError) -> str:
    """One line per bad setting, e.g. ``bot.log_level: Input should be...``"""
    lines = []
    for e in error.errors():
        setting = ".".join(str(part) for part in e["loc"])
        if e["type"] == "extra_forbidden":
            message = "unknown setting (check its spelling and section)"
        else:
            message = e["msg"]
        lines.append(f"  {setting}: {message}")
    return "\n".join(lines)


def load_config(
    user_config_path: StrPath = USER_CONFIG_PATH,
    default_config_path: StrPath = DEFAULT_CONFIG_PATH,
) -> Config:
    """The default settings, with the user's config.yaml applied on top."""
    try:
        data = _read_yaml(default_config_path)
        if os.path.exists(user_config_path):
            data = _merge(data, _read_yaml(user_config_path))
        return Config.model_validate(data)
    except ValidationError as e:
        raise WikifiedError(
            "002", f"Invalid settings in config:\n{_describe(e)}\n"
        ) from e
    except Exception as e:
        raise WikifiedError("002", "Can't parse config.") from e


def save_config(
    config: Config,
    user_config_path: StrPath = USER_CONFIG_PATH,
    default_config_path: StrPath = DEFAULT_CONFIG_PATH,
) -> None:
    """Save the settings that differ from the defaults to config.yaml."""
    try:
        defaults = Config.model_validate(_read_yaml(default_config_path))
        changes = _changes(config.model_dump(), defaults.model_dump())
        os.makedirs(os.path.dirname(user_config_path) or ".", exist_ok=True)
        with open(user_config_path, "w", encoding="utf-8") as file:
            file.write(_USER_CONFIG_HEADER)
            if changes:
                yaml.safe_dump(changes, file, sort_keys=False)
    except Exception as e:
        raise WikifiedError("009", "Can't save config.") from e


def apply_changes(config: Config, changes: dict) -> None:
    """Apply some settings, e.g. ``{"bot": {"load_deck": True}}``, to
    config in place, so everything holding it sees them. They're all checked
    first, so a bad value changes nothing. Raises pydantic's
    ValidationError."""
    updated = Config.model_validate(_merge(config.model_dump(), changes))
    for section in Config.model_fields:
        target = getattr(config, section)
        source = getattr(updated, section)
        for name in type(target).model_fields:
            setattr(target, name, getattr(source, name))
