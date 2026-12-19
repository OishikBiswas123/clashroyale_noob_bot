"""API operations for catalog provenance, simulations and decisions."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from clashroyale_noob_bot.api import EventHub, create_app
from clashroyale_noob_bot.bot.controller import BotController
from tests.conftest import default_config

LOCAL = "http://127.0.0.1:8000"


@pytest.fixture
def controller() -> BotController:
    return BotController(default_config(), [])


@pytest.fixture
def client(controller: BotController) -> Iterator[TestClient]:
    with TestClient(
        create_app(controller, EventHub()), base_url=LOCAL
    ) as test_client:
        yield test_client


def test_catalog_endpoint_reports_inventory_and_provenance(
    client: TestClient,
) -> None:
    response = client.get("/api/intelligence/catalog")
    assert response.status_code == 200
    data = response.json()
    assert data["cards"] > 100
    assert data["units"] > 100
    assert data["reference_cards"] >= data["cards"]
    assert data["knowledge_records"] > 0
    assert data["knowledge_status"]
    assert data["knowledge_status"]["unknown"] > 0
    assert data["provenance_sources"]
    assert {source["status"] for source in data["provenance_sources"]} >= {
        "unverified_legacy",
        "secondary_unverified",
        "verified",
        "derived_unverified",
    }
    assert data["balance_override_count"] > 0
    assert data["missing_primary_fields"]
    assert "rage" in data["unmodelled_spell_effects"]


def test_simulate_endpoint_returns_deterministic_outcome(
    client: TestClient,
) -> None:
    body = {
        "scenario": {
            "enemies": [
                {
                    "card": "archers",
                    "unit": "archer",
                    "point": [3.5, 24.4],
                    "count": 1,
                    "already_deployed": True,
                }
            ],
            "towers": [{"name": "left_enemy_princess", "level": 11}],
            "spells": [{"card": "arrows", "point": [3.5, 24.5], "level": 11}],
            "duration": 1.0,
        },
        "elixir_spent": 3,
    }
    response = client.post("/api/intelligence/simulate", json=body)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["outcome"]["elixir_spent"] == 3.0
    assert data["outcome"]["enemy_tower_damage"] == 75.0
    assert data["kills"]["ally"] == 1
    assert data["tower_hp_after"]["left_enemy_princess"] == 2977.0
    assert data["incomplete_reasons"]
    assert data["complete"] is False
    again = client.post("/api/intelligence/simulate", json=body).json()
    assert again == data


def test_simulate_and_decision_validate_inputs(client: TestClient) -> None:
    bad = client.post(
        "/api/intelligence/simulate",
        json={"scenario": {"duration": 0}},
    )
    assert bad.status_code == 422
    assert "Invalid scenario" in bad.json()["detail"]
    negative = client.post(
        "/api/intelligence/simulate",
        json={"scenario": {"duration": 1}, "elixir_spent": -1},
    )
    assert negative.status_code == 422


def test_decision_endpoint_reflects_config_and_running_mode(
    client: TestClient, controller: BotController
) -> None:
    # The default configuration starts in active calculation mode.
    data = client.get("/api/intelligence/decision").json()
    assert data == {
        "mode": "active",
        "available": False,
        "decision": None,
        "error": None,
        "updated_at": None,
    }
    assert client.get("/api/meta").json()["intelligence_mode"] == "active"

    response = client.patch(
        "/api/config", json={"intelligence": {"mode": "off"}}
    )
    assert response.status_code == 200
    assert response.json()["intelligence"]["mode"] == "off"
    assert controller.config.intelligence.mode == "off"
    assert client.get("/api/meta").json()["intelligence_mode"] == "off"
    assert client.get("/api/intelligence/decision").json()["mode"] == "off"

    # external policy overrides the intelligence layer for actual play.
    client.patch(
        "/api/config",
        json={
            "bot": {"policy": "external"},
            "intelligence": {"mode": "shadow"},
        },
    )
    assert client.get("/api/meta").json()["policy"] == "external"
    assert client.get("/api/meta").json()["intelligence_mode"] == "off"


def test_intelligence_settings_are_validated(client: TestClient) -> None:
    before = client.get("/api/config").json()
    for changes in (
        {"intelligence": {"mode": "sometimes"}},
        {"intelligence": {"own_level": 0}},
        {"intelligence": {"horizon": 0}},
        {"intelligence": {"weights": {"elixir_spent": -1}}},
        {"intelligence": {"follow_up_delay": -0.1}},
        {"intelligence": {"max_plan_pairs": -1}},
        {"intelligence": {"tactics": {"tank_hitpoints": 0}}},
        {"intelligence": {"tactics": {"min_spell_cluster": 0}}},
        {"intelligence": {"tactics": {"max_placements": 0}}},
        {"intelligence": {"tactics": {"unknown_threshold": 1}}},
    ):
        response = client.patch("/api/config", json=changes)
        assert response.status_code == 422
    assert client.get("/api/config").json() == before
