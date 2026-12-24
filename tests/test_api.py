import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("CLAIMS_DB_PATH", ":memory:")
    from claims_matcher import api as api_module
    importlib.reload(api_module)
    return TestClient(api_module.app)


def _create_policy(client, **overrides):
    payload = dict(
        policy_number="POL-AUTO-1",
        holder_name="Maria Silva",
        coverage_description="colisao de veiculo, danos materiais na via",
        coverage_limit=50000,
        start_date="2024-01-01",
        end_date="2025-01-01",
    )
    payload.update(overrides)
    return client.post("/policies", json=payload)


def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_and_get_policy(client):
    response = _create_policy(client)
    assert response.status_code == 201
    body = response.json()
    assert body["policy_number"] == "POL-AUTO-1"

    fetched = client.get("/policies/POL-AUTO-1")
    assert fetched.status_code == 200
    assert fetched.json()["holder_name"] == "Maria Silva"


def test_create_duplicate_policy_conflicts(client):
    _create_policy(client)
    response = _create_policy(client)
    assert response.status_code == 409


def test_create_policy_with_invalid_dates_rejected(client):
    response = _create_policy(client, start_date="2025-01-01", end_date="2024-01-01")
    assert response.status_code == 422


def test_get_missing_policy_is_404(client):
    response = client.get("/policies/NAO-EXISTE")
    assert response.status_code == 404


def test_create_claim_matches_and_assesses_fraud(client):
    _create_policy(client)
    response = client.post(
        "/claims",
        json={
            "policy_number": "POL-AUTO-1",
            "claimant_name": "Maria Silva",
            "description": "colisao de veiculo na via expressa",
            "amount": 5000,
            "claim_date": "2024-06-01",
        },
    )
    assert response.status_code == 201
    body = response.json()
    assert body["matched_policy_number"] == "POL-AUTO-1"
    assert body["decision"] in {"approve", "review", "reject"}
    assert "flags" in body


def test_create_claim_amount_over_limit_is_rejected(client):
    _create_policy(client, coverage_limit=1000)
    response = client.post(
        "/claims",
        json={
            "policy_number": "POL-AUTO-1",
            "claimant_name": "Maria Silva",
            "description": "colisao de veiculo",
            "amount": 50000,
            "claim_date": "2024-06-01",
        },
    )
    assert response.status_code == 201
    body = response.json()
    assert body["decision"] == "reject"
    assert "amount_exceeds_coverage" in body["flags"]


def test_create_claim_without_any_policy_fails(client):
    response = client.post(
        "/claims",
        json={
            "claimant_name": "Maria Silva",
            "description": "colisao de veiculo",
            "amount": 500,
            "claim_date": "2024-06-01",
        },
    )
    assert response.status_code == 422


def test_get_claim_and_assessment_after_creation(client):
    _create_policy(client)
    created = client.post(
        "/claims",
        json={
            "policy_number": "POL-AUTO-1",
            "claimant_name": "Maria Silva",
            "description": "colisao de veiculo",
            "amount": 1000,
            "claim_date": "2024-06-01",
        },
    ).json()
    claim_id = created["claim_id"]

    claim_resp = client.get(f"/claims/{claim_id}")
    assert claim_resp.status_code == 200
    assert claim_resp.json()["id"] == claim_id

    assessment_resp = client.get(f"/claims/{claim_id}/assessment")
    assert assessment_resp.status_code == 200
    assert assessment_resp.json()["claim_id"] == claim_id


def test_get_missing_claim_is_404(client):
    assert client.get("/claims/999").status_code == 404
    assert client.get("/claims/999/assessment").status_code == 404


def test_list_claims_for_policy(client):
    _create_policy(client)
    client.post(
        "/claims",
        json={
            "policy_number": "POL-AUTO-1",
            "claimant_name": "Maria Silva",
            "description": "colisao de veiculo",
            "amount": 1000,
            "claim_date": "2024-06-01",
        },
    )
    response = client.get("/policies/POL-AUTO-1/claims")
    assert response.status_code == 200
    assert len(response.json()) == 1
