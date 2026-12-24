from datetime import date, datetime

from claims_matcher.storage import Claim, Policy, Repository


def test_add_and_get_policy_roundtrip():
    repo = Repository(":memory:")
    policy = Policy(
        policy_number="POL-1",
        holder_name="Maria Silva",
        coverage_description="colisao de veiculo",
        coverage_limit=10000.0,
        start_date=date(2024, 1, 1),
        end_date=date(2025, 1, 1),
    )
    repo.add_policy(policy)
    fetched = repo.get_policy("POL-1")
    assert fetched is not None
    assert fetched.holder_name == "Maria Silva"
    assert fetched.start_date == date(2024, 1, 1)
    assert fetched.id is not None
    repo.close()


def test_get_missing_policy_returns_none():
    repo = Repository(":memory:")
    assert repo.get_policy("NAO-EXISTE") is None
    repo.close()


def test_claims_for_policy_filters_by_since_date():
    repo = Repository(":memory:")
    repo.add_claim(Claim(
        policy_number="POL-1", claimant_name="A", description="x",
        amount=100.0, claim_date=date(2024, 1, 1),
        created_at=datetime(2024, 1, 1),
    ))
    repo.add_claim(Claim(
        policy_number="POL-1", claimant_name="A", description="x",
        amount=200.0, claim_date=date(2024, 6, 1),
        created_at=datetime(2024, 6, 1),
    ))
    all_claims = repo.claims_for_policy("POL-1")
    assert len(all_claims) == 2

    recent_only = repo.claims_for_policy("POL-1", since=date(2024, 3, 1))
    assert len(recent_only) == 1
    assert recent_only[0].amount == 200.0
    repo.close()


def test_save_and_get_assessment_upserts():
    repo = Repository(":memory:")
    claim = repo.add_claim(Claim(
        policy_number="POL-1", claimant_name="A", description="x",
        amount=100.0, claim_date=date(2024, 1, 1),
    ))
    repo.save_assessment(claim.id, "POL-1", 0.9, 0.1, "approve", [])
    first = repo.get_assessment(claim.id)
    assert first["decision"] == "approve"

    # Reavaliar o mesmo sinistro deve atualizar, nao duplicar.
    repo.save_assessment(claim.id, "POL-1", 0.9, 0.8, "reject", ["velocity_alert_90d"])
    second = repo.get_assessment(claim.id)
    assert second["decision"] == "reject"
    assert second["flags"] == ["velocity_alert_90d"]
    repo.close()
