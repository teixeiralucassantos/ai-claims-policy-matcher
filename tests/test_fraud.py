from datetime import date

from claims_matcher.fraud import FraudScorer
from claims_matcher.storage import Claim, Policy


def _policy(**overrides):
    base = dict(
        policy_number="POL-1",
        holder_name="Maria Silva",
        coverage_description="colisao de veiculo",
        coverage_limit=10000.0,
        start_date=date(2024, 1, 1),
        end_date=date(2025, 1, 1),
    )
    base.update(overrides)
    return Policy(**base)


def _claim(**overrides):
    base = dict(
        id=1,
        policy_number="POL-1",
        claimant_name="Maria Silva",
        description="colisao de veiculo",
        amount=2000.0,
        claim_date=date(2024, 6, 1),
    )
    base.update(overrides)
    return Claim(**base)


def test_clean_claim_is_approved():
    scorer = FraudScorer()
    policy = _policy()
    claim = _claim()
    assessment = scorer.assess(claim, policy, previous_claims=[claim], match_score=0.9)
    assert assessment.decision == "approve"
    assert assessment.flags == []


def test_amount_exceeding_coverage_is_rejected():
    scorer = FraudScorer()
    policy = _policy(coverage_limit=1000.0)
    claim = _claim(amount=5000.0)
    assessment = scorer.assess(claim, policy, previous_claims=[claim], match_score=0.9)
    assert "amount_exceeds_coverage" in assessment.flags
    assert assessment.decision == "reject"


def test_claim_outside_policy_validity_is_rejected():
    scorer = FraudScorer()
    policy = _policy(start_date=date(2024, 1, 1), end_date=date(2024, 3, 1))
    claim = _claim(claim_date=date(2024, 6, 1))
    assessment = scorer.assess(claim, policy, previous_claims=[claim], match_score=0.9)
    assert "outside_policy_validity" in assessment.flags
    assert assessment.decision == "reject"


def test_velocity_alert_triggers_with_three_claims_in_90_days():
    scorer = FraudScorer()
    policy = _policy()
    claim = _claim(id=4, claim_date=date(2024, 6, 30))
    previous = [
        _claim(id=1, claim_date=date(2024, 6, 1)),
        _claim(id=2, claim_date=date(2024, 6, 10)),
        _claim(id=3, claim_date=date(2024, 6, 20)),
        claim,
    ]
    assessment = scorer.assess(claim, policy, previous_claims=previous, match_score=0.9)
    assert "velocity_alert_90d" in assessment.flags


def test_claimant_name_mismatch_is_flagged():
    scorer = FraudScorer()
    policy = _policy(holder_name="Maria Silva")
    claim = _claim(claimant_name="Carlos Pereira Totalmente Diferente")
    assessment = scorer.assess(claim, policy, previous_claims=[claim], match_score=0.9)
    assert "claimant_name_mismatch" in assessment.flags


def test_low_match_score_flags_description_inconsistency():
    scorer = FraudScorer()
    policy = _policy()
    claim = _claim()
    assessment = scorer.assess(claim, policy, previous_claims=[claim], match_score=0.1)
    assert "description_inconsistent_with_coverage" in assessment.flags


def test_fraud_score_is_bounded():
    scorer = FraudScorer()
    policy = _policy(coverage_limit=100.0)
    claim = _claim(amount=10000.0, claimant_name="Fulano Ninguem")
    assessment = scorer.assess(claim, policy, previous_claims=[claim] * 6, match_score=0.05)
    assert 0.0 <= assessment.fraud_score <= 1.0
    assert assessment.decision == "reject"
