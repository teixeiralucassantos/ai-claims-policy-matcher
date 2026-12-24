from datetime import date

from claims_matcher.matching import ClaimPolicyMatcher
from claims_matcher.storage import Policy


def _sample_policies():
    return [
        Policy(
            policy_number="POL-AUTO-1",
            holder_name="Maria Silva",
            coverage_description="colisao de veiculo, danos materiais na via",
            coverage_limit=50000,
            start_date=date(2024, 1, 1),
            end_date=date(2025, 1, 1),
        ),
        Policy(
            policy_number="POL-HOME-1",
            holder_name="Joao Souza",
            coverage_description="incendio residencial, danos estruturais no imovel",
            coverage_limit=200000,
            start_date=date(2024, 1, 1),
            end_date=date(2025, 1, 1),
        ),
        Policy(
            policy_number="POL-THEFT-1",
            holder_name="Ana Costa",
            coverage_description="roubo de bens e joias na residencia",
            coverage_limit=30000,
            start_date=date(2024, 1, 1),
            end_date=date(2025, 1, 1),
        ),
    ]


def test_exact_match_by_policy_number_overrides_semantic():
    matcher = ClaimPolicyMatcher(_sample_policies())
    # Descricao fala de incendio, mas o numero de apolice informado e o de
    # roubo: o casamento exato por numero deve vencer o semantico.
    result = matcher.match("incendio destruiu a casa", claimed_policy_number="POL-THEFT-1")
    assert result.method == "exact"
    assert result.policy.policy_number == "POL-THEFT-1"
    assert result.score == 1.0


def test_semantic_match_picks_most_similar_policy():
    matcher = ClaimPolicyMatcher(_sample_policies())
    result = matcher.match("colisao destruiu o veiculo na via expressa")
    assert result.method == "semantic"
    assert result.policy.policy_number == "POL-AUTO-1"


def test_semantic_match_for_theft_description():
    matcher = ClaimPolicyMatcher(_sample_policies())
    result = matcher.match("roubo levou joias da residencia")
    assert result.policy.policy_number == "POL-THEFT-1"


def test_rank_all_orders_by_descending_score():
    matcher = ClaimPolicyMatcher(_sample_policies())
    ranking = matcher.rank_all("incendio residencial com danos estruturais")
    scores = [r.score for r in ranking]
    assert scores == sorted(scores, reverse=True)
    assert ranking[0].policy.policy_number == "POL-HOME-1"


def test_no_policies_returns_none():
    matcher = ClaimPolicyMatcher([])
    assert matcher.match("qualquer descricao") is None
