"""Score de fraude combinando regras de negocio com regressao logistica.

As regras capturam violacoes objetivas (valor acima do limite, data fora da
vigencia). O modelo de ML combina sinais continuos (razao do valor,
velocidade de sinistros, similaridade textual, similaridade do nome do
reclamante) num score calibrado, em vez de uma soma arbitraria de pesos.

O modelo e treinado sobre um dataset sintetico embutido (`_bootstrap_dataset`),
construido a partir de padroes de fraude conhecidos no mercado de seguros
(sinistro perto do limite de cobertura logo apos a contratacao, rajada de
sinistros na mesma apolice, nome do reclamante divergente do titular,
descricao que nao bate com a cobertura contratada). Isso e deixado explicito
aqui e no README: nao e um dataset real de sinistros.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from datetime import date, timedelta

from .logistic import LogisticRegression
from .storage import Claim, Policy


@dataclass
class FraudAssessment:
    fraud_score: float
    decision: str  # "approve" | "review" | "reject"
    flags: list[str] = field(default_factory=list)


def _name_similarity(name_a: str, name_b: str) -> float:
    return difflib.SequenceMatcher(None, name_a.strip().lower(), name_b.strip().lower()).ratio()


def _bootstrap_dataset() -> tuple[list[list[float]], list[int]]:
    """Dataset sintetico (documentado) para treinar o classificador.

    Features: [amount_ratio, velocity_last_90d, match_score, name_similarity]
    Label: 1 = padrao fraudulento conhecido, 0 = padrao legitimo conhecido.
    """
    legitimate = [
        [0.10, 0, 0.85, 1.00],
        [0.25, 1, 0.78, 0.95],
        [0.40, 0, 0.90, 1.00],
        [0.05, 1, 0.70, 0.88],
        [0.30, 2, 0.82, 0.92],
        [0.15, 0, 0.95, 1.00],
        [0.50, 1, 0.75, 0.90],
        [0.20, 0, 0.88, 0.97],
        [0.35, 2, 0.80, 0.85],
        [0.08, 0, 0.92, 1.00],
    ]
    fraudulent = [
        [0.98, 4, 0.20, 0.40],
        [1.10, 5, 0.15, 0.30],
        [0.95, 3, 0.25, 0.55],
        [1.20, 6, 0.10, 0.20],
        [0.90, 4, 0.30, 0.45],
        [1.05, 5, 0.18, 0.35],
        [0.85, 3, 0.22, 0.50],
        [1.15, 7, 0.12, 0.25],
        [0.92, 4, 0.28, 0.48],
        [1.00, 5, 0.20, 0.38],
    ]
    X = legitimate + fraudulent
    y = [0] * len(legitimate) + [1] * len(fraudulent)
    return X, y


class FraudScorer:
    """Avalia um sinistro combinando regras objetivas com um score de ML."""

    def __init__(self) -> None:
        X, y = _bootstrap_dataset()
        self._model = LogisticRegression(learning_rate=0.5, n_iterations=3000, l2=0.05)
        self._model.fit(X, y)

    def _build_features(
        self,
        claim: Claim,
        policy: Policy,
        velocity_last_90d: int,
        match_score: float,
    ) -> list[float]:
        amount_ratio = claim.amount / policy.coverage_limit if policy.coverage_limit > 0 else 1.0
        name_similarity = _name_similarity(claim.claimant_name, policy.holder_name)
        return [amount_ratio, float(velocity_last_90d), match_score, name_similarity]

    def assess(
        self,
        claim: Claim,
        policy: Policy,
        previous_claims: list[Claim],
        match_score: float,
    ) -> FraudAssessment:
        flags: list[str] = []

        if claim.amount > policy.coverage_limit:
            flags.append("amount_exceeds_coverage")

        if not policy.is_active_on(claim.claim_date):
            flags.append("outside_policy_validity")

        window_start = claim.claim_date - timedelta(days=90)
        velocity = sum(
            1
            for prev in previous_claims
            if prev.id != claim.id and window_start <= prev.claim_date <= claim.claim_date
        )
        if velocity >= 3:
            flags.append("velocity_alert_90d")

        name_similarity = _name_similarity(claim.claimant_name, policy.holder_name)
        if name_similarity < 0.5:
            flags.append("claimant_name_mismatch")

        if match_score < 0.3:
            flags.append("description_inconsistent_with_coverage")

        features = self._build_features(claim, policy, velocity, match_score)
        ml_score = self._model.predict_proba([features])[0]

        # Combina o score de ML com um reforco por regra objetiva violada,
        # sem deixar que regras sozinhas decidam tudo (um unico flag leve
        # nao deve rejeitar um sinistro limpo pelo modelo).
        rule_boost = min(0.15 * len(flags), 0.45)
        fraud_score = min(1.0, ml_score * (1 - rule_boost) + rule_boost)

        if "amount_exceeds_coverage" in flags or "outside_policy_validity" in flags:
            decision = "reject"
        elif fraud_score >= 0.7:
            decision = "reject"
        elif fraud_score >= 0.35:
            decision = "review"
        else:
            decision = "approve"

        return FraudAssessment(fraud_score=fraud_score, decision=decision, flags=flags)
