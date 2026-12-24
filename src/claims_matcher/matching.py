"""Casamento sinistro <-> apolice: exato por numero, semantico por TF-IDF."""
from __future__ import annotations

from dataclasses import dataclass

from .storage import Policy
from .tfidf import TfidfVectorizer, cosine_similarity


@dataclass
class MatchResult:
    policy: Policy
    score: float
    method: str  # "exact" ou "semantic"


class ClaimPolicyMatcher:
    """Casa a descricao de um sinistro com a apolice mais provavel.

    Se o sinistro traz um `policy_number` que existe entre as apolices
    candidatas, o casamento e exato (score 1.0) e nenhuma busca semantica e
    feita. Caso contrario, ou para ranquear apolices alternativas, a
    descricao do sinistro e comparada por similaridade de cosseno TF-IDF
    contra a descricao de cobertura de cada apolice candidata.
    """

    def __init__(self, policies: list[Policy]):
        self._policies = {p.policy_number: p for p in policies}
        self._vectorizer = TfidfVectorizer()
        if policies:
            self._vectorizer.fit([p.coverage_description for p in policies])
            self._policy_vectors = {
                p.policy_number: self._vectorizer.transform_one(
                    p.coverage_description
                )
                for p in policies
            }
        else:
            self._policy_vectors = {}

    def match(
        self, claim_description: str, claimed_policy_number: str | None = None
    ) -> MatchResult | None:
        if claimed_policy_number and claimed_policy_number in self._policies:
            return MatchResult(
                policy=self._policies[claimed_policy_number],
                score=1.0,
                method="exact",
            )
        return self.best_semantic_match(claim_description)

    def best_semantic_match(self, claim_description: str) -> MatchResult | None:
        if not self._policies:
            return None
        claim_vector = self._vectorizer.transform_one(claim_description)
        best_policy_number: str | None = None
        best_score = -1.0
        for policy_number, policy_vector in self._policy_vectors.items():
            score = cosine_similarity(claim_vector, policy_vector)
            if score > best_score:
                best_score = score
                best_policy_number = policy_number
        if best_policy_number is None:
            return None
        return MatchResult(
            policy=self._policies[best_policy_number],
            score=best_score,
            method="semantic",
        )

    def rank_all(self, claim_description: str) -> list[MatchResult]:
        """Ranqueia todas as apolices candidatas por similaridade, decrescente."""
        claim_vector = self._vectorizer.transform_one(claim_description)
        results = [
            MatchResult(
                policy=self._policies[policy_number],
                score=cosine_similarity(claim_vector, vector),
                method="semantic",
            )
            for policy_number, vector in self._policy_vectors.items()
        ]
        return sorted(results, key=lambda r: r.score, reverse=True)
