"""Plataforma de casamento semantico sinistro-apolice e score de fraude."""

from .tfidf import TfidfVectorizer, cosine_similarity
from .logistic import LogisticRegression
from .matching import ClaimPolicyMatcher, MatchResult
from .fraud import FraudScorer, FraudAssessment
from .storage import Repository, Policy, Claim

__all__ = [
    "TfidfVectorizer",
    "cosine_similarity",
    "LogisticRegression",
    "ClaimPolicyMatcher",
    "MatchResult",
    "FraudScorer",
    "FraudAssessment",
    "Repository",
    "Policy",
    "Claim",
]
