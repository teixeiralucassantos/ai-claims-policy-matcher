"""API REST (FastAPI) da plataforma de casamento sinistro-apolice."""
from __future__ import annotations

import os
from datetime import date

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .fraud import FraudScorer
from .matching import ClaimPolicyMatcher
from .storage import Claim, Policy, Repository

app = FastAPI(
    title="Claims Policy Matcher",
    description="Casamento semantico sinistro-apolice e score de fraude.",
    version="1.0.0",
)

_db_path = os.environ.get("CLAIMS_DB_PATH", ":memory:")
_repo = Repository(_db_path)
_fraud_scorer = FraudScorer()


class PolicyIn(BaseModel):
    policy_number: str = Field(min_length=1)
    holder_name: str = Field(min_length=1)
    coverage_description: str = Field(min_length=1)
    coverage_limit: float = Field(gt=0)
    start_date: date
    end_date: date


class PolicyOut(PolicyIn):
    id: int


class ClaimIn(BaseModel):
    policy_number: str | None = Field(default=None)
    claimant_name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    amount: float = Field(gt=0)
    claim_date: date


class ClaimOut(BaseModel):
    id: int
    policy_number: str | None
    claimant_name: str
    description: str
    amount: float
    claim_date: date


class AssessmentOut(BaseModel):
    claim_id: int
    matched_policy_number: str | None
    match_score: float | None
    fraud_score: float
    decision: str
    flags: list[str]


def _build_matcher() -> ClaimPolicyMatcher:
    return ClaimPolicyMatcher(_repo.list_policies())


@app.post("/policies", response_model=PolicyOut, status_code=201)
def create_policy(payload: PolicyIn) -> PolicyOut:
    if _repo.get_policy(payload.policy_number) is not None:
        raise HTTPException(409, f"apolice {payload.policy_number} ja existe")
    if payload.end_date < payload.start_date:
        raise HTTPException(422, "end_date nao pode ser anterior a start_date")
    policy = Policy(**payload.model_dump())
    _repo.add_policy(policy)
    return PolicyOut(**payload.model_dump(), id=policy.id)


@app.get("/policies/{policy_number}", response_model=PolicyOut)
def get_policy(policy_number: str) -> PolicyOut:
    policy = _repo.get_policy(policy_number)
    if policy is None:
        raise HTTPException(404, f"apolice {policy_number} nao encontrada")
    return PolicyOut(
        id=policy.id,
        policy_number=policy.policy_number,
        holder_name=policy.holder_name,
        coverage_description=policy.coverage_description,
        coverage_limit=policy.coverage_limit,
        start_date=policy.start_date,
        end_date=policy.end_date,
    )


@app.get("/policies/{policy_number}/claims", response_model=list[ClaimOut])
def list_claims_for_policy(policy_number: str) -> list[ClaimOut]:
    if _repo.get_policy(policy_number) is None:
        raise HTTPException(404, f"apolice {policy_number} nao encontrada")
    claims = _repo.claims_for_policy(policy_number)
    return [
        ClaimOut(
            id=c.id,
            policy_number=c.policy_number,
            claimant_name=c.claimant_name,
            description=c.description,
            amount=c.amount,
            claim_date=c.claim_date,
        )
        for c in claims
    ]


@app.post("/claims", response_model=AssessmentOut, status_code=201)
def create_claim(payload: ClaimIn) -> AssessmentOut:
    matcher = _build_matcher()
    match = matcher.match(payload.description, payload.policy_number)
    if match is None:
        raise HTTPException(422, "nenhuma apolice cadastrada para casar o sinistro")

    policy = match.policy
    claim = Claim(
        policy_number=policy.policy_number,
        claimant_name=payload.claimant_name,
        description=payload.description,
        amount=payload.amount,
        claim_date=payload.claim_date,
    )
    _repo.add_claim(claim)

    previous_claims = _repo.claims_for_policy(policy.policy_number)
    assessment = _fraud_scorer.assess(
        claim=claim,
        policy=policy,
        previous_claims=previous_claims,
        match_score=match.score,
    )
    _repo.save_assessment(
        claim_id=claim.id,
        matched_policy_number=policy.policy_number,
        match_score=match.score,
        fraud_score=assessment.fraud_score,
        decision=assessment.decision,
        flags=assessment.flags,
    )
    return AssessmentOut(
        claim_id=claim.id,
        matched_policy_number=policy.policy_number,
        match_score=match.score,
        fraud_score=assessment.fraud_score,
        decision=assessment.decision,
        flags=assessment.flags,
    )


@app.get("/claims/{claim_id}", response_model=ClaimOut)
def get_claim(claim_id: int) -> ClaimOut:
    claim = _repo.get_claim(claim_id)
    if claim is None:
        raise HTTPException(404, f"sinistro {claim_id} nao encontrado")
    return ClaimOut(
        id=claim.id,
        policy_number=claim.policy_number,
        claimant_name=claim.claimant_name,
        description=claim.description,
        amount=claim.amount,
        claim_date=claim.claim_date,
    )


@app.get("/claims/{claim_id}/assessment", response_model=AssessmentOut)
def get_assessment(claim_id: int) -> AssessmentOut:
    assessment = _repo.get_assessment(claim_id)
    if assessment is None:
        raise HTTPException(404, f"avaliacao do sinistro {claim_id} nao encontrada")
    return AssessmentOut(**assessment)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
