"""Persistencia em SQLite de apolices, sinistros e avaliacoes de fraude.

Sem ORM: SQL parametrizado direto, para deixar explicito o schema e evitar
injecao (nenhum valor e interpolado na string da query).
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timezone


@dataclass
class Policy:
    policy_number: str
    holder_name: str
    coverage_description: str
    coverage_limit: float
    start_date: date
    end_date: date
    id: int | None = None

    def is_active_on(self, when: date) -> bool:
        return self.start_date <= when <= self.end_date


@dataclass
class Claim:
    policy_number: str
    claimant_name: str
    description: str
    amount: float
    claim_date: date
    id: int | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


_SCHEMA = """
CREATE TABLE IF NOT EXISTS policies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_number TEXT NOT NULL UNIQUE,
    holder_name TEXT NOT NULL,
    coverage_description TEXT NOT NULL,
    coverage_limit REAL NOT NULL,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS claims (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    policy_number TEXT NOT NULL,
    claimant_name TEXT NOT NULL,
    description TEXT NOT NULL,
    amount REAL NOT NULL,
    claim_date TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assessments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id INTEGER NOT NULL UNIQUE,
    matched_policy_number TEXT,
    match_score REAL,
    fraud_score REAL NOT NULL,
    decision TEXT NOT NULL,
    flags TEXT NOT NULL,
    FOREIGN KEY (claim_id) REFERENCES claims(id)
);
"""


class Repository:
    """Repositorio SQLite para apolices, sinistros e avaliacoes.

    `db_path=":memory:"` cria um banco efemero (usado nos testes); qualquer
    outro caminho cria/abre um arquivo em disco.
    """

    def __init__(self, db_path: str = ":memory:"):
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- apolices ---------------------------------------------------------

    def add_policy(self, policy: Policy) -> Policy:
        cur = self._conn.execute(
            """INSERT INTO policies
               (policy_number, holder_name, coverage_description,
                coverage_limit, start_date, end_date)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                policy.policy_number,
                policy.holder_name,
                policy.coverage_description,
                policy.coverage_limit,
                policy.start_date.isoformat(),
                policy.end_date.isoformat(),
            ),
        )
        self._conn.commit()
        policy.id = cur.lastrowid
        return policy

    def get_policy(self, policy_number: str) -> Policy | None:
        row = self._conn.execute(
            "SELECT * FROM policies WHERE policy_number = ?", (policy_number,)
        ).fetchone()
        return self._row_to_policy(row) if row else None

    def list_policies(self) -> list[Policy]:
        rows = self._conn.execute("SELECT * FROM policies").fetchall()
        return [self._row_to_policy(r) for r in rows]

    @staticmethod
    def _row_to_policy(row: sqlite3.Row) -> Policy:
        return Policy(
            id=row["id"],
            policy_number=row["policy_number"],
            holder_name=row["holder_name"],
            coverage_description=row["coverage_description"],
            coverage_limit=row["coverage_limit"],
            start_date=date.fromisoformat(row["start_date"]),
            end_date=date.fromisoformat(row["end_date"]),
        )

    # -- sinistros ----------------------------------------------------------

    def add_claim(self, claim: Claim) -> Claim:
        cur = self._conn.execute(
            """INSERT INTO claims
               (policy_number, claimant_name, description, amount,
                claim_date, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                claim.policy_number,
                claim.claimant_name,
                claim.description,
                claim.amount,
                claim.claim_date.isoformat(),
                claim.created_at.isoformat(),
            ),
        )
        self._conn.commit()
        claim.id = cur.lastrowid
        return claim

    def get_claim(self, claim_id: int) -> Claim | None:
        row = self._conn.execute(
            "SELECT * FROM claims WHERE id = ?", (claim_id,)
        ).fetchone()
        return self._row_to_claim(row) if row else None

    def claims_for_policy(
        self, policy_number: str, since: date | None = None
    ) -> list[Claim]:
        if since is None:
            rows = self._conn.execute(
                "SELECT * FROM claims WHERE policy_number = ?", (policy_number,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM claims WHERE policy_number = ? AND claim_date >= ?",
                (policy_number, since.isoformat()),
            ).fetchall()
        return [self._row_to_claim(r) for r in rows]

    @staticmethod
    def _row_to_claim(row: sqlite3.Row) -> Claim:
        return Claim(
            id=row["id"],
            policy_number=row["policy_number"],
            claimant_name=row["claimant_name"],
            description=row["description"],
            amount=row["amount"],
            claim_date=date.fromisoformat(row["claim_date"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    # -- avaliacoes -----------------------------------------------------

    def save_assessment(
        self,
        claim_id: int,
        matched_policy_number: str | None,
        match_score: float | None,
        fraud_score: float,
        decision: str,
        flags: list[str],
    ) -> None:
        self._conn.execute(
            """INSERT INTO assessments
               (claim_id, matched_policy_number, match_score, fraud_score,
                decision, flags)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(claim_id) DO UPDATE SET
                 matched_policy_number=excluded.matched_policy_number,
                 match_score=excluded.match_score,
                 fraud_score=excluded.fraud_score,
                 decision=excluded.decision,
                 flags=excluded.flags""",
            (
                claim_id,
                matched_policy_number,
                match_score,
                fraud_score,
                decision,
                ",".join(flags),
            ),
        )
        self._conn.commit()

    def get_assessment(self, claim_id: int) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM assessments WHERE claim_id = ?", (claim_id,)
        ).fetchone()
        if row is None:
            return None
        return {
            "claim_id": row["claim_id"],
            "matched_policy_number": row["matched_policy_number"],
            "match_score": row["match_score"],
            "fraud_score": row["fraud_score"],
            "decision": row["decision"],
            "flags": row["flags"].split(",") if row["flags"] else [],
        }
