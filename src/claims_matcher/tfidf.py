"""TF-IDF do zero (sem dependencias externas) para casamento semantico leve.

Usado para comparar a descricao de um sinistro com a cobertura de apolices
candidatas, sem precisar de um modelo de embeddings pesado ou de uma API
paga de LLM.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")

_STOPWORDS_PT = frozenset(
    """
    a o as os de da do das dos em no na nos nas por para com sem que
    se e ou um uma uns umas ao aos à às como mais menos muito pouco
    é foi ser sido está estava ter tem tinha
    """.split()
)


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    """Tokeniza removendo acentos, pontuacao e stopwords em portugues."""
    text = _strip_accents(text.lower())
    tokens = _TOKEN_RE.findall(text)
    return [t for t in tokens if t not in _STOPWORDS_PT and len(t) > 1]


@dataclass
class TfidfVectorizer:
    """Vetorizador TF-IDF treinado sobre um corpus fixo (fit) e aplicado a
    novos documentos (transform), no estilo scikit-learn mas implementado do
    zero com dicionarios esparsos.
    """

    vocabulary_: dict[str, int] = field(default_factory=dict)
    idf_: dict[str, float] = field(default_factory=dict)
    _fitted: bool = False

    def fit(self, documents: list[str]) -> "TfidfVectorizer":
        if not documents:
            raise ValueError("corpus vazio: fit() precisa de ao menos um documento")

        doc_freq: Counter[str] = Counter()
        for doc in documents:
            terms = set(tokenize(doc))
            doc_freq.update(terms)

        n_docs = len(documents)
        self.vocabulary_ = {term: idx for idx, term in enumerate(sorted(doc_freq))}
        # IDF suavizado (como scikit-learn): log((1+N)/(1+df)) + 1, nunca
        # chega a zero mesmo para termo presente em todos os documentos.
        self.idf_ = {
            term: math.log((1 + n_docs) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }
        self._fitted = True
        return self

    def transform_one(self, document: str) -> dict[str, float]:
        """Retorna o vetor TF-IDF esparso (termo -> peso) de um documento."""
        if not self._fitted:
            raise RuntimeError("chame fit() antes de transform_one()")

        tokens = tokenize(document)
        if not tokens:
            return {}

        term_freq = Counter(tokens)
        total = sum(term_freq.values())
        vector: dict[str, float] = {}
        for term, count in term_freq.items():
            idf = self.idf_.get(term)
            if idf is None:
                continue  # termo fora do vocabulario de treino: ignorado
            tf = count / total
            vector[term] = tf * idf

        norm = math.sqrt(sum(w * w for w in vector.values()))
        if norm > 0:
            vector = {term: w / norm for term, w in vector.items()}
        return vector

    def transform(self, documents: list[str]) -> list[dict[str, float]]:
        return [self.transform_one(doc) for doc in documents]


def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """Similaridade de cosseno entre dois vetores esparsos ja normalizados.

    Como fit()/transform_one() ja devolvem vetores L2-normalizados, o
    cosseno se reduz ao produto escalar sobre as chaves em comum.
    """
    if not vec_a or not vec_b:
        return 0.0
    shorter, longer = (vec_a, vec_b) if len(vec_a) <= len(vec_b) else (vec_b, vec_a)
    return sum(weight * longer.get(term, 0.0) for term, weight in shorter.items())
