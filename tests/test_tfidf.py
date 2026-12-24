from claims_matcher.tfidf import TfidfVectorizer, cosine_similarity, tokenize


def test_tokenize_removes_accents_and_stopwords():
    tokens = tokenize("O carro é vermelho e está danificado")
    assert "carro" in tokens
    assert "vermelho" in tokens
    assert "esta" in tokens or "está" not in tokens
    assert "o" not in tokens
    assert "e" not in tokens


def test_identical_documents_have_similarity_one():
    vec = TfidfVectorizer().fit([
        "colisao de veiculo na via expressa",
        "incendio residencial com danos estruturais",
    ])
    v1 = vec.transform_one("colisao de veiculo na via expressa")
    v2 = vec.transform_one("colisao de veiculo na via expressa")
    assert cosine_similarity(v1, v2) == 1.0


def test_disjoint_documents_have_similarity_zero():
    vec = TfidfVectorizer().fit([
        "colisao de veiculo na via expressa",
        "incendio residencial com danos estruturais",
        "roubo de joias na residencia",
    ])
    v1 = vec.transform_one("colisao de veiculo")
    v2 = vec.transform_one("incendio residencial")
    assert cosine_similarity(v1, v2) == 0.0


def test_idf_downweights_common_terms():
    # "danos" aparece em todos os documentos -> idf baixo; "roubo" so em um
    # -> idf mais alto. Isso deve se refletir no peso tfidf do termo.
    vec = TfidfVectorizer().fit([
        "danos materiais no veiculo",
        "danos estruturais no imovel",
        "roubo com danos ao patrimonio",
    ])
    v3 = vec.transform_one("roubo com danos ao patrimonio")
    assert v3["roubo"] > v3["danos"]


def test_fit_rejects_empty_corpus():
    import pytest

    with pytest.raises(ValueError):
        TfidfVectorizer().fit([])


def test_transform_one_before_fit_raises():
    import pytest

    with pytest.raises(RuntimeError):
        TfidfVectorizer().transform_one("algum texto")


def test_unknown_terms_are_ignored_not_crashing():
    vec = TfidfVectorizer().fit(["colisao de veiculo"])
    # "zzxyqq" nunca apareceu no corpus de treino.
    result = vec.transform_one("zzxyqq colisao")
    assert "zzxyqq" not in result
    assert "colisao" in result
