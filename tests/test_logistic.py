from claims_matcher.logistic import LogisticRegression


def _linearly_separable_dataset():
    # Classe 0: ambas as features baixas. Classe 1: ambas altas.
    X = [
        [0.1, 0.2], [0.2, 0.1], [0.0, 0.3], [0.3, 0.0], [0.15, 0.15],
        [9.8, 9.5], [9.5, 9.9], [10.0, 9.7], [9.7, 10.0], [9.9, 9.9],
    ]
    y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    return X, y


def test_fit_then_predict_separates_classes_perfectly():
    X, y = _linearly_separable_dataset()
    model = LogisticRegression(learning_rate=0.5, n_iterations=1000).fit(X, y)
    predictions = model.predict(X)
    assert predictions == y


def test_predict_proba_is_bounded_between_zero_and_one():
    X, y = _linearly_separable_dataset()
    model = LogisticRegression().fit(X, y)
    for p in model.predict_proba(X):
        assert 0.0 <= p <= 1.0


def test_predict_proba_higher_for_positive_class_examples():
    X, y = _linearly_separable_dataset()
    model = LogisticRegression().fit(X, y)
    probs = model.predict_proba(X)
    avg_class0 = sum(p for p, label in zip(probs, y) if label == 0) / y.count(0)
    avg_class1 = sum(p for p, label in zip(probs, y) if label == 1) / y.count(1)
    assert avg_class1 > avg_class0


def test_predict_before_fit_raises():
    import pytest

    with pytest.raises(RuntimeError):
        LogisticRegression().predict_proba([[1.0, 2.0]])


def test_fit_rejects_mismatched_lengths():
    import pytest

    with pytest.raises(ValueError):
        LogisticRegression().fit([[1.0, 2.0]], [0, 1])
