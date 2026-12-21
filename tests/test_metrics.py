import numpy as np
from calibshift.evaluation.metrics import (
    compute_ece,
    compute_brier_score,
    compute_nll,
    compute_risk_coverage,
    slide_level_bootstrap,
)


def test_ece_perfect_calibration():
    probs = np.array([[0.8, 0.2], [0.8, 0.2], [0.8, 0.2], [0.8, 0.2], [0.8, 0.2]])
    labels = np.array([0, 0, 0, 0, 1])  # 80% accuracy on class 0 with 0.8 confidence
    ece = compute_ece(probs, labels, n_bins=10)
    assert np.isclose(ece, 0.0, atol=1e-6)


def test_temperature_scaling_preserves_aurc_sanity_check():
    """Sanity check: For binary classification, T-scaling is monotone on max prob and preserves AURC."""
    rng = np.random.default_rng(42)
    logits = rng.normal(size=(200, 2))
    labels = rng.integers(0, 2, size=200)

    def softmax(x):
        e = np.exp(x - np.max(x, axis=1, keepdims=True))
        return e / np.sum(e, axis=1, keepdims=True)

    probs_t1 = softmax(logits)
    probs_t2 = softmax(logits / 1.8)

    _, _, aurc1 = compute_risk_coverage(np.max(probs_t1, axis=1), np.argmax(probs_t1, axis=1), labels)
    _, _, aurc2 = compute_risk_coverage(np.max(probs_t2, axis=1), np.argmax(probs_t2, axis=1), labels)
    assert np.isclose(aurc1, aurc2, atol=1e-12)


def test_brier_and_nll_bounds():
    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    labels = np.array([0, 1])
    brier = compute_brier_score(probs, labels)
    nll = compute_nll(probs, labels)
    assert 0.0 <= brier < 0.1
    assert 0.0 <= nll < 0.25


def test_slide_level_bootstrap():
    rng = np.random.default_rng(123)
    probs = rng.dirichlet([2.0, 2.0], size=100)
    labels = rng.integers(0, 2, size=100)
    slides = np.repeat(np.arange(5), 20)
    res = slide_level_bootstrap(probs, labels, slides, n_boot=20, seed=42)
    assert "ece_15" in res
    assert res["ece_15"]["ci_lower"] <= res["ece_15"]["median"] <= res["ece_15"]["ci_upper"]
