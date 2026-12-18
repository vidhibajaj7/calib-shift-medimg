import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.abspath("src"))

from calibshift.evaluation.metrics import compute_ece, compute_risk_coverage

def test_perfect_calibration():
    probs = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    labels = np.array([1, 1, 0, 0])
    ece = compute_ece(probs, labels, n_bins=10)
    assert ece == pytest.approx(0.0, abs=1e-5)

def test_risk_coverage():
    confidences = np.array([0.95, 0.90, 0.80, 0.40])
    predictions = np.array([1, 1, 0, 1])
    labels = np.array([1, 1, 0, 0])
    coverages, risks, aurc = compute_risk_coverage(confidences, predictions, labels)
    
    assert risks[2] == 0.0
    assert risks[3] == 0.25
