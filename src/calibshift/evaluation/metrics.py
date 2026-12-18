import numpy as np

def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """
    Computes Expected Calibration Error (ECE).
    probs: (N, C) array of predicted class probabilities
    labels: (N,) array of true class labels (0 or 1)
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            acc_in_bin = np.mean(accuracies[in_bin])
            conf_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(conf_in_bin - acc_in_bin) * prop_in_bin

    return float(ece)


def compute_risk_coverage(confidences: np.ndarray, predictions: np.ndarray, labels: np.ndarray):
    """
    Computes selective risk-coverage curve and Area Under Risk-Coverage (AURC).
    Sorts predictions by confidence descending.
    """
    order = np.argsort(-confidences)
    sorted_preds = predictions[order]
    sorted_labels = labels[order]

    correct = (sorted_preds == sorted_labels).astype(float)
    n = len(labels)

    coverages = np.arange(1, n + 1) / n
    cumulative_accuracy = np.cumsum(correct) / np.arange(1, n + 1)
    risks = 1.0 - cumulative_accuracy

    aurc = float(np.mean(risks))
    return coverages, risks, aurc
