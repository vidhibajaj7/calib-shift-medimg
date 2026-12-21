from typing import Dict, Tuple, List
import numpy as np


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15, adaptive: bool = False) -> float:
    """
    Compute Expected Calibration Error (ECE).
    If adaptive=True, uses equal-mass (quantile) bins instead of equal-width bins.
    """
    if probs.ndim == 2:
        confidences = np.max(probs, axis=1)
        predictions = np.argmax(probs, axis=1)
    else:
        confidences = probs
        predictions = (probs >= 0.5).astype(int)

    accuracies = (predictions == labels).astype(float)

    if adaptive:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bin_boundaries = np.quantile(confidences, quantiles)
        bin_boundaries[0] = 0.0
        bin_boundaries[-1] = 1.0
    else:
        bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    n_samples = len(labels)

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute Brier score for binary/multiclass probabilities."""
    if probs.ndim == 2:
        n_classes = probs.shape[1]
        one_hot = np.eye(n_classes)[labels]
        return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    else:
        return float(np.mean((probs - labels) ** 2))


def compute_nll(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    """Compute Negative Log-Likelihood (Cross-Entropy)."""
    probs_clipped = np.clip(probs, eps, 1.0 - eps)
    if probs_clipped.ndim == 2:
        chosen = probs_clipped[np.arange(len(labels)), labels]
        return float(-np.mean(np.log(chosen)))
    else:
        return float(-np.mean(labels * np.log(probs_clipped) + (1 - labels) * np.log(1 - probs_clipped)))


def compute_risk_coverage(
    confidences: np.ndarray, predictions: np.ndarray, labels: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute selective risk-coverage curve and Area Under Risk-Coverage Curve (AURC)."""
    n = len(labels)
    sorted_indices = np.argsort(confidences)[::-1]
    sorted_errors = (predictions[sorted_indices] != labels[sorted_indices]).astype(float)

    cum_errors = np.cumsum(sorted_errors)
    k_array = np.arange(1, n + 1)

    coverages = k_array / float(n)
    risks = cum_errors / k_array
    aurc = float(np.sum((risks[1:] + risks[:-1]) * np.diff(coverages)) / 2.0)


    return coverages, risks, aurc


def compute_all_metrics(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    """Compute comprehensive metrics including bin-sensitivity checks."""
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = float(np.mean(preds == labels))

    ece_10 = compute_ece(probs, labels, n_bins=10, adaptive=False)
    ece_15 = compute_ece(probs, labels, n_bins=15, adaptive=False)
    ece_20 = compute_ece(probs, labels, n_bins=20, adaptive=False)
    ece_30 = compute_ece(probs, labels, n_bins=30, adaptive=False)
    ace_15 = compute_ece(probs, labels, n_bins=15, adaptive=True)

    brier = compute_brier_score(probs, labels)
    nll = compute_nll(probs, labels)

    _, _, aurc = compute_risk_coverage(confs, preds, labels)
    oracle_conf = (preds == labels).astype(np.float64)
    _, _, aurc_opt = compute_risk_coverage(oracle_conf, preds, labels)
    e_aurc = float(aurc - aurc_opt)

    return {
        "acc": acc,
        "ece_10": ece_10,
        "ece_15": ece_15,
        "ece_20": ece_20,
        "ece_30": ece_30,
        "ace_15": ace_15,
        "brier": brier,
        "nll": nll,
        "aurc": aurc,
        "e_aurc": e_aurc,
    }


def slide_level_bootstrap(
    probs: np.ndarray,
    labels: np.ndarray,
    slides: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Cluster bootstrap at the SLIDE level to compute 95% confidence intervals.
    Resamples slides with replacement to account for intra-slide patch correlation.
    """
    rng = np.random.default_rng(seed)
    unique_slides = np.unique(slides)
    n_slides = len(unique_slides)

    # Pre-index slide masks for fast resampling
    slide_indices = {s: np.where(slides == s)[0] for s in unique_slides}

    boot_records: Dict[str, List[float]] = {
        "acc": [], "ece_15": [], "ace_15": [], "brier": [], "nll": [], "aurc": [], "e_aurc": []
    }

    for _ in range(n_boot):
        sampled_slides = rng.choice(unique_slides, size=n_slides, replace=True)
        idx = np.concatenate([slide_indices[s] for s in sampled_slides])

        b_probs = probs[idx]
        b_labels = labels[idx]

        confs = np.max(b_probs, axis=1)
        preds = np.argmax(b_probs, axis=1)

        boot_records["acc"].append(float(np.mean(preds == b_labels)))
        boot_records["ece_15"].append(compute_ece(b_probs, b_labels, n_bins=15, adaptive=False))
        boot_records["ace_15"].append(compute_ece(b_probs, b_labels, n_bins=15, adaptive=True))
        boot_records["brier"].append(compute_brier_score(b_probs, b_labels))
        boot_records["nll"].append(compute_nll(b_probs, b_labels))

        _, _, aurc = compute_risk_coverage(confs, preds, b_labels)
        oracle_conf = (preds == b_labels).astype(np.float64)
        _, _, aurc_opt = compute_risk_coverage(oracle_conf, preds, b_labels)
        boot_records["aurc"].append(aurc)
        boot_records["e_aurc"].append(float(aurc - aurc_opt))

    summary = {}
    for k, vals in boot_records.items():
        arr = np.array(vals)
        summary[k] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "median": float(np.median(arr)),
            "ci_lower": float(np.percentile(arr, 2.5)),
            "ci_upper": float(np.percentile(arr, 97.5)),
        }
    return summary
