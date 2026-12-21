import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from calibshift.evaluation.run_full_study import (
    fit_temperature_scaling,
    apply_temperature_scaling,
    fit_platt_scaling,
    apply_platt_scaling,
)
from calibshift.evaluation.metrics import compute_risk_coverage

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 11.5, "axes.titlesize": 12.5})


def plot_h3_curve(study_data: dict, out_dir: Path):
    h3 = study_data["h3_slide_disjoint_recalibration"]
    n_draws = h3["n_draws"]
    k0 = h3["k0_baselines"]

    budgets = sorted([int(k) for k in h3["budgets"].keys()])
    x_positions = [0] + list(range(1, len(budgets) + 1))
    x_labels = ["0\n(Uncal)"] + [str(b) for b in budgets]

    # Slide-disjoint TS median & IQR/10-90 percentile bands
    ts_med = [k0["uncalibrated_ece"]["median"]] + [h3["budgets"][str(b)]["slide_disjoint_ts_ece"]["median"] for b in budgets]
    ts_p25 = [k0["uncalibrated_ece"]["p25"]] + [h3["budgets"][str(b)]["slide_disjoint_ts_ece"]["p25"] for b in budgets]
    ts_p75 = [k0["uncalibrated_ece"]["p75"]] + [h3["budgets"][str(b)]["slide_disjoint_ts_ece"]["p75"] for b in budgets]

    # Slide-disjoint Platt median
    pl_med = [k0["uncalibrated_ece"]["median"]] + [h3["budgets"][str(b)]["slide_disjoint_platt_ece"]["median"] for b in budgets]
    pl_p25 = [k0["uncalibrated_ece"]["p25"]] + [h3["budgets"][str(b)]["slide_disjoint_platt_ece"]["p25"] for b in budgets]
    pl_p75 = [k0["uncalibrated_ece"]["p75"]] + [h3["budgets"][str(b)]["slide_disjoint_platt_ece"]["p75"] for b in budgets]

    # Leaky patch-random median (to illustrate slide-leakage optimism)
    lk_med = [k0["uncalibrated_ece"]["median"]] + [h3["budgets"][str(b)]["leaky_patch_random_ts_ece"]["median"] for b in budgets]

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=300)

    # Reference baselines
    id_trans_med = k0["id_transfer_ts_ece"]["median"]
    upper_ts_med = k0["slide_disjoint_upper_bound_ts_ece"]["median"]
    upper_pl_med = k0["slide_disjoint_upper_bound_platt_ece"]["median"]

    ax.axhline(id_trans_med, color="#ff7f0e", linestyle="-.", linewidth=1.5, label=f"ID-Transferred Temp Scaling (Median ECE: {id_trans_med:.4f})")
    ax.axhline(upper_ts_med, color="#1f77b4", linestyle=":", linewidth=1.5, label=f"Upper Bound: Temp Scaling on Cal Slides (ECE: {upper_ts_med:.4f})")
    ax.axhline(upper_pl_med, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"Upper Bound: Platt Scaling on Cal Slides (ECE: {upper_pl_med:.4f})")

    # Plot curves
    ax.plot(x_positions, ts_med, marker="o", color="#1f77b4", linewidth=2.2, label="Slide-Disjoint Temp Scaling (Median ECE)")
    ax.fill_between(x_positions, ts_p25, ts_p75, color="#1f77b4", alpha=0.18, label=f"Temp Scaling IQR (25th–75th Pct, {n_draws} Draws)")

    ax.plot(x_positions, pl_med, marker="s", color="#2ca02c", linewidth=2.0, label="Slide-Disjoint Platt Scaling (Temp + Bias, Median)")
    ax.fill_between(x_positions, pl_p25, pl_p75, color="#2ca02c", alpha=0.14, label=f"Platt Scaling IQR (25th–75th Pct, {n_draws} Draws)")

    ax.plot(x_positions, lk_med, marker="^", color="#d62728", linestyle="--", linewidth=1.5, alpha=0.8, label="Naive Patch-Random TS (Has Same-Slide Leakage)")

    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Target Hospital Label Budget $k$ (Log-Spaced Axis with $k=0$ Anchor)")
    ax.set_ylabel("Out-of-Domain Expected Calibration Error (ECE, 15 Bins)")
    ax.set_title(f"H3: Slide-Disjoint Few-Shot Recalibration on Camelyon17 OOD ({n_draws} Random Draws)")
    ax.set_ylim(0.0, max(ts_p75) * 1.15)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9)
    plt.tight_layout()

    out_path = out_dir / "k_shot_efficiency_curve.png"
    plt.savefig(out_path)
    plt.close()
    print(f"[OK] Saved upgraded H3 plot to {out_path}")


def compute_reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10):
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == labels).astype(float)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    bin_confs, bin_accs, bin_counts = [], [], []
    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i + 1]) if i > 0 else (confs >= bins[i]) & (confs <= bins[i + 1])
        if np.sum(mask) > 0:
            bin_confs.append(np.mean(confs[mask]))
            bin_accs.append(np.mean(accs[mask]))
            bin_counts.append(np.sum(mask))
    return np.array(bin_confs), np.array(bin_accs), np.array(bin_counts)


def plot_reliability_and_rc(out_dir: Path):
    logits_dir = Path("outputs/logits")
    id_data = np.load(logits_dir / "id_val_logits_seed42.npz")
    ood_data = np.load(logits_dir / "ood_test_logits_seed42.npz")

    ood_logits, ood_labels, ood_slides = ood_data["logits"], ood_data["labels"], ood_data["slides"]
    unique_slides = np.unique(ood_slides)
    cal_idx = np.where(np.isin(ood_slides, unique_slides[:5]))[0]
    eval_idx = np.where(np.isin(ood_slides, unique_slides[5:]))[0]

    rng = np.random.default_rng(42)
    chosen_k100 = rng.choice(cal_idx, size=100, replace=False)
    t_k100 = fit_temperature_scaling(ood_logits[chosen_k100], ood_labels[chosen_k100])
    a_k100, b_k100 = fit_platt_scaling(ood_logits[chosen_k100], ood_labels[chosen_k100])

    ev_logits, ev_labels = ood_logits[eval_idx], ood_labels[eval_idx]
    p_uncal = apply_temperature_scaling(ev_logits, 1.0)
    p_ts = apply_temperature_scaling(ev_logits, t_k100)
    p_platt = apply_platt_scaling(ev_logits, a_k100, b_k100)
    p_id = apply_temperature_scaling(id_data["logits"], 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)

    # Panel 1: Reliability Diagram
    ax = axes[0]
    ax.plot([0.5, 1.0], [0.5, 1.0], "k--", linewidth=1.2, label="Perfect Calibration")
    for name, probs, col, mk in [
        ("In-Domain Val (Uncal)", p_id, "#7f7f7f", "d"),
        ("OOD Test (Uncalibrated)", p_uncal, "#d62728", "o"),
        ("OOD Test (k=100 Temp Scaled)", p_ts, "#1f77b4", "s"),
        ("OOD Test (k=100 Platt Scaled)", p_platt, "#2ca02c", "^"),
    ]:
        bc, ba, _ = compute_reliability_bins(probs, id_data["labels"] if "In-Domain" in name else ev_labels)
        ax.plot(bc, ba, marker=mk, color=col, linewidth=2.0, label=name)

    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram (Slide-Disjoint Evaluation)")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.45, 1.02)
    ax.legend(loc="lower right", frameon=True, facecolor="white")

    # Panel 2: Selective Risk-Coverage Curve
    ax2 = axes[1]
    for name, probs, labels, col, ls in [
        ("In-Domain Val", p_id, id_data["labels"], "#2ca02c", "-"),
        ("OOD Test (Uncal / Temp Scaled)", p_uncal, ev_labels, "#d62728", "-"),
        ("OOD Test (Platt Scaled k=100)", p_platt, ev_labels, "#1f77b4", "--"),
    ]:
        cov, risk, aurc = compute_risk_coverage(np.max(probs, axis=1), np.argmax(probs, axis=1), labels)
        step = max(1, len(cov) // 500)
        ax2.plot(cov[::step], risk[::step] * 100, color=col, linestyle=ls, linewidth=2.0, label=f"{name} (AURC={aurc:.4f})")

    ax2.set_xlabel("Coverage (Fraction of Accepted Samples)")
    ax2.set_ylabel("Selective Risk / Error Rate (%)")
    ax2.set_title("H1 & H4: Selective Risk-Coverage Curve")
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    plt.tight_layout()
    rel_path = out_dir / "reliability_and_risk_coverage.png"
    plt.savefig(rel_path)
    plt.close()
    print(f"[OK] Saved Reliability Diagram & Risk-Coverage plot to {rel_path}")


def main():
    out_dir = Path("outputs/plots")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open("outputs/metrics/full_study_results.json", "r") as f:
        study_data = json.load(f)

    plot_h3_curve(study_data, out_dir)
    plot_reliability_and_rc(out_dir)


if __name__ == "__main__":
    main()
