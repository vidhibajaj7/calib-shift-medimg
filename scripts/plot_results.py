import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from calibshift.evaluation.run_full_study import (
    apply_temperature_scaling,
    cross_fit_slide_disjoint_predictions,
)
from calibshift.evaluation.metrics import compute_risk_coverage

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 11.5, "axes.titlesize": 12.5})


def plot_h3_curve(study_data: dict, plot_dirs: list[Path]):
    h3 = study_data["h3_slide_disjoint_recalibration"]
    n_draws = h3["n_draws"]
    k0 = h3["k0_baselines"]

    budgets = sorted([int(k) for k in h3["budgets"].keys()])
    x_positions = [0] + list(range(1, len(budgets) + 1))
    x_labels = ["0\n(Uncal)"] + [str(b) for b in budgets]

    ts_med = [k0["uncalibrated_ece"]["median"]] + [h3["budgets"][str(b)]["slide_disjoint_ts_ece"]["median"] for b in budgets]
    ts_p25 = [k0["uncalibrated_ece"]["p25"]] + [h3["budgets"][str(b)]["slide_disjoint_ts_ece"]["p25"] for b in budgets]
    ts_p75 = [k0["uncalibrated_ece"]["p75"]] + [h3["budgets"][str(b)]["slide_disjoint_ts_ece"]["p75"] for b in budgets]

    pl_med = [k0["uncalibrated_ece"]["median"]] + [h3["budgets"][str(b)]["slide_disjoint_platt_ece"]["median"] for b in budgets]
    pl_p25 = [k0["uncalibrated_ece"]["p25"]] + [h3["budgets"][str(b)]["slide_disjoint_platt_ece"]["p25"] for b in budgets]
    pl_p75 = [k0["uncalibrated_ece"]["p75"]] + [h3["budgets"][str(b)]["slide_disjoint_platt_ece"]["p75"] for b in budgets]

    lk_med = [k0["uncalibrated_ece"]["median"]] + [h3["budgets"][str(b)]["leaky_patch_random_ts_ece"]["median"] for b in budgets]

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=300)

    id_trans_med = k0["id_transfer_ts_ece"]["median"]
    upper_ts_med = k0["slide_disjoint_upper_bound_ts_ece"]["median"]

    ax.axhline(id_trans_med, color="#ff7f0e", linestyle="-.", linewidth=1.4, label=f"ID-Transferred Temp Scaling (ECE: {id_trans_med:.4f})")
    ax.axhline(upper_ts_med, color="#1f77b4", linestyle=":", linewidth=1.4, label=f"Upper Bound: Single-Model TS on Cal Slides (ECE: {upper_ts_med:.4f})")

    ax.plot(x_positions, ts_med, marker="o", color="#1f77b4", linewidth=2.2, label="Single-Model Slide-Disjoint TS (Median)")
    ax.fill_between(x_positions, ts_p25, ts_p75, color="#1f77b4", alpha=0.16, label=f"Single-Model TS IQR (25th–75th Pct, {n_draws} Draws)")

    ax.plot(x_positions, pl_med, marker="s", color="#2ca02c", linewidth=2.0, label="Single-Model Slide-Disjoint Platt (Median)")
    ax.fill_between(x_positions, pl_p25, pl_p75, color="#2ca02c", alpha=0.12)

    if k0.get("ensemble_k0_uncalibrated_ece") is not None:
        ens_med = [k0["ensemble_k0_uncalibrated_ece"]["median"]] + [
            h3["budgets"][str(b)]["ensemble_slide_disjoint_ts_ece"]["median"] for b in budgets
        ]
        ens_p25 = [k0["ensemble_k0_uncalibrated_ece"]["p25"]] + [
            h3["budgets"][str(b)]["ensemble_slide_disjoint_ts_ece"]["p25"] for b in budgets
        ]
        ens_p75 = [k0["ensemble_k0_uncalibrated_ece"]["p75"]] + [
            h3["budgets"][str(b)]["ensemble_slide_disjoint_ts_ece"]["p75"] for b in budgets
        ]
        ax.plot(x_positions, ens_med, marker="P", color="#9467bd", linewidth=2.2, label="Deep Ensemble + Slide-Disjoint TS (Median)")
        ax.fill_between(x_positions, ens_p25, ens_p75, color="#9467bd", alpha=0.15)

    ax.plot(x_positions, lk_med, marker="^", color="#d62728", linestyle="--", linewidth=1.5, alpha=0.8, label="Naive Patch-Random TS (Same-Slide Leakage)")

    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Target Hospital Label Budget $k$ (Log-Spaced Axis with $k=0$ Anchor)")
    ax.set_ylabel("Out-of-Domain Expected Calibration Error (ECE, 15 Bins)")
    ax.set_title(f"H3: Single-Model & Ensemble Slide-Disjoint Few-Shot Recalibration ({n_draws} Draws)")
    ax.set_ylim(0.0, max(ts_p75) * 1.15)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)
    plt.tight_layout()

    for d in plot_dirs:
        d.mkdir(parents=True, exist_ok=True)
        plt.savefig(d / "k_shot_efficiency_curve.png")
    plt.close()


def compute_reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10):
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == labels).astype(float)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    bin_confs, bin_accs = [], []
    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i + 1]) if i > 0 else (confs >= bins[i]) & (confs <= bins[i + 1])
        if np.sum(mask) > 0:
            bin_confs.append(np.mean(confs[mask]))
            bin_accs.append(np.mean(accs[mask]))
    return np.array(bin_confs), np.array(bin_accs)


def plot_reliability_and_rc(study_data: dict, plot_dirs: list[Path]):
    logits_dir = Path("outputs/logits")
    seeds = study_data["seeds_evaluated"]
    p_seed = seeds[0]

    id_data = np.load(logits_dir / f"id_slide_disjoint_logits_seed{p_seed}.npz")
    ood_data = np.load(logits_dir / f"ood_test_logits_seed{p_seed}.npz")

    ood_logits, ood_labels, ood_slides = ood_data["logits"], ood_data["labels"], ood_data["slides"]
    p_id = apply_temperature_scaling(id_data["logits"], 1.0)
    p_uncal = apply_temperature_scaling(ood_logits, 1.0)
    p_ts, p_platt = cross_fit_slide_disjoint_predictions(ood_logits, ood_labels, ood_slides, k=100, seed=p_seed)

    seed_files = sorted(logits_dir.glob("ood_test_logits_seed*.npz"))
    ens_probs = np.mean([apply_temperature_scaling(np.load(f)["logits"], 1.0) for f in seed_files], axis=0) if len(seed_files) > 1 else None

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), dpi=300)

    ax = axes[0]
    ax.plot([0.5, 1.0], [0.5, 1.0], "k--", linewidth=1.2, label="Perfect Calibration")
    curves = [
        ("ID Slide-Disjoint Val (Clean)", p_id, id_data["labels"], "#7f7f7f", "d"),
        ("OOD Test (Uncalibrated)", p_uncal, ood_labels, "#d62728", "o"),
        ("OOD Test (k=100 Temp Scaled)", p_ts, ood_labels, "#1f77b4", "s"),
        ("OOD Test (k=100 Platt / Decoupled)", p_platt, ood_labels, "#2ca02c", "^"),
    ]
    if ens_probs is not None:
        curves.append((f"OOD Test ({len(seed_files)}-Seed Ensemble)", ens_probs, ood_labels, "#9467bd", "P"))

    for name, probs, lbls, col, mk in curves:
        bc, ba = compute_reliability_bins(probs, lbls)
        ax.plot(bc, ba, marker=mk, color=col, linewidth=2.0, label=name)

    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram (Full 10-Slide Cross-Fitted OOD)")
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(0.45, 1.02)
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.3)

    ax2 = axes[1]
    rc_curves = [
        ("ID Slide-Disjoint Val", p_id, id_data["labels"], "#2ca02c", "-"),
        ("OOD Uncal / TS / Decoupled Platt", p_uncal, ood_labels, "#d62728", "-"),
        ("OOD Standard Platt (Shifted Rank)", p_platt, ood_labels, "#1f77b4", "--"),
    ]
    if ens_probs is not None:
        rc_curves.append((f"OOD ({len(seed_files)}-Seed Ensemble)", ens_probs, ood_labels, "#9467bd", "-."))

    for name, probs, lbls, col, ls in rc_curves:
        cov, risk, aurc = compute_risk_coverage(np.max(probs, axis=1), np.argmax(probs, axis=1), lbls)
        step = max(1, len(cov) // 500)
        ax2.plot(cov[::step], risk[::step] * 100, color=col, linestyle=ls, linewidth=2.0, label=f"{name} (AURC={aurc:.4f})")

    ax2.set_xlabel("Coverage (Fraction of Accepted Samples)")
    ax2.set_ylabel("Selective Risk / Error Rate (%)")
    ax2.set_title("Selective Risk-Coverage Curve (Full 10-Slide OOD)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.3)

    plt.tight_layout()
    for d in plot_dirs:
        plt.savefig(d / "reliability_and_risk_coverage.png")
    plt.close()

    # Plot 3: Per-Slide Heterogeneity in OOD Test (10 Slides)
    slide_rows = study_data["prevalence_and_slide_audit"]["ood_per_slide_breakdown"]
    s_ids = [f"S{r['slide_id']}" for r in slide_rows]
    s_prev = [r["tumor_prevalence"] * 100 for r in slide_rows]
    s_acc = [r["acc"] * 100 for r in slide_rows]
    s_ece = [r["ece_15"] * 100 for r in slide_rows]

    fig, ax = plt.subplots(figsize=(8.8, 4.4), dpi=300)
    x = np.arange(len(s_ids))
    w = 0.26
    ax.bar(x - w, s_prev, width=w, label="True Tumor Prevalence (%)", color="#1f77b4")
    ax.bar(x, s_acc, width=w, label="Slide Accuracy (%)", color="#2ca02c")
    ax.bar(x + w, s_ece, width=w, label="Slide ECE (×100)", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(s_ids)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Per-Slide Heterogeneity Across the 10 Test Slides in Hospital 4")
    ax.legend(frameon=True, facecolor="white")
    plt.tight_layout()
    for d in plot_dirs:
        plt.savefig(d / "per_slide_heterogeneity.png")
    plt.close()
    print("[OK] Saved all 3 figures to outputs/plots/ and results/figures/")


def main():
    plot_dirs = [Path("outputs/plots"), Path("results/figures")]
    with open("outputs/metrics/full_study_results.json", "r") as f:
        study_data = json.load(f)

    plot_h3_curve(study_data, plot_dirs)
    plot_reliability_and_rc(study_data, plot_dirs)


if __name__ == "__main__":
    main()
