from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from calibshift.evaluation.metrics import compute_ece


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor, lr: float = 0.01, max_iter: int = 100) -> float:
    """Fit scalar temperature T on a small subset of (logits, targets)."""
    temp = nn.Parameter(torch.ones(1) * 1.5)
    nll_criterion = nn.CrossEntropyLoss()
    optimizer = optim.LBFGS([temp], lr=lr, max_iter=max_iter)

    def eval_loss():
        optimizer.zero_grad()
        loss = nll_criterion(logits / temp.clamp(min=0.05, max=10.0), targets)
        loss.backward()
        return loss

    optimizer.step(eval_loss)
    return float(temp.clamp(min=0.05, max=10.0).item())


def eval_ece_with_temp(logits: torch.Tensor, targets_np: np.ndarray, temp: float) -> float:
    scaled_probs = F.softmax(logits / temp, dim=-1).numpy()
    return float(compute_ece(scaled_probs, targets_np, n_bins=15))


def main():
    logits_dir = Path("outputs/logits")
    id_val_data = np.load(logits_dir / "id_val_logits_seed42.npz")
    ood_test_data = np.load(logits_dir / "ood_test_logits_seed42.npz")

    id_logits = torch.from_numpy(id_val_data["logits"]).float()
    id_targets = torch.from_numpy(id_val_data["labels"]).long()

    ood_logits = torch.from_numpy(ood_test_data["logits"]).float()
    ood_targets = torch.from_numpy(ood_test_data["labels"]).long()
    ood_targets_np = ood_targets.numpy()

    # Reference baselines
    t_id = fit_temperature(id_logits, id_targets)
    t_oracle = fit_temperature(ood_logits, ood_targets)

    ece_uncal = eval_ece_with_temp(ood_logits, ood_targets_np, temp=1.0)
    ece_id_transfer = eval_ece_with_temp(ood_logits, ood_targets_np, temp=t_id)
    ece_oracle = eval_ece_with_temp(ood_logits, ood_targets_np, temp=t_oracle)

    print("\n" + "=" * 72)
    print("  FEW-SHOT TARGET RECALIBRATION (H3: Label-Budget Efficiency Curve)")
    print("=" * 72)
    print(f"  Uncalibrated (T = 1.00)        : OOD ECE = {ece_uncal:.4f}")
    print(f"  ID-Transferred (T = {t_id:.2f})      : OOD ECE = {ece_id_transfer:.4f}")
    print(f"  OOD Oracle (T = {t_oracle:.2f})          : OOD ECE = {ece_oracle:.4f}")
    print("-" * 72)
    print(f"{'Budget (k)':>12} | {'Fitted T (mean ± std)':>22} | {'OOD ECE (mean ± std)':>22} | {'Gap Closed':>10}")
    print("-" * 72)

    budgets = [10, 25, 50, 100, 250, 500, 1000]
    n_trials = 25
    n_total = len(ood_targets)

    results = {
        "baselines": {
            "uncalibrated_ece": ece_uncal,
            "id_transfer_ece": ece_id_transfer,
            "id_temp": t_id,
            "oracle_ece": ece_oracle,
            "oracle_temp": t_oracle,
        },
        "budgets": {},
    }

    for k in budgets:
        ece_trials = []
        temp_trials = []

        for trial in range(n_trials):
            rng = np.random.default_rng(seed=1000 + k * 100 + trial)
            idx = rng.choice(n_total, size=k, replace=False)

            sub_logits = ood_logits[idx]
            sub_targets = ood_targets[idx]

            t_k = fit_temperature(sub_logits, sub_targets)
            ece_k = eval_ece_with_temp(ood_logits, ood_targets_np, temp=t_k)

            temp_trials.append(t_k)
            ece_trials.append(ece_k)

        mean_t, std_t = float(np.mean(temp_trials)), float(np.std(temp_trials))
        mean_ece, std_ece = float(np.mean(ece_trials)), float(np.std(ece_trials))

        # Percentage of the (Uncalibrated -> Oracle) ECE gap closed
        gap_closed = (ece_uncal - mean_ece) / (ece_uncal - ece_oracle) * 100.0

        print(f"{k:>12d} | {mean_t:>9.3f} ± {std_t:<9.3f} | {mean_ece:>9.4f} ± {std_ece:<9.4f} | {gap_closed:>8.1f}%")

        results["budgets"][str(k)] = {
            "mean_temp": mean_t,
            "std_temp": std_t,
            "mean_ece": mean_ece,
            "std_ece": std_ece,
            "gap_closed_pct": float(gap_closed),
        }

    print("=" * 72 + "\n")

    out_dir = Path("outputs/metrics")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "k_shot_recalibration_seed42.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved budget analysis metrics to {out_file}")


if __name__ == "__main__":
    main()
