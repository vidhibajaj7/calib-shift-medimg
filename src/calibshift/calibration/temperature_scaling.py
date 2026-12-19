from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from calibshift.evaluation.metrics import compute_ece, compute_risk_coverage


class TemperatureScaling(nn.Module):
    def __init__(self):
        super().__init__()
        # Initialize temperature parameter T = 1.0
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, logits: torch.Tensor, targets: torch.Tensor, lr: float = 0.01, max_iter: int = 100):
        """Fit temperature T by minimizing Negative Log Likelihood (NLL) on validation logits."""
        nll_criterion = nn.CrossEntropyLoss()
        optimizer = optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def eval_loss():
            optimizer.zero_grad()
            scaled_logits = self.forward(logits)
            loss = nll_criterion(scaled_logits, targets)
            loss.backward()
            return loss

        optimizer.step(eval_loss)
        return self.temperature.item()


def evaluate_scaled(logits: torch.Tensor, targets: torch.Tensor, temp: float):
    scaled_logits = logits / temp
    probs = F.softmax(scaled_logits, dim=-1)
    confs, preds = torch.max(probs, dim=-1)

    probs_np = probs.numpy()
    confs_np = confs.numpy()
    preds_np = preds.numpy()
    targets_np = targets.numpy()

    acc = float((preds_np == targets_np).mean())
    ece = compute_ece(probs_np, targets_np, n_bins=15)
    _, _, aurc = compute_risk_coverage(confs_np, preds_np, targets_np)

    oracle_conf = (preds_np == targets_np).astype(np.float64)
    _, _, aurc_opt = compute_risk_coverage(oracle_conf, preds_np, targets_np)
    e_aurc = aurc - aurc_opt

    return {
        "acc": acc,
        "ece": float(ece),
        "aurc": float(aurc),
        "e_aurc": float(e_aurc),
    }


def main():
    logits_dir = Path("outputs/logits")
    id_val_data = np.load(logits_dir / "id_val_logits_seed42.npz")
    ood_test_data = np.load(logits_dir / "ood_test_logits_seed42.npz")

    id_logits = torch.from_numpy(id_val_data["logits"]).float()
    id_targets = torch.from_numpy(id_val_data["labels"]).long()

    ood_logits = torch.from_numpy(ood_test_data["logits"]).float()
    ood_targets = torch.from_numpy(ood_test_data["labels"]).long()

    print("\n" + "=" * 60)
    print("  TEMPERATURE SCALING EXPERIMENT (H2: Cross-Domain Transfer)")
    print("=" * 60)

    # 1. Fit Temperature on In-Domain Validation
    model = TemperatureScaling()
    best_temp = model.fit(id_logits, id_targets)
    print(f"\n[Fitted In-Domain Temperature]: T = {best_temp:.4f}")

    # 2. Evaluate ID Val Before & After
    id_before = evaluate_scaled(id_logits, id_targets, temp=1.0)
    id_after = evaluate_scaled(id_logits, id_targets, temp=best_temp)

    print("\n--- In-Domain (ID Val) ---")
    print(f"  Before Scaling (T=1.0)      -> ECE: {id_before['ece']:.4f} | AURC: {id_before['aurc']:.4f}")
    print(f"  After Scaling (T={best_temp:.2f})    -> ECE: {id_after['ece']:.4f} | AURC: {id_after['aurc']:.4f}")

    # 3. Evaluate Out-of-Domain Test Before & After using ID Temperature
    ood_before = evaluate_scaled(ood_logits, ood_targets, temp=1.0)
    ood_after = evaluate_scaled(ood_logits, ood_targets, temp=best_temp)

    print("\n--- Out-of-Domain (OOD Test) Transfer ---")
    print(f"  Before Scaling (T=1.0)      -> ECE: {ood_before['ece']:.4f} | AURC: {ood_before['aurc']:.4f}")
    print(f"  After Scaling (T={best_temp:.2f})    -> ECE: {ood_after['ece']:.4f} | AURC: {ood_after['aurc']:.4f}")

    # 4. Check Oracle OOD Temperature (if we had labels from the target hospital)
    oracle_model = TemperatureScaling()
    ood_oracle_temp = oracle_model.fit(ood_logits, ood_targets)
    ood_oracle = evaluate_scaled(ood_logits, ood_targets, temp=ood_oracle_temp)

    print(f"\n--- Out-of-Domain Oracle (Fitted on OOD directly, T={ood_oracle_temp:.2f}) ---")
    print(f"  Oracle Scaled ECE: {ood_oracle['ece']:.4f} | AURC: {ood_oracle['aurc']:.4f}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
