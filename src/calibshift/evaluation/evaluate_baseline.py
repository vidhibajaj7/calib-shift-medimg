from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from calibshift.evaluation.metrics import compute_ece, compute_risk_coverage


def evaluate_split(logits_path: Path):
    data = np.load(logits_path)
    logits = torch.from_numpy(data["logits"]).float()
    targets = torch.from_numpy(data["labels"]).long()

    probs = F.softmax(logits, dim=-1)
    confs, preds = torch.max(probs, dim=-1)

    probs_np = probs.numpy()
    confs_np = confs.numpy()
    preds_np = preds.numpy()
    targets_np = targets.numpy()

    acc = float((preds_np == targets_np).mean())
    ece = compute_ece(probs_np, targets_np, n_bins=15)

    # compute_risk_coverage returns a tuple: (coverages, risks, aurc)
    _, _, aurc = compute_risk_coverage(confs_np, preds_np, targets_np)

    # Oracle ranking: every correct prediction is ranked above every wrong one.
    # This gives the best possible AURC for this model's predictions.
    oracle_conf = (preds_np == targets_np).astype(np.float64)
    _, _, aurc_opt = compute_risk_coverage(oracle_conf, preds_np, targets_np)
    e_aurc = aurc - aurc_opt

    return {
        "acc": acc,
        "ece": float(ece),
        "aurc": float(aurc),
        "e_aurc": float(e_aurc),
        "n_samples": len(targets_np),
    }


def main():
    logits_dir = Path("outputs/logits")
    id_val_path = logits_dir / "id_val_logits_seed42.npz"
    ood_test_path = logits_dir / "ood_test_logits_seed42.npz"

    print("\n" + "=" * 60)
    print("  EVALUATION: IN-DOMAIN vs. OUT-OF-DOMAIN (BASELINE)")
    print("=" * 60)

    for name, path in [("In-Domain (ID Val)", id_val_path),
                       ("Out-of-Domain (OOD Test)", ood_test_path)]:
        res = evaluate_split(path)
        print(f"\n[{name}] ({res['n_samples']:,} samples)")
        print(f"  Accuracy : {res['acc'] * 100:.2f}%")
        print(f"  ECE      : {res['ece']:.4f}")
        print(f"  AURC     : {res['aurc']:.4f}")
        print(f"  E-AURC   : {res['e_aurc']:.4f}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()