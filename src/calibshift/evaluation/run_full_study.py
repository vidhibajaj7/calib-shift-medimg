import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from calibshift.evaluation.metrics import (
    compute_all_metrics,
    compute_ece,
    compute_brier_score,
    compute_nll,
    compute_risk_coverage,
    slide_level_bootstrap,
)


# =====================================================================
# 1. POST-HOC RECALIBRATORS: TEMPERATURE SCALING vs. PLATT SCALING
# =====================================================================
def fit_temperature_scaling(logits: np.ndarray, labels: np.ndarray, lr: float = 0.02, max_iter: int = 100) -> float:
    """1-parameter scalar Temperature Scaling (logits / T)."""
    logits_t = torch.from_numpy(logits).float()
    labels_t = torch.from_numpy(labels).long()
    temp = nn.Parameter(torch.ones(1) * 1.3)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.LBFGS([temp], lr=lr, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = criterion(logits_t / temp.clamp(min=0.05, max=10.0), labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(temp.clamp(min=0.05, max=10.0).item())


def apply_temperature_scaling(logits: np.ndarray, temp: float) -> np.ndarray:
    logits_t = torch.from_numpy(logits).float() / temp
    return F.softmax(logits_t, dim=-1).numpy()


def fit_platt_scaling(logits: np.ndarray, labels: np.ndarray, lr: float = 0.02, max_iter: int = 100) -> Tuple[float, float]:
    """
    2-parameter Platt Scaling on binary logit margin: P(y=1) = sigmoid(a * z + b),
    where z = logit_1 - logit_0. Captures both confidence scaling (a) and class-prior bias shift (b).
    """
    margin = torch.from_numpy(logits[:, 1] - logits[:, 0]).float()
    labels_t = torch.from_numpy(labels).float()

    a = nn.Parameter(torch.ones(1) * 0.8)
    b = nn.Parameter(torch.zeros(1))
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.LBFGS([a, b], lr=lr, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        scaled = a.clamp(min=0.05, max=10.0) * margin + b.clamp(min=-5.0, max=5.0)
        loss = criterion(scaled, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(a.clamp(min=0.05, max=10.0).item()), float(b.clamp(min=-5.0, max=5.0).item())


def apply_platt_scaling(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    margin = logits[:, 1] - logits[:, 0]
    p1 = 1.0 / (1.0 + np.exp(-(a * margin + b)))
    p0 = 1.0 - p1
    return np.stack([p0, p1], axis=1)


# =====================================================================
# 2. H3: SLIDE-DISJOINT vs. PATCH-NAIVE FEW-SHOT RECALIBRATION
# =====================================================================
def run_h3_slide_disjoint_experiment(
    ood_logits: np.ndarray,
    ood_labels: np.ndarray,
    ood_slides: np.ndarray,
    id_temp: float,
    id_platt: Tuple[float, float],
    budgets: List[int] = [10, 25, 50, 100, 250, 500, 1000],
    n_draws: int = 200,
) -> Dict:
    """
    Evaluates H3 with strict SLIDE-DISJOINT partitioning:
    In each draw, half of the OOD slides form the calibration pool and the remaining
    disjoint slides form the evaluation set.
    Compares Temperature Scaling vs. Platt Scaling, and quantifies slide-leakage bias.
    """
    unique_slides = np.unique(ood_slides)
    n_slides = len(unique_slides)
    n_cal_slides = max(1, n_slides // 2)

    records = {
        "n_draws": n_draws,
        "unique_ood_slides": int(n_slides),
        "cal_slides_per_draw": int(n_cal_slides),
        "eval_slides_per_draw": int(n_slides - n_cal_slides),
        "budgets": {},
    }

    # Precompute k=0 (Uncalibrated & ID-Transferred) and Oracle over disjoint eval slides
    k0_uncal_ece, k0_id_ts_ece, k0_id_platt_ece, oracle_ts_ece, oracle_platt_ece = [], [], [], [], []

    for draw in range(n_draws):
        rng = np.random.default_rng(seed=5000 + draw)
        perm_slides = rng.permutation(unique_slides)
        cal_slides = perm_slides[:n_cal_slides]
        eval_slides = perm_slides[n_cal_slides:]

        cal_mask = np.isin(ood_slides, cal_slides)
        eval_mask = np.isin(ood_slides, eval_slides)

        ev_logits, ev_labels = ood_logits[eval_mask], ood_labels[eval_mask]
        cal_logits, cal_labels = ood_logits[cal_mask], ood_labels[cal_mask]

        # k=0 baselines on the exact same evaluation slides
        probs_uncal = apply_temperature_scaling(ev_logits, 1.0)
        probs_id_ts = apply_temperature_scaling(ev_logits, id_temp)
        probs_id_platt = apply_platt_scaling(ev_logits, id_platt[0], id_platt[1])

        k0_uncal_ece.append(compute_ece(probs_uncal, ev_labels, n_bins=15))
        k0_id_ts_ece.append(compute_ece(probs_id_ts, ev_labels, n_bins=15))
        k0_id_platt_ece.append(compute_ece(probs_id_platt, ev_labels, n_bins=15))

        # Slide-disjoint upper bound (fit on all calibration slides, evaluate on disjoint eval slides)
        t_opt = fit_temperature_scaling(cal_logits, cal_labels)
        a_opt, b_opt = fit_platt_scaling(cal_logits, cal_labels)
        oracle_ts_ece.append(compute_ece(apply_temperature_scaling(ev_logits, t_opt), ev_labels, n_bins=15))
        oracle_platt_ece.append(compute_ece(apply_platt_scaling(ev_logits, a_opt, b_opt), ev_labels, n_bins=15))

    def summarize_array(arr):
        a = np.array(arr)
        return {
            "mean": float(np.mean(a)),
            "std": float(np.std(a)),
            "median": float(np.median(a)),
            "p10": float(np.percentile(a, 10)),
            "p25": float(np.percentile(a, 25)),
            "p75": float(np.percentile(a, 75)),
            "p90": float(np.percentile(a, 90)),
        }

    records["k0_baselines"] = {
        "uncalibrated_ece": summarize_array(k0_uncal_ece),
        "id_transfer_ts_ece": summarize_array(k0_id_ts_ece),
        "id_transfer_platt_ece": summarize_array(k0_id_platt_ece),
        "slide_disjoint_upper_bound_ts_ece": summarize_array(oracle_ts_ece),
        "slide_disjoint_upper_bound_platt_ece": summarize_array(oracle_platt_ece),
    }

    for k in budgets:
        disjoint_ts_ece, disjoint_platt_ece, disjoint_brier = [], [], []
        leaky_ts_ece = []  # For comparison: patch-random sampling without slide separation

        for draw in range(n_draws):
            rng = np.random.default_rng(seed=10000 + k * 1000 + draw)
            perm_slides = rng.permutation(unique_slides)
            cal_slides = perm_slides[:n_cal_slides]
            eval_slides = perm_slides[n_cal_slides:]

            cal_idx = np.where(np.isin(ood_slides, cal_slides))[0]
            eval_idx = np.where(np.isin(ood_slides, eval_slides))[0]

            # 1. SLIDE-DISJOINT k-shot sample
            k_eff = min(k, len(cal_idx))
            chosen_cal = rng.choice(cal_idx, size=k_eff, replace=False)

            t_k = fit_temperature_scaling(ood_logits[chosen_cal], ood_labels[chosen_cal])
            a_k, b_k = fit_platt_scaling(ood_logits[chosen_cal], ood_labels[chosen_cal])

            ev_logits, ev_labels = ood_logits[eval_idx], ood_labels[eval_idx]
            probs_ts = apply_temperature_scaling(ev_logits, t_k)
            probs_platt = apply_platt_scaling(ev_logits, a_k, b_k)

            disjoint_ts_ece.append(compute_ece(probs_ts, ev_labels, n_bins=15))
            disjoint_platt_ece.append(compute_ece(probs_platt, ev_labels, n_bins=15))
            disjoint_brier.append(compute_brier_score(probs_ts, ev_labels))

            # 2. LEAKY (same-slide) patch-random sample for ablation comparison
            all_idx = np.arange(len(ood_labels))
            chosen_leaky = rng.choice(all_idx, size=k, replace=False)
            rem_mask = np.ones(len(ood_labels), dtype=bool)
            rem_mask[chosen_leaky] = False
            t_leaky = fit_temperature_scaling(ood_logits[chosen_leaky], ood_labels[chosen_leaky])
            probs_leaky = apply_temperature_scaling(ood_logits[rem_mask], t_leaky)
            leaky_ts_ece.append(compute_ece(probs_leaky, ood_labels[rem_mask], n_bins=15))

        records["budgets"][str(k)] = {
            "slide_disjoint_ts_ece": summarize_array(disjoint_ts_ece),
            "slide_disjoint_platt_ece": summarize_array(disjoint_platt_ece),
            "slide_disjoint_ts_brier": summarize_array(disjoint_brier),
            "leaky_patch_random_ts_ece": summarize_array(leaky_ts_ece),
        }

    return records


# =====================================================================
# 3. H4: THRESHOLD TRANSFER & SPLIT CONFORMAL PREDICTION
# =====================================================================
def run_threshold_transfer_and_conformal(
    id_logits: np.ndarray,
    id_labels: np.ndarray,
    ood_logits: np.ndarray,
    ood_labels: np.ndarray,
    ood_slides: np.ndarray,
    target_risks: List[float] = [0.02, 0.05, 0.10],
    alpha: float = 0.10,
) -> Dict:
    """
    1. Threshold Transfer: Picks confidence threshold tau on ID validation to achieve target risk r*,
       then evaluates actual realized risk and coverage on OOD before vs. after k=100 slide-disjoint recalibration.
    2. Split Conformal Prediction: Evaluates empirical coverage (target 1 - alpha = 90%) and average set size
       when calibrated on ID vs. slide-disjoint k=100 target labels.
    """
    id_probs = apply_temperature_scaling(id_logits, 1.0)
    id_confs = np.max(id_probs, axis=1)
    id_preds = np.argmax(id_probs, axis=1)
    id_errors = (id_preds != id_labels).astype(float)

    # Fit slide-disjoint k=100 recalibrators on first half of OOD slides, evaluate on second half
    unique_slides = np.unique(ood_slides)
    cal_slides = unique_slides[: len(unique_slides) // 2]
    eval_slides = unique_slides[len(unique_slides) // 2 :]

    cal_idx = np.where(np.isin(ood_slides, cal_slides))[0]
    eval_idx = np.where(np.isin(ood_slides, eval_slides))[0]

    rng = np.random.default_rng(42)
    chosen_cal = rng.choice(cal_idx, size=min(100, len(cal_idx)), replace=False)

    t_k100 = fit_temperature_scaling(ood_logits[chosen_cal], ood_labels[chosen_cal])
    a_k100, b_k100 = fit_platt_scaling(ood_logits[chosen_cal], ood_labels[chosen_cal])

    ev_logits, ev_labels = ood_logits[eval_idx], ood_labels[eval_idx]
    ood_probs_uncal = apply_temperature_scaling(ev_logits, 1.0)
    ood_probs_ts = apply_temperature_scaling(ev_logits, t_k100)
    ood_probs_platt = apply_platt_scaling(ev_logits, a_k100, b_k100)

    transfer_results = {}
    grid = np.linspace(0.50, 0.999, 500)

    for r_star in target_risks:
        # Find smallest threshold tau on ID Val such that empirical risk <= r_star
        selected_tau = 0.999
        for tau in grid:
            mask = id_confs >= tau
            if np.sum(mask) > 50:
                emp_risk = float(np.mean(id_errors[mask]))
                if emp_risk <= r_star:
                    selected_tau = float(tau)
                    break

        id_mask = id_confs >= selected_tau
        id_realized_risk = float(np.mean(id_errors[id_mask]))
        id_cov = float(np.mean(id_mask))

        method_outcomes = {}
        for m_name, probs in [
            ("uncalibrated_ood", ood_probs_uncal),
            ("k100_temp_scaled_ood", ood_probs_ts),
            ("k100_platt_scaled_ood", ood_probs_platt),
        ]:
            confs = np.max(probs, axis=1)
            preds = np.argmax(probs, axis=1)
            mask = confs >= selected_tau
            cov = float(np.mean(mask))
            risk = float(np.mean(preds[mask] != ev_labels[mask])) if np.sum(mask) > 0 else 0.0
            method_outcomes[m_name] = {
                "realized_risk": risk,
                "risk_violation": float(risk - r_star),
                "coverage": cov,
            }

        transfer_results[f"target_risk_{r_star:.2f}"] = {
            "source_threshold_tau": selected_tau,
            "id_realized_risk": id_realized_risk,
            "id_coverage": id_cov,
            "ood_outcomes": method_outcomes,
        }

    # Split Conformal Prediction (Non-conformity score s_i = 1 - P(y_true))
    id_scores = 1.0 - id_probs[np.arange(len(id_labels)), id_labels]
    n_id = len(id_scores)
    q_id = float(np.quantile(id_scores, np.ceil((n_id + 1) * (1 - alpha)) / n_id))

    cal_probs_uncal = apply_temperature_scaling(ood_logits[chosen_cal], 1.0)
    cal_scores_ood = 1.0 - cal_probs_uncal[np.arange(len(chosen_cal)), ood_labels[chosen_cal]]
    n_cal = len(cal_scores_ood)
    q_ood_k100 = float(np.quantile(cal_scores_ood, np.ceil((n_cal + 1) * (1 - alpha)) / n_cal))

    conformal_results = {"target_coverage": 1.0 - alpha}
    for name, q_hat in [("id_calibrated_conformal", q_id), ("ood_k100_calibrated_conformal", q_ood_k100)]:
        # Prediction set includes class c if 1 - P(y=c) <= q_hat  <=>  P(y=c) >= 1 - q_hat
        in_set = ood_probs_uncal >= (1.0 - q_hat)
        covered = in_set[np.arange(len(ev_labels)), ev_labels]
        set_sizes = np.sum(in_set, axis=1)
        conformal_results[name] = {
            "q_hat": q_hat,
            "empirical_coverage": float(np.mean(covered)),
            "avg_set_size": float(np.mean(set_sizes)),
            "singleton_fraction": float(np.mean(set_sizes == 1)),
        }

    return {"threshold_transfer": transfer_results, "conformal": conformal_results}


# =====================================================================
# 4. MAIN ORCHESTRATOR (SINGLE-SEED, MULTI-SEED & DEEP ENSEMBLE)
# =====================================================================
def main():
    logits_dir = Path("outputs/logits")
    out_dir = Path("outputs/metrics")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover all available seeds
    ood_files = sorted(logits_dir.glob("ood_test_logits_seed*.npz"))
    seeds = [int(f.stem.replace("ood_test_logits_seed", "")) for f in ood_files]
    print("=" * 78)
    print(f"  COMPREHENSIVE STUDY EVALUATION | Discovered Seeds: {seeds}")
    print("=" * 78)

    all_seed_metrics = {}
    ensemble_id_probs, ensemble_ood_probs = [], []
    id_labels_ref, id_slides_ref = None, None
    ood_labels_ref, ood_slides_ref = None, None

    for seed in seeds:
        id_data = np.load(logits_dir / f"id_val_logits_seed{seed}.npz")
        ood_data = np.load(logits_dir / f"ood_test_logits_seed{seed}.npz")

        id_logits, id_labels, id_slides = id_data["logits"], id_data["labels"], id_data["slides"]
        ood_logits, ood_labels, ood_slides = ood_data["logits"], ood_data["labels"], ood_data["slides"]

        id_probs = apply_temperature_scaling(id_logits, 1.0)
        ood_probs = apply_temperature_scaling(ood_logits, 1.0)

        ensemble_id_probs.append(id_probs)
        ensemble_ood_probs.append(ood_probs)
        id_labels_ref, id_slides_ref = id_labels, id_slides
        ood_labels_ref, ood_slides_ref = ood_labels, ood_slides

        # Fit ID recalibrators
        t_id = fit_temperature_scaling(id_logits, id_labels)
        a_id, b_id = fit_platt_scaling(id_logits, id_labels)

        # Upper bound (fit on OOD directly - strictly labeled as theoretical upper bound)
        t_upper = fit_temperature_scaling(ood_logits, ood_labels)
        a_upper, b_upper = fit_platt_scaling(ood_logits, ood_labels)

        id_metrics = compute_all_metrics(id_probs, id_labels)
        id_boot = slide_level_bootstrap(id_probs, id_labels, id_slides, n_boot=200, seed=seed)

        ood_uncal_metrics = compute_all_metrics(ood_probs, ood_labels)
        ood_uncal_boot = slide_level_bootstrap(ood_probs, ood_labels, ood_slides, n_boot=200, seed=seed)

        ood_id_ts_probs = apply_temperature_scaling(ood_logits, t_id)
        ood_id_platt_probs = apply_platt_scaling(ood_logits, a_id, b_id)

        ood_upper_ts_probs = apply_temperature_scaling(ood_logits, t_upper)
        ood_upper_platt_probs = apply_platt_scaling(ood_logits, a_upper, b_upper)

        all_seed_metrics[str(seed)] = {
            "id_val": {"point": id_metrics, "slide_bootstrap_95ci": id_boot},
            "ood_test_uncalibrated": {"point": ood_uncal_metrics, "slide_bootstrap_95ci": ood_uncal_boot},
            "ood_test_id_temp_transfer": {
                "temp": t_id,
                "point": compute_all_metrics(ood_id_ts_probs, ood_labels),
            },
            "ood_test_id_platt_transfer": {
                "a": a_id,
                "b": b_id,
                "point": compute_all_metrics(ood_id_platt_probs, ood_labels),
            },
            "ood_test_upper_bound_temp": {
                "temp": t_upper,
                "point": compute_all_metrics(ood_upper_ts_probs, ood_labels),
            },
            "ood_test_upper_bound_platt": {
                "a": a_upper,
                "b": b_upper,
                "point": compute_all_metrics(ood_upper_platt_probs, ood_labels),
            },
        }

        print(f"\n--- Seed {seed} Summary (with 95% Slide-Level Bootstrap CI) ---")
        id_ece_ci = id_boot["ece_15"]
        ood_ece_ci = ood_uncal_boot["ece_15"]
        ood_acc_ci = ood_uncal_boot["acc"]
        id_eaurc_ci = id_boot["e_aurc"]
        ood_eaurc_ci = ood_uncal_boot["e_aurc"]

        print(f"  [ID Val (patch-split)] Acc: {id_metrics['acc']*100:.2f}% | ECE: {id_metrics['ece_15']:.4f} (95% CI: [{id_ece_ci['ci_lower']:.4f}, {id_ece_ci['ci_upper']:.4f}]) | E-AURC: {id_metrics['e_aurc']:.4f} ([{id_eaurc_ci['ci_lower']:.4f}, {id_eaurc_ci['ci_upper']:.4f}])")
        print(f"  [OOD Test Uncal]       Acc: {ood_uncal_metrics['acc']*100:.2f}% (95% CI: [{ood_acc_ci['ci_lower']*100:.2f}%, {ood_acc_ci['ci_upper']*100:.2f}%])")
        print(f"                         ECE(15): {ood_uncal_metrics['ece_15']:.4f} (95% CI: [{ood_ece_ci['ci_lower']:.4f}, {ood_ece_ci['ci_upper']:.4f}]) | ACE(15): {ood_uncal_metrics['ace_15']:.4f} | Brier: {ood_uncal_metrics['brier']:.4f} | NLL: {ood_uncal_metrics['nll']:.4f}")
        print(f"                         AURC: {ood_uncal_metrics['aurc']:.4f} | E-AURC: {ood_uncal_metrics['e_aurc']:.4f} (95% CI: [{ood_eaurc_ci['ci_lower']:.4f}, {ood_eaurc_ci['ci_upper']:.4f}])")
        print(f"  [Bin Sensitivity OOD]  ECE@10: {ood_uncal_metrics['ece_10']:.4f} | ECE@15: {ood_uncal_metrics['ece_15']:.4f} | ECE@20: {ood_uncal_metrics['ece_20']:.4f} | ECE@30: {ood_uncal_metrics['ece_30']:.4f}")
        print(f"  [Recalibrators OOD]    ID-Temp (T={t_id:.2f}) ECE: {all_seed_metrics[str(seed)]['ood_test_id_temp_transfer']['point']['ece_15']:.4f} | ID-Platt ECE: {all_seed_metrics[str(seed)]['ood_test_id_platt_transfer']['point']['ece_15']:.4f}")
        print(f"  [Upper Bounds OOD]     Oracle-Temp (T={t_upper:.2f}) ECE: {all_seed_metrics[str(seed)]['ood_test_upper_bound_temp']['point']['ece_15']:.4f} | Oracle-Platt (a={a_upper:.2f}, b={b_upper:.2f}) ECE: {all_seed_metrics[str(seed)]['ood_test_upper_bound_platt']['point']['ece_15']:.4f}")

    # Deep Ensemble evaluation if multiple seeds exist
    ensemble_summary = None
    if len(seeds) > 1:
        ens_ood_probs = np.mean(ensemble_ood_probs, axis=0)
        ens_metrics = compute_all_metrics(ens_ood_probs, ood_labels_ref)
        ens_boot = slide_level_bootstrap(ens_ood_probs, ood_labels_ref, ood_slides_ref, n_boot=200, seed=999)
        ensemble_summary = {"n_models": len(seeds), "point": ens_metrics, "slide_bootstrap_95ci": ens_boot}
        print(f"\n--- Deep Ensemble ({len(seeds)} Seeds) OOD Test ---")
        print(f"  Acc: {ens_metrics['acc']*100:.2f}% | ECE: {ens_metrics['ece_15']:.4f} | Brier: {ens_metrics['brier']:.4f} | AURC: {ens_metrics['aurc']:.4f}")

    # Run Slide-Disjoint H3 and H4 on Primary Seed (or first seed)
    primary_seed = seeds[0]
    id_data = np.load(logits_dir / f"id_val_logits_seed{primary_seed}.npz")
    ood_data = np.load(logits_dir / f"ood_test_logits_seed{primary_seed}.npz")

    t_id = fit_temperature_scaling(id_data["logits"], id_data["labels"])
    platt_id = fit_platt_scaling(id_data["logits"], id_data["labels"])

    print("\nRunning H3 Slide-Disjoint vs. Patch-Leaky Recalibration (200 random slide splits per budget)...")
    h3_results = run_h3_slide_disjoint_experiment(
        ood_data["logits"], ood_data["labels"], ood_data["slides"], id_temp=t_id, id_platt=platt_id, n_draws=200
    )

    print(f"\n{'Budget (k)':>10} | {'Slide-Disjoint TS ECE (Med [P25, P75])':>40} | {'Slide-Disjoint Platt ECE':>26} | {'Leaky Patch-Random ECE':>24}")
    print("-" * 108)
    for k_str, res in h3_results["budgets"].items():
        ts = res["slide_disjoint_ts_ece"]
        pl = res["slide_disjoint_platt_ece"]
        lk = res["leaky_patch_random_ts_ece"]
        print(f"{int(k_str):>10d} | {ts['median']:>8.4f} [{ts['p25']:.4f}, {ts['p75']:.4f}] (mean {ts['mean']:.4f}) | {pl['median']:>8.4f} (mean {pl['mean']:.4f}) | {lk['median']:>8.4f} (mean {lk['mean']:.4f})")

    print("\nRunning H4 Source-to-Target Threshold Transfer & Split Conformal Prediction...")
    h4_results = run_threshold_transfer_and_conformal(
        id_data["logits"], id_data["labels"], ood_data["logits"], ood_data["labels"], ood_data["slides"]
    )
    for r_key, r_val in h4_results["threshold_transfer"].items():
        uncal_r = r_val["ood_outcomes"]["uncalibrated_ood"]
        ts_r = r_val["ood_outcomes"]["k100_temp_scaled_ood"]
        pl_r = r_val["ood_outcomes"]["k100_platt_scaled_ood"]
        print(f"  [{r_key}] Tau={r_val['source_threshold_tau']:.3f} | ID Risk={r_val['id_realized_risk']*100:.2f}% -> OOD Uncal Risk={uncal_r['realized_risk']*100:.2f}% (Cov {uncal_r['coverage']*100:.1f}%) | k=100 TS Risk={ts_r['realized_risk']*100:.2f}% | k=100 Platt Risk={pl_r['realized_risk']*100:.2f}%")

    full_output = {
        "seeds_evaluated": seeds,
        "per_seed_metrics": all_seed_metrics,
        "deep_ensemble": ensemble_summary,
        "h3_slide_disjoint_recalibration": h3_results,
        "h4_threshold_transfer_and_conformal": h4_results,
    }

    out_path = out_dir / "full_study_results.json"
    with open(out_path, "w") as f:
        json.dump(full_output, f, indent=2)
    print(f"\n[OK] Saved complete study metrics to {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
