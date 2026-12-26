# Calibration and Selective Prediction under Hospital Shift in Histopathology

When a tumor classifier meets a hospital it has never seen, does it still know when it is wrong? This project studies calibration and abstention (selective prediction) under real hospital-to-hospital shift on **Camelyon17-WILDS**, and asks how many labeled images from the new hospital are needed to restore trustworthy confidence.

> [!NOTE]
> **Draft status:** Preliminary results from a 3-seed study on one dataset. Confidence intervals and per-seed tables are still being added. This is methodology research on public data, not a clinical tool.

---

## Key findings (preliminary)

1. **Shift breaks calibration.** For a single ResNet-18 (`seed 42`), accuracy fell from **97.85%** (in-domain) to **80.08%** (unseen hospital), ECE rose from **0.0018** to **0.0879**, and AURC rose from **0.0015** to **0.0788**.
2. **Source-fitted temperature scaling transfers poorly.** A temperature fit on source data ($T = 1.18$) lowered OOD ECE only to **0.0685**. A temperature fit on the target labels ($T = 1.67$, an oracle upper bound) reached **0.0222**.
3. **Slide leakage inflates recalibration results.** With $k = 100$ labeled target patches, sampling patches at random gave ECE **0.0221**, while slide-disjoint sampling gave **0.0443**. In this setup, leakage made recalibration look about twice as effective as it was.
4. **Better calibration can cost selective prediction.** Platt scaling (ECE **0.0295** at $k = 100$) beat temperature scaling (**0.0443**), but its bias term reorders confidences and raised AURC from **0.0984** to **0.1208**. Temperature scaling leaves AURC unchanged, as expected for a binary task.
5. **A 3-seed ensemble helped on every metric, without any recalibration:** OOD accuracy **87.56%**, ECE **0.0284**, AURC **0.0386**. Seed-to-seed variance on this benchmark is large, so per-seed results are being added before this is treated as established.

---

## Research question and hypotheses

> *How much does calibration degrade under hospital shift, and how many labeled target-site images are needed before post-hoc recalibration makes abstention reliable?*

| ID | Hypothesis | Status |
|---|---|---|
| **H1** | Hospital shift degrades calibration and selective prediction | **Supported** (single seed) |
| **H2** | Calibration fit on the source hospital does not transfer to the target | **Supported** (single seed) |
| **H3** | A small slide-disjoint target sample restores much of the calibration; slide leakage overstates this | **Supported** (200 Monte Carlo draws per $k$) |
| **H4** | Recalibration and ranking quality trade off; ensembling improves both | **Preliminary** (3 seeds) |

---

## Dataset and splits

[**Camelyon17-WILDS**](https://wilds.stanford.edu/datasets/): lymph-node patch classification (tumor vs. normal), $96 \times 96$ patches from 5 hospitals. The dataset is released under CC0.

| Hospital | WILDS role | Use in this project | Slides |
|---|---|---|---|
| **0, 1, 2** | `train` | Training (45,000-patch balanced subsample) and a slide-disjoint validation set | ~30 |
| **3** | `ood_val` | *TODO: state exactly how it is used (e.g., held-out OOD validation / hyperparameter check)* | 5–10 |
| **4** | `ood_test` | Final unseen-hospital evaluation (85,054 patches) | 10 |

**Slide-overlap audit.** `scripts/audit_splits.py` found that the standard WILDS `id_val` split shares whole slides with `train`, which makes in-domain calibration look better than it is. We built slide-disjoint validation sets, and few-shot target samples never share a slide with the evaluation data. *TODO: state how many slides were held out (2 slides per training hospital = 6 slides total) and which hospital each evaluation set comes from.*

---

## Methods

* **Model:** ResNet-18 pretrained on ImageNet, fine-tuned with SGD and cosine annealing for 3 epochs on a class-balanced 45,000-patch subsample. Seeds `42`, `43`, and `44`.
* **Ensemble:** Average of the predictive distributions of the three seeds. No post-hoc recalibration.
* **Post-hoc calibration:** Temperature scaling (single scalar $T$) and Platt scaling (logit scale plus bias $a \cdot z + b$).
* **Few-shot recalibration:** $k$ labeled target patches ($k \in \{10, 25, 50, 100, 250, 500, 1000\}$) drawn from held-out slides, 200 Monte Carlo draws per $k$, always evaluated on slides not used for calibration.
* **Metrics:** ECE (10, 15, 20, and 30 bins), adaptive ECE (ACE), Brier score, NLL, AURC, and E-AURC.
* **Uncertainty:** Slide-level cluster bootstrap (200 resamples), which respects the correlation between patches from the same slide.

---

## Results

*TODO: state which evaluation set each table uses. The few-shot experiments (H3) are evaluated on slides held out from the calibration sample (5 calibration slides vs. 5 disjoint evaluation slides per draw), so their baselines differ slightly from full 10-slide test-set values.*

### H1: Shift degrades calibration and selective prediction (single model, seed 42)

| Metric | In-domain (`id_val` / slide-disjoint val) | Unseen hospital (OOD test) |
|---|---|---|
| **Accuracy** | 97.85% | 80.08% |
| **ECE (15 bins)** | 0.0018 | 0.0879 |
| **Brier score** | 0.0211 | 0.2915 |
| **AURC** | 0.0015 | 0.0788 |
| **95% CI** | *TBD* | *TBD* |

### H2: Temperature scaling does not transfer

| Calibration | OOD ECE |
|---|---|
| **None ($T = 1$)** | 0.0879 |
| **Source-fit temperature ($T = 1.18$)** | 0.0685 |
| **Target-fit temperature ($T = 1.67$, oracle upper bound)** | 0.0222 |

For two classes, temperature scaling is a monotone transform of the confidence ranking, so AURC is unchanged. This is a correctness check on the code, not a finding.

### H3: Few-shot recalibration and slide leakage

![k-shot recalibration curve](results/figures/k_shot_efficiency_curve.png)

| Method at $k = 100$ | OOD ECE (Median) |
|---|---|
| **Temperature scaling, slide-disjoint** | 0.0443 |
| **Platt scaling, slide-disjoint** | 0.0295 |
| **Temperature scaling, patch-random (leaky)** | 0.0221 |

### H4: Calibration vs. selective prediction, and ensembling

![Reliability diagram and risk-coverage curve](results/figures/reliability_and_risk_coverage.png)

| Model | OOD accuracy | OOD ECE | OOD AURC |
|---|---|---|---|
| **Single model (`seed 42`)** | 80.08% | 0.0879 | 0.0788 |
| **3-seed ensemble** | **87.56%** | **0.0284** | **0.0386** |

Platt scaling lowered ECE (**0.0295** vs. **0.0443**) but raised AURC (**0.0984** to **0.1208** on the 5-slide evaluation split), because its bias term changes the ordering of maximum softmax confidences. Temperature scaling cannot change the ordering.

---

## Limitations

* **Single benchmark:** One dataset, one backbone (ResNet-18), and a binary task.
* **Seed variance:** Three seeds (`42`, `43`, `44`). Camelyon17 results are known to vary substantially across seeds, so single-seed numbers should be read with caution.
* **Small cluster count:** Only 10 slides in the unseen test hospital, so slide-level bootstrap intervals are naturally wide.
* **Subsampled training:** Short training (3 epochs) on a 45,000-patch subsample, not the full training set.
* **Custom ID split:** The slide-disjoint validation sets are our own construction, not an official WILDS split.
* **Prevalence shift:** Whether Platt scaling's advantage comes from hospital-level or slide-level class prevalence shift was not isolated. *TODO: compare label prevalence across hospitals and slides.*
* **Scope:** Methodology research on public data. No clinical validity is claimed.

---

## Repository structure

```text
calib-shift-medimg/
├── scripts/
│   ├── audit_splits.py            # slide/hospital metadata audit, disjointness checks
│   └── plot_results.py            # publication figures
├── src/calibshift/
│   ├── data/camelyon.py           # WILDS wrapper, subsampling, slide-disjoint splits
│   ├── models/backbones.py        # ResNet-18
│   ├── training/train.py          # multi-seed training and logit caching
│   └── evaluation/
│       ├── metrics.py             # ECE, ACE, Brier, NLL, AURC, E-AURC, cluster bootstrap
│       ├── evaluate_baseline.py   # ID vs. OOD baseline report
│       └── run_full_study.py      # H1-H4, Platt vs. TS, conformal, ensemble
├── tests/test_metrics.py          # unit tests for metric invariants
├── results/figures/               # committed final figures
├── outputs/                       # git-ignored: checkpoints, logits, metrics JSON, plots
├── data/                          # git-ignored: raw dataset
├── pyproject.toml
└── README.md
```

---

## Reproducing the results

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e .

# Download Camelyon17-WILDS (about 11 GB download, 15 GB on disk)
python -c "from wilds import get_dataset; get_dataset(dataset='camelyon17', root_dir='data/raw', download=True)"

python scripts/audit_splits.py
python src/calibshift/training/train.py                   # edit seeds/args to match your script
python src/calibshift/evaluation/run_full_study.py        # writes outputs/metrics/full_study_results.json
python scripts/plot_results.py                            # writes outputs/plots/*.png
pytest -q
```

Full machine-readable results are written to `outputs/metrics/full_study_results.json`.

---

## References

*Please verify all details before submission.*

* **Koh et al.** *WILDS: A Benchmark of in-the-Wild Distribution Shifts.* ICML 2021. <https://arxiv.org/abs/2012.07421>
* **Bandi et al.** *From Detection of Individual Metastases to Classification of Lymph Node Status at the Patient Level: The CAMELYON17 Challenge.* IEEE TMI, 2019.
* **Guo et al.** *On Calibration of Modern Neural Networks.* ICML 2017.
* **Lakshminarayanan et al.** *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* NeurIPS 2017.
* **Platt.** *Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.* 1999.
* **Geifman, Uziel, & El-Yaniv.** *Bias-Reduced Uncertainty Estimation for Deep Neural Classifiers.* ICLR 2019 (E-AURC).
* *Benchmarking common uncertainty estimation methods with histopathological images under domain shift and label noise.* `arXiv:2301.01054`.
* *Pitfalls of Conformal Predictions for Medical Image Classification.* `arXiv:2506.18162`.

---

## License and data

**Code license:** *TODO (for example MIT).*  
**Data license:** Camelyon17-WILDS is released under **CC0**; please cite the WILDS and CAMELYON17 papers above.
