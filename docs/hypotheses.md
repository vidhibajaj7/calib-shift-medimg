# Scientific Protocol & Hypotheses: Calibration and Abstention Under Hospital Shift

## Experimental Protocol & Data Hygiene
1. **Dataset**: Camelyon17-WILDS (histopathology lymph node metastasis classification across 5 hospitals).
2. **Slide-Overlap Audit**:
   - In standard WILDS, `id_val` shares whole-slide images (WSIs) with `train` (random patch split across the 30 training slides). Consequently, raw `id_val` metrics are optimistic due to intra-slide visual similarity.
   - To prevent this from distorting conclusions, we report both standard `id_val` and a **slide-disjoint holding-out of training slides**, alongside `ood_val` (Hospital 3, 5 disjoint slides) and `ood_test` (Hospital 4, 10 disjoint slides).
3. **Slide-Level Cluster Bootstrap**: Because patches within a slide are correlated, all confidence intervals are computed via 200-iteration **slide-level cluster bootstrap** (resampling whole slides with replacement).

---

## Core Testable Hypotheses & Sanity Checks

### H1 (Degradation of Calibration & Selective Prediction Under Shift)
* **Hypothesis**: Hospital-to-hospital domain shift significantly increases Expected Calibration Error (ECE across $M \in \{10, 15, 20, 30\}$ bins, Adaptive ECE, Brier score, and NLL) and degrades selective prediction (increasing absolute AURC and E-AURC).
* **Metric Reporting**: Always report absolute values alongside 95% slide-bootstrap confidence intervals (avoiding unstable ratios over small in-domain denominators).

### H2 (In-Domain Recalibration Transfer Deficit & Monotonicity Sanity Check)
* **Hypothesis**: Source-hospital Temperature Scaling ($T_{\text{ID}}$) fails to close the calibration gap relative to the target-domain theoretical upper bound ($T_{\text{OOD-upper}}$, fit strictly for post-hoc reference and never used for model decisions).
* **Theoretical Sanity Check**: For binary classification, scalar Temperature Scaling is a strictly monotone transformation of the maximum softmax probability and therefore **must leave AURC invariant**. Verifying $\text{AURC}(T=1) = \text{AURC}(T)$ serves as a mathematical sanity check on our evaluation pipeline, not an empirical discovery.

### H3 (Slide-Disjoint Few-Shot Target Recalibration: Temperature vs. Platt Scaling)
* **Hypothesis**: A small target budget of $k$ labeled patches drawn strictly from **slides disjoint from the evaluation slides** substantially reduces OOD ECE and Brier score.
* **Platt vs. Temperature Scaling**: Because hospital shift can induce both confidence misscaling and effective class-prior shift across slides, 2-parameter Platt Scaling ($\text{sigmoid}(a \cdot z + b)$) is compared against 1-parameter Temperature Scaling ($z / T$) to isolate bias/prevalence shift from temperature scaling.
* **Slide-Leakage Ablation**: We explicitly compare slide-disjoint $k$-shot sampling against naive patch-random sampling to quantify the optimistic bias caused by same-slide patch leakage.

### H4 (Source-to-Target Abstention Threshold Transfer & Conformal Prediction)
* **Hypothesis**: An abstention threshold $\tau_{\text{source}}$ selected on source validation data to bound selective error at $r^* \in \{2\%, 5\%, 10\%\}$ violates its risk constraint on unseen target hospitals when uncalibrated, whereas slide-disjoint recalibration ($k=100$) and Split Conformal Prediction reduce threshold-transfer risk violations.
