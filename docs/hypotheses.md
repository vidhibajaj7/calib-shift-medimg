# Research Hypotheses & Experimental Contract

## Core Research Question
When medical image classifiers encounter distribution shift across clinical sites or devices, does confidence-based abstention fail gracefully, and what is the minimum target-label budget required to restore reliable calibration?

## Hypotheses
* **H1 (Calibration Degradation):** Expected Calibration Error (ECE) and Negative Log-Likelihood (NLL) will degrade sharply when moving from in-distribution validation (Hospitals 0, 3, 4) to out-of-distribution hospital test sites (Hospital 2).
* **H2 (Post-hoc Scaling Vulnerability):** Temperature scaling calibrated strictly on source validation ($ID_{val}$) will fail to maintain calibrated probabilities under unseen hospital staining/scanner variation.
* **H3 (Ensemble vs. Single Model Abstention):** Deep Ensembles ($M=5$) will achieve higher Area Under Risk-Coverage (AURC) and lower selective risk compared to Maximum Softmax Probability (MSP) of a single model under target hospital shift.
* **H4 (Target-Label Budget):** Post-hoc target recalibration will exhibit diminishing returns, recovering over 80% of optimal target calibration error with $k \le 100$ labeled target samples.
