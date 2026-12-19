import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Set clean professional styling
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 13})

# Load the cached JSON data
json_path = Path("outputs/metrics/k_shot_recalibration_seed42.json")
with open(json_path, "r") as f:
    data = json.load(f)

# Extract baselines
baselines = data["baselines"]
ece_uncal = baselines["uncalibrated_ece"]
ece_id_transfer = baselines["id_transfer_ece"]
ece_oracle = baselines["oracle_ece"]

# Extract budgets and results
budgets = []
mean_eces = []
std_eces = []

for k_str, metrics in data["budgets"].items():
    budgets.append(int(k_str))
    mean_eces.append(metrics["mean_ece"])
    std_eces.append(metrics["std_ece"])

budgets = np.array(budgets)
mean_eces = np.array(mean_eces)
std_eces = np.array(std_eces)

# Create the plot
plt.figure(figsize=(8.5, 5), dpi=300)

# Plot reference lines
plt.axhline(y=ece_uncal, color='#d62728', linestyle='--', linewidth=1.5, label=f'Uncalibrated OOD (ECE: {ece_uncal:.4f})')
plt.axhline(y=ece_id_transfer, color='#ff7f0e', linestyle='-.', linewidth=1.5, label=f'ID-Transferred (ECE: {ece_id_transfer:.4f})')
plt.axhline(y=ece_oracle, color='#2ca02c', linestyle=':', linewidth=1.5, label=f'OOD Oracle Upper Bound (ECE: {ece_oracle:.4f})')

# Plot few-shot calibration curve with standard deviation shading
plt.plot(budgets, mean_eces, marker='o', color='#1f77b4', linewidth=2, label='k-Shot Target Recalibration (Mean ECE)')
plt.fill_between(budgets, mean_eces - std_eces, mean_eces + std_eces, color='#1f77b4', alpha=0.15, label='Standard Deviation (25 Trials)')

# Format axis
plt.xscale('log')
plt.xticks(budgets, labels=[str(b) for b in budgets])
plt.xlabel('Number of Target Hospital Labels ($k$ in Log Scale)')
plt.ylabel('Out-of-Domain Expected Calibration Error (OOD ECE)')
plt.title('H3: Few-Shot Target Recalibration Efficiency Curve (Camelyon17)')
plt.legend(frameon=True, facecolor='white', framealpha=0.9, loc='upper right')
plt.ylim(0, 0.11)
plt.tight_layout()

# Save the figure
output_dir = Path("outputs/plots")
output_dir.mkdir(parents=True, exist_ok=True)
plot_path = output_dir / "k_shot_efficiency_curve.png"
plt.savefig(plot_path)
print(f"Saved publication-quality figure to: {plot_path}")
