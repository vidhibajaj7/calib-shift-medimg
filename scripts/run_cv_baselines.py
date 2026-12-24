from pathlib import Path
import numpy as np
import torch
from torchvision import transforms
from tqdm import tqdm
import wilds

from calibshift.training.train import get_resnet18_model, get_slide_disjoint_train_val_indices
from calibshift.evaluation.metrics import compute_all_metrics


def rgb_to_lab_approx(img_np: np.ndarray) -> np.ndarray:
    """Fast vectorized RGB [0,1] to approximate CIE-LAB conversion for Reinhard stain normalization."""
    rgb = np.clip(img_np, 1e-6, 1.0)
    # Ruderman et al. (1998) log-LMS opponent color space used in Reinhard stain transfer
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    l = 0.3811 * r + 0.5783 * g + 0.0402 * b
    m = 0.1967 * r + 0.7244 * g + 0.0782 * b
    s = 0.0241 * r + 0.1288 * g + 0.8444 * b
    L = np.log10(np.clip(l, 1e-6, None))
    M = np.log10(np.clip(m, 1e-6, None))
    S = np.log10(np.clip(s, 1e-6, None))

    l_chan = (L + M + S) / np.sqrt(3.0)
    alpha = (L + M - 2.0 * S) / np.sqrt(6.0)
    beta = (L - M) / np.sqrt(2.0)
    return np.stack([l_chan, alpha, beta], axis=-1)


def lab_to_rgb_approx(lab: np.ndarray) -> np.ndarray:
    l_chan, alpha, beta = lab[..., 0], lab[..., 1], lab[..., 2]
    L = l_chan / np.sqrt(3.0) + alpha / np.sqrt(6.0) + beta / np.sqrt(2.0)
    M = l_chan / np.sqrt(3.0) + alpha / np.sqrt(6.0) - beta / np.sqrt(2.0)
    S = l_chan / np.sqrt(3.0) - 2.0 * alpha / np.sqrt(6.0)

    l, m, s = 10.0 ** L, 10.0 ** M, 10.0 ** S
    r = 4.4679 * l - 3.5873 * m + 0.1193 * s
    g = -1.2186 * l + 2.3809 * m - 0.1624 * s
    b = 0.0497 * l - 0.2439 * m + 1.2045 * s
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def extract_classical_color_texture_features(img_np: np.ndarray) -> np.ndarray:
    """
    Extracts a 27-dim classical CV feature vector per histopathology patch:
    - RGB & opponent LAB channel means, stds, and 25th/75th quantiles (24 features)
    - Spatial gradient magnitude mean, std, and Laplacian variance (3 texture features)
    """
    lab = rgb_to_lab_approx(img_np)
    feats = []
    for space in (img_np, lab):
        feats.append(np.mean(space, axis=(0, 1)))
        feats.append(np.std(space, axis=(0, 1)))
        feats.append(np.percentile(space, 25, axis=(0, 1)))
        feats.append(np.percentile(space, 75, axis=(0, 1)))

    gray = np.mean(img_np, axis=-1)
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    lap = gray[1:-1, 1:-1] - 0.25 * (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:])
    tex = np.array([np.mean(np.abs(gx)), np.mean(np.abs(gy)), np.var(lap)])
    feats.append(tex)
    return np.concatenate(feats, axis=0)


def fit_logistic_regression_torch(X: np.ndarray, y: np.ndarray, lr: float = 0.05, steps: int = 300):
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-6
    Xn = torch.from_numpy((X - mean) / std).float()
    yt = torch.from_numpy(y).long()

    linear = torch.nn.Linear(X.shape[1], 2)
    opt = torch.optim.Adam(linear.parameters(), lr=lr, weight_decay=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(linear(Xn), yt)
        loss.backward()
        opt.step()
    return linear, mean, std


@torch.no_grad()
def predict_logistic_torch(linear, mean, std, X: np.ndarray) -> np.ndarray:
    Xn = torch.from_numpy((X - mean) / std).float()
    logits = linear(Xn)
    return torch.softmax(logits, dim=-1).numpy()


def main():
    print("=" * 78)
    print("  CV BASELINES: CLASSICAL COLOR/TEXTURE & REINHARD STAIN NORMALIZATION")
    print("=" * 78)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = wilds.get_dataset(dataset="camelyon17", root_dir="data/raw", download=False)
    rng = np.random.default_rng(42)

    train_idx, id_disjoint_idx = get_slide_disjoint_train_val_indices(dataset, n_per_hospital=15000, seed=42)
    ood_mask = dataset.split_array == dataset.split_dict["test"]
    ood_indices = np.where(ood_mask)[0]

    # Sample 3,000 train, 2,000 ID slide-disjoint, and 3,000 OOD patches for fast CV evaluation
    tr_sample = rng.choice(train_idx, size=min(3000, len(train_idx)), replace=False)
    id_sample = rng.choice(id_disjoint_idx, size=min(2000, len(id_disjoint_idx)), replace=False)
    ood_sample = rng.choice(ood_indices, size=min(3000, len(ood_indices)), replace=False)

    X_tr, y_tr, lab_means, lab_stds = [], [], [], []
    for idx in tqdm(tr_sample, desc="Extracting Source Train Color/Texture & Stain Stats"):
        img, y, _ = dataset[int(idx)]
        img_np = np.asarray(img, dtype=np.float32) / 255.0
        X_tr.append(extract_classical_color_texture_features(img_np))
        y_tr.append(int(y))
        lab = rgb_to_lab_approx(img_np)
        lab_means.append(lab.mean(axis=(0, 1)))
        lab_stds.append(lab.std(axis=(0, 1)))

    src_lab_mean = np.mean(lab_means, axis=0)
    src_lab_std = np.mean(lab_stds, axis=0)

    X_id, y_id = [], []
    for idx in tqdm(id_sample, desc="Extracting ID Slide-Disjoint Features"):
        img, y, _ = dataset[int(idx)]
        img_np = np.asarray(img, dtype=np.float32) / 255.0
        X_id.append(extract_classical_color_texture_features(img_np))
        y_id.append(int(y))

    # Load ResNet-18 seed 42 checkpoint for stain normalization evaluation
    model = get_resnet18_model(num_classes=2, pretrained=False).to(device)
    model.load_state_dict(torch.load("outputs/checkpoints/resnet18_seed42.pt", map_location=device))
    model.eval()
    norm_tf = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    X_ood, y_ood = [], []
    raw_tensors, stain_norm_tensors = [], []
    for idx in tqdm(ood_sample, desc="Evaluating OOD Patches (Raw vs. Reinhard Stain Normalized)"):
        img, y, _ = dataset[int(idx)]
        img_np = np.asarray(img, dtype=np.float32) / 255.0
        X_ood.append(extract_classical_color_texture_features(img_np))
        y_ood.append(int(y))

        # Reinhard transfer: align target patch LAB mean/std to source hospital reference
        lab = rgb_to_lab_approx(img_np)
        p_mean = lab.mean(axis=(0, 1), keepdims=True)
        p_std = lab.std(axis=(0, 1), keepdims=True) + 1e-6
        lab_norm = (lab - p_mean) / p_std * src_lab_std.reshape(1, 1, 3) + src_lab_mean.reshape(1, 1, 3)
        rgb_norm = lab_to_rgb_approx(lab_norm)

        t_raw = norm_tf(torch.from_numpy(img_np.transpose(2, 0, 1)).float())
        t_stain = norm_tf(torch.from_numpy(rgb_norm.transpose(2, 0, 1)).float())
        raw_tensors.append(t_raw)
        stain_norm_tensors.append(t_stain)

    X_tr, y_tr = np.array(X_tr), np.array(y_tr)
    X_id, y_id = np.array(X_id), np.array(y_id)
    X_ood, y_ood = np.array(X_ood), np.array(y_ood)

    clf, mean, std = fit_logistic_regression_torch(X_tr, y_tr)
    probs_classical_id = predict_logistic_torch(clf, mean, std, X_id)
    probs_classical_ood = predict_logistic_torch(clf, mean, std, X_ood)

    @torch.no_grad()
    def run_batched(tensor_list):
        out = []
        for i in range(0, len(tensor_list), 128):
            batch = torch.stack(tensor_list[i : i + 128]).to(device)
            out.append(torch.softmax(model(batch), dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0)

    probs_resnet_raw_ood = run_batched(raw_tensors)
    probs_resnet_stain_ood = run_batched(stain_norm_tensors)

    m_class_id = compute_all_metrics(probs_classical_id, y_id)
    m_class_ood = compute_all_metrics(probs_classical_ood, y_ood)
    m_res_raw = compute_all_metrics(probs_resnet_raw_ood, y_ood)
    m_res_stain = compute_all_metrics(probs_resnet_stain_ood, y_ood)

    md_section = [
        "\n## Table 7: Computer Vision Baselines — Classical Color/Texture vs. Reinhard Stain Normalization\n",
        "| Method / Pipeline | Split | Acc (%) | ECE (15-bin) | Brier | NLL | AURC |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| **Classical Color + Texture (LAB/RGB + Gradient LogReg)** | ID (Slide-Disjoint) | {m_class_id['acc']*100:.2f}% | {m_class_id['ece_15']:.4f} | {m_class_id['brier']:.4f} | {m_class_id['nll']:.4f} | {m_class_id['aurc']:.4f} |",
        f"| **Classical Color + Texture (LAB/RGB + Gradient LogReg)** | OOD Test (Hospital 4) | {m_class_ood['acc']*100:.2f}% | {m_class_ood['ece_15']:.4f} | {m_class_ood['brier']:.4f} | {m_class_ood['nll']:.4f} | {m_class_ood['aurc']:.4f} |",
        f"| **ResNet-18 (Unnormalized Raw H&E Patches)** | OOD Test (Hospital 4) | {m_res_raw['acc']*100:.2f}% | {m_res_raw['ece_15']:.4f} | {m_res_raw['brier']:.4f} | {m_res_raw['nll']:.4f} | {m_res_raw['aurc']:.4f} |",
        f"| **ResNet-18 + Reinhard LAB Stain Normalization** | OOD Test (Hospital 4) | **{m_res_stain['acc']*100:.2f}%** | **{m_res_stain['ece_15']:.4f}** | **{m_res_stain['brier']:.4f}** | **{m_res_stain['nll']:.4f}** | **{m_res_stain['aurc']:.4f}** |",
    ]

    tables_path = Path("results/tables.md")
    if tables_path.exists():
        with open(tables_path, "a", encoding="utf-8") as f:
            f.write("\n" + "\n".join(md_section) + "\n")
    print("\n".join(md_section))
    print(f"\n[OK] Appended Table 7 to {tables_path}")


if __name__ == "__main__":
    main()
