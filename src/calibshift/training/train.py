import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms, models
from tqdm import tqdm
import wilds


def get_resnet18_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Builds ResNet-18 with a 2-class linear head, compatible with all torchvision versions."""
    try:
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
    except AttributeError:
        # Fallback for older torchvision versions
        model = models.resnet18(pretrained=pretrained)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_slide_disjoint_train_val_indices(dataset, n_per_hospital: int = 15000, seed: int = 42):
    """
    Constructs a SLIDE-DISJOINT In-Domain Train and In-Domain Val split from the training hospitals,
    preventing patch-level leakage across the same whole-slide image.
    """
    rng = np.random.default_rng(seed)
    split_mask = dataset.split_array == dataset.split_dict["train"]
    train_indices = np.where(split_mask)[0]

    hospitals = dataset.metadata_array[train_indices, 0].numpy()
    slides = dataset.metadata_array[train_indices, 1].numpy()
    labels = dataset.y_array[train_indices].numpy()

    sub_train_idx = []
    sub_id_slides_val_idx = []

    for h in np.unique(hospitals):
        h_mask = hospitals == h
        h_slides = np.unique(slides[h_mask])
        rng.shuffle(h_slides)

        # Hold out 2 whole slides per hospital strictly for slide-disjoint ID validation
        val_slides = set(h_slides[:2])
        tr_slides = set(h_slides[2:])

        tr_mask = h_mask & np.isin(slides, list(tr_slides))
        val_mask = h_mask & np.isin(slides, list(val_slides))

        # Balanced subsample on train slides
        tr_pos = train_indices[tr_mask & (labels == 1)]
        tr_neg = train_indices[tr_mask & (labels == 0)]
        n_half = min(n_per_hospital // 2, len(tr_pos), len(tr_neg))

        sub_train_idx.extend(rng.choice(tr_pos, size=n_half, replace=False))
        sub_train_idx.extend(rng.choice(tr_neg, size=n_half, replace=False))

        # Keep patches from held-out ID slides (up to 5,000 per hospital for fast caching)
        val_candidates = train_indices[val_mask]
        if len(val_candidates) > 5000:
            val_candidates = rng.choice(val_candidates, size=5000, replace=False)
        sub_id_slides_val_idx.extend(val_candidates)

    return np.array(sub_train_idx), np.array(sub_id_slides_val_idx)


# DEFINED AT MODULE LEVEL FOR WINDOWS PICKLE COMPATIBILITY
class TransformDataset(torch.utils.data.Dataset):
    def __init__(self, sub, transform):
        self.sub = sub
        self.transform = transform

    def __len__(self):
        return len(self.sub)

    def __getitem__(self, i):
        img, y, meta = self.sub[i]
        return self.transform(img), y, meta


@torch.no_grad()
def extract_and_save_logits(model, loader, device, out_path: Path):
    model.eval()
    all_logits, all_labels, all_hospitals, all_slides = [], [], [], []

    for x, y, meta in tqdm(loader, desc=f"Caching {out_path.name}", leave=False):
        x = x.to(device)
        logits = model(x)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(y.numpy())
        all_hospitals.append(meta[:, 0].numpy())
        all_slides.append(meta[:, 1].numpy())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        logits=np.concatenate(all_logits, axis=0),
        labels=np.concatenate(all_labels, axis=0),
        hospitals=np.concatenate(all_hospitals, axis=0),
        slides=np.concatenate(all_slides, axis=0),
    )


def train_one_seed(seed: int, epochs: int, batch_size: int, data_dir: str):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*65}\n  TRAINING SEED {seed} | Epochs: {epochs} | Device: {device}\n{'='*65}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = wilds.get_dataset(dataset="camelyon17", root_dir=data_dir, download=False)
    train_idx, id_disjoint_idx = get_slide_disjoint_train_val_indices(dataset, n_per_hospital=15000, seed=seed)

    full_subset_train = Subset(dataset, train_idx)
    id_disjoint_subset = Subset(dataset, id_disjoint_idx)

    train_loader = DataLoader(TransformDataset(full_subset_train, transform), batch_size=batch_size, shuffle=True, num_workers=2)
    id_disjoint_loader = DataLoader(TransformDataset(id_disjoint_subset, transform), batch_size=batch_size, shuffle=False, num_workers=2)

    id_val_data = dataset.get_subset("id_val", transform=transform)
    ood_val_data = dataset.get_subset("val", transform=transform)
    ood_test_data = dataset.get_subset("test", transform=transform)

    id_val_loader = DataLoader(id_val_data, batch_size=batch_size, shuffle=False, num_workers=2)
    ood_val_loader = DataLoader(ood_val_data, batch_size=batch_size, shuffle=False, num_workers=2)
    ood_test_loader = DataLoader(ood_test_data, batch_size=batch_size, shuffle=False, num_workers=2)

    model = get_resnet18_model(num_classes=2, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Seed {seed} | Epoch {epoch}/{epochs}")
        for x, y, _ in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += x.size(0)
            pbar.set_postfix(loss=f"{running_loss/total:.4f}", acc=f"{correct/total:.4f}")
        scheduler.step()

    ckpt_dir = Path("outputs/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt_dir / f"resnet18_seed{seed}.pt")

    logits_dir = Path("outputs/logits")
    extract_and_save_logits(model, id_val_loader, device, logits_dir / f"id_val_logits_seed{seed}.npz")
    extract_and_save_logits(model, id_disjoint_loader, device, logits_dir / f"id_slide_disjoint_logits_seed{seed}.npz")
    extract_and_save_logits(model, ood_val_loader, device, logits_dir / f"ood_val_logits_seed{seed}.npz")
    extract_and_save_logits(model, ood_test_loader, device, logits_dir / f"ood_test_logits_seed{seed}.npz")
    print(f"[OK] Seed {seed} checkpoint and all 4 split logits cached successfully.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", type=str, default="data/raw")
    args = parser.parse_args()

    for s in args.seeds:
        train_one_seed(s, args.epochs, args.batch_size, args.data_dir)


if __name__ == "__main__":
    main()
