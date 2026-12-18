import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

# Ensure path compatibility
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from calibshift.data.camelyon import Camelyon17Pipeline
from calibshift.models.backbones import PretrainedResNet18

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    for x, y, _ in progress_bar:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * x.size(0)
        _, preds = torch.max(logits, 1)
        correct += (preds == y).sum().item()
        total += y.size(0)
        
        progress_bar.set_postfix(loss=loss.item(), acc=correct/total)
        
    return running_loss / total, correct / total

def extract_and_cache_logits(model, dataloader, device, output_path):
    model.eval()
    all_logits = []
    all_labels = []
    all_hospitals = []
    all_slides = []
    
    print(f"Caching logits to {output_path}...")
    with torch.no_grad():
        for x, y, metadata in tqdm(dataloader, desc="Extracting Logits"):
            x = x.to(device)
            logits = model(x)
            
            all_logits.append(logits.cpu().numpy())
            all_labels.append(y.numpy())
            all_hospitals.append(metadata[:, 0].numpy()) # Hospital ID
            all_slides.append(metadata[:, 1].numpy())    # Slide ID
            
    np.savez_compressed(
        output_path,
        logits=np.concatenate(all_logits, axis=0),
        labels=np.concatenate(all_labels, axis=0),
        hospitals=np.concatenate(all_hospitals, axis=0),
        slides=np.concatenate(all_slides, axis=0)
    )

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load the dataset pipeline
    pipeline = Camelyon17Pipeline(subsample_train_size=45000, seed=42)
    
    # 2. Get the subsets
    train_dataset = pipeline.get_subset("train")
    id_val_dataset = pipeline.get_subset("id_val") # In-distribution validation
    ood_test_dataset = pipeline.get_subset("test")  # Out-of-distribution test
    
    # 3. Create DataLoaders (reduce batch_size to 32/64 if GPU runs out of memory)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    id_val_loader = DataLoader(id_val_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    ood_test_loader = DataLoader(ood_test_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    
    # 4. Initialize model, optimizer, loss
    model = PretrainedResNet18().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    
    # 5. Train baseline for 1 epoch (You can increase this to 5 epochs for the final paper)
    print("\n--- Starting Pilot Baseline Training (1 Epoch) ---")
    epoch_loss, epoch_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    print(f"Epoch 1 Finished | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")
    
    # 6. Save model checkpoint
    os.makedirs("outputs/checkpoints", exist_ok=True)
    checkpoint_path = "outputs/checkpoints/resnet18_baseline_seed42.pt"
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Saved model checkpoint to {checkpoint_path}")
    
    # 7. Extract and Cache Logits
    os.makedirs("outputs/logits", exist_ok=True)
    
    # Cache In-Distribution Val Logits (used to fit temperature scaling)
    extract_and_cache_logits(model, id_val_loader, device, "outputs/logits/id_val_logits_seed42.npz")
    
    # Cache Out-of-Distribution Test Logits (used to evaluate calibration error under shift)
    extract_and_cache_logits(model, ood_test_loader, device, "outputs/logits/ood_test_logits_seed42.npz")
    
    print("\n Training and logit-caching pilot completed successfully!")

if __name__ == "__main__":
    main()
