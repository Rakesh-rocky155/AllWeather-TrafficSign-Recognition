import os, numpy as np, torch, torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
import albumentations as A
from albumentations.pytorch import ToTensorV2
from collections import defaultdict
from tqdm import tqdm

# =======================
# CONFIG
# =======================
train_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\traffic_dataset\final_training_balanced"
test_dir  = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\traffic_dataset\final_test_combined_flat"

model_path = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\gtsrb_resnet18_augmented_(1).pth"
checkpoint_path = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\resnet18_checkpoint_(1).pth"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"⚡ Using device: {device}")

# =======================
# TRANSFORMS
# =======================
train_transform = A.Compose([
    A.Resize(64, 64),
    A.RandomBrightnessContrast(p=0.3),
    A.Rotate(limit=10, p=0.3),
    A.HorizontalFlip(p=0.3),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])

test_transform = A.Compose([
    A.Resize(64, 64),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])

# =======================
# DATASETS & BALANCED TEST SPLIT
# =======================
train_dataset = ImageFolder(train_dir, transform=lambda img: train_transform(image=np.array(img))["image"])
test_dataset  = ImageFolder(test_dir, transform=lambda img: test_transform(image=np.array(img))["image"])

# Count per-class samples before balancing
class_counts = defaultdict(int)
for _, label in test_dataset:
    class_counts[label] += 1
print("\n📊 Test set distribution BEFORE balancing:")
for cls, count in sorted(class_counts.items()):
    print(f"Class {cls}: {count} samples")

# Balance test set
class_to_indices = defaultdict(list)
for idx, (_, label) in enumerate(test_dataset):
    class_to_indices[label].append(idx)

min_size = min(len(idxs) for idxs in class_to_indices.values())
print(f"\n⚖️ Balancing test set: {min_size} samples per class")

balanced_indices = []
for label, idxs in class_to_indices.items():
    chosen = np.random.choice(idxs, min_size, replace=False)
    balanced_indices.extend(chosen)

balanced_test_dataset = Subset(test_dataset, balanced_indices)

# Count per-class samples after balancing
balanced_class_counts = defaultdict(int)
for _, label in balanced_test_dataset:
    balanced_class_counts[label] += 1

print("\n📊 Test set distribution AFTER balancing:")
for cls, count in sorted(balanced_class_counts.items()):
    print(f"Class {cls}: {count} samples")

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader  = DataLoader(balanced_test_dataset, batch_size=32, shuffle=False)

print(f"\n📊 Train samples: {len(train_dataset)}, Balanced Test samples: {len(balanced_test_dataset)}")

# =======================
# MODEL
# =======================
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 43)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# =======================
# RESUME CHECKPOINT
# =======================
start_epoch, best_acc = 0, 0.0
if os.path.exists(checkpoint_path):
    print(f"🔄 Resuming from checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    start_epoch = checkpoint["epoch"] + 1
    best_acc = checkpoint["best_acc"]
    print(f"Resumed at epoch {start_epoch}, Best Val Acc: {best_acc:.2f}%")

# =======================
# TRAINING LOOP
# =======================
num_epochs = 15
for epoch in range(start_epoch, num_epochs):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    scheduler.step()
    train_acc = 100 * correct / total

    # Validation
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    val_acc = 100 * correct / total

    print(f"\nEpoch [{epoch+1}/{num_epochs}], "
          f"Loss: {running_loss/len(train_loader):.4f}, "
          f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")

    # Save best model
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), model_path)
        print(f"✅ Best model updated at epoch {epoch+1} with Val Acc: {val_acc:.2f}%")

    # Save checkpoint (always, even if not best)
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "best_acc": best_acc
    }, checkpoint_path)

print(f"\n🎯 Training Finished! Best Val Accuracy: {best_acc:.2f}%")
print(f"📂 Best model saved at: {model_path}")
