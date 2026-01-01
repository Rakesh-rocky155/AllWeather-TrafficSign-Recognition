import os, numpy as np, torch, torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# =======================
# CONFIG
# =======================
train_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\normalized_gtsrb"
test_dir  = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\traffic_dataset\final_test_combined_flat"

model_path_best = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\gtsrb_resnet18_augmented_bestest.pth"
checkpoint_path_last = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\resnet18_checkpoint_latest.pth"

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
# DATASETS & SPLIT
# =======================
full_train_dataset = ImageFolder(train_dir, transform=lambda img: train_transform(image=np.array(img))["image"])
test_dataset       = ImageFolder(test_dir, transform=lambda img: test_transform(image=np.array(img))["image"])

# Split into train (80%) and validation (20%)
train_size = int(0.8 * len(full_train_dataset))
val_size   = len(full_train_dataset) - train_size
train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])

# Dataloaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f"📊 Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}, Test samples: {len(test_dataset)}")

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
# TRAINING LOOP (fresh start)
# =======================
num_epochs = 15
best_val_acc = 0.0

for epoch in range(num_epochs):
    # ---- Training ----
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in train_loader:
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

    # ---- Validation ----
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    val_acc = 100 * correct / total

    print(f"Epoch [{epoch+1}/{num_epochs}], "
          f"Loss: {running_loss/len(train_loader):.4f}, "
          f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), model_path_best)
        print(f"✅ Best model updated at epoch {epoch+1} with Val Acc: {val_acc:.2f}%")

    # Save last checkpoint
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "best_acc": best_val_acc
    }, checkpoint_path_last)

print(f"\n🎯 Training Finished! Best Val Accuracy: {best_val_acc:.2f}%")
print(f"📂 Best model saved at: {model_path_best}")
print(f"📂 Last checkpoint saved at: {checkpoint_path_last}")

# =======================
# FINAL TEST EVALUATION
# =======================
print("\n🔎 Evaluating on external test set...")
best_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
best_model.fc = nn.Linear(best_model.fc.in_features, 43)
best_model.load_state_dict(torch.load(model_path_best, map_location=device))
best_model = best_model.to(device)
best_model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = best_model(images)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Overall accuracy
test_acc = 100 * np.mean(np.array(all_preds) == np.array(all_labels))
print(f"✅ Final Test Accuracy: {test_acc:.2f}%")

# =======================
# SAVE RESULTS
# =======================
os.makedirs("results", exist_ok=True)

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(14, 12))
sns.heatmap(cm, annot=False, cmap="Blues", xticklabels=list(range(43)), yticklabels=list(range(43)))
plt.title("Confusion Matrix - Test Set")
plt.xlabel("Predicted")
plt.ylabel("True")
cm_path = os.path.join("results", "confusion_matrix.png")
plt.savefig(cm_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"📂 Confusion Matrix saved at: {cm_path}")

# Classification Report
report = classification_report(all_labels, all_preds, digits=2)
report_path = os.path.join("results", "classification_report.txt")
with open(report_path, "w") as f:
    f.write(f"Final Test Accuracy: {test_acc:.2f}%\n\n")
    f.write(report)
print(f"📂 Classification Report saved at: {report_path}")

print("\n📊 Classification Report Preview:")
print(report)
