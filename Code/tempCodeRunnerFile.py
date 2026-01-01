import os, numpy as np, torch, torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import ImageFolder
import pandas as pd
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

# =======================
# CSV Dataset
# =======================
class CSVDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        self.data = pd.read_csv(csv_file, sep=',')
        self.root_dir = root_dir
        self.transform = transform
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.root_dir, os.path.basename(row['Path']))
        image = np.array(Image.open(img_path).convert("RGB"))
        if self.transform: image = self.transform(image=image)["image"]
        return image, int(row['ClassId'])

# =======================
# CONFIG
# =======================
train_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\traffic_dataset\final_training_balanced"
test_dir  = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\traffic_dataset\final_test_combined_flat"
test_csv  = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\traffic_dataset\final_test_augmented_full.csv"

model_path = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\traffic_sign_efficientnet_best.pth"
checkpoint_path = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\checkpoint.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"⚡ Using device: {device}")

# =======================
# TRANSFORMS
# =======================
train_transform = A.Compose([
    A.Resize(128, 128),
    A.RandomBrightnessContrast(p=0.3),
    A.Rotate(limit=10, p=0.3),
    A.HorizontalFlip(p=0.3),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])
test_transform = A.Compose([
    A.Resize(128, 128),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])

# =======================
# DATASETS
# =======================
train_dataset = ImageFolder(train_dir, transform=lambda img: train_transform(image=np.array(img))["image"])
test_dataset  = CSVDataset(test_csv, test_dir, transform=test_transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f"📊 Training samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")

# =======================
# MODEL
# =======================
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 43)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# =======================
# CHECKPOINT LOADING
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
    print(f"Resumed at epoch {start_epoch}, Best Acc: {best_acc:.2f}%")

# =======================
# TRAINING
# =======================
num_epochs = 25
for epoch in range(start_epoch, num_epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    scheduler.step()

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
    acc = 100 * correct / total
    print(f"Epoch [{epoch+1}/{num_epochs}], "
          f"Loss: {running_loss/len(train_loader):.4f}, Val Acc: {acc:.2f}%")

    # Save best model
    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), model_path)
        print(f"✅ Best model updated at epoch {epoch+1} with Acc: {acc:.2f}%")

    # Save checkpoint after every epoch
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "best_acc": best_acc
    }, checkpoint_path)

print(f"\n🎯 Training Finished! Best Accuracy: {best_acc:.2f}%")
print(f"📂 Best model saved at: {model_path}")
