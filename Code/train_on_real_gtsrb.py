import os, numpy as np, torch, torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import ImageFolder
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

# =======================
# CONFIG
# =======================
data_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\balanced_gtsrb"  # full dataset (9030)
model_path = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\gtsrb_resnet18.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"⚡ Using device: {device}")

# =======================
# TRANSFORMS
# =======================
train_transform = A.Compose([
    A.Resize(64, 64),
    A.RandomBrightnessContrast(p=0.3),
    A.Rotate(limit=10, p=0.3),
    A.HorizontalFlip(p=0.2),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])
test_transform = A.Compose([
    A.Resize(64, 64),
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2()
])

def alb_transform_train(img):
    return train_transform(image=np.array(img))["image"]

def alb_transform_test(img):
    return test_transform(image=np.array(img))["image"]

# =======================
# DATASETS & SPLIT
# =======================
full_dataset = ImageFolder(data_dir, transform=alb_transform_train)
num_train = int(0.8 * len(full_dataset))   # 80% train
num_test = len(full_dataset) - num_train   # 20% test
train_dataset, test_dataset = random_split(full_dataset, [num_train, num_test])

# apply test transform separately
test_dataset.dataset.transform = alb_transform_test

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False)

print(f"📊 Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")

# =======================
# MODEL
# =======================
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, 43)  # 43 traffic sign classes
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# =======================
# TRAINING
# =======================
num_epochs = 10
best_acc = 0.0

for epoch in range(num_epochs):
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
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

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

    print(f"Epoch [{epoch+1}/{num_epochs}], "
          f"Loss: {running_loss/len(train_loader):.4f}, "
          f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), model_path)
        print(f"✅ Best model saved at epoch {epoch+1} with Val Acc: {val_acc:.2f}%")

print(f"\n🎯 Training Finished! Best Val Accuracy: {best_acc:.2f}%")
print(f"📂 Best model saved at: {model_path}")


