import os
import shutil
import random
from PIL import Image

# === CONFIG ===
dataset_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\processed_gtsrb"
balanced_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\balanced_gtsrb"

os.makedirs(balanced_dir, exist_ok=True)

def is_good_image(path):
    """Check if image is valid and not corrupted."""
    try:
        with Image.open(path) as img:
            img.verify()  # check integrity
        return True
    except:
        return False

# Step 1: Count images per class
class_counts = {}
for cls in os.listdir(dataset_dir):
    class_path = os.path.join(dataset_dir, cls)
    if not os.path.isdir(class_path):
        continue
    images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    class_counts[cls] = len(images)

print("Class counts:", class_counts)

# Step 2: Find minimum count
min_count = min(class_counts.values())
print(f"➡ Balancing all classes to {min_count} images each")

# Step 3: Process each class
for cls in os.listdir(dataset_dir):
    class_path = os.path.join(dataset_dir, cls)
    if not os.path.isdir(class_path):
        continue

    target_path = os.path.join(balanced_dir, cls)
    os.makedirs(target_path, exist_ok=True)

    images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    # Filter good images
    images = [f for f in images if is_good_image(os.path.join(class_path, f))]

    # Randomly pick min_count
    selected = random.sample(images, min_count)

    for f in selected:
        src = os.path.join(class_path, f)
        dst = os.path.join(target_path, f)
        shutil.copy(src, dst)

    print(f"[{cls}] {len(selected)} images copied to balanced dataset")

print("\n🎯 Balanced dataset created at:", balanced_dir)
