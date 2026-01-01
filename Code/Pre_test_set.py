import os
import shutil
import random
import pandas as pd
import cv2
import numpy as np

# === CONFIG ===
test_images_dir = r"C:\Users\DELL\OneDrive\Desktop\Trafic_dataset"  # parent folder (contains "Test")
labels_csv = r"C:\Users\DELL\OneDrive\Desktop\Trafic_dataset\Test.csv"
subset_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\final_test_subset"
images_per_class = 70  # ~70 per class → ~3010 total
random.seed(42)  # reproducibility

# Thresholds for filtering
BLUR_THRESHOLD = 100.0     # higher → stricter blur filtering
BRIGHTNESS_THRESHOLD = 50  # higher → stricter dark image filtering

# Load CSV
df = pd.read_csv(labels_csv)

os.makedirs(subset_dir, exist_ok=True)
total_selected = 0

def is_clear_daytime(img_path):
    """Return True if image is sharp and bright enough (clear, daytime)."""
    img = cv2.imread(img_path)
    if img is None:
        return False

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Blur check (variance of Laplacian)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Brightness check (mean intensity)
    brightness = np.mean(gray)

    return (blur_score > BLUR_THRESHOLD) and (brightness > BRIGHTNESS_THRESHOLD)

for class_id in sorted(df['ClassId'].unique()):
    # Use Path column instead of Filename
    class_files = df[df['ClassId'] == class_id]['Path'].tolist()
    class_files = [f for f in class_files if is_clear_daytime(os.path.join(test_images_dir, f))]

    if len(class_files) == 0:
        print(f"[⚠] No clean images found for class {class_id:05d}, skipping.")
        continue

    # Random sample per class
    selected = random.sample(class_files, min(images_per_class, len(class_files)))

    class_out = os.path.join(subset_dir, f"{class_id:05d}")
    os.makedirs(class_out, exist_ok=True)

    for f in selected:
        src = os.path.join(test_images_dir, f)  # Path already has Test/000xx.png
        dst = os.path.join(class_out, os.path.basename(f))
        shutil.copy(src, dst)

    total_selected += len(selected)
    print(f"[✅] Class {class_id:05d}: {len(selected)} clean images copied.")

print(f"\n🎯 Final clean/clear/daytime test subset created: {total_selected} images at {subset_dir}")
