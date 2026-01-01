import cv2
import numpy as np
import os
import random
from pathlib import Path

# Paths
input_root = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\processed_gtsrb"
output_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\rain_augmented"

os.makedirs(output_dir, exist_ok=True)

# Function to add rain effect
def add_rain(image, intensity=100, slant=10, drop_length=20, drop_width=1, color=(200, 200, 200)):
    img = image.copy()
    h, w, _ = img.shape
    rain_layer = np.zeros((h, w, 3), dtype=np.uint8)

    # Generate rain streaks
    for _ in range(intensity):
        x = np.random.randint(0, w)
        y = np.random.randint(0, h)
        cv2.line(rain_layer, (x, y), (x + slant, y + drop_length), color, drop_width)

    # Motion blur
    rain_layer = cv2.blur(rain_layer, (3, 3))

    # Blend with original image
    blended = cv2.addWeighted(img, 1, rain_layer, 0.5, 0)
    return blended

# Gather all images from subfolders
all_images = list(Path(input_root).rglob("*.*"))
image_files = [str(img) for img in all_images if img.suffix.lower() in [".jpg", ".jpeg", ".png"]]

# Pick 250 random images
random.shuffle(image_files)
selected_images = image_files[:250]

# Process each selected image
for idx, img_path in enumerate(selected_images, start=1):
    img = cv2.imread(img_path)
    if img is None:
        continue

    # Resize to 256x256 for CycleGAN
    img = cv2.resize(img, (256, 256))

    # Light rain
    light_rain = add_rain(img, intensity=80, slant=5, drop_length=15, drop_width=1)
    cv2.imwrite(os.path.join(output_dir, f"rain_{idx:04d}_light.jpg"), light_rain)

    # Medium rain
    medium_rain = add_rain(img, intensity=120, slant=8, drop_length=20, drop_width=1)
    cv2.imwrite(os.path.join(output_dir, f"rain_{idx:04d}_medium.jpg"), medium_rain)

    # Heavy rain
    heavy_rain = add_rain(img, intensity=200, slant=10, drop_length=25, drop_width=2)
    cv2.imwrite(os.path.join(output_dir, f"rain_{idx:04d}_heavy.jpg"), heavy_rain)

print(f"[✅] Saved augmented rain images to: {output_dir}")
