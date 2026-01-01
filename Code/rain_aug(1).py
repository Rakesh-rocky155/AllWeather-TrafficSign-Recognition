import numpy as np
np.bool = bool  # Fix for imgaug with NumPy >= 2.0

import cv2
import os
import random
import imgaug.augmenters as iaa

# Input/output folders
input_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\processed_gtsrb"
output_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\processed_gtsrb_rain_augmented"
os.makedirs(output_dir, exist_ok=True)

def add_angled_rain(image, drop_size, speed, blur_k, brightness_factor, angle):
    """Generate vertical rain, rotate it, and blend with the original image."""
    rain_layer = iaa.Rain(drop_size=drop_size, speed=speed)(image=image)
    rain_only = cv2.subtract(rain_layer, image)

    h, w = rain_only.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    rotated_rain = cv2.warpAffine(rain_only, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    blurred_rain = cv2.GaussianBlur(rotated_rain, (blur_k, blur_k), 0)
    rain_bright = cv2.convertScaleAbs(blurred_rain, alpha=brightness_factor, beta=0)

    blended = cv2.addWeighted(image, 1, rain_bright, 0.5, 0)
    return blended

# Styles with different intensities and angles
rain_styles = [
    {"drop_size": (0.01, 0.02), "speed": (0.1, 0.3), "blur_k": 3, "brightness": 1.0, "angle": -15},
    {"drop_size": (0.02, 0.04), "speed": (0.3, 0.5), "blur_k": 5, "brightness": 1.1, "angle": 15},
    {"drop_size": (0.03, 0.05), "speed": (0.4, 0.7), "blur_k": 7, "brightness": 1.2, "angle": -20},
    {"drop_size": (0.02, 0.04), "speed": (0.3, 0.5), "blur_k": 5, "brightness": 1.2, "angle": 10},
    {"drop_size": (0.02, 0.04), "speed": (0.3, 0.5), "blur_k": 5, "brightness": 0.8, "angle": -10},
]

# Collect all image paths
all_images = []
for root, _, files in os.walk(input_dir):
    for file in files:
        if file.lower().endswith(('.png', '.jpg', '.jpeg')):
            all_images.append((root, file))

# Randomly choose 250 images
random.seed(42)  # For reproducibility
selected_images = random.sample(all_images, min(250, len(all_images)))

# Process only the selected images
for root, file in selected_images:
    img_path = os.path.join(root, file)
    img = cv2.imread(img_path)

    if img is None:
        print(f"❌ Could not read: {img_path}")
        continue

    for i, style in enumerate(rain_styles):
        img_aug = add_angled_rain(
            img,
            drop_size=style["drop_size"],
            speed=style["speed"],
            blur_k=style["blur_k"],
            brightness_factor=style["brightness"],
            angle=style["angle"]
        )

        # Keep folder structure in output
        rel_path = os.path.relpath(root, input_dir)
        save_dir = os.path.join(output_dir, rel_path)
        os.makedirs(save_dir, exist_ok=True)

        save_path = os.path.join(save_dir, f"{os.path.splitext(file)[0]}_rain{i}.jpg")
        cv2.imwrite(save_path, img_aug)

print(f"✅ Angled rain images (250 random) saved to: {output_dir}")
