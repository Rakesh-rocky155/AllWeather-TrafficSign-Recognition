import os
import cv2
import random
import albumentations as A
from tqdm import tqdm

# === CONFIG ===
input_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\final_test_subset"
output_base = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\test_datasets"
samples_per_condition = 1000

# === WEATHER TRANSFORMATIONS ===

# 🌧️ Rain: Small, medium, transparent streaks with low brightness
rain = A.Compose([
    A.RandomRain(
        drop_length=10,         # shorter streaks
        drop_width=1,           # thin
        blur_value=2,           # slight blur
        brightness_coefficient=0.85,  # less bright rain
        rain_type='drizzle',    # light to medium rain
        p=1.0
    )
])

# 🌫️ Fog: Light, uniform fog (signs still visible)
fog = A.Compose([
    A.RandomFog(
        fog_coef_lower=0.2,
        fog_coef_upper=0.3,
        alpha_coef=0.05,
        p=1.0
    ),
    A.RandomBrightnessContrast(
        brightness_limit=(-0.1, -0.05),  # slight dim
        contrast_limit=(0.0, 0.05),
        p=0.5
    )
])

# Optional: Night (if you want it too)
night = A.Compose([
    A.RandomBrightnessContrast(
        brightness_limit=(-0.5, -0.3),
        contrast_limit=(0.05, 0.1),
        p=1.0
    ),
    A.GaussNoise(var_limit=(10, 20), p=0.5)
])

transforms = {
    "fog": fog,
    "rain": rain,
    "night": night,  # uncomment if needed
}

# === Collect images ===
all_images = []
for class_id in os.listdir(input_dir):
    class_path = os.path.join(input_dir, class_id)
    if os.path.isdir(class_path):
        for fname in os.listdir(class_path):
            img_path = os.path.join(class_path, fname)
            all_images.append(img_path)

# === Sample ===
sampled = random.sample(all_images, samples_per_condition)

# === Apply transforms ===
for weather_type, transform in transforms.items():
    print(f"\n[🌀] Generating {weather_type} images...")
    out_folder = os.path.join(output_base, f"sign2{weather_type}", "trainB")
    os.makedirs(out_folder, exist_ok=True)

    for i, img_path in tqdm(enumerate(sampled), total=samples_per_condition):
        img = cv2.imread(img_path)
        if img is None:
            continue

        augmented = transform(image=img)["image"]
        fname = f"{weather_type}_{i:04d}.png"
        save_path = os.path.join(out_folder, fname)
        cv2.imwrite(save_path, augmented)
