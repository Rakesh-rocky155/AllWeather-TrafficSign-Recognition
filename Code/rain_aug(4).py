import cv2
import os
import random
import numpy as np
from pathlib import Path

# Paths
base_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\processed_gtsrb"
output_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\rain_augmented(1)"
os.makedirs(output_dir, exist_ok=True)

# Parameters for rain levels
rain_levels = {
    "light": {"streaks": 300, "length": 15, "thickness": 1, "alpha": 0.3},
    "medium": {"streaks": 500, "length": 20, "thickness": 1, "alpha": 0.4},
    "heavy": {"streaks": 800, "length": 25, "thickness": 2, "alpha": 0.5},
}

# Function to add rain
def add_rain(image, streaks=500, length=20, thickness=1, alpha=0.4):
    rain_layer = np.zeros_like(image, dtype=np.uint8)
    h, w = image.shape[:2]

    # Random rain direction
    angle = random.uniform(-30, 30)
    dx = int(length * np.sin(np.radians(angle)))
    dy = int(length * np.cos(np.radians(angle)))

    for _ in range(streaks):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)
        cv2.line(rain_layer, (x, y), (x + dx, y + dy), (255, 255, 255), thickness)

    # Blend rain layer with image
    return cv2.addWeighted(rain_layer, alpha, image, 1 - alpha, 0)

# Collect all image paths
all_images = list(Path(base_dir).rglob("*.png")) + list(Path(base_dir).rglob("*.jpg"))

# Pick random 250 images
selected_images = random.sample(all_images, min(250, len(all_images)))

# Process each image
for idx, img_path in enumerate(selected_images):
    img = cv2.imread(str(img_path))
    if img is None:
        continue

    for level_name, params in rain_levels.items():
        rainy_img = add_rain(
            img,
            streaks=params["streaks"],
            length=params["length"],
            thickness=params["thickness"],
            alpha=params["alpha"]
        )

        out_name = f"rain_{idx:04d}_{level_name}.jpg"
        cv2.imwrite(os.path.join(output_dir, out_name), rainy_img)

print(f"Saved {len(selected_images) * len(rain_levels)} images to {output_dir}")
