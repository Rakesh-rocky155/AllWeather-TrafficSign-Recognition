import cv2
import os
import random
import numpy as np
from glob import glob

# Input folder
input_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\processed_gtsrb"
New_dir = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\datasets\sign2rain"
# Output folder
output_dir = os.path.join(New_dir, "rain_augmented")
os.makedirs(output_dir, exist_ok=True)

# Collect all images from subfolders
all_images = glob(os.path.join(input_dir, "**", "*.png"), recursive=True) + \
             glob(os.path.join(input_dir, "**", "*.jpg"), recursive=True) + \
             glob(os.path.join(input_dir, "**", "*.jpeg"), recursive=True)

# Pick 250 random images
selected_images = random.sample(all_images, min(250, len(all_images)))

def add_rain(image, intensity=50, angle=-30):
    h, w, _ = image.shape
    rain = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Create white lines (raindrops)
    for _ in range(intensity):
        x1 = random.randint(0, w)
        y1 = random.randint(0, h)
        length = random.randint(15, 25)
        thickness = 1
        x2 = int(x1 + length * np.sin(np.radians(angle)))
        y2 = int(y1 + length * np.cos(np.radians(angle)))
        cv2.line(rain, (x1, y1), (x2, y2), (255, 255, 255), thickness)

    # Add motion blur to make it look realistic
    ksize = random.choice([3, 5, 7])
    rain = cv2.blur(rain, (ksize, ksize))

    # Blend rain with the original image
    rainy_image = cv2.addWeighted(image, 1, rain, 0.5, 0)
    return rainy_image

# Process each image
for idx, img_path in enumerate(selected_images):
    img = cv2.imread(img_path)
    if img is None:
        continue
    
    # Create light, medium, and heavy rain versions
    rain_light = add_rain(img.copy(), intensity=30)
    rain_medium = add_rain(img.copy(), intensity=60)
    rain_heavy = add_rain(img.copy(), intensity=90)

    base_name = f"rain_{idx:04d}"
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_light.jpg"), rain_light)
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_medium.jpg"), rain_medium)
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_heavy.jpg"), rain_heavy)

print(f"[✅] Generated {len(selected_images) * 3} rain images in {output_dir}")
