import cv2
import numpy as np
import os
from tqdm import tqdm

# ==== CONFIG ====
input_folder = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\datasets\sign2fog\trainB"
output_folder = r"C:\Users\DELL\OneDrive\Desktop\Major_Project\datasets\sign2fog\trainB_fog_augmented"

os.makedirs(output_folder, exist_ok=True)

def add_fog(image, fog_factor):
    """
    Adds fog effect by blending with a white layer + Gaussian blur
    fog_factor: intensity (0.1 light, 0.3 medium, 0.5 heavy)
    """
    h, w = image.shape[:2]
    
    # Create white layer
    white_layer = np.ones((h, w, 3), dtype=np.uint8) * 255
    
    # Blend original with white
    fogged = cv2.addWeighted(image, 1 - fog_factor, white_layer, fog_factor, 0)
    
    # Add Gaussian blur for softness
    blur_amount = int(fog_factor * 30)  # higher factor → more blur
    if blur_amount % 2 == 0:
        blur_amount += 1  # kernel size must be odd
    fogged = cv2.GaussianBlur(fogged, (blur_amount, blur_amount), 0)
    
    return fogged

# Process each image
for filename in tqdm(os.listdir(input_folder)):
    if filename.lower().endswith((".png", ".jpg", ".jpeg")):
        img_path = os.path.join(input_folder, filename)
        img = cv2.imread(img_path)

        if img is None:
            continue

        # Light fog
        fog_light = add_fog(img, 0.15)
        cv2.imwrite(os.path.join(output_folder, filename.replace(".", "_light.")), fog_light)

        # Medium fog
        fog_medium = add_fog(img, 0.3)
        cv2.imwrite(os.path.join(output_folder, filename.replace(".", "_medium.")), fog_medium)

        # Heavy fog
        fog_heavy = add_fog(img, 0.5)
        cv2.imwrite(os.path.join(output_folder, filename.replace(".", "_heavy.")), fog_heavy)

print("[✅] Fog augmentation complete!")
print(f"Augmented images saved in: {output_folder}")
