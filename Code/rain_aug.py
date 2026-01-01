import numpy as np
# ---- Fix imgaug compatibility with newer NumPy ----
np.bool = bool  # Restore deprecated np.bool for imgaug

import cv2
import os
import imgaug.augmenters as iaa

# Paths
input_dir = r"datasets/sign2rain/trainB"
output_dir = r"datasets/sign2rain/trainB_augmented"
os.makedirs(output_dir, exist_ok=True)

# Different rain styles
rain_styles = [
    iaa.Rain(drop_size=(0.01, 0.02), speed=(0.1, 0.3)),   # Light rain
    iaa.Rain(drop_size=(0.02, 0.03), speed=(0.3, 0.5)),   # Medium rain
    iaa.Rain(drop_size=(0.03, 0.05), speed=(0.5, 0.8)),   # Heavy rain
    iaa.Sequential([
        iaa.Rain(drop_size=(0.02, 0.04), speed=(0.3, 0.5)),
        iaa.MultiplyBrightness(1.2)
    ]),  # Bright rain
    iaa.Sequential([
        iaa.Rain(drop_size=(0.02, 0.04), speed=(0.3, 0.5)),
        iaa.MultiplyBrightness(0.8)
    ]),  # Dark rain
]

# Process images
for file in os.listdir(input_dir):
    img_path = os.path.join(input_dir, file)
    img = cv2.imread(img_path)

    if img is None:
        continue

    for i, style in enumerate(rain_styles):
        img_aug = style(image=img)
        save_path = os.path.join(output_dir, f"{os.path.splitext(file)[0]}_rain{i}.jpg")
        cv2.imwrite(save_path, img_aug)

print(f"✅ Augmented rainy images saved in: {output_dir}")
